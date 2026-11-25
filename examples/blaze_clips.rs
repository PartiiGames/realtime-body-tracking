//! End to end on raw frames (the eval of 3D depth on rendered clips): MoveNet (Pose::frame) -> one BlazePose crop per
//! person (Pose::world) -> JSON lines. Frames: a raw BGRA file (ffmpeg -f rawvideo -pix_fmt bgra), w x h each.
//!   blaze_clips <movenet dir> <blaze dir> <variant> <frames.bgra> <w> <h> <gpu|cpu> <out.jsonl>
//! Each line: {"i":frame,"ms":frame ms,"ms3d":world ms,"people":[{"id","score","j2":[[x,y,c]x17],"w":[[x,y,z]x33]|null,"vis":[33],"img":[[x,y,presence]x33] 0..1 of the frame,"pres"}]}
use realtime_body_tracking::native::{Backend, Frame, PixelFormat, Pose, PoseOpts};
use std::io::Write;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 9 {
        eprintln!("usage: blaze_clips <movenet dir> <blaze dir> <variant> <frames.bgra> <w> <h> <gpu|cpu> <out.jsonl>");
        std::process::exit(2);
    }
    let (mdir, bdir, v, raw) = (&a[1], &a[2], &a[3], &a[4]);
    let (w, h): (u32, u32) = (a[5].parse().unwrap(), a[6].parse().unwrap());
    let backend = if a[7] == "cpu" { Backend::Cpu } else { Backend::Gpu };
    let rd = |d: &str, f: &str| std::fs::read(format!("{d}/{f}")).unwrap_or_else(|e| panic!("{d}/{f}: {e}"));
    let mut p = pollster::block_on(Pose::new(&String::from_utf8(rd(mdir, "movenet_mp.spec.json")).unwrap(), &rd(mdir, "movenet_mp.safetensors"),
        PoseOpts { backend, ..Default::default() })).unwrap();
    p.load_blaze(&String::from_utf8(rd(bdir, &format!("blaze_{v}.spec.json"))).unwrap(), &rd(bdir, &format!("blaze_{v}.safetensors"))).unwrap();
    let px = std::fs::read(raw).unwrap();
    let fsz = (w * h * 4) as usize;
    let n = px.len() / fsz;
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[8]).unwrap());
    let (mut ms2, mut ms3) = (Vec::new(), Vec::new());
    for i in 0..n {
        let f = Frame { px: &px[i * fsz..(i + 1) * fsz], format: PixelFormat::Bgra8, width: w, height: h, stride: w * 4, t_ms: i as f64 * 1000.0 / 24.0, mirror: false };
        let r = pollster::block_on(p.frame(&f)).unwrap();
        let t = Instant::now();
        let b = pollster::block_on(p.world(&f, &r.people)).unwrap();
        let m3 = t.elapsed().as_secs_f32() * 1000.0;
        ms2.push(r.ms);
        ms3.push(m3);
        let mut s = format!("{{\"i\":{i},\"ms\":{:.2},\"ms3d\":{m3:.2},\"people\":[", r.ms);
        for (k, (q, b)) in r.people.iter().zip(&b).enumerate() {
            if k > 0 {
                s.push(',');
            }
            let j2: Vec<String> = q.joints.iter().map(|j| format!("[{:.5},{:.5},{:.3}]", j[0], j[1], j[2])).collect();
            s.push_str(&format!("{{\"id\":{},\"score\":{:.3},\"j2\":[{}],", q.id, q.score, j2.join(",")));
            match b {
                Some(b) => {
                    let wj: Vec<String> = b.joints.iter().map(|j| format!("[{:.5},{:.5},{:.5}]", j[0], j[1], j[2])).collect();
                    let vis: Vec<String> = b.vis.iter().map(|x| format!("{x:.3}")).collect();
                    let im: Vec<String> = b.img.iter().map(|j| format!("[{:.5},{:.5},{:.3}]", j[0], j[1], j[2])).collect();
                    s.push_str(&format!("\"w\":[{}],\"vis\":[{}],\"img\":[{}],\"pres\":{:.3}}}", wj.join(","), vis.join(","), im.join(","), b.presence));
                }
                None => s.push_str("\"w\":null}"),
            }
        }
        s.push_str("]}\n");
        out.write_all(s.as_bytes()).unwrap();
    }
    let q = |v: &mut Vec<f32>, f: f32| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[((v.len() as f32 - 1.0) * f) as usize]
    };
    println!("BLAZECLIP {v} {:?} frames {n} {w}x{h}: movenet frame ms p50 {:.2} | world ms p50 {:.2} p90 {:.2}", p.info().backend, q(&mut ms2, 0.5), q(&mut ms3, 0.5), q(&mut ms3, 0.9));
}
