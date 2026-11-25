//! Pose the people in a PNG and print the JSON a game would get.
//!   cargo run --release --example quickstart -- <model dir> <image.png>
//! The model dir holds movenet_mp.spec.json and movenet_mp.safetensors (make them with tools/export.sh from
//! Google's MoveNet MultiPose Lightning, Apache-2.0, or download them; each is checked against native::files()).
#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use realtime_body_tracking::native::{files, Frame, PixelFormat, Pose, PoseOpts};
    use std::{fs, io::BufReader, path::Path};

    let args: Vec<String> = std::env::args().collect();
    let (dir, img) = match &args[..] {
        [_, d, i] => (Path::new(d), Path::new(i)),
        _ => return Err("usage: quickstart <model dir> <image.png>".into()),
    };
    let spec = fs::read_to_string(dir.join("movenet_mp.spec.json"))?;
    let weights = fs::read(dir.join("movenet_mp.safetensors"))?;
    for (name, _sha, size) in files() {
        let len = fs::metadata(dir.join(name))?.len();
        if len != *size {
            return Err(format!("{name}: {len} bytes, expected {size} (check its sha256 too)").into());
        }
    }

    // decode the PNG to RGBA8
    let mut dec = png::Decoder::new(BufReader::new(fs::File::open(img)?));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16 | png::Transformations::ALPHA);
    let mut reader = dec.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size().ok_or("png too large")?];
    let info = reader.next_frame(&mut buf)?;
    let (w, h) = (info.width, info.height);
    let px: Vec<u8> = match info.color_type {
        png::ColorType::Rgba => buf[..(w * h * 4) as usize].to_vec(),
        png::ColorType::GrayscaleAlpha => buf.chunks_exact(2).take((w * h) as usize).flat_map(|g| [g[0], g[0], g[0], g[1]]).collect(),
        c => return Err(format!("unexpected png colour type {c:?}").into()),
    };

    let mut pose = pollster::block_on(Pose::new(&spec, &weights, PoseOpts::default()))?;
    eprintln!("{:?}", pose.info());
    let f = Frame { px: &px, format: PixelFormat::Rgba8, width: w, height: h, stride: w * 4, t_ms: 0.0, mirror: false };
    let out = pollster::block_on(pose.frame(&f))?;
    println!("{}", Pose::to_json(&out));
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn main() {}
