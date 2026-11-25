//! BlazePose landmark net vs the TFLite interpreter (tools/blaze_export.py refs). Needs feature "blaze"; skipped unless
//! BLAZE_DIR is set (blaze_<v>.spec.json, blaze_<v>.safetensors, blaze_<v>_ref.safetensors for each v in BLAZE_VARIANTS,
//! default "lite,full"). wgpu too when POSE_GPU=1.
#![cfg(feature = "blaze")]
use burn::tensor::Device;
use realtime_body_tracking::{blaze::{BlazeNet, N_OUT}, st::St};

fn stats(a: &[f32], b: &[f32]) -> (f32, f32) {
    let m = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let s = b.iter().map(|x| x.abs()).fold(0f32, f32::max).max(1e-6);
    (m, m / s)
}

fn check(dir: &str, v: &str, dev: Device, label: &str, tol: f32) {
    let rd = |f: &str| std::fs::read(format!("{dir}/{f}")).unwrap_or_else(|e| panic!("{f}: {e}"));
    let net = BlazeNet::load(&String::from_utf8(rd(&format!("blaze_{v}.spec.json"))).unwrap(), &rd(&format!("blaze_{v}.safetensors")), &dev).unwrap();
    let r = St::parse(&rd(&format!("blaze_{v}_ref.safetensors"))).unwrap();
    let rgb: Vec<u8> = r.tensors["input_u8"].1.iter().map(|v| *v as u8).collect();
    let mut ids: Vec<usize> = r.tensors.keys().filter_map(|k| k.strip_prefix('t')?.parse().ok()).collect();
    ids.sort();
    let out = net.forward(net.input(&rgb), &ids);
    let mut worst = 0f32;
    for id in &ids {
        let got: Vec<f32> = out[id].clone().into_data().to_vec().unwrap();
        let (shape, want) = &r.tensors[&format!("t{id}")];
        assert_eq!(got.len(), want.len(), "t{id} {shape:?} vs {:?}", out[id].dims());
        let (m, rel) = stats(&got, want);
        println!("PARITY {label} {v} t{id} {shape:?} maxabs {m:.3e} rel {rel:.3e}");
        worst = worst.max(rel);
    }
    // the outputs as the app reads them
    let o = pollster::block_on(net.run(&rgb)).unwrap();
    let got_lm: Vec<f32> = o[0].lm.iter().flatten().copied().collect();
    let want_lm = &r.tensors["out_Identity"].1;
    // x, y, z in crop px; visibility / presence logits separately
    let pick = |a: &[f32], s: std::ops::Range<usize>| -> Vec<f32> { a.chunks_exact(5).flat_map(|c| c[s.clone()].to_vec()).collect() };
    let (m_xyz, rel_xyz) = stats(&pick(&got_lm, 0..3), &pick(want_lm, 0..3));
    let (m_vp, _) = stats(&pick(&got_lm, 3..5), &pick(want_lm, 3..5));
    let got_w: Vec<f32> = o[0].world.iter().flatten().copied().collect();
    let (m_w, rel_w) = stats(&got_w, &r.tensors["out_Identity_4"].1);
    let want_flag = r.tensors["out_Identity_1"].1[0];
    println!("PARITY {label} {v} landmarks maxabs {m_xyz:.3e} px (rel {rel_xyz:.3e}); vis/presence logits maxabs {m_vp:.3e}; world maxabs {m_w:.3e} m (rel {rel_w:.3e}); presence {:.4e} vs ref {:.4e}", o[0].presence, want_flag);
    worst = worst.max(rel_xyz).max(rel_w);
    println!("PARITY {label} {v} worst rel {worst:.3e}");
    assert!(worst < tol, "{label} {v}: worst rel {worst}");
    assert!(m_xyz < 0.05 && m_w < 1e-3 && (o[0].presence - want_flag).abs() < 1e-3, "{label} {v}: outputs off");

    // batch: crops [pattern, flipped pattern, pattern] in one forward == each alone
    let flip: Vec<u8> = (0..256 * 256).flat_map(|i| { let (y, x) = (i / 256, i % 256); let s = (y * 256 + 255 - x) * 3; [rgb[s], rgb[s + 1], rgb[s + 2]] }).collect();
    let batch: Vec<u8> = [rgb.clone(), flip.clone(), rgb.clone()].concat();
    let b = pollster::block_on(net.run(&batch)).unwrap();
    let f1 = pollster::block_on(net.run(&flip)).unwrap();
    let d = |a: &[[f32; 3]], b: &[[f32; 3]]| a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let (d0, d1, d2) = (d(&b[0].world, &o[0].world), d(&b[1].world, &f1[0].world), d(&b[2].world, &o[0].world));
    println!("BATCH {label} {v} N=3 vs single: world maxabs m {d0:.2e} {d1:.2e} {d2:.2e}; count {}", b[0].world.len());
    assert_eq!(b.len(), 3);
    assert_eq!(b[0].world.len(), N_OUT);
    assert!(d0.max(d1).max(d2) < 1e-3, "{label} {v}: batch differs");
}

fn variants() -> Vec<String> {
    std::env::var("BLAZE_VARIANTS").unwrap_or("lite,full".into()).split(',').map(str::to_string).collect()
}

#[test]
fn blaze_matches_tflite() {
    let Ok(dir) = std::env::var("BLAZE_DIR") else { eprintln!("BLAZE_DIR not set: skipped"); return };
    for v in variants() {
        check(&dir, &v, Device::flex(), "flex", 1e-3);
    }
}

#[cfg(feature = "gpu")]
#[test]
fn blaze_wgpu_matches_tflite() {
    let Ok(dir) = std::env::var("BLAZE_DIR") else { eprintln!("BLAZE_DIR not set: skipped"); return };
    if std::env::var("POSE_GPU").as_deref() != Ok("1") { eprintln!("POSE_GPU!=1: skipped"); return }
    for v in variants() {
        check(&dir, &v, Device::from(burn::backend::wgpu::WgpuDevice::default()), "wgpu", 3e-3);
    }
}
