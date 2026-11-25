//! PROTOTYPE face landmark net vs the TFLite interpreter (tools/face_export.py refs). Needs feature "face"; skipped
//! unless FACE_DIR is set (face.spec.json, face.safetensors, face_ref.safetensors). wgpu too when POSE_GPU=1.
#![cfg(feature = "face")]
use burn::tensor::Device;
use realtime_body_tracking::{face::{FaceMesh, N_LM}, st::St};

fn stats(a: &[f32], b: &[f32]) -> (f32, f32) {
    let m = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let s = b.iter().map(|x| x.abs()).fold(0f32, f32::max).max(1e-6);
    (m, m / s)
}

fn check(dir: &str, dev: Device, label: &str, tol: f32) {
    let rd = |f: &str| std::fs::read(format!("{dir}/{f}")).unwrap_or_else(|e| panic!("{f}: {e}"));
    let net = FaceMesh::load(&String::from_utf8(rd("face.spec.json")).unwrap(), &rd("face.safetensors"), &dev).unwrap();
    let r = St::parse(&rd("face_ref.safetensors")).unwrap();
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
        println!("PARITY {label} t{id} {shape:?} maxabs {m:.3e} rel {rel:.3e}");
        worst = worst.max(rel);
    }
    // the outputs as the app reads them
    let o = pollster::block_on(net.run(&rgb)).unwrap();
    let want_lm = &r.tensors["out_Identity"].1;
    let got_lm: Vec<f32> = o[0].lm.iter().flatten().copied().collect();
    let (m, rel) = stats(&got_lm, want_lm);
    let want_flag = r.tensors["out_Identity_1"].1[0];
    println!("PARITY {label} landmarks maxabs {m:.3e} px rel {rel:.3e}; presence {:.4e} vs sigmoid(ref) {:.4e}", o[0].presence, 1.0 / (1.0 + (-want_flag).exp()));
    worst = worst.max(rel);
    println!("PARITY {label} worst rel {worst:.3e}");
    assert!(worst < tol, "{label}: worst rel {worst}");
    assert!(m < 0.05, "{label}: landmarks off by {m} px");

    // batch: crops [pattern, flipped pattern, pattern] in one forward == each alone
    let flip: Vec<u8> = (0..256 * 256).flat_map(|i| { let (y, x) = (i / 256, i % 256); let s = (y * 256 + 255 - x) * 3; [rgb[s], rgb[s + 1], rgb[s + 2]] }).collect();
    let batch: Vec<u8> = [rgb.clone(), flip.clone(), rgb.clone()].concat();
    let b = pollster::block_on(net.run(&batch)).unwrap();
    let f1 = pollster::block_on(net.run(&flip)).unwrap();
    let d = |a: &[[f32; 3]], b: &[[f32; 3]]| a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let (d0, d1, d2) = (d(&b[0].lm, &o[0].lm), d(&b[1].lm, &f1[0].lm), d(&b[2].lm, &o[0].lm));
    println!("BATCH {label} N=3 vs single: maxabs px {d0:.2e} {d1:.2e} {d2:.2e}; lm count {}", b[0].lm.len());
    assert_eq!(b.len(), 3);
    assert_eq!(b[0].lm.len(), N_LM);
    assert!(d0.max(d1).max(d2) < 0.05, "{label}: batch differs");
}

#[test]
fn face_matches_tflite() {
    let Ok(dir) = std::env::var("FACE_DIR") else { eprintln!("FACE_DIR not set: skipped"); return };
    check(&dir, Device::flex(), "flex", 1e-3);
}

#[cfg(feature = "gpu")]
#[test]
fn face_wgpu_matches_tflite() {
    let Ok(dir) = std::env::var("FACE_DIR") else { eprintln!("FACE_DIR not set: skipped"); return };
    if std::env::var("POSE_GPU").as_deref() != Ok("1") { eprintln!("POSE_GPU!=1: skipped"); return }
    check(&dir, Device::from(burn::backend::wgpu::WgpuDevice::default()), "wgpu", 3e-3);
}
