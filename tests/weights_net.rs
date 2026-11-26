//! weights::ensure against the real model host. Needs the network, so it runs only with BODY_TRACKING_NET_TEST=1
//! (else it prints a skip line and passes). Downloads into a fresh temporary directory, never the user cache.
use realtime_body_tracking::native::{files, Backend, Frame, PixelFormat, Pose, PoseOpts};
use realtime_body_tracking::weights;
use std::fs;
use std::path::PathBuf;

fn net() -> bool {
    let on = std::env::var("BODY_TRACKING_NET_TEST").as_deref() == Ok("1");
    if !on {
        println!("skipped: set BODY_TRACKING_NET_TEST=1 to download from {}", weights::BASE_URL);
    }
    on
}

fn fresh(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rbt-net-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    d
}

#[test]
fn body_model_downloads_verifies_caches_and_loads() {
    if !net() {
        return;
    }
    let d = fresh("body");
    let mut told = Vec::new();
    let t0 = std::time::Instant::now();
    let dir = weights::ensure_files(Some(&d), files(), |n, b| told.push((n.to_string(), b))).unwrap();
    println!("downloaded {told:?} in {:.1} s", t0.elapsed().as_secs_f32());
    assert_eq!(told.len(), files().len(), "each size is announced before its download");
    for (n, sha, size) in files() {
        assert_eq!(fs::metadata(dir.join(n)).unwrap().len(), *size);
        assert_eq!(weights::sha256_file(&dir.join(n)).unwrap(), *sha);
    }
    // cached: nothing is fetched again
    weights::ensure_files(Some(&d), files(), |n, _| panic!("{n} fetched again")).unwrap();
    assert!(weights::missing(&d, files()).is_empty());
    // a damaged file is fetched again (and checked)
    fs::write(dir.join("movenet_mp.spec.json"), b"{}").unwrap();
    assert_eq!(weights::missing(&d, files()).len(), 1);
    let mut again = 0;
    weights::ensure_files(Some(&d), files(), |_, _| again += 1).unwrap();
    assert_eq!(again, 1);
    // the files load and run (CPU, a black frame: nobody in view)
    let spec = fs::read_to_string(dir.join("movenet_mp.spec.json")).unwrap();
    let w = fs::read(dir.join("movenet_mp.safetensors")).unwrap();
    let opts = PoseOpts { backend: Backend::Cpu, warmup: 1, ..PoseOpts::default() };
    let mut pose = pollster::block_on(Pose::new(&spec, &w, opts)).unwrap();
    let px = vec![0u8; 640 * 480 * 4];
    let f = Frame { px: &px, format: PixelFormat::Rgba8, width: 640, height: 480, stride: 640 * 4, t_ms: 0.0, mirror: false };
    let out = pollster::block_on(pose.frame(&f)).unwrap();
    println!("pose on a black frame: {} people, {:.1} ms ({:?})", out.people.len(), out.ms, pose.info().backend);
    assert!(out.people.is_empty());
    fs::remove_dir_all(&d).unwrap();
}

/// Every hosted Core ML zip (v1, v2 and the opt-in heavy) downloads and matches its pin (sizes and sha256).
#[cfg(feature = "coreml")]
#[test]
fn every_coreml_file_is_hosted_and_matches() {
    use realtime_body_tracking::native::{coreml_files_for, coreml_files_opt_in};
    if !net() {
        return;
    }
    let d = fresh("coreml");
    let all: Vec<_> = [coreml_files_for(false), coreml_files_for(true), coreml_files_opt_in(true)].concat();
    let total: u64 = weights::missing(&d, &all).iter().map(|f| f.2).sum();
    println!("{} files, {:.1} MB", all.len(), total as f64 / 1e6);
    weights::ensure_files(Some(&d), &all, |n, b| println!("downloading {n} ({b} bytes)")).unwrap();
    for (n, sha, _) in &all {
        assert_eq!(weights::sha256_file(&d.join(n)).unwrap(), *sha, "{n}");
    }
    // the zips unpack (the same reader ensure_coreml uses)
    for (n, _, _) in &all {
        let pkg = realtime_body_tracking::unpack::unpack_zip_file(&d.join(n), &d.join("pkgs")).unwrap();
        assert!(pkg.join("Manifest.json").exists(), "{n}: {}", pkg.display());
    }
    fs::remove_dir_all(&d).unwrap();
}
