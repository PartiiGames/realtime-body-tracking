//! Model files on demand (feature `download`): fetch the files [`native::files`](crate::native::files) lists from
//! Partii's model host, check each one's size and sha256, and cache them in a per-user directory.
//!   let dir = realtime_body_tracking::weights::ensure(None)?;   // ~/Library/Caches/realtime-body-tracking, ~/.cache/..
//!   let spec = std::fs::read_to_string(dir.join("movenet_mp.spec.json"))?;
//!   let weights = std::fs::read(dir.join("movenet_mp.safetensors"))?;
//! Each URL is pinned by its sha256: `<BASE_URL>/<sha256>/<name>`. Bytes that don't match are an error and are never
//! kept. Files are written to a temporary name and renamed into place, so a crash never leaves a half file that a later
//! run would trust. Only model files travel; camera frames never leave the device.
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Partii's model host. Each file is at `<BASE_URL>/<sha256>/<name>`; no account or token.
pub const BASE_URL: &str = "https://api.partii.games/v1/ai/body-tracking";

/// A model file: (name, sha256, bytes), as listed by `native::files()`.
pub type File<'a> = (&'a str, &'a str, u64);

/// The URL of one pinned file.
pub fn url(name: &str, sha256: &str) -> String {
    format!("{BASE_URL}/{sha256}/{name}")
}

/// The per-user cache directory: `$BODY_TRACKING_CACHE` if set, else `<user cache>/realtime-body-tracking`, where the
/// user cache is ~/Library/Caches (macOS), %LOCALAPPDATA% (Windows) or $XDG_CACHE_HOME, else ~/.cache (Linux, others).
pub fn default_dir() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(d) = env("BODY_TRACKING_CACHE") {
        return Some(d);
    }
    let base = if cfg!(target_vendor = "apple") {
        env("HOME").map(|h| h.join("Library/Caches"))
    } else if cfg!(windows) {
        env("LOCALAPPDATA")
    } else {
        env("XDG_CACHE_HOME").or_else(|| env("HOME").map(|h| h.join(".cache")))
    };
    base.map(|b| b.join("realtime-body-tracking"))
}

/// The files of `files` not yet in `dir` at their pinned size, with their sizes: show the total before downloading.
pub fn missing<'a>(dir: &Path, files: &[File<'a>]) -> Vec<File<'a>> {
    files.iter().filter(|(n, _, size)| fs::metadata(dir.join(n)).map(|m| m.len() != *size).unwrap_or(true)).copied().collect()
}

/// The body model (`native::files()`) in `dir` (None: [`default_dir`]), downloading what is missing; returns the
/// directory. Prints each file's size to stderr before its download; use [`ensure_files`] to report it yourself.
pub fn ensure(dir: Option<&Path>) -> Result<PathBuf, String> {
    ensure_files(dir, crate::native::files(), |name, bytes| {
        eprintln!("realtime-body-tracking: downloading {name} ({:.1} MB)", bytes as f64 / 1e6)
    })
}

/// Every file of `files` in `dir` (None: [`default_dir`]): a file already there is checked (sha256) and kept, else
/// fetched from [`url`]. `before(name, bytes)` is called before each download. A size or sha256 mismatch is an error.
pub fn ensure_files(dir: Option<&Path>, files: &[File<'_>], mut before: impl FnMut(&str, u64)) -> Result<PathBuf, String> {
    let dir = match dir {
        Some(d) => d.to_path_buf(),
        None => default_dir().ok_or("weights: no cache directory (set BODY_TRACKING_CACHE)")?,
    };
    fs::create_dir_all(&dir).map_err(|e| format!("weights: {}: {e}", dir.display()))?;
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_global(Some(Duration::from_secs(600)))
        .build()
        .into();
    for &(name, sha, size) in files {
        safe_name(name)?;
        let path = dir.join(name);
        if fs::metadata(&path).map(|m| m.len() == size).unwrap_or(false) && sha256_file(&path).ok().as_deref() == Some(sha) {
            continue;
        }
        before(name, size);
        let u = url(name, sha);
        let mut resp = agent.get(&u).call().map_err(|e| format!("weights: {u}: {e}"))?;
        save_verified(resp.body_mut().as_reader(), &dir, name, sha, size)?;
    }
    Ok(dir)
}

/// The Core ML models for this device (`native::coreml_files()`, feature `coreml`) downloaded into `dir` (None:
/// [`default_dir`]) and unpacked there once; returns the directory for `CoreMlModels::from_dir`. A package is unpacked
/// again when its zip's sha256 changes (recorded beside it in `<name>.mlpackage.sha256`).
#[cfg(feature = "coreml")]
pub fn ensure_coreml(dir: Option<&Path>) -> Result<PathBuf, String> {
    let files = crate::native::coreml_files();
    let dir = ensure_files(dir, files, |name, bytes| {
        eprintln!("realtime-body-tracking: downloading {name} ({:.1} MB)", bytes as f64 / 1e6)
    })?;
    for &(zip, sha, _) in files {
        let pkg = dir.join(zip.trim_end_matches(".zip"));
        let mark = dir.join(format!("{}.sha256", zip.trim_end_matches(".zip")));
        if pkg.exists() && fs::read_to_string(&mark).ok().as_deref() == Some(sha) {
            continue;
        }
        if pkg.exists() {
            fs::remove_dir_all(&pkg).map_err(|e| format!("weights: {}: {e}", pkg.display()))?;
        }
        crate::unpack::unpack_zip_file(&dir.join(zip), &dir).map_err(|e| format!("weights: unpack {zip}: {e}"))?;
        fs::write(&mark, sha).map_err(|e| format!("weights: {}: {e}", mark.display()))?;
    }
    Ok(dir)
}

/// A file name only: no path separators, no `..`, nothing hidden.
fn safe_name(name: &str) -> Result<(), String> {
    let ok = !name.is_empty() && !name.starts_with('.') && !name.contains(['/', '\\', ':']) && !name.contains("..");
    if ok { Ok(()) } else { Err(format!("weights: bad file name {name:?}")) }
}

/// The sha256 of a file, lower-case hex.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut h = Sha256::new();
    io::copy(&mut fs::File::open(path)?, &mut h)?;
    Ok(hex(&h.finalize()))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Streams `body` into `dir/.name.<pid>.part`, hashing as it goes, and renames it to `dir/name` only when the size
/// and sha256 match the pin (never reading more than `size` + 1 bytes). On any error the part file is removed.
pub(crate) fn save_verified(body: impl Read, dir: &Path, name: &str, sha: &str, size: u64) -> Result<PathBuf, String> {
    safe_name(name)?;
    let (dest, part) = (dir.join(name), dir.join(format!(".{name}.{}.part", std::process::id())));
    let r = (|| -> Result<(), String> {
        let mut out = fs::File::create(&part).map_err(|e| format!("weights: {}: {e}", part.display()))?;
        let (mut h, mut n, mut buf, mut body) = (Sha256::new(), 0u64, vec![0u8; 1 << 16], body.take(size + 1));
        loop {
            let k = body.read(&mut buf).map_err(|e| format!("weights: {name}: download: {e}"))?;
            if k == 0 {
                break;
            }
            h.update(&buf[..k]);
            out.write_all(&buf[..k]).map_err(|e| format!("weights: {}: {e}", part.display()))?;
            n += k as u64;
        }
        if n != size {
            return Err(format!("weights: {name}: got {n} bytes, expected {size}"));
        }
        let got = hex(&h.finalize());
        if got != sha {
            return Err(format!("weights: {name}: sha256 {got}, expected {sha}: refusing the file"));
        }
        out.sync_all().map_err(|e| format!("weights: {}: {e}", part.display()))?;
        drop(out);
        fs::rename(&part, &dest).map_err(|e| format!("weights: {}: {e}", dest.display()))
    })();
    if r.is_err() {
        let _ = fs::remove_file(&part);
    }
    r.map(|_| dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("rbt-weights-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }
    const HELLO_SHA: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"; // sha256("hello")

    #[test]
    fn keeps_matching_bytes_atomically() {
        let d = tmp("ok");
        let p = save_verified(&b"hello"[..], &d, "m.bin", HELLO_SHA, 5).unwrap();
        assert_eq!(fs::read(&p).unwrap(), b"hello");
        assert_eq!(sha256_file(&p).unwrap(), HELLO_SHA);
        assert_eq!(fs::read_dir(&d).unwrap().count(), 1, "no part file left");
        assert!(missing(&d, &[("m.bin", HELLO_SHA, 5)]).is_empty());
        assert_eq!(missing(&d, &[("m.bin", HELLO_SHA, 6), ("x.bin", HELLO_SHA, 1)]).len(), 2);
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn refuses_wrong_sha_and_wrong_size() {
        let d = tmp("bad");
        let e = save_verified(&b"hellO"[..], &d, "m.bin", HELLO_SHA, 5).unwrap_err();
        assert!(e.contains("sha256"), "{e}");
        assert!(save_verified(&b"hello!"[..], &d, "m.bin", HELLO_SHA, 5).unwrap_err().contains("bytes"));
        assert!(save_verified(&b"hell"[..], &d, "m.bin", HELLO_SHA, 5).unwrap_err().contains("bytes"));
        assert_eq!(fs::read_dir(&d).unwrap().count(), 0, "nothing kept");
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn names_and_urls() {
        for bad in ["", "../x", "a/b", "a\\b", ".hidden", "c:x"] {
            assert!(safe_name(bad).is_err(), "{bad}");
        }
        for (n, s, _) in crate::native::files() {
            safe_name(n).unwrap();
            assert_eq!(url(n, s), format!("https://api.partii.games/v1/ai/body-tracking/{s}/{n}"));
        }
    }
}
