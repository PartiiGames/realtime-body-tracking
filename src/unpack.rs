//! Unpack a model package zip (the `.mlpackage.zip` files listed in `native::coreml_files()`) into a directory, so every
//! host doesn't need its own unzip. Dependency-free: the packages are written by `tools/coreml_ane.py pack` as plain
//! STORED (uncompressed) zips with sizes in the local headers, which is all this reader accepts; anything else is an
//! error rather than a guess. Check the zip's sha256 against the pin BEFORE calling this.
//!
//! Safety: every entry path must be relative, `/`-separated, without `..`, `.` or empty components, and all entries must
//! share one top-level directory (the package). Files are written into a temporary sibling directory that is renamed
//! into place at the end, so a crash never leaves a half-written package where a later run would trust it.
use std::fs;
use std::io::{self, Error, ErrorKind};
use std::path::{Path, PathBuf};

const LOCAL: u32 = 0x0403_4b50;
const CENTRAL: u32 = 0x0201_4b50;
const END: u32 = 0x0605_4b50;

fn bad(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, msg.into())
}

fn u16_at(b: &[u8], i: usize) -> io::Result<u16> {
    b.get(i..i + 2).map(|s| u16::from_le_bytes([s[0], s[1]])).ok_or_else(|| bad("truncated zip"))
}

fn u32_at(b: &[u8], i: usize) -> io::Result<u32> {
    b.get(i..i + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])).ok_or_else(|| bad("truncated zip"))
}

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (n, t) in table.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *t = c;
    }
    let mut c = !0u32;
    for &x in data {
        c = table[((c ^ x as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// Checks one entry name and returns its components.
fn components(name: &str) -> io::Result<Vec<&str>> {
    if name.is_empty() || name.starts_with('/') || name.contains('\\') || name.contains(':') {
        return Err(bad(format!("unsafe path in zip: {name:?}")));
    }
    let parts: Vec<&str> = name.trim_end_matches('/').split('/').collect();
    if parts.iter().any(|p| p.is_empty() || *p == "." || *p == "..") {
        return Err(bad(format!("unsafe path in zip: {name:?}")));
    }
    Ok(parts)
}

/// Unpacks `zip` (bytes of a STORED zip with one top-level directory) into `dest_dir`, returning the package path
/// (`dest_dir/<top-level name>`). If that path already exists it is returned as is (unpack once, then reuse): pass a
/// cache directory keyed by the zip's sha256 if packages can change.
pub fn unpack_zip(zip: &[u8], dest_dir: &Path) -> io::Result<PathBuf> {
    // pass 1: parse and validate every entry before touching the disk
    let mut entries: Vec<(Vec<&str>, Option<&[u8]>)> = Vec::new(); // (path parts, Some(data) for files, None for dirs)
    let mut i = 0usize;
    loop {
        let sig = u32_at(zip, i)?;
        if sig == CENTRAL || sig == END {
            break;
        }
        if sig != LOCAL {
            return Err(bad(format!("unexpected zip record {sig:#x} at {i}")));
        }
        let flags = u16_at(zip, i + 6)?;
        let method = u16_at(zip, i + 8)?;
        let crc = u32_at(zip, i + 14)?;
        let csize = u32_at(zip, i + 18)? as usize;
        let usize_ = u32_at(zip, i + 22)? as usize;
        let nlen = u16_at(zip, i + 26)? as usize;
        let xlen = u16_at(zip, i + 28)? as usize;
        if flags & 0x0009 != 0 {
            return Err(bad("encrypted entries or data descriptors are not supported"));
        }
        if method != 0 || csize != usize_ {
            return Err(bad("only STORED (uncompressed) zips are supported"));
        }
        if csize == 0xffff_ffff {
            return Err(bad("zip64 is not supported"));
        }
        let name_b = zip.get(i + 30..i + 30 + nlen).ok_or_else(|| bad("truncated zip"))?;
        let name = std::str::from_utf8(name_b).map_err(|_| bad("non-UTF-8 name in zip"))?;
        let start = i + 30 + nlen + xlen;
        let data = zip.get(start..start + csize).ok_or_else(|| bad("truncated zip"))?;
        let parts = components(name)?;
        if name.ends_with('/') {
            entries.push((parts, None));
        } else {
            if crc32(data) != crc {
                return Err(bad(format!("crc mismatch for {name}")));
            }
            entries.push((parts, Some(data)));
        }
        i = start + csize;
    }
    let top = entries.first().map(|e| e.0[0]).ok_or_else(|| bad("empty zip"))?;
    if entries.iter().any(|(p, d)| p[0] != top || (d.is_some() && p.len() < 2)) {
        return Err(bad("zip must hold exactly one top-level directory"));
    }
    let out = dest_dir.join(top);
    if out.exists() {
        return Ok(out);
    }
    // pass 2: write into a temporary sibling, then rename into place
    fs::create_dir_all(dest_dir)?;
    let tmp = dest_dir.join(format!(".{top}.partial-{}", std::process::id()));
    if tmp.exists() {
        fs::remove_dir_all(&tmp)?;
    }
    let write = || -> io::Result<()> {
        for (parts, data) in &entries {
            let mut p = tmp.clone();
            for c in &parts[1..] {
                p.push(c);
            }
            match data {
                None => fs::create_dir_all(&p)?,
                Some(d) => {
                    if let Some(parent) = p.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(&p, d)?;
                }
            }
        }
        Ok(())
    };
    if let Err(e) = write() {
        let _ = fs::remove_dir_all(&tmp);
        return Err(e);
    }
    match fs::rename(&tmp, &out) {
        Ok(()) => Ok(out),
        // another process finished first: use theirs
        Err(_) if out.exists() => {
            let _ = fs::remove_dir_all(&tmp);
            Ok(out)
        }
        Err(e) => {
            let _ = fs::remove_dir_all(&tmp);
            Err(e)
        }
    }
}

/// [`unpack_zip`] on a file.
pub fn unpack_zip_file(zip: &Path, dest_dir: &Path) -> io::Result<PathBuf> {
    unpack_zip(&fs::read(zip)?, dest_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A STORED zip as tools/coreml_ane.py writes it (local headers + a minimal central directory and end record).
    fn make_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, data) in entries {
            let off = out.len() as u32;
            let crc = crc32(data);
            let mut h = Vec::new();
            h.extend_from_slice(&LOCAL.to_le_bytes());
            h.extend_from_slice(&[20, 0, 0, 0, 0, 0, 0, 0, 0x21, 0x5c]); // version, flags, method 0, time, date
            h.extend_from_slice(&crc.to_le_bytes());
            h.extend_from_slice(&(data.len() as u32).to_le_bytes());
            h.extend_from_slice(&(data.len() as u32).to_le_bytes());
            h.extend_from_slice(&(name.len() as u16).to_le_bytes());
            h.extend_from_slice(&0u16.to_le_bytes());
            h.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&h);
            out.extend_from_slice(data);
            central.extend_from_slice(&CENTRAL.to_le_bytes());
            central.extend_from_slice(&[0u8; 38]);
            central.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&central);
        out.extend_from_slice(&END.to_le_bytes());
        out.extend_from_slice(&[0u8; 18]);
        out
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bt-unpack-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn unpacks_and_reuses() {
        let z = make_zip(&[
            ("m.mlpackage/Manifest.json", b"{}"),
            ("m.mlpackage/Data/com.apple.CoreML/model.mlmodel", b"abc"),
            ("m.mlpackage/Data/com.apple.CoreML/weights/weight.bin", &[1, 2, 3, 4]),
        ]);
        let d = tmpdir("ok");
        let p = unpack_zip(&z, &d).unwrap();
        assert_eq!(p, d.join("m.mlpackage"));
        assert_eq!(fs::read(p.join("Data/com.apple.CoreML/weights/weight.bin")).unwrap(), [1, 2, 3, 4]);
        assert_eq!(fs::read(p.join("Manifest.json")).unwrap(), b"{}");
        // second call reuses the unpacked directory, and no partial dir is left behind
        assert_eq!(unpack_zip(&z, &d).unwrap(), p);
        assert_eq!(fs::read_dir(&d).unwrap().count(), 1);
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn rejects_unsafe_paths() {
        for name in ["../x/a", "/abs/a", "m/../../a", "m/./a", "m\\a", "C:/a", "m//a"] {
            let z = make_zip(&[(name, b"x")]);
            let d = tmpdir("bad");
            assert!(unpack_zip(&z, &d).is_err(), "{name} must be rejected");
            assert!(!d.exists() || fs::read_dir(&d).unwrap().count() == 0);
        }
    }

    #[test]
    fn rejects_two_tops_and_bad_crc() {
        let d = tmpdir("two");
        assert!(unpack_zip(&make_zip(&[("a/x", b"1"), ("b/y", b"2")]), &d).is_err());
        let mut z = make_zip(&[("a/x", b"hello")]);
        let k = z.windows(5).position(|w| w == b"hello").unwrap();
        z[k] = b'j';
        assert!(unpack_zip(&z, &d).is_err());
    }

    #[test]
    fn crc_known_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }
}
