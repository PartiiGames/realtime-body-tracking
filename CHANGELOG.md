# Changelog

## 0.2.1 (2026-11-26)

### Added
- Optional BlazePose heavy for the Core ML path (v2 set, macOS 15 / iOS 18): `native::coreml_files_opt_in(v2)` lists
  `blaze_heavy_v2.mlpackage.zip` (28.2 MB, hosted beside the others; not in the default set, so download it on demand),
  and `CoreMlModels::with_blaze(dir, BlazeVariant::Heavy)` picks it. Forward depth near true where lite shrinks it
  (reach: elbow 1.1 of true, lite 0.6); about 1.0 ms per person on an M5's Neural Engine (lite 0.33). Same results as
  the TFLite model within fp16 (world joints 1.6 mm p50 on real frames).
- `native::BlazeVariant` (`Lite`, the default, and `Heavy`).

## 0.2.0 (2026-11-25)

Faster Core ML (Apple Neural Engine) path: 4 people (body, 4 heads, 4 BlazePose 3D bodies) in about 5 ms per frame
on an M5, down from about 10 ms, with the same results as the GPU path (PCK 1.0; 3D joints 0.7 mm p50).

### Changed (why this is 0.2.0)
- `native::coreml_files()` now returns the files for the device it runs on: the new v2 set on macOS 15 / iOS 18 or
  later, else the v1 set as before. The signature is unchanged, but on newer systems the list differs (3 files
  instead of 5). If you built `CoreMlModels` by hand from the v1 file names, use `CoreMlModels::from_dir` instead,
  or `coreml_files_for(false)` to keep v1.

### Added
- v2 Core ML models (same weights, Apache-2.0), hosted beside v1: `movenet_mp_v2` takes the camera frame directly
  as an image (letterboxed by vImage into a pixel buffer, with no float copy), and `face_v2` / `blaze_lite_v2` are
  multifunction packages (batch 1 and 4 in one file, weights stored once).
- `native::coreml_files_for(v2)`, `native::coreml_v2_supported()`, `CoreMlModels::from_files` and
  `CoreMlModels::from_dir`.
- `Pose::heads_and_world`: head angles and 3D bodies in one call. On the Neural Engine, the face and BlazePose nets
  run on two threads at once (about 0.8 ms faster for 4 people), with results identical to `heads` then `world`.

### Improved
- Crops for the Core ML face and BlazePose nets are sampled straight into the model's input planes, one crop per
  thread: about 0.55 ms for 4 crops, down from 2.3 to 3.4 ms.

## 0.1.0 (2026-11-25)

First release.
