# realtime-body-tracking

Real-time webcam body tracking (markerless mocap) for up to 4 people on the device, by Partii (https://partii.games), the place to make games together.

## Make a game in 5 minutes

**1. Run the example game** (macOS for now: camera capture is macOS/iOS). Bubbles rise; pop them with your hands, up
to 4 players with a colour and a score each:

```sh
git clone https://github.com/PartiiGames/realtime-body-tracking && cd realtime-body-tracking
cargo run --release --example bubbles --features camera,download
```

The first run downloads the body model (19 MB, each file checked against its sha256) into your user cache
(`~/Library/Caches/realtime-body-tracking`, `~/.cache/...` on Linux; `BODY_TRACKING_CACHE` overrides it). The game is
`examples/bubbles/main.rs` (window, camera, drawing; [macroquad](https://github.com/not-fl3/macroquad), MIT OR
Apache-2.0, a dev-dependency only) and `examples/bubbles/game.rs` (the rules, with no window: easy to test).

**2. Use it in your own game:**

```toml
[dependencies]
realtime-body-tracking = { version = "0.2.2", features = ["camera", "download"] }
pollster = "0.4"
```

```rust
use realtime_body_tracking::{capture::{Camera, Facing}, native::{Pose, PoseOpts}, weights};
use std::time::Duration;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = weights::ensure(None)?; // first run: downloads the model, sha256-checked, then cached
    let spec = std::fs::read_to_string(dir.join("movenet_mp.spec.json"))?;
    let w = std::fs::read(dir.join("movenet_mp.safetensors"))?;
    let mut pose = pollster::block_on(Pose::new(&spec, &w, PoseOpts::default()))?; // GPU, else CPU
    let cam = Camera::start(Facing::Front, 1280, 720)?;
    while let Some(f) = cam.next(Duration::from_millis(500)) {
        let out = pollster::block_on(pose.frame(&f.frame(true)))?; // true: selfie view
        for p in &out.people {
            let [x, y, conf] = p.joints[10]; // right wrist, 0..1 of the frame, y down
            if conf > 0.3 {
                println!("player {}: right hand at {x:.2}, {y:.2}", p.id);
            }
        }
        cam.recycle(f);
    }
    Ok(())
}
```

**3. The joints.** Each person has a tracking `id` (it stays with them while they're in view), a `score`, and 17
joints `[x, y, confidence]`, x and y in 0..1 of the frame, (0, 0) top left. The order (`skeleton::NAMES`):
0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear, 5 left_shoulder, 6 right_shoulder, 7 left_elbow,
8 right_elbow, 9 left_wrist, 10 right_wrist, 11 left_hip, 12 right_hip, 13 left_knee, 14 right_knee, 15 left_ankle,
16 right_ankle. With `mirror: true` (the selfie view) "left" is the player's own left. The wrist sits short of the
palm: for a hand, use `wrist + 0.3 * (wrist - elbow)`. Ignore joints under about 0.3 confidence. 3D joints in metres
are in feature `blaze` (below).

**4. Licence and privacy.** The code is MIT OR Apache-2.0; the model weights (Google's MoveNet, MediaPipe) are
Apache-2.0 (NOTICE): fine in games you sell. Everything runs on the device: camera frames never leave the process,
and only the model files are downloaded (no account, no token, nothing uploaded).

## More

MoveNet MultiPose on [burn](https://burn.dev), GPU (wgpu: Metal,
Vulkan, DX12, WebGPU) or CPU (flex), with stable tracking ids and One Euro smoothing. Frames in, joints out; images
never leave the process.

Open source so anyone can use it: burn (deep learning in Rust) on webgpu/wgpu, MoveNet MultiPose, BlazePose next.

## Use

```rust
use realtime_body_tracking::native::{files, Frame, PixelFormat, Pose, PoseOpts};

// The host downloads each file in files() (name, sha256, size) and refuses any other bytes.
let mut pose = pollster::block_on(Pose::new(&spec_json, &weights, PoseOpts::default()))?;   // Auto: GPU, else CPU
println!("{:?}", pose.info());   // backend, input side, warm-up timing

let f = Frame { px: &bgra, format: PixelFormat::Bgra8, width: 1280, height: 720, stride: 1280 * 4, t_ms, mirror: true };
let out = pollster::block_on(pose.frame(&f))?;   // PoseFrame { people: [Person { id, score, joints: [[x, y, conf]; 17] }], ms, .. }
let json = Pose::to_json(&out);   // what games get
```

- `PoseOpts { backend: Auto | Gpu | Cpu, side (0 = auto), min_score, warmup, max_people (default 4) }`.
- Joints: COCO-17 (`skeleton::NAMES`), x and y in 0..1 of the frame, y down, with a confidence. Ids stay with
  a person while they're in view.
- `capture` (feature `camera`, macOS/iOS): `Camera::start(Facing::Front, w, h)` or `Camera::from_video(path)`, a
  newest-frame mailbox (late frames are dropped, not queued), `next(timeout)`, `recycle`, `stop`.
- 3D (feature `blaze`): `pose.load_blaze(&spec, &weights)?`, then `pose.world(&frame, &out.people).await?` gives one
  `Option<Body3D>` per person (same order and ids): 33 BlazePose landmarks in metres, hip-centred, +x right, +y up,
  +z toward the camera, with visibility and image landmarks; all people in one batched forward. Weights:
  MediaPipe Pose Landmarker (Apache-2.0, see NOTICE), converted by tools/blaze_export.sh.
- `drive`: body-drive helpers (run in place, coarse head yaw, hands relative to the shoulders).

## Try it

```sh
cargo run --release --example quickstart -- <model dir> photo.png   # prints the people as JSON
```

## The model files
Two files (sizes and sha256 in `native::files()`): `movenet_mp.spec.json` (the op list) and
`movenet_mp.safetensors` (18.9 MB). Download them from Partii's model host (each URL is pinned by its sha256):

| File | sha256 | Bytes |
|---|---|---|
| [movenet_mp.safetensors](https://api.partii.games/v1/ai/body-tracking/2987df63dcfced0b57a18fb92ca3bd1bc684b1642bc230c53669f9af7f03aceb/movenet_mp.safetensors) | `2987df63dcfced0b57a18fb92ca3bd1bc684b1642bc230c53669f9af7f03aceb` | 18,909,080 |
| [movenet_mp.spec.json](https://api.partii.games/v1/ai/body-tracking/0ec9bfce8dd8bd780e7689a18302a4d428fd3a4cbc8e7b607ad314af450edc90/movenet_mp.spec.json) | `0ec9bfce8dd8bd780e7689a18302a4d428fd3a4cbc8e7b607ad314af450edc90` | 20,902 |

On Apple devices (feature `coreml`), the Core ML models run on the Neural Engine and leave the GPU to the game.
They are the same weights converted by `tools/coreml_ane.py pack` (reproducible: the same inputs give the same bytes),
one uncompressed zip per .mlpackage (`native::coreml_files()`), hosted the same way. After checking a zip's sha256,
`unpack::unpack_zip_file(zip, cache_dir)` unpacks it once (safe paths only, atomic) and returns the .mlpackage path:

| File | sha256 | Bytes |
|---|---|---|
| [movenet_mp.mlpackage.zip](https://api.partii.games/v1/ai/body-tracking/9b8e9f680c0ba1b59fd1fbd38d0ef3d8dc294a4b9762bb2f335e6ae6e5b5e59b/movenet_mp.mlpackage.zip) | `9b8e9f680c0ba1b59fd1fbd38d0ef3d8dc294a4b9762bb2f335e6ae6e5b5e59b` | 9,592,462 |
| [face_b1.mlpackage.zip](https://api.partii.games/v1/ai/body-tracking/87cef5c5c8862b548903b9629083b0d433b2b7b7cf687074bad0078f30efe5ad/face_b1.mlpackage.zip) | `87cef5c5c8862b548903b9629083b0d433b2b7b7cf687074bad0078f30efe5ad` | 2,607,762 |
| [face_b4.mlpackage.zip](https://api.partii.games/v1/ai/body-tracking/f4dc000e49a67e3b9829434427b6ed02d860d752b4a785524947ac5fa2e763de/face_b4.mlpackage.zip) | `f4dc000e49a67e3b9829434427b6ed02d860d752b4a785524947ac5fa2e763de` | 2,607,762 |
| [blaze_lite_b1.mlpackage.zip](https://api.partii.games/v1/ai/body-tracking/ab150ee10551e735dbda9fd1f881958c2a41608787f8784d524260b1e9bfac73/blaze_lite_b1.mlpackage.zip) | `ab150ee10551e735dbda9fd1f881958c2a41608787f8784d524260b1e9bfac73` | 2,789,890 |
| [blaze_lite_b4.mlpackage.zip](https://api.partii.games/v1/ai/body-tracking/eb3c6c1071f0c08e3c43353c3c6c4bd48ed6a979739ab9f07d58d6ddbc5e0823/blaze_lite_b4.mlpackage.zip) | `eb3c6c1071f0c08e3c43353c3c6c4bd48ed6a979739ab9f07d58d6ddbc5e0823` | 2,789,890 |

`native::coreml_files()` names the set for the device it runs on: the v2 files below on macOS 15 / iOS 18 or later,
else the v1 files above (`coreml_files_for(v2)` gives either). Unpack them into one directory and
`CoreMlModels::from_dir(dir, cache)` fills in the paths. v2 is the same weights, faster on the CPU side: the body model
takes the camera frame as an image (vImage letterbox into a pixel buffer, no float copy), and the face and BlazePose
models are multifunction packages (batch 1 and 4 in one file, weights stored once).

| File | sha256 | Bytes |
|---|---|---|
| [movenet_mp_v2.mlpackage.zip](https://api.partii.games/v1/ai/body-tracking/0f999e5a6ae586aad37071221cb8228ea428c1a4e26b2870521b50cccb8f600d/movenet_mp_v2.mlpackage.zip) | `0f999e5a6ae586aad37071221cb8228ea428c1a4e26b2870521b50cccb8f600d` | 9,592,750 |
| [face_v2.mlpackage.zip](https://api.partii.games/v1/ai/body-tracking/6b721bf857d93d6e98e6ea012cc108b0ce7dd65fdc3530756a69abe85a0fc941/face_v2.mlpackage.zip) | `6b721bf857d93d6e98e6ea012cc108b0ce7dd65fdc3530756a69abe85a0fc941` | 2,780,183 |
| [blaze_lite_v2.mlpackage.zip](https://api.partii.games/v1/ai/body-tracking/155fa853eaebe921bd67efd500e7c640a536399834ef92ee693207b0e2020a46/blaze_lite_v2.mlpackage.zip) | `155fa853eaebe921bd67efd500e7c640a536399834ef92ee693207b0e2020a46` | 2,904,015 |

Optional (v2 only, not in the default set; `native::coreml_files_opt_in(true)`): BlazePose heavy, 28.2 MB. Download it on
demand when a game asks for it, showing the size first. Its forward depth of arms and legs is near true where lite's
shrinks (reach: elbow 1.1 of true, lite 0.6), at about 1.0 ms per person on an M5's Neural Engine (lite 0.33). Pick it with
`CoreMlModels::with_blaze(dir, BlazeVariant::Heavy)`.

| File | sha256 | Bytes |
|---|---|---|
| [blaze_heavy_v2.mlpackage.zip](https://api.partii.games/v1/ai/body-tracking/128fea50b6c120c875be131b40d80f9d320795b3547bbf039a0ff62bfd5b8357/blaze_heavy_v2.mlpackage.zip) | `128fea50b6c120c875be131b40d80f9d320795b3547bbf039a0ff62bfd5b8357` | 28,197,417 |

Or make them yourself from Google's MoveNet MultiPose Lightning (Apache-2.0) with `tools/export.sh` (Python via uv:
TFLite to ONNX to spec + safetensors). Check the sha256 either way.

## Licence
MIT OR Apache-2.0, at your option (LICENSE-MIT, LICENSE-APACHE). The model weights are separate downloads with their
own licences: see NOTICE.

**Intended use.** Tracking players' bodies and head angles for games, AR and entertainment. Not for face recognition
or identification, surveillance, or life-critical decisions: the model cards (MoveNet, BlazePose GHUM 3D, MediaPipe
FaceMesh) rule those out. The face model is used for head angles only; this crate never computes or stores face
descriptors.

## Speed
Per frame (resize + model + decode + tracking + smoothing, 1280x720 BGRA in), `examples/pose_raw.rs`, p50 / p90 ms.
"Line-up" is four players side by side; the cost doesn't depend on how many people are in view.

| Device | Backend | Side | 1 person | line-up |
|---|---|---|---|---|
| RTX 3090 (driver 580) | wgpu Vulkan | 256 | 10.4 / 11.9 | 13.4 / 14.2 * |
| RTX 3090 | wgpu Vulkan | 192 | 10.5 / 11.6 | 10.6 / 11.8 |
| RTX 4090 (driver 595) | wgpu Vulkan | 256 | 15.6 / 20.1 | 14.9 / 18.1 |
| RTX 4090 | wgpu Vulkan | 192 | 12.6 / 17.2 | 12.2 / 15.5 |
| Apple M5 | wgpu Metal | 256 | 15 | |
| Threadripper PRO 5975WX, 13 threads | CPU (flex) | 192 | 30.9 / 40.3 | |
| EPYC 7452, 8 threads | CPU (flex) | 192 | 50.7 / 59.8 | 57.9 / 65.7 |

\* a different 3090 host (EPYC 7452) from the 1-person row (Threadripper). On a desktop GPU the frame is bound by
kernel dispatch and readback on the host CPU, not GPU compute: 192 and 256 cost about the same, and the 4090 hosts were
no faster than the 3090s.

GPU API off Apple: Vulkan (Windows: Vulkan, then DX12), never OpenGL; `BODY_TRACKING_GPU_API=vulkan|dx12` pins one.
wgpu's GL path loads libEGL, and with NVIDIA's driver the process then aborts at exit (libGLX_nvidia's destructor
frees through libEGL's `eglReleaseThread`). On Linux the NVIDIA Vulkan driver needs `libvulkan1 libx11-6 libxext6
libgl1` (libX11, libXext, libglvnd).
