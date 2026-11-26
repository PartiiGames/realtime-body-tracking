//! Bubbles: a small body game. Bubbles rise from the bottom; pop them with your hands. Up to 4 players, each with
//! their own colour and score.
//!   cargo run --release --example bubbles --features camera,download
//! The first run downloads the body model (about 19 MB, sha256-checked) into your user cache. Camera frames stay on
//! this machine: only joints reach the game. Esc quits.
//! Headless (no window, no camera): `-- --headless <video.mov>` plays a video through the same game and prints scores.
//! The rules (spawning, hands, hits, scores) are in game.rs, tested without a window in tests/bubbles_game.rs.
#[allow(dead_code)]
mod game;

#[cfg(not(target_vendor = "apple"))]
fn main() {
    eprintln!("bubbles: camera capture (feature camera) is macOS/iOS only for now");
}

#[cfg(target_vendor = "apple")]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let pose = match load_pose() {
        Ok(p) => p,
        Err(e) => return eprintln!("bubbles: {e}"),
    };
    match &args[1..] {
        [flag, video] if flag == "--headless" => {
            if let Err(e) = app::headless(pose, video) {
                eprintln!("bubbles: {e}");
                std::process::exit(1);
            }
        }
        _ => macroquad::Window::new("Bubbles", app::play(pose)),
    }
}

/// Download the body model once (weights::ensure caches and checks it), then load it: GPU if it works, else CPU.
#[cfg(target_vendor = "apple")]
fn load_pose() -> Result<realtime_body_tracking::native::Pose, String> {
    use realtime_body_tracking::native::{Pose, PoseOpts};
    let dir = realtime_body_tracking::weights::ensure(None)?;
    let read = |n: &str| std::fs::read(dir.join(n)).map_err(|e| format!("{n}: {e}"));
    let spec = String::from_utf8(read("movenet_mp.spec.json")?).map_err(|e| e.to_string())?;
    pollster::block_on(Pose::new(&spec, &read("movenet_mp.safetensors")?, PoseOpts::default()))
}

#[cfg(target_vendor = "apple")]
mod app {
    use crate::game::{hands, Game, Pop, HAND_R, MAX_PLAYERS, MIN_CONF};
    use macroquad::prelude::*;
    use realtime_body_tracking::capture::{read_video, Camera, Facing, OwnedFrame};
    use realtime_body_tracking::native::{Person, Pose};
    use std::time::Duration;

    const COLOURS: [Color; MAX_PLAYERS] = [
        Color::new(1.0, 0.4, 0.4, 1.0),
        Color::new(0.3, 0.8, 1.0, 1.0),
        Color::new(1.0, 0.85, 0.2, 1.0),
        Color::new(0.5, 1.0, 0.4, 1.0),
    ];
    /// Bones as pairs of joint indices (skeleton::NAMES): shoulders, arms, torso, legs.
    const BONES: [(usize, usize); 12] =
        [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)];

    pub async fn play(mut pose: Pose) {
        request_new_screen_size(1280.0, 720.0);
        let cam = match Camera::start(Facing::Front, 1280, 720) {
            Ok(c) => c,
            Err(e) => return eprintln!("bubbles: camera: {e}"),
        };
        let (mut game, mut people, mut tex) = (None::<Game>, Vec::<Person>::new(), None::<Texture2D>);
        let (mut rgba, mut pops) = (Vec::new(), Vec::<(Pop, f32)>::new());
        while !is_key_pressed(KeyCode::Escape) {
            if let Some(f) = cam.next(Duration::ZERO) {
                // mirror: true is the selfie view, so "left_wrist" is the player's own left hand
                match pollster::block_on(pose.frame(&f.frame(true))) {
                    Ok(out) => people = out.people,
                    Err(e) => eprintln!("bubbles: pose: {e}"),
                }
                if game.is_none() {
                    game = Some(Game::new(f.width as f32 / f.height as f32, 7));
                }
                to_rgba(&f, &mut rgba);
                let t = tex.get_or_insert_with(|| Texture2D::from_rgba8(f.width as u16, f.height as u16, &rgba));
                t.update_from_bytes(f.width, f.height, &rgba);
                cam.recycle(f);
            }
            clear_background(BLACK);
            let Some(g) = game.as_mut() else {
                draw_text("waiting for the camera...", 40.0, 60.0, 40.0, WHITE);
                next_frame().await;
                continue;
            };
            let dt = get_frame_time().min(0.1);
            pops.extend(g.step(dt, &people).into_iter().map(|p| (p, 0.0)));
            // fit the camera frame in the window: s pixels per world unit (the frame is aspect x 1)
            let s = (screen_width() / g.aspect).min(screen_height());
            let (ox, oy) = ((screen_width() - g.aspect * s) / 2.0, (screen_height() - s) / 2.0);
            let px = |x: f32, y: f32| (ox + x * s, oy + y * s);
            if let Some(t) = &tex {
                let size = Some(vec2(g.aspect * s, s));
                draw_texture_ex(t, ox, oy, Color::new(1.0, 1.0, 1.0, 0.5), DrawTextureParams { dest_size: size, flip_x: true, ..Default::default() });
            }
            for b in &g.bubbles {
                let (x, y) = px(b.x, b.y);
                draw_circle(x, y, b.r * s, Color::new(0.6, 0.85, 1.0, 0.35));
                draw_circle_lines(x, y, b.r * s, 2.0, WHITE);
            }
            for p in &people {
                let Some(pl) = g.players.iter().find(|q| q.id == p.id) else { continue };
                let c = COLOURS[pl.slot];
                for (a, b) in BONES {
                    let (ja, jb) = (p.joints[a], p.joints[b]);
                    if ja[2] >= MIN_CONF && jb[2] >= MIN_CONF {
                        let ((x1, y1), (x2, y2)) = (px(ja[0] * g.aspect, ja[1]), px(jb[0] * g.aspect, jb[1]));
                        draw_line(x1, y1, x2, y2, 6.0, c);
                    }
                }
                for (hx, hy) in hands(p, g.aspect).into_iter().flatten() {
                    let (x, y) = px(hx, hy);
                    draw_circle(x, y, HAND_R * s, c);
                }
            }
            for (p, age) in &mut pops {
                *age += dt;
                let (x, y) = px(p.x, p.y);
                draw_circle_lines(x, y, (0.05 + *age * 0.3) * s, 4.0, COLOURS[p.slot]);
            }
            pops.retain(|(_, age)| *age < 0.3);
            for pl in &g.players {
                draw_text(&format!("P{} {}", pl.slot + 1, pl.score), 20.0 + pl.slot as f32 * 220.0, 50.0, 48.0, COLOURS[pl.slot]);
            }
            next_frame().await;
        }
    }

    /// The camera's BGRA rows (stride may be wider than the image) as tight RGBA for the texture.
    fn to_rgba(f: &OwnedFrame, out: &mut Vec<u8>) {
        out.clear();
        for row in f.px.chunks(f.stride as usize).take(f.height as usize) {
            for p in row[..f.width as usize * 4].chunks_exact(4) {
                out.extend_from_slice(&[p[2], p[1], p[0], 255]);
            }
        }
    }

    /// The same game on a video file, with no window and no camera: prints each pop and the final scores.
    pub fn headless(mut pose: Pose, video: &str) -> Result<(), String> {
        let (mut game, mut last_ms, mut frames, mut err) = (None::<Game>, 0.0, 0, None);
        read_video(video, 0, |f| {
            let out = match pollster::block_on(pose.frame(&f)) {
                Ok(o) => o,
                Err(e) => return err = Some(e),
            };
            let g = game.get_or_insert_with(|| Game::new(f.width as f32 / f.height as f32, 7));
            let dt = ((f.t_ms - last_ms) / 1000.0).clamp(0.0, 0.1) as f32;
            last_ms = f.t_ms;
            frames += 1;
            for p in g.step(dt, &out.people) {
                println!("{:.2}s: P{} popped a bubble ({} people in view)", f.t_ms / 1000.0, p.slot + 1, out.people.len());
            }
        })?;
        if let Some(e) = err {
            return Err(e);
        }
        let scores: Vec<String> = game.iter().flat_map(|g| &g.players).map(|p| format!("P{} {}", p.slot + 1, p.score)).collect();
        println!("{frames} frames; scores: {}", if scores.is_empty() { "nobody stayed in view".into() } else { scores.join(", ") });
        Ok(())
    }
}
