//! Pose back-off: keep the game's frame rate when pose and the game share the GPU (or the CPU).
//! The host feeds the game's frame times (requestAnimationFrame deltas, or the runtime's own frame stats) with
//! `game_frame`; the camera loop asks `due` before each pose frame and reports `pose_done` after it. When the game's
//! recent frame time (p90 over a short window) stays above its budget, pose steps down a ladder; when the game has had
//! clear headroom for longer, it steps back up. The budget is 4 people at 30 Hz (body + a face crop
//! per person); the first rungs update faces less often (30 -> 15 -> 10 Hz) and only then lower the body rate
//! (30 -> 20 -> 15 Hz at 256 px, then 192 px, then 10 Hz).
//! Hysteresis: separate over/under thresholds, a short dwell to step down, a longer one to step up, and after
//! each step a cool-down while the game's frame times settle. No clocks inside: every call takes the host's time
//! in ms, so it is deterministic and testable.
//!   let mut g = Governor::new(GovCfg::for_fps(60.0));
//!   on every game frame:        g.game_frame(now_ms, frame_ms);
//!   on every camera frame:      if g.due(now_ms) { pose.set_side(g.level().side); run body;
//!                                   if g.due_face(now_ms) { run the face crops } g.pose_done(now_ms, ms) }
//! Pose work also runs at a lower priority (see `lower_this_thread`) and through a newest-frame mailbox, so a late
//! pose frame is dropped rather than queued.

/// One rung of the ladder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    /// Body (MoveNet) rate.
    pub hz: f32,
    /// Model input side (multiple of 32).
    pub side: u32,
    /// Face-landmark rate (all people's crops in one batch), <= hz.
    pub face_hz: f32,
}

#[derive(Clone, Debug)]
pub struct GovCfg {
    /// The game's frame budget, ms (16.67 at 60 fps).
    pub budget_ms: f32,
    /// Step down when p90 > budget * over ...
    pub over: f32,
    /// ... step up only when p90 < budget * under.
    pub under: f32,
    /// Game frames in the p90 window.
    pub window: usize,
    /// How long the game must be over budget before a step down, ms.
    pub down_after_ms: f64,
    /// How long the game must have headroom before a step up, ms.
    pub up_after_ms: f64,
    /// After any step, ignore the window for this long (its frames came from the old level), ms.
    pub cooldown_ms: f64,
    /// If pose itself takes longer than this fraction of its period, step down too (CPU-bound phone).
    pub pose_busy_max: f32,
    /// Ladder, best first.
    pub levels: Vec<Level>,
}

impl GovCfg {
    pub fn for_fps(fps: f32) -> GovCfg {
        GovCfg {
            budget_ms: 1000.0 / fps,
            over: 1.08,
            under: 0.85,
            window: 30,
            down_after_ms: 300.0,
            up_after_ms: 3000.0,
            cooldown_ms: 700.0,
            pose_busy_max: 0.8,
            levels: vec![
                Level { hz: 30.0, side: 256, face_hz: 30.0 },
                Level { hz: 30.0, side: 256, face_hz: 15.0 },
                Level { hz: 30.0, side: 256, face_hz: 10.0 },
                Level { hz: 20.0, side: 256, face_hz: 10.0 },
                Level { hz: 15.0, side: 256, face_hz: 7.5 },
                Level { hz: 15.0, side: 192, face_hz: 5.0 },
                Level { hz: 10.0, side: 192, face_hz: 5.0 },
            ],
        }
    }
}

impl Default for GovCfg {
    fn default() -> Self {
        GovCfg::for_fps(60.0)
    }
}

/// Why the level last changed (for the host's telemetry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Start,
    GameOverBudget,
    PoseTooSlow,
    Headroom,
}

#[derive(Clone, Debug)]
pub struct Governor {
    cfg: GovCfg,
    level: usize,
    frames: Vec<f32>,
    head: usize,
    filled: usize,
    over_since: Option<f64>,
    under_since: Option<f64>,
    changed_at: f64,
    next_pose: f64,
    next_face: f64,
    pose_ms: Option<f32>,
    /// (time, new level index, reason) of every change, newest last; capped.
    pub changes: Vec<(f64, usize, Reason)>,
}

impl Governor {
    pub fn new(cfg: GovCfg) -> Governor {
        assert!(!cfg.levels.is_empty() && cfg.window > 0 && cfg.under < cfg.over);
        let w = cfg.window;
        Governor {
            cfg,
            level: 0,
            frames: vec![0.0; w],
            head: 0,
            filled: 0,
            over_since: None,
            under_since: None,
            changed_at: f64::NEG_INFINITY,
            next_pose: f64::NEG_INFINITY,
            next_face: f64::NEG_INFINITY,
            pose_ms: None,
            changes: vec![(0.0, 0, Reason::Start)],
        }
    }

    pub fn level(&self) -> Level {
        self.cfg.levels[self.level]
    }

    pub fn level_index(&self) -> usize {
        self.level
    }

    /// p90 of the game's frame times in the window (None until it is full).
    pub fn game_p90(&self) -> Option<f32> {
        if self.filled < self.cfg.window {
            return None;
        }
        let mut v = self.frames.clone();
        v.sort_by(|a, b| a.total_cmp(b));
        Some(v[((v.len() - 1) as f32 * 0.9).round() as usize])
    }

    fn set(&mut self, t: f64, l: usize, why: Reason) {
        if l == self.level {
            return;
        }
        self.level = l;
        self.changed_at = t;
        self.over_since = None;
        self.under_since = None;
        // the window's frames were made at the old level: start it again
        self.filled = 0;
        self.head = 0;
        if self.changes.len() >= 64 {
            self.changes.remove(0);
        }
        self.changes.push((t, l, why));
    }

    /// The game finished a frame at `t_ms` that took `frame_ms` (rAF delta or the runtime's frame time).
    pub fn game_frame(&mut self, t_ms: f64, frame_ms: f32) {
        if !(frame_ms.is_finite() && frame_ms > 0.0) {
            return;
        }
        // one hitch (a tab switch, a GC) can be 100s of ms: clamp so it counts as one bad frame, not a long stall
        let f = frame_ms.min(self.cfg.budget_ms * 4.0);
        self.frames[self.head] = f;
        self.head = (self.head + 1) % self.cfg.window;
        self.filled = (self.filled + 1).min(self.cfg.window);
        self.decide(t_ms);
    }

    fn decide(&mut self, t: f64) {
        if t - self.changed_at < self.cfg.cooldown_ms {
            return;
        }
        let Some(p90) = self.game_p90() else { return };
        let (hi, lo) = (self.cfg.budget_ms * self.cfg.over, self.cfg.budget_ms * self.cfg.under);
        if p90 > hi {
            self.under_since = None;
            let s = *self.over_since.get_or_insert(t);
            if t - s >= self.cfg.down_after_ms && self.level + 1 < self.cfg.levels.len() {
                self.set(t, self.level + 1, Reason::GameOverBudget);
            }
        } else if p90 < lo {
            self.over_since = None;
            let s = *self.under_since.get_or_insert(t);
            if t - s >= self.cfg.up_after_ms && self.level > 0 {
                let pose_ok = self.pose_fits(self.level - 1);
                if pose_ok {
                    self.set(t, self.level - 1, Reason::Headroom);
                }
            }
        } else {
            // in the dead band: neither timer runs
            self.over_since = None;
            self.under_since = None;
        }
    }

    fn pose_fits(&self, l: usize) -> bool {
        match self.pose_ms {
            None => true,
            Some(ms) => {
                let lv = self.cfg.levels[l];
                // a bigger side costs about (side ratio)^2 more
                let scale = (lv.side as f32 / self.level().side as f32).powi(2);
                ms * scale <= self.cfg.pose_busy_max * 1000.0 / lv.hz
            }
        }
    }

    /// Should the camera loop run pose on a frame arriving at `t_ms`? Rate-limits to the level's Hz; frames in
    /// between are dropped (the mailbox keeps only the newest).
    pub fn due(&mut self, t_ms: f64) -> bool {
        let hz = self.level().hz;
        tick(&mut self.next_pose, t_ms, hz)
    }

    /// After a body frame at `t_ms`: also run the face crops this time? Rate-limits faces to the level's face_hz.
    pub fn due_face(&mut self, t_ms: f64) -> bool {
        let hz = self.level().face_hz;
        tick(&mut self.next_face, t_ms, hz)
    }

    /// A pose frame finished at `t_ms` after `pose_ms` of work. Pose slower than its own period steps down too.
    pub fn pose_done(&mut self, t_ms: f64, pose_ms: f32) {
        let a = 0.2;
        self.pose_ms = Some(match self.pose_ms { None => pose_ms, Some(m) => m + a * (pose_ms - m) });
        let period = 1000.0 / self.level().hz;
        if self.pose_ms.unwrap() > self.cfg.pose_busy_max * period
            && t_ms - self.changed_at >= self.cfg.cooldown_ms
            && self.level + 1 < self.cfg.levels.len()
        {
            self.set(t_ms, self.level + 1, Reason::PoseTooSlow);
        }
    }
}

/// A rate gate: true when `t_ms` reaches `next`, which then moves one period on (no catch-up bursts: from now if we
/// fell behind). Half a ms of slack for camera timestamp jitter.
fn tick(next: &mut f64, t_ms: f64, hz: f32) -> bool {
    if t_ms + 0.5 < *next {
        return false;
    }
    let period = 1000.0 / hz as f64;
    *next = if next.is_finite() && t_ms - *next < period { *next + period } else { t_ms + period };
    true
}

/// Run this thread's GPU submits and CPU work below the game's: QoS utility on Apple (the game's render thread is
/// user-interactive), nice +10 elsewhere. Metal has no per-command-queue priority in its public API; command buffers
/// from a lower-QoS thread are scheduled behind the foreground app's, which is the lever available (and wgpu exposes
/// no queue priority either). Returns false if the OS refused.
pub fn lower_this_thread() -> bool {
    #[cfg(target_vendor = "apple")]
    {
        // <pthread/qos.h>: QOS_CLASS_UTILITY = 0x11
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos: u32, rel: i32) -> i32;
        }
        unsafe { pthread_set_qos_class_self_np(0x11, 0) == 0 }
    }
    #[cfg(all(unix, not(target_vendor = "apple")))]
    {
        unsafe extern "C" {
            fn nice(inc: i32) -> i32;
        }
        unsafe { nice(10) != -1 }
    }
    #[cfg(not(unix))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed `secs` of game frames at `ms` each, from `t`; returns the end time.
    fn feed(g: &mut Governor, t: f64, secs: f64, ms: f32) -> f64 {
        let mut t = t;
        let end = t + secs * 1000.0;
        while t < end {
            t += ms as f64;
            g.game_frame(t, ms);
        }
        t
    }

    #[test]
    fn steady_game_under_budget_keeps_the_top_level() {
        let mut g = Governor::new(GovCfg::for_fps(60.0));
        feed(&mut g, 0.0, 10.0, 16.7);
        assert_eq!(g.level_index(), 0);
        assert_eq!(g.changes.len(), 1);
    }

    #[test]
    fn over_budget_steps_down_one_rung_per_dwell_and_cooldown() {
        let mut g = Governor::new(GovCfg::for_fps(60.0));
        let t = feed(&mut g, 0.0, 1.0, 16.7);
        // the game drops to ~45 fps
        let t2 = feed(&mut g, t, 0.9, 22.0);
        assert_eq!(g.level_index(), 1, "first step after window + dwell");
        assert_eq!(g.changes.last().unwrap().2, Reason::GameOverBudget);
        assert_eq!(g.level().hz, 30.0, "faces go first: the body rate is kept");
        feed(&mut g, t2, 12.0, 22.0);
        assert_eq!(g.level_index(), 6, "keeps stepping while still over");
        assert_eq!(g.level(), Level { hz: 10.0, side: 192, face_hz: 5.0 });
    }

    #[test]
    fn a_single_hitch_does_not_step_down() {
        let mut g = Governor::new(GovCfg::for_fps(60.0));
        let mut t = feed(&mut g, 0.0, 1.0, 16.7);
        t += 250.0;
        g.game_frame(t, 250.0);
        feed(&mut g, t, 5.0, 16.7);
        assert_eq!(g.level_index(), 0);
    }

    #[test]
    fn recovers_with_hysteresis() {
        let mut g = Governor::new(GovCfg::for_fps(60.0));
        let mut t = feed(&mut g, 0.0, 1.0, 16.7);
        t = feed(&mut g, t, 3.0, 25.0);
        let low = g.level_index();
        assert!(low >= 2);
        // in the dead band (between 0.85 and 1.08 of budget): stays put however long
        t = feed(&mut g, t, 10.0, 16.7);
        assert_eq!(g.level_index(), low, "16.7 ms at 60 fps is inside the band: no recovery");
        // clear headroom: one step per up_after (3 s) + cooldown
        t = feed(&mut g, t, 2.5, 12.0);
        assert_eq!(g.level_index(), low, "not before up_after");
        t = feed(&mut g, t, 1.5, 12.0);
        assert_eq!(g.level_index(), low - 1);
        feed(&mut g, t, 30.0, 12.0);
        assert_eq!(g.level_index(), 0);
        assert_eq!(g.changes.last().unwrap().2, Reason::Headroom);
    }

    #[test]
    fn no_oscillation_when_pose_causes_the_overrun() {
        // a toy model: the game takes 14 ms + 3 ms per (body Hz / 30) + 2.4 ms per (face Hz / 30) of contention
        let mut g = Governor::new(GovCfg::for_fps(60.0));
        let mut t = 0.0;
        for _ in 0..(60 * 60) {
            let l = g.level();
            let ms = 14.0 + 3.0 * l.hz / 30.0 + 2.4 * l.face_hz / 30.0;
            t += ms as f64;
            g.game_frame(t, ms);
        }
        // faces 30 Hz -> 19.4 ms, 15 Hz -> 18.2 (both over 18.0), 10 Hz -> 17.8 (in the band): body stays at 30 Hz,
        // two changes, no flapping
        assert_eq!(g.level(), Level { hz: 30.0, side: 256, face_hz: 10.0 });
        assert_eq!(g.changes.len(), 3);
    }

    #[test]
    fn due_rate_limits_to_the_level() {
        let mut g = Governor::new(GovCfg::for_fps(60.0));
        // camera at 60 Hz, level 30 Hz: every other frame
        let n = (0..60).filter(|i| g.due(*i as f64 * 16.667)).count();
        assert!((29..=31).contains(&n), "{n}");
        // a long gap does not cause a burst afterwards
        let mut k = 0;
        for i in 0..10 {
            if g.due(5000.0 + i as f64 * 16.667) {
                k += 1;
            }
        }
        assert!(k <= 6, "{k}");
    }

    #[test]
    fn faces_run_at_their_own_rate() {
        let mut g = Governor::new(GovCfg::for_fps(60.0));
        let mut t = feed(&mut g, 0.0, 1.0, 16.7);
        t = feed(&mut g, t, 0.9, 22.0);
        assert_eq!(g.level(), Level { hz: 30.0, side: 256, face_hz: 15.0 });
        // camera at 30 Hz for 2 s: 60 body frames, 30 face batches
        let (mut body, mut faces) = (0, 0);
        for i in 0..60 {
            let ti = t + i as f64 * 33.334;
            if g.due(ti) {
                body += 1;
                if g.due_face(ti) {
                    faces += 1;
                }
            }
        }
        assert!((59..=60).contains(&body), "{body}");
        assert!((29..=31).contains(&faces), "{faces}");
    }

    #[test]
    fn slow_pose_steps_down_and_blocks_recovery() {
        let mut g = Governor::new(GovCfg::for_fps(60.0));
        // pose takes 30 ms per frame: more than 0.8 x 33 ms at 30 Hz
        for i in 0..10 {
            g.pose_done(1000.0 + i as f64 * 33.0, 30.0);
        }
        assert_eq!(g.level_index(), 1);
        assert_eq!(g.changes.last().unwrap().2, Reason::PoseTooSlow);
        // lots of game headroom, but 30 Hz would not fit pose: no step back up to 0
        feed(&mut g, 2000.0, 20.0, 10.0);
        assert_eq!(g.level_index(), 1);
    }

    #[test]
    fn bad_input_is_ignored() {
        let mut g = Governor::new(GovCfg::for_fps(60.0));
        g.game_frame(1.0, f32::NAN);
        g.game_frame(2.0, -3.0);
        g.game_frame(3.0, 0.0);
        assert_eq!(g.game_p90(), None);
    }

    #[test]
    fn lowering_the_thread_works() {
        // on its own thread so the test runner's thread keeps its priority
        assert!(std::thread::spawn(lower_this_thread).join().unwrap());
    }
}
