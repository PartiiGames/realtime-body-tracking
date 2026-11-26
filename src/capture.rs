//! Native camera (AVFoundation, macOS + iOS) and video-file frames for the pose addon. Feature `camera`.
//! The camera fills a ONE-SLOT mailbox: a frame arriving while the previous one is still unread replaces it (counted in
//! `dropped`), so pose always works on the newest frame and never queues up latency. Frames stay in this process.
//!   let cam = Camera::start(Facing::Front, 640, 480)?;
//!   while let Some(f) = cam.next(Duration::from_millis(500)) { let out = pose.frame(&f.frame(true)).await?; ... }
use crate::native::{Frame, PixelFormat};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

type Cb = extern "C" fn(*mut c_void, *const u8, u32, u32, u32, f64);
type VCb = extern "C" fn(*mut c_void, *const u8, u32, u32, u32, f64) -> c_int;
unsafe extern "C" {
    fn pc_camera_start(front: c_int, w: u32, h: u32, cb: Cb, ctx: *mut c_void, err: *mut c_char, n: c_int) -> *mut c_void;
    fn pc_camera_stop(h: *mut c_void);
    fn pc_video_read(path: *const c_char, max: u32, cb: VCb, ctx: *mut c_void, err: *mut c_char, n: c_int) -> c_int;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Facing {
    Front,
    Back,
}

/// A BGRA frame owned by the caller.
pub struct OwnedFrame {
    pub px: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub t_ms: f64,
    /// When the frame reached the mailbox (one clock for the camera and from_video): for host latency stats.
    pub at: Instant,
}

impl OwnedFrame {
    pub fn frame(&self, mirror: bool) -> Frame<'_> {
        Frame { px: &self.px, format: PixelFormat::Bgra8, width: self.width, height: self.height, stride: self.stride, t_ms: self.t_ms, mirror }
    }
}

#[derive(Default)]
struct Slot {
    frame: Option<OwnedFrame>,
    spare: Vec<Vec<u8>>,
    dropped: u64,
    frames: u64,
    stopped: bool,
}

struct Mailbox {
    m: Mutex<Slot>,
    cv: Condvar,
}

extern "C" fn on_camera(ctx: *mut c_void, px: *const u8, w: u32, h: u32, stride: u32, t_ms: f64) {
    if px.is_null() {
        return;
    }
    let mb = unsafe { &*(ctx as *const Mailbox) };
    let src = unsafe { std::slice::from_raw_parts(px, (stride as usize) * (h as usize)) };
    let mut s = mb.m.lock().unwrap();
    if s.stopped {
        return;
    }
    s.frames += 1;
    let mut buf = match s.frame.take() {
        Some(old) => {
            s.dropped += 1;
            old.px
        }
        None => s.spare.pop().unwrap_or_default(),
    };
    buf.clear();
    buf.extend_from_slice(src);
    s.frame = Some(OwnedFrame { px: buf, width: w, height: h, stride, t_ms, at: Instant::now() });
    mb.cv.notify_one();
}

fn err_str(b: &[c_char]) -> String {
    unsafe { CStr::from_ptr(b.as_ptr()) }.to_string_lossy().into_owned()
}

pub struct Camera {
    h: *mut c_void,
    mb: *const Mailbox,
    _keep: Arc<Mailbox>,
    video: Option<(Arc<std::sync::atomic::AtomicBool>, std::thread::JoinHandle<()>)>,
}

// The handle is only touched from the owner thread; the mailbox is Sync.
unsafe impl Send for Camera {}

impl Camera {
    /// Start the camera (asks for access when the OS hasn't yet: call only after Partii's own camera question).
    pub fn start(facing: Facing, width: u32, height: u32) -> Result<Camera, String> {
        let keep = Arc::new(Mailbox { m: Mutex::new(Slot::default()), cv: Condvar::new() });
        let mb = Arc::as_ptr(&keep);
        let mut err = [0 as c_char; 256];
        let h = unsafe { pc_camera_start((facing == Facing::Front) as c_int, width, height, on_camera, mb as *mut c_void, err.as_mut_ptr(), 256) };
        if h.is_null() {
            return Err(err_str(&err));
        }
        Ok(Camera { h, mb, _keep: keep, video: None })
    }

    /// A stand-in camera that plays a video file (mov/mp4) in real time, looping, into the same newest-frame
    /// mailbox: the whole host path (start, next, recycle, stop) runs with no camera, no OS prompt, no light. For
    /// headless tests and debug builds (e.g. a POSE_VIDEO env var in the host).
    pub fn from_video(path: &str) -> Result<Camera, String> {
        use std::sync::atomic::{AtomicBool, Ordering};
        read_video(path, 1, |_| {})?; // fail here, not on the thread, if it can't be read
        let keep = Arc::new(Mailbox { m: Mutex::new(Slot::default()), cv: Condvar::new() });
        let mb = Arc::as_ptr(&keep);
        let (stop, keep2, p) = (Arc::new(AtomicBool::new(false)), keep.clone(), path.to_string());
        let st = stop.clone();
        let th = std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            let mut base = 0.0f64;
            while !st.load(Ordering::Relaxed) {
                let mut last = 0.0f64;
                let r = read_video_while(&p, 0, |f| {
                    if st.load(Ordering::Relaxed) { return false; }
                    // pace to the file's timestamps
                    // pace to the file's timestamps, in short sleeps so stop() is quick
                    let due = Duration::from_secs_f64(((base + f.t_ms) / 1000.0).max(0.0));
                    while let Some(w) = due.checked_sub(t0.elapsed()) {
                        if st.load(Ordering::Relaxed) { return false; }
                        std::thread::sleep(w.min(Duration::from_millis(5)));
                    }
                    last = f.t_ms;
                    on_camera(Arc::as_ptr(&keep2) as *mut c_void, f.px.as_ptr(), f.width, f.height, f.stride, base + f.t_ms);
                    !st.load(Ordering::Relaxed)
                });
                if r.is_err() { break; }
                base += last + 33.3;
            }
        });
        Ok(Camera { h: std::ptr::null_mut(), mb, _keep: keep, video: Some((stop, th)) })
    }

    fn mailbox(&self) -> &Mailbox {
        unsafe { &*self.mb }
    }

    /// The newest frame, waiting up to `timeout`. None on timeout.
    pub fn next(&self, timeout: Duration) -> Option<OwnedFrame> {
        let mb = self.mailbox();
        let s = mb.m.lock().unwrap();
        let (mut s, _) = mb.cv.wait_timeout_while(s, timeout, |s| s.frame.is_none() && !s.stopped).unwrap();
        s.frame.take()
    }

    /// Give a frame's buffer back for reuse (optional; saves an allocation per frame).
    pub fn recycle(&self, f: OwnedFrame) {
        let mut s = self.mailbox().m.lock().unwrap();
        if s.spare.len() < 2 {
            s.spare.push(f.px);
        }
    }

    /// Stop the camera. Safe from any thread; returns only after the last frame callback has finished (the capture
    /// queue is drained). Dropping the Camera does the same.
    pub fn stop(self) {}

    /// (frames delivered by the camera, frames replaced before pose read them)
    pub fn counts(&self) -> (u64, u64) {
        let s = self.mailbox().m.lock().unwrap();
        (s.frames, s.dropped)
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        if let Some((stop, th)) = self.video.take() {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = th.join(); // the last frame callback has run
        }
        if !self.h.is_null() {
            unsafe { pc_camera_stop(self.h) }; // returns after the last callback
        }
        let mb = self.mailbox();
        mb.m.lock().unwrap().stopped = true;
        mb.cv.notify_all();
    }
}

extern "C" fn on_video(ctx: *mut c_void, px: *const u8, w: u32, h: u32, stride: u32, t_ms: f64) -> c_int {
    if px.is_null() {
        return 0;
    }
    let f = unsafe { &mut *(ctx as *mut &mut dyn FnMut(Frame) -> bool) };
    let src = unsafe { std::slice::from_raw_parts(px, (stride as usize) * (h as usize)) };
    (!f(Frame { px: src, format: PixelFormat::Bgra8, width: w, height: h, stride, t_ms, mirror: false })) as c_int
}

/// Decode a video file (mov/mp4) frame by frame as BGRA, in order, on this thread. `max` = 0: every frame.
pub fn read_video(path: &str, max: u32, mut f: impl FnMut(Frame)) -> Result<usize, String> {
    read_video_while(path, max, |fr| {
        f(fr);
        true
    })
}

/// Like read_video, but stops as soon as `f` returns false.
pub fn read_video_while(path: &str, max: u32, mut f: impl FnMut(Frame) -> bool) -> Result<usize, String> {
    let p = CString::new(path).map_err(|e| e.to_string())?;
    let mut dynf: &mut dyn FnMut(Frame) -> bool = &mut f;
    let mut err = [0 as c_char; 256];
    let n = unsafe { pc_video_read(p.as_ptr(), max, on_video, &mut dynf as *mut _ as *mut c_void, err.as_mut_ptr(), 256) };
    if n < 0 { Err(err_str(&err)) } else { Ok(n as usize) }
}
