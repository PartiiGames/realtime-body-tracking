// Camera capture (AVCaptureSession) and video-file decode (AVAssetReader) as BGRA frames, for the pose addon on macOS
// and iOS. Plain C API (capture.rs). Frames go to a callback on AVFoundation's serial queue; late frames are discarded
// by AVFoundation. No UI, no preview layer: the image never goes anywhere but the callback. ARC (-fobjc-arc).
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#include <stdint.h>
#include <string.h>

typedef void (*pc_frame_cb)(void *ctx, const uint8_t *bgra, uint32_t w, uint32_t h, uint32_t stride, double t_ms);
// video frames: return nonzero to stop reading
typedef int (*pc_video_cb)(void *ctx, const uint8_t *bgra, uint32_t w, uint32_t h, uint32_t stride, double t_ms);

static void pc_err(char *err, int n, NSString *s) {
  if (err && n > 0) { strncpy(err, s.UTF8String ?: "error", (size_t)n - 1); err[n - 1] = 0; }
}

static void pc_emit(CMSampleBufferRef sb, pc_frame_cb cb, void *ctx) {
  CVImageBufferRef ib = CMSampleBufferGetImageBuffer(sb);
  if (!ib) return;
  CMTime pts = CMSampleBufferGetPresentationTimeStamp(sb);
  double t_ms = CMTIME_IS_VALID(pts) ? CMTimeGetSeconds(pts) * 1000.0 : 0.0;
  CVPixelBufferLockBaseAddress(ib, kCVPixelBufferLock_ReadOnly);
  cb(ctx, (const uint8_t *)CVPixelBufferGetBaseAddress(ib), (uint32_t)CVPixelBufferGetWidth(ib), (uint32_t)CVPixelBufferGetHeight(ib),
     (uint32_t)CVPixelBufferGetBytesPerRow(ib), t_ms);
  CVPixelBufferUnlockBaseAddress(ib, kCVPixelBufferLock_ReadOnly);
}

@interface PCCapture : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property(nonatomic, strong) AVCaptureSession *session;
@property(nonatomic, strong) dispatch_queue_t queue;
@property(nonatomic) pc_frame_cb cb;
@property(nonatomic) void *ctx;
@end

@implementation PCCapture
- (void)captureOutput:(AVCaptureOutput *)o didOutputSampleBuffer:(CMSampleBufferRef)sb fromConnection:(AVCaptureConnection *)c {
  pc_emit(sb, self.cb, self.ctx);
}
@end

// Returns an owned handle (pc_camera_stop frees it) or NULL with err set. Asks for camera access if undetermined (the
// OS prompt: only from the app, after Partii's own question). want_w/h: preferred size (0 = 640x480 class).
void *pc_camera_start(int front, uint32_t want_w, uint32_t want_h, pc_frame_cb cb, void *ctx, char *err, int errlen) {
  @autoreleasepool {
    AVAuthorizationStatus st = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
    if (st == AVAuthorizationStatusNotDetermined) {
      dispatch_semaphore_t sem = dispatch_semaphore_create(0);
      __block BOOL ok = NO;
      [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo completionHandler:^(BOOL g) { ok = g; dispatch_semaphore_signal(sem); }];
      dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 120 * NSEC_PER_SEC));
      if (!ok) { pc_err(err, errlen, @"camera access not granted"); return NULL; }
    } else if (st != AVAuthorizationStatusAuthorized) {
      pc_err(err, errlen, @"camera access denied"); return NULL;
    }
    AVCaptureDevicePosition pos = front ? AVCaptureDevicePositionFront : AVCaptureDevicePositionBack;
    AVCaptureDevice *dev = [AVCaptureDevice defaultDeviceWithDeviceType:AVCaptureDeviceTypeBuiltInWideAngleCamera mediaType:AVMediaTypeVideo position:pos];
#if TARGET_OS_OSX
    if (!dev) dev = [AVCaptureDevice defaultDeviceWithMediaType:AVMediaTypeVideo];  // a Mac's one camera reports Unspecified
#endif
    if (!dev) { pc_err(err, errlen, front ? @"no front camera" : @"no back camera"); return NULL; }
    NSError *e = nil;
    AVCaptureDeviceInput *in = [AVCaptureDeviceInput deviceInputWithDevice:dev error:&e];
    if (!in) { pc_err(err, errlen, e.localizedDescription ?: @"camera input failed"); return NULL; }
    PCCapture *c = [PCCapture new];
    c.cb = cb; c.ctx = ctx;
    c.queue = dispatch_queue_create("partii.pose.camera", DISPATCH_QUEUE_SERIAL);
    c.session = [AVCaptureSession new];
    [c.session beginConfiguration];
    uint32_t big = want_w > want_h ? want_w : want_h;
    NSString *preset = big > 960 ? AVCaptureSessionPreset1280x720 : AVCaptureSessionPreset640x480;
    if ([c.session canSetSessionPreset:preset]) c.session.sessionPreset = preset;
    if (![c.session canAddInput:in]) { pc_err(err, errlen, @"cannot add camera input"); return NULL; }
    [c.session addInput:in];
    AVCaptureVideoDataOutput *out = [AVCaptureVideoDataOutput new];
    out.videoSettings = @{(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)};
    out.alwaysDiscardsLateVideoFrames = YES;
    [out setSampleBufferDelegate:c queue:c.queue];
    if (![c.session canAddOutput:out]) { pc_err(err, errlen, @"cannot add video output"); return NULL; }
    [c.session addOutput:out];
    AVCaptureConnection *conn = [out connectionWithMediaType:AVMediaTypeVideo];
#if TARGET_OS_IOS
    // frames upright for a phone held in portrait (the dance-game pose); mirroring is done on the joints, not pixels
    if (@available(iOS 17.0, *)) { if ([conn isVideoRotationAngleSupported:90]) conn.videoRotationAngle = 90; }
#endif
    if (conn.isVideoMirroringSupported) { conn.automaticallyAdjustsVideoMirroring = NO; conn.videoMirrored = NO; }
    [c.session commitConfiguration];
    [c.session startRunning];
    return (__bridge_retained void *)c;
  }
}

void pc_camera_stop(void *h) {
  if (!h) return;
  PCCapture *c = (__bridge_transfer PCCapture *)h;
  [c.session stopRunning];
  dispatch_sync(c.queue, ^{});  // no callback runs after this returns
}

// Decode a video file's frames as BGRA, in order, synchronously on the calling thread (bench / tests: no camera, no
// prompt). Returns the frame count, or -1 with err set.
int pc_video_read(const char *path, uint32_t max_frames, pc_video_cb cb, void *ctx, char *err, int errlen) {
  @autoreleasepool {
    AVURLAsset *a = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(path)] options:nil];
    NSError *e = nil;
    AVAssetReader *r = [AVAssetReader assetReaderWithAsset:a error:&e];
    if (!r) { pc_err(err, errlen, e.localizedDescription ?: @"reader failed"); return -1; }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    AVAssetTrack *t = [a tracksWithMediaType:AVMediaTypeVideo].firstObject;
#pragma clang diagnostic pop
    if (!t) { pc_err(err, errlen, @"no video track"); return -1; }
    AVAssetReaderTrackOutput *o = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:t
        outputSettings:@{(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)}];
    o.alwaysCopiesSampleData = NO;
    [r addOutput:o];
    if (![r startReading]) { pc_err(err, errlen, r.error.localizedDescription ?: @"startReading failed"); return -1; }
    int n = 0;
    while (max_frames == 0 || (uint32_t)n < max_frames) {
      @autoreleasepool {
        CMSampleBufferRef sb = [o copyNextSampleBuffer];
        if (!sb) break;
        int stop = 0;
        CVImageBufferRef ib = CMSampleBufferGetImageBuffer(sb);
        if (ib) {
          CMTime pts = CMSampleBufferGetPresentationTimeStamp(sb);
          double t_ms = CMTIME_IS_VALID(pts) ? CMTimeGetSeconds(pts) * 1000.0 : 0.0;
          CVPixelBufferLockBaseAddress(ib, kCVPixelBufferLock_ReadOnly);
          stop = cb(ctx, (const uint8_t *)CVPixelBufferGetBaseAddress(ib), (uint32_t)CVPixelBufferGetWidth(ib), (uint32_t)CVPixelBufferGetHeight(ib),
                    (uint32_t)CVPixelBufferGetBytesPerRow(ib), t_ms);
          CVPixelBufferUnlockBaseAddress(ib, kCVPixelBufferLock_ReadOnly);
        }
        CFRelease(sb);
        n++;
        if (stop) break;
      }
    }
    if (r.status == AVAssetReaderStatusFailed) { pc_err(err, errlen, r.error.localizedDescription ?: @"read failed"); return -1; }
    [r cancelReading];
    return n;
  }
}
