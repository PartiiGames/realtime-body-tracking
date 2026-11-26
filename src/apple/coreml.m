// Core ML shim (feature `coreml`, macOS 14+ / iOS 17+): load a model (an .mlpackage is compiled once to .mlmodelc in a
// cache dir), describe its input, and run it on
//   - a float32 tensor (pc_ml_predict), or
//   - a BGRA/RGBA camera frame letterboxed by vImage into a reused IOSurface-backed CVPixelBuffer, for a model whose
//     input is an image (pc_ml_predict_frame): no float copy on our side, Core ML converts the pixels;
// and copy float outputs out (any strides, Float32 or Float16). Crop helpers for the per-person models: an affine warp
// of the frame into 256 x 256 BGRA crops (vImage) and u8 -> f32 (vDSP).
// Compute units: 0 = CPU and Neural Engine, 1 = CPU only, 2 = CPU and GPU, 3 = all.
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <string.h>

static void set_err(char *err, int n, NSString *s) {
    if (err && n > 0) {
        strncpy(err, s.UTF8String ? s.UTF8String : "error", (size_t)n - 1);
        err[n - 1] = 0;
    }
}

@interface PCModel : NSObject
@property(nonatomic, strong) MLModel *m;
@property(nonatomic) CVPixelBufferRef pb;  // the image input, reused
@end
@implementation PCModel
- (void)dealloc {
    if (_pb) CVPixelBufferRelease(_pb);
}
@end

// fn: a function of a multifunction package (macOS 15 / iOS 18), or NULL for the default.
// 1 when this OS loads multifunction Core ML packages (MLModelConfiguration.functionName: macOS 15 / iOS 18).
int pc_ml_multifunction(void) {
    if (@available(macOS 15.0, iOS 18.0, *)) return 1;
    return 0;
}

void *pc_ml_load(const char *path, const char *cache_dir, int units, const char *fn, char *err, int n) {
    @autoreleasepool {
        NSString *p = [NSString stringWithUTF8String:path];
        NSURL *url = [NSURL fileURLWithPath:p];
        NSError *e = nil;
        if (![p hasSuffix:@".mlmodelc"]) {
            // compile once: <cache>/<name>.mlmodelc (Core ML specialises it for the ANE on first load and caches that)
            NSString *name = [[p lastPathComponent] stringByDeletingPathExtension];
            NSString *dir = cache_dir ? [NSString stringWithUTF8String:cache_dir] : [p stringByDeletingLastPathComponent];
            NSString *dst = [[dir stringByAppendingPathComponent:name] stringByAppendingPathExtension:@"mlmodelc"];
            NSFileManager *fm = NSFileManager.defaultManager;
            if (![fm fileExistsAtPath:dst]) {
                NSURL *tmp = [MLModel compileModelAtURL:url error:&e];
                if (!tmp) { set_err(err, n, [NSString stringWithFormat:@"compile: %@", e]); return NULL; }
                [fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
                NSString *part = [dst stringByAppendingString:@".part"];
                [fm removeItemAtPath:part error:nil];
                if (![fm moveItemAtURL:tmp toURL:[NSURL fileURLWithPath:part] error:&e] ||
                    ![fm moveItemAtPath:part toPath:dst error:&e]) {
                    set_err(err, n, [NSString stringWithFormat:@"cache: %@", e]);
                    return NULL;
                }
            }
            url = [NSURL fileURLWithPath:dst];
        }
        MLModelConfiguration *cfg = [MLModelConfiguration new];
        MLComputeUnits u[] = {MLComputeUnitsCPUAndNeuralEngine, MLComputeUnitsCPUOnly, MLComputeUnitsCPUAndGPU, MLComputeUnitsAll};
        cfg.computeUnits = u[(units >= 0 && units <= 3) ? units : 0];
        if (fn) {
            if (@available(macOS 15.0, iOS 18.0, *)) {
                cfg.functionName = [NSString stringWithUTF8String:fn];
            } else {
                set_err(err, n, @"multifunction models need macOS 15 / iOS 18");
                return NULL;
            }
        }
        MLModel *m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&e];
        if (!m) { set_err(err, n, [NSString stringWithFormat:@"load: %@", e]); return NULL; }
        PCModel *pm = [PCModel new];
        pm.m = m;
        return (__bridge_retained void *)pm;
    }
}

void pc_ml_free(void *h) {
    if (h) { PCModel *m = (__bridge_transfer PCModel *)h; (void)m; }
}

// The input `name`: is_image (1 = image, 0 = multiarray), its (default) shape, and for an enumerated-shape multiarray
// each allowed first dimension (batches; nb = how many). Image: shape = [height, width]. Returns 0, or -1.
int pc_ml_input_info(void *h, const char *name, int *is_image, long *shape, int *rank, long *batches, int *nb) {
    @autoreleasepool {
        PCModel *pm = (__bridge PCModel *)h;
        MLFeatureDescription *d = pm.m.modelDescription.inputDescriptionsByName[[NSString stringWithUTF8String:name]];
        if (!d) return -1;
        *nb = 0;
        if (d.type == MLFeatureTypeImage) {
            *is_image = 1;
            shape[0] = (long)d.imageConstraint.pixelsHigh;
            shape[1] = (long)d.imageConstraint.pixelsWide;
            *rank = 2;
            return 0;
        }
        if (d.type != MLFeatureTypeMultiArray) return -1;
        *is_image = 0;
        MLMultiArrayConstraint *c = d.multiArrayConstraint;
        NSInteger r = c.shape.count;
        if (r > 8) return -1;
        for (NSInteger i = 0; i < r; i++) shape[i] = c.shape[i].longValue;
        *rank = (int)r;
        if (c.shapeConstraint.type == MLMultiArrayShapeConstraintTypeEnumerated) {
            for (NSArray<NSNumber *> *s in c.shapeConstraint.enumeratedShapes) {
                if (*nb < 8 && s.count > 0) batches[(*nb)++] = s[0].longValue;
            }
        }
        return 0;
    }
}

// strided copy of an n-d MLMultiArray into a dense float32 buffer (row-major over its shape)
static long copy_out(MLMultiArray *a, float *dst, long cap) {
    NSInteger rank = a.shape.count;
    long total = 1;
    long shape[8], stride[8];
    if (rank > 8) return -1;
    for (NSInteger i = 0; i < rank; i++) { shape[i] = a.shape[i].longValue; stride[i] = a.strides[i].longValue; total *= shape[i]; }
    if (total > cap) return -2;
    MLMultiArrayDataType dt = a.dataType;
    __block long ok = total;
    const long *shp = shape, *str = stride;  // blocks can't capture C arrays
    long row = rank > 0 ? shape[rank - 1] : 1, rs = rank > 0 ? stride[rank - 1] : 1, rows = row ? total / row : 0;
    [a getBytesWithHandler:^(const void *bytes, NSInteger size) {
        (void)size;
        long idx[8] = {0};  // index over the outer rank-1 dims
        for (long r = 0; r < rows; r++) {
            long off = 0;
            for (NSInteger i = 0; i + 1 < rank; i++) off += idx[i] * str[i];
            float *d = dst + r * row;
            if (dt == MLMultiArrayDataTypeFloat32 && rs == 1) memcpy(d, (const float *)bytes + off, (size_t)row * sizeof(float));
            else if (dt == MLMultiArrayDataTypeFloat32) for (long k = 0; k < row; k++) d[k] = ((const float *)bytes)[off + k * rs];
            else if (dt == MLMultiArrayDataTypeFloat16) for (long k = 0; k < row; k++) d[k] = (float)((const __fp16 *)bytes)[off + k * rs];
            else if (dt == MLMultiArrayDataTypeDouble) for (long k = 0; k < row; k++) d[k] = (float)((const double *)bytes)[off + k * rs];
            else { ok = -3; return; }
            for (NSInteger i = rank - 2; i >= 0; i--) { if (++idx[i] < shp[i]) break; idx[i] = 0; }
        }
    }];
    return ok;
}

static int run_and_copy(PCModel *pm, NSString *in_name, MLFeatureValue *v, int n_out, const char **out_names, float **outs,
                        const long *caps, long *lens, char *err, int n) {
    NSError *e = nil;
    MLDictionaryFeatureProvider *fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{in_name : v} error:&e];
    if (!fp) { set_err(err, n, [NSString stringWithFormat:@"features: %@", e]); return -1; }
    id<MLFeatureProvider> out = [pm.m predictionFromFeatures:fp error:&e];
    if (!out) { set_err(err, n, [NSString stringWithFormat:@"predict: %@", e]); return -1; }
    for (int i = 0; i < n_out; i++) {
        NSString *nm = [NSString stringWithUTF8String:out_names[i]];
        MLMultiArray *a = [out featureValueForName:nm].multiArrayValue;
        if (!a) { set_err(err, n, [NSString stringWithFormat:@"no output %@", nm]); return -1; }
        long r = copy_out(a, outs[i], caps[i]);
        if (r < 0) { set_err(err, n, [NSString stringWithFormat:@"output %@: copy error %ld", nm, r]); return -1; }
        lens[i] = r;
    }
    return 0;
}

// One prediction: input `in_name` = x (float32, dense, `shape` of `rank`), then each of `n_out` outputs copied
// densely into outs[i] (capacity caps[i] floats); lens[i] = floats written. Returns 0, or -1 with err.
int pc_ml_predict(void *h, const char *in_name, float *x, const long *shape, int rank, int n_out, const char **out_names,
                  float **outs, const long *caps, long *lens, char *err, int n) {
    @autoreleasepool {
        PCModel *pm = (__bridge PCModel *)h;
        NSMutableArray<NSNumber *> *sh = [NSMutableArray array], *st = [NSMutableArray array];
        long s = 1;
        for (int i = rank - 1; i >= 0; i--) { [st insertObject:@(s) atIndex:0]; s *= shape[i]; }
        for (int i = 0; i < rank; i++) [sh addObject:@(shape[i])];
        NSError *e = nil;
        MLMultiArray *in = [[MLMultiArray alloc] initWithDataPointer:x shape:sh dataType:MLMultiArrayDataTypeFloat32
                                                             strides:st deallocator:nil error:&e];
        if (!in) { set_err(err, n, [NSString stringWithFormat:@"input: %@", e]); return -1; }
        return run_and_copy(pm, [NSString stringWithUTF8String:in_name], [MLFeatureValue featureValueWithMultiArray:in], n_out,
                            out_names, outs, caps, lens, err, n);
    }
}

// The letterbox geometry, the same as native::letterbox: scale = side / max(w, h), centred, black bars.
static void lb_geom(int w, int h, int side, float *scale, int *nw, int *nh, int *px, int *py) {
    *scale = (float)side / (float)(w > h ? w : h);
    *nw = (int)lroundf((float)w * *scale);
    *nh = (int)lroundf((float)h * *scale);
    if (*nw > side) *nw = side;
    if (*nh > side) *nh = side;
    *px = (side - *nw) / 2;
    *py = (side - *nh) / 2;
}

// A camera frame (4 bytes per pixel: rgba = 0 for BGRA, 1 for RGBA) -> letterboxed into the model's image input
// (side x side, a reused IOSurface-backed BGRA CVPixelBuffer; vImage scale, black bars) -> prediction. geom = scale,
// pad_x, pad_y (as native::letterbox returns).
int pc_ml_predict_frame(void *h, const char *in_name, const uint8_t *px, int w, int ht, long stride, int rgba, int side,
                        float *geom, int n_out, const char **out_names, float **outs, const long *caps, long *lens, char *err,
                        int n) {
    @autoreleasepool {
        PCModel *pm = (__bridge PCModel *)h;
        if (!pm.pb || (int)CVPixelBufferGetWidth(pm.pb) != side) {
            if (pm.pb) { CVPixelBufferRelease(pm.pb); pm.pb = NULL; }
            NSDictionary *attrs = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}, (id)kCVPixelBufferMetalCompatibilityKey : @YES};
            CVPixelBufferRef pb = NULL;
            CVReturn r = CVPixelBufferCreate(kCFAllocatorDefault, side, side, kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)attrs, &pb);
            if (r != kCVReturnSuccess) { set_err(err, n, [NSString stringWithFormat:@"pixel buffer: %d", r]); return -1; }
            pm.pb = pb;
        }
        float scale;
        int nw, nh, ox, oy;
        lb_geom(w, ht, side, &scale, &nw, &nh, &ox, &oy);
        CVPixelBufferLockBaseAddress(pm.pb, 0);
        uint8_t *base = CVPixelBufferGetBaseAddress(pm.pb);
        size_t rb = CVPixelBufferGetBytesPerRow(pm.pb);
        // black bars (alpha 255): only the bands outside the image
        for (int y = 0; y < side; y++) {
            uint8_t *row = base + (size_t)y * rb;
            if (y < oy || y >= oy + nh) { memset(row, 0, (size_t)side * 4); }
            else { memset(row, 0, (size_t)ox * 4); memset(row + (size_t)(ox + nw) * 4, 0, (size_t)(side - ox - nw) * 4); }
        }
        vImage_Buffer src = {.data = (void *)px, .height = (vImagePixelCount)ht, .width = (vImagePixelCount)w, .rowBytes = (size_t)stride};
        vImage_Buffer dst = {.data = base + (size_t)oy * rb + (size_t)ox * 4, .height = (vImagePixelCount)nh, .width = (vImagePixelCount)nw, .rowBytes = rb};
        vImage_Error ve = vImageScale_ARGB8888(&src, &dst, NULL, kvImageNoFlags);
        if (ve == kvImageNoError && rgba) {
            const uint8_t map[4] = {2, 1, 0, 3};
            ve = vImagePermuteChannels_ARGB8888(&dst, &dst, map, kvImageNoFlags);
        }
        CVPixelBufferUnlockBaseAddress(pm.pb, 0);
        if (ve != kvImageNoError) { set_err(err, n, [NSString stringWithFormat:@"vImage scale: %ld", (long)ve]); return -1; }
        geom[0] = scale;
        geom[1] = (float)ox;
        geom[2] = (float)oy;
        return run_and_copy(pm, [NSString stringWithUTF8String:in_name], [MLFeatureValue featureValueWithPixelBuffer:pm.pb], n_out,
                            out_names, outs, caps, lens, err, n);
    }
}

// n crops of a 4-byte-per-pixel frame into dst (n x size x size x 4, BGRA order whatever the frame's: rgba = 1 swaps R
// and B). affine: 6 floats per crop, the map from crop pixel (u, v) to frame pixel (x, y) with integer pixel centres:
// x = a u + c v + tx, y = b u + d v + ty. vImage wants the inverse (frame -> crop); outside the frame = black.
// vImage's own centre convention is folded in by `off` (crop pixel shift, normally 0). Returns 0, or a vImage error.
long pc_warp_crops(const uint8_t *px, int w, int h, long stride, int rgba, int n, const float *affine, int size, uint8_t *dst,
                   float off, int inv) {
    vImage_Buffer src = {.data = (void *)px, .height = (vImagePixelCount)h, .width = (vImagePixelCount)w, .rowBytes = (size_t)stride};
    const Pixel_8888 black = {0, 0, 0, 255};
    for (int i = 0; i < n; i++) {
        const float *A = affine + 6 * i;
        double a = A[0], b = A[1], c = A[2], d = A[3], tx = A[4], ty = A[5];
        double det = a * d - b * c;
        if (det == 0) return -1;
        // inverse: u = ( d (x - tx) - c (y - ty)) / det, v = (-b (x - tx) + a (y - ty)) / det
        vImage_AffineTransform_Double t = {.a = d / det, .b = -b / det, .c = -c / det, .d = a / det,
                                           .tx = (-d * tx + c * ty) / det + off, .ty = (b * tx - a * ty) / det + off};
        if (!inv) {  // the map as given (crop -> frame)
            t = (vImage_AffineTransform_Double){.a = a, .b = b, .c = c, .d = d, .tx = tx + off, .ty = ty + off};
        }
        vImage_Buffer out = {.data = dst + (size_t)i * size * size * 4, .height = (vImagePixelCount)size, .width = (vImagePixelCount)size,
                             .rowBytes = (size_t)size * 4};
        vImage_Error e = vImageAffineWarpD_ARGB8888(&src, &out, NULL, &t, black, kvImageBackgroundColorFill);
        if (e != kvImageNoError) return (long)e;
        if (rgba) {
            const uint8_t map[4] = {2, 1, 0, 3};
            e = vImagePermuteChannels_ARGB8888(&out, &out, map, kvImageNoFlags);
            if (e != kvImageNoError) return (long)e;
        }
    }
    return 0;
}

void pc_u8_to_f32(const uint8_t *src, float *dst, long n) {
    vDSP_vfltu8(src, 1, dst, 1, (vDSP_Length)n);
}
