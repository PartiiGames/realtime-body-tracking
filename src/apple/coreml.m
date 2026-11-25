// Core ML shim (feature `coreml`, macOS 14+ / iOS 17+): load a model (an .mlpackage is compiled once to .mlmodelc in a
// cache dir), run it on float32 tensors, copy float outputs out (any strides, Float32 or Float16).
// Compute units: 0 = CPU and Neural Engine, 1 = CPU only, 2 = CPU and GPU, 3 = all.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <string.h>

static void set_err(char *err, int n, NSString *s) {
    if (err && n > 0) {
        strncpy(err, s.UTF8String ? s.UTF8String : "error", (size_t)n - 1);
        err[n - 1] = 0;
    }
}

void *pc_ml_load(const char *path, const char *cache_dir, int units, char *err, int n) {
    @autoreleasepool {
        NSString *p = [NSString stringWithUTF8String:path];
        NSURL *url = [NSURL fileURLWithPath:p];
        NSError *e = nil;
        if (![p hasSuffix:@".mlmodelc"]) {
            // compile once: <cache>/<name>.mlmodelc (the compiled form is device-independent; Core ML specialises it
            // for the ANE on first load and keeps that in its own cache)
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
        MLModel *m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&e];
        if (!m) { set_err(err, n, [NSString stringWithFormat:@"load: %@", e]); return NULL; }
        return (__bridge_retained void *)m;
    }
}

void pc_ml_free(void *h) {
    if (h) { MLModel *m = (__bridge_transfer MLModel *)h; (void)m; }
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

// One prediction: input `in_name` = x (float32, dense, `shape` of `rank`), then each of `n_out` outputs copied
// densely into outs[i] (capacity caps[i] floats); lens[i] = floats written. Returns 0, or -1 with err.
int pc_ml_predict(void *h, const char *in_name, float *x, const long *shape, int rank, int n_out, const char **out_names,
                  float **outs, const long *caps, long *lens, char *err, int n) {
    @autoreleasepool {
        MLModel *m = (__bridge MLModel *)h;
        NSMutableArray<NSNumber *> *sh = [NSMutableArray array], *st = [NSMutableArray array];
        long s = 1;
        for (int i = rank - 1; i >= 0; i--) { [st insertObject:@(s) atIndex:0]; s *= shape[i]; }
        for (int i = 0; i < rank; i++) [sh addObject:@(shape[i])];
        NSError *e = nil;
        MLMultiArray *in = [[MLMultiArray alloc] initWithDataPointer:x shape:sh dataType:MLMultiArrayDataTypeFloat32
                                                             strides:st deallocator:nil error:&e];
        if (!in) { set_err(err, n, [NSString stringWithFormat:@"input: %@", e]); return -1; }
        MLDictionaryFeatureProvider *fp = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{[NSString stringWithUTF8String:in_name] : [MLFeatureValue featureValueWithMultiArray:in]} error:&e];
        if (!fp) { set_err(err, n, [NSString stringWithFormat:@"features: %@", e]); return -1; }
        id<MLFeatureProvider> out = [m predictionFromFeatures:fp error:&e];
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
}
