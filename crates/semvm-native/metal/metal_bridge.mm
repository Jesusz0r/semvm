// Native Objective-C++ <-> Apple Silicon Metal Bridge for `semvm-native`.
// Zero Python, Zero MLX: direct control over MTLDevice, MTLBuffer (StorageModeShared & NoCopy),
// MTLCommandBuffer, MTLComputeCommandEncoder, and MTLSharedEvent for true zero-copy NVMe->GPU!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

struct MetalContext {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
};

struct MetalBufferWrap {
    id<MTLBuffer> buf;
    uint64_t length;
};

struct MetalPipelineWrap {
    id<MTLComputePipelineState> pso;
    uint32_t max_threads_per_tg;
};

struct MetalEventWrap {
    id<MTLSharedEvent> event;
};

struct MetalCmdWrap {
    id<MTLCommandBuffer> cmd;
    id<MTLComputeCommandEncoder> enc;
};

extern "C" {

MetalContext* sm_ctx_create(const char* msl_src, size_t msl_len) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "[semvm-metal] No Metal device available\n");
            return nullptr;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) return nullptr;

        NSString* src = [[NSString alloc] initWithBytes:msl_src
                                                 length:msl_len
                                               encoding:NSUTF8StringEncoding];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = YES;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[semvm-metal] Shader compile error:\n%s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return nullptr;
        }
        auto* ctx = new MetalContext();
        ctx->device = dev;
        ctx->queue = q;
        ctx->library = lib;
        return ctx;
    }
}

void sm_ctx_destroy(MetalContext* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        ctx->library = nil;
        ctx->queue = nil;
        ctx->device = nil;
        delete ctx;
    }
}

void sm_ctx_info(
    const MetalContext* ctx,
    char* name_out,
    size_t name_cap,
    uint64_t* working_set_out,
    uint64_t* max_buf_out,
    uint64_t* allocated_out
) {
    if (!ctx) return;
    @autoreleasepool {
        if (name_out && name_cap > 0) {
            const char* n = [[ctx->device name] UTF8String];
            strncpy(name_out, n ? n : "Apple GPU", name_cap - 1);
            name_out[name_cap - 1] = '\0';
        }
        if (working_set_out) *working_set_out = [ctx->device recommendedMaxWorkingSetSize];
        if (max_buf_out) *max_buf_out = [ctx->device maxBufferLength];
        if (allocated_out) *allocated_out = [ctx->device currentAllocatedSize];
    }
}

uint64_t sm_ctx_allocated_bytes(const MetalContext* ctx) {
    if (!ctx) return 0;
    return [ctx->device currentAllocatedSize];
}

MetalPipelineWrap* sm_pipeline_create(const MetalContext* ctx, const char* fn_name) {
    if (!ctx || !fn_name) return nullptr;
    @autoreleasepool {
        NSString* name = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [ctx->library newFunctionWithName:name];
        if (!fn) {
            fprintf(stderr, "[semvm-metal] Missing kernel function '%s'\n", fn_name);
            return nullptr;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "[semvm-metal] PSO error for '%s': %s\n",
                    fn_name, err ? [[err localizedDescription] UTF8String] : "unknown");
            return nullptr;
        }
        auto* wrap = new MetalPipelineWrap();
        wrap->pso = pso;
        wrap->max_threads_per_tg = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        return wrap;
    }
}

void sm_pipeline_destroy(MetalPipelineWrap* p) {
    if (!p) return;
    @autoreleasepool {
        p->pso = nil;
        delete p;
    }
}

// Allocate zero-initialized StorageModeShared unified-memory MTLBuffer!
MetalBufferWrap* sm_buf_alloc(const MetalContext* ctx, uint64_t bytes) {
    if (!ctx) return nullptr;
    uint64_t alloc_len = bytes == 0 ? 16 : bytes;
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithLength:alloc_len
                                                   options:MTLResourceStorageModeShared];
        if (!b) return nullptr;
        memset([b contents], 0, alloc_len);
        auto* wrap = new MetalBufferWrap();
        wrap->buf = b;
        wrap->length = alloc_len;
        return wrap;
    }
}

// Allocate StorageModeShared MTLBuffer WITHOUT CPU memset (for weight/slab buffers overwritten immediately!)
MetalBufferWrap* sm_buf_alloc_uninit(const MetalContext* ctx, uint64_t bytes) {
    if (!ctx) return nullptr;
    uint64_t alloc_len = bytes == 0 ? 16 : bytes;
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithLength:alloc_len
                                                   options:MTLResourceStorageModeShared];
        if (!b) return nullptr;
        auto* wrap = new MetalBufferWrap();
        wrap->buf = b;
        wrap->length = alloc_len;
        return wrap;
    }
}

// True Zero-Copy wrap around an existing page-aligned (4KB) mmap or posix_memalign region!
MetalBufferWrap* sm_buf_wrap_nocopy(const MetalContext* ctx, void* ptr, uint64_t bytes) {
    if (!ctx || !ptr || bytes == 0) return nullptr;
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithBytesNoCopy:ptr
                                                         length:bytes
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        if (!b) return nullptr;
        auto* wrap = new MetalBufferWrap();
        wrap->buf = b;
        wrap->length = bytes;
        return wrap;
    }
}

void* sm_buf_contents(const MetalBufferWrap* b) {
    if (!b || !b->buf) return nullptr;
    return [b->buf contents];
}

uint64_t sm_buf_length(const MetalBufferWrap* b) {
    return b ? b->length : 0;
}

void sm_buf_destroy(MetalBufferWrap* b) {
    if (!b) return;
    @autoreleasepool {
        b->buf = nil;
        delete b;
    }
}

// MTLSharedEvent for fine-grained GPU <-> CPU async NVMe overlap (ZERO full pipeline flush!)
MetalEventWrap* sm_event_create(const MetalContext* ctx) {
    if (!ctx) return nullptr;
    @autoreleasepool {
        id<MTLSharedEvent> ev = [ctx->device newSharedEvent];
        if (!ev) return nullptr;
        auto* wrap = new MetalEventWrap();
        wrap->event = ev;
        return wrap;
    }
}

void sm_event_destroy(MetalEventWrap* e) {
    if (!e) return;
    @autoreleasepool {
        e->event = nil;
        delete e;
    }
}

void sm_event_signal_cpu(MetalEventWrap* e, uint64_t value) {
    if (!e || !e->event) return;
    e->event.signaledValue = value;
}

uint64_t sm_event_value(const MetalEventWrap* e) {
    if (!e || !e->event) return 0;
    return e->event.signaledValue;
}

// Command buffer lifecycle
MetalCmdWrap* sm_cmd_begin(const MetalContext* ctx) {
    if (!ctx) return nullptr;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx->queue commandBufferWithUnretainedReferences];
        if (!cmd) return nullptr;
        auto* w = new MetalCmdWrap();
        w->cmd = cmd;
        w->enc = nil;
        return w;
    }
}

static inline void ensure_encoder(MetalCmdWrap* w) {
    if (!w->enc) {
        w->enc = [w->cmd computeCommandEncoder];
    }
}

static inline void end_encoder(MetalCmdWrap* w) {
    if (w->enc) {
        [w->enc endEncoding];
        w->enc = nil;
    }
}

// Encode GPU wait on an MTLSharedEvent (GPU stalls ONLY this command buffer until CPU signals `value`!)
void sm_cmd_wait_event(MetalCmdWrap* w, MetalEventWrap* ev, uint64_t value) {
    if (!w || !ev || !ev->event) return;
    @autoreleasepool {
        end_encoder(w);
        [w->cmd encodeWaitForEvent:ev->event value:value];
    }
}

// Encode GPU signal on an MTLSharedEvent (notifies CPU threads that preceding layers finished!)
void sm_cmd_signal_event(MetalCmdWrap* w, MetalEventWrap* ev, uint64_t value) {
    if (!w || !ev || !ev->event) return;
    @autoreleasepool {
        end_encoder(w);
        [w->cmd encodeSignalEvent:ev->event value:value];
    }
}

// Dispatch compute kernel with N buffer bindings (with per-buffer byte offsets) + optional inline push constants!
void sm_cmd_dispatch(
    MetalCmdWrap* w,
    const MetalPipelineWrap* pipe,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    uint32_t tg_x,
    uint32_t tg_y,
    uint32_t tg_z,
    const MetalBufferWrap* const* bufs,
    const uint64_t* offsets,
    uint32_t num_bufs,
    const void* push_bytes,
    uint32_t push_len,
    uint32_t push_slot
) {
    if (!w || !pipe) return;
    @autoreleasepool {
        ensure_encoder(w);
        [w->enc setComputePipelineState:pipe->pso];
        for (uint32_t i = 0; i < num_bufs; ++i) {
            if (bufs[i] && bufs[i]->buf) {
                [w->enc setBuffer:bufs[i]->buf offset:(offsets ? offsets[i] : 0) atIndex:i];
            }
        }
        if (push_bytes && push_len > 0) {
            [w->enc setBytes:push_bytes length:push_len atIndex:push_slot];
        }
        MTLSize grid = MTLSizeMake(grid_x, grid_y, grid_z);
        MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
        [w->enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
}

// Commit without waiting (allows overlapping multiple command buffers or CPU NVMe work!)
void sm_cmd_commit(MetalCmdWrap* w) {
    if (!w) return;
    @autoreleasepool {
        end_encoder(w);
        [w->cmd commit];
    }
}

// Discard an uncommitted command buffer without waiting (prevents deadlock on early-error Drop!).
void sm_cmd_discard(MetalCmdWrap* w) {
    if (!w) return;
    @autoreleasepool {
        end_encoder(w);
        w->cmd = nil;
        delete w;
    }
}

// Wait for previously committed command buffer to complete and destroy handle
int32_t sm_cmd_wait_and_destroy(MetalCmdWrap* w) {
    if (!w) return -1;
    @autoreleasepool {
        end_encoder(w);
        [w->cmd waitUntilCompleted];
        int32_t rc = ([w->cmd status] == MTLCommandBufferStatusCompleted) ? 0 : -2;
        if (rc != 0) {
            NSError* err = [w->cmd error];
            fprintf(stderr, "[semvm-metal] CommandBuffer failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        w->cmd = nil;
        delete w;
        return rc;
    }
}

// Convenience: commit + wait + destroy in one call!
int32_t sm_cmd_commit_and_wait(MetalCmdWrap* w) {
    if (!w) return -1;
    sm_cmd_commit(w);
    return sm_cmd_wait_and_destroy(w);
}

} // extern "C"
