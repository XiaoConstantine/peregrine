// Private, placement-sparse buffer groups. A single grow operation maps one
// equally sized stripe in every plane. All compute users must have finished
// before resize or destroy. The mapping queue signals completion before we
// return these buffers to the existing (non-Metal-4) compute queue.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "bridge.h"

#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260400
struct PrgSparse {
    id<MTLCommandQueue> compute; // borrowed, outlives the group
    id<MTL4CommandQueue> mappings;
    id<MTLSharedEvent> event;
    id<MTLResidencySet> resident;
    MTLHeapDescriptor *desc;
    id<MTLBuffer> *planes;
    id<MTLHeap> *stripes;
    size_t width, limit, count, pages;
    uint64_t serial;
    bool attached;
};
#endif

bool prg_sparse_supported(PrgDevice *device) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260400
    if (@available(macOS 26.4, *)) return [(id<MTLDevice>)device supportsPlacementSparse];
#endif
    return false;
}

void prg_sparse_destroy(PrgSparse *s) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260400
    if (@available(macOS 26.4, *)) {
        if (!s) return;
        if (s->attached) [s->compute removeResidencySet:s->resident];
        [s->mappings release];
        [s->event release];
        [s->resident release];
        [s->desc release];
        if (s->planes) for (size_t i = 0; i < s->width; ++i) [s->planes[i] release];
        if (s->stripes) for (size_t i = 0; i < s->limit; ++i) [s->stripes[i] release];
        free(s->planes);
        free(s->stripes);
        free(s);
    }
#endif
}

PrgSparse *prg_sparse_create(PrgDevice *device, PrgQueue *queue, size_t width,
                             size_t limit, size_t bytes) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260400
    if (@available(macOS 26.4, *)) {
        @autoreleasepool {
            id<MTLDevice> d = (id<MTLDevice>)device;
            if (!prg_sparse_supported(device) || !width || !limit || !bytes ||
                width > SIZE_MAX / bytes || limit > d.maxBufferLength / bytes) return NULL;
            const NSUInteger tile = [d sparseTileSizeInBytesForSparsePageSize:MTLSparsePageSize64];
            if (!tile || bytes % tile) return NULL;
            PrgSparse *s = calloc(1, sizeof(*s));
            if (!s) return NULL;
            s->width = width;
            s->limit = limit;
            s->pages = bytes / tile;
            s->compute = (id<MTLCommandQueue>)queue;
            s->planes = calloc(width, sizeof(*s->planes));
            s->stripes = calloc(limit, sizeof(*s->stripes));
            s->mappings = [d newMTL4CommandQueue];
            s->event = [d newSharedEvent];
            s->desc = [[MTLHeapDescriptor alloc] init];
            s->desc.type = MTLHeapTypePlacement;
            s->desc.storageMode = MTLStorageModePrivate;
            s->desc.size = width * bytes;
            s->desc.maxCompatiblePlacementSparsePageSize = MTLSparsePageSize64;
            MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
            s->resident = [d newResidencySetWithDescriptor:desc error:NULL];
            [desc release];
            if (!s->planes || !s->stripes || !s->mappings || !s->event || !s->desc || !s->resident)
                goto fail;
            for (size_t i = 0; i < width; ++i) {
                s->planes[i] = [d newBufferWithLength:limit * bytes
                                               options:MTLResourceStorageModePrivate
                               placementSparsePageSize:MTLSparsePageSize64];
                if (!s->planes[i]) goto fail;
                [s->resident addAllocation:s->planes[i]];
            }
            [s->resident commit];
            [s->compute addResidencySet:s->resident];
            s->attached = true;
            return s;
        fail:
            prg_sparse_destroy(s);
        }
    }
#endif
    return NULL;
}

PrgBuffer *prg_sparse_plane(PrgSparse *s, size_t index) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260400
    if (@available(macOS 26.4, *)) {
        if (index < s->width) return (PrgBuffer *)s->planes[index];
    }
#endif
    return NULL;
}

// Allocate the full delta before publishing any mappings. On timeout retain
// every possibly live heap. A later resize must never reuse such a group.
int prg_sparse_resize(PrgSparse *s, size_t count) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260400
    if (@available(macOS 26.4, *)) {
        @autoreleasepool {
            if (count > s->limit) return -1;
            if (count == s->count) return 0;
            const bool grow = count > s->count;
            const size_t lo = MIN(count, s->count), hi = MAX(count, s->count);
            if (grow) {
                for (size_t i = lo; i < hi; ++i) {
                    s->stripes[i] = [s->compute.device newHeapWithDescriptor:s->desc];
                    if (!s->stripes[i]) {
                        for (size_t j = lo; j < i; ++j) {
                            [s->stripes[j] release];
                            s->stripes[j] = nil;
                        }
                        return -1;
                    }
                }
                for (size_t i = lo; i < hi; ++i) [s->resident addAllocation:s->stripes[i]];
                [s->resident commit];
            }
            for (size_t i = lo; i < hi; ++i) {
                for (size_t j = 0; j < s->width; ++j) {
                    MTL4UpdateSparseBufferMappingOperation op = {
                        .mode = grow ? MTLSparseTextureMappingModeMap : MTLSparseTextureMappingModeUnmap,
                        .bufferRange = NSMakeRange(i * s->pages, s->pages),
                        .heapOffset = j * s->pages,
                    };
                    [s->mappings updateBufferMappings:s->planes[j] heap:grow ? s->stripes[i] : nil
                                           operations:&op count:1];
                }
            }
            [s->mappings signalEvent:s->event value:++s->serial];
            if (![s->event waitUntilSignaledValue:s->serial timeoutMS:5000]) return -2;
            if (!grow) {
                for (size_t i = lo; i < hi; ++i) {
                    [s->resident removeAllocation:s->stripes[i]];
                    [s->stripes[i] release];
                    s->stripes[i] = nil;
                }
                [s->resident commit];
            }
            s->count = count;
            return 0;
        }
    }
#endif
    return -1;
}
