//! The Metal runtime boundary: a small, checked, lifetime-tracked Zig facade
//! over the Objective-C bridge. This is the only place Metal touches the rest
//! of the engine. Everything is explicit — no global device, no hidden state.

const std = @import("std");
const ffi = @import("ffi.zig");
const build_options = @import("build_options");
const function_constants = @import("function_constants.zig");
const mlx_gemm = @import("mlx_gemm.zig");

pub const BoolFunctionConstant = function_constants.Bool;
pub const IntFunctionConstant = function_constants.Int;
pub const MlxGemm = mlx_gemm;

pub const Grid3D = struct {
    x: usize,
    y: usize = 1,
    z: usize = 1,

    pub fn init(x: usize, y: usize, z: usize) Error!Grid3D {
        if (x == 0 or y == 0 or z == 0) return error.DispatchFailed;
        return .{ .x = x, .y = y, .z = z };
    }
};

pub const IndexedBuffer = struct {
    index: usize,
    buffer: Buffer,
    offset: usize = 0,
};

pub const BufferBinding = struct {
    buffer: Buffer,
    offset: usize = 0,
};

pub const Error = error{
    DeviceUnavailable,
    QueueCreateFailed,
    BufferCreateFailed,
    HeapCreateFailed,
    FenceCreateFailed,
    LibraryLoadFailed,
    FunctionNotFound,
    DispatchFailed,
    TooManyBuffers,
    TooManyFunctionConstants,
};

const max_bound_buffers = 16;

const BoundBufferHandles = struct {
    handles: [max_bound_buffers]*ffi.Buffer = undefined,
    len: usize = 0,
};

fn collectHandles(buffers: []const Buffer) Error!BoundBufferHandles {
    var result = BoundBufferHandles{ .len = buffers.len };
    if (buffers.len > result.handles.len) return error.TooManyBuffers;
    for (buffers, 0..) |buffer, index| {
        result.handles[index] = buffer.handle;
    }
    return result;
}

const BoundBufferBindings = struct {
    handles: [max_bound_buffers]*ffi.Buffer = undefined,
    offsets: [max_bound_buffers]usize = undefined,
    indices: [max_bound_buffers]usize = undefined,
    len: usize = 0,
};

fn collectBindingHandles(bindings: []const BufferBinding) Error!BoundBufferBindings {
    var result = BoundBufferBindings{ .len = bindings.len };
    if (bindings.len > result.handles.len) return error.TooManyBuffers;
    for (bindings, 0..) |binding, index| {
        if (binding.offset > binding.buffer.length) return error.DispatchFailed;
        result.handles[index] = binding.buffer.handle;
        result.offsets[index] = binding.offset;
    }
    return result;
}

fn collectIndexedHandles(bindings: []const IndexedBuffer) Error!BoundBufferBindings {
    var result = BoundBufferBindings{ .len = bindings.len };
    if (bindings.len > result.handles.len) return error.TooManyBuffers;
    for (bindings, 0..) |binding, index| {
        if (binding.offset > binding.buffer.length) return error.DispatchFailed;
        result.handles[index] = binding.buffer.handle;
        result.indices[index] = binding.index;
        result.offsets[index] = binding.offset;
    }
    return result;
}

/// Live and peak shared-buffer bytes, for memory budgeting. The DoD requires
/// peak resident memory ≤ MLX, so the device tracks every allocation it owns.
pub const MemoryUsage = struct {
    current: usize = 0,
    peak: usize = 0,

    fn add(self: *MemoryUsage, bytes: usize) void {
        self.current += bytes;
        if (self.current > self.peak) self.peak = self.current;
    }

    fn sub(self: *MemoryUsage, bytes: usize) void {
        std.debug.assert(self.current >= bytes);
        // Saturate even in ReleaseFast: an accounting slip must not wrap
        // `current` to a huge value and poison the `peak` metric the DoD relies on.
        self.current -= @min(self.current, bytes);
    }
};

/// A best-effort residency request for buffers owned by the caller.
pub const Residency = struct {
    handle: *ffi.Residency,

    pub fn end(self: Residency) void {
        ffi.prg_residency_end(self.handle);
    }
};

/// A command-scoped residency set. Drop before destroying the buffers.
/// The queue is unaffected between refreshes, including during inference.
pub const IdleResidency = struct {
    handle: *ffi.Residency,
    scratch: Buffer,

    pub fn init(gpa: std.mem.Allocator, device: *Device, groups: []const []const Buffer) ?IdleResidency {
        var n: usize = 0;
        for (groups) |group| n += group.len;
        const handles = gpa.alloc(*ffi.Buffer, n) catch return null;
        defer gpa.free(handles);
        var i: usize = 0;
        for (groups) |group| for (group) |b| {
            std.debug.assert(b.device == device);
            handles[i] = b.handle;
            i += 1;
        };
        const set = ffi.prg_residency_create(device.handle, handles.ptr, n) orelse return null;
        const scratch = device.createPrivateBuffer(4) catch {
            ffi.prg_residency_destroy(set);
            return null;
        };
        return .{ .handle = set, .scratch = scratch };
    }

    pub fn refresh(self: *const IdleResidency, queue: *Queue) bool {
        return ffi.prg_residency_refresh(queue.handle, self.handle, self.scratch.handle);
    }

    pub fn deinit(self: *IdleResidency) void {
        ffi.prg_residency_destroy(self.handle);
        self.scratch.destroy();
    }
};

/// The Metal device. Buffers carry a `*Device` back-pointer for memory
/// accounting, so a `Device` value must stay pinned for as long as any buffer
/// it allocated is alive — do not copy or relocate it (hold it via pointer).
pub const Device = struct {
    handle: *ffi.Device,
    memory: MemoryUsage = .{},

    /// Acquire the system default Metal device. Returns `DeviceUnavailable`
    /// when no GPU is reachable (e.g. a headless/sandboxed environment).
    pub fn create() Error!Device {
        // Exercise the existing headless test path while another job owns the GPU.
        if (@import("builtin").is_test and !build_options.metal_tests) return error.DeviceUnavailable;
        const handle = ffi.prg_device_create() orelse return error.DeviceUnavailable;
        return .{ .handle = handle };
    }

    pub fn destroy(self: *Device) void {
        ffi.prg_device_destroy(self.handle);
        self.* = undefined;
    }

    /// The GPU architecture name, such as "applegpu_g15s", in `buf`.
    pub fn architecture(self: *const Device, buf: []u8) []const u8 {
        const len = ffi.prg_device_architecture(self.handle, buf.ptr, buf.len);
        return buf[0..@min(len, buf.len -| 1)];
    }

    /// Metal's recommended working set: the bytes the GPU can keep
    /// resident.
    pub fn recommendedWorkingSet(self: *const Device) u64 {
        return ffi.prg_device_recommended_working_set(self.handle);
    }

    pub fn requestResidency(self: *Device, comptime count: usize, buffers: *const [count]Buffer) ?Residency {
        var handles: [count]*ffi.Buffer = undefined;
        for (buffers, &handles) |b, *h| {
            std.debug.assert(b.device == self);
            h.* = b.handle;
        }
        const request = ffi.prg_residency_request(self.handle, &handles, count) orelse return null;
        return .{ .handle = request };
    }

    pub fn createQueue(self: *Device) Error!Queue {
        const handle = ffi.prg_queue_create(self.handle) orelse return error.QueueCreateFailed;
        return .{ .handle = handle };
    }

    /// A shared (CPU+GPU visible) buffer of `length` bytes, tracked against this
    /// device's memory usage. Free it with `Buffer.destroy`.
    pub fn createSharedBuffer(self: *Device, length: usize) Error!Buffer {
        const handle = ffi.prg_buffer_create_shared(self.handle, length) orelse return error.BufferCreateFailed;
        self.memory.add(length);
        return .{ .handle = handle, .length = length, .accounted_length = length, .device = self, .storage = .shared };
    }

    /// A GPU-only buffer for intermediate tensors. Do not call `slice` on it.
    pub fn createPrivateBuffer(self: *Device, length: usize) Error!Buffer {
        const handle = ffi.prg_buffer_create_private(self.handle, length) orelse return error.BufferCreateFailed;
        self.memory.add(length);
        return .{ .handle = handle, .length = length, .accounted_length = length, .device = self, .storage = .private };
    }

    pub fn createPrivateHeap(self: *Device, length: usize) Error!Heap {
        if (length == 0) return error.HeapCreateFailed;
        const handle = ffi.prg_heap_create_private(self.handle, length) orelse return error.HeapCreateFailed;
        self.memory.add(length);
        return .{ .handle = handle, .length = length, .device = self };
    }

    pub fn createFence(self: *Device) Error!Fence {
        const handle = ffi.prg_fence_create(self.handle) orelse return error.FenceCreateFailed;
        return .{ .handle = handle };
    }

    pub fn loadLibrary(self: *Device, path: [*:0]const u8) Error!Library {
        const handle = ffi.prg_library_create_from_path(self.handle, path) orelse return error.LibraryLoadFailed;
        return .{ .handle = handle };
    }

    /// Load the engine's own compiled `peregrine.metallib` (path baked at build time).
    pub fn loadDefaultLibrary(self: *Device) Error!Library {
        return self.loadLibrary(build_options.metallib_path);
    }

    pub fn createPipeline(self: *Device, library: Library, function_name: [*:0]const u8) Error!Pipeline {
        const handle = ffi.prg_pipeline_create(self.handle, library.handle, function_name) orelse return error.FunctionNotFound;
        return .{ .handle = handle };
    }

    pub fn createPipelineWithBoolConstants(
        self: *Device,
        library: Library,
        function_name: [*:0]const u8,
        constants: []const BoolFunctionConstant,
    ) Error!Pipeline {
        return self.createPipelineWithConstants(library, function_name, constants, &.{});
    }

    pub fn createPipelineWithConstants(
        self: *Device,
        library: Library,
        function_name: [*:0]const u8,
        constants: []const BoolFunctionConstant,
        int_constants: []const IntFunctionConstant,
    ) Error!Pipeline {
        const max = function_constants.max_bool_function_constants;
        var indices: [max]usize = undefined;
        var values: [max]bool = undefined;
        var int_indices: [max]usize = undefined;
        var int_values: [max]i32 = undefined;
        if (constants.len > max or int_constants.len > max) return error.TooManyFunctionConstants;
        for (constants, 0..) |constant, index| {
            indices[index] = constant.index;
            values[index] = constant.value;
        }
        for (int_constants, 0..) |constant, index| {
            int_indices[index] = constant.index;
            int_values[index] = constant.value;
        }
        const handle = ffi.prg_pipeline_create_with_constants(
            self.handle,
            library.handle,
            function_name,
            &indices,
            &values,
            constants.len,
            &int_indices,
            &int_values,
            int_constants.len,
        ) orelse return error.FunctionNotFound;
        return .{ .handle = handle };
    }
};

pub const Heap = struct {
    handle: *ffi.Heap,
    length: usize,
    device: *Device,

    pub fn destroy(self: *Heap) void {
        self.device.memory.sub(self.length);
        ffi.prg_heap_destroy(self.handle);
        self.* = undefined;
    }

    pub fn createPrivateBuffer(self: *Heap, length: usize) Error!Buffer {
        const handle = ffi.prg_heap_create_private_buffer(self.handle, length) orelse return error.BufferCreateFailed;
        return .{ .handle = handle, .length = length, .accounted_length = 0, .device = self.device, .storage = .private };
    }

    pub fn maxAvailableSize(self: *const Heap, alignment: usize) usize {
        return ffi.prg_heap_max_available_size(self.handle, alignment);
    }
};

pub const Fence = struct {
    handle: *ffi.Fence,

    pub fn destroy(self: *Fence) void {
        ffi.prg_fence_destroy(self.handle);
        self.* = undefined;
    }
};

/// Contiguous private buffers with common stripe boundaries. The group owns
/// its views. Never destroy a view or use bytes outside the mapped prefix.
pub const SparseGroup = struct {
    handle: *ffi.Sparse,
    device: *Device,
    stripe_bytes: usize,
    limit: usize,
    count: usize = 0,
    poisoned: bool = false,

    pub fn supported(dev: *Device) bool {
        return ffi.prg_sparse_supported(dev.handle);
    }

    /// Both the device and compute queue outlive the group.
    pub fn init(dev: *Device, queue: *Queue, planes: []Buffer, limit: usize, bytes_per_plane: usize) !SparseGroup {
        if (!supported(dev)) return error.PlacementSparseUnavailable;
        if (planes.len == 0 or bytes_per_plane == 0 or limit == 0) return error.InvalidSparseLayout;
        const stripe = try std.math.mul(usize, planes.len, bytes_per_plane);
        _ = try std.math.mul(usize, stripe, limit);
        const handle = ffi.prg_sparse_create(dev.handle, queue.handle, planes.len, limit, bytes_per_plane) orelse return error.BufferCreateFailed;
        errdefer ffi.prg_sparse_destroy(handle);
        for (planes, 0..) |*plane, i| {
            plane.* = .{
                .handle = ffi.prg_sparse_plane(handle, i) orelse return error.BufferCreateFailed,
                .length = bytes_per_plane * limit,
                .accounted_length = 0,
                .device = dev,
                .storage = .private,
            };
        }
        return .{ .handle = handle, .device = dev, .stripe_bytes = stripe, .limit = limit };
    }

    pub fn deinit(self: *SparseGroup) void {
        ffi.prg_sparse_destroy(self.handle);
        self.device.memory.sub(self.stripe_bytes * self.count);
        self.* = undefined;
    }

    /// Serialized by the compute owner between completed submissions.
    pub fn resize(self: *SparseGroup, stripes: usize) !void {
        if (self.poisoned) return error.MappingTimeout;
        if (stripes > self.limit) return error.InvalidSparseLayout;
        if (stripes == self.count) return;
        const result = ffi.prg_sparse_resize(self.handle, stripes);
        const retained = switch (result) {
            0 => stripes,
            -2 => @max(self.count, stripes),
            else => return error.HeapCreateFailed,
        };
        if (retained >= self.count) {
            self.device.memory.add((retained - self.count) * self.stripe_bytes);
        } else self.device.memory.sub((self.count - retained) * self.stripe_bytes);
        self.count = retained;
        if (result == -2) {
            self.poisoned = true;
            return error.MappingTimeout;
        }
    }
};

pub const Queue = struct {
    handle: *ffi.Queue,

    pub fn destroy(self: *Queue) void {
        ffi.prg_queue_destroy(self.handle);
        self.* = undefined;
    }

    /// Copy bytes between Metal buffers with a blit command. This is used during
    /// model upload to stage safetensors bytes into GPU-private resident weights.
    pub fn copyBuffer(
        self: *Queue,
        source: Buffer,
        source_offset: usize,
        destination: Buffer,
        destination_offset: usize,
        length: usize,
    ) Error!void {
        if (source_offset > source.length or length > source.length - source_offset) return error.DispatchFailed;
        if (destination_offset > destination.length or length > destination.length - destination_offset) return error.DispatchFailed;
        const rc = ffi.prg_blit_copy_buffer(
            self.handle,
            source.handle,
            source_offset,
            destination.handle,
            destination_offset,
            length,
        );
        if (rc != 0) return error.DispatchFailed;
    }

    /// Begin a batched command buffer: encode many kernels with `CommandBuffer.dispatch1D`
    /// (they run in order, each seeing the prior's writes), then `commitAndWait` ONCE.
    /// This is the decode hot path — it removes the per-kernel commit+wait round-trip.
    pub fn beginCommandBuffer(self: *Queue) Error!CommandBuffer {
        const h = ffi.prg_cmdbuf_create(self.handle) orelse return error.DispatchFailed;
        return .{ .handle = h };
    }

    /// Begin a command buffer whose encoder uses Metal's concurrent dispatch
    /// type: encoded kernels may overlap, and the caller owns correctness by
    /// placing `CommandBuffer.barrier` between every dependent dispatch pair.
    pub fn beginConcurrentCommandBuffer(self: *Queue) Error!CommandBuffer {
        const h = ffi.prg_cmdbuf_create_concurrent(self.handle) orelse return error.DispatchFailed;
        return .{ .handle = h, .concurrent = true };
    }
};

/// A command buffer with one open compute encoder (serial by default). Encode
/// N kernels, then commit once. Consumed by `commitAndWait`/`abort` (do not
/// reuse after).
pub const CommandBuffer = struct {
    handle: *ffi.CmdBuf,
    concurrent: bool = false,

    /// Buffer-scope memory barrier. No-op on serial encoders, where dispatch
    /// order already implies it; required between dependent dispatches on
    /// concurrent encoders.
    pub fn barrier(self: *CommandBuffer) void {
        if (self.concurrent) ffi.prg_cmdbuf_barrier(self.handle);
    }

    /// Encode one kernel (no commit). Same binding contract as Queue.dispatch1D.
    pub fn dispatch1D(self: *CommandBuffer, pipeline: Pipeline, buffers: []const Buffer, grid: usize) Error!void {
        var handles = try collectHandles(buffers);
        ffi.prg_cmdbuf_encode(self.handle, pipeline.handle, handles.handles[0..handles.len].ptr, handles.len, grid);
    }

    /// Encode one kernel with per-buffer byte offsets.
    pub fn dispatch1DWithBindings(self: *CommandBuffer, pipeline: Pipeline, bindings: []const BufferBinding, grid: usize) Error!void {
        var bindings_handles = try collectBindingHandles(bindings);
        ffi.prg_cmdbuf_encode_offsets(self.handle, pipeline.handle, bindings_handles.handles[0..bindings_handles.len].ptr, bindings_handles.offsets[0..bindings_handles.len].ptr, bindings_handles.len, grid);
    }

    /// Encode one kernel with a fixed threadgroup width into this command buffer.
    pub fn dispatch1DWithThreadgroup(self: *CommandBuffer, pipeline: Pipeline, buffers: []const Buffer, grid: usize, threads_per_threadgroup: usize) Error!void {
        std.debug.assert(threads_per_threadgroup != 0);
        var handles = try collectHandles(buffers);
        ffi.prg_cmdbuf_encode_tg(self.handle, pipeline.handle, handles.handles[0..handles.len].ptr, handles.len, grid, threads_per_threadgroup);
    }

    /// Encode a 3-D threadgroup dispatch with explicit Metal buffer bindings.
    /// This is the minimal command shape required by Kestrel's MLX GEMM kernels:
    /// A/B/D/params are not bound contiguously, and the launcher must dispatch
    /// threadgroups rather than logical threads.
    pub fn dispatchThreadgroups3D(
        self: *CommandBuffer,
        pipeline: Pipeline,
        buffers: []const IndexedBuffer,
        threadgroups_per_grid: Grid3D,
        threads_per_threadgroup: Grid3D,
    ) Error!void {
        std.debug.assert(threadgroups_per_grid.x != 0);
        std.debug.assert(threadgroups_per_grid.y != 0);
        std.debug.assert(threadgroups_per_grid.z != 0);
        std.debug.assert(threads_per_threadgroup.x != 0);
        std.debug.assert(threads_per_threadgroup.y != 0);
        std.debug.assert(threads_per_threadgroup.z != 0);
        var bindings = try collectIndexedHandles(buffers);
        ffi.prg_cmdbuf_encode_threadgroups_3d(
            self.handle,
            pipeline.handle,
            bindings.handles[0..bindings.len].ptr,
            bindings.indices[0..bindings.len].ptr,
            bindings.offsets[0..bindings.len].ptr,
            bindings.len,
            threadgroups_per_grid.x,
            threadgroups_per_grid.y,
            threadgroups_per_grid.z,
            threads_per_threadgroup.x,
            threads_per_threadgroup.y,
            threads_per_threadgroup.z,
        );
    }

    pub fn updateFence(self: *CommandBuffer, fence: Fence) void {
        ffi.prg_cmdbuf_update_fence(self.handle, fence.handle);
    }

    pub fn waitFence(self: *CommandBuffer, fence: Fence) void {
        ffi.prg_cmdbuf_wait_fence(self.handle, fence.handle);
    }

    /// End encoding, commit, and block until the GPU finishes. Consumes `self`.
    pub fn commitAndWait(self: *CommandBuffer) Error!void {
        const rc = ffi.prg_cmdbuf_commit_wait(self.handle);
        self.* = undefined;
        if (rc != 0) return error.DispatchFailed;
    }

    /// End encoding and commit without waiting. The returned value must be
    /// waited before buffers referenced by this command are reused unsafely.
    pub fn commit(self: *CommandBuffer) PendingCommandBuffer {
        const handle = self.handle;
        ffi.prg_cmdbuf_commit(handle);
        self.* = undefined;
        return .{ .handle = handle };
    }

    /// Discard without committing (error-cleanup path). Consumes `self`.
    pub fn abort(self: *CommandBuffer) void {
        ffi.prg_cmdbuf_destroy(self.handle);
        self.* = undefined;
    }
};

pub const PendingCommandBuffer = struct {
    handle: *ffi.CmdBuf,

    pub fn wait(self: *PendingCommandBuffer) Error!void {
        const rc = ffi.prg_cmdbuf_wait_destroy(self.handle);
        self.* = undefined;
        if (rc != 0) return error.DispatchFailed;
    }

    pub const Interval = struct { start_ns: u64, duration_ns: u64 };

    /// Start time and duration from Metal after the command completes.
    pub fn waitTimed(self: *PendingCommandBuffer) Error!?Interval {
        var interval: Interval = undefined;
        const rc = ffi.prg_cmdbuf_wait_destroy_timed(self.handle, &interval.duration_ns, &interval.start_ns);
        self.* = undefined;
        if (rc != 0) return error.DispatchFailed;
        if (interval.start_ns == 0 or interval.duration_ns == 0) return null;
        return interval;
    }

    pub fn waitProfile(self: *PendingCommandBuffer) Error!?u64 {
        var gpu_time_ns: u64 = 0;
        const rc = ffi.prg_cmdbuf_wait_destroy_profile(self.handle, &gpu_time_ns);
        self.* = undefined;
        if (rc != 0) return error.DispatchFailed;
        if (gpu_time_ns == 0) return null;
        return gpu_time_ns;
    }
};

const workspace_scratch_slot_count = 2048;
const workspace_constant_slot_count = 32768;

/// Reusable scratch buffers for repeated token forwards. A token step uses a
/// deterministic scratch allocation order; after commit/wait, those buffers can
/// be reused by the next token instead of recreated through Metal.
pub const ScratchPool = struct {
    buffers: [workspace_scratch_slot_count]?Buffer = [_]?Buffer{null} ** workspace_scratch_slot_count,
    constants: [workspace_constant_slot_count]?Buffer = [_]?Buffer{null} ** workspace_constant_slot_count,
    bytes: usize = 0,

    pub fn deinit(self: *ScratchPool) void {
        self.trim(0, 0, 0);
    }

    /// Release idle slots from the tail, leaving the live prefix in place.
    fn trim(self: *ScratchPool, scratch: usize, constants: usize, limit: usize) void {
        inline for (.{ self.buffers[scratch..], self.constants[constants..] }) |slots| {
            var i = slots.len;
            while (i != 0 and self.bytes > limit) {
                i -= 1;
                const slot = &slots[i];
                const buffer = if (slot.*) |*b| b else continue;
                self.bytes -= buffer.length;
                buffer.destroy();
                slot.* = null;
            }
        }
    }

    /// Sum the capacities of all retained Metal buffers, including slots
    /// that were not used by the last command.
    pub fn retainedBytes(self: *const ScratchPool) usize {
        return self.bytes;
    }

    fn getScratch(self: *ScratchPool, device: *Device, index: usize, length: usize) Error!Buffer {
        return self.getFromSlots(&self.buffers, device, index, length, .private);
    }

    /// For a fixed sequence of allocations with varying row counts, grow
    /// each slot in place. Each view exposes only the bytes for this call.
    fn getGrowing(self: *ScratchPool, device: *Device, index: usize, length: usize) Error!Buffer {
        if (index >= self.buffers.len) return error.TooManyBuffers;
        if (self.buffers[index]) |buf| {
            if (buf.length >= length) {
                var view = buf;
                view.length = length;
                return view;
            }
        }
        return self.getScratch(device, index, length);
    }

    /// Reuse the smallest free buffer large enough for this temporary.
    /// Live slots before index are never moved. Keep allocation capacity in
    /// the pool and report only the requested length to the caller.
    fn getBySize(self: *ScratchPool, device: *Device, index: usize, length: usize) Error!Buffer {
        if (index >= self.buffers.len) return error.TooManyBuffers;
        var best: ?usize = null;
        for (self.buffers[index..], index..) |slot, i| {
            const buf = slot orelse {
                if (best == null) {
                    self.buffers[i] = try device.createPrivateBuffer(length);
                    self.bytes += length;
                    best = i;
                }
                break;
            };
            if (buf.length < length) continue;
            if (best == null or buf.length < self.buffers[best.?].?.length) best = i;
            if (buf.length == length) break;
        }
        // A long-lived pool can fill up with buffers smaller than this
        // request. The slot at index is idle. Grow it just as for an
        // indexed allocation, keeping the live prefix and its handles.
        const chosen = best orelse return self.getScratch(device, index, length);
        if (chosen != index) std.mem.swap(?Buffer, &self.buffers[index], &self.buffers[chosen]);
        var view = self.buffers[index].?;
        view.length = length;
        return view;
    }

    fn getConstant(self: *ScratchPool, device: *Device, index: usize, length: usize) Error!Buffer {
        return self.getFromSlots(&self.constants, device, index, length, .shared);
    }

    const Storage = enum { shared, private };

    fn getFromSlots(self: *ScratchPool, slots: []?Buffer, device: *Device, index: usize, length: usize, storage: Storage) Error!Buffer {
        if (index >= slots.len) return error.TooManyBuffers;
        if (slots[index]) |*buffer| {
            if (buffer.length == length) return buffer.*;
            self.bytes -= buffer.length;
            buffer.destroy();
            slots[index] = null;
        }
        const buffer = switch (storage) {
            .shared => try device.createSharedBuffer(length),
            .private => try device.createPrivateBuffer(length),
        };
        slots[index] = buffer;
        self.bytes += length;
        return buffer;
    }
};

/// A batched encode scope: one command buffer plus a free-list of scratch buffers
/// whose lifetime must extend to the single commit (the GPU runs the encoded
/// kernels only at commit, so per-call scratch cannot be freed earlier). Encode
/// kernels via `self.cmd`, allocate intermediates via `scratch`/`u32buf`/`f32buf`,
/// then `commitAndWait` — which commits, blocks, and frees all the scratch.
pub const Workspace = struct {
    device: *Device,
    queue: *Queue,
    cmd: CommandBuffer,
    scratch_pool: *ScratchPool,
    n: usize = 0,
    const_n: usize = 0,
    /// Bind one constant buffer per distinct 32-bit value in this command
    /// buffer, so a long encode does not allocate thousands of 4-byte
    /// buffers. Constants are immutable once encoded, so sharing them is
    /// safe; off by default.
    reuse_scalars: bool = false,
    /// Use best-fit private buffers for stages with different scratch shapes.
    recycle_intermediates: bool = false,
    /// Retain the largest allocation at each scratch index across commands.
    grow_intermediates: bool = false,
    byte_limit: usize = std.math.maxInt(usize),
    scalar_count: usize = 0,
    scalar_bits: [256]u32 = undefined,
    scalar_bufs: [256]Buffer = undefined,

    pub fn beginWithScratchPool(device: *Device, queue: *Queue, scratch_pool: *ScratchPool) Error!Workspace {
        return .{ .device = device, .queue = queue, .cmd = try queue.beginCommandBuffer(), .scratch_pool = scratch_pool };
    }

    /// Concurrent-encoder variant for the one-token decode path: dispatches
    /// may overlap, and the encode code owns correctness by calling
    /// `Workspace.barrier` between every dependent stage.
    pub fn beginConcurrentWithScratchPool(device: *Device, queue: *Queue, scratch_pool: *ScratchPool) Error!Workspace {
        return .{ .device = device, .queue = queue, .cmd = try queue.beginConcurrentCommandBuffer(), .scratch_pool = scratch_pool };
    }

    /// Buffer-scope memory barrier; no-op on serial workspaces.
    pub fn barrier(self: *Workspace) void {
        self.cmd.barrier();
    }

    /// End a stage whose private temporaries are all dead. The next stage may
    /// overwrite them after the GPU barrier. CPU-written constants stay live
    /// for the entire command buffer, including when recycling is enabled.
    pub fn finishStage(self: *Workspace) void {
        self.barrier();
        if (self.recycle_intermediates) self.n = 0;
    }

    /// Bound indexed pools across changes of shape, including while a new
    /// prefix is replacing an old one. Only unused slots may be reclaimed.
    pub fn limitScratch(self: *Workspace, bytes: usize) void {
        std.debug.assert(self.n == 0 and self.const_n == 0 and !self.recycle_intermediates and !self.grow_intermediates);
        self.byte_limit = bytes;
        self.scratch_pool.trim(0, 0, bytes);
    }

    fn makeRoom(self: *Workspace, slots: []const ?Buffer, index: usize, length: usize) Error!void {
        if (self.byte_limit == std.math.maxInt(usize)) return;
        if (index >= slots.len) return error.TooManyBuffers;
        const pool = self.scratch_pool;
        const old = if (slots[index]) |b| b.length else 0;
        if (length <= self.byte_limit - pool.bytes + old) return;
        // The slot being replaced may itself be released by trim.
        if (length > self.byte_limit) return error.BufferCreateFailed;
        pool.trim(self.n, self.const_n, self.byte_limit - length);
        if (pool.bytes > self.byte_limit - length) return error.BufferCreateFailed;
    }

    /// A tracked scratch buffer, freed by commitAndWait/abort (not the caller).
    pub fn scratch(self: *Workspace, length: usize) Error!Buffer {
        try self.makeRoom(&self.scratch_pool.buffers, self.n, length);
        const b = if (self.recycle_intermediates)
            try self.scratch_pool.getBySize(self.device, self.n, length)
        else if (self.grow_intermediates)
            try self.scratch_pool.getGrowing(self.device, self.n, length)
        else
            try self.scratch_pool.getScratch(self.device, self.n, length);
        self.n += 1;
        return b;
    }

    /// Host-written input kept alive across all stages of this workspace.
    pub fn constant(self: *Workspace, length: usize) Error!Buffer {
        try self.makeRoom(&self.scratch_pool.constants, self.const_n, length);
        const b = try self.scratch_pool.getConstant(self.device, self.const_n, length);
        self.const_n += 1;
        return b;
    }

    pub fn u32buf(self: *Workspace, v: u32) Error!Buffer {
        if (self.reuse_scalars) for (self.scalar_bits[0..self.scalar_count], self.scalar_bufs[0..self.scalar_count]) |bits, b| {
            if (bits == v) return b;
        };
        var b = try self.constant(@sizeOf(u32));
        b.slice(u32)[0] = v;
        if (self.reuse_scalars and self.scalar_count < self.scalar_bits.len) {
            self.scalar_bits[self.scalar_count] = v;
            self.scalar_bufs[self.scalar_count] = b;
            self.scalar_count += 1;
        }
        return b;
    }

    pub fn f32buf(self: *Workspace, v: f32) Error!Buffer {
        if (self.reuse_scalars) return self.u32buf(@bitCast(v));
        var b = try self.constant(@sizeOf(f32));
        b.slice(f32)[0] = v;
        return b;
    }

    pub fn valueBuf(self: *Workspace, comptime T: type, v: T) Error!Buffer {
        if ((T == i32 or T == u32 or T == f32) and self.reuse_scalars) return self.u32buf(@bitCast(v));
        var b = try self.constant(@sizeOf(T));
        b.slice(T)[0] = v;
        return b;
    }

    pub fn scratchMark(self: *const Workspace) usize {
        return self.n;
    }

    pub fn resetReusableScratchTo(self: *Workspace, mark: usize) void {
        std.debug.assert(mark <= self.n);
        self.n = mark;
    }

    pub fn commitAndWait(self: *Workspace) Error!void {
        defer self.freePool();
        try self.cmd.commitAndWait();
    }

    pub fn commitPooled(self: *Workspace) PendingCommandBuffer {
        defer self.freePool();
        return self.cmd.commit();
    }

    pub fn abort(self: *Workspace) void {
        self.cmd.abort();
        self.freePool();
    }

    fn freePool(self: *Workspace) void {
        self.n = 0;
        self.const_n = 0;
        self.scalar_count = 0;
    }
};

pub const Buffer = struct {
    handle: *ffi.Buffer,
    length: usize,
    accounted_length: usize,
    device: *Device,
    storage: Storage,

    const Storage = enum { shared, private };

    pub fn destroy(self: *Buffer) void {
        if (self.accounted_length != 0) self.device.memory.sub(self.accounted_length);
        ffi.prg_buffer_destroy(self.handle);
        self.* = undefined;
    }

    /// The buffer's CPU-visible contents as a typed slice.
    pub fn slice(self: Buffer, comptime T: type) []T {
        std.debug.assert(self.storage == .shared);
        std.debug.assert(self.length % @sizeOf(T) == 0);
        const raw = ffi.prg_buffer_contents(self.handle).?;
        const ptr: [*]T = @ptrCast(@alignCast(raw));
        return ptr[0..@divExact(self.length, @sizeOf(T))];
    }

    pub fn isHeapBacked(self: Buffer) bool {
        return self.accounted_length == 0;
    }

    pub fn makeAliasableIfHeapBacked(self: Buffer) void {
        if (self.isHeapBacked()) self.makeAliasable();
    }

    pub fn makeAliasable(self: Buffer) void {
        ffi.prg_resource_make_aliasable(@ptrCast(self.handle));
    }
};

pub const Library = struct {
    handle: *ffi.Library,

    pub fn destroy(self: *Library) void {
        ffi.prg_library_destroy(self.handle);
        self.* = undefined;
    }
};

pub const Pipeline = struct {
    handle: *ffi.Pipeline,

    pub fn destroy(self: *Pipeline) void {
        ffi.prg_pipeline_destroy(self.handle);
        self.* = undefined;
    }

    pub fn maxThreads(self: Pipeline) usize {
        return ffi.prg_pipeline_max_threads(self.handle);
    }
};

test "a stage recycles private buffers by capacity and keeps CPU constants alive" {
    var device = Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    const before = device.memory.current;
    {
        var pool: ScratchPool = .{};
        defer pool.deinit();
        var ws = try Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        defer ws.abort();
        ws.recycle_intermediates = true;
        const big = try ws.scratch(8192);
        const small = try ws.scratch(4096);
        const c1 = try ws.u32buf(1);
        ws.finishStage();
        const first = try ws.scratch(2048);
        const second = try ws.scratch(8192);
        const c2 = try ws.u32buf(2);
        try std.testing.expectEqual(small.handle, first.handle);
        try std.testing.expectEqual(@as(usize, 2048), first.length);
        try std.testing.expectEqual(big.handle, second.handle);
        try std.testing.expect(c1.handle != c2.handle);
        try std.testing.expectEqual(@as(u32, 1), c1.slice(u32)[0]);
        ws.finishStage();
        const exact = try ws.scratch(4096);
        try std.testing.expectEqual(small.handle, exact.handle);
        const larger = try ws.scratch(16384);
        try std.testing.expect(larger.handle != exact.handle);
        try std.testing.expectEqual(big.handle, (try ws.scratch(8192)).handle);
        ws.finishStage();
        ws.recycle_intermediates = false;
        ws.grow_intermediates = true;
        const grown = try ws.scratch(32768);
        for (0..4096) |i| {
            ws.resetReusableScratchTo(0);
            const view = try ws.scratch(1 + (i % 32) * 1024);
            try std.testing.expectEqual(grown.handle, view.handle);
            try std.testing.expectEqual(1 + (i % 32) * 1024, view.length);
        }
        try std.testing.expect(pool.buffers[3] == null);
    }
    try std.testing.expectEqual(before, device.memory.current);
}

test "a full scratch pool can still grow the last idle buffer" {
    var device = Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    const before = device.memory.current;
    var pool: ScratchPool = .{};
    defer pool.deinit();
    // Only the last slot is free. Simulate the preceding live prefix
    // without allocating thousands of buffers in the test.
    const last = pool.buffers.len - 1;
    const live = try pool.getScratch(&device, last - 1, 8192);
    _ = try pool.getScratch(&device, last, 1024);
    const grown = try pool.getBySize(&device, last, 4096);
    try std.testing.expectEqual(live.handle, pool.buffers[last - 1].?.handle);
    try std.testing.expectEqual(@as(usize, 4096), grown.length);
    try std.testing.expectEqual(@as(usize, 8192 + 4096), pool.retainedBytes());
    try std.testing.expectEqual(device.memory.current - before, pool.retainedBytes());
    try std.testing.expectEqual(grown.handle, (try pool.getBySize(&device, last, 512)).handle);
    try std.testing.expectError(error.TooManyBuffers, pool.getBySize(&device, last + 1, 512));
}

test "changing scratch shapes stay within budget even during slot replacement" {
    var device = Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    const before = device.memory.current;
    const limit = 16384;
    var pool: ScratchPool = .{};
    defer pool.deinit();
    {
        var ws = try Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        defer ws.abort();
        ws.limitScratch(limit);
        _ = try ws.scratch(1024);
        _ = try ws.scratch(1024);
        _ = try ws.scratch(12288);
        _ = try ws.constant(2048);
    }
    {
        var ws = try Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
        defer ws.abort();
        ws.limitScratch(limit);
        const live = try ws.scratch(1024);
        const c = try ws.u32buf(42);
        _ = try ws.scratch(14336);
        try std.testing.expect(pool.buffers[2] == null);
        try std.testing.expectEqual(live.handle, pool.buffers[0].?.handle);
        try std.testing.expectError(error.BufferCreateFailed, ws.constant(1024));
        try std.testing.expectEqual(@as(u32, 42), c.slice(u32)[0]);
        try std.testing.expectEqual(device.memory.current - before, pool.retainedBytes());
        try std.testing.expect(device.memory.peak <= before + limit);
    }
    var smaller = try Workspace.beginConcurrentWithScratchPool(&device, &queue, &pool);
    defer smaller.abort();
    smaller.limitScratch(2048);
    _ = try smaller.scratch(1024);
    try std.testing.expect(pool.retainedBytes() <= 2048);
    try std.testing.expectEqual(device.memory.current - before, pool.retainedBytes());
}

test "heap-backed buffers and fences are usable runtime primitives" {
    var device = Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return,
        else => return err,
    };
    defer device.destroy();

    const before = device.memory.current;
    {
        var heap = try device.createPrivateHeap(64 * 1024);
        defer heap.destroy();
        try std.testing.expectEqual(before + 64 * 1024, device.memory.current);

        {
            var heap_buffer = try heap.createPrivateBuffer(4096);
            defer heap_buffer.destroy();
            try std.testing.expectEqual(device.memory.current, before + 64 * 1024);
            try std.testing.expect(heap_buffer.isHeapBacked());
            heap_buffer.makeAliasable();
        }
    }
    try std.testing.expectEqual(before, device.memory.current);

    {
        var private_buffer = try device.createPrivateBuffer(4096);
        defer private_buffer.destroy();
        try std.testing.expect(!private_buffer.isHeapBacked());
    }

    var fence = try device.createFence();
    defer fence.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();

    var update = try queue.beginCommandBuffer();
    update.updateFence(fence);
    try update.commitAndWait();

    var wait = try queue.beginCommandBuffer();
    wait.waitFence(fence);
    try wait.commitAndWait();
}

test "idle refresh preserves the contents and lifetimes of both groups" {
    var device = Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();
    var source = try device.createSharedBuffer(16);
    defer source.destroy();
    var private = try device.createPrivateBuffer(16);
    defer private.destroy();
    @memset(source.slice(u8), 0x5a);
    try queue.copyBuffer(source, 0, private, 0, 16);
    const before = device.memory.current;
    {
        var set = IdleResidency.init(std.testing.allocator, &device, &.{ &.{source}, &.{private} }) orelse return error.SkipZigTest;
        defer set.deinit();
        try std.testing.expectEqual(before + 4, device.memory.current);
        try std.testing.expect(set.refresh(&queue));
        try std.testing.expect(set.refresh(&queue));
        try std.testing.expect(std.mem.allEqual(u8, source.slice(u8), 0x5a));
    }
    try std.testing.expectEqual(before, device.memory.current);
    @memset(source.slice(u8), 0);
    try queue.copyBuffer(private, 0, source, 0, 16);
    try std.testing.expect(std.mem.allEqual(u8, source.slice(u8), 0x5a));
}

test "blit copy moves bytes through a private buffer" {
    var device = Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return,
        else => return err,
    };
    defer device.destroy();
    var queue = try device.createQueue();
    defer queue.destroy();

    var source = try device.createSharedBuffer(16);
    defer source.destroy();
    var private = try device.createPrivateBuffer(16);
    defer private.destroy();
    var destination = try device.createSharedBuffer(16);
    defer destination.destroy();

    const src = source.slice(u8);
    for (src, 0..) |*value, index| value.* = @intCast(index + 1);
    @memset(destination.slice(u8), 0);

    try queue.copyBuffer(source, 0, private, 0, 16);
    try queue.copyBuffer(private, 0, destination, 0, 16);
    try std.testing.expectEqualSlices(u8, source.slice(u8), destination.slice(u8));
}

test "sparse planes preserve independent boundary words while growing, trimming and remapping" {
    var device = Device.create() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.destroy();
    if (!SparseGroup.supported(&device)) return error.SkipZigTest;
    var queue = try device.createQueue();
    defer queue.destroy();
    const bytes = 128 * 1024;
    var planes: [26]Buffer = undefined;
    var staging = try device.createSharedBuffer(8);
    defer staging.destroy();
    const before = device.memory.current;
    {
        var g = try SparseGroup.init(&device, &queue, &planes, 3, bytes);
        defer g.deinit();
        try std.testing.expectEqual(before, device.memory.current);
        try std.testing.expectError(error.InvalidSparseLayout, g.resize(4));
        const pair = staging.slice(u32);
        // The two words in a pair straddle a sparse heap boundary.
        try g.resize(2);
        for (planes, 1..) |plane, i| {
            pair[0] = @intCast(i);
            pair[1] = @intCast(i + 100);
            try queue.copyBuffer(staging, 0, plane, bytes - 4, 8);
        }
        try g.resize(3);
        try std.testing.expectEqual(before + 3 * bytes * planes.len, device.memory.current);
        for (planes, 1..) |plane, i| {
            @memset(pair, 0);
            try queue.copyBuffer(plane, bytes - 4, staging, 0, 8);
            try std.testing.expectEqual(i, pair[0]);
            try std.testing.expectEqual(i + 100, pair[1]);
        }
        try g.resize(1);
        try std.testing.expectEqual(before + bytes * planes.len, device.memory.current);
        try g.resize(2);
        for (planes, 1..) |plane, i| {
            pair[1] = @intCast(300 + i);
            try queue.copyBuffer(staging, 4, plane, bytes, 4);
            @memset(pair, 0);
            try queue.copyBuffer(plane, bytes - 4, staging, 0, 8);
            try std.testing.expectEqual(i, pair[0]);
            try std.testing.expectEqual(i + 300, pair[1]);
        }
        try g.resize(0);
        try std.testing.expectEqual(before, device.memory.current);
        try g.resize(1);
    }
    try std.testing.expectEqual(before, device.memory.current);
}
