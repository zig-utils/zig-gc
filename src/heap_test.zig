//! Unit tests for `zig-gc` — exercises cycles, garbage reclamation, weak/ephemeron
//! semantics, incremental/concurrent/parallel marking, nursery aging, relocation,
//! and OOM abort recovery.

const std = @import("std");
const builtin = @import("builtin");
const gc = @import("heap.zig");
const sync = @import("sync.zig");
const SlabPool = @import("slab_pool.zig").SlabPool;
const roots_mod = @import("roots.zig");
const stats_mod = @import("stats.zig");

const Heap = gc.Heap;
const RootStack = roots_mod.RootStack;
const RootNode = roots_mod.RootNode;
const RootArray = roots_mod.RootArray;
const GlobalRoots = roots_mod.GlobalRoots;
const PhaseTracker = stats_mod.PhaseTracker;
const CollectionPhaseBoundary = gc.CollectionPhaseBoundary;
const InteriorOwnership = gc.InteriorOwnership;
const RelocationRecord = gc.RelocationRecord;
const RelocationVisitor = gc.RelocationVisitor;
const StableCellId = gc.StableCellId;
const stable_cell_id_block_size = sync.stable_cell_id_block_size;
const allocateStableCellId = sync.allocateStableCellId;

const test_wild_addr: usize = if (@sizeOf(usize) >= 8) 0x1000_0000_0000 else 0x1000_0000;

// ---------------------------------------------------------------------------
// Tests — a toy runtime binding exercising cycles, garbage, weak edges, and
// finalizers, asserting *exact* reclamation (the collector is precise).
// ---------------------------------------------------------------------------

test "relocation visitor resolves moved cells and preserves pinned cells" {
    const Kind = enum { object, string };
    const Record = RelocationRecord(Kind);
    const Visitor = RelocationVisitor(Kind);
    var old_object: u64 = 1;
    var new_object: u64 = 2;
    var pinned_string: u64 = 3;
    const records = [_]Record{.{
        .id = .init(17),
        .kind = .object,
        .size = @sizeOf(u64),
        .old_payload = &old_object,
        .new_payload = &new_object,
    }};
    const ForwardingEntry = @import("relocation.zig").ForwardingEntry;
    var forwarding: std.AutoHashMapUnmanaged(usize, ForwardingEntry) = .empty;
    defer forwarding.deinit(std.testing.allocator);
    try forwarding.put(std.testing.allocator, @intFromPtr(&old_object), .{
        .new_payload = &new_object,
        .id = .init(17),
    });
    const visitor = Visitor{ .records = &records, .forwarding = &forwarding };

    try std.testing.expectEqual(@as(*anyopaque, &new_object), visitor.resolve(&old_object));
    try std.testing.expectEqual(@as(*anyopaque, &pinned_string), visitor.resolve(&pinned_string));
    try std.testing.expectEqual(&new_object, visitor.resolveTyped(u64, &old_object));
    var slot: ?*u64 = &old_object;
    visitor.resolveSlot(u64, &slot);
    try std.testing.expectEqual(@as(?*u64, &new_object), slot);
    var slice = [_]?*u64{ &old_object, null, &pinned_string };
    visitor.resolveSlice(u64, &slice);
    try std.testing.expectEqual(@as(?*u64, &new_object), slice[0]);
    try std.testing.expectEqual(@as(?*u64, null), slice[1]);
    try std.testing.expectEqual(@as(?*u64, &pinned_string), slice[2]);
    try std.testing.expect(visitor.moved(&old_object));
    try std.testing.expect(!visitor.moved(&pinned_string));
    try std.testing.expectEqual(@as(u64, 17), @backingInt(visitor.stableId(&old_object).?));
    try std.testing.expectEqual(@as(?StableCellId, null), visitor.stableId(&pinned_string));
}

const TestRT = struct {
    pub const Kind = enum { node };

    const Node = struct {
        strong: ?*Node = null,
        weak: ?*anyopaque = null,
        id: u32 = 0,
    };

    roots: std.ArrayListUnmanaged(*Node) = .empty,
    finalized: std.ArrayListUnmanaged(u32) = .empty,
    conservative_words: []const usize = &.{},
    atomic_weak_root: ?*std.atomic.Value(?*anyopaque) = null,
    after_weak_roots_calls: usize = 0,
    after_sweep_calls: usize = 0,
    finalized_at_last_after_sweep: usize = 0,
    alloc_lock_probe: ?*std.atomic.Value(u32) = null,
    after_sweep_under_alloc_lock: bool = false,
    publication_gate_probe: ?*std.atomic.Value(bool) = null,
    after_sweep_before_publication_reopened: bool = false,
    collection_phase_boundaries: [64]CollectionPhaseBoundary = undefined,
    collection_phase_boundary_len: usize = 0,
    phase_boundary_len_at_after_sweep: usize = 0,
    relocation_reserve_limit: usize = std.math.maxInt(usize),
    relocation_reserve_calls: usize = 0,
    relocation_rollbacks: usize = 0,
    relocation_commits: usize = 0,
    relocation_root_verifications: usize = 0,
    relocation_cell_verifications: usize = 0,

    pub fn traceRoots(self: *TestRT, v: anytype) void {
        for (self.roots.items) |n| v.mark(n);
        for (self.conservative_words) |word| v.markConservativeWord(word);
        if (self.atomic_weak_root) |slot| v.markWeakAtomic(slot);
    }

    pub fn afterWeakRoots(self: *TestRT) void {
        self.after_weak_roots_calls += 1;
    }

    pub fn afterSweep(self: *TestRT) void {
        self.after_sweep_calls += 1;
        self.phase_boundary_len_at_after_sweep = self.collection_phase_boundary_len;
        self.finalized_at_last_after_sweep = self.finalized.items.len;
        if (self.alloc_lock_probe) |lock|
            self.after_sweep_under_alloc_lock = lock.load(.monotonic) != 0;
        if (self.publication_gate_probe) |gate|
            self.after_sweep_before_publication_reopened = !gate.load(.acquire);
    }

    pub fn collectionPhaseBoundary(self: *TestRT, boundary: CollectionPhaseBoundary) void {
        if (self.collection_phase_boundary_len < self.collection_phase_boundaries.len) {
            self.collection_phase_boundaries[self.collection_phase_boundary_len] = boundary;
            self.collection_phase_boundary_len += 1;
        }
    }

    pub fn trace(cell: *anyopaque, kind: Kind, v: anytype) void {
        switch (kind) {
            .node => {
                const n: *Node = @ptrCast(@alignCast(cell));
                if (n.id == std.math.maxInt(u32) - 1 and v.concurrent()) {
                    v.deferToFinish(n);
                    return;
                }
                // Under a concurrent mark the mutator may store into `strong`
                // while we read it (it then fires the barrier, so the new target
                // is marked regardless). The read is `.acquire` and the mutator's
                // publishing store `.release`, so when the marker first reaches a
                // freshly built target through this slot it also observes that
                // target's field initialization (the release/acquire edge stands
                // in for the per-structure lock the real engine binding takes
                // around slot/element reads under a concurrent mark).
                const s = if (v.concurrent()) @atomicLoad(?*Node, &n.strong, .acquire) else n.strong;
                v.mark(s);
                v.markWeak(&n.weak);
            },
        }
    }

    pub fn canRelocate(_: *TestRT, cell: *anyopaque, kind: Kind) bool {
        return switch (kind) {
            .node => @as(*Node, @ptrCast(@alignCast(cell))).id != 99,
        };
    }

    pub fn canRelocateYoung(_: *TestRT, _: *anyopaque, _: Kind) bool {
        return true;
    }

    pub fn relocateRoots(self: *TestRT, v: anytype) void {
        for (self.roots.items) |*root|
            root.* = @ptrCast(@alignCast(v.resolve(root.*)));
        if (self.atomic_weak_root) |slot| {
            if (slot.load(.acquire)) |target|
                slot.store(v.resolve(target), .release);
        }
    }

    pub fn relocateCell(_: *TestRT, cell: *anyopaque, kind: Kind, v: anytype) void {
        switch (kind) {
            .node => {
                const n: *Node = @ptrCast(@alignCast(cell));
                if (n.strong) |strong| n.strong = @ptrCast(@alignCast(v.resolve(strong)));
                if (n.weak) |weak| n.weak = v.resolve(weak);
            },
        }
    }

    pub fn verifyRelocationRoots(self: *TestRT, v: anytype) void {
        self.relocation_root_verifications += 1;
        for (self.roots.items) |root|
            std.debug.assert(!v.moved(root));
    }

    pub fn verifyRelocationCell(self: *TestRT, cell: *anyopaque, kind: Kind, v: anytype) void {
        self.relocation_cell_verifications += 1;
        std.debug.assert(!v.moved(cell));
        switch (kind) {
            .node => {
                const node: *Node = @ptrCast(@alignCast(cell));
                if (node.strong) |strong| std.debug.assert(!v.moved(strong));
                if (node.weak) |weak| std.debug.assert(!v.moved(weak));
            },
        }
    }

    pub fn reserveRelocationCell(self: *TestRT, total: usize) ?*anyopaque {
        if (self.relocation_reserve_calls == self.relocation_reserve_limit) return null;
        self.relocation_reserve_calls += 1;
        const slab = std.testing.allocator.alignedAlloc(u8, .@"16", total) catch return null;
        return slab.ptr;
    }

    pub fn releaseRelocationReservation(self: *TestRT, allocation: *anyopaque, total: usize) void {
        self.relocation_rollbacks += 1;
        const base: [*]align(16) u8 = @ptrCast(@alignCast(allocation));
        std.testing.allocator.free(base[0..total]);
    }

    pub fn commitRelocationCell(self: *TestRT, old: *anyopaque, _: *anyopaque, total: usize) void {
        self.relocation_commits += 1;
        const base: [*]align(16) u8 = @ptrCast(@alignCast(old));
        std.testing.allocator.free(base[0..total]);
    }

    pub fn finalize(self: *TestRT, cell: *anyopaque, kind: Kind) void {
        switch (kind) {
            .node => {
                const n: *Node = @ptrCast(@alignCast(cell));
                self.finalized.append(std.testing.allocator, n.id) catch {};
            },
        }
    }
};

const BatchAllocTestRT = struct {
    pub const Kind = enum { node };
    const Node = struct { id: u32 = 0 };

    allocator: std.mem.Allocator,
    limit: usize = std.math.maxInt(usize),
    batch_calls: usize = 0,
    publish_batch_calls: usize = 0,
    published_cells: usize = 0,
    alloc_lock_probe: ?*std.atomic.Value(u32) = null,
    published_while_alloc_locked: bool = false,

    pub fn allocateCellBatch(self: *BatchAllocTestRT, total: usize, out: []*anyopaque) usize {
        self.batch_calls += 1;
        const wanted = @min(self.limit, out.len);
        var allocated: usize = 0;
        while (allocated < wanted) : (allocated += 1) {
            const slab = self.allocator.alignedAlloc(u8, .@"16", total) catch break;
            out[allocated] = @ptrCast(slab.ptr);
        }
        return allocated;
    }

    pub fn publishCellAllocationBatch(self: *BatchAllocTestRT, payloads: []*anyopaque, _: usize, payload_offset: usize) void {
        self.publish_batch_calls += 1;
        self.published_cells += payloads.len;
        if (self.alloc_lock_probe) |lock|
            self.published_while_alloc_locked = lock.load(.monotonic) != 0;
        for (payloads) |payload| std.debug.assert(@intFromPtr(payload) > payload_offset);
    }

    pub fn allCellsUseOwnedStorage(_: *BatchAllocTestRT) bool {
        return true;
    }

    pub fn traceRoots(_: *BatchAllocTestRT, _: anytype) void {}
    pub fn trace(_: *anyopaque, _: Kind, _: anytype) void {}
    pub fn finalize(_: *BatchAllocTestRT, _: *anyopaque, _: Kind) void {}
};

const ShardedBatchTestRT = struct {
    pub const Kind = enum { node };
    const Node = struct { id: usize = 0 };
    const max_cells = 4096;

    published: [max_cells]std.atomic.Value(?*anyopaque) = @splat(.init(null)),
    next_published: std.atomic.Value(usize) = .init(0),
    pause_allocate: std.atomic.Value(bool) = .init(false),
    allocate_ready: std.atomic.Value(bool) = .init(false),
    release_allocate: std.atomic.Value(bool) = .init(false),
    pause_publish: std.atomic.Value(bool) = .init(false),
    publish_ready: std.atomic.Value(bool) = .init(false),
    release_publish: std.atomic.Value(bool) = .init(false),

    pub const Iterator = struct {
        rt: *ShardedBatchTestRT,
        index: usize = 0,

        pub fn next(self: *Iterator) ?*anyopaque {
            while (self.index < self.rt.published.len) {
                const index = self.index;
                self.index += 1;
                if (self.rt.published[index].load(.acquire)) |allocation| return allocation;
            }
            return null;
        }
    };

    pub fn ownedCellIterator(self: *ShardedBatchTestRT) Iterator {
        return .{ .rt = self };
    }
    pub fn allCellsUseOwnedStorage(_: *ShardedBatchTestRT) bool {
        return true;
    }
    pub fn usesOwnedCellStorage(_: *ShardedBatchTestRT, _: usize) bool {
        return true;
    }
    pub fn allocateCellBatch(self: *ShardedBatchTestRT, total: usize, out: []*anyopaque) usize {
        var allocated: usize = 0;
        while (allocated < out.len) : (allocated += 1) {
            const slab = std.heap.page_allocator.alignedAlloc(u8, .@"16", total) catch break;
            out[allocated] = @ptrCast(slab.ptr);
        }
        if (self.pause_allocate.load(.acquire)) {
            self.allocate_ready.store(true, .release);
            while (!self.release_allocate.load(.acquire)) std.atomic.spinLoopHint();
        }
        return allocated;
    }
    pub fn publishCellAllocation(self: *ShardedBatchTestRT, allocation: *anyopaque, _: usize) void {
        const index = self.next_published.fetchAdd(1, .monotonic);
        std.debug.assert(index < self.published.len);
        self.published[index].store(allocation, .release);
    }
    pub fn publishCellAllocationBatch(self: *ShardedBatchTestRT, payloads: []*anyopaque, _: usize, payload_offset: usize) void {
        if (self.pause_publish.load(.acquire)) {
            self.publish_ready.store(true, .release);
            while (!self.release_publish.load(.acquire)) std.atomic.spinLoopHint();
        }
        const start = self.next_published.fetchAdd(payloads.len, .monotonic);
        std.debug.assert(start + payloads.len <= self.published.len);
        for (payloads, 0..) |payload, i| {
            const allocation: *anyopaque = @ptrFromInt(@intFromPtr(payload) - payload_offset);
            self.published[start + i].store(allocation, .release);
        }
    }
    pub fn unpublishCellAllocation(self: *ShardedBatchTestRT, allocation: *anyopaque, _: usize) void {
        for (&self.published) |*slot| {
            if (slot.load(.acquire) == allocation) {
                if (slot.cmpxchgStrong(allocation, null, .acq_rel, .acquire) == null) return;
            }
        }
        unreachable;
    }
    pub fn ownsCellAllocation(self: *ShardedBatchTestRT, allocation: *anyopaque) bool {
        for (&self.published) |*slot| if (slot.load(.acquire) == allocation) return true;
        return false;
    }
    pub fn freeCellStorageBatch(_: *ShardedBatchTestRT, total: usize, allocations: []*anyopaque) void {
        for (allocations) |allocation| {
            const base: [*]align(16) u8 = @ptrCast(@alignCast(allocation));
            std.heap.page_allocator.free(base[0..total]);
        }
    }
    pub fn traceRoots(_: *ShardedBatchTestRT, _: anytype) void {}
    pub fn trace(_: *anyopaque, _: Kind, _: anytype) void {}
    pub fn finalize(_: *ShardedBatchTestRT, _: *anyopaque, _: Kind) void {}
};

const SweepBatchTestRT = struct {
    pub const Kind = enum { node, large_node };
    const Node = struct { value: usize = 0 };
    const LargeNode = struct { bytes: [160]u8 = @splat(0) };

    allocator: std.mem.Allocator,
    release_calls: usize = 0,
    released_cells: usize = 0,
    smallest_batch: usize = std.math.maxInt(usize),
    largest_batch: usize = 0,

    pub fn traceRoots(_: *SweepBatchTestRT, _: anytype) void {}
    pub fn trace(_: *anyopaque, _: Kind, _: anytype) void {}
    pub fn finalize(_: *SweepBatchTestRT, _: *anyopaque, _: Kind) void {}

    pub fn freeCellStorageBatch(self: *SweepBatchTestRT, total: usize, allocations: []*anyopaque) void {
        self.release_calls += 1;
        self.released_cells += allocations.len;
        self.smallest_batch = @min(self.smallest_batch, allocations.len);
        self.largest_batch = @max(self.largest_batch, allocations.len);
        for (allocations) |allocation| {
            const base: [*]align(16) u8 = @ptrCast(@alignCast(allocation));
            self.allocator.free(base[0..total]);
        }
    }
};

const OwnedCellTestRT = struct {
    pub const Kind = enum { node };
    const Node = struct { value: u32 = 0 };

    owned_header: ?*anyopaque = null,
    owned_start: usize = 0,
    owned_end: usize = 0,
    owned_empty_address: usize = 0,
    conservative_words: []const usize = &.{},
    classify_calls: usize = 0,
    live: bool = false,
    publish_calls: usize = 0,
    unpublish_calls: usize = 0,

    pub fn traceRoots(self: *OwnedCellTestRT, v: anytype) void {
        for (self.conservative_words) |word| v.markConservativeWord(word);
    }
    pub fn trace(_: *anyopaque, _: Kind, _: anytype) void {}
    pub fn finalize(self: *OwnedCellTestRT, _: *anyopaque, _: Kind) void {
        self.live = false;
    }
    pub fn publishCellAllocation(self: *OwnedCellTestRT, allocation: *anyopaque, _: usize) void {
        std.debug.assert(!self.live);
        self.owned_header = allocation;
        self.live = true;
        self.publish_calls += 1;
    }
    pub fn unpublishCellAllocation(self: *OwnedCellTestRT, allocation: *anyopaque, _: usize) void {
        std.debug.assert(self.live and self.owned_header == allocation);
        self.live = false;
        self.unpublish_calls += 1;
    }
    pub fn usesOwnedCellStorage(_: *OwnedCellTestRT, _: usize) bool {
        return true;
    }
    pub fn ownsCellAllocation(self: *OwnedCellTestRT, allocation: *anyopaque) bool {
        return self.live and allocation == self.owned_header;
    }
    pub fn classifyConservativeInterior(self: *OwnedCellTestRT, address: usize) InteriorOwnership {
        self.classify_calls += 1;
        if (address == self.owned_empty_address) return .owned_empty;
        if (self.owned_header) |header| {
            if (address >= self.owned_start and address < self.owned_end)
                return .{ .allocation = header };
        }
        return .outside;
    }
    pub fn allCellsUseOwnedStorage(_: *OwnedCellTestRT) bool {
        return true;
    }
};

const OwnedIterationTestRT = struct {
    pub const Kind = enum { node };
    const Node = struct {
        id: u32 = 0,
        strong: ?*Node = null,
        weak: ?*anyopaque = null,
    };

    roots: [2]?*Node = .{ null, null },
    published: [16]?*anyopaque = @splat(null),
    finalized: [16]u32 = @splat(0),
    finalized_len: usize = 0,

    pub const Iterator = struct {
        rt: *OwnedIterationTestRT,
        index: usize = 0,

        pub fn next(self: *Iterator) ?*anyopaque {
            while (self.index < self.rt.published.len) {
                const index = self.index;
                self.index += 1;
                if (self.rt.published[index]) |allocation| return allocation;
            }
            return null;
        }
    };

    pub fn ownedCellIterator(self: *OwnedIterationTestRT) Iterator {
        return .{ .rt = self };
    }
    pub fn allCellsUseOwnedStorage(_: *OwnedIterationTestRT) bool {
        return true;
    }
    pub fn usesOwnedCellStorage(_: *OwnedIterationTestRT, _: usize) bool {
        return true;
    }
    pub fn ownsCellAllocation(self: *OwnedIterationTestRT, allocation: *anyopaque) bool {
        for (self.published) |candidate| if (candidate == allocation) return true;
        return false;
    }
    pub fn publishCellAllocation(self: *OwnedIterationTestRT, allocation: *anyopaque, _: usize) void {
        for (&self.published) |*slot| {
            if (slot.* == null) {
                slot.* = allocation;
                return;
            }
        }
        unreachable;
    }
    pub fn unpublishCellAllocation(self: *OwnedIterationTestRT, allocation: *anyopaque, _: usize) void {
        for (&self.published) |*slot| {
            if (slot.* == allocation) {
                slot.* = null;
                return;
            }
        }
        unreachable;
    }
    pub fn traceRoots(self: *OwnedIterationTestRT, v: anytype) void {
        for (self.roots) |root| v.mark(root);
    }
    pub fn trace(cell: *anyopaque, _: Kind, v: anytype) void {
        const node: *Node = @ptrCast(@alignCast(cell));
        v.mark(node.strong);
        v.markWeak(&node.weak);
    }
    pub fn traceOldOnMinor(_: Kind) bool {
        return true;
    }
    pub fn finalize(self: *OwnedIterationTestRT, cell: *anyopaque, _: Kind) void {
        const node: *Node = @ptrCast(@alignCast(cell));
        self.finalized[self.finalized_len] = node.id;
        self.finalized_len += 1;
    }
};

const FreeCountingAllocator = struct {
    inner: std.mem.Allocator,
    free_calls: usize = 0,
    watched_free_len: ?usize = null,
    watched_free_calls: usize = 0,

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *FreeCountingAllocator = @ptrCast(@alignCast(ctx));
        return self.inner.vtable.alloc(self.inner.ptr, len, alignment, ret_addr);
    }

    fn resizeFn(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *FreeCountingAllocator = @ptrCast(@alignCast(ctx));
        return self.inner.vtable.resize(self.inner.ptr, mem, alignment, new_len, ret_addr);
    }

    fn remapFn(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *FreeCountingAllocator = @ptrCast(@alignCast(ctx));
        return self.inner.vtable.remap(self.inner.ptr, mem, alignment, new_len, ret_addr);
    }

    fn freeFn(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *FreeCountingAllocator = @ptrCast(@alignCast(ctx));
        self.free_calls += 1;
        if (self.watched_free_len == mem.len) self.watched_free_calls += 1;
        self.inner.vtable.free(self.inner.ptr, mem, alignment, ret_addr);
    }

    const vtable: std.mem.Allocator.VTable = .{
        .alloc = allocFn,
        .resize = resizeFn,
        .remap = remapFn,
        .free = freeFn,
    };

    fn allocator(self: *FreeCountingAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }
};

test "stable cell metadata is process-unique, batched, and never recycled" {
    const a = std.testing.allocator;
    var first_rt = TestRT{};
    defer first_rt.roots.deinit(a);
    defer first_rt.finalized.deinit(a);
    var second_rt = TestRT{};
    defer second_rt.roots.deinit(a);
    defer second_rt.finalized.deinit(a);

    var first = Heap(TestRT).init(a, &first_rt);
    defer first.deinit();
    var second = Heap(TestRT).init(a, &second_rt);
    defer second.deinit();

    const N = TestRT.Node;
    const rooted = try first.create(N, .node);
    rooted.* = .{ .id = 1 };
    try first_rt.roots.append(a, rooted);
    const other_heap = try second.create(N, .node);
    other_heap.* = .{ .id = 2 };

    var batch: [4]*N = undefined;
    try std.testing.expectEqual(batch.len, try first.createBatch(N, .node, &batch));
    for (batch, 0..) |node, i| node.* = .{ .id = @intCast(i + 10) };

    var ids: [6]StableCellId = undefined;
    ids[0] = first.cellMetadata(rooted).?.id;
    ids[1] = second.cellMetadata(other_heap).?.id;
    for (batch, 0..) |node, i| ids[i + 2] = first.cellMetadata(node).?.id;
    for (ids, 0..) |id, i| {
        try std.testing.expect(@backingInt(id) != 0);
        for (ids[0..i]) |prior| try std.testing.expect(id != prior);
    }
    try std.testing.expectEqual(@sizeOf(N), first.cellMetadata(rooted).?.size);
    try std.testing.expectEqual(TestRT.Kind.node, first.cellMetadata(rooted).?.kind);

    var unmanaged: N = .{ .id = 99 };
    try std.testing.expectEqual(@as(?Heap(TestRT).CellMetadata, null), first.cellMetadata(&unmanaged));
    try std.testing.expectEqual(@as(?Heap(TestRT).CellMetadata, null), first.cellMetadata(null));

    const doomed = try first.create(N, .node);
    doomed.* = .{ .id = 20 };
    const doomed_id = first.cellMetadata(doomed).?.id;
    first.collect();
    try std.testing.expectEqual(@as(?Heap(TestRT).CellMetadata, null), first.cellMetadata(doomed));
    const replacement = try first.create(N, .node);
    replacement.* = .{ .id = 21 };
    try std.testing.expect(first.cellMetadata(replacement).?.id != doomed_id);
}

test "stable cell identity blocks stay unique across allocator threads" {
    if (builtin.single_threaded) return error.SkipZigTest;

    const thread_count = 8;
    const ids_per_thread: usize = stable_cell_id_block_size + 17;
    const ids = try std.testing.allocator.alloc(u64, thread_count * ids_per_thread);
    defer std.testing.allocator.free(ids);

    const Runner = struct {
        fn run(out: []u64) void {
            for (out) |*id| id.* = @backingInt(allocateStableCellId());
        }
    };
    var threads: [thread_count]std.Thread = undefined;
    for (&threads, 0..) |*thread, i| {
        const start = i * ids_per_thread;
        thread.* = try std.Thread.spawn(.{}, Runner.run, .{ids[start..][0..ids_per_thread]});
    }
    for (&threads) |*thread| thread.join();

    std.mem.sort(u64, ids, {}, std.sort.asc(u64));
    try std.testing.expect(ids[0] != 0);
    for (ids[1..], ids[0 .. ids.len - 1]) |id, prior| {
        try std.testing.expect(id != prior);
    }
}

test "64-bit header stays 32 bytes and packed flags transition independently" {
    const H = Heap(TestRT);
    if (@sizeOf(usize) == 8) try std.testing.expectEqual(@as(usize, 32), @sizeOf(H.Header));

    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);
    var heap = H.init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const node = try heap.create(TestRT.Node, .node);
    node.* = .{ .id = 1 };
    const header = H.headerOf(node);
    try std.testing.expect(H.headerFlagLoad(header, H.header_young, .acquire));
    try std.testing.expect(!H.headerFlagLoad(header, H.header_marked, .acquire));
    try std.testing.expect(H.headerFlagSetIfClear(header, H.header_marked, .acq_rel));
    try std.testing.expect(!H.headerFlagSetIfClear(header, H.header_marked, .acq_rel));
    try std.testing.expect(H.headerFlagSetIfClear(header, H.header_remembered_owner, .acq_rel));
    try std.testing.expect(H.headerFlagSetIfClear(header, H.header_remembered_target, .acq_rel));
    H.headerFlagStore(header, H.header_marked, false, .release);
    try std.testing.expect(!H.headerFlagLoad(header, H.header_marked, .acquire));
    try std.testing.expect(H.headerFlagLoad(header, H.header_young, .acquire));
    try std.testing.expect(H.headerFlagLoad(header, H.header_remembered_owner, .acquire));
    try std.testing.expect(H.headerFlagLoad(header, H.header_remembered_target, .acquire));
}

test "mark-sweep: cycles survive via a root, garbage is swept, weak edges clear" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();

    const N = TestRT.Node;
    // root -> A <-> B (a cycle); C is reachable only by a weak edge from B.
    const A = try heap.create(N, .node);
    A.* = .{ .id = 1 };
    const B = try heap.create(N, .node);
    B.* = .{ .id = 2 };
    const C = try heap.create(N, .node);
    C.* = .{ .id = 3 };
    A.strong = B;
    B.strong = A;
    B.weak = C;
    try rt.roots.append(a, A);

    try std.testing.expectEqual(@as(usize, 3), heap.live_cells);

    heap.collect();
    // The cycle is kept alive by the root; C (weak-only) is collected.
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 1), rt.finalized.items.len);
    try std.testing.expectEqual(@as(u32, 3), rt.finalized.items[0]);
    // The weak edge was nulled before C's storage was freed.
    try std.testing.expectEqual(@as(?*anyopaque, null), B.weak);

    // Drop the root: the whole cycle becomes unreachable and is reclaimed.
    rt.roots.clearRetainingCapacity();
    heap.collect();
    try std.testing.expectEqual(@as(usize, 0), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 3), rt.finalized.items.len);
}

test "mark-work OOM aborts before sweep and the heap remains reusable" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var unavailable = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(unavailable.allocator());
    defer heap.deinit();

    const root = try heap.create(TestRT.Node, .node);
    root.* = .{ .id = 1 };
    const child = try heap.create(TestRT.Node, .node);
    child.* = .{ .id = 2 };
    root.strong = child;
    try rt.roots.append(a, root);

    const compaction = heap.collectAndCompact();
    try std.testing.expect(unavailable.has_induced_failure);
    try std.testing.expectEqual(Heap(TestRT).CompactionStatus.out_of_memory, compaction.status);
    try std.testing.expect(heap.markWorkPublicationFailed());
    try std.testing.expect(!heap.marking.load(.acquire));
    try std.testing.expect(!heap.concurrent.load(.acquire));
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    const aborted = heap.accounting();
    try std.testing.expectEqual(@as(usize, 0), aborted.collections);
    try std.testing.expectEqual(@as(usize, 1), aborted.aborted_collections);
    try std.testing.expectEqual(@as(usize, 0), rt.after_sweep_calls);
    try std.testing.expectEqualSlices(CollectionPhaseBoundary, &.{
        .full_prepare_begin,
        .full_trace_begin,
        .full_abort,
    }, rt.collection_phase_boundaries[0..rt.collection_phase_boundary_len]);

    // The abort leaves mark bits disposable, not authoritative. Once scratch
    // allocation recovers, a fresh whiten/trace pass preserves the graph and a
    // later root removal reclaims it normally.
    unavailable.fail_index = std.math.maxInt(usize);
    heap.collect();
    try std.testing.expect(!heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    rt.roots.clearRetainingCapacity();
    heap.collect();
    try std.testing.expectEqual(@as(usize, 0), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 2), rt.finalized.items.len);
}

test "weak-work OOM preserves the slot and aborts before reclaim" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    // The mark-stack reserve is allocation zero; fail the following weak-slot
    // reserve so strong marking can complete but weak ownership cannot.
    var unavailable = std.testing.FailingAllocator.init(a, .{ .fail_index = 1 });
    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(unavailable.allocator());
    defer heap.deinit();

    const root = try heap.create(TestRT.Node, .node);
    root.* = .{ .id = 1 };
    const weak_target = try heap.create(TestRT.Node, .node);
    weak_target.* = .{ .id = 2 };
    root.weak = weak_target;
    try rt.roots.append(a, root);

    heap.collect();
    try std.testing.expect(unavailable.has_induced_failure);
    try std.testing.expect(heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(?*anyopaque, weak_target), root.weak);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    try std.testing.expectEqual(@as(usize, 0), rt.after_sweep_calls);

    unavailable.fail_index = std.math.maxInt(usize);
    heap.collect();
    try std.testing.expect(!heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
    try std.testing.expectEqual(@as(?*anyopaque, null), root.weak);
    try std.testing.expectEqual(@as(usize, 1), rt.finalized.items.len);
    try std.testing.expectEqual(@as(u32, 2), rt.finalized.items[0]);
}

test "stop-the-world compaction rewrites cycles weak roots and pinned edges" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();

    const N = TestRT.Node;
    const old_a = try heap.create(N, .node);
    old_a.* = .{ .id = 1 };
    const old_b = try heap.create(N, .node);
    old_b.* = .{ .id = 2 };
    const dead = try heap.create(N, .node);
    dead.* = .{ .id = 3 };
    const weak_survivor = try heap.create(N, .node);
    weak_survivor.* = .{ .id = 4 };
    const pinned = try heap.create(N, .node);
    pinned.* = .{ .id = 99 };
    old_a.strong = old_b;
    old_a.weak = weak_survivor;
    old_b.strong = old_a;
    old_b.weak = dead;
    pinned.strong = old_b;
    try rt.roots.append(a, old_a);
    try rt.roots.append(a, pinned);
    try rt.roots.append(a, weak_survivor);

    const old_a_id = heap.cellMetadata(old_a).?.id;
    const old_b_id = heap.cellMetadata(old_b).?.id;
    const weak_survivor_id = heap.cellMetadata(weak_survivor).?.id;
    const pinned_id = heap.cellMetadata(pinned).?.id;

    const before = heap.accounting();
    const result = heap.collectAndCompact();
    try std.testing.expectEqual(Heap(TestRT).CompactionStatus.compacted, result.status);
    try std.testing.expectEqual(@as(usize, 3), result.moved_cells);
    try std.testing.expect(result.moved_bytes != 0);
    try std.testing.expectEqual(@as(usize, 1), rt.finalized.items.len);
    try std.testing.expectEqual(@as(u32, 3), rt.finalized.items[0]);

    const new_a = rt.roots.items[0];
    const new_b = new_a.strong.?;
    try std.testing.expect(new_a != old_a);
    try std.testing.expect(new_b != old_b);
    try std.testing.expectEqual(new_a, new_b.strong.?);
    try std.testing.expectEqual(@as(*anyopaque, rt.roots.items[2]), new_a.weak.?);
    try std.testing.expect(rt.roots.items[2] != weak_survivor);
    try std.testing.expectEqual(@as(?*anyopaque, null), new_b.weak);
    try std.testing.expectEqual(pinned, rt.roots.items[1]);
    try std.testing.expectEqual(new_b, pinned.strong.?);
    try std.testing.expectEqual(old_a_id, heap.cellMetadata(new_a).?.id);
    try std.testing.expectEqual(old_b_id, heap.cellMetadata(new_b).?.id);
    try std.testing.expectEqual(weak_survivor_id, heap.cellMetadata(rt.roots.items[2]).?.id);
    try std.testing.expectEqual(pinned_id, heap.cellMetadata(pinned).?.id);
    try std.testing.expectEqual(@as(usize, 1), rt.relocation_root_verifications);
    try std.testing.expectEqual(@as(usize, 4), rt.relocation_cell_verifications);

    const after = heap.accounting();
    try std.testing.expectEqual(before.live_cells - 1, after.live_cells);
    try std.testing.expectEqual(before.live_bytes - Heap(TestRT).cellAllocationBytes(N), after.live_bytes);

    rt.roots.clearRetainingCapacity();
    heap.collect();
    try std.testing.expectEqual(@as(usize, 0), heap.accounting().live_cells);
    try std.testing.expectEqual(@as(usize, 5), rt.finalized.items.len);
}

test "compaction reports no candidates for an empty or entirely pinned heap" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);
    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();

    try std.testing.expectEqual(
        Heap(TestRT).CompactionStatus.no_candidates,
        heap.collectAndCompact().status,
    );
    const pinned = try heap.create(TestRT.Node, .node);
    pinned.* = .{ .id = 99 };
    try rt.roots.append(a, pinned);
    const result = heap.collectAndCompact();
    try std.testing.expectEqual(Heap(TestRT).CompactionStatus.no_candidates, result.status);
    try std.testing.expectEqual(pinned, rt.roots.items[0]);
    try std.testing.expectEqual(@as(usize, 0), rt.relocation_reserve_calls);
}

test "compaction destination OOM rolls back every reservation without graph mutation" {
    const a = std.testing.allocator;
    for (0..2) |fail_at| {
        var rt = TestRT{ .relocation_reserve_limit = fail_at };
        defer rt.roots.deinit(a);
        defer rt.finalized.deinit(a);
        var heap = Heap(TestRT).init(a, &rt);
        defer heap.deinit();

        const first = try heap.create(TestRT.Node, .node);
        first.* = .{ .id = 10 };
        const second = try heap.create(TestRT.Node, .node);
        second.* = .{ .id = 11 };
        first.strong = second;
        second.strong = first;
        try rt.roots.append(a, first);
        const before = heap.accounting();

        const result = heap.collectAndCompact();
        try std.testing.expectEqual(Heap(TestRT).CompactionStatus.out_of_memory, result.status);
        try std.testing.expectEqual(@as(usize, 0), result.moved_cells);
        try std.testing.expectEqual(first, rt.roots.items[0]);
        try std.testing.expectEqual(second, first.strong.?);
        try std.testing.expectEqual(first, second.strong.?);
        try std.testing.expectEqual(before.live_cells, heap.accounting().live_cells);
        try std.testing.expectEqual(before.live_bytes, heap.accounting().live_bytes);
        try std.testing.expectEqual(fail_at, rt.relocation_reserve_calls);
        try std.testing.expectEqual(fail_at, rt.relocation_rollbacks);
        try std.testing.expectEqual(@as(usize, 0), rt.relocation_commits);
        try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    }
}

test "post-sweep hook observes finalizers after the parallel allocation lock is released" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setParallel(true);
    rt.alloc_lock_probe = &heap.alloc_lock;
    rt.publication_gate_probe = &heap.sharded_publication_gate;
    heap.setNurseryEnabled(true);

    const nursery_garbage = try heap.create(TestRT.Node, .node);
    nursery_garbage.* = .{ .id = 34 };
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 1), rt.after_sweep_calls);
    try std.testing.expectEqual(@as(usize, 1), rt.finalized_at_last_after_sweep);
    try std.testing.expect(!rt.after_sweep_under_alloc_lock);
    try std.testing.expect(!rt.after_sweep_before_publication_reopened);

    const full_garbage = try heap.create(TestRT.Node, .node);
    full_garbage.* = .{ .id = 35 };
    heap.collect();
    try std.testing.expectEqual(@as(usize, 2), rt.after_sweep_calls);
    try std.testing.expectEqual(@as(usize, 2), rt.finalized_at_last_after_sweep);
    try std.testing.expect(!rt.after_sweep_under_alloc_lock);
    try std.testing.expect(!rt.after_sweep_before_publication_reopened);

    heap.beginConcurrentMarkParallel();
    heap.abortConcurrentMarkParallel();
    try std.testing.expectEqual(@as(usize, 2), rt.after_sweep_calls);

    const concurrent_garbage = try heap.create(TestRT.Node, .node);
    concurrent_garbage.* = .{ .id = 36 };
    heap.beginConcurrentMarkParallel();
    while (!heap.concurrentMarkRound()) {}
    try std.testing.expect(heap.finishConcurrentMarkParallel());
    try std.testing.expectEqual(@as(usize, 3), rt.after_sweep_calls);
    try std.testing.expectEqual(@as(usize, 3), rt.finalized_at_last_after_sweep);
    try std.testing.expect(!rt.after_sweep_under_alloc_lock);
    try std.testing.expect(!rt.after_sweep_before_publication_reopened);
}

test "collection phase boundaries distinguish minor and force-full ordering" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();

    // Disabled and empty nursery calls are true no-ops for observers.
    heap.collectYoung();
    heap.setNurseryEnabled(true);
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 0), rt.collection_phase_boundary_len);

    const nursery_garbage = try heap.create(TestRT.Node, .node);
    nursery_garbage.* = .{ .id = 41 };
    heap.collectYoung();
    try std.testing.expectEqualSlices(CollectionPhaseBoundary, &.{
        .minor_prepare_begin,
        .minor_trace_begin,
        .minor_sweep_begin,
        .minor_sweep_end,
        .minor_post_sweep_end,
    }, rt.collection_phase_boundaries[0..rt.collection_phase_boundary_len]);
    // `afterSweep` runs between the sweep-end and post-sweep-end boundaries.
    try std.testing.expectEqual(@as(usize, 4), rt.phase_boundary_len_at_after_sweep);

    rt.collection_phase_boundary_len = 0;
    const full_garbage = try heap.create(TestRT.Node, .node);
    full_garbage.* = .{ .id = 42 };
    heap.nursery_force_full.store(true, .release);
    heap.collectYoung();
    try std.testing.expectEqualSlices(CollectionPhaseBoundary, &.{
        .full_prepare_begin,
        .full_trace_begin,
        .full_sweep_begin,
        .full_sweep_end,
        .full_post_sweep_end,
    }, rt.collection_phase_boundaries[0..rt.collection_phase_boundary_len]);
    try std.testing.expectEqual(@as(usize, 4), rt.phase_boundary_len_at_after_sweep);
}

test "deinit finalizes every remaining cell" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);

    var i: u32 = 0;
    while (i < 10) : (i += 1) {
        const n = try heap.create(TestRT.Node, .node);
        n.* = .{ .id = i };
    }
    try std.testing.expectEqual(@as(usize, 10), heap.live_cells);

    heap.deinit(); // no roots → everything is garbage, all finalized
    try std.testing.expectEqual(@as(usize, 10), rt.finalized.items.len);
}

test "sweep releases mixed cell storage through bounded same-size binding batches" {
    const a = std.testing.allocator;
    var rt = SweepBatchTestRT{ .allocator = a };
    var heap = Heap(SweepBatchTestRT).init(a, &rt);
    defer heap.deinit();

    for (0..65) |value| {
        const node = try heap.create(SweepBatchTestRT.Node, .node);
        node.* = .{ .value = value };
    }
    for (0..3) |_| {
        const node = try heap.create(SweepBatchTestRT.LargeNode, .large_node);
        node.* = .{};
    }
    for (0..65) |value| {
        const node = try heap.create(SweepBatchTestRT.Node, .node);
        node.* = .{ .value = value + 65 };
    }
    heap.collect();

    try std.testing.expectEqual(@as(usize, 0), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 133), rt.released_cells);
    // Multi-bucket release cache coalesces the two 65-cell Node runs across
    // the 3 LargeNodes into 64 + 64 + 2 Node batches + 1 LargeNode batch.
    try std.testing.expectEqual(@as(usize, 4), rt.release_calls);
    try std.testing.expectEqual(@as(usize, 2), rt.smallest_batch);
    try std.testing.expectEqual(@as(usize, 64), rt.largest_batch);

    // Interleaved alternating sizes also stay batched instead of flushing per cell.
    rt.release_calls = 0;
    rt.released_cells = 0;
    rt.smallest_batch = std.math.maxInt(usize);
    rt.largest_batch = 0;
    for (0..32) |value| {
        const n = try heap.create(SweepBatchTestRT.Node, .node);
        n.* = .{ .value = value };
        const ln = try heap.create(SweepBatchTestRT.LargeNode, .large_node);
        ln.* = .{};
    }
    heap.collect();
    try std.testing.expectEqual(@as(usize, 64), rt.released_cells);
    try std.testing.expectEqual(@as(usize, 2), rt.release_calls);
    try std.testing.expectEqual(@as(usize, 32), rt.smallest_batch);
    try std.testing.expectEqual(@as(usize, 32), rt.largest_batch);
}

test "accounting snapshots live and last-full bytes without minor-cycle drift" {
    const a = std.testing.allocator;
    const H = Heap(TestRT);
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = H.init(a, &rt);
    defer heap.deinit();
    heap.setParallel(true);
    heap.setNurseryEnabled(true);

    const live = try heap.create(TestRT.Node, .node);
    live.* = .{ .id = 1 };
    const dead = try heap.create(TestRT.Node, .node);
    dead.* = .{ .id = 2 };
    try rt.roots.append(a, live);

    const cell_bytes = H.cellAllocationBytes(TestRT.Node);
    const before = heap.accounting();
    try std.testing.expectEqual(@as(usize, 2), before.live_cells);
    try std.testing.expectEqual(cell_bytes * 2, before.live_bytes);
    try std.testing.expectEqual(@as(usize, 0), before.last_full_collection_bytes);

    heap.collectYoung();
    const after_minor = heap.accounting();
    try std.testing.expectEqual(@as(usize, 1), after_minor.live_cells);
    try std.testing.expectEqual(cell_bytes, after_minor.live_bytes);
    try std.testing.expectEqual(@as(usize, 0), after_minor.last_full_collection_bytes);
    try std.testing.expectEqual(@as(usize, 1), after_minor.minor_collections);

    heap.collect();
    const after_full = heap.accounting();
    try std.testing.expectEqual(cell_bytes, after_full.live_bytes);
    try std.testing.expectEqual(cell_bytes, after_full.last_full_collection_bytes);
    try std.testing.expectEqual(@as(usize, 2), after_full.collections);
    try std.testing.expectEqual(@as(usize, 1), after_full.full_collections);
}

test "bulk deinit finalizes cells without individual backing frees" {
    const a = std.testing.allocator;
    const H = Heap(TestRT);
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var counting = FreeCountingAllocator{
        .inner = arena_state.allocator(),
        .watched_free_len = H.header_stride + @sizeOf(TestRT.Node),
    };
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = H.init(counting.allocator(), &rt);
    var i: u32 = 0;
    while (i < 10) : (i += 1) {
        const n = try heap.create(TestRT.Node, .node);
        n.* = .{ .id = i };
    }

    heap.deinitRetainingCellStorage();
    try std.testing.expectEqual(@as(usize, 10), rt.finalized.items.len);
    try std.testing.expectEqual(@as(usize, 0), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.bytes_live);
    try std.testing.expectEqual(@as(usize, 0), counting.watched_free_calls);
}

test "nursery reclaims young garbage and tenures root survivors" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const live = try heap.create(TestRT.Node, .node);
    live.* = .{ .id = 1 };
    const garbage = try heap.create(TestRT.Node, .node);
    garbage.* = .{ .id = 2 };
    try rt.roots.append(a, live);
    heap.nursery_threshold_bytes = 512 * 1024;

    try std.testing.expectEqual(@as(usize, 2), heap.young_cells);
    const young_bytes_before = heap.young_bytes;
    heap.collectYoung();

    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.young_cells);
    try std.testing.expectEqual(@as(usize, 1), heap.promoted_cells);
    try std.testing.expectEqual(young_bytes_before, heap.last_minor_young_bytes);
    try std.testing.expectEqual(young_bytes_before / 2, heap.last_minor_promoted_bytes);
    try std.testing.expectEqual(young_bytes_before / 2, heap.last_minor_reclaimed_bytes);
    try std.testing.expectEqual(Heap(TestRT).min_nursery_threshold_bytes, heap.nursery_threshold_bytes);
    try std.testing.expectEqual(@as(usize, 1), heap.minor_collections);
    try std.testing.expectEqual(@as(usize, 0), heap.full_collections);
    try std.testing.expectEqual(@as(u32, 2), rt.finalized.items[0]);
    heap.threshold_bytes = 1;
    try std.testing.expect(heap.shouldCollectOld());
}

test "nursery threshold decays to the embedder's configured floor" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    const H = Heap(TestRT);
    var heap = H.init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);
    const floor = 2 * H.min_nursery_threshold_bytes;
    heap.setNurseryMinimumBytes(floor);
    try std.testing.expectEqual(floor, heap.nursery_threshold_bytes);

    const garbage = try heap.create(TestRT.Node, .node);
    garbage.* = .{ .id = 1 };
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 0), heap.live_cells);
    try std.testing.expectEqual(floor, heap.nursery_threshold_bytes);
}

test "nursery mark-work OOM aborts without promotion or reclaim" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var unavailable = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(unavailable.allocator());
    defer heap.deinit();
    heap.setNurseryEnabled(true);
    heap.setMovingNurseryEnabled(true);

    const root = try heap.create(TestRT.Node, .node);
    root.* = .{ .id = 1 };
    const child = try heap.create(TestRT.Node, .node);
    child.* = .{ .id = 2 };
    root.strong = child;
    const garbage = try heap.create(TestRT.Node, .node);
    garbage.* = .{ .id = 3 };
    try rt.roots.append(a, root);

    const failed = heap.collectYoungAndCompact();
    try std.testing.expectEqual(Heap(TestRT).CompactionStatus.out_of_memory, failed.status);
    try std.testing.expect(heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 3), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 3), heap.young_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.promoted_cells);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    try std.testing.expectEqualSlices(CollectionPhaseBoundary, &.{
        .minor_prepare_begin,
        .minor_trace_begin,
        .minor_abort,
    }, rt.collection_phase_boundaries[0..rt.collection_phase_boundary_len]);

    unavailable.fail_index = std.math.maxInt(usize);
    heap.collectYoung();
    try std.testing.expect(!heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 1), rt.finalized.items.len);
    try std.testing.expectEqual(@as(u32, 3), rt.finalized.items[0]);
}

test "multi-age nursery retains survivors and promotes at the configured age" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    const H = Heap(TestRT);
    var heap = H.init(a, &rt);
    defer heap.deinit();
    heap.setNurseryTenuringAge(3);
    heap.setNurseryEnabled(true);

    const survivor = try heap.create(TestRT.Node, .node);
    survivor.* = .{ .id = 1 };
    const later_garbage = try heap.create(TestRT.Node, .node);
    later_garbage.* = .{ .id = 2 };
    try rt.roots.append(a, survivor);
    try rt.roots.append(a, later_garbage);
    const node_bytes = heap.young_bytes / 2;

    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 2), heap.young_cells);
    try std.testing.expectEqual(@as(u8, 1), H.headerOf(survivor).age);
    try std.testing.expectEqual(@as(usize, 2), heap.last_minor_survived_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.last_minor_promoted_bytes);

    _ = rt.roots.pop();
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 1), heap.young_cells);
    try std.testing.expectEqual(@as(u8, 2), H.headerOf(survivor).age);
    try std.testing.expectEqual(@as(u32, 2), rt.finalized.items[0]);

    heap.collectYoung();
    const stats = heap.accounting();
    try std.testing.expectEqual(@as(usize, 0), stats.young_cells);
    try std.testing.expectEqual(@as(usize, 1), stats.promoted_cells);
    try std.testing.expectEqual(@as(u8, 3), stats.tenuring_age);
    try std.testing.expectEqual(@as(usize, 1), stats.last_minor_survived_cells);
    try std.testing.expect(stats.last_minor_promoted_bytes > 0);
    try std.testing.expectEqual(5 * node_bytes, stats.total_minor_young_bytes);
    try std.testing.expectEqual(4 * node_bytes, stats.total_minor_survived_bytes);
    try std.testing.expectEqual(node_bytes, stats.total_minor_reclaimed_bytes);
    try std.testing.expectEqual(node_bytes, stats.total_minor_promoted_bytes);
    try std.testing.expectEqual(
        stats.total_minor_young_bytes,
        stats.total_minor_survived_bytes + stats.total_minor_reclaimed_bytes,
    );
    try std.testing.expectEqual(H.tenured_age, H.headerOf(survivor).age);
}

test "moving nursery preserves identities roots edges weak state and age promotion" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    const H = Heap(TestRT);
    var heap = H.init(a, &rt);
    defer heap.deinit();
    heap.setNurseryTenuringAge(3);
    heap.setNurseryEnabled(true);
    heap.setMovingNurseryEnabled(true);

    const first_parent = try heap.create(TestRT.Node, .node);
    first_parent.* = .{ .id = 1 };
    try rt.roots.append(a, first_parent);
    const parent_id = heap.cellMetadata(first_parent).?.id;

    const first = heap.collectYoungAndCompact();
    try std.testing.expectEqual(H.CompactionStatus.compacted, first.status);
    const second_parent = rt.roots.items[0];
    try std.testing.expect(second_parent != first_parent);
    try std.testing.expectEqual(parent_id, heap.cellMetadata(second_parent).?.id);
    try std.testing.expectEqual(@as(u8, 1), H.headerOf(second_parent).age);

    // Create the child one age behind its parent. The parent promotes first,
    // so its remembered-owner card must persist while the child moves through
    // one final young cycle.
    const first_child = try heap.create(TestRT.Node, .node);
    first_child.* = .{ .id = 2 };
    second_parent.strong = first_child;
    second_parent.weak = first_child;
    heap.writeBarrierFromManaged(second_parent, first_child);
    heap.writeBarrierWeak(second_parent);
    try rt.roots.append(a, first_child);
    const child_id = heap.cellMetadata(first_child).?.id;
    var weak_root = std.atomic.Value(?*anyopaque).init(@ptrCast(first_child));
    rt.atomic_weak_root = &weak_root;

    const second = heap.collectYoungAndCompact();
    try std.testing.expectEqual(H.CompactionStatus.compacted, second.status);
    const third_parent = rt.roots.items[0];
    const second_child = rt.roots.items[1];
    try std.testing.expect(third_parent != second_parent);
    try std.testing.expect(second_child != first_child);
    try std.testing.expectEqual(second_child, third_parent.strong.?);
    try std.testing.expectEqual(@as(?*anyopaque, @ptrCast(second_child)), third_parent.weak);
    try std.testing.expectEqual(@as(?*anyopaque, @ptrCast(second_child)), weak_root.load(.acquire));
    try std.testing.expectEqual(parent_id, heap.cellMetadata(third_parent).?.id);
    try std.testing.expectEqual(child_id, heap.cellMetadata(second_child).?.id);
    try std.testing.expectEqual(@as(u8, 2), H.headerOf(third_parent).age);
    try std.testing.expectEqual(@as(u8, 1), H.headerOf(second_child).age);

    // Drop the child's direct strong root. The promoted parent is now its only
    // strong owner, exercising the promotion-created remembered card.
    _ = rt.roots.pop();
    const third = heap.collectYoungAndCompact();
    try std.testing.expectEqual(H.CompactionStatus.compacted, third.status);
    const promoted_parent = rt.roots.items[0];
    const third_child = promoted_parent.strong.?;
    try std.testing.expect(promoted_parent != third_parent);
    try std.testing.expect(third_child != second_child);
    try std.testing.expectEqual(H.tenured_age, H.headerOf(promoted_parent).age);
    try std.testing.expectEqual(@as(u8, 2), H.headerOf(third_child).age);
    try std.testing.expectEqual(child_id, heap.cellMetadata(third_child).?.id);
    try std.testing.expectEqual(@as(?*anyopaque, @ptrCast(third_child)), promoted_parent.weak);
    try std.testing.expectEqual(@as(?*anyopaque, @ptrCast(third_child)), weak_root.load(.acquire));

    const fourth = heap.collectYoungAndCompact();
    try std.testing.expectEqual(H.CompactionStatus.compacted, fourth.status);
    const promoted_child = rt.roots.items[0].strong.?;
    try std.testing.expect(promoted_child != third_child);
    try std.testing.expectEqual(H.tenured_age, H.headerOf(promoted_child).age);
    try std.testing.expectEqual(@as(usize, 0), heap.accounting().young_cells);
    try std.testing.expectEqual(@as(usize, 4), heap.accounting().moving_minor_collections);
    try std.testing.expectEqual(@as(usize, 6), heap.accounting().total_minor_moved_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.accounting().minor_move_failures);
    try std.testing.expectEqual(@as(usize, 4), rt.relocation_root_verifications);
    try std.testing.expectEqual(@as(usize, 6), rt.relocation_commits);
}

test "moving nursery relocation reservation failure leaves graph bytes untouched" {
    const a = std.testing.allocator;
    for (0..2) |fail_at| {
        var rt = TestRT{ .relocation_reserve_limit = fail_at };
        defer rt.roots.deinit(a);
        defer rt.finalized.deinit(a);
        var heap = Heap(TestRT).init(a, &rt);
        defer heap.deinit();
        heap.setNurseryTenuringAge(3);
        heap.setNurseryEnabled(true);
        heap.setMovingNurseryEnabled(true);

        const first = try heap.create(TestRT.Node, .node);
        first.* = .{ .id = 10 };
        const second = try heap.create(TestRT.Node, .node);
        second.* = .{ .id = 11 };
        first.strong = second;
        second.strong = first;
        try rt.roots.append(a, first);
        const first_id = heap.cellMetadata(first).?.id;
        const second_id = heap.cellMetadata(second).?.id;

        const result = heap.collectYoungAndCompact();
        try std.testing.expectEqual(Heap(TestRT).CompactionStatus.out_of_memory, result.status);
        try std.testing.expectEqual(first, rt.roots.items[0]);
        try std.testing.expectEqual(second, first.strong.?);
        try std.testing.expectEqual(first, second.strong.?);
        try std.testing.expectEqual(first_id, heap.cellMetadata(first).?.id);
        try std.testing.expectEqual(second_id, heap.cellMetadata(second).?.id);
        try std.testing.expectEqual(fail_at, rt.relocation_reserve_calls);
        try std.testing.expectEqual(fail_at, rt.relocation_rollbacks);
        try std.testing.expectEqual(@as(usize, 0), rt.relocation_commits);
        try std.testing.expectEqual(@as(usize, 1), heap.accounting().minor_move_failures);
        try std.testing.expectEqual(@as(usize, 0), heap.accounting().last_minor_moved_cells);
    }
}

test "multi-age owner and weak cards persist across minor collections" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryTenuringAge(3);
    heap.setNurseryEnabled(true);

    const owner = try heap.create(TestRT.Node, .node);
    owner.* = .{ .id = 1 };
    try rt.roots.append(a, owner);
    heap.collectYoung();
    heap.collectYoung();
    heap.collectYoung();

    const child = try heap.create(TestRT.Node, .node);
    child.* = .{ .id = 2 };
    owner.strong = child;
    heap.writeBarrierFromManaged(owner, child);
    heap.collectYoung();
    heap.collectYoung();
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.young_cells);

    const weak_target = try heap.create(TestRT.Node, .node);
    weak_target.* = .{ .id = 3 };
    owner.weak = weak_target;
    try rt.roots.append(a, weak_target);
    heap.writeBarrierWeak(owner);
    heap.collectYoung();
    _ = rt.roots.pop();
    heap.collectYoung();
    try std.testing.expectEqual(@as(?*anyopaque, null), owner.weak);
    try std.testing.expectEqual(@as(u32, 3), rt.finalized.items[0]);

    owner.strong = null;
    heap.collect();
    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
}

test "full collection and nursery disable tenure multi-age survivors" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    const H = Heap(TestRT);
    var heap = H.init(a, &rt);
    defer heap.deinit();
    heap.setNurseryTenuringAge(4);
    heap.setNurseryEnabled(true);

    const full_survivor = try heap.create(TestRT.Node, .node);
    full_survivor.* = .{ .id = 1 };
    try rt.roots.append(a, full_survivor);
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 1), heap.young_cells);
    heap.collect();
    try std.testing.expectEqual(@as(usize, 0), heap.young_cells);
    try std.testing.expectEqual(H.tenured_age, H.headerOf(full_survivor).age);

    const disabled_survivor = try heap.create(TestRT.Node, .node);
    disabled_survivor.* = .{ .id = 2 };
    try rt.roots.append(a, disabled_survivor);
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 1), heap.young_cells);
    heap.setNurseryEnabled(false);
    try std.testing.expectEqual(@as(usize, 0), heap.young_cells);
    try std.testing.expectEqual(H.tenured_age, H.headerOf(disabled_survivor).age);
}

test "nursery disable tenures the pending prefix before old allocations" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const first = try heap.create(TestRT.Node, .node);
    first.* = .{ .id = 1 };
    const second = try heap.create(TestRT.Node, .node);
    second.* = .{ .id = 2 };
    const promoted_before = heap.promoted_cells;
    heap.setNurseryEnabled(false);
    try std.testing.expectEqual(@as(usize, 0), heap.young_cells);
    try std.testing.expectEqual(promoted_before + 2, heap.promoted_cells);

    const old = try heap.create(TestRT.Node, .node);
    old.* = .{ .id = 3 };
    heap.setNurseryEnabled(true);
    const live = try heap.create(TestRT.Node, .node);
    live.* = .{ .id = 4 };
    const garbage = try heap.create(TestRT.Node, .node);
    garbage.* = .{ .id = 5 };
    try rt.roots.append(a, live);
    heap.collectYoung();

    try std.testing.expectEqual(@as(usize, 4), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.young_cells);
    try std.testing.expectEqual(@as(u32, 5), rt.finalized.items[0]);
}

test "minor whitening and sweep stop at the old-generation boundary" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    const H = Heap(TestRT);
    var heap = H.init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const old = try heap.create(TestRT.Node, .node);
    old.* = .{ .id = 1 };
    try rt.roots.append(a, old);
    heap.collectYoung();

    const live = try heap.create(TestRT.Node, .node);
    live.* = .{ .id = 2 };
    const garbage = try heap.create(TestRT.Node, .node);
    garbage.* = .{ .id = 3 };
    try rt.roots.append(a, live);

    const old_header = H.headerOf(old);
    const saved_next = old_header.next;
    old_header.next = @ptrFromInt(@as(usize, 0x1000));
    heap.collectYoung();
    old_header.next = saved_next;

    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.young_cells);
    try std.testing.expectEqual(@as(u32, 3), rt.finalized.items[0]);
}

test "nursery threshold growth is capped by observed young batch" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    heap.nursery_threshold_bytes = 8 * 1024 * 1024;

    try std.testing.expectEqual(
        @as(usize, 12 * 1024 * 1024),
        heap.nextNurseryThreshold(12 * 1024 * 1024, 8 * 1024 * 1024),
    );
    try std.testing.expectEqual(
        Heap(TestRT).min_nursery_threshold_bytes,
        heap.nextNurseryThreshold(64 * 1024, 64 * 1024),
    );
}

test "collector scratch frees oversized empty buffers after spike" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    const H = Heap(TestRT);
    var heap = H.init(a, &rt);
    defer heap.deinit();

    const retained = H.min_retained_scratch_entries;
    const oversized = retained + 1;
    try heap.mark_stack.ensureTotalCapacityPrecise(a, oversized);
    try heap.weak_slots.ensureTotalCapacityPrecise(a, oversized);
    try heap.weak_atomic_slots.ensureTotalCapacityPrecise(a, oversized);
    try heap.remembered_owners.ensureTotalCapacityPrecise(a, oversized);
    try heap.remembered_targets.ensureTotalCapacityPrecise(a, oversized);
    try heap.barrier_buf.ensureTotalCapacityPrecise(a, oversized);
    try heap.born_concurrent.ensureTotalCapacityPrecise(a, oversized);
    try heap.deferred_trace.ensureTotalCapacityPrecise(a, oversized);
    heap.live_cells = 1;

    heap.trimCollectorScratch();

    try std.testing.expectEqual(@as(usize, 0), heap.mark_stack.capacity);
    try std.testing.expectEqual(@as(usize, 0), heap.weak_slots.capacity);
    try std.testing.expectEqual(@as(usize, 0), heap.weak_atomic_slots.capacity);
    try std.testing.expectEqual(@as(usize, 0), heap.remembered_owners.capacity);
    try std.testing.expectEqual(@as(usize, 0), heap.remembered_targets.capacity);
    try std.testing.expectEqual(@as(usize, 0), heap.barrier_buf.capacity);
    try std.testing.expectEqual(@as(usize, 0), heap.born_concurrent.capacity);
    try std.testing.expectEqual(@as(usize, 0), heap.deferred_trace.capacity);

    try heap.mark_stack.ensureTotalCapacityPrecise(a, retained);
    heap.trimCollectorScratch();
    try std.testing.expectEqual(retained, heap.mark_stack.capacity);
}

test "atomic weak roots survive only while strongly reachable" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();

    const target = try heap.create(TestRT.Node, .node);
    target.* = .{ .id = 71 };
    var slot = std.atomic.Value(?*anyopaque).init(@ptrCast(target));
    rt.atomic_weak_root = &slot;
    try rt.roots.append(a, target);

    heap.collect();
    try std.testing.expectEqual(@as(?*anyopaque, @ptrCast(target)), slot.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 1), rt.after_weak_roots_calls);

    rt.roots.clearRetainingCapacity();
    heap.collect();
    try std.testing.expectEqual(@as(?*anyopaque, null), slot.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), heap.live_cells);
    try std.testing.expectEqualSlices(u32, &.{71}, rt.finalized.items);
    try std.testing.expectEqual(@as(usize, 2), rt.after_weak_roots_calls);
}

test "nursery owner barrier preserves old-to-young edges" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const owner = try heap.create(TestRT.Node, .node);
    owner.* = .{ .id = 1 };
    try rt.roots.append(a, owner);
    heap.collectYoung();

    const child = try heap.create(TestRT.Node, .node);
    child.* = .{ .id = 2 };
    owner.strong = child;
    heap.writeBarrierFrom(owner, child);
    heap.collectYoung();

    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.young_cells);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    owner.strong = null;
    heap.collect();
    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
    try std.testing.expectEqual(@as(u32, 2), rt.finalized.items[0]);
}

test "exact managed owner barrier preserves old-to-young edges" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const owner = try heap.create(TestRT.Node, .node);
    owner.* = .{ .id = 1 };
    try rt.roots.append(a, owner);
    heap.collectYoung();

    const child = try heap.create(TestRT.Node, .node);
    child.* = .{ .id = 2 };
    owner.strong = child;
    heap.writeBarrierFromManaged(owner, child);
    heap.collectYoung();

    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.young_cells);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    owner.strong = null;
    heap.collect();
    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
    try std.testing.expectEqual(@as(u32, 2), rt.finalized.items[0]);
}

test "nursery weak barrier clears an old container's dead young target" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const owner = try heap.create(TestRT.Node, .node);
    owner.* = .{ .id = 1 };
    try rt.roots.append(a, owner);
    heap.collectYoung();

    const target = try heap.create(TestRT.Node, .node);
    target.* = .{ .id = 2 };
    owner.weak = target;
    heap.writeBarrierWeak(owner);
    heap.collectYoung();

    try std.testing.expectEqual(@as(?*anyopaque, null), owner.weak);
    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
    try std.testing.expectEqual(@as(u32, 2), rt.finalized.items[0]);
}

test "nursery child-only barrier is a conservative compatibility root" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const child = try heap.create(TestRT.Node, .node);
    child.* = .{ .id = 1 };
    heap.writeBarrier(child);
    heap.collectYoung();

    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.young_cells);
    heap.collect();
    try std.testing.expectEqual(@as(usize, 0), heap.live_cells);
}

test "write barriers tolerate non-heap pointer values" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    var stack_value: usize = 0;
    const stack_ptr: *anyopaque = @ptrCast(&stack_value);
    const wild: *anyopaque = @ptrFromInt(test_wild_addr);

    // Nursery compatibility paths: maybe-managed child/owner pointers must be
    // rejected by heap membership, not by peeking at their candidate headers.
    heap.writeBarrier(stack_ptr);
    heap.writeBarrier(wild);
    heap.writeBarrierFrom(stack_ptr, wild);
    heap.writeBarrierFrom(wild, stack_ptr);
    heap.writeBarrierWeak(stack_ptr);
    heap.writeBarrierWeak(wild);

    // Incremental/concurrent barrier paths have the same public contract.
    heap.marking.store(true, .release);
    defer heap.marking.store(false, .release);
    heap.writeBarrier(stack_ptr);
    heap.writeBarrier(wild);
    heap.writeBarrierFrom(stack_ptr, wild);
    heap.writeBarrierFrom(wild, stack_ptr);
}

test "mark-sweep: optional conservative words root payload and interior pointers" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();

    const A = try heap.create(TestRT.Node, .node);
    A.* = .{ .id = 1 };
    const B = try heap.create(TestRT.Node, .node);
    B.* = .{ .id = 2 };
    const C = try heap.create(TestRT.Node, .node);
    C.* = .{ .id = 3 };

    const b_interior = @intFromPtr(B) + @offsetOf(TestRT.Node, "id");
    const words = [_]usize{ @intFromPtr(A), b_interior, 0x1234 };
    rt.conservative_words = &words;

    heap.collect();

    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 1), rt.finalized.items.len);
    try std.testing.expectEqual(@as(u32, 3), rt.finalized.items[0]);
}

test "visitor isManaged tolerates non-heap pointer values" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();

    const live = try heap.create(TestRT.Node, .node);
    live.* = .{ .id = 7 };

    var visitor = Heap(TestRT).Visitor{ .heap = &heap };
    try std.testing.expect(visitor.isManaged(live));

    var stack_value: usize = 0;
    try std.testing.expect(!visitor.isManaged(@ptrCast(&stack_value)));

    const wild: *anyopaque = @ptrFromInt(test_wild_addr);
    try std.testing.expect(!visitor.isManaged(wild));
}

test "owned cell hook replaces the payload index and rejects stale cells" {
    const H = Heap(OwnedCellTestRT);
    var rt = OwnedCellTestRT{};
    var heap = H.init(std.testing.allocator, &rt);
    defer heap.deinit();

    const live = try heap.create(OwnedCellTestRT.Node, .node);
    live.* = .{ .value = 7 };

    try std.testing.expectEqual(@as(usize, 1), rt.publish_calls);
    try std.testing.expectEqual(@as(usize, 0), heap.payload_index.count());
    var visitor = H.Visitor{ .heap = &heap };
    try std.testing.expect(visitor.isManaged(live));

    heap.collect();
    try std.testing.expectEqual(@as(usize, 1), rt.unpublish_calls);
    try std.testing.expect(!visitor.isManaged(live));
}

test "owned conservative classification skips the generic address index" {
    const H = Heap(OwnedCellTestRT);
    var rt = OwnedCellTestRT{};
    var heap = H.init(std.testing.allocator, &rt);
    defer heap.deinit();

    const live = try heap.create(OwnedCellTestRT.Node, .node);
    live.* = .{ .value = 7 };
    const header = @intFromPtr(live) - H.header_stride;
    rt.owned_header = @ptrFromInt(header);
    rt.owned_start = header;
    rt.owned_end = header + H.cellAllocationBytes(OwnedCellTestRT.Node) + 16;
    rt.owned_empty_address = 0x1111;

    const words = [_]usize{
        header,
        @intFromPtr(live),
        @intFromPtr(live) + 1,
        @intFromPtr(live) + @sizeOf(OwnedCellTestRT.Node),
        rt.owned_empty_address,
        0x2222,
    };
    rt.conservative_words = &words;
    heap.collect();

    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
    try std.testing.expect(rt.classify_calls >= words.len);
    try std.testing.expect(!heap.addr_index_built.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), heap.addr_index.items.len);
}

test "owned cell iteration replaces intrusive publication across minor and full sweeps" {
    const a = std.testing.allocator;
    const H = Heap(OwnedIterationTestRT);
    var rt = OwnedIterationTestRT{};
    var heap = H.init(a, &rt);
    heap.setNurseryEnabled(true);

    const old = try heap.create(OwnedIterationTestRT.Node, .node);
    old.* = .{ .id = 1 };
    rt.roots[0] = old;
    try std.testing.expectEqual(@as(?*H.Header, null), heap.all);
    heap.collectYoung();

    const live = try heap.create(OwnedIterationTestRT.Node, .node);
    live.* = .{ .id = 2 };
    const garbage = try heap.create(OwnedIterationTestRT.Node, .node);
    garbage.* = .{ .id = 3 };
    old.weak = garbage;
    rt.roots[1] = live;
    heap.collectYoung();

    try std.testing.expectEqual(@as(?*H.Header, null), heap.all);
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(?*anyopaque, null), old.weak);
    try std.testing.expectEqual(@as(usize, 1), rt.finalized_len);
    try std.testing.expectEqual(@as(u32, 3), rt.finalized[0]);

    rt.roots = .{ null, null };
    heap.collect();
    try std.testing.expectEqual(@as(usize, 0), heap.live_cells);
    for (rt.published) |allocation| try std.testing.expectEqual(@as(?*anyopaque, null), allocation);

    const teardown = try heap.create(OwnedIterationTestRT.Node, .node);
    teardown.* = .{ .id = 4 };
    try std.testing.expectEqual(@as(?*H.Header, null), heap.all);
    heap.deinit();
    try std.testing.expectEqual(@as(usize, 4), rt.finalized_len);
    for (rt.published) |allocation| try std.testing.expectEqual(@as(?*anyopaque, null), allocation);
}

const EphRT = struct {
    pub const Kind = enum { node, table };

    const Node = struct {
        strong: ?*Node = null,
        id: u32 = 0,
    };
    const Entry = struct {
        key: ?*Node = null,
        value: ?*Node = null,
    };
    const Table = struct {
        entries: std.ArrayListUnmanaged(Entry) = .empty,
    };

    roots: std.ArrayListUnmanaged(*anyopaque) = .empty,
    finalized: std.ArrayListUnmanaged(u32) = .empty,
    has_weak_work: bool = true,
    weak_work_checks: usize = 0,
    ephemeron_calls: usize = 0,
    after_weak_calls: usize = 0,

    pub fn hasWeakWork(self: *EphRT) bool {
        self.weak_work_checks += 1;
        return self.has_weak_work;
    }

    pub fn traceRoots(self: *EphRT, v: anytype) void {
        for (self.roots.items) |r| v.mark(r);
    }

    pub fn traceOldOnMinor(kind: Kind) bool {
        return kind == .table;
    }

    pub fn trace(cell: *anyopaque, kind: Kind, v: anytype) void {
        switch (kind) {
            .node => {
                const n: *Node = @ptrCast(@alignCast(cell));
                v.mark(n.strong);
            },
            .table => {
                const t: *Table = @ptrCast(@alignCast(cell));
                for (t.entries.items) |*e| v.markWeak(@ptrCast(&e.key));
            },
        }
    }

    pub fn traceEphemeron(self: *EphRT, cell: *anyopaque, kind: Kind, v: anytype) void {
        self.ephemeron_calls += 1;
        switch (kind) {
            .node => {},
            .table => {
                const t: *Table = @ptrCast(@alignCast(cell));
                for (t.entries.items) |e| {
                    if (v.isMarked(e.key)) v.mark(e.value);
                }
            },
        }
    }

    pub fn afterWeak(self: *EphRT, cell: *anyopaque, kind: Kind) void {
        self.after_weak_calls += 1;
        switch (kind) {
            .node => {},
            .table => {
                const t: *Table = @ptrCast(@alignCast(cell));
                var i: usize = 0;
                while (i < t.entries.items.len) {
                    if (t.entries.items[i].key == null) {
                        _ = t.entries.orderedRemove(i);
                    } else {
                        i += 1;
                    }
                }
            },
        }
    }

    pub fn finalize(self: *EphRT, cell: *anyopaque, kind: Kind) void {
        switch (kind) {
            .node => {
                const n: *Node = @ptrCast(@alignCast(cell));
                self.finalized.append(std.testing.allocator, n.id) catch {};
            },
            .table => {
                const t: *Table = @ptrCast(@alignCast(cell));
                t.entries.deinit(std.testing.allocator);
            },
        }
    }
};

test "binding can skip weak passes until weak work exists" {
    const a = std.testing.allocator;
    var rt = EphRT{ .has_weak_work = false };
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(EphRT).init(a, &rt);
    defer heap.deinit();
    const node = try heap.create(EphRT.Node, .node);
    node.* = .{ .id = 1 };
    try rt.roots.append(a, node);

    heap.collect();
    try std.testing.expectEqual(@as(usize, 1), rt.weak_work_checks);
    try std.testing.expectEqual(@as(usize, 0), rt.ephemeron_calls);
    try std.testing.expectEqual(@as(usize, 0), rt.after_weak_calls);

    rt.has_weak_work = true;
    heap.collect();
    try std.testing.expectEqual(@as(usize, 2), rt.weak_work_checks);
    try std.testing.expect(rt.ephemeron_calls > 0);
    try std.testing.expect(rt.after_weak_calls > 0);
}

test "mark-sweep: ephemeron values stay live only while keys are live" {
    const a = std.testing.allocator;
    var rt = EphRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(EphRT).init(a, &rt);
    defer heap.deinit();

    const N = EphRT.Node;
    const T = EphRT.Table;
    const key = try heap.create(N, .node);
    key.* = .{ .id = 1 };
    const value = try heap.create(N, .node);
    value.* = .{ .id = 2 };
    const dead_key = try heap.create(N, .node);
    dead_key.* = .{ .id = 3 };
    const dead_value = try heap.create(N, .node);
    dead_value.* = .{ .id = 4 };
    const table = try heap.create(T, .table);
    table.* = .{};
    try table.entries.append(a, .{ .key = key, .value = value });
    try table.entries.append(a, .{ .key = dead_key, .value = dead_value });
    try rt.roots.append(a, table);
    try rt.roots.append(a, key);

    heap.collect();
    try std.testing.expectEqual(@as(usize, 3), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 1), table.entries.items.len);
    try std.testing.expectEqual(key, table.entries.items[0].key.?);
    try std.testing.expectEqual(value, table.entries.items[0].value.?);

    _ = rt.roots.pop();
    heap.collect();
    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), table.entries.items.len);
}

test "nursery binding-selected old ephemerons retain values only for live keys" {
    const a = std.testing.allocator;
    var rt = EphRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(EphRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const key = try heap.create(EphRT.Node, .node);
    key.* = .{ .id = 1 };
    const table = try heap.create(EphRT.Table, .table);
    table.* = .{};
    try rt.roots.append(a, table);
    try rt.roots.append(a, key);
    heap.collectYoung(); // establish old table + old live key

    const value = try heap.create(EphRT.Node, .node);
    value.* = .{ .id = 2 };
    const dead_key = try heap.create(EphRT.Node, .node);
    dead_key.* = .{ .id = 3 };
    const dead_value = try heap.create(EphRT.Node, .node);
    dead_value.* = .{ .id = 4 };
    try table.entries.append(a, .{ .key = key, .value = value });
    try table.entries.append(a, .{ .key = dead_key, .value = dead_value });
    heap.collectYoung();

    try std.testing.expectEqual(@as(usize, 3), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.young_cells);
    try std.testing.expectEqual(@as(usize, 1), table.entries.items.len);
    try std.testing.expectEqual(key, table.entries.items[0].key.?);
    try std.testing.expectEqual(value, table.entries.items[0].value.?);
    try std.testing.expectEqual(@as(usize, 2), rt.finalized.items.len);
}

test "nursery old-container publication OOM aborts before sweeping ephemeron values" {
    const a = std.testing.allocator;
    var scratch = std.testing.FailingAllocator.init(a, .{});
    var rt = EphRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(EphRT).init(a, &rt);
    heap.setAuxAllocator(scratch.allocator());
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const key = try heap.create(EphRT.Node, .node);
    key.* = .{ .id = 1 };
    const table = try heap.create(EphRT.Table, .table);
    table.* = .{};
    try rt.roots.append(a, table);
    try rt.roots.append(a, key);
    heap.collectYoung();
    heap.clearRemembered();
    heap.remembered_owners.clearAndFree(scratch.allocator());

    const value = try heap.create(EphRT.Node, .node);
    value.* = .{ .id = 2 };
    const dead_key = try heap.create(EphRT.Node, .node);
    dead_key.* = .{ .id = 3 };
    const dead_value = try heap.create(EphRT.Node, .node);
    dead_value.* = .{ .id = 4 };
    try table.entries.append(a, .{ .key = key, .value = value });
    try table.entries.append(a, .{ .key = dead_key, .value = dead_value });

    // Keep setup allocations away from the boundary under test. The selected
    // old table is the only list whose first publication must now allocate.
    try heap.mark_stack.ensureTotalCapacityPrecise(scratch.allocator(), heap.live_cells);
    try heap.weak_slots.ensureTotalCapacityPrecise(scratch.allocator(), heap.live_cells);
    try heap.weak_atomic_slots.ensureTotalCapacityPrecise(scratch.allocator(), heap.live_cells);
    scratch.fail_index = scratch.alloc_index;
    heap.collectYoung();

    try std.testing.expect(scratch.has_induced_failure);
    try std.testing.expect(heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 5), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    try std.testing.expectEqual(@as(usize, 1), heap.accounting().aborted_collections);

    scratch.fail_index = std.math.maxInt(usize);
    heap.collectYoung(); // forced full retry from the remembered-set failure
    try std.testing.expect(!heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 3), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 1), table.entries.items.len);
    try std.testing.expectEqual(value, table.entries.items[0].value.?);
    try std.testing.expectEqual(@as(usize, 2), rt.finalized.items.len);
}

test "incremental mark: stepped drain matches stop-the-world reachability" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();

    const N = TestRT.Node;
    // root -> A <-> B (cycle); B -weak-> C; D is unreferenced garbage.
    const A = try heap.create(N, .node);
    A.* = .{ .id = 1 };
    const B = try heap.create(N, .node);
    B.* = .{ .id = 2 };
    const C = try heap.create(N, .node);
    C.* = .{ .id = 3 };
    const D = try heap.create(N, .node);
    D.* = .{ .id = 4 };
    A.strong = B;
    B.strong = A;
    B.weak = C;
    try rt.roots.append(a, A);

    // Drive marking in single-cell steps with no mutation between them: the
    // result must match `collect()` — A,B kept by the cycle/root; C (weak-only)
    // and D (garbage) swept.
    heap.startMarking();
    var steps: usize = 0;
    while (!heap.markStep(1)) : (steps += 1) {}
    heap.finishMarking();
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expect(!heap.marking.load(.acquire));
}

test "incremental mark: insertion barrier saves a cell reparented behind a black object" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();

    const N = TestRT.Node;
    const holder = try heap.create(N, .node); // a root → traced black
    holder.* = .{ .id = 1 };
    const donor = try heap.create(N, .node); // not a root → would be swept
    donor.* = .{ .id = 2 };
    const orphan = try heap.create(N, .node); // reachable only via donor
    orphan.* = .{ .id = 3 };
    donor.strong = orphan;
    try rt.roots.append(a, holder);

    // Snapshot the roots, then fully trace the grey set: `holder` goes black
    // (strong == null). `donor`/`orphan` stay white (donor isn't a root).
    heap.startMarking();
    _ = heap.markStep(0);

    // Mutator hides `orphan` behind the already-black `holder` and drops the
    // only other path. The store fires the insertion barrier, shading `orphan`.
    holder.strong = orphan;
    heap.writeBarrier(orphan);
    donor.strong = null;

    heap.finishMarking();

    // holder + orphan survive (orphan via the barrier); donor is swept.
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expect(holder.strong == orphan);
    try std.testing.expectEqual(@as(usize, 1), rt.finalized.items.len);
    try std.testing.expectEqual(@as(u32, 2), rt.finalized.items[0]); // donor
}

test "incremental mark: exact managed owner barrier preserves an inserted child" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();

    const N = TestRT.Node;
    const holder = try heap.create(N, .node);
    holder.* = .{ .id = 1 };
    const donor = try heap.create(N, .node);
    donor.* = .{ .id = 2 };
    const orphan = try heap.create(N, .node);
    orphan.* = .{ .id = 3 };
    donor.strong = orphan;
    try rt.roots.append(a, holder);

    heap.startMarking();
    _ = heap.markStep(0);

    holder.strong = orphan;
    heap.writeBarrierFromManaged(holder, orphan);
    donor.strong = null;

    heap.finishMarking();

    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expect(holder.strong == orphan);
    try std.testing.expectEqual(@as(usize, 1), rt.finalized.items.len);
    try std.testing.expectEqual(@as(u32, 2), rt.finalized.items[0]);
}

test "incremental mark: cells allocated mid-cycle are born grey and survive" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();

    const N = TestRT.Node;
    const root = try heap.create(N, .node);
    root.* = .{ .id = 1 };
    try rt.roots.append(a, root);

    heap.startMarking();
    _ = heap.markStep(0); // root is black now

    // A cell allocated during marking is born grey (marked + queued), so it
    // survives this cycle and its creation-time fields would be traced.
    const fresh = try heap.create(N, .node);
    fresh.* = .{ .id = 2 };
    try std.testing.expect(Heap(TestRT).headerFlagLoad(
        Heap(TestRT).headerOf(fresh),
        Heap(TestRT).header_marked,
        .monotonic,
    ));

    heap.finishMarking();
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells); // root + fresh
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
}

test "concurrent mark: a mutator racing the marker behind the barrier loses no live cell" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    // Concurrent marking: marker (mark_stack) and mutator (barrier_buf) grow GC
    // scratch from `aux` on different threads, so it must be thread-safe — the
    // page allocator is. Cell slabs stay on the (single-threaded here) backing.
    heap.setAuxAllocator(std.heap.page_allocator);
    defer heap.deinit();

    const N = TestRT.Node;
    // A rooted `holder`, plus a pool of initially-unreferenced nodes that the
    // mutator will reparent under `holder` *during* the concurrent mark — the
    // classic concurrent hazard (a white cell hidden behind a black root).
    const holder = try heap.create(N, .node);
    holder.* = .{ .id = 0 };
    try rt.roots.append(a, holder);

    const pool_n = 2000;
    var pool: [pool_n]*N = undefined;
    for (&pool, 0..) |*slot, i| {
        const node = try heap.create(N, .node);
        node.* = .{ .id = @intCast(i + 1) };
        slot.* = node;
    }

    // Begin the concurrent mark with the world stopped (only `holder` is rooted;
    // the pool is all white).
    heap.beginConcurrentMark();

    const Shared = struct {
        heap: *Heap(TestRT),
        holder: *N,
        pool: []*N,
        done: std.atomic.Value(bool) = .init(false),

        fn mutate(s: *@This()) void {
            // Chain each pool node under holder and fire the insertion barrier —
            // exactly what the engine's store funnels do. The marker is running
            // concurrently; without the barrier these would be swept.
            var prev = s.holder;
            for (s.pool) |node| {
                // Atomic store pairs with the marker's atomic load of `strong`
                // (relaxed: ordering of the new edge is established by the
                // barrier, not this store), then shade the new target grey.
                @atomicStore(?*N, &prev.strong, node, .monotonic);
                s.heap.writeBarrier(node);
                prev = node;
            }
            s.done.store(true, .release);
        }
        fn markLoop(s: *@This()) void {
            // Drain rounds until the mutator is done and a final round is clean.
            while (true) {
                const quiescent = s.heap.concurrentMarkRound();
                if (s.done.load(.acquire) and quiescent) break;
                std.atomic.spinLoopHint();
            }
        }
    };
    var shared = Shared{ .heap = &heap, .holder = holder, .pool = pool[0..] };

    const mut = try std.Thread.spawn(.{}, Shared.mutate, .{&shared});
    const mk = try std.Thread.spawn(.{}, Shared.markLoop, .{&shared});
    mut.join();
    mk.join();

    // World stopped again: finish + sweep.
    heap.finishConcurrentMark();

    // Every pool node is now reachable holder→n1→n2→…; none must have been
    // swept, and nothing should have been finalized.
    try std.testing.expectEqual(@as(usize, pool_n + 1), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    // Spot-check the chain is intact.
    var cur: ?*N = holder.strong;
    var count: usize = 0;
    while (cur) |c| : (cur = c.strong) count += 1;
    try std.testing.expectEqual(@as(usize, pool_n), count);
}

test "concurrent mark: cells never reparented onto a root are still swept" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(std.heap.page_allocator); // thread-safe GC scratch (see above)
    defer heap.deinit();

    const N = TestRT.Node;
    const root = try heap.create(N, .node);
    root.* = .{ .id = 0 };
    try rt.roots.append(a, root);
    // A garbage node that the mutator touches but never links to a root.
    const garbage = try heap.create(N, .node);
    garbage.* = .{ .id = 99 };

    heap.beginConcurrentMark();
    _ = heap.concurrentMarkRound(); // marker drains the rooted graph
    // Mutator writes garbage's own field (no barrier needed for self) — it stays
    // unreachable from any root.
    garbage.strong = null;
    heap.finishConcurrentMark();

    // root survives; garbage is collected.
    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 1), rt.finalized.items.len);
    try std.testing.expectEqual(@as(u32, 99), rt.finalized.items[0]);
}

test "concurrent mark: cells allocated mid-cycle are deferred (born_concurrent) and survive" {
    // The production-driver hazard: the mutator ALLOCATES during the concurrent
    // window. Born cells must NOT be traced by the marker while the mutator is
    // still initializing them — they accumulate in `born_concurrent` and are
    // folded in (and traced) at the world-stopped finish. Here the mutator
    // creates a chain of fresh nodes under a rooted holder while the marker runs;
    // all must survive, and a fresh node never linked anywhere also survives this
    // cycle (born marked).
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(std.heap.page_allocator);
    defer heap.deinit();

    const N = TestRT.Node;
    const holder = try heap.create(N, .node);
    holder.* = .{ .id = 0 };
    try rt.roots.append(a, holder);

    heap.beginConcurrentMark();

    const Shared = struct {
        heap: *Heap(TestRT),
        holder: *N,
        done: std.atomic.Value(bool) = .init(false),
        fn mutate(s: *@This()) void {
            // Allocate fresh nodes mid-cycle and chain them under the rooted
            // holder. `create` defers each to born_concurrent (born marked); the
            // link store fires the barrier too. A real init writes the payload
            // right after create — exactly the half-built window the deferral
            // protects.
            var prev = s.holder;
            var i: u32 = 1;
            while (i <= 1000) : (i += 1) {
                const node = s.heap.create(N, .node) catch return;
                node.* = .{ .id = i };
                @atomicStore(?*N, &prev.strong, node, .monotonic);
                s.heap.writeBarrier(node);
                prev = node;
            }
            s.done.store(true, .release);
        }
        fn markLoop(s: *@This()) void {
            while (true) {
                const q = s.heap.concurrentMarkRound();
                if (s.done.load(.acquire) and q) break;
                std.atomic.spinLoopHint();
            }
        }
    };
    var shared = Shared{ .heap = &heap, .holder = holder };
    const mut = try std.Thread.spawn(.{}, Shared.mutate, .{&shared});
    const mk = try std.Thread.spawn(.{}, Shared.markLoop, .{&shared});
    mut.join();
    mk.join();
    heap.finishConcurrentMark();

    // holder + 1000 fresh nodes all survive.
    try std.testing.expectEqual(@as(usize, 1001), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    var cur: ?*N = holder.strong;
    var count: usize = 0;
    while (cur) |c| : (cur = c.strong) count += 1;
    try std.testing.expectEqual(@as(usize, 1000), count);
}

test "concurrent barrier publishes from cycle-reserved storage" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var scratch = std.testing.FailingAllocator.init(a, .{});
    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(scratch.allocator());
    defer heap.deinit();

    const holder = try heap.create(TestRT.Node, .node);
    holder.* = .{ .id = 1 };
    const donor = try heap.create(TestRT.Node, .node);
    donor.* = .{ .id = 2 };
    const orphan = try heap.create(TestRT.Node, .node);
    orphan.* = .{ .id = 3 };
    donor.strong = orphan;
    try rt.roots.append(a, holder);

    heap.beginConcurrentMark();
    while (!heap.concurrentMarkRound()) {}
    scratch.fail_index = scratch.alloc_index;
    holder.strong = orphan;
    heap.writeBarrier(orphan);
    donor.strong = null;
    try std.testing.expect(!scratch.has_induced_failure);

    heap.finishConcurrentMark();
    try std.testing.expect(!scratch.has_induced_failure);
    try std.testing.expect(!heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 1), rt.finalized.items.len);
    try std.testing.expectEqual(@as(u32, 2), rt.finalized.items[0]);
}

test "concurrent born and finish-transfer OOM abort before sweep" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var scratch = std.testing.FailingAllocator.init(a, .{});
    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(scratch.allocator());
    defer heap.deinit();

    const anchor = try heap.create(TestRT.Node, .node);
    anchor.* = .{ .id = 1 };
    const child = try heap.create(TestRT.Node, .node);
    child.* = .{ .id = 2 };
    try rt.roots.append(a, anchor);

    heap.beginConcurrentMark();
    while (!heap.concurrentMarkRound()) {}
    const born_count = heap.mark_stack.capacity + 1;
    for (0..born_count) |index| {
        const born = try heap.create(TestRT.Node, .node);
        born.* = .{
            .id = @intCast(index + 3),
            .strong = if (index == 0) child else null,
        };
        try rt.roots.append(a, born);
    }

    // Exceed the exact pre-cycle mark-stack capacity with initialized born
    // cells, then fail its required finish-time growth.
    scratch.fail_index = scratch.alloc_index;
    heap.finishConcurrentMark();

    try std.testing.expect(scratch.has_induced_failure);
    try std.testing.expect(heap.markWorkPublicationFailed());
    try std.testing.expect(!heap.marking.load(.acquire));
    try std.testing.expect(!heap.concurrent.load(.acquire));
    try std.testing.expectEqual(2 + born_count, heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    try std.testing.expectEqual(@as(usize, 1), heap.accounting().aborted_collections);
    try std.testing.expectEqual(@as(usize, 0), rt.after_sweep_calls);
    try std.testing.expectEqualSlices(CollectionPhaseBoundary, &.{
        .full_prepare_begin,
        .full_trace_begin,
        .full_abort,
    }, rt.collection_phase_boundaries[0..rt.collection_phase_boundary_len]);

    scratch.fail_index = std.math.maxInt(usize);
    heap.collect();
    try std.testing.expect(!heap.markWorkPublicationFailed());
    try std.testing.expectEqual(2 + born_count, heap.live_cells);
}

test "concurrent born-cell trace-work OOM retains its graph" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var scratch = std.testing.FailingAllocator.init(a, .{});
    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(scratch.allocator());
    defer heap.deinit();

    const anchor = try heap.create(TestRT.Node, .node);
    anchor.* = .{ .id = 1 };
    const child = try heap.create(TestRT.Node, .node);
    child.* = .{ .id = 2 };
    try rt.roots.append(a, anchor);

    heap.beginConcurrentMark();
    while (!heap.concurrentMarkRound()) {}
    scratch.fail_index = scratch.alloc_index;
    const born = try heap.create(TestRT.Node, .node);
    born.* = .{ .id = 3, .strong = child };
    try rt.roots.append(a, born);
    heap.finishConcurrentMark();

    try std.testing.expect(scratch.has_induced_failure);
    try std.testing.expect(heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 3), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    try std.testing.expectEqual(@as(usize, 0), rt.after_sweep_calls);

    scratch.fail_index = std.math.maxInt(usize);
    heap.collect();
    try std.testing.expect(!heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 3), heap.live_cells);
}

test "concurrent deferred-trace publication OOM retains its graph" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var scratch = std.testing.FailingAllocator.init(a, .{});
    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(scratch.allocator());
    defer heap.deinit();

    const root = try heap.create(TestRT.Node, .node);
    root.* = .{ .id = std.math.maxInt(u32) - 1 };
    const child = try heap.create(TestRT.Node, .node);
    child.* = .{ .id = 2 };
    root.strong = child;
    try rt.roots.append(a, root);

    heap.beginConcurrentMark();
    scratch.fail_index = scratch.alloc_index;
    while (!heap.concurrentMarkRound()) {}
    heap.finishConcurrentMark();

    try std.testing.expect(scratch.has_induced_failure);
    try std.testing.expect(heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    try std.testing.expectEqual(@as(usize, 1), heap.accounting().aborted_collections);

    scratch.fail_index = std.math.maxInt(usize);
    heap.collect();
    try std.testing.expect(!heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
}

test "parallel: multiple mutators allocate concurrently without corrupting the heap" {
    // The first GIL-removal prerequisite: cell allocation must be thread-safe so
    // several mutators can `create` at once. With `setParallel`, the all-list
    // prepend + counters run under `alloc_lock` and `backing` is the thread-safe
    // page allocator. N threads each allocate M cells; afterward the heap must
    // hold exactly N*M cells (no lost/double-linked nodes), every cell's header
    // magic intact, and the `all` list length must match the counter.
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(std.heap.page_allocator);
    heap.backing = std.heap.page_allocator; // thread-safe cell slabs for parallel alloc
    heap.setParallel(true);
    defer heap.deinit();

    const N = TestRT.Node;
    const threads = 8;
    const per = 2000;
    const Worker = struct {
        heap: *Heap(TestRT),
        fn run(s: *@This()) void {
            var i: usize = 0;
            while (i < per) : (i += 1) {
                const node = s.heap.create(N, .node) catch return;
                node.* = .{ .id = @intCast(i) }; // fully initialize (no marker running)
            }
        }
    };
    var w = Worker{ .heap = &heap };
    var pool: [threads]std.Thread = undefined;
    for (&pool) |*t| t.* = try std.Thread.spawn(.{}, Worker.run, .{&w});
    for (&pool) |*t| t.join();

    // Exactly N*M live cells, and the all-list length agrees with the counter —
    // a lost/double-linked prepend or a torn counter (the race a non-thread-safe
    // create would cause) would make these mismatch.
    try std.testing.expectEqual(@as(usize, threads * per), heap.live_cells);
    var walked: usize = 0;
    var it = heap.all;
    while (it) |hdr| : (it = hdr.next) walked += 1;
    try std.testing.expectEqual(@as(usize, threads * per), walked);
}

test "parallel concurrent mark-work OOM requires abort before sweep" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var unavailable = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(unavailable.allocator());
    heap.setParallel(true);
    defer heap.deinit();

    const root = try heap.create(TestRT.Node, .node);
    root.* = .{ .id = 1 };
    const child = try heap.create(TestRT.Node, .node);
    child.* = .{ .id = 2 };
    root.strong = child;
    try rt.roots.append(a, root);

    heap.beginConcurrentMarkParallel();
    try std.testing.expect(heap.markWorkPublicationFailed());
    try std.testing.expect(!heap.finishConcurrentMarkParallel());
    heap.abortConcurrentMarkParallel();
    try std.testing.expect(!heap.marking.load(.acquire));
    try std.testing.expect(!heap.concurrent.load(.acquire));
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    try std.testing.expectEqual(@as(usize, 1), heap.accounting().aborted_collections);
    try std.testing.expectEqualSlices(CollectionPhaseBoundary, &.{
        .full_prepare_begin,
        .full_trace_begin,
        .full_abort,
    }, rt.collection_phase_boundaries[0..rt.collection_phase_boundary_len]);

    unavailable.fail_index = std.math.maxInt(usize);
    heap.collect();
    try std.testing.expect(!heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
}

test "createBatch publishes nursery cells under one allocation lock" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    heap.setParallel(true);
    heap.setNurseryEnabled(true);
    defer heap.deinit();

    const N = TestRT.Node;
    var nodes: [32]*N = undefined;
    const locks_before = heap.alloc_lock_acquisitions_for_testing;
    try std.testing.expectEqual(nodes.len, try heap.createBatch(N, .node, &nodes));
    try std.testing.expectEqual(locks_before + 1, heap.alloc_lock_acquisitions_for_testing);
    for (nodes, 0..) |node, i| node.* = .{ .id = @intCast(i) };

    const bytes = nodes.len * Heap(TestRT).cellAllocationBytes(N);
    try std.testing.expectEqual(nodes.len, heap.live_cells);
    try std.testing.expectEqual(bytes, heap.bytes_live);
    try std.testing.expectEqual(nodes.len, heap.young_cells);
    try std.testing.expectEqual(bytes, heap.young_bytes);
    var walked: usize = 0;
    var it = heap.all;
    while (it) |hdr| : (it = hdr.next) walked += 1;
    try std.testing.expectEqual(nodes.len, walked);
}

test "createBatch keeps a short embedder batch on the compact publication path" {
    const a = std.testing.allocator;
    var rt = BatchAllocTestRT{ .allocator = a, .limit = 3 };
    const H = Heap(BatchAllocTestRT);
    var heap = H.init(a, &rt);
    heap.setParallel(true);
    heap.setNurseryEnabled(true);
    defer heap.deinit();
    rt.alloc_lock_probe = &heap.alloc_lock;

    const N = BatchAllocTestRT.Node;
    var nodes: [8]*N = undefined;
    const locks_before = heap.alloc_lock_acquisitions_for_testing;
    try std.testing.expectEqual(@as(usize, 3), try heap.createBatch(N, .node, &nodes));
    try std.testing.expectEqual(@as(usize, 1), rt.batch_calls);
    try std.testing.expectEqual(@as(usize, 1), rt.publish_batch_calls);
    try std.testing.expectEqual(@as(usize, 3), rt.published_cells);
    try std.testing.expect(rt.published_while_alloc_locked);
    try std.testing.expectEqual(locks_before + 1, heap.alloc_lock_acquisitions_for_testing);
    try std.testing.expectEqual(nodes[2], @as(*N, @ptrCast(@alignCast(H.payloadOf(heap.all.?)))));
    try std.testing.expectEqual(nodes[1], @as(*N, @ptrCast(@alignCast(H.payloadOf(heap.all.?.next.?)))));
    try std.testing.expectEqual(nodes[0], @as(*N, @ptrCast(@alignCast(H.payloadOf(heap.all.?.next.?.next.?)))));
    for (nodes[0..3], 0..) |node, i| node.* = .{ .id = @intCast(i) };
    try std.testing.expectEqual(@as(usize, 3), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 3), heap.young_cells);
}

test "large owned createBatch splices before publishing outside the allocation lock" {
    const a = std.testing.allocator;
    var rt = BatchAllocTestRT{ .allocator = a };
    const H = Heap(BatchAllocTestRT);
    var heap = H.init(a, &rt);
    heap.setParallel(true);
    heap.setNurseryEnabled(true);
    defer heap.deinit();
    rt.alloc_lock_probe = &heap.alloc_lock;

    const N = BatchAllocTestRT.Node;
    var nodes: [64]*N = undefined;
    const locks_before = heap.alloc_lock_acquisitions_for_testing;
    try std.testing.expectEqual(nodes.len, try heap.createBatch(N, .node, &nodes));
    try std.testing.expectEqual(@as(usize, 1), rt.publish_batch_calls);
    try std.testing.expectEqual(nodes.len, rt.published_cells);
    try std.testing.expect(!rt.published_while_alloc_locked);
    try std.testing.expectEqual(locks_before + 1, heap.alloc_lock_acquisitions_for_testing);
    try std.testing.expectEqual(nodes[nodes.len - 1], @as(*N, @ptrCast(@alignCast(H.payloadOf(heap.all.?)))));
    try std.testing.expectEqual(nodes.len, heap.live_cells);
    try std.testing.expectEqual(nodes.len, heap.young_cells);
}

test "parallel owned batches publish through private aggregate shards" {
    var rt = ShardedBatchTestRT{};
    const H = Heap(ShardedBatchTestRT);
    var heap = H.init(std.heap.page_allocator, &rt);
    heap.setNurseryEnabled(true);
    heap.setParallel(true);
    defer heap.deinit();

    const threads = 8;
    const batches_per_thread = 8;
    const batch_size = 64;
    const Worker = struct {
        heap: *H,
        lane: usize,

        fn run(self: *@This()) void {
            var nodes: [batch_size]*ShardedBatchTestRT.Node = undefined;
            for (0..batches_per_thread) |batch| {
                const count = self.heap.createBatch(ShardedBatchTestRT.Node, .node, &nodes) catch unreachable;
                std.debug.assert(count == nodes.len);
                for (nodes, 0..) |node, i| node.* = .{ .id = self.lane * 10_000 + batch * batch_size + i };
            }
        }
    };
    var workers: [threads]Worker = undefined;
    var pool: [threads]std.Thread = undefined;
    for (&pool, &workers, 0..) |*thread, *worker, lane| {
        worker.* = .{ .heap = &heap, .lane = lane };
        thread.* = try std.Thread.spawn(.{}, Worker.run, .{worker});
    }
    for (&pool) |*thread| thread.join();

    const expected = threads * batches_per_thread * batch_size;
    try std.testing.expectEqual(@as(usize, 0), heap.alloc_lock_acquisitions_for_testing);
    try std.testing.expectEqual(@as(usize, threads * batches_per_thread), heap.sharded_publications_for_testing.load(.monotonic));
    try std.testing.expectEqual(@as(?*H.Header, null), heap.all);
    const before = heap.accounting();
    try std.testing.expectEqual(@as(usize, expected), before.live_cells);
    try std.testing.expectEqual(expected * H.cellAllocationBytes(ShardedBatchTestRT.Node), before.live_bytes);

    heap.collectYoung();
    const after = heap.accounting();
    try std.testing.expectEqual(@as(usize, 0), after.live_cells);
    for (&rt.published) |*slot| try std.testing.expectEqual(@as(?*anyopaque, null), slot.load(.acquire));
}

test "parallel mark closes sharded publication before and after header publication" {
    var rt = ShardedBatchTestRT{};
    const H = Heap(ShardedBatchTestRT);
    var heap = H.init(std.heap.page_allocator, &rt);
    heap.setNurseryEnabled(true);
    heap.setParallel(true);
    defer heap.deinit();

    const batch_size = 64;
    const Publisher = struct {
        heap: *H,
        base: usize,

        fn run(self: *@This()) void {
            var nodes: [batch_size]*ShardedBatchTestRT.Node = undefined;
            const count = self.heap.createBatch(ShardedBatchTestRT.Node, .node, &nodes) catch unreachable;
            std.debug.assert(count == nodes.len);
            for (nodes, 0..) |node, i| node.* = .{ .id = self.base + i };
        }
    };
    const waitFor = struct {
        fn flag(value: *std.atomic.Value(bool)) void {
            while (!value.load(.acquire)) std.Thread.yield() catch {};
        }
    }.flag;

    // Raw reservations stay absent from the iterator. Once marking closes the
    // shard gate, the resumed publisher takes the existing born-grey fallback.
    rt.pause_allocate.store(true, .release);
    var raw_publisher = Publisher{ .heap = &heap, .base = 1000 };
    const raw_thread = try std.Thread.spawn(.{}, Publisher.run, .{&raw_publisher});
    waitFor(&rt.allocate_ready);
    heap.beginConcurrentMarkParallel();
    rt.release_allocate.store(true, .release);
    raw_thread.join();
    heap.abortConcurrentMarkParallel();
    try std.testing.expectEqual(@as(usize, batch_size), heap.accounting().live_cells);
    heap.collectYoung();

    // This publisher has initialized every header and is stopped immediately
    // before bitmap publication. The collector must observe its active shard
    // and cannot complete begin/whitening until publication and counters land.
    rt.pause_allocate.store(false, .release);
    rt.pause_publish.store(true, .release);
    var header_publisher = Publisher{ .heap = &heap, .base = 2000 };
    const header_thread = try std.Thread.spawn(.{}, Publisher.run, .{&header_publisher});
    waitFor(&rt.publish_ready);

    const Collector = struct {
        heap: *H,
        started: std.atomic.Value(bool) = .init(false),
        completed: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            self.started.store(true, .release);
            self.heap.beginConcurrentMarkParallel();
            self.completed.store(true, .release);
        }
    };
    var collector = Collector{ .heap = &heap };
    const collector_thread = try std.Thread.spawn(.{}, Collector.run, .{&collector});
    waitFor(&collector.started);
    while (heap.sharded_publication_gate.load(.seq_cst)) std.Thread.yield() catch {};
    try std.testing.expect(!collector.completed.load(.acquire));
    rt.release_publish.store(true, .release);
    header_thread.join();
    collector_thread.join();
    try std.testing.expect(collector.completed.load(.acquire));
    heap.abortConcurrentMarkParallel();
    try std.testing.expectEqual(@as(usize, batch_size), heap.accounting().live_cells);
    heap.collectYoung();
}

test "createBatch falls back normally when the embedder batch is empty" {
    const a = std.testing.allocator;
    var rt = BatchAllocTestRT{ .allocator = a, .limit = 0 };
    var heap = Heap(BatchAllocTestRT).init(a, &rt);
    defer heap.deinit();

    const N = BatchAllocTestRT.Node;
    var nodes: [4]*N = undefined;
    try std.testing.expectEqual(nodes.len, try heap.createBatch(N, .node, &nodes));
    try std.testing.expectEqual(@as(usize, 1), rt.batch_calls);
    for (nodes, 0..) |node, i| node.* = .{ .id = @intCast(i) };
    try std.testing.expectEqual(nodes.len, heap.live_cells);
}

test "owned createBatch keeps the marking publication fallback" {
    const a = std.testing.allocator;
    var rt = BatchAllocTestRT{ .allocator = a };
    const H = Heap(BatchAllocTestRT);
    var heap = H.init(a, &rt);
    heap.setParallel(true);
    defer heap.deinit();
    rt.alloc_lock_probe = &heap.alloc_lock;
    heap.marking.store(true, .release);

    const N = BatchAllocTestRT.Node;
    var nodes: [4]*N = undefined;
    try std.testing.expectEqual(nodes.len, try heap.createBatch(N, .node, &nodes));
    var header = heap.all;
    var count: usize = 0;
    while (header) |h| : (header = h.next) {
        try std.testing.expect(Heap(BatchAllocTestRT).headerFlagLoad(
            h,
            Heap(BatchAllocTestRT).header_marked,
            .acquire,
        ));
        count += 1;
    }
    try std.testing.expectEqual(nodes.len, count);
    try std.testing.expectEqual(@as(usize, 1), rt.publish_batch_calls);
    try std.testing.expect(rt.published_while_alloc_locked);
}

test "createBatch publishes a partial prefix before preserving OOM order" {
    const a = std.testing.allocator;
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 2 });
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(failing.allocator(), &rt);
    var nodes: [4]*TestRT.Node = undefined;
    const count = try heap.createBatch(TestRT.Node, .node, &nodes);
    try std.testing.expectEqual(@as(usize, 2), count);
    for (nodes[0..count], 0..) |node, i| node.* = .{ .id = @intCast(i) };
    try std.testing.expectEqual(count, heap.live_cells);
    try std.testing.expectError(error.OutOfMemory, heap.createBatch(TestRT.Node, .node, nodes[count..]));
    try std.testing.expectEqual(count, heap.live_cells);
    heap.deinit();
    try std.testing.expectEqual(failing.allocations, failing.deallocations);
    try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
}

test "parallel: batched mutators preserve the all-list and amortize publication locks" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(std.heap.page_allocator);
    heap.backing = std.heap.page_allocator;
    heap.setParallel(true);
    defer heap.deinit();

    const N = TestRT.Node;
    const threads = 8;
    const per = 2048;
    const batch_size = 32;
    const Worker = struct {
        heap: *Heap(TestRT),
        fn run(s: *@This()) void {
            var created: usize = 0;
            var nodes: [batch_size]*N = undefined;
            while (created < per) {
                const count = @min(batch_size, per - created);
                const published = s.heap.createBatch(N, .node, nodes[0..count]) catch return;
                for (nodes[0..published], 0..) |node, i|
                    node.* = .{ .id = @intCast(created + i) };
                created += published;
            }
        }
    };
    var worker = Worker{ .heap = &heap };
    var pool: [threads]std.Thread = undefined;
    for (&pool) |*thread| thread.* = try std.Thread.spawn(.{}, Worker.run, .{&worker});
    for (&pool) |*thread| thread.join();

    try std.testing.expectEqual(@as(usize, threads * per), heap.live_cells);
    try std.testing.expectEqual(@as(usize, threads * (per / batch_size)), heap.alloc_lock_acquisitions_for_testing);
    var walked: usize = 0;
    var it = heap.all;
    while (it) |hdr| : (it = hdr.next) walked += 1;
    try std.testing.expectEqual(@as(usize, threads * per), walked);
}

test "parallel concurrent mark: collector marks + sweeps while mutators allocate, no GIL" {
    // The mid-script parallel-GC mechanism (issue #1 M3): a concurrent mark runs
    // while several mutators allocate and build object graphs on other threads
    // with no GIL. Exercises the three parallel-safe paths together —
    //   - `beginConcurrentMarkParallel`: whitens + arms the barrier under
    //     `alloc_lock` while peers are mid-`create`;
    //   - `concurrentMarkRound`: the marker drains its stack + the peers'
    //     `barrier_buf` hand-off while they keep mutating;
    //   - `sweepPhase` under `parallel`: the final sweep unlinks dead cells from
    //     `all` while (quiesced-at-finish) peers could still hold `alloc_lock`.
    // Determinism: each mutator builds a PRIVATE chain under its OWN rooted
    // holder, so a chain node is always reachable from a root and survives; the
    // pre-begin garbage is never linked, stays white, and is reclaimed. TSan
    // proves the whiten/mark/sweep vs. parallel-`create`/`writeBarrier` paths
    // are race-free.
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(std.heap.page_allocator);
    heap.backing = std.heap.page_allocator; // thread-safe cell slabs
    heap.setParallel(true);
    defer heap.deinit();

    const N = TestRT.Node;
    const threads = 4;
    const chain_per = 500;
    const garbage_n = 800;

    // Rooted holders, one per mutator (so chains never share a slot).
    var holders: [threads]*N = undefined;
    for (&holders, 0..) |*slot, i| {
        const h = try heap.create(N, .node);
        h.* = .{ .id = @intCast(1000 + i) };
        slot.* = h;
        try rt.roots.append(a, h);
    }
    // Pre-begin garbage: white, never linked → must be swept.
    var g: usize = 0;
    while (g < garbage_n) : (g += 1) {
        const node = try heap.create(N, .node);
        node.* = .{ .id = 7 };
    }

    const Shared = struct {
        heap: *Heap(TestRT),
        holders: []*N,
        started: std.atomic.Value(u32) = .init(0),
        done: std.atomic.Value(u32) = .init(0),

        fn markLoop(s: *@This()) void {
            // Drain rounds until every mutator is done and a final round is
            // clean (nothing left grey / handed off).
            while (true) {
                const q = s.heap.concurrentMarkRound();
                if (s.done.load(.acquire) == threads and q) break;
                std.atomic.spinLoopHint();
            }
        }
    };
    const Worker = struct {
        s: *Shared,
        idx: usize,
        fn run(w: *@This()) void {
            _ = w.s.started.fetchAdd(1, .release);
            // Build a private chain of fresh nodes under this thread's holder.
            // Each `create` is a parallel allocation (born grey once the mark is
            // armed); the link store fires the insertion barrier.
            var prev = w.s.holders[w.idx];
            var i: u32 = 0;
            while (i < chain_per) : (i += 1) {
                const node = w.s.heap.create(N, .node) catch return;
                node.* = .{ .id = i };
                // Release store: publishes `node`'s initialization to the marker,
                // which reads this slot with an acquire load (see `TestRT.trace`).
                @atomicStore(?*N, &prev.strong, node, .release);
                w.s.heap.writeBarrier(node);
                prev = node;
            }
            _ = w.s.done.fetchAdd(1, .release);
        }
    };
    var shared = Shared{ .heap = &heap, .holders = holders[0..] };

    // Spawn mutators first; begin the mark while they are already allocating, so
    // the whiten pass races live `create` calls.
    var workers: [threads]Worker = undefined;
    for (&workers, 0..) |*w, i| w.* = .{ .s = &shared, .idx = i };
    var mpool: [threads]std.Thread = undefined;
    for (&mpool, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, Worker.run, .{&workers[i]});
    // Let at least one mutator get into its allocation loop before arming.
    while (shared.started.load(.acquire) == 0) std.atomic.spinLoopHint();
    heap.beginConcurrentMarkParallel();
    const mk = try std.Thread.spawn(.{}, Shared.markLoop, .{&shared});

    for (&mpool) |*t| t.join();
    mk.join();
    // Mutators quiesced (joined): finish + sweep.
    heap.finishConcurrentMark();

    // Every holder + its full chain survives; the pre-begin garbage is gone.
    try std.testing.expectEqual(@as(usize, threads * (1 + chain_per)), heap.live_cells);
    try std.testing.expectEqual(@as(usize, garbage_n), rt.finalized.items.len);
    for (holders) |h| {
        var cur: ?*N = h.strong;
        var count: usize = 0;
        while (cur) |c| : (cur = c.strong) count += 1;
        try std.testing.expectEqual(@as(usize, chain_per), count);
    }
}

test "parallel concurrent mark: stale barrier append after abort is ignored" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(std.heap.page_allocator);
    heap.setParallel(true);
    defer heap.deinit();

    const node = try heap.create(TestRT.Node, .node);
    node.* = .{ .id = 42 };
    const hdr = Heap(TestRT).headerOf(node);
    Heap(TestRT).headerFlagStore(hdr, Heap(TestRT).header_marked, false, .monotonic);
    heap.marked_count = 0;
    heap.marking.store(true, .release);
    heap.concurrent.store(true, .release);

    heap.lockBarrier();
    const Worker = struct {
        heap: *Heap(TestRT),
        node: *TestRT.Node,
        fn run(w: *@This()) void {
            w.heap.writeBarrier(w.node);
        }
    };
    var worker = Worker{ .heap = &heap, .node = node };
    const t = try std.Thread.spawn(.{}, Worker.run, .{&worker});

    while (!Heap(TestRT).headerFlagLoad(hdr, Heap(TestRT).header_marked, .acquire)) std.atomic.spinLoopHint();
    heap.marking.store(false, .release);
    heap.concurrent.store(false, .release);
    heap.barrier_buf.clearRetainingCapacity();
    heap.unlockBarrier();
    t.join();

    try std.testing.expectEqual(@as(usize, 0), heap.barrier_buf.items.len);
}

test "minor cycle retires an owner card once its young referent is tenured" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    const H = Heap(TestRT);
    var heap = H.init(a, &rt);
    defer heap.deinit();
    heap.setNurseryTenuringAge(3);
    heap.setNurseryEnabled(true);

    const owner = try heap.create(TestRT.Node, .node);
    owner.* = .{ .id = 1 };
    try rt.roots.append(a, owner);
    heap.collect();
    try std.testing.expectEqual(@as(usize, 0), heap.remembered_owners.items.len);

    const child = try heap.create(TestRT.Node, .node);
    child.* = .{ .id = 2 };
    owner.strong = child;
    heap.writeBarrierFromManaged(owner, child);
    try std.testing.expectEqual(@as(usize, 1), heap.remembered_owners.items.len);

    // Ages 1 and 2 stay young, so the old owner keeps its card.
    heap.collectYoung();
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 1), heap.remembered_owners.items.len);
    try std.testing.expect(H.headerFlagLoad(H.headerOf(owner), H.header_remembered_owner, .monotonic));

    // The third cycle promotes the child: the owner's edge becomes old-to-old.
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 0), heap.young_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.remembered_owners.items.len);
    try std.testing.expect(!H.headerFlagLoad(H.headerOf(owner), H.header_remembered_owner, .monotonic));
    try std.testing.expect(!H.headerFlagLoad(H.headerOf(owner), H.header_young_edge, .monotonic));
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);

    // A later young store re-cards the owner through the ordinary barrier.
    const replacement = try heap.create(TestRT.Node, .node);
    replacement.* = .{ .id = 3 };
    owner.strong = replacement;
    heap.writeBarrierFromManaged(owner, replacement);
    try std.testing.expectEqual(@as(usize, 1), heap.remembered_owners.items.len);
    heap.collectYoung();
    heap.collectYoung();
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 3), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    try std.testing.expectEqual(@as(usize, 0), heap.remembered_owners.items.len);
    heap.collect();
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(u32, 2), rt.finalized.items[0]);
}

test "promoted cells keep a card only while they reach a cell that stays young" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryTenuringAge(2);
    heap.setNurseryEnabled(true);

    const lone = try heap.create(TestRT.Node, .node);
    lone.* = .{ .id = 1 };
    try rt.roots.append(a, lone);
    const parent = try heap.create(TestRT.Node, .node);
    parent.* = .{ .id = 2 };
    try rt.roots.append(a, parent);
    heap.collectYoung();

    // The parent is young, so this store needs no barrier.
    const child = try heap.create(TestRT.Node, .node);
    child.* = .{ .id = 3 };
    parent.strong = child;
    heap.collectYoung();
    // Both roots are promoted; only the parent still reaches a young cell.
    try std.testing.expectEqual(@as(usize, 1), heap.young_cells);
    try std.testing.expectEqual(@as(usize, 1), heap.remembered_owners.items.len);
    try std.testing.expectEqual(@as(*anyopaque, parent), Heap(TestRT).payloadOf(heap.remembered_owners.items[0]));

    // The retained child survives through that card alone, then tenures.
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 3), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.young_cells);
    try std.testing.expectEqual(@as(usize, 0), heap.remembered_owners.items.len);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
}

/// A weak table whose entries are pruned through `isLive` alone, like a
/// runtime WeakSet or FinalizationRegistry: its trace exposes no edge, so
/// only the weak pass can observe a young key.
const IsLiveWeakRT = struct {
    pub const Kind = enum { node, table };
    const Node = struct { id: u32 = 0 };
    const Table = struct { keys: std.ArrayListUnmanaged(*Node) = .empty };

    heap: ?*Heap(IsLiveWeakRT) = null,
    roots: std.ArrayListUnmanaged(*anyopaque) = .empty,
    finalized: std.ArrayListUnmanaged(u32) = .empty,

    pub fn traceRoots(self: *IsLiveWeakRT, v: anytype) void {
        for (self.roots.items) |r| v.mark(r);
    }

    pub fn trace(_: *anyopaque, _: Kind, _: anytype) void {}

    pub fn afterWeak(self: *IsLiveWeakRT, cell: *anyopaque, kind: Kind) void {
        if (kind != .table) return;
        const t: *Table = @ptrCast(@alignCast(cell));
        var i: usize = 0;
        while (i < t.keys.items.len) {
            if (self.heap.?.isLive(t.keys.items[i])) i += 1 else _ = t.keys.swapRemove(i);
        }
    }

    pub fn finalize(self: *IsLiveWeakRT, cell: *anyopaque, kind: Kind) void {
        switch (kind) {
            .node => self.finalized.append(std.testing.allocator, @as(*Node, @ptrCast(@alignCast(cell))).id) catch {},
            .table => @as(*Table, @ptrCast(@alignCast(cell))).keys.deinit(std.testing.allocator),
        }
    }
};

test "an old weak owner keeps its card while a weak pass sees a young key" {
    const a = std.testing.allocator;
    var rt = IsLiveWeakRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(IsLiveWeakRT).init(a, &rt);
    rt.heap = &heap;
    defer heap.deinit();
    heap.setNurseryTenuringAge(3);
    heap.setNurseryEnabled(true);

    const table = try heap.create(IsLiveWeakRT.Table, .table);
    table.* = .{};
    try rt.roots.append(a, table);
    heap.collect();

    const key = try heap.create(IsLiveWeakRT.Node, .node);
    key.* = .{ .id = 7 };
    try rt.roots.append(a, key);
    try table.keys.append(a, key);
    heap.writeBarrierWeak(table);

    // The key survives young; only the weak pass saw it, and that must be
    // enough to keep the table carded for the cycle in which the key dies.
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 1), heap.remembered_owners.items.len);
    _ = rt.roots.pop();
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 0), table.keys.items.len);
    try std.testing.expectEqual(@as(u32, 7), rt.finalized.items[0]);

    // With no young key left, the next cycle retires the card.
    const garbage = try heap.create(IsLiveWeakRT.Node, .node);
    garbage.* = .{ .id = 8 };
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 0), heap.remembered_owners.items.len);
}

test "unbarriered old kinds stay carded without rescanning the old generation" {
    const a = std.testing.allocator;
    var rt = EphRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(EphRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const table = try heap.create(EphRT.Table, .table);
    table.* = .{};
    try rt.roots.append(a, table);
    heap.collect();
    try std.testing.expect(heap.old_on_minor_scan_pending);

    // The first minor cycle finds the old table once.
    const first_garbage = try heap.create(EphRT.Node, .node);
    first_garbage.* = .{ .id = 10 };
    heap.collectYoung();
    try std.testing.expect(!heap.old_on_minor_scan_pending);
    try std.testing.expectEqual(@as(usize, 1), heap.remembered_owners.items.len);

    // Its card survives pruning although nothing young is reachable, so an
    // unbarriered store between cycles is still traced.
    const second_garbage = try heap.create(EphRT.Node, .node);
    second_garbage.* = .{ .id = 11 };
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 1), heap.remembered_owners.items.len);
    const key = try heap.create(EphRT.Node, .node);
    key.* = .{ .id = 1 };
    const value = try heap.create(EphRT.Node, .node);
    value.* = .{ .id = 2 };
    try rt.roots.append(a, key);
    try table.entries.append(a, .{ .key = key, .value = value });
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 3), heap.live_cells);
    try std.testing.expectEqualSlices(u32, &.{ 10, 11 }, rt.finalized.items);

    // A promoted cell of an unbarriered kind is carded at promotion.
    const late_table = try heap.create(EphRT.Table, .table);
    late_table.* = .{};
    try rt.roots.append(a, late_table);
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 2), heap.remembered_owners.items.len);
}

const EpochRT = struct {
    pub const Kind = enum { node };
    const Node = struct { next: ?*Node = null };

    roots: std.ArrayListUnmanaged(*Node) = .empty,
    epochs: std.ArrayListUnmanaged(u64) = .empty,

    pub fn traceRoots(self: *EpochRT, v: anytype) void {
        for (self.roots.items) |r| v.mark(r);
    }

    pub fn trace(cell: *anyopaque, _: Kind, v: anytype) void {
        const n: *Node = @ptrCast(@alignCast(cell));
        const rt: *EpochRT = v.heap.ctx;
        rt.epochs.append(std.testing.allocator, v.minorTraceEpoch()) catch {};
        v.mark(n.next);
    }

    pub fn finalize(_: *EpochRT, _: *anyopaque, _: Kind) void {}
};

test "minor trace epochs are unique per attempt and absent from full marking" {
    const a = std.testing.allocator;
    var rt = EpochRT{};
    defer rt.roots.deinit(a);
    defer rt.epochs.deinit(a);

    var heap = Heap(EpochRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const tail = try heap.create(EpochRT.Node, .node);
    tail.* = .{};
    const head = try heap.create(EpochRT.Node, .node);
    head.* = .{ .next = tail };
    try rt.roots.append(a, head);

    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 2), rt.epochs.items.len);
    const first = rt.epochs.items[0];
    try std.testing.expect(first != 0);
    try std.testing.expectEqual(first, rt.epochs.items[1]);

    rt.epochs.clearRetainingCapacity();
    const young = try heap.create(EpochRT.Node, .node);
    young.* = .{};
    head.next = young;
    heap.writeBarrierFromManaged(head, young);
    heap.collectYoung();
    try std.testing.expect(rt.epochs.items.len != 0);
    for (rt.epochs.items) |epoch| {
        try std.testing.expect(epoch != 0);
        try std.testing.expect(epoch != first);
    }

    rt.epochs.clearRetainingCapacity();
    heap.collect();
    try std.testing.expect(rt.epochs.items.len != 0);
    for (rt.epochs.items) |epoch| try std.testing.expectEqual(@as(u64, 0), epoch);
}

test "nursery_force_full triggers full collection even when nursery is empty" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const old = try heap.createInit(TestRT.Node, .node, .{ .id = 1 });
    try rt.roots.append(a, old);
    heap.collectYoung(); // promotes `old`, nursery is now empty (young_bytes == 0)
    try std.testing.expectEqual(@as(usize, 0), heap.young_bytes);

    // Drop root and force a full GC via null weak barrier while nursery is empty.
    rt.roots.clearRetainingCapacity();
    heap.writeBarrierWeak(null);
    try std.testing.expect(heap.shouldCollectYoung());
    heap.maybeCollect();

    try std.testing.expect(!heap.nursery_force_full.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), heap.full_collections);
    try std.testing.expectEqual(@as(usize, 0), heap.live_cells);
    try std.testing.expectEqualSlices(u32, &.{1}, rt.finalized.items);
    try heap.verifyHeap();
}

test "unaligned and low wild pointers are rejected safely without UB" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const live = try heap.createInit(TestRT.Node, .node, .{ .id = 1 });
    try rt.roots.append(a, live);

    const bad_addrs = [_]usize{ 1, 7, 8, 16, 31, 0x1001, 0x1007, 0x1008, @intFromPtr(live) + 1 };
    var visitor = Heap(TestRT).Visitor{ .heap = &heap };
    for (bad_addrs) |addr| {
        const ptr: *anyopaque = @ptrFromInt(addr);
        try std.testing.expect(!visitor.isManaged(ptr));
        try std.testing.expectEqual(@as(?Heap(TestRT).CellMetadata, null), heap.cellMetadata(ptr));
        heap.writeBarrier(ptr);
        heap.writeBarrierFrom(ptr, live);
        heap.writeBarrierFrom(live, ptr);
    }
    try heap.verifyHeap();
}

test "conservative address-index OOM aborts cleanly instead of panicking" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var scratch = std.testing.FailingAllocator.init(a, .{});
    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(scratch.allocator());
    defer heap.deinit();

    const n1 = try heap.createInit(TestRT.Node, .node, .{ .id = 1 });
    const n2 = try heap.createInit(TestRT.Node, .node, .{ .id = 2 });
    const words = [_]usize{@intFromPtr(n1)};
    rt.conservative_words = &words;
    _ = n2;

    // Pre-reserve mark_stack so only building `addr_index` allocates and fails.
    try heap.mark_stack.ensureTotalCapacityPrecise(scratch.allocator(), 8);
    scratch.fail_index = scratch.alloc_index;

    heap.collect();
    try std.testing.expect(scratch.has_induced_failure);
    try std.testing.expect(heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized.items.len);
    try std.testing.expectEqual(@as(usize, 1), heap.accounting().aborted_collections);

    scratch.fail_index = std.math.maxInt(usize);
    heap.collect();
    try std.testing.expect(!heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
    try std.testing.expectEqualSlices(u32, &.{2}, rt.finalized.items);
    try heap.verifyHeap();
}

const FastWeakContainerRT = struct {
    pub const Kind = enum { node, table };
    const Node = struct { id: u32 = 0, strong: ?*Node = null };
    const Entry = struct { key: ?*Node = null, value: ?*Node = null };
    const Table = struct { entries: std.ArrayListUnmanaged(Entry) = .empty };

    roots: std.ArrayListUnmanaged(*anyopaque) = .empty,
    finalized: std.ArrayListUnmanaged(u32) = .empty,
    ephemeron_non_table_calls: usize = 0,
    after_weak_non_table_calls: usize = 0,
    ephemeron_table_calls: usize = 0,

    pub fn isWeakContainer(kind: Kind) bool {
        return kind == .table;
    }
    pub fn traceRoots(self: *FastWeakContainerRT, v: anytype) void {
        for (self.roots.items) |r| v.mark(r);
    }
    pub fn trace(cell: *anyopaque, kind: Kind, v: anytype) void {
        switch (kind) {
            .node => {
                const n: *Node = @ptrCast(@alignCast(cell));
                v.mark(n.strong);
            },
            .table => {
                const t: *Table = @ptrCast(@alignCast(cell));
                for (t.entries.items) |*e| v.markWeak(@ptrCast(&e.key));
            },
        }
    }
    pub fn traceEphemeron(self: *FastWeakContainerRT, cell: *anyopaque, kind: Kind, v: anytype) void {
        switch (kind) {
            .node => self.ephemeron_non_table_calls += 1,
            .table => {
                self.ephemeron_table_calls += 1;
                const t: *Table = @ptrCast(@alignCast(cell));
                for (t.entries.items) |e| {
                    if (v.isMarked(e.key)) v.mark(e.value);
                }
            },
        }
    }
    pub fn afterWeak(self: *FastWeakContainerRT, cell: *anyopaque, kind: Kind) void {
        switch (kind) {
            .node => self.after_weak_non_table_calls += 1,
            .table => {
                const t: *Table = @ptrCast(@alignCast(cell));
                var i: usize = 0;
                while (i < t.entries.items.len) {
                    if (t.entries.items[i].key == null) _ = t.entries.swapRemove(i) else i += 1;
                }
            },
        }
    }
    pub fn finalize(self: *FastWeakContainerRT, cell: *anyopaque, kind: Kind) void {
        switch (kind) {
            .node => self.finalized.append(std.testing.allocator, @as(*Node, @ptrCast(@alignCast(cell))).id) catch {},
            .table => @as(*Table, @ptrCast(@alignCast(cell))).entries.deinit(std.testing.allocator),
        }
    }
};

test "multi-hop ephemeron chain converges and isWeakContainer skips non-weak cells" {
    const a = std.testing.allocator;
    var rt = FastWeakContainerRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(FastWeakContainerRT).init(a, &rt);
    defer heap.deinit();

    // Create 100 plain nodes + 4 chained WeakMaps: k1 -> k2 -> k3 -> k4 -> v
    const k1 = try heap.createInit(FastWeakContainerRT.Node, .node, .{ .id = 1 });
    const k2 = try heap.createInit(FastWeakContainerRT.Node, .node, .{ .id = 2 });
    const k3 = try heap.createInit(FastWeakContainerRT.Node, .node, .{ .id = 3 });
    const k4 = try heap.createInit(FastWeakContainerRT.Node, .node, .{ .id = 4 });
    const val = try heap.createInit(FastWeakContainerRT.Node, .node, .{ .id = 5 });
    const dead_k = try heap.createInit(FastWeakContainerRT.Node, .node, .{ .id = 6 });
    const dead_v = try heap.createInit(FastWeakContainerRT.Node, .node, .{ .id = 7 });

    var prev = k1;
    for (0..100) |i| {
        const extra = try heap.createInit(FastWeakContainerRT.Node, .node, .{ .id = @intCast(100 + i) });
        prev.strong = extra;
        prev = extra;
    }

    const t1 = try heap.createInit(FastWeakContainerRT.Table, .table, .{});
    const t2 = try heap.createInit(FastWeakContainerRT.Table, .table, .{});
    const t3 = try heap.createInit(FastWeakContainerRT.Table, .table, .{});
    const t4 = try heap.createInit(FastWeakContainerRT.Table, .table, .{});
    // Reverse order to force multiple fixpoint iterations!
    try t4.entries.append(a, .{ .key = k4, .value = val });
    try t3.entries.append(a, .{ .key = k3, .value = k4 });
    try t2.entries.append(a, .{ .key = k2, .value = k3 });
    try t1.entries.append(a, .{ .key = k1, .value = k2 });
    try t1.entries.append(a, .{ .key = dead_k, .value = dead_v });

    try rt.roots.appendSlice(a, &.{ t4, t3, t2, t1, k1 });
    heap.collect();

    try std.testing.expectEqual(@as(usize, 0), rt.ephemeron_non_table_calls);
    try std.testing.expectEqual(@as(usize, 0), rt.after_weak_non_table_calls);
    try std.testing.expect(rt.ephemeron_table_calls >= 4);
    // 100 extras + k1..k4 + val + t1..t4 = 109 live; dead_k + dead_v reclaimed.
    try std.testing.expectEqual(@as(usize, 109), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 2), rt.finalized.items.len);
    try std.testing.expectEqual(@as(usize, 1), t1.entries.items.len);
    try heap.verifyHeap();
}

test "weak_slots exceeding live_cells during concurrent marking clears dead slots cleanly" {
    const a = std.testing.allocator;
    var rt = FastWeakContainerRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(FastWeakContainerRT).init(a, &rt);
    heap.setAuxAllocator(std.heap.page_allocator);
    defer heap.deinit();

    const table = try heap.createInit(FastWeakContainerRT.Table, .table, .{});
    const dead_key = try heap.createInit(FastWeakContainerRT.Node, .node, .{ .id = 99 });
    // Register 256 weak slots on 1 table when live_cells is only 2.
    for (0..256) |_| try table.entries.append(a, .{ .key = dead_key, .value = null });
    try rt.roots.append(a, table);

    heap.beginConcurrentMark();
    while (!heap.concurrentMarkRound()) {}
    heap.finishConcurrentMark();

    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 0), table.entries.items.len);
    try std.testing.expectEqualSlices(u32, &.{99}, rt.finalized.items);
    try heap.verifyHeap();
}

test "sharded publication handles more than 64 sequential threads without exhausting slots" {
    if (builtin.single_threaded) return error.SkipZigTest;

    var rt = ShardedBatchTestRT{};
    const H = Heap(ShardedBatchTestRT);
    var heap = H.init(std.heap.page_allocator, &rt);
    heap.setNurseryEnabled(true);
    heap.setParallel(true);
    defer heap.deinit();

    const batch_size = 64;
    const total_threads = 72; // exceeds the 64-entry shard table
    const Worker = struct {
        heap: *H,
        fn run(self: *@This()) void {
            var nodes: [batch_size]*ShardedBatchTestRT.Node = undefined;
            const n = self.heap.createBatch(ShardedBatchTestRT.Node, .node, &nodes) catch unreachable;
            std.debug.assert(n == batch_size);
            for (nodes, 0..) |node, i| node.* = .{ .id = i };
        }
    };

    var worker = Worker{ .heap = &heap };
    for (0..total_threads) |i| {
        const t = try std.Thread.spawn(.{}, Worker.run, .{&worker});
        t.join();
        // Collect periodically so published[] (capacity 4096) stays bounded.
        if ((i + 1) % 32 == 0) {
            heap.collectYoung();
            rt.next_published.store(0, .release);
        }
    }
    try std.testing.expectEqual(@as(usize, total_threads), heap.sharded_publications_for_testing.load(.monotonic));
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 0), heap.accounting().live_cells);
    try heap.verifyHeap();
}

test "external memory pressure, configurable thresholds, flex allocs, and diagnostics" {
    const a = std.testing.allocator;
    var rt = EphRT{ .has_weak_work = false };
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    const H = Heap(EphRT);
    var heap = H.init(a, &rt);
    defer heap.deinit();

    heap.setMinThresholdBytes(1024);
    heap.setMaxThresholdBytes(8192);
    heap.setGrowthFactorPercent(150);

    const n = try heap.createInit(EphRT.Node, .node, .{ .id = 1 });
    const flex = try heap.createExtra(EphRT.Node, 128, .node);
    flex.* = .{ .id = 2 };
    const raw_sized = try heap.createSized(64, .node);
    const sized_node: *EphRT.Node = @ptrCast(@alignCast(raw_sized));
    sized_node.* = .{ .id = 3 };
    try rt.roots.appendSlice(a, &.{ n, flex, sized_node });

    try std.testing.expectEqual(@sizeOf(EphRT.Node) + 128, heap.cellMetadata(flex).?.size);
    try std.testing.expectEqual(@as(usize, 64), heap.cellMetadata(raw_sized).?.size);

    // External bytes push shouldCollect() over threshold even with tiny cell bytes.
    heap.threshold_bytes = 4096;
    try std.testing.expect(!heap.shouldCollect());
    heap.addExternalBytes(4096);
    try std.testing.expectEqual(@as(usize, 4096), heap.externalBytes());
    try std.testing.expectEqual(@as(usize, 4096), heap.accounting().external_bytes);
    try std.testing.expect(heap.shouldCollect());
    heap.subExternalBytes(5000); // saturates at 0
    try std.testing.expectEqual(@as(usize, 0), heap.externalBytes());

    // statsByKind and forEachCell inspect every live cell cleanly.
    const kind_stats = heap.statsByKind();
    try std.testing.expectEqual(@as(usize, 3), kind_stats.get(.node).cells);
    try std.testing.expectEqual(@as(usize, 0), kind_stats.get(.table).cells);

    var visited_count: usize = 0;
    heap.forEachCell(&visited_count, struct {
        fn cb(count: *usize, entry: H.CellEntry) void {
            std.debug.assert(entry.metadata.kind == .node);
            count.* += 1;
        }
    }.cb);
    try std.testing.expectEqual(@as(usize, 3), visited_count);

    // Full collect respects configured growth factor & max cap.
    heap.collect();
    try std.testing.expect(heap.threshold_bytes >= 1024 and heap.threshold_bytes <= 8192);
    try heap.verifyHeap();

    // writeBarrierSlice preserves young children behind an old owner.
    heap.setNurseryEnabled(true);
    const child_a = try heap.createInit(EphRT.Node, .node, .{ .id = 10 });
    const child_b = try heap.createInit(EphRT.Node, .node, .{ .id = 11 });
    n.strong = child_a;
    child_a.strong = child_b;
    const batch_ptrs = [_]?*anyopaque{ child_a, null, child_b };
    heap.writeBarrierSlice(n, &batch_ptrs);
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 5), heap.live_cells);
    try heap.verifyHeap();

    // Disabling payload_index still keeps isManaged/verifyHeap working cleanly.
    heap.setPayloadIndexEnabled(false);
    try std.testing.expectEqual(@as(usize, 0), heap.payload_index.count());
    var v = H.Visitor{ .heap = &heap };
    try std.testing.expect(v.isManaged(n));
    try heap.verifyHeap();
}

test "randomized graph fuzzer matches ground-truth BFS reachability across all GC modes" {
    const a = std.testing.allocator;
    const FuzzRT = struct {
        pub const Kind = enum { node };
        const Node = struct {
            id: u32,
            edges: [3]?*Node = .{ null, null, null },
            weak: ?*anyopaque = null,
            pinned: bool = false,
        };

        roots: std.ArrayListUnmanaged(*Node) = .empty,
        all_live_ids: std.AutoHashMapUnmanaged(u32, void) = .empty,

        pub fn traceRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |r| v.mark(r);
        }
        pub fn trace(cell: *anyopaque, _: Kind, v: anytype) void {
            const n: *Node = @ptrCast(@alignCast(cell));
            for (n.edges) |e| v.mark(e);
            v.markWeak(&n.weak);
        }
        pub fn canRelocate(_: *@This(), cell: *anyopaque, _: Kind) bool {
            const n: *Node = @ptrCast(@alignCast(cell));
            return !n.pinned;
        }
        pub fn relocateRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |*r| r.* = @ptrCast(@alignCast(v.resolve(r.*)));
        }
        pub fn relocateCell(_: *@This(), cell: *anyopaque, _: Kind, v: anytype) void {
            const n: *Node = @ptrCast(@alignCast(cell));
            for (&n.edges) |*e| {
                if (e.*) |target| e.* = @ptrCast(@alignCast(v.resolve(target)));
            }
            if (n.weak) |w| n.weak = v.resolve(w);
        }
        pub fn verifyRelocationRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |r| std.debug.assert(!v.moved(r));
        }
        pub fn verifyRelocationCell(_: *@This(), cell: *anyopaque, _: Kind, v: anytype) void {
            const n: *Node = @ptrCast(@alignCast(cell));
            std.debug.assert(!v.moved(cell));
            for (n.edges) |e| {
                if (e) |target| std.debug.assert(!v.moved(target));
            }
            if (n.weak) |w| std.debug.assert(!v.moved(w));
        }
        pub fn finalize(self: *@This(), cell: *anyopaque, _: Kind) void {
            const n: *Node = @ptrCast(@alignCast(cell));
            const removed = self.all_live_ids.remove(n.id);
            std.debug.assert(removed);
        }
    };

    var rt = FuzzRT{};
    defer rt.roots.deinit(a);
    defer rt.all_live_ids.deinit(a);

    var heap = Heap(FuzzRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryTenuringAge(2);
    heap.setNurseryEnabled(true);
    heap.setMovingNurseryEnabled(true);

    var prng = std.Random.DefaultPrng.init(0x5eed_cafe_1234_5678);
    const rng = prng.random();
    var next_id: u32 = 1;

    var bfs_queue: std.ArrayListUnmanaged(*FuzzRT.Node) = .empty;
    defer bfs_queue.deinit(a);
    var reachable: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer reachable.deinit(a);
    var active_nodes: std.ArrayListUnmanaged(*FuzzRT.Node) = .empty;
    defer active_nodes.deinit(a);

    for (0..80) |step| {
        // Allocate a burst of new nodes.
        const burst = rng.intRangeAtMost(usize, 2, 10);
        for (0..burst) |_| {
            const id = next_id;
            next_id += 1;
            const node = try heap.createInit(FuzzRT.Node, .node, .{
                .id = id,
                .pinned = rng.intRangeLessThan(u8, 0, 5) == 0,
            });
            try rt.all_live_ids.put(a, id, {});
            if (rt.roots.items.len < 8 or rng.boolean()) {
                try rt.roots.append(a, node);
            } else if (rt.roots.items.len > 0) {
                const parent = rt.roots.items[rng.intRangeLessThan(usize, 0, rt.roots.items.len)];
                const slot = rng.intRangeLessThan(usize, 0, 3);
                parent.edges[slot] = node;
                heap.writeBarrierFromManaged(parent, node);
            }
        }

        // Gather all currently live nodes from heap to wire random edges.
        active_nodes.clearRetainingCapacity();
        heap.forEachCell(&active_nodes, struct {
            fn cb(list: *std.ArrayListUnmanaged(*FuzzRT.Node), entry: Heap(FuzzRT).CellEntry) void {
                list.append(std.testing.allocator, @ptrCast(@alignCast(entry.payload))) catch unreachable;
            }
        }.cb);

        if (active_nodes.items.len > 0) {
            for (0..16) |_| {
                const src = active_nodes.items[rng.intRangeLessThan(usize, 0, active_nodes.items.len)];
                const dst = active_nodes.items[rng.intRangeLessThan(usize, 0, active_nodes.items.len)];
                if (rng.intRangeLessThan(u8, 0, 4) == 0) {
                    src.weak = dst;
                    heap.writeBarrierWeak(src);
                } else {
                    const slot = rng.intRangeLessThan(usize, 0, 3);
                    src.edges[slot] = if (rng.intRangeLessThan(u8, 0, 3) == 0) null else dst;
                    if (src.edges[slot]) |child| heap.writeBarrierFromManaged(src, child);
                }
            }
        }

        // Randomly drop some roots.
        if (rt.roots.items.len > 3) {
            const drops = rng.intRangeAtMost(usize, 1, rt.roots.items.len / 2);
            for (0..drops) |_| {
                const idx = rng.intRangeLessThan(usize, 0, rt.roots.items.len);
                _ = rt.roots.swapRemove(idx);
            }
        }

        // Compute ground-truth reachable set BEFORE collection.
        bfs_queue.clearRetainingCapacity();
        reachable.clearRetainingCapacity();
        for (rt.roots.items) |r| {
            if (!reachable.contains(r.id)) {
                try reachable.put(a, r.id, {});
                try bfs_queue.append(a, r);
            }
        }
        var head: usize = 0;
        while (head < bfs_queue.items.len) : (head += 1) {
            const cur = bfs_queue.items[head];
            for (cur.edges) |edge_opt| {
                const child = edge_opt orelse continue;
                if (!reachable.contains(child.id)) {
                    try reachable.put(a, child.id, {});
                    try bfs_queue.append(a, child);
                }
            }
        }

        // Exercise every GC mode in rotation!
        switch (step % 5) {
            0 => heap.collectYoung(),
            1 => _ = heap.collectYoungAndCompact(),
            2 => {
                heap.collect();
                // Full GC must match ground-truth reachability EXACTLY.
                try std.testing.expectEqual(reachable.count(), heap.live_cells);
                try std.testing.expectEqual(reachable.count(), rt.all_live_ids.count());
            },
            3 => {
                _ = heap.collectAndCompact();
                try std.testing.expectEqual(reachable.count(), heap.live_cells);
                try std.testing.expectEqual(reachable.count(), rt.all_live_ids.count());
            },
            4 => {
                heap.startMarking();
                while (!heap.markStep(4)) {}
                heap.finishMarking();
                try std.testing.expectEqual(reachable.count(), heap.live_cells);
                try std.testing.expectEqual(reachable.count(), rt.all_live_ids.count());
            },
            else => unreachable,
        }

        // Every ground-truth reachable node must STILL be alive after ANY mode!
        var rit = reachable.keyIterator();
        while (rit.next()) |id_ptr| {
            try std.testing.expect(rt.all_live_ids.contains(id_ptr.*));
        }

        // Every surviving weak pointer must point to a currently live cell!
        active_nodes.clearRetainingCapacity();
        heap.forEachCell(&active_nodes, struct {
            fn cb(list: *std.ArrayListUnmanaged(*FuzzRT.Node), entry: Heap(FuzzRT).CellEntry) void {
                list.append(std.testing.allocator, @ptrCast(@alignCast(entry.payload))) catch unreachable;
            }
        }.cb);
        for (active_nodes.items) |node| {
            if (node.weak) |w| {
                const target: *FuzzRT.Node = @ptrCast(@alignCast(w));
                try std.testing.expect(rt.all_live_ids.contains(target.id));
            }
        }

        try heap.verifyHeap();
    }
}

test "SlabPool implements the full owned-storage contract across minor, full, and compaction cycles" {
    const a = std.testing.allocator;
    const SlabRT = struct {
        pub const Kind = enum { node };
        const Node = struct {
            id: u32 = 0,
            next: ?*Node = null,
            weak: ?*anyopaque = null,
        };

        pool: SlabPool,
        roots: RootStack = .{},
        finalized: std.ArrayListUnmanaged(u32) = .empty,
        conservative_words: []const usize = &.{},

        pub fn usesOwnedCellStorage(self: *@This(), total: usize) bool {
            return self.pool.usesOwnedCellStorage(total);
        }
        pub fn ownsCellAllocation(self: *@This(), allocation: *anyopaque) bool {
            return self.pool.ownsCellAllocation(allocation);
        }
        pub fn allCellsUseOwnedStorage(_: *@This()) bool {
            return true;
        }
        pub fn classifyConservativeInterior(self: *@This(), address: usize) InteriorOwnership {
            return self.pool.classifyConservativeInterior(address);
        }
        pub fn allocateCellBatch(self: *@This(), total: usize, out: []*anyopaque) usize {
            return self.pool.allocateCellBatch(total, out);
        }
        pub fn publishCellAllocation(self: *@This(), allocation: *anyopaque, total: usize) void {
            self.pool.publishCellAllocation(allocation, total);
        }
        pub fn publishCellAllocationBatch(self: *@This(), payloads: []*anyopaque, total: usize, payload_offset: usize) void {
            self.pool.publishCellAllocationBatch(payloads, total, payload_offset);
        }
        pub fn unpublishCellAllocation(self: *@This(), allocation: *anyopaque, total: usize) void {
            self.pool.unpublishCellAllocation(allocation, total);
        }
        pub fn freeCellStorageBatch(self: *@This(), total: usize, allocations: []*anyopaque) void {
            self.pool.freeCellStorageBatch(total, allocations);
        }
        pub fn ownedCellIterator(self: *@This()) SlabPool.Iterator {
            return self.pool.ownedCellIterator();
        }
        pub fn canRelocate(_: *@This(), _: *anyopaque, _: Kind) bool {
            return true;
        }
        pub fn relocateRoots(self: *@This(), v: anytype) void {
            self.roots.relocateRoots(v);
        }
        pub fn relocateCell(_: *@This(), cell: *anyopaque, _: Kind, v: anytype) void {
            const n: *Node = @ptrCast(@alignCast(cell));
            if (n.next) |next| n.next = @ptrCast(@alignCast(v.resolve(next)));
            if (n.weak) |w| n.weak = v.resolve(w);
        }
        pub fn verifyRelocationRoots(self: *@This(), v: anytype) void {
            self.roots.verifyRelocationRoots(v);
        }
        pub fn verifyRelocationCell(_: *@This(), cell: *anyopaque, _: Kind, v: anytype) void {
            const n: *Node = @ptrCast(@alignCast(cell));
            std.debug.assert(!v.moved(cell));
            if (n.next) |next| std.debug.assert(!v.moved(next));
            if (n.weak) |w| std.debug.assert(!v.moved(w));
        }
        pub fn reserveRelocationCell(self: *@This(), total: usize) ?*anyopaque {
            return self.pool.reserveRelocationCell(total);
        }
        pub fn releaseRelocationReservation(self: *@This(), allocation: *anyopaque, total: usize) void {
            self.pool.releaseRelocationReservation(allocation, total);
        }
        pub fn commitRelocationCell(self: *@This(), old: *anyopaque, new: *anyopaque, total: usize) void {
            self.pool.commitRelocationCell(old, new, total);
        }
        pub fn traceRoots(self: *@This(), v: anytype) void {
            self.roots.traceRoots(v);
            v.markConservativeWords(self.conservative_words.ptr, self.conservative_words.len);
        }
        pub fn trace(cell: *anyopaque, _: Kind, v: anytype) void {
            const n: *Node = @ptrCast(@alignCast(cell));
            v.mark(n.next);
            v.markWeak(&n.weak);
        }
        pub fn finalize(self: *@This(), cell: *anyopaque, _: Kind) void {
            const n: *Node = @ptrCast(@alignCast(cell));
            self.finalized.append(std.testing.allocator, n.id) catch {};
        }
    };

    var rt = SlabRT{ .pool = SlabPool.init(a) };
    defer rt.pool.deinit();
    defer rt.finalized.deinit(a);

    var heap = Heap(SlabRT).init(rt.pool.allocator(), &rt);
    heap.setAuxAllocator(a);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    // Push a stack-rooted handle and link a child + weak garbage.
    const root_node = try heap.createInit(SlabRT.Node, .node, .{ .id = 1 });
    var h_root_storage = RootNode{};
    var h_root = rt.roots.push(SlabRT.Node, &h_root_storage, root_node);
    defer h_root.pop();

    const child = try heap.createInit(SlabRT.Node, .node, .{ .id = 2 });
    const dead = try heap.createInit(SlabRT.Node, .node, .{ .id = 3 });
    const interior_kept = try heap.createInit(SlabRT.Node, .node, .{ .id = 4 });
    root_node.next = child;
    root_node.weak = dead;

    // Wild pointer safety + conservative interior classification.
    var visitor = Heap(SlabRT).Visitor{ .heap = &heap };
    try std.testing.expect(visitor.isManaged(root_node));
    try std.testing.expect(!visitor.isManaged(@ptrFromInt(test_wild_addr)));
    const interior_words = [_]usize{ @intFromPtr(interior_kept) + @offsetOf(SlabRT.Node, "id"), 0xdeadbeef };
    rt.conservative_words = &interior_words;

    // Minor GC reclaims `dead`, clears weak edge, promotes survivors.
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 3), heap.live_cells);
    try std.testing.expectEqual(@as(?*anyopaque, null), h_root.get().?.weak);
    try std.testing.expectEqualSlices(u32, &.{3}, rt.finalized.items);
    try heap.verifyHeap();

    // Batch allocation spanning >1 chunk then sweeping reclaims extra chunks.
    var batch: [64]*SlabRT.Node = undefined;
    for (0..32) |_| {
        const n = try heap.createBatch(SlabRT.Node, .node, &batch);
        for (batch[0..n], 0..) |item, i| item.* = .{ .id = @intCast(100 + i) };
    }
    try std.testing.expect(rt.pool.activeChunkCount() >= 2);
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 1), rt.pool.activeChunkCount());
    try std.testing.expectEqual(@as(usize, 3), heap.live_cells);

    // Full compaction updates RootStack handle in-place via SlabPool relocation hooks!
    rt.conservative_words = &.{};
    const before_addr = h_root.get().?;
    const compacted = heap.collectAndCompact();
    try std.testing.expectEqual(Heap(SlabRT).CompactionStatus.compacted, compacted.status);
    try std.testing.expectEqual(@as(usize, 2), compacted.moved_cells);
    try std.testing.expect(h_root.get().? != before_addr);
    try std.testing.expectEqual(@as(u32, 1), h_root.get().?.id);
    try std.testing.expectEqual(@as(u32, 2), h_root.get().?.next.?.id);
    try std.testing.expectEqual(@as(usize, 1), heap.accounting().full_compactions);
    try std.testing.expectEqual(@as(usize, 2), heap.accounting().total_compacted_cells);
    try heap.verifyHeap();
}

test "isLeafKind skips tracing and relocation rewrites on leaf cells" {
    const a = std.testing.allocator;
    const LeafRT = struct {
        pub const Kind = enum { container, leaf };
        const Container = struct { slots: [2]?*anyopaque = .{ null, null } };
        const Leaf = struct { tag: u64 = 0 };

        roots: std.ArrayListUnmanaged(*anyopaque) = .empty,
        leaf_trace_calls: usize = 0,
        leaf_relocate_calls: usize = 0,
        leaf_verify_calls: usize = 0,
        finalized_leaves: usize = 0,

        pub fn isLeafKind(kind: Kind) bool {
            return kind == .leaf;
        }
        pub fn hasWeakWork(_: *@This()) bool {
            return false;
        }
        pub fn traceRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |r| v.markNonNull(r);
        }
        pub fn trace(cell: *anyopaque, kind: Kind, v: anytype) void {
            switch (kind) {
                .container => {
                    const c: *Container = @ptrCast(@alignCast(cell));
                    v.markSlice(&c.slots);
                },
                .leaf => {
                    v.heap.ctx.leaf_trace_calls += 1;
                },
            }
        }
        pub fn canRelocate(_: *@This(), _: *anyopaque, _: Kind) bool {
            return true;
        }
        pub fn relocateRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |*r| r.* = v.resolve(r.*);
        }
        pub fn relocateCell(self: *@This(), cell: *anyopaque, kind: Kind, v: anytype) void {
            switch (kind) {
                .container => {
                    const c: *Container = @ptrCast(@alignCast(cell));
                    for (&c.slots) |*s| if (s.*) |p| {
                        s.* = v.resolve(p);
                    };
                },
                .leaf => self.leaf_relocate_calls += 1,
            }
        }
        pub fn verifyRelocationRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |r| std.debug.assert(!v.moved(r));
        }
        pub fn verifyRelocationCell(self: *@This(), cell: *anyopaque, kind: Kind, v: anytype) void {
            switch (kind) {
                .container => {
                    const c: *Container = @ptrCast(@alignCast(cell));
                    for (c.slots) |s| if (s) |p| std.debug.assert(!v.moved(p));
                },
                .leaf => self.leaf_verify_calls += 1,
            }
        }
        pub fn finalize(self: *@This(), _: *anyopaque, kind: Kind) void {
            if (kind == .leaf) self.finalized_leaves += 1;
        }
    };

    var rt = LeafRT{};
    defer rt.roots.deinit(a);

    var heap = Heap(LeafRT).init(a, &rt);
    defer heap.deinit();

    const box = try heap.createInit(LeafRT.Container, .container, .{});
    const live_leaf = try heap.createInit(LeafRT.Leaf, .leaf, .{ .tag = 42 });
    _ = try heap.createInit(LeafRT.Leaf, .leaf, .{ .tag = 99 }); // garbage leaf
    box.slots[0] = live_leaf;
    try rt.roots.append(a, box);

    const compacted = heap.collectAndCompact();
    try std.testing.expectEqual(Heap(LeafRT).CompactionStatus.compacted, compacted.status);
    try std.testing.expectEqual(@as(usize, 0), rt.leaf_trace_calls);
    try std.testing.expectEqual(@as(usize, 0), rt.leaf_relocate_calls);
    try std.testing.expectEqual(@as(usize, 0), rt.leaf_verify_calls);
    try std.testing.expectEqual(@as(usize, 1), rt.finalized_leaves);
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    const moved_box: *LeafRT.Container = @ptrCast(@alignCast(rt.roots.items[0]));
    const moved_leaf: *LeafRT.Leaf = @ptrCast(@alignCast(moved_box.slots[0].?));
    try std.testing.expectEqual(@as(u64, 42), moved_leaf.tag);
    try heap.verifyHeap();
}

test "opt-in mark-stack overflow recovery reclaims garbage with zero scratch memory" {
    const a = std.testing.allocator;
    var eph_rt = EphRT{ .has_weak_work = false };
    defer eph_rt.roots.deinit(a);
    defer eph_rt.finalized.deinit(a);
    var zero_aux = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var eph_heap = Heap(EphRT).init(a, &eph_rt);
    eph_heap.setAuxAllocator(zero_aux.allocator());
    eph_heap.setMarkOverflowRecoveryEnabled(true);
    defer eph_heap.deinit();

    var eprev: ?*EphRT.Node = null;
    for (0..20) |i| {
        const n = try eph_heap.createInit(EphRT.Node, .node, .{ .id = @intCast(i + 1), .strong = eprev });
        eprev = n;
    }
    try eph_rt.roots.append(a, eprev.?);
    for (0..10) |i| {
        _ = try eph_heap.createInit(EphRT.Node, .node, .{ .id = @intCast(100 + i) });
    }

    eph_heap.collect();
    try std.testing.expect(zero_aux.has_induced_failure);
    try std.testing.expect(!eph_heap.markWorkPublicationFailed());
    try std.testing.expectEqual(@as(usize, 20), eph_heap.live_cells);
    try std.testing.expectEqual(@as(usize, 10), eph_rt.finalized.items.len);
    try eph_heap.verifyHeap();
}

test "incremental sweep reclaims in bounded steps while mutators allocate fresh cells" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const survivor = try heap.createInit(TestRT.Node, .node, .{ .id = 1 });
    try rt.roots.append(a, survivor);
    for (0..12) |i| {
        _ = try heap.createInit(TestRT.Node, .node, .{ .id = @intCast(10 + i) });
    }

    heap.startMarking();
    while (!heap.markStep(2)) {}
    heap.finishMarkingIncrementalSweep();
    try std.testing.expect(heap.isSweeping());
    try std.testing.expectEqual(@as(usize, 0), rt.after_sweep_calls);

    // Allocate fresh young cells mid-sweep and advance sweep in small steps.
    var steps: usize = 0;
    var born_mid_sweep: ?*TestRT.Node = null;
    while (!heap.sweepStep(3)) : (steps += 1) {
        if (steps == 1) {
            born_mid_sweep = try heap.createInit(TestRT.Node, .node, .{ .id = 99 });
            try rt.roots.append(a, born_mid_sweep.?);
        }
    }
    try std.testing.expect(steps >= 2);
    try std.testing.expect(!heap.isSweeping());
    try std.testing.expectEqual(@as(usize, 1), rt.after_sweep_calls);
    try std.testing.expectEqual(@as(usize, 12), rt.finalized.items.len);
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try std.testing.expectEqual(@as(usize, 1), heap.young_cells);
    try heap.verifyHeap();
}

test "parallel STW marking fans out across worker threads with exact reachability" {
    if (builtin.single_threaded) return error.SkipZigTest;

    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(std.heap.page_allocator);
    heap.setMarkThreads(4);
    defer heap.deinit();

    // Build 16 independent chains of 100 nodes (= 1600 live) + 400 garbage nodes.
    const chains = 16;
    const depth = 100;
    const garbage = 400;
    var first_dead: ?*TestRT.Node = null;
    for (0..garbage) |i| {
        const g = try heap.createInit(TestRT.Node, .node, .{ .id = @intCast(10_000 + i) });
        if (i == 0) first_dead = g;
    }
    for (0..chains) |c| {
        var prev: ?*TestRT.Node = null;
        for (0..depth) |d| {
            const n = try heap.createInit(TestRT.Node, .node, .{
                .id = @intCast(c * 1000 + d),
                .strong = prev,
                .weak = if (d == 0) first_dead else null,
            });
            prev = n;
        }
        try rt.roots.append(a, prev.?);
    }

    heap.collect();
    try std.testing.expectEqual(@as(usize, chains * depth), heap.live_cells);
    try std.testing.expectEqual(@as(usize, garbage), rt.finalized.items.len);
    // Every weak edge pointing at `first_dead` was cleared.
    for (rt.roots.items) |head| {
        var cur: ?*TestRT.Node = head;
        while (cur) |n| : (cur = n.strong) {
            try std.testing.expectEqual(@as(?*anyopaque, null), n.weak);
        }
    }
    try heap.verifyHeap();
}

test "PhaseTracker, findRetainingPath, memoryOverhead, setNurseryMaxBytes, and lifetime telemetry" {
    const a = std.testing.allocator;
    const Clock = struct {
        var tick: u64 = 1_000;
        fn now() u64 {
            tick += 250;
            return tick;
        }
    };
    const DiagRT = struct {
        pub const Kind = enum { node };
        const Node = struct {
            id: u32,
            a: ?*Node = null,
            b: ?*Node = null,
        };

        roots: std.ArrayListUnmanaged(*Node) = .empty,
        tracker: PhaseTracker = PhaseTracker.init(Clock.now),

        pub fn hasWeakWork(_: *@This()) bool {
            return false;
        }
        pub fn collectionPhaseBoundary(self: *@This(), boundary: CollectionPhaseBoundary) void {
            self.tracker.record(boundary);
        }
        pub fn traceRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |r| v.mark(r);
        }
        pub fn trace(cell: *anyopaque, _: Kind, v: anytype) void {
            const n: *Node = @ptrCast(@alignCast(cell));
            v.mark(n.a);
            v.mark(n.b);
        }
        pub fn finalize(_: *@This(), _: *anyopaque, _: Kind) void {}
    };

    var rt = DiagRT{};
    defer rt.roots.deinit(a);
    var heap = Heap(DiagRT).init(a, &rt);
    defer heap.deinit();

    // Graph: root -> mid1 -> mid2 -> target, AND shortcut root -> target2, root -> short -> target
    const target = try heap.createInit(DiagRT.Node, .node, .{ .id = 5 });
    const mid2 = try heap.createInit(DiagRT.Node, .node, .{ .id = 4, .a = target });
    const mid1 = try heap.createInit(DiagRT.Node, .node, .{ .id = 3, .a = mid2 });
    const short = try heap.createInit(DiagRT.Node, .node, .{ .id = 2, .a = target });
    const root = try heap.createInit(DiagRT.Node, .node, .{ .id = 1, .a = mid1, .b = short });
    const orphan = try heap.createInit(DiagRT.Node, .node, .{ .id = 99 });
    try rt.roots.append(a, root);

    // Shortest path must be [root(1), short(2), target(5)] (length 3, not 4!).
    const path = (try heap.findRetainingPath(a, target)).?;
    defer a.free(path);
    try std.testing.expectEqual(@as(usize, 3), path.len);
    try std.testing.expectEqual(@as(*anyopaque, root), path[0].payload);
    try std.testing.expectEqual(@as(*anyopaque, short), path[1].payload);
    try std.testing.expectEqual(@as(*anyopaque, target), path[2].payload);
    try std.testing.expectEqual(@as(?[]Heap(DiagRT).CellEntry, null), try heap.findRetainingPath(a, orphan));

    // memoryOverhead + setNurseryMaxBytes + PhaseTracker + lifetime accounting.
    heap.setNurseryMinimumBytes(64 * 1024);
    heap.setNurseryMaxBytes(256 * 1024);
    try std.testing.expect(heap.nextNurseryThreshold(1024 * 1024, 512 * 1024) <= 256 * 1024);

    const overhead = heap.memoryOverhead();
    try std.testing.expectEqual(@as(usize, 6 * Heap(DiagRT).cell_header_size), overhead.header_bytes);
    try std.testing.expect(overhead.total_bytes >= overhead.header_bytes);

    heap.collect();
    const stats = heap.accounting();
    try std.testing.expectEqual(@as(usize, 6), stats.total_allocated_cells);
    try std.testing.expectEqual(@as(usize, 1), stats.total_reclaimed_cells);
    try std.testing.expectEqual(@as(usize, 6), stats.peak_live_cells);
    try std.testing.expectEqual(@as(usize, 5), stats.live_cells);

    const prof = rt.tracker.snapshot();
    try std.testing.expectEqual(@as(usize, 1), prof.full_count);
    try std.testing.expect(prof.full_prepare_ns > 0);
    try std.testing.expect(prof.full_trace_ns > 0);
    try std.testing.expect(prof.full_sweep_ns > 0);
    try std.testing.expect(prof.max_pause_ns > 0);
    try heap.verifyHeap();
}

test "remembered_targets retires promoting targets on first minor and old weak owners retire cards" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryTenuringAge(1);
    heap.setNurseryEnabled(true);

    // Child-only barrier on a young cell with tenuring_age=1: after the first
    // minor GC promotes it, remembered_targets must ALREADY be empty!
    const child = try heap.createInit(TestRT.Node, .node, .{ .id = 1 });
    heap.writeBarrier(child);
    try std.testing.expectEqual(@as(usize, 1), heap.remembered_targets.items.len);
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 0), heap.remembered_targets.items.len);
    try heap.verifyHeap();

    // Non-owned binding with tenuring_age=3: an old cell with a weak pointer
    // to another OLD cell must retire its owner card immediately!
    heap.setNurseryTenuringAge(3);
    const old_a = try heap.createInit(TestRT.Node, .node, .{ .id = 2 });
    const old_b = try heap.createInit(TestRT.Node, .node, .{ .id = 3 });
    try rt.roots.appendSlice(a, &.{ old_a, old_b });
    heap.collect(); // both are now old
    old_a.weak = old_b;
    heap.writeBarrierWeak(old_a);
    try std.testing.expectEqual(@as(usize, 1), heap.remembered_owners.items.len);
    _ = try heap.createInit(TestRT.Node, .node, .{ .id = 4 }); // trigger minor work
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 0), heap.remembered_owners.items.len);
    try heap.verifyHeap();
}

test "incremental sweep cards unswept young survivors receiving fresh young children and needsFinalize skips plain kinds" {
    const a = std.testing.allocator;
    const FinRT = struct {
        pub const Kind = enum { container, plain };
        const Box = struct {
            child: ?*anyopaque = null,
            id: u32 = 0,
        };
        roots: std.ArrayListUnmanaged(*anyopaque) = .empty,
        finalized_containers: usize = 0,
        finalized_plain: usize = 0,

        pub fn hasWeakWork(_: *@This()) bool {
            return false;
        }
        pub fn isLeafKind(kind: Kind) bool {
            return kind == .plain;
        }
        pub fn needsFinalize(kind: Kind) bool {
            return kind == .container;
        }
        pub fn traceRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |r| v.markNonNull(r);
        }
        pub fn trace(cell: *anyopaque, kind: Kind, v: anytype) void {
            if (kind == .container) {
                const b: *Box = @ptrCast(@alignCast(cell));
                v.mark(b.child);
            }
        }
        pub fn finalize(self: *@This(), _: *anyopaque, kind: Kind) void {
            switch (kind) {
                .container => self.finalized_containers += 1,
                .plain => self.finalized_plain += 1,
            }
        }
    };

    var rt = FinRT{};
    defer rt.roots.deinit(a);
    var heap = Heap(FinRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    // Live young parent + several dead young cells ahead of it in `all` so
    // `parent` stays unswept (still carrying `header_young | header_marked`)
    // after the first `sweepStep(1)`.
    const parent = try heap.createInit(FinRT.Box, .container, .{ .id = 1 });
    try rt.roots.append(a, parent);
    for (0..4) |i| {
        _ = try heap.createInit(FinRT.Box, .plain, .{ .id = @intCast(10 + i) });
    }
    _ = try heap.createInit(FinRT.Box, .container, .{ .id = 99 });

    heap.startMarking();
    while (!heap.markStep(2)) {}
    heap.finishMarkingIncrementalSweep();
    try std.testing.expect(heap.isSweeping());

    // Step only 1 dead cell so `parent` is still unswept in `sweep_cursor`.
    try std.testing.expect(!heap.sweepStep(1));
    // Allocate a fresh young child mid-sweep and store it into unswept `parent`.
    const fresh = try heap.createInit(FinRT.Box, .plain, .{ .id = 77 });
    parent.child = fresh;
    heap.writeBarrierFromManaged(parent, fresh);

    // Exercise writeBarrierSliceManaged on an already-carded owner (O(1) short-circuit).
    var slice = [_]?*anyopaque{fresh};
    heap.writeBarrierSliceManaged(parent, &slice);

    heap.finishSweeping();
    try std.testing.expectEqual(@as(usize, 1), rt.finalized_containers);
    try std.testing.expectEqual(@as(usize, 0), rt.finalized_plain);
    try std.testing.expectEqual(@as(?Heap(FinRT).GenerationalEdgeViolation, null), heap.verifyGenerationalEdges());

    // Trigger a minor GC: `fresh` MUST survive because `parent` was carded mid-sweep!
    _ = try heap.createInit(FinRT.Box, .plain, .{ .id = 88 });
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    const survived: *FinRT.Box = @ptrCast(@alignCast(parent.child.?));
    try std.testing.expectEqual(@as(u32, 77), survived.id);
    try heap.verifyHeap();
}

test "moving nursery O(young + remembered) rewrite updates retired owners without scanning untouched old cells" {
    const a = std.testing.allocator;
    const MoveRT = struct {
        pub const Kind = enum { node };
        const Node = struct {
            child: ?*Node = null,
            id: u32 = 0,
        };
        roots: std.ArrayListUnmanaged(*Node) = .empty,
        relocate_cell_calls: usize = 0,

        pub fn hasWeakWork(_: *@This()) bool {
            return false;
        }
        pub fn traceRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |r| v.markNonNull(r);
        }
        pub fn trace(cell: *anyopaque, _: Kind, v: anytype) void {
            const n: *Node = @ptrCast(@alignCast(cell));
            v.mark(n.child);
        }
        pub fn canRelocate(_: *@This(), _: *anyopaque, _: Kind) bool {
            return true;
        }
        pub fn relocateRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |*r| r.* = v.resolveTyped(Node, r.*);
        }
        pub fn relocateCell(self: *@This(), cell: *anyopaque, _: Kind, v: anytype) void {
            self.relocate_cell_calls += 1;
            const n: *Node = @ptrCast(@alignCast(cell));
            v.resolveSlot(Node, &n.child);
        }
        pub fn verifyRelocationRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |r| std.debug.assert(!v.moved(r));
        }
        pub fn verifyRelocationCell(_: *@This(), cell: *anyopaque, _: Kind, v: anytype) void {
            const n: *Node = @ptrCast(@alignCast(cell));
            if (n.child) |c| std.debug.assert(!v.moved(c));
        }
        pub fn finalize(_: *@This(), _: *anyopaque, _: Kind) void {}
    };

    var rt = MoveRT{};
    defer rt.roots.deinit(a);
    var heap = Heap(MoveRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);
    heap.setNurseryTenuringAge(1);
    heap.setMovingNurseryEnabled(true);

    // Create 200 untouched old cells + 1 old owner cell.
    for (0..200) |i| {
        const old = try heap.createInit(MoveRT.Node, .node, .{ .id = @intCast(i + 1) });
        try rt.roots.append(a, old);
    }
    const old_owner = try heap.createInit(MoveRT.Node, .node, .{ .id = 500 });
    try rt.roots.append(a, old_owner);
    heap.collect(); // All 201 cells are now old.

    // Allocate 1 live young child pointed to ONLY by `old_owner`, plus 5 dead young cells.
    const young_child = try heap.createInit(MoveRT.Node, .node, .{ .id = 999 });
    const old_child_addr = @intFromPtr(young_child);
    old_owner.child = young_child;
    heap.writeBarrierFromManaged(old_owner, young_child);
    for (0..5) |i| _ = try heap.createInit(MoveRT.Node, .node, .{ .id = @intCast(1000 + i) });

    // `tenuring_age = 1` means `young_child` promotes AND relocates in this cycle,
    // so `old_owner`'s card retires — yet `old_owner` MUST still be rewritten, while
    // the 200 untouched old cells MUST NOT be visited by `relocateCell`!
    rt.relocate_cell_calls = 0;
    const res = heap.collectYoungAndCompact();
    try std.testing.expectEqual(Heap(MoveRT).CompactionStatus.compacted, res.status);
    try std.testing.expectEqual(@as(usize, 1), res.moved_cells);
    try std.testing.expectEqual(@as(usize, 2), rt.relocate_cell_calls); // only young_child + retired old_owner!
    try std.testing.expect(old_owner.child != null);
    try std.testing.expect(@intFromPtr(old_owner.child.?) != old_child_addr);
    try std.testing.expectEqual(@as(u32, 999), old_owner.child.?.id);
    try std.testing.expectEqual(@as(usize, 0), heap.remembered_owners.items.len);
    try heap.verifyHeap();
}

test "SlabPool handles >1KiB large cells, full-chunk transitions, reciprocal lookup, stats, and trimIdleChunks" {
    const a = std.testing.allocator;
    const BigSlabRT = struct {
        pub const Kind = enum { small, big };
        const Small = struct { next: ?*anyopaque = null, id: u32 = 0 };
        const Big = struct { tag: u64 = 0 };

        pool: SlabPool,
        roots: std.ArrayListUnmanaged(*anyopaque) = .empty,

        pub fn hasWeakWork(_: *@This()) bool {
            return false;
        }
        pub fn usesOwnedCellStorage(self: *@This(), total: usize) bool {
            return self.pool.usesOwnedCellStorage(total);
        }
        pub fn allCellsUseOwnedStorage(self: *@This()) bool {
            return self.pool.allCellsUseOwnedStorage();
        }
        pub fn ownsCellAllocation(self: *@This(), alloc: *anyopaque) bool {
            return self.pool.ownsCellAllocation(alloc);
        }
        pub fn classifyConservativeInterior(self: *@This(), addr: usize) InteriorOwnership {
            return self.pool.classifyConservativeInterior(addr);
        }
        pub fn ownedCellIterator(self: *@This()) SlabPool.Iterator {
            return self.pool.ownedCellIterator();
        }
        pub fn allocateCellBatch(self: *@This(), total: usize, out: []*anyopaque) usize {
            return self.pool.allocateCellBatch(total, out);
        }
        pub fn publishCellAllocation(self: *@This(), alloc: *anyopaque, total: usize) void {
            self.pool.publishCellAllocation(alloc, total);
        }
        pub fn publishCellAllocationBatch(self: *@This(), payloads: []*anyopaque, total: usize, off: usize) void {
            self.pool.publishCellAllocationBatch(payloads, total, off);
        }
        pub fn unpublishCellAllocation(self: *@This(), alloc: *anyopaque, total: usize) void {
            self.pool.unpublishCellAllocation(alloc, total);
        }
        pub fn freeCellStorageBatch(self: *@This(), total: usize, allocs: []*anyopaque) void {
            self.pool.freeCellStorageBatch(total, allocs);
        }
        pub fn reserveRelocationCell(self: *@This(), total: usize) ?*anyopaque {
            return self.pool.reserveRelocationCell(total);
        }
        pub fn releaseRelocationReservation(self: *@This(), alloc: *anyopaque, total: usize) void {
            self.pool.releaseRelocationReservation(alloc, total);
        }
        pub fn commitRelocationCell(self: *@This(), old: *anyopaque, new: *anyopaque, total: usize) void {
            self.pool.commitRelocationCell(old, new, total);
        }
        pub fn canRelocate(_: *@This(), _: *anyopaque, _: Kind) bool {
            return true;
        }
        pub fn relocateRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |*r| r.* = v.resolve(r.*);
        }
        pub fn relocateCell(_: *@This(), cell: *anyopaque, kind: Kind, v: anytype) void {
            if (kind == .small) {
                const s: *Small = @ptrCast(@alignCast(cell));
                if (s.next) |n| s.next = v.resolve(n);
            }
        }
        pub fn traceRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |r| v.markNonNull(r);
        }
        pub fn trace(cell: *anyopaque, kind: Kind, v: anytype) void {
            if (kind == .small) {
                const s: *Small = @ptrCast(@alignCast(cell));
                v.mark(s.next);
            }
        }
        pub fn finalize(_: *@This(), _: *anyopaque, _: Kind) void {}
    };

    var rt = BigSlabRT{ .pool = SlabPool.init(a) };
    defer rt.roots.deinit(a);
    defer rt.pool.deinit();

    var heap = Heap(BigSlabRT).init(rt.pool.allocator(), &rt);
    defer heap.deinit();

    // Non-power-of-two size class (48 B total = 32 B header + 16 B Small):
    // 65536 / 48 = 1365 slots per chunk. Allocate 1500 so chunk 0 becomes FULL!
    var batch: [64]*BigSlabRT.Small = undefined;
    var count: usize = 0;
    var keeper: ?*BigSlabRT.Small = null;
    while (count < 1500) {
        const want = @min(batch.len, 1500 - count);
        const got = try heap.createBatch(BigSlabRT.Small, .small, batch[0..want]);
        for (batch[0..got], 0..) |item, i| {
            item.* = .{ .id = @intCast(count + i) };
            if (count + i == 0) keeper = item;
        }
        count += got;
    }

    // Also allocate a > 1 KiB large cell via `createExtra` and verify full ownership!
    const big = try heap.createExtra(BigSlabRT.Big, 2048, .big);
    big.* = .{ .tag = 0xdeadbeef };
    keeper.?.next = big;
    try rt.roots.append(a, keeper.?);

    const mid_stats = rt.pool.stats();
    try std.testing.expect(mid_stats.full_chunks >= 1);
    try std.testing.expectEqual(@as(usize, 1), mid_stats.large_allocations);
    try std.testing.expect(rt.pool.ownsCellAllocation(Heap(BigSlabRT).headerOf(big)));
    // Interior address inside the >1KiB large payload must classify cleanly.
    const interior_class = rt.pool.classifyConservativeInterior(@intFromPtr(big) + 512);
    try std.testing.expectEqual(InteriorOwnership{ .allocation = Heap(BigSlabRT).headerOf(big) }, interior_class);

    // Compact both the small cell (48 B class) and the >1 KiB large cell!
    const compacted = heap.collectAndCompact();
    try std.testing.expectEqual(Heap(BigSlabRT).CompactionStatus.compacted, compacted.status);
    try std.testing.expectEqual(@as(usize, 2), compacted.moved_cells);
    const moved_small: *BigSlabRT.Small = @ptrCast(@alignCast(rt.roots.items[0]));
    const moved_big: *BigSlabRT.Big = @ptrCast(@alignCast(moved_small.next.?));
    try std.testing.expectEqual(@as(u64, 0xdeadbeef), moved_big.tag);
    try heap.verifyHeap();

    // Free everything and verify `trimIdleChunks` reclaims even the last warm chunk.
    rt.roots.clearRetainingCapacity();
    heap.collect();
    try std.testing.expectEqual(@as(usize, 0), rt.pool.stats().large_allocations);
    _ = rt.pool.trimIdleChunks();
    try std.testing.expectEqual(@as(usize, 0), rt.pool.activeChunkCount());
}

test "GlobalRoots, RootArray, and PhaseTracker percentiles work across compaction and cycles" {
    const a = std.testing.allocator;
    const Clock = struct {
        var now_val: u64 = 100;
        var step: u64 = 10;
        fn now() u64 {
            now_val += step;
            return now_val;
        }
    };
    const GRT = struct {
        pub const Kind = enum { node };
        const Node = struct { id: u32 };

        stack: RootStack = .{},
        globals: GlobalRoots = .{},
        tracker: PhaseTracker = PhaseTracker.init(Clock.now),

        pub fn hasWeakWork(_: *@This()) bool {
            return false;
        }
        pub fn collectionPhaseBoundary(self: *@This(), boundary: CollectionPhaseBoundary) void {
            self.tracker.record(boundary);
        }
        pub fn traceRoots(self: *@This(), v: anytype) void {
            self.stack.traceRoots(v);
            self.globals.traceRoots(v);
        }
        pub fn trace(_: *anyopaque, _: Kind, _: anytype) void {}
        pub fn canRelocate(_: *@This(), _: *anyopaque, _: Kind) bool {
            return true;
        }
        pub fn relocateRoots(self: *@This(), v: anytype) void {
            self.stack.relocateRoots(v);
            self.globals.relocateRoots(v);
        }
        pub fn relocateCell(_: *@This(), _: *anyopaque, _: Kind, _: anytype) void {}
        pub fn verifyRelocationRoots(self: *@This(), v: anytype) void {
            self.stack.verifyRelocationRoots(v);
            self.globals.verifyRelocationRoots(v);
        }
        pub fn verifyRelocationCell(_: *@This(), _: *anyopaque, _: Kind, _: anytype) void {}
        pub fn finalize(_: *@This(), _: *anyopaque, _: Kind) void {}
    };

    var rt = GRT{};
    defer rt.globals.deinit(a);
    var heap = Heap(GRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const n1 = try heap.createInit(GRT.Node, .node, .{ .id = 1 });
    const n2 = try heap.createInit(GRT.Node, .node, .{ .id = 2 });
    const n3 = try heap.createInit(GRT.Node, .node, .{ .id = 3 });

    // Out-of-order GlobalRoots + RootArray(2) batch on RootStack.
    const g1 = try rt.globals.add(a, GRT.Node, n1);
    const g2 = try rt.globals.add(a, GRT.Node, n2);
    var arr = RootArray(2){};
    arr.set(GRT.Node, 0, n3);
    rt.stack.pushArray(2, &arr);
    defer arr.pop();

    // Remove g1 out-of-order, verify g2 stays valid, then compact.
    rt.globals.remove(GRT.Node, g1);
    try std.testing.expectEqual(@as(usize, 1), rt.globals.count());

    Clock.step = 20;
    const compacted = heap.collectAndCompact();
    try std.testing.expectEqual(Heap(GRT).CompactionStatus.compacted, compacted.status);
    try std.testing.expectEqual(@as(usize, 2), compacted.moved_cells);
    try std.testing.expectEqual(@as(u32, 2), rt.globals.get(GRT.Node, g2).?.id);
    try std.testing.expectEqual(@as(u32, 3), arr.get(GRT.Node, 0).?.id);

    // Run a minor cycle with larger tick step and verify split maxima + percentiles.
    Clock.step = 100;
    _ = try heap.createInit(GRT.Node, .node, .{ .id = 4 });
    heap.collectYoung();
    const prof = rt.tracker.snapshot();
    try std.testing.expect(prof.max_full_pause_ns > 0);
    try std.testing.expect(prof.max_minor_pause_ns > prof.max_full_pause_ns);
    try std.testing.expect(rt.tracker.percentilePauseNs(50) <= rt.tracker.percentilePauseNs(99));
    try std.testing.expectEqual(prof.max_minor_pause_ns, rt.tracker.percentilePauseNs(99));

    // Reusing freed GlobalRoots slot bumps generation and keeps count accurate.
    const g3 = try rt.globals.add(a, GRT.Node, arr.get(GRT.Node, 0));
    try std.testing.expectEqual(g1.index, g3.index);
    try std.testing.expect(g3.generation != g1.generation);
    rt.globals.remove(GRT.Node, g2);
    rt.globals.remove(GRT.Node, g3);
}

test "verifyGenerationalEdges catches missing write barrier and findRetainingPathDetailed reports labels and ephemerons" {
    const a = std.testing.allocator;
    const LabelRT = struct {
        pub const Kind = enum { obj, wmap };
        const Obj = struct {
            cache: ?*Obj = null,
            items: [2]?*Obj = .{ null, null },
            id: u32 = 0,
        };
        const WMap = struct {
            key: ?*Obj = null,
            val: ?*Obj = null,
        };

        roots: std.ArrayListUnmanaged(*anyopaque) = .empty,

        pub fn isWeakContainer(kind: Kind) bool {
            return kind == .wmap;
        }
        pub fn traceRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |r| v.markVariable("global", r);
        }
        pub fn trace(cell: *anyopaque, kind: Kind, v: anytype) void {
            if (kind == .obj) {
                const o: *Obj = @ptrCast(@alignCast(cell));
                v.markProperty("cache", o.cache);
                for (o.items, 0..) |item, i| v.markIndex(i, item);
            }
        }
        pub fn traceEphemeron(_: *@This(), cell: *anyopaque, kind: Kind, v: anytype) void {
            if (kind == .wmap) {
                const m: *WMap = @ptrCast(@alignCast(cell));
                if (m.key != null and v.isMarked(m.key)) v.mark(m.val);
            }
        }
        pub fn finalize(_: *@This(), _: *anyopaque, _: Kind) void {}
    };

    var rt = LabelRT{};
    defer rt.roots.deinit(a);
    var heap = Heap(LabelRT).init(a, &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);

    const root = try heap.createInit(LabelRT.Obj, .obj, .{ .id = 1 });
    const mid = try heap.createInit(LabelRT.Obj, .obj, .{ .id = 2 });
    const wmap = try heap.createInit(LabelRT.WMap, .wmap, .{});
    root.cache = mid;
    try rt.roots.appendSlice(a, &.{ root, wmap });
    heap.collect(); // root, mid, wmap are now old.

    // Intentionally store a young object into old `mid.items[1]` WITHOUT a write barrier!
    const young_leaf = try heap.createInit(LabelRT.Obj, .obj, .{ .id = 3 });
    mid.items[1] = young_leaf;
    const violation = heap.verifyGenerationalEdges();
    try std.testing.expect(violation != null);
    try std.testing.expectEqual(@as(*anyopaque, mid), violation.?.owner.payload);
    try std.testing.expectEqual(@as(*anyopaque, young_leaf), violation.?.child.payload);

    // Now fire the barrier: verifyGenerationalEdges must be clean!
    heap.writeBarrierFromManaged(mid, young_leaf);
    try std.testing.expectEqual(@as(?Heap(LabelRT).GenerationalEdgeViolation, null), heap.verifyGenerationalEdges());

    // Detailed retaining path to `young_leaf`: variable("global") -> property("cache") -> index(1).
    const path = (try heap.findRetainingPathDetailed(a, young_leaf)).?;
    defer a.free(path);
    try std.testing.expectEqual(@as(usize, 3), path.len);
    try std.testing.expectEqual(Heap(LabelRT).RetainingEdgeKind.variable, path[0].edge_kind);
    try std.testing.expectEqualStrings("global", path[0].edge_name);
    try std.testing.expectEqual(Heap(LabelRT).RetainingEdgeKind.property, path[1].edge_kind);
    try std.testing.expectEqualStrings("cache", path[1].edge_name);
    try std.testing.expectEqual(Heap(LabelRT).RetainingEdgeKind.index, path[2].edge_kind);
    try std.testing.expectEqual(@as(usize, 1), path[2].edge_index);

    // Ephemeron-only retaining path: `secret` is ONLY kept alive via `wmap[young_leaf] -> secret`.
    const secret = try heap.createInit(LabelRT.Obj, .obj, .{ .id = 4 });
    wmap.key = young_leaf;
    wmap.val = secret;
    heap.writeBarrierFromManaged(wmap, young_leaf);
    const eph_path = (try heap.findRetainingPathDetailed(a, secret)).?;
    defer a.free(eph_path);
    try std.testing.expectEqual(@as(usize, 2), eph_path.len);
    try std.testing.expectEqual(@as(*anyopaque, wmap), eph_path[0].cell.payload);
    try std.testing.expectEqual(Heap(LabelRT).RetainingEdgeKind.ephemeron, eph_path[1].edge_kind);
    try std.testing.expectEqual(@as(*anyopaque, secret), eph_path[1].cell.payload);
}

test "persistent parallel mark pool reuses workers across multiple cycles with conservative roots" {
    if (builtin.single_threaded) return error.SkipZigTest;

    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(std.heap.page_allocator);
    heap.setMarkThreads(4);
    defer heap.deinit();

    const chains = 12;
    const depth = 60;
    var conservative_buf: [chains]usize = undefined;
    for (0..chains) |c| {
        var prev: ?*TestRT.Node = null;
        for (0..depth) |d| {
            const n = try heap.createInit(TestRT.Node, .node, .{
                .id = @intCast(c * 100 + d),
                .strong = prev,
            });
            prev = n;
        }
        if (c % 2 == 0) {
            try rt.roots.append(a, prev.?);
            conservative_buf[c] = 0;
        } else {
            // Keep odd chains alive solely via conservative interior pointers!
            conservative_buf[c] = @intFromPtr(prev.?) + 4;
        }
    }
    rt.conservative_words = &conservative_buf;

    // Run 4 consecutive cycles reusing the same persistent worker pool.
    for (0..4) |cycle| {
        for (0..50) |g| _ = try heap.createInit(TestRT.Node, .node, .{ .id = @intCast(9000 + cycle * 100 + g) });
        heap.collect();
        try std.testing.expectEqual(@as(usize, chains * depth), heap.live_cells);
        try heap.verifyHeap();
    }
    try std.testing.expect(heap.mark_pool != null);
    // Dropping back to 1 thread tears down the worker pool cleanly.
    heap.setMarkThreads(1);
    try std.testing.expect(heap.mark_pool == null);
}

test "fuzzer: randomized SlabPool generational, incremental-sweep, and moving-nursery graph matches BFS oracle" {
    const a = std.testing.allocator;
    const FuzzRT = struct {
        pub const Kind = enum { node, leaf };
        const Node = struct {
            id: usize = 0,
            edges: [3]?*anyopaque = .{ null, null, null },
        };
        const Leaf = struct {
            id: usize = 0,
        };

        pool: SlabPool,
        globals: GlobalRoots = .{},

        pub fn hasWeakWork(_: *@This()) bool {
            return false;
        }
        pub fn isLeafKind(kind: Kind) bool {
            return kind == .leaf;
        }
        pub fn needsFinalize(kind: Kind) bool {
            return kind == .node;
        }
        pub fn usesOwnedCellStorage(self: *@This(), total: usize) bool {
            return self.pool.usesOwnedCellStorage(total);
        }
        pub fn allCellsUseOwnedStorage(self: *@This()) bool {
            return self.pool.allCellsUseOwnedStorage();
        }
        pub fn ownsCellAllocation(self: *@This(), alloc: *anyopaque) bool {
            return self.pool.ownsCellAllocation(alloc);
        }
        pub fn ownedCellIterator(self: *@This()) SlabPool.Iterator {
            return self.pool.ownedCellIterator();
        }
        pub fn allocateCellBatch(self: *@This(), total: usize, out: []*anyopaque) usize {
            return self.pool.allocateCellBatch(total, out);
        }
        pub fn publishCellAllocation(self: *@This(), alloc: *anyopaque, total: usize) void {
            self.pool.publishCellAllocation(alloc, total);
        }
        pub fn publishCellAllocationBatch(self: *@This(), payloads: []*anyopaque, total: usize, off: usize) void {
            self.pool.publishCellAllocationBatch(payloads, total, off);
        }
        pub fn unpublishCellAllocation(self: *@This(), alloc: *anyopaque, total: usize) void {
            self.pool.unpublishCellAllocation(alloc, total);
        }
        pub fn freeCellStorageBatch(self: *@This(), total: usize, allocs: []*anyopaque) void {
            self.pool.freeCellStorageBatch(total, allocs);
        }
        pub fn reserveRelocationCell(self: *@This(), total: usize) ?*anyopaque {
            return self.pool.reserveRelocationCell(total);
        }
        pub fn releaseRelocationReservation(self: *@This(), alloc: *anyopaque, total: usize) void {
            self.pool.releaseRelocationReservation(alloc, total);
        }
        pub fn commitRelocationCell(self: *@This(), old: *anyopaque, new: *anyopaque, total: usize) void {
            self.pool.commitRelocationCell(old, new, total);
        }
        pub fn canRelocate(_: *@This(), _: *anyopaque, _: Kind) bool {
            return true;
        }
        pub fn relocateRoots(self: *@This(), v: anytype) void {
            self.globals.relocateRoots(v);
        }
        pub fn relocateCell(_: *@This(), cell: *anyopaque, kind: Kind, v: anytype) void {
            if (kind == .node) {
                const n: *Node = @ptrCast(@alignCast(cell));
                v.resolveSlice(anyopaque, &n.edges);
            }
        }
        pub fn verifyRelocationRoots(self: *@This(), v: anytype) void {
            self.globals.verifyRelocationRoots(v);
        }
        pub fn verifyRelocationCell(_: *@This(), cell: *anyopaque, kind: Kind, v: anytype) void {
            if (kind == .node) {
                const n: *Node = @ptrCast(@alignCast(cell));
                for (n.edges) |e| if (e) |p| std.debug.assert(!v.moved(p));
            }
        }
        pub fn traceRoots(self: *@This(), v: anytype) void {
            self.globals.traceRoots(v);
        }
        pub fn trace(cell: *anyopaque, kind: Kind, v: anytype) void {
            if (kind == .node) {
                const n: *Node = @ptrCast(@alignCast(cell));
                v.markSlice(&n.edges);
            }
        }
        pub fn finalize(_: *@This(), _: *anyopaque, _: Kind) void {}
    };

    var rt = FuzzRT{ .pool = SlabPool.init(a) };
    defer rt.globals.deinit(a);
    defer rt.pool.deinit();

    var heap = Heap(FuzzRT).init(rt.pool.allocator(), &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);
    heap.setNurseryTenuringAge(2);
    heap.setMovingNurseryEnabled(true);

    var prng = std.Random.DefaultPrng.init(0x5eed_f00d_cafe);
    const rng = prng.random();

    const max_roots = 12;
    var root_handles: [max_roots]?roots_mod.GlobalHandle(FuzzRT.Node) = @splat(null);
    var next_id: usize = 1;

    for (0..60) |step| {
        // Allocate 3-6 new nodes/leaves and wire random edges from existing roots.
        for (0..4) |_| {
            const is_leaf = rng.uintLessThan(u8, 3) == 0;
            const slot = rng.uintLessThan(usize, max_roots);
            if (!is_leaf and root_handles[slot] == null) {
                const n = try heap.createInit(FuzzRT.Node, .node, .{ .id = next_id });
                next_id += 1;
                root_handles[slot] = try rt.globals.add(a, FuzzRT.Node, n);
            } else if (root_handles[slot]) |h| {
                const owner = rt.globals.get(FuzzRT.Node, h).?;
                const child: *anyopaque = if (is_leaf)
                    try heap.createInit(FuzzRT.Leaf, .leaf, .{ .id = next_id })
                else
                    try heap.createInit(FuzzRT.Node, .node, .{ .id = next_id });
                next_id += 1;
                const edge_idx = rng.uintLessThan(usize, 3);
                owner.edges[edge_idx] = child;
                heap.writeBarrierFromManaged(owner, child);
            }
        }
        // Randomly drop a root or overwrite a cross-root edge.
        if (rng.uintLessThan(u8, 3) == 0) {
            const drop = rng.uintLessThan(usize, max_roots);
            if (root_handles[drop]) |h| {
                rt.globals.remove(FuzzRT.Node, h);
                root_handles[drop] = null;
            }
        }
        if (rng.uintLessThan(u8, 2) == 0) {
            const s1 = rng.uintLessThan(usize, max_roots);
            const s2 = rng.uintLessThan(usize, max_roots);
            if (root_handles[s1] != null and root_handles[s2] != null) {
                const o1 = rt.globals.get(FuzzRT.Node, root_handles[s1].?).?;
                const o2 = rt.globals.get(FuzzRT.Node, root_handles[s2].?).?;
                o1.edges[rng.uintLessThan(usize, 3)] = o2;
                heap.writeBarrierFromManaged(o1, o2);
            }
        }

        // Verify zero missing write barriers before every collection!
        try std.testing.expectEqual(@as(?Heap(FuzzRT).GenerationalEdgeViolation, null), heap.verifyGenerationalEdges());

        // Alternate minor, moving minor, full, and full compaction.
        switch (step % 4) {
            0 => heap.collectYoung(),
            1 => _ = heap.collectYoungAndCompact(),
            2 => heap.collect(),
            else => _ = heap.collectAndCompact(),
        }

        try heap.verifyHeap();
        try std.testing.expectEqual(@as(?Heap(FuzzRT).GenerationalEdgeViolation, null), heap.verifyGenerationalEdges());

        // On full cycles (2 and 3), verify exact BFS reachability matches `heap.live_cells`!
        if (step % 4 >= 2) {
            var visited = std.AutoHashMapUnmanaged(*anyopaque, void).empty;
            defer visited.deinit(a);
            var queue = std.ArrayListUnmanaged(*anyopaque).empty;
            defer queue.deinit(a);
            for (root_handles) |maybe_h| {
                if (maybe_h) |h| {
                    const p: *anyopaque = rt.globals.get(FuzzRT.Node, h).?;
                    if (!visited.contains(p)) {
                        try visited.put(a, p, {});
                        try queue.append(a, p);
                    }
                }
            }
            var qh: usize = 0;
            while (qh < queue.items.len) : (qh += 1) {
                const p = queue.items[qh];
                const hdr = Heap(FuzzRT).headerOf(p);
                if (hdr.kind == .node) {
                    const n: *FuzzRT.Node = @ptrCast(@alignCast(p));
                    for (n.edges) |e| {
                        if (e) |child| {
                            if (!visited.contains(child)) {
                                try visited.put(a, child, {});
                                try queue.append(a, child);
                            }
                        }
                    }
                }
            }
            try std.testing.expectEqual(visited.count(), heap.live_cells);
        }
    }
}

test "all_marks_clear skips full-heap whiten after sweep and resets on abort" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var scratch = std.testing.FailingAllocator.init(a, .{});
    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(scratch.allocator());
    defer heap.deinit();

    // Fresh heap starts with all marks clear.
    try std.testing.expect(heap.all_marks_clear);
    const root = try heap.createInit(TestRT.Node, .node, .{ .id = 1 });
    const child = try heap.createInit(TestRT.Node, .node, .{ .id = 2 });
    root.strong = child;
    try rt.roots.append(a, root);
    try std.testing.expect(heap.all_marks_clear);

    // Completed full STW collection clears survivor mark bits and restores `all_marks_clear`.
    heap.collect();
    try std.testing.expect(heap.all_marks_clear);
    try std.testing.expect(!Heap(TestRT).headerFlagLoad(Heap(TestRT).headerOf(root), Heap(TestRT).header_marked, .monotonic));
    try std.testing.expect(!Heap(TestRT).headerFlagLoad(Heap(TestRT).headerOf(child), Heap(TestRT).header_marked, .monotonic));

    // Completed incremental sweep also leaves `all_marks_clear == true`.
    _ = try heap.createInit(TestRT.Node, .node, .{ .id = 99 });
    heap.startMarking();
    try std.testing.expect(!heap.all_marks_clear);
    while (!heap.markStep(1)) {}
    heap.finishMarkingIncrementalSweep();
    while (!heap.sweepStep(1)) {}
    try std.testing.expect(heap.all_marks_clear);
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);

    // An aborted collection leaves `all_marks_clear == false`, and the next full
    // cycle explicitly whitens and recovers cleanly.
    const orphan = try heap.createInit(TestRT.Node, .node, .{ .id = 100 });
    _ = orphan;
    heap.startMarking();
    scratch.fail_index = scratch.alloc_index;
    heap.mark_work_failed.store(true, .release);
    heap.finishMarking();
    try std.testing.expect(!heap.all_marks_clear);

    scratch.fail_index = std.math.maxInt(usize);
    heap.collect();
    try std.testing.expect(heap.all_marks_clear);
    try std.testing.expectEqual(@as(usize, 2), heap.live_cells);
    try heap.verifyHeap();
}

test "in-header forwarding compacts mixed pinned/moved graphs and packs RelocationRecord to 32 bytes" {
    const a = std.testing.allocator;
    const MixRT = struct {
        pub const Kind = enum { movable, pinned };
        const Cell = struct {
            id: u32 = 0,
            peer: ?*Cell = null,
        };
        roots: std.ArrayListUnmanaged(*Cell) = .empty,
        saw_stable_id: u64 = 0,

        pub fn hasWeakWork(_: *@This()) bool {
            return false;
        }
        pub fn traceRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |r| v.markNonNull(r);
        }
        pub fn trace(cell: *anyopaque, _: Kind, v: anytype) void {
            const c: *Cell = @ptrCast(@alignCast(cell));
            v.mark(c.peer);
        }
        pub fn canRelocate(_: *@This(), _: *anyopaque, kind: Kind) bool {
            return kind == .movable;
        }
        pub fn relocateRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |*r| {
                if (v.moved(r.*)) {
                    if (v.stableId(r.*)) |sid| self.saw_stable_id = @backingInt(sid);
                }
                r.* = v.resolveTyped(Cell, r.*);
            }
        }
        pub fn relocateCell(_: *@This(), cell: *anyopaque, _: Kind, v: anytype) void {
            const c: *Cell = @ptrCast(@alignCast(cell));
            v.resolveSlot(Cell, &c.peer);
        }
        pub fn finalize(_: *@This(), _: *anyopaque, _: Kind) void {}
    };

    if (@sizeOf(usize) == 8) {
        try std.testing.expectEqual(@as(usize, 32), @sizeOf(RelocationRecord(MixRT.Kind)));
    }

    var rt = MixRT{};
    defer rt.roots.deinit(a);
    var heap = Heap(MixRT).init(a, &rt);
    defer heap.deinit();

    const pinned = try heap.createInit(MixRT.Cell, .pinned, .{ .id = 1 });
    const movable = try heap.createInit(MixRT.Cell, .movable, .{ .id = 2 });
    const expected_sid = @backingInt(heap.cellMetadata(movable).?.id);
    const old_pinned_addr = @intFromPtr(pinned);
    const old_movable_addr = @intFromPtr(movable);
    pinned.peer = movable;
    movable.peer = pinned;
    try rt.roots.appendSlice(a, &.{ pinned, movable });

    // MixRT has NO verify hooks -> runs completely hash-table-free using O(1) in-header forwarding!
    const res = heap.collectAndCompact();
    try std.testing.expectEqual(Heap(MixRT).CompactionStatus.compacted, res.status);
    try std.testing.expectEqual(@as(usize, 1), res.moved_cells);
    try std.testing.expectEqual(old_pinned_addr, @intFromPtr(rt.roots.items[0]));
    try std.testing.expect(@intFromPtr(rt.roots.items[1]) != old_movable_addr);
    try std.testing.expectEqual(expected_sid, rt.saw_stable_id);
    try std.testing.expectEqual(rt.roots.items[1], rt.roots.items[0].peer.?);
    try std.testing.expectEqual(rt.roots.items[0], rt.roots.items[1].peer.?);
    try heap.verifyHeap();
}

test "free_batch_unpublishes, commitRelocationBatch, unpublishCellAllocationBatch, and setAutoTrimScratch" {
    const a = std.testing.allocator;
    const FastSlabRT = struct {
        pub const Kind = enum { node, big };
        pub const free_batch_unpublishes = true;
        const Node = struct { next: ?*anyopaque = null, id: u32 = 0 };
        const Big = struct { tag: u64 = 0 };

        pool: SlabPool,
        roots: std.ArrayListUnmanaged(*anyopaque) = .empty,
        unpublish_calls: usize = 0,
        commit_batch_calls: usize = 0,

        pub fn hasWeakWork(_: *@This()) bool {
            return false;
        }
        pub fn needsFinalize(_: Kind) bool {
            return false;
        }
        pub fn usesOwnedCellStorage(self: *@This(), total: usize) bool {
            return self.pool.usesOwnedCellStorage(total);
        }
        pub fn allCellsUseOwnedStorage(self: *@This()) bool {
            return self.pool.allCellsUseOwnedStorage();
        }
        pub fn ownsCellAllocation(self: *@This(), alloc: *anyopaque) bool {
            return self.pool.ownsCellAllocation(alloc);
        }
        pub fn ownedCellIterator(self: *@This()) SlabPool.Iterator {
            return self.pool.ownedCellIterator();
        }
        pub fn allocateCellBatch(self: *@This(), total: usize, out: []*anyopaque) usize {
            return self.pool.allocateCellBatch(total, out);
        }
        pub fn publishCellAllocation(self: *@This(), alloc: *anyopaque, total: usize) void {
            self.pool.publishCellAllocation(alloc, total);
        }
        pub fn publishCellAllocationBatch(self: *@This(), payloads: []*anyopaque, total: usize, off: usize) void {
            self.pool.publishCellAllocationBatch(payloads, total, off);
        }
        pub fn unpublishCellAllocation(self: *@This(), alloc: *anyopaque, total: usize) void {
            self.unpublish_calls += 1;
            self.pool.unpublishCellAllocation(alloc, total);
        }
        pub fn freeCellStorageBatch(self: *@This(), total: usize, allocs: []*anyopaque) void {
            self.pool.freeCellStorageBatch(total, allocs);
        }
        pub fn reserveRelocationCell(self: *@This(), total: usize) ?*anyopaque {
            return self.pool.reserveRelocationCell(total);
        }
        pub fn releaseRelocationReservation(self: *@This(), alloc: *anyopaque, total: usize) void {
            self.pool.releaseRelocationReservation(alloc, total);
        }
        pub fn commitRelocationCell(self: *@This(), old: *anyopaque, new: *anyopaque, total: usize) void {
            self.pool.commitRelocationCell(old, new, total);
        }
        pub fn commitRelocationBatch(self: *@This(), total: usize, old: []*anyopaque, new: []*anyopaque) void {
            self.commit_batch_calls += 1;
            self.pool.commitRelocationBatch(total, old, new);
        }
        pub fn canRelocate(_: *@This(), _: *anyopaque, _: Kind) bool {
            return true;
        }
        pub fn relocateRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |*r| r.* = v.resolve(r.*);
        }
        pub fn relocateCell(_: *@This(), cell: *anyopaque, kind: Kind, v: anytype) void {
            if (kind == .node) {
                const n: *Node = @ptrCast(@alignCast(cell));
                if (n.next) |nxt| n.next = v.resolve(nxt);
            }
        }
        pub fn traceRoots(self: *@This(), v: anytype) void {
            for (self.roots.items) |r| v.markNonNull(r);
        }
        pub fn trace(cell: *anyopaque, kind: Kind, v: anytype) void {
            if (kind == .node) {
                const n: *Node = @ptrCast(@alignCast(cell));
                v.mark(n.next);
            }
        }
        pub fn finalize(_: *@This(), _: *anyopaque, _: Kind) void {}
    };

    var rt = FastSlabRT{ .pool = SlabPool.init(a) };
    defer rt.roots.deinit(a);
    defer rt.pool.deinit();

    var heap = Heap(FastSlabRT).init(rt.pool.allocator(), &rt);
    defer heap.deinit();
    heap.setNurseryEnabled(true);
    heap.setAutoTrimScratch(false);

    // Allocate 200 live small nodes + 1 large node + 5000 dead young nodes.
    var prev: ?*anyopaque = null;
    for (0..200) |i| {
        const n = try heap.createInit(FastSlabRT.Node, .node, .{ .next = prev, .id = @intCast(i + 1) });
        prev = n;
    }
    const big = try heap.createExtra(FastSlabRT.Big, 2048, .big);
    big.* = .{ .tag = 0x1234_5678 };
    const head = try heap.createInit(FastSlabRT.Node, .node, .{ .next = prev, .id = 999 });
    try rt.roots.appendSlice(a, &.{ head, big });

    var batch: [64]*FastSlabRT.Node = undefined;
    var dead_created: usize = 0;
    while (dead_created < 5000) {
        const want = @min(batch.len, 5000 - dead_created);
        const got = try heap.createBatch(FastSlabRT.Node, .node, batch[0..want]);
        for (batch[0..got]) |item| item.* = .{};
        dead_created += got;
    }

    // Minor sweep reclaims 5000 dead cells with ZERO per-cell `unpublishCellAllocation` calls!
    heap.collectYoung();
    try std.testing.expectEqual(@as(usize, 0), rt.unpublish_calls);
    try std.testing.expectEqual(@as(usize, 202), heap.live_cells);
    // Because `auto_trim_scratch == false`, mark_stack retained its >= 5202 capacity.
    try std.testing.expect(heap.mark_stack.capacity >= 5000);
    heap.trimCollectorScratch();
    try std.testing.expectEqual(@as(usize, 0), heap.mark_stack.capacity);

    // Compact both the 201 small nodes and the >1KiB large node via `commitRelocationBatch`!
    const compacted = heap.collectAndCompact();
    try std.testing.expectEqual(Heap(FastSlabRT).CompactionStatus.compacted, compacted.status);
    try std.testing.expectEqual(@as(usize, 202), compacted.moved_cells);
    try std.testing.expect(rt.commit_batch_calls >= 4); // >= 4 batches (201 small + 1 large)
    const moved_big: *FastSlabRT.Big = @ptrCast(@alignCast(rt.roots.items[1]));
    try std.testing.expectEqual(@as(u64, 0x1234_5678), moved_big.tag);
    try heap.verifyHeap();

    // Also test direct `SlabPool.unpublishCellAllocationBatch` coalescing.
    var raw_ptrs: [2]*anyopaque = .{
        Heap(FastSlabRT).headerOf(rt.roots.items[0]),
        Heap(FastSlabRT).headerOf(rt.roots.items[1]),
    };
    rt.pool.unpublishCellAllocationBatch(&raw_ptrs, 0);
    try std.testing.expect(!rt.pool.ownsCellAllocation(raw_ptrs[0]));
    try std.testing.expect(!rt.pool.ownsCellAllocation(raw_ptrs[1]));
    // Re-publish so heap.deinit() cleans up cleanly.
    rt.pool.publishCellAllocation(raw_ptrs[0], 0);
    rt.pool.publishCellAllocation(raw_ptrs[1], 0);
}

test "the scratch allocator can change once a collection has left its lists empty" {
    const a = std.testing.allocator;
    var rt = TestRT{};
    defer rt.roots.deinit(a);
    defer rt.finalized.deinit(a);

    var first = std.testing.FailingAllocator.init(a, .{});
    var second = std.testing.FailingAllocator.init(a, .{});
    var heap = Heap(TestRT).init(a, &rt);
    heap.setAuxAllocator(first.allocator());
    heap.setAutoTrimScratch(false);
    defer heap.deinit();

    const root = try heap.createInit(TestRT.Node, .node, .{ .id = 1 });
    try rt.roots.append(a, root);
    heap.collect();
    try std.testing.expect(heap.mark_stack.capacity != 0);

    heap.setAuxAllocator(second.allocator());
    try std.testing.expectEqual(first.allocated_bytes, first.freed_bytes);
    heap.collect();
    try std.testing.expect(second.allocated_bytes != 0);
    try std.testing.expectEqual(@as(usize, 1), heap.live_cells);
}
