//! Lightweight microbenchmarks for `zig-gc` (`zig build bench`).
//! Measures allocation, batch creation, stop-the-world full mark-sweep,
//! persistent-pool parallel STW marking, incremental sweep pause bounds,
//! leaf-kind noscan fast path, `SlabPool` owned storage, moving nursery
//! O(young + remembered) compaction, and full compaction.

const std = @import("std");
const gc = @import("gc");

const BenchRT = struct {
    pub const Kind = enum { node };
    const Node = struct {
        next: ?*Node = null,
        payload: u64 = 0,
    };

    roots: std.ArrayListUnmanaged(*Node) = .empty,

    pub fn hasWeakWork(_: *BenchRT) bool {
        return false;
    }

    pub fn needsFinalize(_: Kind) bool {
        return false;
    }

    pub fn traceRoots(self: *BenchRT, v: anytype) void {
        for (self.roots.items) |r| v.markNonNull(r);
    }

    pub fn trace(cell: *anyopaque, _: Kind, v: anytype) void {
        const n: *Node = @ptrCast(@alignCast(cell));
        v.mark(n.next);
    }

    pub fn canRelocate(_: *BenchRT, _: *anyopaque, _: Kind) bool {
        return true;
    }

    pub fn relocateRoots(self: *BenchRT, v: anytype) void {
        for (self.roots.items) |*r| r.* = v.resolveTyped(Node, r.*);
    }

    pub fn relocateCell(_: *BenchRT, cell: *anyopaque, _: Kind, v: anytype) void {
        const n: *Node = @ptrCast(@alignCast(cell));
        v.resolveSlot(Node, &n.next);
    }

    pub fn finalize(_: *BenchRT, _: *anyopaque, _: Kind) void {}
};

const LeafBenchRT = struct {
    pub const Kind = enum { container, leaf };
    const Container = struct {
        slots: [4]?*anyopaque = .{ null, null, null, null },
    };
    const Leaf = struct {
        bytes: [32]u8 = @splat(0),
    };

    roots: std.ArrayListUnmanaged(*Container) = .empty,

    pub fn isLeafKind(kind: Kind) bool {
        return kind == .leaf;
    }

    pub fn needsFinalize(_: Kind) bool {
        return false;
    }

    pub fn hasWeakWork(_: *LeafBenchRT) bool {
        return false;
    }

    pub fn traceRoots(self: *LeafBenchRT, v: anytype) void {
        for (self.roots.items) |r| v.markNonNull(r);
    }

    pub fn trace(cell: *anyopaque, kind: Kind, v: anytype) void {
        if (kind == .container) {
            const c: *Container = @ptrCast(@alignCast(cell));
            v.markSlice(&c.slots);
        }
    }

    pub fn finalize(_: *LeafBenchRT, _: *anyopaque, _: Kind) void {}
};

const SlabBenchRT = struct {
    pub const Kind = enum { node };
    pub const free_batch_unpublishes = true;
    const Node = struct {
        next: ?*Node = null,
        payload: u64 = 0,
    };

    pool: gc.SlabPool,
    roots: std.ArrayListUnmanaged(*Node) = .empty,

    pub fn hasWeakWork(_: *SlabBenchRT) bool {
        return false;
    }
    pub fn needsFinalize(_: Kind) bool {
        return false;
    }
    pub fn usesOwnedCellStorage(self: *SlabBenchRT, total: usize) bool {
        return self.pool.usesOwnedCellStorage(total);
    }
    pub fn allCellsUseOwnedStorage(self: *SlabBenchRT) bool {
        return self.pool.allCellsUseOwnedStorage();
    }
    pub fn ownsCellAllocation(self: *SlabBenchRT, allocation: *anyopaque) bool {
        return self.pool.ownsCellAllocation(allocation);
    }
    pub fn ownedCellIterator(self: *SlabBenchRT) gc.SlabPool.Iterator {
        return self.pool.ownedCellIterator();
    }
    pub fn allocateCellBatch(self: *SlabBenchRT, total: usize, out: []*anyopaque) usize {
        return self.pool.allocateCellBatch(total, out);
    }
    pub fn publishCellAllocation(self: *SlabBenchRT, allocation: *anyopaque, total: usize) void {
        self.pool.publishCellAllocation(allocation, total);
    }
    pub fn publishCellAllocationBatch(
        self: *SlabBenchRT,
        payloads: []*anyopaque,
        total: usize,
        payload_offset: usize,
    ) void {
        self.pool.publishCellAllocationBatch(payloads, total, payload_offset);
    }
    pub fn unpublishCellAllocation(self: *SlabBenchRT, allocation: *anyopaque, total: usize) void {
        self.pool.unpublishCellAllocation(allocation, total);
    }
    pub fn freeCellStorageBatch(self: *SlabBenchRT, total: usize, allocations: []*anyopaque) void {
        self.pool.freeCellStorageBatch(total, allocations);
    }
    pub fn reserveRelocationCell(self: *SlabBenchRT, total: usize) ?*anyopaque {
        return self.pool.reserveRelocationCell(total);
    }
    pub fn releaseRelocationReservation(self: *SlabBenchRT, allocation: *anyopaque, total: usize) void {
        self.pool.releaseRelocationReservation(allocation, total);
    }
    pub fn commitRelocationCell(self: *SlabBenchRT, old: *anyopaque, new: *anyopaque, total: usize) void {
        self.pool.commitRelocationCell(old, new, total);
    }
    pub fn commitRelocationBatch(self: *SlabBenchRT, total: usize, old: []*anyopaque, new: []*anyopaque) void {
        self.pool.commitRelocationBatch(total, old, new);
    }
    pub fn traceRoots(self: *SlabBenchRT, v: anytype) void {
        for (self.roots.items) |r| v.markNonNull(r);
    }
    pub fn trace(cell: *anyopaque, _: Kind, v: anytype) void {
        const n: *Node = @ptrCast(@alignCast(cell));
        v.mark(n.next);
    }
    pub fn canRelocate(_: *SlabBenchRT, _: *anyopaque, _: Kind) bool {
        return true;
    }
    pub fn relocateRoots(self: *SlabBenchRT, v: anytype) void {
        for (self.roots.items) |*r| r.* = v.resolveTyped(Node, r.*);
    }
    pub fn relocateCell(_: *SlabBenchRT, cell: *anyopaque, _: Kind, v: anytype) void {
        const n: *Node = @ptrCast(@alignCast(cell));
        v.resolveSlot(Node, &n.next);
    }
    pub fn finalize(_: *SlabBenchRT, _: *anyopaque, _: Kind) void {}
};

fn ms(start_ns: u64, end_ns: u64) f64 {
    return @as(f64, @floatFromInt(end_ns -| start_ns)) / 1_000_000.0;
}

pub fn main() !void {
    const allocator = std.heap.c_allocator;
    const alloc_count: usize = 200_000;
    const minor_count: usize = 100_000;

    // ── Core Heap benchmarks ──────────────────────────────────────────────────
    var rt = BenchRT{};
    defer rt.roots.deinit(allocator);
    var heap = gc.Heap(BenchRT).init(allocator, &rt);
    defer heap.deinit();
    heap.setPayloadIndexEnabled(false);

    const N = BenchRT.Node;

    // 1. Single-cell allocation throughput (16 independent chains so parallel mark fans out)
    const chains: usize = 16;
    const per_chain: usize = alloc_count / chains;
    const t0 = gc.monotonicNowNs();
    for (0..chains) |c| {
        var head: ?*N = null;
        for (0..per_chain) |i| {
            const node = try heap.createInit(N, .node, .{ .next = head, .payload = c * per_chain + i });
            head = node;
        }
        if (head) |h| try rt.roots.append(allocator, h);
    }
    const t1 = gc.monotonicNowNs();

    // 2. Full STW mark-sweep (1 thread, 200k live)
    const t2 = gc.monotonicNowNs();
    heap.collect();
    const t3 = gc.monotonicNowNs();

    // 3. Full STW parallel mark-sweep (4 threads, warm persistent pool, 200k live)
    heap.setMarkThreads(4);
    heap.collect(); // warm up persistent pool once
    const t3a = gc.monotonicNowNs();
    heap.collect();
    const t3b = gc.monotonicNowNs();
    heap.setMarkThreads(1);

    // 4. Full STW compaction (200k live cells)
    const t4 = gc.monotonicNowNs();
    const compacted = heap.collectAndCompact();
    const t5 = gc.monotonicNowNs();

    // 5. Nursery minor cycle (100k young garbage over 200k old live cells)
    heap.setNurseryEnabled(true);
    const t6 = gc.monotonicNowNs();
    var batch: [64]*N = undefined;
    var created: usize = 0;
    while (created < minor_count) {
        const want = @min(batch.len, minor_count - created);
        const got = try heap.createBatch(N, .node, batch[0..want]);
        for (batch[0..got], 0..) |node, i| node.* = .{ .payload = created + i };
        created += got;
    }
    const t7 = gc.monotonicNowNs();
    heap.collectYoung();
    const t8 = gc.monotonicNowNs();

    // 6. Moving nursery O(young+remembered) compaction (1k survivors over 200k old live)
    heap.setMovingNurseryEnabled(true);
    const old_len = rt.roots.items.len;
    for (0..1_000) |i| {
        const survivor = try heap.createInit(N, .node, .{ .payload = i });
        try rt.roots.append(allocator, survivor);
    }
    const tm0 = gc.monotonicNowNs();
    const minor_moved = heap.collectYoungAndCompact();
    const tm1 = gc.monotonicNowNs();
    rt.roots.items.len = old_len;
    heap.setMovingNurseryEnabled(false);

    // 7. Incremental sweep of 200k dead cells (256 cells/step, deferred scratch trim)
    rt.roots.clearRetainingCapacity();
    heap.setAutoTrimScratch(false);
    const t9 = gc.monotonicNowNs();
    heap.startMarking();
    while (!heap.markStep(1024)) {}
    heap.finishMarkingIncrementalSweep();
    var max_step_ns: u64 = 0;
    var sweep_steps: usize = 0;
    while (true) {
        const s0 = gc.monotonicNowNs();
        const done = heap.sweepStep(256);
        const s1 = gc.monotonicNowNs();
        const dt = s1 -| s0;
        if (dt > max_step_ns) max_step_ns = dt;
        sweep_steps += 1;
        if (done) break;
    }
    const t10 = gc.monotonicNowNs();
    heap.trimCollectorScratch();
    heap.setAutoTrimScratch(true);

    // ── Mixed Leaf/Container noscan benchmark ─────────────────────────────────
    var leaf_rt = LeafBenchRT{};
    defer leaf_rt.roots.deinit(allocator);
    var leaf_heap = gc.Heap(LeafBenchRT).init(allocator, &leaf_rt);
    defer leaf_heap.deinit();
    leaf_heap.setPayloadIndexEnabled(false);

    const container_count: usize = 50_000;
    var prev_box: ?*LeafBenchRT.Container = null;
    for (0..container_count) |_| {
        const l0 = try leaf_heap.createInit(LeafBenchRT.Leaf, .leaf, .{});
        const l1 = try leaf_heap.createInit(LeafBenchRT.Leaf, .leaf, .{});
        const l2 = try leaf_heap.createInit(LeafBenchRT.Leaf, .leaf, .{});
        const box = try leaf_heap.createInit(LeafBenchRT.Container, .container, .{
            .slots = .{ prev_box, l0, l1, l2 },
        });
        prev_box = box;
    }
    if (prev_box) |b| try leaf_rt.roots.append(allocator, b);
    const tl0 = gc.monotonicNowNs();
    leaf_heap.collect();
    const tl1 = gc.monotonicNowNs();

    // ── SlabPool owned-storage benchmark ──────────────────────────────────────
    var slab_rt = SlabBenchRT{ .pool = gc.SlabPool.init(allocator) };
    defer slab_rt.roots.deinit(allocator);
    defer slab_rt.pool.deinit();
    var slab_heap = gc.Heap(SlabBenchRT).init(slab_rt.pool.allocator(), &slab_rt);
    defer slab_heap.deinit();
    slab_heap.setNurseryEnabled(true);

    const ts0 = gc.monotonicNowNs();
    var sbatch: [64]*SlabBenchRT.Node = undefined;
    var screated: usize = 0;
    while (screated < minor_count) {
        const want = @min(sbatch.len, minor_count - screated);
        const got = try slab_heap.createBatch(SlabBenchRT.Node, .node, sbatch[0..want]);
        for (sbatch[0..got], 0..) |node, i| node.* = .{ .payload = screated + i };
        screated += got;
    }
    const ts1 = gc.monotonicNowNs();
    slab_heap.collectYoung();
    const ts2 = gc.monotonicNowNs();

    // SlabPool full compaction (100k live cells via commitRelocationBatch)
    slab_heap.setNurseryEnabled(false);
    var shead: ?*SlabBenchRT.Node = null;
    screated = 0;
    while (screated < minor_count) {
        const want = @min(sbatch.len, minor_count - screated);
        const got = try slab_heap.createBatch(SlabBenchRT.Node, .node, sbatch[0..want]);
        for (sbatch[0..got], 0..) |node, i| {
            node.* = .{ .next = shead, .payload = screated + i };
            shead = node;
        }
        screated += got;
    }
    if (shead) |h| try slab_rt.roots.append(allocator, h);
    const ts3 = gc.monotonicNowNs();
    const slab_compacted = slab_heap.collectAndCompact();
    const ts4 = gc.monotonicNowNs();

    // ── Wide multi-branch parallel mark scaling benchmark (400k live cells) ──
    var wide_rt = BenchRT{};
    defer wide_rt.roots.deinit(allocator);
    var wide_heap = gc.Heap(BenchRT).init(allocator, &wide_rt);
    defer wide_heap.deinit();
    wide_heap.setPayloadIndexEnabled(false);

    const wide_count: usize = 400_000;
    const wide_chains: usize = 32;
    const wide_per_chain: usize = wide_count / wide_chains;
    for (0..wide_chains) |c| {
        var whead: ?*N = null;
        for (0..wide_per_chain) |i| {
            const node = try wide_heap.createInit(N, .node, .{ .next = whead, .payload = c * wide_per_chain + i });
            whead = node;
        }
        if (whead) |h| try wide_rt.roots.append(allocator, h);
    }
    const tw0 = gc.monotonicNowNs();
    wide_heap.collect();
    const tw1 = gc.monotonicNowNs();
    wide_heap.setMarkThreads(4);
    wide_heap.collect(); // warm persistent worker pool
    const tw2 = gc.monotonicNowNs();
    wide_heap.collect();
    const tw3 = gc.monotonicNowNs();
    wide_heap.setMarkThreads(1);

    std.debug.print(
        \\zig-gc microbenchmarks:
        \\  create ({d} cells):                     {d:.2} ms
        \\  full mark-sweep 1-thread ({d} live):    {d:.2} ms
        \\  full mark-sweep 4-thread ({d} live):    {d:.2} ms
        \\  wide graph 1-thread ({d} live):         {d:.2} ms
        \\  wide graph 4-thread ({d} live):         {d:.2} ms
        \\  collectAndCompact ({d} moved):          {d:.2} ms
        \\  createBatch ({d} young):                {d:.2} ms
        \\  minor collectYoung (0% survive):        {d:.2} ms
        \\  moving nursery ({d} moved / 200k old):  {d:.2} ms
        \\  incremental sweep ({d} dead, {d} steps): {d:.2} ms (max step {d:.3} ms)
        \\  isLeafKind 75%-leaf ({d} live):         {d:.2} ms
        \\  SlabPool createBatch ({d} young):       {d:.2} ms
        \\  SlabPool minor collectYoung (0% surv):  {d:.2} ms
        \\  SlabPool collectAndCompact ({d} moved): {d:.2} ms
        \\
    , .{
        alloc_count,
        ms(t0, t1),
        alloc_count,
        ms(t2, t3),
        alloc_count,
        ms(t3a, t3b),
        wide_count,
        ms(tw0, tw1),
        wide_count,
        ms(tw2, tw3),
        compacted.moved_cells,
        ms(t4, t5),
        minor_count,
        ms(t6, t7),
        ms(t7, t8),
        minor_moved.moved_cells,
        ms(tm0, tm1),
        alloc_count,
        sweep_steps,
        ms(t9, t10),
        @as(f64, @floatFromInt(max_step_ns)) / 1_000_000.0,
        container_count * 4,
        ms(tl0, tl1),
        minor_count,
        ms(ts0, ts1),
        ms(ts1, ts2),
        slab_compacted.moved_cells,
        ms(ts3, ts4),
    });
}
