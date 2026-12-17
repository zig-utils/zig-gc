//! Lightweight microbenchmarks for `zig-gc` (`zig build bench`).
//! Measures allocation, batch creation, stop-the-world full mark-sweep,
//! generational nursery collection, and stop-the-world compaction.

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

    pub fn traceRoots(self: *BenchRT, v: anytype) void {
        for (self.roots.items) |r| v.mark(r);
    }

    pub fn trace(cell: *anyopaque, _: Kind, v: anytype) void {
        const n: *Node = @ptrCast(@alignCast(cell));
        v.mark(n.next);
    }

    pub fn canRelocate(_: *BenchRT, _: *anyopaque, _: Kind) bool {
        return true;
    }

    pub fn relocateRoots(self: *BenchRT, v: anytype) void {
        for (self.roots.items) |*r| r.* = @ptrCast(@alignCast(v.resolve(r.*)));
    }

    pub fn relocateCell(_: *BenchRT, cell: *anyopaque, _: Kind, v: anytype) void {
        const n: *Node = @ptrCast(@alignCast(cell));
        if (n.next) |next| n.next = @ptrCast(@alignCast(v.resolve(next)));
    }

    pub fn finalize(_: *BenchRT, _: *anyopaque, _: Kind) void {}
};

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + ts.nsec;
}

pub fn main() !void {
    const allocator = std.heap.c_allocator;
    var rt = BenchRT{};
    defer rt.roots.deinit(allocator);

    var heap = gc.Heap(BenchRT).init(allocator, &rt);
    defer heap.deinit();
    heap.setPayloadIndexEnabled(false);

    const N = BenchRT.Node;
    const alloc_count: usize = 200_000;

    // 1. Single-cell allocation throughput
    const t0 = nowNs();
    var head: ?*N = null;
    for (0..alloc_count) |i| {
        const node = try heap.createInit(N, .node, .{ .next = head, .payload = i });
        head = node;
    }
    const t1 = nowNs();
    if (head) |h| try rt.roots.append(allocator, h);

    // 2. Full STW mark-sweep (100% live)
    const t2 = nowNs();
    heap.collect();
    const t3 = nowNs();

    // 3. Full STW compaction (200k live cells)
    const t4 = nowNs();
    const compacted = heap.collectAndCompact();
    const t5 = nowNs();

    // 4. Nursery minor cycle (100k young garbage over 200k old live cells)
    heap.setNurseryEnabled(true);
    const minor_count: usize = 100_000;
    const t6 = nowNs();
    var batch: [64]*N = undefined;
    var created: usize = 0;
    while (created < minor_count) {
        const want = @min(batch.len, minor_count - created);
        const got = try heap.createBatch(N, .node, batch[0..want]);
        for (batch[0..got], 0..) |node, i| node.* = .{ .payload = created + i };
        created += got;
    }
    const t7 = nowNs();
    heap.collectYoung();
    const t8 = nowNs();

    // 5. Full sweep of 200k dead cells
    rt.roots.clearRetainingCapacity();
    const t9 = nowNs();
    heap.collect();
    const t10 = nowNs();

    std.debug.print(
        \\zig-gc microbenchmarks:
        \\  create ({d} cells):              {d:.2} ms
        \\  full mark-sweep ({d} live):      {d:.2} ms
        \\  collectAndCompact ({d} moved):   {d:.2} ms
        \\  createBatch ({d} young):         {d:.2} ms
        \\  minor collectYoung (0% survive): {d:.2} ms
        \\  full sweep ({d} dead):           {d:.2} ms
        \\
    , .{
        alloc_count,
        @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0,
        alloc_count,
        @as(f64, @floatFromInt(t3 - t2)) / 1_000_000.0,
        compacted.moved_cells,
        @as(f64, @floatFromInt(t5 - t4)) / 1_000_000.0,
        minor_count,
        @as(f64, @floatFromInt(t7 - t6)) / 1_000_000.0,
        @as(f64, @floatFromInt(t8 - t7)) / 1_000_000.0,
        alloc_count,
        @as(f64, @floatFromInt(t10 - t9)) / 1_000_000.0,
    });
}
