//! Synchronization primitives, process-unique cell identities, and minor trace
//! epochs shared across `zig-gc` heap instances.

const std = @import("std");
const builtin = @import("builtin");

/// Process-unique, address-independent identity for one collector cell. IDs are
/// non-zero, never recycled, and remain attached to a cell when compaction
/// relocates its storage. Embedders may use them for diagnostics such as heap
/// snapshots, but must not expose them as mutable language state.
pub const StableCellId = enum(u64) {
    _,

    pub fn init(raw: u64) StableCellId {
        std.debug.assert(raw != 0);
        return @fromBackingInt(@intCast(raw));
    }
};

/// Portable atomic `u64` counter: uses lock-free 64-bit atomics on 64-bit
/// targets and a brief spinlock fallback on 32-bit targets (such as baseline
/// x86) that lack 64-bit atomic instructions.
pub const AtomicU64 = if (@sizeOf(usize) >= 8) struct {
    raw: std.atomic.Value(u64),

    pub fn init(val: u64) @This() {
        return .{ .raw = .init(val) };
    }

    pub inline fn fetchAdd(self: *@This(), delta: u64, comptime order: std.builtin.AtomicOrder) u64 {
        return self.raw.fetchAdd(delta, order);
    }
} else struct {
    lock: std.atomic.Value(u32) = .init(0),
    val: u64,

    pub fn init(val: u64) @This() {
        return .{ .val = val };
    }

    pub fn fetchAdd(self: *@This(), delta: u64, comptime _: std.builtin.AtomicOrder) u64 {
        spinLockAcquire(&self.lock);
        defer spinLockRelease(&self.lock);
        const prev = self.val;
        self.val +%= delta;
        return prev;
    }
};

/// Process-unique stamps for minor trace attempts. Bindings compare them with
/// marks they leave on shared non-cell containers, which may be reachable from
/// several heaps, so a stamp must never repeat across heaps or attempts.
pub var next_minor_trace_epoch: AtomicU64 = .init(1);

pub const stable_cell_id_block_size: u64 = 4096;
var next_stable_cell_id: AtomicU64 = .init(1);
threadlocal var stable_cell_id_next: u64 = 0;
threadlocal var stable_cell_id_end: u64 = 0;

fn allocateStableCellIdRangeSlow(n: u64) u64 {
    @branchHint(.cold);
    const block = @max(stable_cell_id_block_size, n);
    const first = next_stable_cell_id.fetchAdd(block, .monotonic);
    if (first == 0 or first > std.math.maxInt(u64) - block)
        @panic("zig-gc stable cell identity exhausted");
    if (block > n) {
        stable_cell_id_next = first + n;
        stable_cell_id_end = first + block;
    }
    return first;
}

pub inline fn allocateStableCellIdRange(count: usize) u64 {
    std.debug.assert(count > 0);
    const n: u64 = @intCast(count);
    if (stable_cell_id_end - stable_cell_id_next >= n) {
        const id = stable_cell_id_next;
        stable_cell_id_next += n;
        return id;
    }
    return allocateStableCellIdRangeSlow(n);
}

pub inline fn allocateStableCellId() StableCellId {
    return .init(allocateStableCellIdRange(1));
}

const use_futex = !builtin.single_threaded and @hasDecl(std.Thread, "Futex");

pub inline fn spinLockAcquire(state: *std.atomic.Value(u32)) void {
    // Fast uncontended acquire: single atomic CAS (0 -> 1).
    if (state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;
    spinLockAcquireSlow(state);
}

fn spinLockAcquireSlow(state: *std.atomic.Value(u32)) void {
    @branchHint(.cold);
    // Phase 1: short TTAS read-spin before escalating to OS sleep.
    var spins: usize = 0;
    while (spins < 64) : (spins += 1) {
        if (state.load(.monotonic) == 0) {
            if (state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;
        }
        std.atomic.spinLoopHint();
    }

    if (comptime use_futex) {
        // Phase 2: 3-state futex parking (0 = unlocked, 1 = locked, 2 = contended).
        while (state.swap(2, .acquire) != 0) {
            std.Thread.Futex.wait(state, 2);
        }
    } else {
        while (state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            var yield_spins: usize = 0;
            while (state.load(.monotonic) != 0) : (yield_spins += 1) {
                if ((yield_spins & 0x3f) == 0x3f)
                    std.Thread.yield() catch {}
                else
                    std.atomic.spinLoopHint();
            }
        }
    }
}

pub inline fn spinLockRelease(state: *std.atomic.Value(u32)) void {
    if (comptime use_futex) {
        // Uncontended fast release: swap 1 -> 0 without syscall.
        if (state.swap(0, .release) == 2) {
            std.Thread.Futex.wake(state, 1);
        }
    } else {
        state.store(0, .release);
    }
}

const use_pthread_weak_lock = builtin.link_libc and switch (builtin.os.tag) {
    .linux,
    .macos,
    .ios,
    .tvos,
    .watchos,
    .visionos,
    .freebsd,
    .netbsd,
    .openbsd,
    .dragonfly,
    => true,
    else => false,
};

pub const WeakLock = if (use_pthread_weak_lock) struct {
    mutex: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,

    pub inline fn lock(self: *@This()) void {
        std.debug.assert(std.c.pthread_mutex_lock(&self.mutex) == .SUCCESS);
    }

    pub inline fn unlock(self: *@This()) void {
        std.debug.assert(std.c.pthread_mutex_unlock(&self.mutex) == .SUCCESS);
    }

    pub inline fn deinit(self: *@This()) void {
        std.debug.assert(std.c.pthread_mutex_destroy(&self.mutex) == .SUCCESS);
    }
} else struct {
    state: std.atomic.Value(u32) = .init(0),

    pub inline fn lock(self: *@This()) void {
        spinLockAcquire(&self.state);
    }

    pub inline fn unlock(self: *@This()) void {
        spinLockRelease(&self.state);
    }

    pub inline fn deinit(_: *@This()) void {}
};

// Weak-slot tracing is collector scratch state, not heap policy. Serialize it
// with one process-wide lock so independent heaps created/destroyed on parallel
// threads do not expose allocator address reuse to ThreadSanitizer as two
// different per-heap mutexes protecting the same scratch page.
pub var global_weak_lock: WeakLock = .{};
