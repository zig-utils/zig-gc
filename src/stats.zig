//! Optional drop-in profiler helper over `CollectionPhaseBoundary`.
//! Keeps the generic `Heap` completely clock-free while giving embedders
//! ready-to-use per-phase durations, full/minor pause maxima, and allocation-free
//! recent pause percentiles (`p50`, `p95`, `p99`).

const std = @import("std");
const builtin = @import("builtin");
const CollectionPhaseBoundary = @import("heap.zig").CollectionPhaseBoundary;

pub const PhaseSummary = struct {
    full_count: usize = 0,
    minor_count: usize = 0,
    abort_count: usize = 0,
    full_prepare_ns: u64 = 0,
    full_trace_ns: u64 = 0,
    full_sweep_ns: u64 = 0,
    full_post_sweep_ns: u64 = 0,
    minor_prepare_ns: u64 = 0,
    minor_trace_ns: u64 = 0,
    minor_sweep_ns: u64 = 0,
    minor_post_sweep_ns: u64 = 0,
    last_pause_ns: u64 = 0,
    max_pause_ns: u64 = 0,
    max_full_pause_ns: u64 = 0,
    max_minor_pause_ns: u64 = 0,
    total_pause_ns: u64 = 0,
};

pub fn monotonicNowNs() u64 {
    if (comptime builtin.os.tag == .linux and !builtin.link_libc) {
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        return @intCast(@as(u128, @intCast(ts.sec)) * std.time.ns_per_s + @as(u128, @intCast(ts.nsec)));
    }
    if (comptime builtin.link_libc and switch (builtin.os.tag) {
        .linux, .macos, .ios, .tvos, .watchos, .visionos, .freebsd, .netbsd, .openbsd, .dragonfly => true,
        else => false,
    }) {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
        return @intCast(@as(u128, @intCast(ts.sec)) * std.time.ns_per_s + @as(u128, @intCast(ts.nsec)));
    }
    if (comptime builtin.os.tag == .windows) {
        if (comptime @hasDecl(std.os.windows, "QueryPerformanceCounter") and
            @hasDecl(std.os.windows, "QueryPerformanceFrequency"))
        {
            const qpc: u128 = @intCast(std.os.windows.QueryPerformanceCounter());
            const freq: u128 = @intCast(std.os.windows.QueryPerformanceFrequency());
            if (freq != 0) return @intCast((qpc * std.time.ns_per_s) / freq);
        }
    }
    return 0;
}

pub const PhaseTracker = struct {
    pub const recent_window = 64;

    now_fn: *const fn () u64 = monotonicNowNs,
    cycle_start_ns: u64 = 0,
    phase_start_ns: u64 = 0,
    in_cycle: bool = false,
    summary: PhaseSummary = .{},
    recent_pauses: [recent_window]u64 = @splat(0),
    recent_count: usize = 0,
    recent_head: usize = 0,

    pub fn init(now_fn: ?*const fn () u64) PhaseTracker {
        return .{ .now_fn = now_fn orelse monotonicNowNs };
    }

    inline fn recordPauseSample(self: *PhaseTracker, pause: u64) void {
        self.recent_pauses[self.recent_head] = pause;
        self.recent_head = (self.recent_head + 1) % recent_window;
        if (self.recent_count < recent_window) self.recent_count += 1;
    }

    pub fn record(self: *PhaseTracker, boundary: CollectionPhaseBoundary) void {
        const now = self.now_fn();
        switch (boundary) {
            .full_prepare_begin, .minor_prepare_begin => {
                self.cycle_start_ns = now;
                self.phase_start_ns = now;
                self.in_cycle = true;
            },
            .full_trace_begin => {
                if (self.in_cycle) self.summary.full_prepare_ns +|= now -| self.phase_start_ns;
                self.phase_start_ns = now;
            },
            .full_sweep_begin => {
                if (self.in_cycle) self.summary.full_trace_ns +|= now -| self.phase_start_ns;
                self.phase_start_ns = now;
            },
            .full_sweep_end => {
                if (self.in_cycle) self.summary.full_sweep_ns +|= now -| self.phase_start_ns;
                self.phase_start_ns = now;
            },
            .full_post_sweep_end => {
                if (self.in_cycle) {
                    self.summary.full_post_sweep_ns +|= now -| self.phase_start_ns;
                    const pause = now -| self.cycle_start_ns;
                    self.summary.last_pause_ns = pause;
                    self.summary.max_pause_ns = @max(self.summary.max_pause_ns, pause);
                    self.summary.max_full_pause_ns = @max(self.summary.max_full_pause_ns, pause);
                    self.summary.total_pause_ns +|= pause;
                    self.summary.full_count += 1;
                    self.recordPauseSample(pause);
                    self.in_cycle = false;
                }
            },
            .minor_trace_begin => {
                if (self.in_cycle) self.summary.minor_prepare_ns +|= now -| self.phase_start_ns;
                self.phase_start_ns = now;
            },
            .minor_sweep_begin => {
                if (self.in_cycle) self.summary.minor_trace_ns +|= now -| self.phase_start_ns;
                self.phase_start_ns = now;
            },
            .minor_sweep_end => {
                if (self.in_cycle) self.summary.minor_sweep_ns +|= now -| self.phase_start_ns;
                self.phase_start_ns = now;
            },
            .minor_post_sweep_end => {
                if (self.in_cycle) {
                    self.summary.minor_post_sweep_ns +|= now -| self.phase_start_ns;
                    const pause = now -| self.cycle_start_ns;
                    self.summary.last_pause_ns = pause;
                    self.summary.max_pause_ns = @max(self.summary.max_pause_ns, pause);
                    self.summary.max_minor_pause_ns = @max(self.summary.max_minor_pause_ns, pause);
                    self.summary.total_pause_ns +|= pause;
                    self.summary.minor_count += 1;
                    self.recordPauseSample(pause);
                    self.in_cycle = false;
                }
            },
            .full_abort, .minor_abort => {
                if (self.in_cycle) {
                    const pause = now -| self.cycle_start_ns;
                    self.summary.last_pause_ns = pause;
                    self.summary.max_pause_ns = @max(self.summary.max_pause_ns, pause);
                    self.summary.total_pause_ns +|= pause;
                    self.summary.abort_count += 1;
                    self.recordPauseSample(pause);
                    self.in_cycle = false;
                }
            },
        }
    }

    /// Compute an allocation-free pause percentile (`pct` in `0..100`, e.g.
    /// `50`, `95`, `99`) over the most recent `recent_window` completed cycles.
    pub fn percentilePauseNs(self: *const PhaseTracker, pct: u8) u64 {
        const n = self.recent_count;
        if (n == 0) return 0;
        var sorted: [recent_window]u64 = undefined;
        @memcpy(sorted[0..n], self.recent_pauses[0..n]);
        // Insertion sort on <= 64 samples — zero heap allocation.
        var i: usize = 1;
        while (i < n) : (i += 1) {
            const key = sorted[i];
            var j = i;
            while (j > 0 and sorted[j - 1] > key) : (j -= 1) {
                sorted[j] = sorted[j - 1];
            }
            sorted[j] = key;
        }
        const clamped: usize = @min(pct, 100);
        const idx = if (clamped == 0) 0 else ((clamped * n + 99) / 100) - 1;
        return sorted[@min(idx, n - 1)];
    }

    pub fn snapshot(self: *const PhaseTracker) PhaseSummary {
        return self.summary;
    }

    pub fn reset(self: *PhaseTracker) void {
        self.summary = .{};
        self.in_cycle = false;
        self.cycle_start_ns = 0;
        self.phase_start_ns = 0;
        self.recent_count = 0;
        self.recent_head = 0;
    }
};
