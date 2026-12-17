//! Optional drop-in profiler helper over `CollectionPhaseBoundary`.
//! Keeps the generic `Heap` completely clock-free while giving embedders
//! ready-to-use per-phase durations, pause maxima, and cycle counts.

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
    total_pause_ns: u64 = 0,
};

pub fn monotonicNowNs() u64 {
    if (comptime builtin.link_libc and switch (builtin.os.tag) {
        .linux, .macos, .ios, .tvos, .watchos, .visionos, .freebsd, .netbsd, .openbsd, .dragonfly => true,
        else => false,
    }) {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
        return @intCast(@as(u128, @intCast(ts.sec)) * std.time.ns_per_s + @as(u128, @intCast(ts.nsec)));
    }
    return 0;
}

pub const PhaseTracker = struct {
    now_fn: *const fn () u64 = monotonicNowNs,
    cycle_start_ns: u64 = 0,
    phase_start_ns: u64 = 0,
    in_cycle: bool = false,
    summary: PhaseSummary = .{},

    pub fn init(now_fn: ?*const fn () u64) PhaseTracker {
        return .{ .now_fn = now_fn orelse monotonicNowNs };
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
                    self.summary.total_pause_ns +|= pause;
                    self.summary.full_count += 1;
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
                    self.summary.total_pause_ns +|= pause;
                    self.summary.minor_count += 1;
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
                    self.in_cycle = false;
                }
            },
        }
    }

    pub fn snapshot(self: *const PhaseTracker) PhaseSummary {
        return self.summary;
    }

    pub fn reset(self: *PhaseTracker) void {
        self.summary = .{};
        self.in_cycle = false;
        self.cycle_start_ns = 0;
        self.phase_start_ns = 0;
    }
};
