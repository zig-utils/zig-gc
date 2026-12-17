//! Precise, relocatable GC root containers:
//!   - `RootStack` / `RootNode` / `RootHandle(T)` / `RootArray(N)`:
//!     zero-allocation intrusive stack-frame roots popped in LIFO order.
//!   - `GlobalRoots` / `GlobalHandle(T)`:
//!     persistent, out-of-order generational handle table for roots that
//!     outlive a stack frame (native structs, closures, host callbacks).
//!
//! Forwarding `traceRoots`, `relocateRoots`, and `verifyRelocationRoots` to
//! these containers keeps roots alive and updates their pointers in-place
//! automatically across compaction and moving nursery collections.

const std = @import("std");

pub const RootNode = struct {
    ptr: ?*anyopaque = null,
    prev: ?*RootNode = null,
};

pub const RootSliceNode = struct {
    ptrs: []?*anyopaque,
    prev: ?*RootSliceNode = null,
};

pub fn RootHandle(comptime T: type) type {
    return struct {
        stack: *RootStack,
        node: *RootNode,

        pub inline fn get(self: @This()) ?*T {
            const p = self.node.ptr orelse return null;
            return @ptrCast(@alignCast(p));
        }

        pub inline fn isNull(self: @This()) bool {
            return self.node.ptr == null;
        }

        pub inline fn set(self: @This(), value: ?*T) void {
            self.node.ptr = if (value) |v| @ptrCast(v) else null;
        }

        pub inline fn pop(self: @This()) void {
            std.debug.assert(self.stack.top == self.node);
            self.stack.top = self.node.prev;
            self.node.prev = null;
        }
    };
}

/// Stack-allocated batch of `N` relocatable root slots linked onto a
/// `RootStack` with a single list node (amortizing push/pop and enabling
/// prefetching `v.markSlice` during root tracing).
pub fn RootArray(comptime N: usize) type {
    return struct {
        slots: [N]?*anyopaque = @splat(null),
        node: RootSliceNode = .{ .ptrs = &.{} },
        stack: ?*RootStack = null,

        pub inline fn get(self: *const @This(), comptime T: type, index: usize) ?*T {
            const p = self.slots[index] orelse return null;
            return @ptrCast(@alignCast(p));
        }

        pub inline fn set(self: *@This(), comptime T: type, index: usize, value: ?*T) void {
            self.slots[index] = if (value) |v| @ptrCast(v) else null;
        }

        pub inline fn pop(self: *@This()) void {
            const s = self.stack.?;
            std.debug.assert(s.top_slice == &self.node);
            s.top_slice = self.node.prev;
            self.node.prev = null;
            self.stack = null;
        }
    };
}

pub const RootStack = struct {
    top: ?*RootNode = null,
    top_slice: ?*RootSliceNode = null,

    /// Push a stack-allocated `node` holding `value` onto the root chain.
    /// Caller must call `handle.pop()` in strict LIFO order (`defer handle.pop();`).
    pub inline fn push(self: *RootStack, comptime T: type, node: *RootNode, value: ?*T) RootHandle(T) {
        node.* = .{
            .ptr = if (value) |v| @ptrCast(v) else null,
            .prev = self.top,
        };
        self.top = node;
        return .{ .stack = self, .node = node };
    }

    /// Push a stack-allocated `RootArray(N)` onto the slice-root chain.
    /// Caller must call `array.pop()` in LIFO order relative to other slice pushes.
    pub inline fn pushArray(self: *RootStack, comptime N: usize, array: *RootArray(N)) void {
        array.node = .{
            .ptrs = &array.slots,
            .prev = self.top_slice,
        };
        array.stack = self;
        self.top_slice = &array.node;
    }

    pub fn traceRoots(self: *const RootStack, v: anytype) void {
        var cur = self.top;
        while (cur) |node| : (cur = node.prev) {
            if (node.ptr) |p| v.markNonNull(p);
        }
        var scur = self.top_slice;
        while (scur) |snode| : (scur = snode.prev) {
            v.markSlice(snode.ptrs);
        }
    }

    pub fn relocateRoots(self: *RootStack, v: anytype) void {
        var cur = self.top;
        while (cur) |node| : (cur = node.prev) {
            if (node.ptr) |p| node.ptr = v.resolve(p);
        }
        var scur = self.top_slice;
        while (scur) |snode| : (scur = snode.prev) {
            for (snode.ptrs) |*slot| {
                if (slot.*) |p| slot.* = v.resolve(p);
            }
        }
    }

    pub fn verifyRelocationRoots(self: *const RootStack, v: anytype) void {
        var cur = self.top;
        while (cur) |node| : (cur = node.prev) {
            if (node.ptr) |p| std.debug.assert(!v.moved(p));
        }
        var scur = self.top_slice;
        while (scur) |snode| : (scur = snode.prev) {
            for (snode.ptrs) |slot| {
                if (slot) |p| std.debug.assert(!v.moved(p));
            }
        }
    }

    pub fn depth(self: *const RootStack) usize {
        var count: usize = 0;
        var cur = self.top;
        while (cur) |node| : (cur = node.prev) count += 1;
        var scur = self.top_slice;
        while (scur) |snode| : (scur = snode.prev) count += snode.ptrs.len;
        return count;
    }
};

/// Generational handle into a `GlobalRoots` table. Valid until `remove()`.
pub fn GlobalHandle(comptime T: type) type {
    return struct {
        pub const Target = T;
        index: u32,
        generation: u32,
    };
}

/// Persistent, out-of-order, relocatable GC root table for host references
/// whose lifetimes are not nested with stack frames.
pub const GlobalRoots = struct {
    const Slot = struct {
        ptr: ?*anyopaque = null,
        generation: u32 = 1,
        alive: bool = false,
        next_free: ?u32 = null,
    };

    slots: std.ArrayListUnmanaged(Slot) = .empty,
    free_head: ?u32 = null,
    live_count: usize = 0,

    pub fn deinit(self: *GlobalRoots, allocator: std.mem.Allocator) void {
        self.slots.deinit(allocator);
        self.slots = .empty;
        self.free_head = null;
        self.live_count = 0;
    }

    pub fn add(
        self: *GlobalRoots,
        allocator: std.mem.Allocator,
        comptime T: type,
        value: ?*T,
    ) error{OutOfMemory}!GlobalHandle(T) {
        const raw: ?*anyopaque = if (value) |v| @ptrCast(v) else null;
        if (self.free_head) |idx| {
            const slot = &self.slots.items[idx];
            self.free_head = slot.next_free;
            slot.ptr = raw;
            slot.alive = true;
            slot.next_free = null;
            self.live_count += 1;
            return .{ .index = idx, .generation = slot.generation };
        }
        const idx = std.math.cast(u32, self.slots.items.len) orelse return error.OutOfMemory;
        try self.slots.append(allocator, .{
            .ptr = raw,
            .generation = 1,
            .alive = true,
        });
        self.live_count += 1;
        return .{ .index = idx, .generation = 1 };
    }

    pub fn get(self: *const GlobalRoots, comptime T: type, handle: GlobalHandle(T)) ?*T {
        const slot = &self.slots.items[handle.index];
        std.debug.assert(slot.alive and slot.generation == handle.generation);
        const p = slot.ptr orelse return null;
        return @ptrCast(@alignCast(p));
    }

    pub fn set(self: *GlobalRoots, comptime T: type, handle: GlobalHandle(T), value: ?*T) void {
        const slot = &self.slots.items[handle.index];
        std.debug.assert(slot.alive and slot.generation == handle.generation);
        slot.ptr = if (value) |v| @ptrCast(v) else null;
    }

    pub fn remove(self: *GlobalRoots, comptime T: type, handle: GlobalHandle(T)) void {
        const slot = &self.slots.items[handle.index];
        std.debug.assert(slot.alive and slot.generation == handle.generation);
        slot.ptr = null;
        slot.alive = false;
        slot.generation +%= 1;
        if (slot.generation == 0) slot.generation = 1;
        slot.next_free = self.free_head;
        self.free_head = handle.index;
        self.live_count -= 1;
    }

    pub fn count(self: *const GlobalRoots) usize {
        return self.live_count;
    }

    pub fn traceRoots(self: *const GlobalRoots, v: anytype) void {
        for (self.slots.items) |slot| {
            if (slot.alive) {
                if (slot.ptr) |p| v.markNonNull(p);
            }
        }
    }

    pub fn relocateRoots(self: *GlobalRoots, v: anytype) void {
        for (self.slots.items) |*slot| {
            if (slot.alive) {
                if (slot.ptr) |p| slot.ptr = v.resolve(p);
            }
        }
    }

    pub fn verifyRelocationRoots(self: *const GlobalRoots, v: anytype) void {
        for (self.slots.items) |slot| {
            if (slot.alive) {
                if (slot.ptr) |p| std.debug.assert(!v.moved(p));
            }
        }
    }
};
