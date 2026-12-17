//! Zero-allocation intrusive stack of precise, relocatable GC root handles.
//! Embedders place a `RootNode` on the Zig stack, push it onto a `RootStack`
//! with `defer handle.pop();`, and forward `traceRoots`, `relocateRoots`, and
//! `verifyRelocationRoots` to the stack. When compaction or moving nursery GC
//! relocates a cell, the handle's pointer is updated in-place automatically.

const std = @import("std");

pub const RootNode = struct {
    ptr: ?*anyopaque = null,
    prev: ?*RootNode = null,
};

pub fn RootHandle(comptime T: type) type {
    return struct {
        stack: *RootStack,
        node: *RootNode,

        pub inline fn get(self: @This()) ?*T {
            const p = self.node.ptr orelse return null;
            return @ptrCast(@alignCast(p));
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

pub const RootStack = struct {
    top: ?*RootNode = null,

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

    pub fn traceRoots(self: *const RootStack, v: anytype) void {
        var cur = self.top;
        while (cur) |node| : (cur = node.prev) {
            v.mark(node.ptr);
        }
    }

    pub fn relocateRoots(self: *RootStack, v: anytype) void {
        var cur = self.top;
        while (cur) |node| : (cur = node.prev) {
            if (node.ptr) |p| node.ptr = v.resolve(p);
        }
    }

    pub fn verifyRelocationRoots(self: *const RootStack, v: anytype) void {
        var cur = self.top;
        while (cur) |node| : (cur = node.prev) {
            if (node.ptr) |p| std.debug.assert(!v.moved(p));
        }
    }

    pub fn depth(self: *const RootStack) usize {
        var count: usize = 0;
        var cur = self.top;
        while (cur) |node| : (cur = node.prev) count += 1;
        return count;
    }
};
