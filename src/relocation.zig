//! Relocation plan types and old→new address resolver for stop-the-world
//! compaction and moving nursery collection.

const std = @import("std");
const StableCellId = @import("sync.zig").StableCellId;

pub const RelocationState = enum {
    reserved,
    copied,
    rewritten,
};

pub const ForwardingEntry = struct {
    new_payload: *anyopaque,
    id: StableCellId,
};

pub fn RelocationRecord(comptime Kind: type) type {
    return struct {
        id: StableCellId,
        kind: Kind,
        size: usize,
        old_payload: *anyopaque,
        new_payload: *anyopaque,
        state: RelocationState = .reserved,
    };
}

/// Infallible old→new resolver handed to binding rewrite hooks after every
/// destination has been reserved. Cells absent from the plan are pinned and
/// retain their address. Dead weak targets have already been cleared before
/// relocation begins, so every non-null weak target follows the same mapping.
pub fn RelocationVisitor(comptime Kind: type) type {
    return struct {
        const Record = RelocationRecord(Kind);
        records: []const Record,
        forwarding: *const std.AutoHashMapUnmanaged(usize, ForwardingEntry),
        min_old: usize = 0,
        max_old: usize = std.math.maxInt(usize),

        pub inline fn resolve(self: *const @This(), old_payload: *anyopaque) *anyopaque {
            const addr = @intFromPtr(old_payload);
            if (addr < self.min_old or addr > self.max_old) return old_payload;
            const entry = self.forwarding.get(addr) orelse return old_payload;
            return entry.new_payload;
        }

        /// Typed convenience wrapper over `resolve` avoiding manual `@ptrCast/@alignCast`.
        pub inline fn resolveTyped(self: *const @This(), comptime T: type, old_payload: *T) *T {
            return @ptrCast(@alignCast(self.resolve(@ptrCast(old_payload))));
        }

        /// Rewrite an optional typed pointer slot in-place if non-null.
        pub inline fn resolveSlot(self: *const @This(), comptime T: type, slot: *?*T) void {
            if (slot.*) |p| slot.* = self.resolveTyped(T, p);
        }

        /// Rewrite a contiguous slice of optional typed pointers in-place.
        pub fn resolveSlice(self: *const @This(), comptime T: type, slice: []?*T) void {
            for (slice) |*slot| {
                if (slot.*) |p| slot.* = self.resolveTyped(T, p);
            }
        }

        pub inline fn moved(self: *const @This(), old_payload: *anyopaque) bool {
            const addr = @intFromPtr(old_payload);
            if (addr < self.min_old or addr > self.max_old) return false;
            return self.forwarding.contains(addr);
        }

        pub fn stableId(self: *const @This(), old_payload: *anyopaque) ?StableCellId {
            const addr = @intFromPtr(old_payload);
            if (addr < self.min_old or addr > self.max_old) return null;
            const entry = self.forwarding.get(addr) orelse return null;
            return entry.id;
        }
    };
}
