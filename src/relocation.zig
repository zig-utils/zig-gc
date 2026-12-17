//! Relocation plan types and old→new address resolver for stop-the-world
//! compaction and moving nursery collection.

const std = @import("std");
const StableCellId = @import("sync.zig").StableCellId;

/// Sentinel written to `old_header.magic` after the cell has been copied to
/// `new_header`, signaling that `old_header.stable_id` holds the forwarded
/// `new_payload` address for O(1) zero-hash pointer resolution during rewrite.
pub const forwarded_magic: u64 = 0x7a67_6763_6677_6421;

pub const InlineForwardHeader = extern struct {
    magic: u64,
    forwarded_payload: u64,
};

pub const RelocationState = enum(u8) {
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
        old_payload: *anyopaque,
        new_payload: *anyopaque,
        id: StableCellId,
        size: u32,
        kind: Kind,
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
        forwarding: ?*const std.AutoHashMapUnmanaged(usize, ForwardingEntry) = null,
        header_stride: usize = 32,
        use_inline_forwarding: bool = false,
        min_old: usize = 0,
        max_old: usize = std.math.maxInt(usize),

        pub inline fn resolve(self: *const @This(), old_payload: *anyopaque) *anyopaque {
            const addr = @intFromPtr(old_payload);
            if (addr < self.min_old or addr > self.max_old) return old_payload;
            if (self.use_inline_forwarding) {
                const fwd: *const InlineForwardHeader = @ptrFromInt(addr - self.header_stride);
                if (fwd.magic == forwarded_magic)
                    return @ptrFromInt(@as(usize, @intCast(fwd.forwarded_payload)));
                return old_payload;
            }
            const entry = self.forwarding.?.get(addr) orelse return old_payload;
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
            if (self.use_inline_forwarding) {
                const fwd: *const InlineForwardHeader = @ptrFromInt(addr - self.header_stride);
                return fwd.magic == forwarded_magic;
            }
            return self.forwarding.?.contains(addr);
        }

        pub fn stableId(self: *const @This(), old_payload: *anyopaque) ?StableCellId {
            const addr = @intFromPtr(old_payload);
            if (addr < self.min_old or addr > self.max_old) return null;
            if (self.use_inline_forwarding) {
                const fwd: *const InlineForwardHeader = @ptrFromInt(addr - self.header_stride);
                if (fwd.magic != forwarded_magic) return null;
                const new_hdr: *const InlineForwardHeader = @ptrFromInt(@as(usize, @intCast(fwd.forwarded_payload)) - self.header_stride);
                return .init(new_hdr.forwarded_payload);
            }
            const entry = self.forwarding.?.get(addr) orelse return null;
            return entry.id;
        }
    };
}
