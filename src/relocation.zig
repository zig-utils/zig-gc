//! Relocation plan types and old→new address resolver for stop-the-world
//! compaction and moving nursery collection.

const std = @import("std");
const StableCellId = @import("sync.zig").StableCellId;

pub const RelocationState = enum {
    reserved,
    copied,
    rewritten,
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
        index: *const std.AutoHashMapUnmanaged(usize, usize),
        min_old: usize = 0,
        max_old: usize = std.math.maxInt(usize),

        pub fn resolve(self: *const @This(), old_payload: *anyopaque) *anyopaque {
            const addr = @intFromPtr(old_payload);
            if (addr < self.min_old or addr > self.max_old) return old_payload;
            const record_index = self.index.get(addr) orelse return old_payload;
            const record = &self.records[record_index];
            std.debug.assert(record.old_payload == old_payload);
            return record.new_payload;
        }

        pub fn moved(self: *const @This(), old_payload: *anyopaque) bool {
            const addr = @intFromPtr(old_payload);
            if (addr < self.min_old or addr > self.max_old) return false;
            return self.index.contains(addr);
        }

        pub fn stableId(self: *const @This(), old_payload: *anyopaque) ?StableCellId {
            const addr = @intFromPtr(old_payload);
            if (addr < self.min_old or addr > self.max_old) return null;
            const record_index = self.index.get(addr) orelse return null;
            return self.records[record_index].id;
        }
    };
}
