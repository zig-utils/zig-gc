//! Optional reusable size-class slab pool implementing `zig-gc`'s complete
//! owned-storage fast-path contract:
//!   - 64 KiB aligned chunks for O(1) bitmask chunk lookup (`addr & ~0xFFFF`)
//!   - Safe wild-pointer rejection via `chunk_map` (never dereferences foreign memory)
//!   - Separate `alloc_bitmap` and `live_bitmap` so unpublished reservations stay
//!     hidden from `ownsCellAllocation`, `classifyConservativeInterior`, and
//!     `ownedCellIterator` until explicitly published
//!   - Fast `@ctz` bitmap allocation, batch allocation/publication/release,
//!     relocation reserve/release/commit, and automatic empty-chunk reclamation.

const std = @import("std");
const sync = @import("sync.zig");
const InteriorOwnership = @import("heap.zig").InteriorOwnership;

pub const SlabPool = struct {
    pub const chunk_size: usize = 64 * 1024;
    const chunk_mask: usize = chunk_size - 1;
    const chunk_alignment: std.mem.Alignment = std.mem.Alignment.fromByteUnits(chunk_size);

    pub const size_classes = [_]usize{
        32,  48,  64,  80,  96,  112, 128,  160,
        192, 256, 320, 384, 512, 768, 1024,
    };
    pub const max_slab_bytes: usize = size_classes[size_classes.len - 1];
    const max_slots_per_chunk: usize = chunk_size / size_classes[0]; // 2048
    const max_bitmap_words: usize = (max_slots_per_chunk + 63) / 64; // 32

    const Chunk = struct {
        data: [*]align(chunk_size) u8,
        class_index: u8,
        slot_size: u16,
        slot_count: u16,
        word_count: u16,
        free_hint: u16 = 0,
        allocated_count: u16 = 0,
        alloc_bitmap: [max_bitmap_words]u64 = @splat(0),
        live_bitmap: [max_bitmap_words]u64 = @splat(0),
        next_in_class: ?*Chunk = null,
        prev_in_class: ?*Chunk = null,
        next_all: ?*Chunk = null,
        prev_all: ?*Chunk = null,

        inline fn slotAddress(self: *const Chunk, index: usize) *anyopaque {
            return @ptrCast(self.data + index * self.slot_size);
        }

        inline fn validMaskForWord(self: *const Chunk, word_index: usize) u64 {
            const bit_base = word_index * 64;
            const remaining = self.slot_count - bit_base;
            if (remaining >= 64) return std.math.maxInt(u64);
            return (@as(u64, 1) << @intCast(remaining)) - 1;
        }

        fn reserveSlot(self: *Chunk) ?*anyopaque {
            if (self.allocated_count >= self.slot_count) return null;
            var w: usize = self.free_hint;
            var scanned: usize = 0;
            while (scanned < self.word_count) : (scanned += 1) {
                const valid = self.validMaskForWord(w);
                const free_bits = (~self.alloc_bitmap[w]) & valid;
                if (free_bits != 0) {
                    const bit: u6 = @intCast(@ctz(free_bits));
                    self.alloc_bitmap[w] |= (@as(u64, 1) << bit);
                    self.allocated_count += 1;
                    self.free_hint = @intCast(w);
                    return self.slotAddress(w * 64 + bit);
                }
                w += 1;
                if (w == self.word_count) w = 0;
            }
            return null;
        }

        fn reserveBatch(self: *Chunk, out: []*anyopaque) usize {
            if (self.allocated_count >= self.slot_count or out.len == 0) return 0;
            var filled: usize = 0;
            var w: usize = self.free_hint;
            var scanned: usize = 0;
            while (scanned < self.word_count and filled < out.len) : (scanned += 1) {
                const valid = self.validMaskForWord(w);
                var free_bits = (~self.alloc_bitmap[w]) & valid;
                while (free_bits != 0 and filled < out.len) {
                    const bit: u6 = @intCast(@ctz(free_bits));
                    const mask = @as(u64, 1) << bit;
                    self.alloc_bitmap[w] |= mask;
                    free_bits &= ~mask;
                    out[filled] = self.slotAddress(w * 64 + bit);
                    filled += 1;
                }
                if (filled == out.len) {
                    self.free_hint = @intCast(w);
                    break;
                }
                w += 1;
                if (w == self.word_count) w = 0;
            }
            self.allocated_count += @intCast(filled);
            return filled;
        }

        inline fn slotIndexOfExact(self: *const Chunk, addr: usize) ?usize {
            const base = @intFromPtr(self.data);
            const offset = addr - base;
            if (offset % self.slot_size != 0) return null;
            const index = offset / self.slot_size;
            return if (index < self.slot_count) index else null;
        }

        inline fn slotIndexOfInterior(self: *const Chunk, addr: usize) ?usize {
            const base = @intFromPtr(self.data);
            const offset = addr - base;
            const index = offset / self.slot_size;
            return if (index < self.slot_count) index else null;
        }

        inline fn isLive(self: *const Chunk, index: usize) bool {
            const w = index >> 6;
            const bit: u6 = @intCast(index & 63);
            return (self.live_bitmap[w] & (@as(u64, 1) << bit)) != 0;
        }

        inline fn setLive(self: *Chunk, index: usize, live: bool) void {
            const w = index >> 6;
            const bit: u6 = @intCast(index & 63);
            const mask = @as(u64, 1) << bit;
            if (live) self.live_bitmap[w] |= mask else self.live_bitmap[w] &= ~mask;
        }

        inline fn releaseSlot(self: *Chunk, index: usize) void {
            const w = index >> 6;
            const bit: u6 = @intCast(index & 63);
            const mask = @as(u64, 1) << bit;
            std.debug.assert((self.alloc_bitmap[w] & mask) != 0);
            self.alloc_bitmap[w] &= ~mask;
            self.live_bitmap[w] &= ~mask;
            self.allocated_count -= 1;
            if (w < self.free_hint) self.free_hint = @intCast(w);
        }
    };

    pub const Iterator = struct {
        chunk: ?*Chunk,
        word_index: usize = 0,
        pending_bits: u64 = 0,

        pub fn next(self: *Iterator) ?*anyopaque {
            while (true) {
                if (self.pending_bits != 0) {
                    const bit: u6 = @intCast(@ctz(self.pending_bits));
                    self.pending_bits &= self.pending_bits - 1;
                    const c = self.chunk.?;
                    return c.slotAddress((self.word_index - 1) * 64 + bit);
                }
                const c = self.chunk orelse return null;
                if (self.word_index < c.word_count) {
                    const bits = c.live_bitmap[self.word_index];
                    self.word_index += 1;
                    if (bits != 0) self.pending_bits = bits;
                } else {
                    self.chunk = c.next_all;
                    self.word_index = 0;
                }
            }
        }
    };

    backing: std.mem.Allocator,
    lock: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    classes: [size_classes.len]?*Chunk = @splat(null),
    class_chunk_counts: [size_classes.len]usize = @splat(0),
    all_chunks: ?*Chunk = null,
    chunk_map: std.AutoHashMapUnmanaged(usize, *Chunk) = .empty,
    chunk_count: usize = 0,

    pub fn init(backing: std.mem.Allocator) SlabPool {
        return .{ .backing = backing };
    }

    pub fn deinit(self: *SlabPool) void {
        sync.spinLockAcquire(&self.lock);
        defer sync.spinLockRelease(&self.lock);
        var cursor = self.all_chunks;
        while (cursor) |chunk| {
            const next = chunk.next_all;
            const raw: []align(chunk_size) u8 = chunk.data[0..chunk_size];
            self.backing.free(raw);
            self.backing.destroy(chunk);
            cursor = next;
        }
        self.all_chunks = null;
        self.classes = @splat(null);
        self.class_chunk_counts = @splat(0);
        self.chunk_map.deinit(self.backing);
        self.chunk_map = .empty;
        self.chunk_count = 0;
    }

    pub fn sizeClassIndex(total: usize) ?usize {
        if (total == 0 or total > max_slab_bytes) return null;
        inline for (size_classes, 0..) |sc, i| {
            if (total <= sc) return i;
        }
        return null;
    }

    pub fn usesOwnedCellStorage(self: *const SlabPool, total: usize) bool {
        _ = self;
        return sizeClassIndex(total) != null;
    }

    pub fn ownsCellAllocation(self: *SlabPool, allocation: *anyopaque) bool {
        const addr = @intFromPtr(allocation);
        const base = addr & ~chunk_mask;
        sync.spinLockAcquire(&self.lock);
        defer sync.spinLockRelease(&self.lock);
        const chunk = self.chunk_map.get(base) orelse return false;
        const index = chunk.slotIndexOfExact(addr) orelse return false;
        return chunk.isLive(index);
    }

    pub fn classifyConservativeInterior(self: *SlabPool, address: usize) InteriorOwnership {
        const base = address & ~chunk_mask;
        sync.spinLockAcquire(&self.lock);
        defer sync.spinLockRelease(&self.lock);
        const chunk = self.chunk_map.get(base) orelse return .outside;
        const index = chunk.slotIndexOfInterior(address) orelse return .owned_empty;
        if (!chunk.isLive(index)) return .owned_empty;
        return .{ .allocation = chunk.slotAddress(index) };
    }

    pub fn ownedCellIterator(self: *SlabPool) Iterator {
        return .{ .chunk = self.all_chunks };
    }

    fn allocChunkLocked(self: *SlabPool, class_index: usize) ?*Chunk {
        const raw = self.backing.alignedAlloc(u8, chunk_alignment, chunk_size) catch return null;
        const chunk = self.backing.create(Chunk) catch {
            self.backing.free(raw);
            return null;
        };
        const slot_size: u16 = @intCast(size_classes[class_index]);
        const slot_count: u16 = @intCast(chunk_size / size_classes[class_index]);
        const word_count: u16 = @intCast((slot_count + 63) / 64);
        chunk.* = .{
            .data = raw.ptr,
            .class_index = @intCast(class_index),
            .slot_size = slot_size,
            .slot_count = slot_count,
            .word_count = word_count,
            .next_in_class = self.classes[class_index],
            .next_all = self.all_chunks,
        };
        self.chunk_map.put(self.backing, @intFromPtr(raw.ptr), chunk) catch {
            self.backing.destroy(chunk);
            self.backing.free(raw);
            return null;
        };
        if (self.classes[class_index]) |head| head.prev_in_class = chunk;
        self.classes[class_index] = chunk;
        self.class_chunk_counts[class_index] += 1;
        if (self.all_chunks) |head| head.prev_all = chunk;
        self.all_chunks = chunk;
        self.chunk_count += 1;
        return chunk;
    }

    fn reclaimEmptyChunkLocked(self: *SlabPool, chunk: *Chunk) void {
        const ci: usize = chunk.class_index;
        // Keep one warm chunk per active size class to avoid thrashing on
        // repeated allocate/sweep bursts.
        if (self.class_chunk_counts[ci] <= 1) return;
        if (chunk.prev_in_class) |p| p.next_in_class = chunk.next_in_class else self.classes[ci] = chunk.next_in_class;
        if (chunk.next_in_class) |n| n.prev_in_class = chunk.prev_in_class;
        if (chunk.prev_all) |p| p.next_all = chunk.next_all else self.all_chunks = chunk.next_all;
        if (chunk.next_all) |n| n.prev_all = chunk.prev_all;
        _ = self.chunk_map.remove(@intFromPtr(chunk.data));
        self.class_chunk_counts[ci] -= 1;
        self.chunk_count -= 1;
        const raw: []align(chunk_size) u8 = chunk.data[0..chunk_size];
        self.backing.free(raw);
        self.backing.destroy(chunk);
    }

    fn reserveOneLocked(self: *SlabPool, class_index: usize) ?*anyopaque {
        var cursor = self.classes[class_index];
        while (cursor) |chunk| : (cursor = chunk.next_in_class) {
            if (chunk.reserveSlot()) |ptr| return ptr;
        }
        const fresh = self.allocChunkLocked(class_index) orelse return null;
        return fresh.reserveSlot();
    }

    pub fn allocateCellBatch(self: *SlabPool, total: usize, out: []*anyopaque) usize {
        const class_index = sizeClassIndex(total) orelse return 0;
        sync.spinLockAcquire(&self.lock);
        defer sync.spinLockRelease(&self.lock);
        var filled: usize = 0;
        var cursor = self.classes[class_index];
        while (cursor) |chunk| : (cursor = chunk.next_in_class) {
            filled += chunk.reserveBatch(out[filled..]);
            if (filled == out.len) return filled;
        }
        while (filled < out.len) {
            const fresh = self.allocChunkLocked(class_index) orelse break;
            filled += fresh.reserveBatch(out[filled..]);
        }
        return filled;
    }

    pub fn publishCellAllocation(self: *SlabPool, allocation: *anyopaque, total: usize) void {
        _ = total;
        const addr = @intFromPtr(allocation);
        const base = addr & ~chunk_mask;
        sync.spinLockAcquire(&self.lock);
        defer sync.spinLockRelease(&self.lock);
        const chunk = self.chunk_map.get(base) orelse return;
        const index = chunk.slotIndexOfExact(addr) orelse return;
        chunk.setLive(index, true);
    }

    pub fn publishCellAllocationBatch(
        self: *SlabPool,
        payloads: []*anyopaque,
        total: usize,
        payload_offset: usize,
    ) void {
        _ = total;
        sync.spinLockAcquire(&self.lock);
        defer sync.spinLockRelease(&self.lock);
        var cached_base: usize = 0;
        var cached_chunk: ?*Chunk = null;
        for (payloads) |payload| {
            const addr = @intFromPtr(payload) - payload_offset;
            const base = addr & ~chunk_mask;
            const chunk = if (base == cached_base and cached_chunk != null)
                cached_chunk.?
            else blk: {
                const found = self.chunk_map.get(base) orelse continue;
                cached_base = base;
                cached_chunk = found;
                break :blk found;
            };
            const index = chunk.slotIndexOfExact(addr) orelse continue;
            chunk.setLive(index, true);
        }
    }

    pub fn unpublishCellAllocation(self: *SlabPool, allocation: *anyopaque, total: usize) void {
        _ = total;
        const addr = @intFromPtr(allocation);
        const base = addr & ~chunk_mask;
        sync.spinLockAcquire(&self.lock);
        defer sync.spinLockRelease(&self.lock);
        const chunk = self.chunk_map.get(base) orelse return;
        const index = chunk.slotIndexOfExact(addr) orelse return;
        chunk.setLive(index, false);
    }

    pub fn freeCellStorageBatch(self: *SlabPool, total: usize, allocations: []*anyopaque) void {
        if (sizeClassIndex(total) == null) {
            for (allocations) |allocation| {
                const base: [*]align(16) u8 = @ptrCast(@alignCast(allocation));
                self.backing.free(base[0..total]);
            }
            return;
        }
        sync.spinLockAcquire(&self.lock);
        defer sync.spinLockRelease(&self.lock);
        for (allocations) |allocation| {
            const addr = @intFromPtr(allocation);
            const base = addr & ~chunk_mask;
            if (self.chunk_map.get(base)) |chunk| {
                const index = chunk.slotIndexOfExact(addr) orelse unreachable;
                chunk.releaseSlot(index);
                if (chunk.allocated_count == 0) self.reclaimEmptyChunkLocked(chunk);
            } else {
                const raw: [*]align(16) u8 = @ptrCast(@alignCast(allocation));
                self.backing.free(raw[0..total]);
            }
        }
    }

    pub fn reserveRelocationCell(self: *SlabPool, total: usize) ?*anyopaque {
        if (sizeClassIndex(total)) |class_index| {
            sync.spinLockAcquire(&self.lock);
            defer sync.spinLockRelease(&self.lock);
            return self.reserveOneLocked(class_index);
        }
        const raw = self.backing.alignedAlloc(u8, .@"16", total) catch return null;
        return raw.ptr;
    }

    pub fn releaseRelocationReservation(self: *SlabPool, allocation: *anyopaque, total: usize) void {
        var single = [1]*anyopaque{allocation};
        self.freeCellStorageBatch(total, &single);
    }

    pub fn commitRelocationCell(self: *SlabPool, old: *anyopaque, new: *anyopaque, total: usize) void {
        const old_addr = @intFromPtr(old);
        const new_addr = @intFromPtr(new);
        sync.spinLockAcquire(&self.lock);
        if (self.chunk_map.get(new_addr & ~chunk_mask)) |new_chunk| {
            if (new_chunk.slotIndexOfExact(new_addr)) |idx| new_chunk.setLive(idx, true);
        }
        if (self.chunk_map.get(old_addr & ~chunk_mask)) |old_chunk| {
            const idx = old_chunk.slotIndexOfExact(old_addr) orelse unreachable;
            old_chunk.releaseSlot(idx);
            if (old_chunk.allocated_count == 0) self.reclaimEmptyChunkLocked(old_chunk);
            sync.spinLockRelease(&self.lock);
            return;
        }
        sync.spinLockRelease(&self.lock);
        const raw: [*]align(16) u8 = @ptrCast(@alignCast(old));
        self.backing.free(raw[0..total]);
    }

    pub fn activeChunkCount(self: *SlabPool) usize {
        sync.spinLockAcquire(&self.lock);
        defer sync.spinLockRelease(&self.lock);
        return self.chunk_count;
    }

    pub fn allocator(self: *SlabPool) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: std.mem.Allocator.VTable = .{
        .alloc = allocFn,
        .resize = resizeFn,
        .remap = remapFn,
        .free = freeFn,
    };

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *SlabPool = @ptrCast(@alignCast(ctx));
        if (alignment.toByteUnits() <= 16) {
            if (sizeClassIndex(len)) |class_index| {
                sync.spinLockAcquire(&self.lock);
                defer sync.spinLockRelease(&self.lock);
                const ptr = self.reserveOneLocked(class_index) orelse return null;
                return @ptrCast(ptr);
            }
        }
        return self.backing.vtable.alloc(self.backing.ptr, len, alignment, ret_addr);
    }

    fn resizeFn(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *SlabPool = @ptrCast(@alignCast(ctx));
        const base = @intFromPtr(mem.ptr) & ~chunk_mask;
        sync.spinLockAcquire(&self.lock);
        const owned = self.chunk_map.contains(base);
        sync.spinLockRelease(&self.lock);
        if (owned) return false;
        return self.backing.vtable.resize(self.backing.ptr, mem, alignment, new_len, ret_addr);
    }

    fn remapFn(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *SlabPool = @ptrCast(@alignCast(ctx));
        const base = @intFromPtr(mem.ptr) & ~chunk_mask;
        sync.spinLockAcquire(&self.lock);
        const owned = self.chunk_map.contains(base);
        sync.spinLockRelease(&self.lock);
        if (owned) return null;
        return self.backing.vtable.remap(self.backing.ptr, mem, alignment, new_len, ret_addr);
    }

    fn freeFn(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *SlabPool = @ptrCast(@alignCast(ctx));
        const addr = @intFromPtr(mem.ptr);
        const base = addr & ~chunk_mask;
        sync.spinLockAcquire(&self.lock);
        if (self.chunk_map.get(base)) |chunk| {
            const index = chunk.slotIndexOfExact(addr) orelse unreachable;
            chunk.releaseSlot(index);
            if (chunk.allocated_count == 0) self.reclaimEmptyChunkLocked(chunk);
            sync.spinLockRelease(&self.lock);
            return;
        }
        sync.spinLockRelease(&self.lock);
        self.backing.vtable.free(self.backing.ptr, mem, alignment, ret_addr);
    }
};
