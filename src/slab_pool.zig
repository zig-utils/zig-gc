//! Optional reusable size-class slab pool implementing `zig-gc`'s complete
//! owned-storage fast-path contract for ALL allocation sizes:
//!   - 64 KiB aligned chunks for O(1) bitmask chunk lookup (`addr & ~0xFFFF`)
//!   - Division-free comptime reciprocal multiply-shift slot indexing
//!   - O(1) partial-chunk lists (full chunks are never scanned on allocation)
//!   - Per-size-class locks + separate registry lock + atomic `live_bitmap`
//!     for parallel multi-size allocation with zero lock-order cycles
//!   - Tracked large-object ownership (`> 1024 B`) so `allCellsUseOwnedStorage`
//!     is sound for every cell size including `createExtra` / `createSized`
//!   - Safe wild-pointer rejection via `chunk_map` / `large_allocs`
//!   - Separate `alloc_bitmap` and `live_bitmap` so unpublished reservations stay
//!     hidden until explicitly published
//!   - Pool telemetry (`stats()`) and on-demand idle chunk trimming (`trimIdleChunks()`).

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
    const BitmapWord = usize;
    const bitmap_bits: usize = @bitSizeOf(BitmapWord);
    const bitmap_shift: std.math.Log2Int(usize) = std.math.log2_int(usize, bitmap_bits);
    const bitmap_mask: usize = bitmap_bits - 1;
    const BitShift = std.math.Log2Int(BitmapWord);
    const max_slots_per_chunk: usize = chunk_size / size_classes[0]; // 2048
    const max_bitmap_words: usize = (max_slots_per_chunk + bitmap_bits - 1) / bitmap_bits;

    // Precomputed fixed-point reciprocals (`ceil(2^32 / slot_size)`) so
    // `offset / slot_size` for `offset < 65536` executes as a 2-cycle
    // multiply-shift instead of a 15-25 cycle hardware `udiv`.
    const reciprocal_shift: u6 = 32;
    const reciprocal_table: [size_classes.len]u64 = blk: {
        var table: [size_classes.len]u64 = undefined;
        for (size_classes, 0..) |sc, i| {
            const magic: u64 = ((@as(u64, 1) << reciprocal_shift) + sc - 1) / sc;
            table[i] = magic;
            // Verify boundary accuracy at comptime for the entire 64 KiB chunk.
            const max_offset: usize = chunk_size - 1;
            const q_max: usize = @intCast((@as(u64, max_offset) * magic) >> reciprocal_shift);
            if (q_max != max_offset / sc) @compileError("SlabPool reciprocal accuracy failure");
            const boundary: usize = (chunk_size / sc) * sc - 1;
            const q_bnd: usize = @intCast((@as(u64, boundary) * magic) >> reciprocal_shift);
            if (q_bnd != boundary / sc) @compileError("SlabPool reciprocal boundary failure");
        }
        break :blk table;
    };

    pub const Stats = struct {
        active_chunks: usize = 0,
        partial_chunks: usize = 0,
        full_chunks: usize = 0,
        empty_chunks: usize = 0,
        reserved_slab_bytes: usize = 0,
        allocated_slots: usize = 0,
        live_slots: usize = 0,
        large_allocations: usize = 0,
        large_bytes: usize = 0,
    };

    const CacheAlignedLock = struct {
        state: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    };

    const LargeEntry = struct {
        total: usize,
        live: bool,
    };

    const Chunk = struct {
        data: [*]align(chunk_size) u8,
        class_index: u8,
        in_partial: bool = false,
        slot_size: u16,
        slot_count: u16,
        word_count: u16,
        free_hint: u16 = 0,
        allocated_count: u16 = 0,
        alloc_bitmap: [max_bitmap_words]BitmapWord = @splat(0),
        live_bitmap: [max_bitmap_words]std.atomic.Value(BitmapWord) = @splat(.init(0)),
        next_partial: ?*Chunk = null,
        prev_partial: ?*Chunk = null,
        next_all: ?*Chunk = null,
        prev_all: ?*Chunk = null,

        inline fn slotAddress(self: *const Chunk, index: usize) *anyopaque {
            return @ptrCast(self.data + index * self.slot_size);
        }

        inline fn validMaskForWord(self: *const Chunk, word_index: usize) BitmapWord {
            const bit_base = word_index * bitmap_bits;
            const remaining = self.slot_count - bit_base;
            if (remaining >= bitmap_bits) return std.math.maxInt(BitmapWord);
            return (@as(BitmapWord, 1) << @intCast(remaining)) - 1;
        }

        fn reserveSlot(self: *Chunk) ?*anyopaque {
            if (self.allocated_count >= self.slot_count) return null;
            var w: usize = self.free_hint;
            var scanned: usize = 0;
            while (scanned < self.word_count) : (scanned += 1) {
                const valid = self.validMaskForWord(w);
                const free_bits = (~self.alloc_bitmap[w]) & valid;
                if (free_bits != 0) {
                    const bit: BitShift = @intCast(@ctz(free_bits));
                    self.alloc_bitmap[w] |= (@as(BitmapWord, 1) << bit);
                    self.allocated_count += 1;
                    self.free_hint = @intCast(w);
                    return self.slotAddress(w * bitmap_bits + bit);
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
            const stride: usize = self.slot_size;
            while (scanned < self.word_count and filled < out.len) : (scanned += 1) {
                const valid = self.validMaskForWord(w);
                var word = self.alloc_bitmap[w];
                // Fast whole-word fill when the entire bitmap word is free.
                if (word == 0 and valid == std.math.maxInt(BitmapWord) and out.len - filled >= bitmap_bits) {
                    self.alloc_bitmap[w] = std.math.maxInt(BitmapWord);
                    var ptr = self.data + (w * bitmap_bits) * stride;
                    for (0..bitmap_bits) |_| {
                        out[filled] = @ptrCast(ptr);
                        ptr += stride;
                        filled += 1;
                    }
                    if (filled == out.len) {
                        self.free_hint = @intCast(w);
                        break;
                    }
                    w += 1;
                    if (w == self.word_count) w = 0;
                    continue;
                }
                var free_bits = (~word) & valid;
                if (free_bits != 0) {
                    const base_slot = w * bitmap_bits;
                    while (free_bits != 0 and filled < out.len) {
                        const bit: BitShift = @intCast(@ctz(free_bits));
                        const mask = @as(BitmapWord, 1) << bit;
                        word |= mask;
                        free_bits &= ~mask;
                        out[filled] = self.slotAddress(base_slot + bit);
                        filled += 1;
                    }
                    self.alloc_bitmap[w] = word;
                    if (filled == out.len) {
                        self.free_hint = @intCast(w);
                        break;
                    }
                }
                w += 1;
                if (w == self.word_count) w = 0;
            }
            self.allocated_count += @intCast(filled);
            return filled;
        }

        inline fn slotIndexOfExact(self: *const Chunk, addr: usize) ?usize {
            const offset = addr - @intFromPtr(self.data);
            const q: usize = @intCast((@as(u64, offset) * reciprocal_table[self.class_index]) >> reciprocal_shift);
            if (q >= self.slot_count or q * self.slot_size != offset) return null;
            return q;
        }

        inline fn slotIndexOfInterior(self: *const Chunk, addr: usize) ?usize {
            const offset = addr - @intFromPtr(self.data);
            const q: usize = @intCast((@as(u64, offset) * reciprocal_table[self.class_index]) >> reciprocal_shift);
            return if (q < self.slot_count) q else null;
        }

        inline fn isLive(self: *const Chunk, index: usize) bool {
            const w = index >> bitmap_shift;
            const bit: BitShift = @intCast(index & bitmap_mask);
            return (self.live_bitmap[w].load(.acquire) & (@as(BitmapWord, 1) << bit)) != 0;
        }

        inline fn setLive(self: *Chunk, index: usize, live: bool) void {
            const w = index >> bitmap_shift;
            const bit: BitShift = @intCast(index & bitmap_mask);
            const mask = @as(BitmapWord, 1) << bit;
            if (live)
                _ = self.live_bitmap[w].fetchOr(mask, .release)
            else
                _ = self.live_bitmap[w].fetchAnd(~mask, .release);
        }

        inline fn releaseSlot(self: *Chunk, index: usize) void {
            const w = index >> bitmap_shift;
            const bit: BitShift = @intCast(index & bitmap_mask);
            const mask = @as(BitmapWord, 1) << bit;
            std.debug.assert((self.alloc_bitmap[w] & mask) != 0);
            self.alloc_bitmap[w] &= ~mask;
            _ = self.live_bitmap[w].fetchAnd(~mask, .release);
            self.allocated_count -= 1;
            if (w < self.free_hint) self.free_hint = @intCast(w);
        }
    };

    pub const Iterator = struct {
        chunk: ?*Chunk,
        word_index: usize = 0,
        pending_bits: BitmapWord = 0,
        large_it: std.AutoHashMapUnmanaged(usize, LargeEntry).Iterator,

        pub fn next(self: *Iterator) ?*anyopaque {
            while (true) {
                if (self.pending_bits != 0) {
                    const bit: BitShift = @intCast(@ctz(self.pending_bits));
                    self.pending_bits &= self.pending_bits - 1;
                    const c = self.chunk.?;
                    return c.slotAddress((self.word_index - 1) * bitmap_bits + bit);
                }
                if (self.chunk) |c| {
                    if (self.word_index < c.word_count) {
                        const bits = c.live_bitmap[self.word_index].load(.acquire);
                        self.word_index += 1;
                        if (bits != 0) self.pending_bits = bits;
                    } else {
                        self.chunk = c.next_all;
                        if (self.chunk) |nxt| @prefetch(nxt, .{ .rw = .read, .locality = 0 });
                        self.word_index = 0;
                    }
                } else {
                    while (self.large_it.next()) |entry| {
                        if (entry.value_ptr.live) return @ptrFromInt(entry.key_ptr.*);
                    }
                    return null;
                }
            }
        }
    };

    backing: std.mem.Allocator,
    // Strict lock ordering: `class_locks[i]` (Level 1) -> `registry_lock` (Level 2).
    class_locks: [size_classes.len]CacheAlignedLock = @splat(.{}),
    partial_classes: [size_classes.len]?*Chunk = @splat(null),
    class_chunk_counts: [size_classes.len]usize = @splat(0),
    registry_lock: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    all_chunks: ?*Chunk = null,
    chunk_map: std.AutoHashMapUnmanaged(usize, *Chunk) = .empty,
    large_allocs: std.AutoHashMapUnmanaged(usize, LargeEntry) = .empty,
    chunk_count: usize = 0,

    pub fn init(backing: std.mem.Allocator) SlabPool {
        return .{ .backing = backing };
    }

    pub fn deinit(self: *SlabPool) void {
        sync.spinLockAcquire(&self.registry_lock);
        defer sync.spinLockRelease(&self.registry_lock);
        var cursor = self.all_chunks;
        while (cursor) |chunk| {
            const next = chunk.next_all;
            const raw: []align(chunk_size) u8 = chunk.data[0..chunk_size];
            self.backing.free(raw);
            self.backing.destroy(chunk);
            cursor = next;
        }
        var lit = self.large_allocs.iterator();
        while (lit.next()) |entry| {
            const raw: [*]align(16) u8 = @ptrFromInt(entry.key_ptr.*);
            self.backing.free(raw[0..entry.value_ptr.total]);
        }
        self.large_allocs.deinit(self.backing);
        self.large_allocs = .empty;
        self.all_chunks = null;
        self.partial_classes = @splat(null);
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

    pub fn usesOwnedCellStorage(_: *const SlabPool, total: usize) bool {
        return total > 0;
    }

    pub fn allCellsUseOwnedStorage(_: *const SlabPool) bool {
        return true;
    }

    pub fn ownsCellAllocation(self: *SlabPool, allocation: *anyopaque) bool {
        const addr = @intFromPtr(allocation);
        const base = addr & ~chunk_mask;
        sync.spinLockAcquire(&self.registry_lock);
        defer sync.spinLockRelease(&self.registry_lock);
        if (self.chunk_map.get(base)) |chunk| {
            const index = chunk.slotIndexOfExact(addr) orelse return false;
            return chunk.isLive(index);
        }
        if (self.large_allocs.get(addr)) |entry| return entry.live;
        return false;
    }

    pub fn classifyConservativeInterior(self: *SlabPool, address: usize) InteriorOwnership {
        const base = address & ~chunk_mask;
        sync.spinLockAcquire(&self.registry_lock);
        defer sync.spinLockRelease(&self.registry_lock);
        if (self.chunk_map.get(base)) |chunk| {
            const index = chunk.slotIndexOfInterior(address) orelse return .owned_empty;
            if (!chunk.isLive(index)) return .owned_empty;
            return .{ .allocation = chunk.slotAddress(index) };
        }
        if (self.large_allocs.count() != 0) {
            var lit = self.large_allocs.iterator();
            while (lit.next()) |entry| {
                const start = entry.key_ptr.*;
                if (address >= start and address < start + entry.value_ptr.total) {
                    if (!entry.value_ptr.live) return .owned_empty;
                    return .{ .allocation = @ptrFromInt(start) };
                }
            }
        }
        return .outside;
    }

    pub fn ownedCellIterator(self: *SlabPool) Iterator {
        return .{
            .chunk = self.all_chunks,
            .large_it = self.large_allocs.iterator(),
        };
    }

    inline fn linkPartialLocked(self: *SlabPool, ci: usize, chunk: *Chunk) void {
        if (chunk.in_partial) return;
        chunk.prev_partial = null;
        chunk.next_partial = self.partial_classes[ci];
        if (self.partial_classes[ci]) |head| head.prev_partial = chunk;
        self.partial_classes[ci] = chunk;
        chunk.in_partial = true;
    }

    inline fn unlinkPartialLocked(self: *SlabPool, ci: usize, chunk: *Chunk) void {
        if (!chunk.in_partial) return;
        if (chunk.prev_partial) |p| p.next_partial = chunk.next_partial else self.partial_classes[ci] = chunk.next_partial;
        if (chunk.next_partial) |n| n.prev_partial = chunk.prev_partial;
        chunk.prev_partial = null;
        chunk.next_partial = null;
        chunk.in_partial = false;
    }

    /// Caller must hold `class_locks[class_index]`.
    fn allocChunkClassLocked(self: *SlabPool, class_index: usize) ?*Chunk {
        const raw = self.backing.alignedAlloc(u8, chunk_alignment, chunk_size) catch return null;
        const chunk = self.backing.create(Chunk) catch {
            self.backing.free(raw);
            return null;
        };
        const slot_size: u16 = @intCast(size_classes[class_index]);
        const slot_count: u16 = @intCast(chunk_size / size_classes[class_index]);
        const word_count: u16 = @intCast((slot_count + bitmap_bits - 1) / bitmap_bits);
        chunk.* = .{
            .data = raw.ptr,
            .class_index = @intCast(class_index),
            .slot_size = slot_size,
            .slot_count = slot_count,
            .word_count = word_count,
        };

        sync.spinLockAcquire(&self.registry_lock);
        self.chunk_map.put(self.backing, @intFromPtr(raw.ptr), chunk) catch {
            sync.spinLockRelease(&self.registry_lock);
            self.backing.destroy(chunk);
            self.backing.free(raw);
            return null;
        };
        chunk.next_all = self.all_chunks;
        if (self.all_chunks) |head| head.prev_all = chunk;
        self.all_chunks = chunk;
        self.chunk_count += 1;
        sync.spinLockRelease(&self.registry_lock);

        self.class_chunk_counts[class_index] += 1;
        self.linkPartialLocked(class_index, chunk);
        return chunk;
    }

    /// Caller must hold `class_locks[ci]`.
    fn reclaimEmptyChunkClassLocked(self: *SlabPool, chunk: *Chunk, force: bool) void {
        const ci: usize = chunk.class_index;
        // Keep one warm chunk per active size class unless explicitly trimming.
        if (!force and self.class_chunk_counts[ci] <= 1) return;
        self.unlinkPartialLocked(ci, chunk);
        self.class_chunk_counts[ci] -= 1;

        sync.spinLockAcquire(&self.registry_lock);
        if (chunk.prev_all) |p| p.next_all = chunk.next_all else self.all_chunks = chunk.next_all;
        if (chunk.next_all) |n| n.prev_all = chunk.prev_all;
        _ = self.chunk_map.remove(@intFromPtr(chunk.data));
        self.chunk_count -= 1;
        sync.spinLockRelease(&self.registry_lock);

        const raw: []align(chunk_size) u8 = chunk.data[0..chunk_size];
        self.backing.free(raw);
        self.backing.destroy(chunk);
    }

    /// Caller must hold `class_locks[class_index]`. Strictly O(1).
    fn reserveOneClassLocked(self: *SlabPool, class_index: usize) ?*anyopaque {
        const chunk = self.partial_classes[class_index] orelse
            (self.allocChunkClassLocked(class_index) orelse return null);
        const ptr = chunk.reserveSlot() orelse unreachable;
        if (chunk.allocated_count == chunk.slot_count) {
            self.unlinkPartialLocked(class_index, chunk);
        }
        return ptr;
    }

    fn allocLargeTracked(self: *SlabPool, total: usize) ?*anyopaque {
        const raw = self.backing.alignedAlloc(u8, .@"16", total) catch return null;
        sync.spinLockAcquire(&self.registry_lock);
        self.large_allocs.put(self.backing, @intFromPtr(raw.ptr), .{
            .total = total,
            .live = false,
        }) catch {
            sync.spinLockRelease(&self.registry_lock);
            self.backing.free(raw);
            return null;
        };
        sync.spinLockRelease(&self.registry_lock);
        return raw.ptr;
    }

    pub fn allocateCellBatch(self: *SlabPool, total: usize, out: []*anyopaque) usize {
        const class_index = sizeClassIndex(total) orelse return 0;
        sync.spinLockAcquire(&self.class_locks[class_index].state);
        defer sync.spinLockRelease(&self.class_locks[class_index].state);
        var filled: usize = 0;
        while (filled < out.len) {
            const chunk = self.partial_classes[class_index] orelse
                (self.allocChunkClassLocked(class_index) orelse break);
            filled += chunk.reserveBatch(out[filled..]);
            if (chunk.allocated_count == chunk.slot_count) {
                self.unlinkPartialLocked(class_index, chunk);
            }
        }
        return filled;
    }

    pub fn publishCellAllocation(self: *SlabPool, allocation: *anyopaque, total: usize) void {
        _ = total;
        const addr = @intFromPtr(allocation);
        const base = addr & ~chunk_mask;
        sync.spinLockAcquire(&self.registry_lock);
        defer sync.spinLockRelease(&self.registry_lock);
        if (self.chunk_map.get(base)) |chunk| {
            if (chunk.slotIndexOfExact(addr)) |index| chunk.setLive(index, true);
            return;
        }
        if (self.large_allocs.getPtr(addr)) |entry| entry.live = true;
    }

    pub fn publishCellAllocationBatch(
        self: *SlabPool,
        payloads: []*anyopaque,
        total: usize,
        payload_offset: usize,
    ) void {
        _ = total;
        sync.spinLockAcquire(&self.registry_lock);
        defer sync.spinLockRelease(&self.registry_lock);
        var cached_base: usize = 0;
        var cached_chunk: ?*Chunk = null;
        var pending_chunk: ?*Chunk = null;
        var pending_word: usize = 0;
        var pending_mask: BitmapWord = 0;
        for (payloads) |payload| {
            const addr = @intFromPtr(payload) - payload_offset;
            const base = addr & ~chunk_mask;
            const chunk = if (base == cached_base and cached_chunk != null)
                cached_chunk.?
            else blk: {
                if (self.chunk_map.get(base)) |found| {
                    cached_base = base;
                    cached_chunk = found;
                    break :blk found;
                }
                if (self.large_allocs.getPtr(addr)) |entry| entry.live = true;
                continue;
            };
            const index = chunk.slotIndexOfExact(addr) orelse continue;
            const w = index >> bitmap_shift;
            const bit: BitShift = @intCast(index & bitmap_mask);
            const mask = @as(BitmapWord, 1) << bit;
            if (pending_chunk == chunk and pending_word == w) {
                pending_mask |= mask;
            } else {
                if (pending_chunk) |pc| {
                    _ = pc.live_bitmap[pending_word].fetchOr(pending_mask, .release);
                }
                pending_chunk = chunk;
                pending_word = w;
                pending_mask = mask;
            }
        }
        if (pending_chunk) |pc| {
            _ = pc.live_bitmap[pending_word].fetchOr(pending_mask, .release);
        }
    }

    pub fn unpublishCellAllocation(self: *SlabPool, allocation: *anyopaque, total: usize) void {
        _ = total;
        const addr = @intFromPtr(allocation);
        const base = addr & ~chunk_mask;
        sync.spinLockAcquire(&self.registry_lock);
        defer sync.spinLockRelease(&self.registry_lock);
        if (self.chunk_map.get(base)) |chunk| {
            if (chunk.slotIndexOfExact(addr)) |index| chunk.setLive(index, false);
            return;
        }
        if (self.large_allocs.getPtr(addr)) |entry| entry.live = false;
    }

    pub fn unpublishCellAllocationBatch(self: *SlabPool, allocations: []*anyopaque, total: usize) void {
        _ = total;
        sync.spinLockAcquire(&self.registry_lock);
        defer sync.spinLockRelease(&self.registry_lock);
        var cached_base: usize = 0;
        var cached_chunk: ?*Chunk = null;
        var pending_chunk: ?*Chunk = null;
        var pending_word: usize = 0;
        var pending_mask: BitmapWord = 0;
        for (allocations) |allocation| {
            const addr = @intFromPtr(allocation);
            const base = addr & ~chunk_mask;
            const chunk = if (base == cached_base and cached_chunk != null)
                cached_chunk.?
            else blk: {
                if (self.chunk_map.get(base)) |found| {
                    cached_base = base;
                    cached_chunk = found;
                    break :blk found;
                }
                if (self.large_allocs.getPtr(addr)) |entry| entry.live = false;
                continue;
            };
            const index = chunk.slotIndexOfExact(addr) orelse continue;
            const w = index >> bitmap_shift;
            const bit: BitShift = @intCast(index & bitmap_mask);
            const mask = @as(BitmapWord, 1) << bit;
            if (pending_chunk == chunk and pending_word == w) {
                pending_mask |= mask;
            } else {
                if (pending_chunk) |pc| {
                    _ = pc.live_bitmap[pending_word].fetchAnd(~pending_mask, .release);
                }
                pending_chunk = chunk;
                pending_word = w;
                pending_mask = mask;
            }
        }
        if (pending_chunk) |pc| {
            _ = pc.live_bitmap[pending_word].fetchAnd(~pending_mask, .release);
        }
    }

    fn flushReleasedWordClassLocked(
        self: *SlabPool,
        class_index: usize,
        chunk: *Chunk,
        word_index: usize,
        clear_mask: BitmapWord,
        released_count: u16,
    ) bool {
        std.debug.assert((chunk.alloc_bitmap[word_index] & clear_mask) == clear_mask);
        chunk.alloc_bitmap[word_index] &= ~clear_mask;
        _ = chunk.live_bitmap[word_index].fetchAnd(~clear_mask, .release);
        chunk.allocated_count -= released_count;
        if (word_index < chunk.free_hint) chunk.free_hint = @intCast(word_index);
        if (chunk.allocated_count == 0) {
            const before_count = self.class_chunk_counts[class_index];
            self.reclaimEmptyChunkClassLocked(chunk, false);
            if (self.class_chunk_counts[class_index] < before_count) return true;
            self.linkPartialLocked(class_index, chunk);
        } else if (!chunk.in_partial) {
            self.linkPartialLocked(class_index, chunk);
        }
        return false;
    }

    pub fn freeCellStorageBatch(self: *SlabPool, total: usize, allocations: []*anyopaque) void {
        const class_index = sizeClassIndex(total) orelse {
            for (allocations) |allocation| {
                const addr = @intFromPtr(allocation);
                sync.spinLockAcquire(&self.registry_lock);
                _ = self.large_allocs.remove(addr);
                sync.spinLockRelease(&self.registry_lock);
                const base: [*]align(16) u8 = @ptrCast(@alignCast(allocation));
                self.backing.free(base[0..total]);
            }
            return;
        };
        sync.spinLockAcquire(&self.class_locks[class_index].state);
        defer sync.spinLockRelease(&self.class_locks[class_index].state);
        var cached_base: usize = 0;
        var cached_chunk: ?*Chunk = null;
        var pending_chunk: ?*Chunk = null;
        var pending_word: usize = 0;
        var pending_mask: BitmapWord = 0;
        var pending_count: u16 = 0;
        for (allocations) |allocation| {
            const addr = @intFromPtr(allocation);
            const base = addr & ~chunk_mask;
            const chunk_opt = if (base == cached_base and cached_chunk != null)
                cached_chunk
            else blk: {
                sync.spinLockAcquire(&self.registry_lock);
                const found = self.chunk_map.get(base);
                sync.spinLockRelease(&self.registry_lock);
                cached_base = base;
                cached_chunk = found;
                break :blk found;
            };
            if (chunk_opt) |chunk| {
                const index = chunk.slotIndexOfExact(addr) orelse unreachable;
                const w = index >> bitmap_shift;
                const bit: BitShift = @intCast(index & bitmap_mask);
                const mask = @as(BitmapWord, 1) << bit;
                if (pending_chunk == chunk and pending_word == w) {
                    std.debug.assert((pending_mask & mask) == 0);
                    pending_mask |= mask;
                    pending_count += 1;
                } else {
                    if (pending_chunk) |pc| {
                        if (self.flushReleasedWordClassLocked(class_index, pc, pending_word, pending_mask, pending_count)) {
                            if (cached_chunk == pc) {
                                cached_base = 0;
                                cached_chunk = null;
                            }
                        }
                    }
                    pending_chunk = chunk;
                    pending_word = w;
                    pending_mask = mask;
                    pending_count = 1;
                }
            } else {
                const raw: [*]align(16) u8 = @ptrCast(@alignCast(allocation));
                self.backing.free(raw[0..total]);
            }
        }
        if (pending_chunk) |pc| {
            _ = self.flushReleasedWordClassLocked(class_index, pc, pending_word, pending_mask, pending_count);
        }
    }

    pub fn reserveRelocationCell(self: *SlabPool, total: usize) ?*anyopaque {
        if (sizeClassIndex(total)) |class_index| {
            sync.spinLockAcquire(&self.class_locks[class_index].state);
            defer sync.spinLockRelease(&self.class_locks[class_index].state);
            return self.reserveOneClassLocked(class_index);
        }
        return self.allocLargeTracked(total);
    }

    pub fn releaseRelocationReservation(self: *SlabPool, allocation: *anyopaque, total: usize) void {
        var single = [1]*anyopaque{allocation};
        self.freeCellStorageBatch(total, &single);
    }

    pub fn commitRelocationCell(self: *SlabPool, old: *anyopaque, new: *anyopaque, total: usize) void {
        const old_addr = @intFromPtr(old);
        const new_addr = @intFromPtr(new);
        if (sizeClassIndex(total)) |class_index| {
            sync.spinLockAcquire(&self.class_locks[class_index].state);
            defer sync.spinLockRelease(&self.class_locks[class_index].state);

            sync.spinLockAcquire(&self.registry_lock);
            const new_chunk = self.chunk_map.get(new_addr & ~chunk_mask);
            const old_chunk = self.chunk_map.get(old_addr & ~chunk_mask);
            sync.spinLockRelease(&self.registry_lock);

            if (new_chunk) |nc| {
                if (nc.slotIndexOfExact(new_addr)) |idx| nc.setLive(idx, true);
            }
            if (old_chunk) |oc| {
                const idx = oc.slotIndexOfExact(old_addr) orelse unreachable;
                oc.releaseSlot(idx);
                if (oc.allocated_count == 0) {
                    const before = self.class_chunk_counts[class_index];
                    self.reclaimEmptyChunkClassLocked(oc, false);
                    if (self.class_chunk_counts[class_index] == before)
                        self.linkPartialLocked(class_index, oc);
                } else if (!oc.in_partial) {
                    self.linkPartialLocked(class_index, oc);
                }
                return;
            }
            const raw: [*]align(16) u8 = @ptrCast(@alignCast(old));
            self.backing.free(raw[0..total]);
            return;
        }
        sync.spinLockAcquire(&self.registry_lock);
        if (self.large_allocs.getPtr(new_addr)) |entry| entry.live = true;
        _ = self.large_allocs.remove(old_addr);
        sync.spinLockRelease(&self.registry_lock);
        const raw: [*]align(16) u8 = @ptrCast(@alignCast(old));
        self.backing.free(raw[0..total]);
    }

    /// Batched relocation commit: publishes `new_allocs` and releases `old_allocs`
    /// under a single size-class lock with word-coalesced `live_bitmap` updates.
    pub fn commitRelocationBatch(
        self: *SlabPool,
        total: usize,
        old_allocs: []*anyopaque,
        new_allocs: []*anyopaque,
    ) void {
        std.debug.assert(old_allocs.len == new_allocs.len);
        if (old_allocs.len == 0) return;
        const class_index = sizeClassIndex(total) orelse {
            sync.spinLockAcquire(&self.registry_lock);
            for (new_allocs) |new| {
                if (self.large_allocs.getPtr(@intFromPtr(new))) |entry| entry.live = true;
            }
            for (old_allocs) |old| {
                _ = self.large_allocs.remove(@intFromPtr(old));
            }
            sync.spinLockRelease(&self.registry_lock);
            for (old_allocs) |old| {
                const raw: [*]align(16) u8 = @ptrCast(@alignCast(old));
                self.backing.free(raw[0..total]);
            }
            return;
        };

        sync.spinLockAcquire(&self.class_locks[class_index].state);
        defer sync.spinLockRelease(&self.class_locks[class_index].state);

        // Pass 1: publish all new destinations with word-coalesced `fetchOr`.
        {
            var cached_base: usize = 0;
            var cached_chunk: ?*Chunk = null;
            var pending_chunk: ?*Chunk = null;
            var pending_word: usize = 0;
            var pending_mask: BitmapWord = 0;
            for (new_allocs) |new| {
                const addr = @intFromPtr(new);
                const base = addr & ~chunk_mask;
                const chunk = if (base == cached_base and cached_chunk != null)
                    cached_chunk.?
                else blk: {
                    sync.spinLockAcquire(&self.registry_lock);
                    const found = self.chunk_map.get(base);
                    sync.spinLockRelease(&self.registry_lock);
                    cached_base = base;
                    cached_chunk = found;
                    break :blk found orelse continue;
                };
                const index = chunk.slotIndexOfExact(addr) orelse continue;
                const w = index >> bitmap_shift;
                const bit: BitShift = @intCast(index & bitmap_mask);
                const mask = @as(BitmapWord, 1) << bit;
                if (pending_chunk == chunk and pending_word == w) {
                    pending_mask |= mask;
                } else {
                    if (pending_chunk) |pc|
                        _ = pc.live_bitmap[pending_word].fetchOr(pending_mask, .release);
                    pending_chunk = chunk;
                    pending_word = w;
                    pending_mask = mask;
                }
            }
            if (pending_chunk) |pc|
                _ = pc.live_bitmap[pending_word].fetchOr(pending_mask, .release);
        }

        // Pass 2: release all old slots with word-coalesced `fetchAnd` & chunk reclamation.
        {
            var cached_base: usize = 0;
            var cached_chunk: ?*Chunk = null;
            var pending_chunk: ?*Chunk = null;
            var pending_word: usize = 0;
            var pending_mask: BitmapWord = 0;
            var pending_count: u16 = 0;
            for (old_allocs) |old| {
                const addr = @intFromPtr(old);
                const base = addr & ~chunk_mask;
                const chunk_opt = if (base == cached_base and cached_chunk != null)
                    cached_chunk
                else blk: {
                    sync.spinLockAcquire(&self.registry_lock);
                    const found = self.chunk_map.get(base);
                    sync.spinLockRelease(&self.registry_lock);
                    cached_base = base;
                    cached_chunk = found;
                    break :blk found;
                };
                if (chunk_opt) |chunk| {
                    const index = chunk.slotIndexOfExact(addr) orelse unreachable;
                    const w = index >> bitmap_shift;
                    const bit: BitShift = @intCast(index & bitmap_mask);
                    const mask = @as(BitmapWord, 1) << bit;
                    if (pending_chunk == chunk and pending_word == w) {
                        std.debug.assert((pending_mask & mask) == 0);
                        pending_mask |= mask;
                        pending_count += 1;
                    } else {
                        if (pending_chunk) |pc| {
                            if (self.flushReleasedWordClassLocked(class_index, pc, pending_word, pending_mask, pending_count)) {
                                if (cached_chunk == pc) {
                                    cached_base = 0;
                                    cached_chunk = null;
                                }
                            }
                        }
                        pending_chunk = chunk;
                        pending_word = w;
                        pending_mask = mask;
                        pending_count = 1;
                    }
                } else {
                    const raw: [*]align(16) u8 = @ptrCast(@alignCast(old));
                    self.backing.free(raw[0..total]);
                }
            }
            if (pending_chunk) |pc| {
                _ = self.flushReleasedWordClassLocked(class_index, pc, pending_word, pending_mask, pending_count);
            }
        }
    }

    /// Release all completely empty chunks (including the last warm chunk per
    /// size class) back to the backing allocator. Call at quiescent boundaries
    /// or on memory pressure.
    pub fn trimIdleChunks(self: *SlabPool) usize {
        var reclaimed: usize = 0;
        for (0..size_classes.len) |ci| {
            sync.spinLockAcquire(&self.class_locks[ci].state);
            var cur = self.partial_classes[ci];
            while (cur) |chunk| {
                const next = chunk.next_partial;
                if (chunk.allocated_count == 0) {
                    self.reclaimEmptyChunkClassLocked(chunk, true);
                    reclaimed += 1;
                }
                cur = next;
            }
            sync.spinLockRelease(&self.class_locks[ci].state);
        }
        return reclaimed;
    }

    /// Quiescent snapshot of chunk utilization and large-object ownership.
    pub fn stats(self: *SlabPool) Stats {
        sync.spinLockAcquire(&self.registry_lock);
        defer sync.spinLockRelease(&self.registry_lock);
        var out = Stats{
            .active_chunks = self.chunk_count,
            .reserved_slab_bytes = self.chunk_count *| chunk_size,
            .large_allocations = self.large_allocs.count(),
        };
        var cur = self.all_chunks;
        while (cur) |c| : (cur = c.next_all) {
            out.allocated_slots += c.allocated_count;
            if (c.allocated_count == 0) {
                out.empty_chunks += 1;
                out.partial_chunks += 1;
            } else if (c.allocated_count == c.slot_count) {
                out.full_chunks += 1;
            } else {
                out.partial_chunks += 1;
            }
            for (0..c.word_count) |w| {
                out.live_slots += @popCount(c.live_bitmap[w].load(.acquire));
            }
        }
        var lit = self.large_allocs.iterator();
        while (lit.next()) |entry| {
            out.large_bytes +|= entry.value_ptr.total;
        }
        return out;
    }

    pub fn activeChunkCount(self: *SlabPool) usize {
        sync.spinLockAcquire(&self.registry_lock);
        defer sync.spinLockRelease(&self.registry_lock);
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
        // `zig-gc` always allocates cell slabs with 16-byte alignment. Routing
        // only 16-byte-aligned allocations into slab chunks / `large_allocs`
        // keeps internal 8-byte-aligned collector scratch (`mark_stack`,
        // `weak_slots`, etc.) on `backing` when `aux == backing`.
        if (alignment.toByteUnits() == 16) {
            if (sizeClassIndex(len)) |class_index| {
                sync.spinLockAcquire(&self.class_locks[class_index].state);
                defer sync.spinLockRelease(&self.class_locks[class_index].state);
                const ptr = self.reserveOneClassLocked(class_index) orelse return null;
                return @ptrCast(ptr);
            }
            if (len > max_slab_bytes) {
                const ptr = self.allocLargeTracked(len) orelse return null;
                return @ptrCast(ptr);
            }
        }
        return self.backing.vtable.alloc(self.backing.ptr, len, alignment, ret_addr);
    }

    fn resizeFn(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *SlabPool = @ptrCast(@alignCast(ctx));
        const addr = @intFromPtr(mem.ptr);
        const base = addr & ~chunk_mask;
        sync.spinLockAcquire(&self.registry_lock);
        const owned = self.chunk_map.contains(base) or self.large_allocs.contains(addr);
        sync.spinLockRelease(&self.registry_lock);
        if (owned) return false;
        return self.backing.vtable.resize(self.backing.ptr, mem, alignment, new_len, ret_addr);
    }

    fn remapFn(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *SlabPool = @ptrCast(@alignCast(ctx));
        const addr = @intFromPtr(mem.ptr);
        const base = addr & ~chunk_mask;
        sync.spinLockAcquire(&self.registry_lock);
        const owned = self.chunk_map.contains(base) or self.large_allocs.contains(addr);
        sync.spinLockRelease(&self.registry_lock);
        if (owned) return null;
        return self.backing.vtable.remap(self.backing.ptr, mem, alignment, new_len, ret_addr);
    }

    fn freeFn(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *SlabPool = @ptrCast(@alignCast(ctx));
        const addr = @intFromPtr(mem.ptr);
        const base = addr & ~chunk_mask;
        sync.spinLockAcquire(&self.registry_lock);
        const chunk_opt = self.chunk_map.get(base);
        const large_opt = if (chunk_opt == null) self.large_allocs.fetchRemove(addr) else null;
        sync.spinLockRelease(&self.registry_lock);

        if (chunk_opt) |chunk| {
            const ci: usize = chunk.class_index;
            sync.spinLockAcquire(&self.class_locks[ci].state);
            defer sync.spinLockRelease(&self.class_locks[ci].state);
            const index = chunk.slotIndexOfExact(addr) orelse unreachable;
            chunk.releaseSlot(index);
            if (chunk.allocated_count == 0) {
                const before = self.class_chunk_counts[ci];
                self.reclaimEmptyChunkClassLocked(chunk, false);
                if (self.class_chunk_counts[ci] == before)
                    self.linkPartialLocked(ci, chunk);
            } else if (!chunk.in_partial) {
                self.linkPartialLocked(ci, chunk);
            }
            return;
        }
        if (large_opt) |kv| {
            const raw: [*]align(16) u8 = @ptrFromInt(addr);
            self.backing.free(raw[0..kv.value.total]);
            return;
        }
        self.backing.vtable.free(self.backing.ptr, mem, alignment, ret_addr);
    }
};
