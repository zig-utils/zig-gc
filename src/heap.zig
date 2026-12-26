//! A precise, non-moving, tri-color mark-sweep collector, generic over an
//! embedder *binding*. The collector owns the mechanism (allocation, the mark
//! stack, sweep, weak-edge processing, finalizers); the embedder supplies the
//! policy at comptime: how to enumerate roots, how to trace one cell, and what
//! to do when a cell dies.
//!
//! Design: docs/threads/P7-gc-design.md in zig-utils/zig-js. M1 is
//! stop-the-world (no write barrier needed); the same core incrementalizes and
//! concurrentizes for Phase-7 GIL removal.
//!
//! The binding is any type `B` exposing:
//!   const Kind = enum {...};                       // the cell taxonomy
//!   fn traceRoots(ctx: *B, v: anytype) void;       // mark every root
//!   fn trace(cell: *anyopaque, kind: Kind, v: anytype) void; // mark a cell's edges
//!   fn finalize(ctx: *B, cell: *anyopaque, kind: Kind) void; // a cell is dying
//!
//! Optional hooks:
//!   fn hasWeakWork(ctx: *B) bool;
//!   fn isWeakContainer(kind: Kind) bool;
//!   fn isLeafKind(kind: Kind) bool;
//!   fn needsFinalize(kind: Kind) bool;
//!   fn freeCellStorageBatch(ctx: *B, total: usize, allocations: []*anyopaque) void;
//!   fn allocateCellBatch(ctx: *B, total: usize, out: []*anyopaque) usize;
//!   fn recoverAllocationFailure(ctx: *B) bool;
//!   fn traceEphemeron(ctx: *B, cell: *anyopaque, kind: Kind, v: anytype) void;
//!   fn afterWeak(ctx: *B, cell: *anyopaque, kind: Kind) void;
//!   fn afterWeakRoots(ctx: *B) void;
//!   fn afterSweep(ctx: *B) void;
//!   fn traceOldOnMinor(kind: Kind) bool;
//!   fn classifyConservativeInterior(ctx: *B, address: usize) InteriorOwnership;
//!   fn usesOwnedCellStorage(ctx: *B, total: usize) bool;
//!   fn ownsCellAllocation(ctx: *B, allocation: *anyopaque) bool;
//!   fn allCellsUseOwnedStorage(ctx: *B) bool;
//!   fn publishCellAllocation(ctx: *B, allocation: *anyopaque, total: usize) void;
//!   fn publishCellAllocationBatch(ctx: *B, payloads: []*anyopaque, total: usize, payload_offset: usize) void;
//!   fn unpublishCellAllocation(ctx: *B, allocation: *anyopaque, total: usize) void;
//!   fn ownedCellIterator(ctx: *B) Iterator; // Iterator.next() ?*anyopaque
//!   fn canRelocate(ctx: *B, cell: *anyopaque, kind: Kind) bool;
//!   fn canRelocateYoung(ctx: *B, cell: *anyopaque, kind: Kind) bool;
//!   fn relocateRoots(ctx: *B, v: anytype) void;
//!   fn relocateCell(ctx: *B, cell: *anyopaque, kind: Kind, v: anytype) void;
//!   fn verifyRelocationRoots(ctx: *B, v: anytype) void;
//!   fn verifyRelocationCell(ctx: *B, cell: *anyopaque, kind: Kind, v: anytype) void;
//!   fn reserveRelocationCell(ctx: *B, total: usize) ?*anyopaque;
//!   fn releaseRelocationReservation(ctx: *B, allocation: *anyopaque, total: usize) void;
//!   fn commitRelocationCell(ctx: *B, old: *anyopaque, new: *anyopaque, total: usize) void;
//!   fn commitRelocationBatch(ctx: *B, total: usize, old: []*anyopaque, new: []*anyopaque) void;
//!   const free_batch_unpublishes = true; // optional: `freeCellStorageBatch` clears live ownership
//!   fn collectionPhaseBoundary(ctx: *B, boundary: CollectionPhaseBoundary) void;
//!
//! Inside trace/traceRoots the binding calls `v.mark(ptr)` for each strong
//! reference and `v.markWeak(&slot)` for each weak slot (`*?*anyopaque`).
//! `traceEphemeron` may call `v.isMarked(key)` and then `v.mark(value)` for
//! WeakMap-style key/value edges.

const std = @import("std");
const builtin = @import("builtin");
const sync = @import("sync.zig");
const relocation_mod = @import("relocation.zig");

pub const StableCellId = sync.StableCellId;
pub const RelocationState = relocation_mod.RelocationState;
pub const RelocationRecord = relocation_mod.RelocationRecord;
pub const RelocationVisitor = relocation_mod.RelocationVisitor;

const next_minor_trace_epoch = &sync.next_minor_trace_epoch;
const stable_cell_id_block_size = sync.stable_cell_id_block_size;
const allocateStableCellId = sync.allocateStableCellId;
const allocateStableCellIdRange = sync.allocateStableCellIdRange;
const spinLockAcquire = sync.spinLockAcquire;
const spinLockRelease = sync.spinLockRelease;
const global_weak_lock = &sync.global_weak_lock;

// Zig 0.17 renamed the optimization enum tags from title case to lowercase
// (`.Debug` -> `.debug`). Comparing on the tag name keeps this source
// compatible across that boundary instead of picking one side of it —
// the same approach zig-js takes for the same rename.
const debug_build = std.ascii.eqlIgnoreCase(@tagName(builtin.mode), "debug");

/// Semantic collection boundaries for opt-in embedder profiling. The generic
/// heap deliberately owns no clock or counters; bindings that omit the hook pay
/// no runtime cost. `prepare_begin` is emitted only after a collection is known
/// to run, `post_sweep_end` follows the optional `afterSweep` hook, and
/// `abort` closes an attempt that deliberately skipped weak clearing and sweep.
pub const CollectionPhaseBoundary = enum {
    full_prepare_begin,
    full_trace_begin,
    full_sweep_begin,
    full_sweep_end,
    full_post_sweep_end,
    full_abort,
    minor_prepare_begin,
    minor_trace_begin,
    minor_sweep_begin,
    minor_sweep_end,
    minor_post_sweep_end,
    minor_abort,
};

/// Optional binding result for conservative interior-address classification.
/// `allocation` is the exact cell allocation base (the header address), while
/// `owned_empty` means the address lies in owned storage but cannot name an
/// issued allocation. `outside` permits the collector's generic fallback unless
/// the binding separately proves that every cell uses its owned storage.
pub const InteriorOwnership = union(enum) {
    outside,
    owned_empty,
    allocation: *anyopaque,
};

pub fn Heap(comptime Binding: type) type {
    return struct {
        const Self = @This();
        comptime {
            if (!@hasDecl(Binding, "Kind"))
                @compileError("zig-gc binding must declare `pub const Kind = enum { ... };`");
            if (@typeInfo(Binding.Kind) != .@"enum")
                @compileError("zig-gc binding `Kind` must be an enum");
            if (!@hasDecl(Binding, "traceRoots"))
                @compileError("zig-gc binding must declare `fn traceRoots(ctx: *Binding, v: anytype) void`");
            if (!@hasDecl(Binding, "trace"))
                @compileError("zig-gc binding must declare `fn trace(cell: *anyopaque, kind: Kind, v: anytype) void`");
            if (!@hasDecl(Binding, "finalize"))
                @compileError("zig-gc binding must declare `fn finalize(ctx: *Binding, cell: *anyopaque, kind: Kind) void`");
        }
        pub const Kind = Binding.Kind;
        pub const CellMetadata = struct {
            id: StableCellId,
            kind: Kind,
            size: usize,
        };
        pub const CellEntry = struct {
            payload: *anyopaque,
            metadata: CellMetadata,
            young: bool,
            age: u8,
        };
        pub const RetainingEdgeKind = enum {
            root,
            strong,
            property,
            index,
            variable,
            internal,
            conservative,
            ephemeron,
        };
        pub const RetainingStep = struct {
            cell: CellEntry,
            edge_kind: RetainingEdgeKind = .strong,
            edge_name: []const u8 = "",
            edge_index: usize = 0,
        };
        pub const GenerationalEdgeViolation = struct {
            owner: CellEntry,
            child: CellEntry,
        };
        pub const KindStats = struct {
            cells: usize = 0,
            bytes: usize = 0,
        };
        pub const MemoryOverhead = struct {
            header_bytes: usize,
            mark_stack_bytes: usize,
            weak_scratch_bytes: usize,
            remembered_bytes: usize,
            payload_index_bytes: usize,
            addr_index_bytes: usize,
            concurrent_scratch_bytes: usize,
            shard_bytes: usize,
            total_bytes: usize,
        };
        pub const VerifyError = error{
            BadMagic,
            ZeroStableId,
            LiveCellCountMismatch,
            LiveBytesMismatch,
            YoungCellCountMismatch,
            YoungBytesMismatch,
            YoungAfterOldInList,
            InvalidCellAge,
            StaleTransientFlag,
            UnexpectedYoungMark,
            MissingFromPayloadIndex,
            PayloadIndexCountMismatch,
            InvalidRememberedOwner,
            InvalidRememberedTarget,
            RememberedFlagMismatch,
            RememberedCountMismatch,
        };
        pub const RelocationRecordType = RelocationRecord(Kind);
        pub const RelocationVisitorType = RelocationVisitor(Kind);
        const has_owned_cell_iterator = @hasDecl(Binding, "ownedCellIterator");
        const binding_free_batch_unpublishes = @hasDecl(Binding, "freeCellStorageBatch") and
            @hasDecl(Binding, "free_batch_unpublishes") and Binding.free_batch_unpublishes;
        const relocation_graph_hooks = @as(u2, @intFromBool(@hasDecl(Binding, "canRelocate"))) +
            @as(u2, @intFromBool(@hasDecl(Binding, "relocateRoots"))) +
            @as(u2, @intFromBool(@hasDecl(Binding, "relocateCell")));
        const supports_relocation = relocation_graph_hooks == 3;
        const relocation_verify_hooks = @as(u2, @intFromBool(@hasDecl(Binding, "verifyRelocationRoots"))) +
            @as(u2, @intFromBool(@hasDecl(Binding, "verifyRelocationCell")));
        const custom_relocation_storage_hooks = @as(u2, @intFromBool(@hasDecl(Binding, "reserveRelocationCell"))) +
            @as(u2, @intFromBool(@hasDecl(Binding, "releaseRelocationReservation"))) +
            @as(u2, @intFromBool(@hasDecl(Binding, "commitRelocationCell")));
        comptime {
            if (relocation_graph_hooks != 0 and relocation_graph_hooks != 3)
                @compileError("relocation hooks must be supplied as canRelocate/relocateRoots/relocateCell trio");
            if (@hasDecl(Binding, "canRelocateYoung") and !supports_relocation)
                @compileError("canRelocateYoung requires canRelocate/relocateRoots/relocateCell");
            if (custom_relocation_storage_hooks != 0 and custom_relocation_storage_hooks != 3)
                @compileError("relocation storage hooks must be supplied as reserve/release/commit trio");
            if (relocation_verify_hooks != 0 and relocation_verify_hooks != 2)
                @compileError("relocation verification hooks must be supplied as roots/cell pair");
            if (has_owned_cell_iterator and !@hasDecl(Binding, "allCellsUseOwnedStorage"))
                @compileError("ownedCellIterator requires allCellsUseOwnedStorage");
        }
        const OwnedCellIterator = if (has_owned_cell_iterator)
            @typeInfo(@TypeOf(Binding.ownedCellIterator)).@"fn".return_type.?
        else
            void;
        pub const min_nursery_threshold_bytes: usize = 4 * 1024 * 1024;
        pub const default_nursery_threshold_bytes: usize = 4 * 1024 * 1024;
        pub const default_tenuring_age: u8 = 1;
        pub const tenured_age: u8 = std.math.maxInt(u8);
        pub const min_retained_scratch_entries: usize = 4096;
        const publication_shard_count = if (has_owned_cell_iterator) 64 else 0;

        /// One fixed 32-byte header on 64-bit targets: stable identity, the
        /// all-cells link, checked payload size, kind/age, and five independently
        /// updated concurrent state bits packed into one atomic byte.
        const header_magic: u64 = 0x7a67_6763_5f68_6561;
        pub const header_marked: u8 = 1 << 0;
        pub const header_young: u8 = 1 << 1;
        pub const header_remembered_owner: u8 = 1 << 2;
        pub const header_remembered_target: u8 = 1 << 3;
        const header_minor_survivor: u8 = 1 << 4;
        /// Set during one minor cycle on a traced or weak-processed cell that
        /// was observed referring to a young cell. Sweep consumes it to decide
        /// which promoted cells and old remembered owners must keep a card.
        pub const header_young_edge: u8 = 1 << 5;
        /// Transient per-cycle dedup bit for `weak_containers` so a cell
        /// traced twice (e.g. via `deferToFinish`) is queued only once.
        const header_weak_queued: u8 = 1 << 6;
        /// Opt-in mark-stack overflow bit: set when `mark_overflow_recovery`
        /// is enabled and `mark_stack` cannot grow, allowing marking to finish
        /// by scanning overflowed headers without allocating scratch memory.
        const header_overflow: u8 = 1 << 7;
        pub const Header = struct {
            magic: u64,
            stable_id: StableCellId,
            next: ?*Header,
            size: u32,
            kind: Kind,
            age: u8,
            flags: u8,
        };

        comptime {
            if (@sizeOf(usize) == 8 and @sizeOf(Header) != 32)
                @compileError("zig-gc Header must remain 32 bytes on 64-bit targets");
            if (@offsetOf(Header, "magic") != @offsetOf(relocation_mod.InlineForwardHeader, "magic") or
                @offsetOf(Header, "stable_id") != @offsetOf(relocation_mod.InlineForwardHeader, "forwarded_payload"))
            {
                @compileError("zig-gc Header prefix must match InlineForwardHeader for in-header forwarding");
            }
        }

        pub inline fn headerFlagLoad(h: *const Header, mask: u8, comptime order: std.builtin.AtomicOrder) bool {
            return @atomicLoad(u8, &h.flags, order) & mask != 0;
        }

        inline fn headerPayloadSize(h: *const Header) usize {
            return h.size;
        }

        pub inline fn headerFlagStore(h: *Header, mask: u8, value: bool, comptime order: std.builtin.AtomicOrder) void {
            if (value) {
                _ = @atomicRmw(u8, &h.flags, .Or, mask, order);
            } else {
                _ = @atomicRmw(u8, &h.flags, .And, ~mask, order);
            }
        }

        pub inline fn headerFlagSetIfClear(h: *Header, mask: u8, comptime order: std.builtin.AtomicOrder) bool {
            if ((@atomicLoad(u8, &h.flags, .monotonic) & mask) != 0) return false;
            return (@atomicRmw(u8, &h.flags, .Or, mask, order) & mask) == 0;
        }

        inline fn headerFlagSetPlain(h: *Header, mask: u8) void {
            h.flags |= mask;
        }

        inline fn headerFlagClearPlain(h: *Header, mask: u8) void {
            h.flags &= ~mask;
        }

        /// Fixed offset from a header to its payload. 16-byte aligned so any
        /// cell whose `@alignOf <= 16` (every normal Zig struct on 64-bit) is
        /// correctly aligned, and `payload - header_stride` recovers the header
        /// in O(1) regardless of cell type.
        pub const header_stride = std.mem.alignForward(usize, @sizeOf(Header), 16);
        pub const cell_header_size: usize = header_stride;
        pub const cell_alignment: usize = 16;

        /// Uniform heap walk. Exact owned-storage bindings enumerate their
        /// published slots in slab order; every other binding retains the
        /// intrusive-list fallback. Owned iteration is only requested at a
        /// heap-quiescent boundary or while `alloc_lock` excludes publication.
        const CellIterator = struct {
            heap: *Self,
            intrusive: ?*Header,
            owned: OwnedCellIterator = undefined,
            use_owned: bool = false,

            fn init(heap: *Self) @This() {
                var result = @This(){ .heap = heap, .intrusive = heap.all };
                if (comptime has_owned_cell_iterator) {
                    if (heap.bindingAllCellsUseOwnedStorage()) {
                        result.owned = Binding.ownedCellIterator(heap.ctx);
                        result.use_owned = true;
                    }
                }
                return result;
            }

            fn next(self: *@This()) ?*Header {
                if (comptime has_owned_cell_iterator) {
                    if (self.use_owned) {
                        const allocation = self.owned.next() orelse return null;
                        return @ptrCast(@alignCast(allocation));
                    }
                }
                const header = self.intrusive orelse return null;
                self.intrusive = header.next;
                return header;
            }
        };

        const PublicationShard = struct {
            active: std.atomic.Value(usize) = .init(0),
            live_cells: std.atomic.Value(usize) = .init(0),
            live_bytes: std.atomic.Value(usize) = .init(0),
            young_lock: std.atomic.Value(u32) = .init(0),
            young_head: ?*Header = null,
            young_tail: ?*Header = null,
        };

        // Keep independent mutator counters on separate cache lines. The
        // binding's owned bitmap remains the authoritative cell walk; shards
        // carry only aggregate deltas since the last collector fold.
        const CacheAlignedPublicationShard = struct {
            shard: PublicationShard align(std.atomic.cache_line) = .{},
        };

        const PublicationTotals = struct {
            live_cells: usize = 0,
            live_bytes: usize = 0,
            young_cells: usize = 0,
            young_bytes: usize = 0,
        };

        /// Exact backing allocation size for a cell payload type. Embedders that
        /// claim all cells use owned storage use this in an exhaustive comptime
        /// proof over their cell taxonomy.
        pub fn cellAllocationBytes(comptime T: type) usize {
            if (@sizeOf(T) > std.math.maxInt(u32))
                @compileError("zig-gc cell payload exceeds the 32-bit header size field");
            return header_stride + @sizeOf(T);
        }

        /// Exact backing allocation size for a cell payload with `extra_bytes`
        /// of trailing flexible storage. Returns `error.OutOfMemory` if the
        /// combined payload exceeds the 32-bit header size field.
        pub fn cellAllocationBytesExtra(comptime T: type, extra_bytes: usize) error{OutOfMemory}!usize {
            const payload_bytes = std.math.add(usize, @sizeOf(T), extra_bytes) catch return error.OutOfMemory;
            if (payload_bytes > std.math.maxInt(u32)) return error.OutOfMemory;
            return std.math.add(usize, header_stride, payload_bytes) catch return error.OutOfMemory;
        }

        backing: std.mem.Allocator,
        /// Scratch allocator for the collector's own bookkeeping that the marker
        /// thread and a mutator both touch during a *concurrent* mark — the
        /// `mark_stack` (grown by the marker) and `barrier_buf` (grown by the
        /// mutator's barrier/born-grey path). Defaults to `backing`, so M1/M2 are
        /// byte-identical; for concurrent marking (M3) the embedder installs a
        /// thread-safe allocator via `setAuxAllocator` so these two threads don't
        /// race on a shared non-thread-safe allocator. Cell slabs stay on
        /// `backing`, which only the (GIL-serialized) mutator allocates from
        /// while the marker runs, so it needs no such guarantee.
        aux: std.mem.Allocator = undefined,
        ctx: *Binding,
        /// Intrusive singly-linked list of every live cell (sweep walks it).
        all: ?*Header = null,
        /// Incremental sweep state (single-mutator full collections only):
        /// `sweep_cursor` holds the remaining unswept cells detached from
        /// `all`, while surviving old cells accumulate into
        /// `sweep_survivors_head..tail` and newly allocated cells land in `all`.
        sweeping: bool = false,
        sweep_cursor: ?*Header = null,
        sweep_survivors_head: ?*Header = null,
        sweep_survivors_tail: ?*Header = null,
        sweep_new_tail: ?*Header = null,
        /// Intrusive young-only list used when `ownedCellIterator` replaces
        /// `all`, keeping minor whiten/weak/sweep strictly O(young) instead of
        /// scanning every old cell in owned storage.
        young_all: ?*Header = null,
        /// Exact live-payload set for broad "maybe managed" barrier/root
        /// inputs. The all-list remains authoritative; this set is a fast path
        /// maintained under `alloc_lock` alongside `all`. Storing only the
        /// payload address halves memory vs storing `*Header` (`payload - 32`).
        payload_index: std.AutoHashMapUnmanaged(usize, void) = .empty,
        /// True while every non-owned live cell is guaranteed present in
        /// `payload_index`. Only a `put` OOM or disabling the index clears
        /// this flag, allowing negative lookups in `headerForPayload` to
        /// return in O(1) without walking the entire heap under `alloc_lock`.
        payload_index_complete: bool = true,
        payload_index_enabled: bool = true,
        auto_trim_scratch: bool = true,
        /// Large owned batches may publish through one stable per-thread shard
        /// without acquiring or modifying a heap-wide word. Collectors close
        /// this read-mostly gate and drain active publishers before folding the
        /// aggregate deltas. Marking keeps it closed and uses the proven global
        /// born-grey path.
        sharded_publication_gate: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(true),
        publication_shards: [publication_shard_count]CacheAlignedPublicationShard = @splat(.{}),
        live_cells: usize = 0,
        bytes_live: usize = 0,
        /// Native/external bytes owned by live GC cells (e.g. ArrayBuffer
        /// backing stores) reported via `addExternalBytes`/`subExternalBytes`.
        /// Factored into `shouldCollect()` and `shouldCollectOld()` so small
        /// wrapper cells owning huge native allocations still trigger GC.
        external_bytes: std.atomic.Value(usize) = .init(0),
        /// Collect when `bytes_live + external_bytes` crosses this; reset to
        /// `clamp(bytes_live * growth_factor_pct / 100, min_threshold_bytes, max_threshold_bytes)`
        /// after a full collection.
        threshold_bytes: usize = 64 * 1024,
        min_threshold_bytes: usize = 64 * 1024,
        max_threshold_bytes: usize = std.math.maxInt(usize),
        growth_factor_pct: u16 = 200,
        mark_stack: std.ArrayListUnmanaged(*Header) = .empty,
        weak_slots: std.ArrayListUnmanaged(*?*anyopaque) = .empty,
        /// Weak roots owned by concurrent embedders. Unlike cell-internal weak
        /// slots, these may be read or cleared while marking is active, so the
        /// collector snapshots with acquire and clears with a compare-exchange.
        weak_atomic_slots: std.ArrayListUnmanaged(*std.atomic.Value(?*anyopaque)) = .empty,
        /// Marked weak containers collected during tracing when the binding
        /// supplies `isWeakContainer(kind)`, avoiding full-heap walks on every
        /// ephemeron fixpoint iteration and `afterWeak` pass.
        weak_containers: std.ArrayListUnmanaged(*Header) = .empty,
        last_weak_slots_peak: usize = 0,
        last_weak_atomic_slots_peak: usize = 0,
        last_weak_containers_peak: usize = 0,
        marked_count: usize = 0,
        collections: usize = 0,
        full_collections: usize = 0,
        last_full_collection_bytes: usize = 0,
        minor_collections: usize = 0,
        promoted_cells: usize = 0,
        promoted_bytes: usize = 0,
        young_cells: usize = 0,
        young_bytes: usize = 0,
        last_minor_young_bytes: usize = 0,
        last_minor_reclaimed_bytes: usize = 0,
        last_minor_survived_cells: usize = 0,
        last_minor_survived_bytes: usize = 0,
        last_minor_promoted_bytes: usize = 0,
        total_minor_young_bytes: usize = 0,
        total_minor_reclaimed_bytes: usize = 0,
        total_minor_survived_bytes: usize = 0,
        total_minor_promoted_bytes: usize = 0,
        moving_minor_collections: usize = 0,
        last_minor_moved_cells: usize = 0,
        last_minor_moved_bytes: usize = 0,
        total_minor_moved_cells: usize = 0,
        total_minor_moved_bytes: usize = 0,
        minor_move_failures: usize = 0,
        full_compactions: usize = 0,
        total_compacted_cells: usize = 0,
        total_compacted_bytes: usize = 0,
        total_allocated_cells: usize = 0,
        total_allocated_bytes: usize = 0,
        total_reclaimed_cells: usize = 0,
        total_reclaimed_bytes: usize = 0,
        peak_live_cells: usize = 0,
        peak_live_bytes: usize = 0,
        /// Number of mark attempts abandoned before sweep, including incomplete
        /// work publication and parallel finishes that could not stabilize. An
        /// aborted attempt frees no cells and retries from a freshly whitened graph.
        aborted_collections: usize = 0,
        nursery_threshold_bytes: usize = default_nursery_threshold_bytes,
        /// Floor of the adaptive nursery threshold; see `setNurseryMinimumBytes`.
        nursery_minimum_bytes: usize = min_nursery_threshold_bytes,
        /// Optional ceiling on the adaptive nursery threshold; see `setNurseryMaxBytes`.
        nursery_max_bytes: usize = std.math.maxInt(usize),
        tenuring_age: u8 = default_tenuring_age,
        moving_nursery_enabled: bool = false,
        moving_minor_cycle: bool = false,
        minor_survivors: std.ArrayListUnmanaged(*Header) = .empty,
        minor_survivors_complete: bool = true,
        minor_retired_owners: std.ArrayListUnmanaged(*Header) = .empty,
        minor_had_remembered_targets: bool = false,
        relocation_records: std.ArrayListUnmanaged(RelocationRecordType) = .empty,
        collection_kind: CollectionKind = .full,
        remembered_owners: std.ArrayListUnmanaged(*Header) = .empty,
        remembered_targets: std.ArrayListUnmanaged(*Header) = .empty,
        /// Old cells of `Binding.traceOldOnMinor` kinds must sit in the
        /// remembered set for every minor cycle. Promotion and pruning keep
        /// them there, so the full-heap search for them is needed only after
        /// something empties the set or tenures cells without remembering them.
        old_on_minor_scan_pending: bool = true,
        /// True while no young cell carries a mark bit. A successful minor
        /// sweep clears the mark of every survivor that stays young, and a
        /// full sweep leaves no young cell, so the next minor can skip the
        /// pass that whitened the nursery (a header touch per young cell,
        /// mostly cache misses). Any abandoned attempt can leave marks behind,
        /// so it clears this and the next minor whitens explicitly.
        young_marks_clear: bool = true,
        /// True while NO cell in the heap carries `header_marked`. A completed
        /// non-parallel sweep clears `header_marked` on every survivor as it
        /// walks it, allowing the next full collection to skip the entire O(N)
        /// whiten pass. Aborted cycles and parallel sweeps clear this flag so
        /// the next full cycle whitens explicitly.
        all_marks_clear: bool = true,
        /// Weak-pass attribution: `isLive` notes a young referent here while the
        /// sweep runs a binding weak hook for one cell.
        weak_probe_young: bool = false,
        /// Stamp of the current minor trace attempt; see `Visitor.minorTraceEpoch`.
        minor_trace_epoch: u64 = 0,
        remember_lock: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
        nursery_force_full: std.atomic.Value(bool) = .init(false),
        /// True between `startMarking` and `finishMarking`: an incremental mark
        /// is in progress and the mutator runs between `markStep`s. While set,
        /// the insertion `writeBarrier` shades stored-into cells grey, and freshly
        /// allocated cells are born grey (so they survive the in-progress cycle
        /// and their creation-time field writes are caught when traced; later
        /// stores are caught by the barrier). M3 runs this phase concurrently
        /// with mutators (`concurrent`); M2 keeps it under the GIL.
        ///
        /// Atomic because the *parallel* M3 model toggles it on the collector
        /// while peer mutators read it on their `create` / `writeBarrier` hot
        /// paths with no GIL. The load is `.acquire` / store `.release`, which
        /// on x86_64/arm64 is a plain `mov` — the M1/M2 fast path is unchanged.
        marking: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
        /// Co-located on the same read-mostly cache line as `marking` so hot
        /// write barriers check both flags from a single cache line.
        nursery_enabled: bool = false,
        /// Sticky for one mark attempt. Mark claims precede worklist publication,
        /// so any append failure makes the current closure incomplete; every
        /// sweep boundary checks this flag and aborts without freeing cells.
        mark_work_failed: std.atomic.Value(bool) = .init(false),
        /// When true, mark-stack OOMs fall back to in-header `header_overflow`
        /// rescanning instead of aborting the cycle, enabling reclamation even
        /// under complete memory exhaustion.
        mark_overflow_recovery: bool = false,
        mark_overflow: std.atomic.Value(bool) = .init(false),
        /// Number of worker threads used for stop-the-world full marking
        /// (`1` = single-threaded default; values `> 1` fan out large graphs
        /// across a persistent Futex-parked worker pool with retained stacks).
        mark_threads: usize = 1,
        mark_pool: ?*MarkPool = null,
        /// True during a *concurrent* mark (M3): the marker runs on its own
        /// thread while mutators keep executing. The mark-claim then uses an
        /// atomic compare-and-set on the cell's mark bit (so marker and mutator
        /// never double-push), and the mutator's `writeBarrier` hands greyed
        /// cells to the marker through the lock-guarded `barrier_buf` instead of
        /// touching the marker-private `mark_stack`. Atomic for the same reason
        /// as `marking` — peer mutators read it lock-free under parallel M3.
        concurrent: std.atomic.Value(bool) = .init(false),
        /// Mutator→marker hand-off buffer for concurrent marking, guarded by
        /// `barrier_lock` (a brief atomic spinlock; no std.Thread.Mutex in this
        /// zig). The marker drains it into `mark_stack` between local rounds.
        barrier_buf: std.ArrayListUnmanaged(*Header) = .empty,
        barrier_lock: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
        /// Cells allocated *during* a concurrent mark. They are born marked (so
        /// the in-progress cycle never sweeps them) but are NOT handed to the
        /// marker mid-cycle — the mutator is still initializing the payload, so
        /// tracing it concurrently would read a half-built cell (and race the
        /// init that overwrites a per-object lock). Instead they accumulate here
        /// (mutator-private) and are folded into the mark stack at the
        /// world-stopped `finishConcurrentMark`, where the mutator is quiescent
        /// and every payload is complete. Uses `aux` (page allocator) so it
        /// doesn't contend with the marker's `mark_stack` on the cell backing.
        born_concurrent: std.ArrayListUnmanaged(*Header) = .empty,
        /// Cells the marker chose to *trace* at the world-stopped finish rather
        /// than mid-cycle (via `Visitor.deferToFinish`) — those whose mutable
        /// storage can't be read safely while the mutator runs. They are already
        /// marked (won't be swept); only their outgoing edges are discovered at
        /// finish. Marker-thread-private during rounds; drained at finish after
        /// the marker has joined. Uses `aux`.
        deferred_trace: std.ArrayListUnmanaged(*Header) = .empty,
        /// True when *multiple* mutators allocate concurrently (the post-GIL
        /// model). Then `create`'s shared-state bookkeeping — the `all`-list
        /// prepend, the live/bytes counters, and the born-cell hand-off — runs
        /// under `alloc_lock`, and `backing` must itself be thread-safe. Off (the
        /// default, and today's single-GIL'd-mutator model) → that bookkeeping is
        /// lock-free, so single-threaded allocation pays nothing.
        parallel: bool = false,
        /// True when a dedicated marker thread can read allocation metadata
        /// (`all`, `payload_index`, address snapshots) while the single mutator
        /// keeps allocating. This is intentionally distinct from `parallel`:
        /// there is still only one allocator-mutator, so the embedder must not
        /// take the parallel finish/abort path merely to make marker lookups
        /// TSan-clean.
        concurrent_marker_metadata: bool = false,
        alloc_lock: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
        /// Test-only telemetry used to prove batched publication acquires the
        /// heap metadata lock once. The increment compiles out of release
        /// builds; keeping the field unconditional avoids changing Self's type
        /// between test declarations.
        alloc_lock_acquisitions_for_testing: usize = 0,
        sharded_publications_for_testing: std.atomic.Value(usize) = .init(0),
        /// Address-sorted snapshot of live cell extents, used to answer interior
        /// pointer queries (`markConservativeWord`) in O(log n) instead of an
        /// O(n) walk of the `all` list per word. Built lazily on the first
        /// conservative mark within a collection (so precise collections never
        /// pay for it) and reused for the rest of that collection's mark phase,
        /// which neither allocates nor frees cells. See `headerForInteriorAddress`.
        addr_index: std.ArrayListUnmanaged(AddrEntry) = .empty,
        addr_index_built: std.atomic.Value(bool) = .init(false),
        addr_index_lock: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),

        const AddrEntry = struct { start: usize, end: usize, header: *Header };
        const CollectionKind = enum { full, minor };
        const VisitorMode = enum { dynamic, full_stw, full_concurrent, minor };

        /// Small stack-allocated multi-bucket release cache for bindings that
        /// implement `freeCellStorageBatch`. Keeps up to 4 active size classes
        /// batched simultaneously so interleaved allocations (e.g. strings and
        /// objects) don't collapse to single-cell flushes.
        const ReleaseBatchCache = struct {
            const bucket_count = 4;
            const bucket_capacity = 64;
            const Bucket = struct {
                bytes: usize = 0,
                len: usize = 0,
                items: [bucket_capacity]*anyopaque = undefined,
            };

            buckets: [bucket_count]Bucket = @splat(.{}),

            fn push(self: *@This(), ctx: *Binding, total: usize, allocation: *anyopaque) void {
                var empty_idx: ?usize = null;
                var fullest_idx: usize = 0;
                for (&self.buckets, 0..) |*bucket, i| {
                    if (bucket.len != 0 and bucket.bytes == total) {
                        bucket.items[bucket.len] = allocation;
                        bucket.len += 1;
                        if (bucket.len == bucket_capacity) {
                            Binding.freeCellStorageBatch(ctx, bucket.bytes, &bucket.items);
                            bucket.len = 0;
                        }
                        return;
                    }
                    if (bucket.len == 0 and empty_idx == null) empty_idx = i;
                    if (bucket.len > self.buckets[fullest_idx].len) fullest_idx = i;
                }
                const target_idx = empty_idx orelse blk: {
                    const victim = &self.buckets[fullest_idx];
                    Binding.freeCellStorageBatch(ctx, victim.bytes, victim.items[0..victim.len]);
                    victim.len = 0;
                    break :blk fullest_idx;
                };
                const bucket = &self.buckets[target_idx];
                bucket.bytes = total;
                bucket.items[0] = allocation;
                bucket.len = 1;
            }

            fn flushAll(self: *@This(), ctx: *Binding) void {
                for (&self.buckets) |*bucket| {
                    if (bucket.len != 0) {
                        Binding.freeCellStorageBatch(ctx, bucket.bytes, bucket.items[0..bucket.len]);
                        bucket.len = 0;
                    }
                }
            }
        };

        const CommitBatchCache = struct {
            const bucket_count = 4;
            const bucket_capacity = 64;
            const Bucket = struct {
                bytes: usize = 0,
                len: usize = 0,
                old_items: [bucket_capacity]*anyopaque = undefined,
                new_items: [bucket_capacity]*anyopaque = undefined,
            };

            buckets: [bucket_count]Bucket = @splat(.{}),

            fn push(self: *@This(), ctx: *Binding, total: usize, old_alloc: *anyopaque, new_alloc: *anyopaque) void {
                var empty_idx: ?usize = null;
                var fullest_idx: usize = 0;
                for (&self.buckets, 0..) |*bucket, i| {
                    if (bucket.len != 0 and bucket.bytes == total) {
                        bucket.old_items[bucket.len] = old_alloc;
                        bucket.new_items[bucket.len] = new_alloc;
                        bucket.len += 1;
                        if (bucket.len == bucket_capacity) {
                            Binding.commitRelocationBatch(ctx, bucket.bytes, &bucket.old_items, &bucket.new_items);
                            bucket.len = 0;
                        }
                        return;
                    }
                    if (bucket.len == 0 and empty_idx == null) empty_idx = i;
                    if (bucket.len > self.buckets[fullest_idx].len) fullest_idx = i;
                }
                const target_idx = empty_idx orelse blk: {
                    const victim = &self.buckets[fullest_idx];
                    Binding.commitRelocationBatch(ctx, victim.bytes, victim.old_items[0..victim.len], victim.new_items[0..victim.len]);
                    victim.len = 0;
                    break :blk fullest_idx;
                };
                const bucket = &self.buckets[target_idx];
                bucket.bytes = total;
                bucket.old_items[0] = old_alloc;
                bucket.new_items[0] = new_alloc;
                bucket.len = 1;
            }

            fn flushAll(self: *@This(), ctx: *Binding) void {
                for (&self.buckets) |*bucket| {
                    if (bucket.len != 0) {
                        Binding.commitRelocationBatch(ctx, bucket.bytes, bucket.old_items[0..bucket.len], bucket.new_items[0..bucket.len]);
                        bucket.len = 0;
                    }
                }
            }
        };

        pub const Visitor = VisitorFor(.dynamic);

        fn VisitorFor(comptime mode: VisitorMode) type {
            return struct {
                const V = @This();
                heap: *Self,
                /// Local diagnostic mirror of a collector scratch failure. The
                /// Heap's sticky attempt flag is authoritative: every mark-work
                /// failure aborts before weak clearing or sweep.
                oom: bool = false,
                /// Minor cycles only: set when the cell being traced refers to a
                /// young cell. Collector loops reset it per traced cell and copy it
                /// into `header_young_edge`.
                young_edge: bool = false,

                inline fn isMinor(v: *const V) bool {
                    return switch (mode) {
                        .minor => true,
                        .full_stw, .full_concurrent => false,
                        .dynamic => v.heap.collection_kind == .minor,
                    };
                }

                inline fn pushMarkStack(v: *V, h: *Header) void {
                    if (v.heap.mark_stack.items.len < v.heap.mark_stack.capacity) {
                        v.heap.mark_stack.appendAssumeCapacity(h);
                        return;
                    }
                    v.pushMarkStackSlow(h);
                }

                fn pushMarkStackSlow(v: *V, h: *Header) void {
                    @branchHint(.cold);
                    v.heap.mark_stack.append(v.heap.aux, h) catch {
                        if (v.heap.mark_overflow_recovery) {
                            if (comptime mode == .full_concurrent or mode == .dynamic)
                                headerFlagStore(h, header_overflow, true, .release)
                            else
                                headerFlagSetPlain(h, header_overflow);
                            v.heap.mark_overflow.store(true, .release);
                            return;
                        }
                        v.oom = true;
                        v.heap.noteMarkWorkFailure();
                    };
                }

                fn panicInvalidCell(cell: *anyopaque) noreturn {
                    @branchHint(.cold);
                    std.debug.panic("GC mark of non-GC cell at 0x{x}", .{@intFromPtr(cell)});
                }

                /// Mark a strong reference. Null-safe and idempotent (tri-color:
                /// white→grey on first sight, pushed once). The white→grey claim is
                /// atomic under a concurrent mark so the marker and a mutator's
                /// `writeBarrier` never both push the same cell.
                pub inline fn mark(v: *V, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    v.markNonNull(p);
                }

                /// Mark a non-null strong reference without an extra null branch.
                pub inline fn markNonNull(v: *V, cell: *anyopaque) void {
                    const h = Self.headerOf(cell);
                    if (h.magic != header_magic) panicInvalidCell(cell);
                    v.markHeader(h);
                }

                /// Mark a contiguous slice of optional strong references with
                /// lookahead prefetching to hide pointer-chase cache latency.
                pub fn markSlice(v: *V, cells: []const ?*anyopaque) void {
                    for (cells, 0..) |cell, i| {
                        if (i + 2 < cells.len) {
                            if (cells[i + 2]) |ahead|
                                @prefetch(Self.headerOf(ahead), .{ .rw = .read, .locality = 1 });
                        }
                        if (cell) |p| v.markNonNull(p);
                    }
                }

                /// Labeled edge variants let bindings retain precise provenance in
                /// corruption diagnostics without adding work to successful marks.
                pub fn markProperty(v: *V, name: []const u8, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    const h = Self.headerOf(p);
                    if (h.magic != header_magic) std.debug.panic(
                        "GC mark of non-GC cell at 0x{x} from property {s}",
                        .{ @intFromPtr(p), name },
                    );
                    v.markHeader(h);
                }

                pub fn markIndex(v: *V, index: usize, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    const h = Self.headerOf(p);
                    if (h.magic != header_magic) std.debug.panic(
                        "GC mark of non-GC cell at 0x{x} from index {d}",
                        .{ @intFromPtr(p), index },
                    );
                    v.markHeader(h);
                }

                pub fn markVariable(v: *V, name: []const u8, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    const h = Self.headerOf(p);
                    if (h.magic != header_magic) std.debug.panic(
                        "GC mark of non-GC cell at 0x{x} from variable {s}",
                        .{ @intFromPtr(p), name },
                    );
                    v.markHeader(h);
                }

                pub fn markInternal(v: *V, name: []const u8, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    const h = Self.headerOf(p);
                    if (h.magic != header_magic) std.debug.panic(
                        "GC mark of non-GC cell at 0x{x} from internal slot {s}",
                        .{ @intFromPtr(p), name },
                    );
                    v.markHeader(h);
                }

                inline fn markHeader(v: *V, h: *Header) void {
                    switch (mode) {
                        .minor => {
                            const flags = h.flags;
                            if ((flags & header_young) == 0) return;
                            // An edge to a cell this cycle promotes becomes old-to-old;
                            // only a child that stays young needs its referrer carded.
                            if (h.age +| 1 < v.heap.tenuring_age) v.young_edge = true;
                            if ((flags & header_marked) != 0) return;
                            h.flags = flags | header_marked;
                            v.heap.marked_count += 1;
                            if (!isLeafKind(h.kind)) v.pushMarkStack(h);
                        },
                        .full_stw => {
                            const flags = h.flags;
                            if ((flags & header_marked) != 0) return;
                            h.flags = flags | header_marked;
                            v.heap.marked_count += 1;
                            if (!isLeafKind(h.kind)) v.pushMarkStack(h);
                        },
                        .full_concurrent => {
                            if (!headerFlagSetIfClear(h, header_marked, .acq_rel)) return;
                            _ = @atomicRmw(usize, &v.heap.marked_count, .Add, 1, .monotonic);
                            if (!isLeafKind(h.kind)) v.pushMarkStack(h);
                        },
                        .dynamic => {
                            if (v.heap.collection_kind == .minor) {
                                if (!headerFlagLoad(h, header_young, .monotonic)) return;
                                if (h.age +| 1 < v.heap.tenuring_age) v.young_edge = true;
                            }
                            if (!v.heap.claimMark(h)) return; // already grey/black
                            if (!isLeafKind(h.kind)) v.pushMarkStack(h);
                        },
                    }
                }

                /// Whether `cell` is one of this heap's managed payloads. Bindings use
                /// this before marking legacy/embedder pointers that may still point
                /// outside the GC heap.
                pub fn isManaged(v: *V, cell: ?*anyopaque) bool {
                    const p = cell orelse return false;
                    return v.heap.headerForPayload(p) != null;
                }

                /// Whether a cell is already black/grey in the current collection.
                /// Used by ephemeron tables: if the key is live, the value is a
                /// strong edge; if the key stays white, the entry is weak.
                pub fn isMarked(v: *V, cell: ?*anyopaque) bool {
                    const p = cell orelse return false;
                    const h = Self.headerOf(p);
                    std.debug.assert(h.magic == header_magic);
                    if (v.isMinor()) {
                        const raw = @atomicLoad(u8, &h.flags, .monotonic);
                        if ((raw & header_young) == 0) return true;
                        if (h.age +| 1 < v.heap.tenuring_age) v.young_edge = true;
                        return (raw & header_marked) != 0;
                    }
                    return headerFlagLoad(h, header_marked, .monotonic);
                }

                /// Conservatively mark a machine word if it points at the payload
                /// of a managed cell.
                pub fn markConservativeWord(v: *V, word: usize) void {
                    const h = v.heap.headerForInteriorAddress(word) orelse return;
                    v.markHeader(h);
                }

                /// Scan a word-aligned range, inclusive of `start` and spanning
                /// `words` machine words. The caller owns choosing safe stack or
                /// register-spill bounds for its platform.
                pub fn markConservativeWords(v: *V, start: [*]const usize, words: usize) void {
                    var i: usize = 0;
                    while (i < words) : (i += 1) v.markConservativeWord(start[i]);
                }

                /// Nonzero only while a stop-the-world minor cycle traces: a stamp
                /// unique to this attempt across every heap.
                pub fn minorTraceEpoch(v: *V) u64 {
                    return switch (mode) {
                        .minor => v.heap.minor_trace_epoch,
                        .full_stw, .full_concurrent => 0,
                        .dynamic => if (v.heap.collection_kind == .minor) v.heap.minor_trace_epoch else 0,
                    };
                }

                /// Whether this trace is running on the marker thread *concurrently*
                /// with live mutators (M3).
                pub fn concurrent(v: *V) bool {
                    return switch (mode) {
                        .full_concurrent => true,
                        .full_stw, .minor => false,
                        .dynamic => v.heap.concurrent.load(.acquire),
                    };
                }

                /// Defer this (already-marked) cell's *tracing* to the world-stopped
                /// `finishConcurrentMark`.
                pub fn deferToFinish(v: *V, cell: *anyopaque) void {
                    v.heap.deferred_trace.append(v.heap.aux, Self.headerOf(cell)) catch {
                        v.oom = true;
                        v.heap.noteMarkWorkFailure();
                    };
                }

                /// A weak slot may be cleared only by a cycle that processes its
                /// owner, so a young weak target keeps the owner carded.
                fn noteWeakReferent(v: *V, target: *anyopaque) void {
                    if (!v.isMinor()) return;
                    const addr = @intFromPtr(target);
                    if (addr < header_stride or (addr & 15) != 0) return;
                    // Weak registration can run inside the sweep's ephemeron drain,
                    // which holds `alloc_lock`; use only lock-free header checks.
                    const candidate = Self.headerOf(target);
                    if (comptime @hasDecl(Binding, "ownsCellAllocation")) {
                        if (v.heap.bindingOwnsCellAllocation(@ptrCast(candidate)) and candidate.magic == header_magic) {
                            if (headerFlagLoad(candidate, header_young, .monotonic) and
                                candidate.age +| 1 < v.heap.tenuring_age)
                            {
                                v.young_edge = true;
                            }
                        } else if (v.heap.tenuring_age > 1) {
                            v.young_edge = true;
                        }
                    } else {
                        if (candidate.magic == header_magic and
                            headerFlagLoad(candidate, header_young, .monotonic) and
                            candidate.age +| 1 < v.heap.tenuring_age)
                        {
                            v.young_edge = true;
                        }
                    }
                }

                /// Register a weak slot. After marking completes, if its target
                /// stayed white the slot is set to null (the cell is dying).
                pub fn markWeak(v: *V, slot: *?*anyopaque) void {
                    if (slot.*) |target| v.noteWeakReferent(target);
                    const h = v.heap;
                    if (comptime mode == .full_stw or mode == .minor) {
                        if (!h.syncAllocMetadata() and h.weak_slots.items.len < h.weak_slots.capacity) {
                            h.weak_slots.appendAssumeCapacity(slot);
                            return;
                        }
                    } else if (!h.syncAllocMetadata() and !h.concurrent.load(.acquire) and
                        h.weak_slots.items.len < h.weak_slots.capacity)
                    {
                        h.weak_slots.appendAssumeCapacity(slot);
                        return;
                    }
                    h.lockWeak();
                    defer h.unlockWeak();
                    h.weak_slots.append(h.aux, slot) catch {
                        v.oom = true;
                        h.noteMarkWorkFailure();
                    };
                }

                /// Register an externally synchronized weak slot. Clearing uses a
                /// CAS so a concurrent embedder clear cannot race a plain store and
                /// a future retargeting API cannot lose a newly published target.
                pub fn markWeakAtomic(v: *V, slot: *std.atomic.Value(?*anyopaque)) void {
                    if (slot.load(.acquire)) |target| v.noteWeakReferent(target);
                    const h = v.heap;
                    if (comptime mode == .full_stw or mode == .minor) {
                        if (!h.syncAllocMetadata() and h.weak_atomic_slots.items.len < h.weak_atomic_slots.capacity) {
                            h.weak_atomic_slots.appendAssumeCapacity(slot);
                            return;
                        }
                    } else if (!h.syncAllocMetadata() and !h.concurrent.load(.acquire) and
                        h.weak_atomic_slots.items.len < h.weak_atomic_slots.capacity)
                    {
                        h.weak_atomic_slots.appendAssumeCapacity(slot);
                        return;
                    }
                    h.lockWeak();
                    defer h.unlockWeak();
                    h.weak_atomic_slots.append(h.aux, slot) catch {
                        v.oom = true;
                        h.noteMarkWorkFailure();
                    };
                }
            };
        }

        pub fn init(backing: std.mem.Allocator, ctx: *Binding) Self {
            return .{ .backing = backing, .aux = backing, .ctx = ctx };
        }

        /// Install a thread-safe scratch allocator for concurrent marking (M3).
        /// Must be called while no collection runs and no old object is known to
        /// refer to a young one. A no-op conceptually for M1/M2 (leave it as `backing`).
        pub fn setAuxAllocator(self: *Self, aux: std.mem.Allocator) void {
            std.debug.assert(!self.marking.load(.acquire));
            // What the last collection found out about weak references and
            // addresses is of no use to the next one (see trimCollectorScratch).
            self.weak_slots.clearRetainingCapacity();
            self.weak_atomic_slots.clearRetainingCapacity();
            self.weak_containers.clearRetainingCapacity();
            self.addr_index.clearRetainingCapacity();
            self.addr_index_built.store(false, .release);
            // A collection may leave empty lists with room for the next one.
            // They belong to the allocator that they were grown with.
            inline for (.{
                &self.mark_stack,
                &self.weak_slots,
                &self.weak_atomic_slots,
                &self.weak_containers,
                &self.minor_survivors,
                &self.minor_retired_owners,
                &self.relocation_records,
                &self.barrier_buf,
                &self.born_concurrent,
                &self.deferred_trace,
                &self.remembered_owners,
                &self.remembered_targets,
                &self.addr_index,
            }) |list| {
                std.debug.assert(list.items.len == 0);
                list.clearAndFree(self.aux);
            }
            std.debug.assert(self.mark_pool == null);
            self.aux = aux;
        }

        /// Enable multi-mutator allocation (the post-GIL model): `create`'s
        /// shared-state bookkeeping runs under `alloc_lock`. `backing` must be
        /// thread-safe. Leave off (default) for the single-GIL'd-mutator model so
        /// allocation pays no lock.
        /// Enable or disable maintaining the generic `payload_index` hash set.
        /// Precise embedders that never call tolerant barriers or `isManaged`
        /// (and do not use owned slab storage) can disable this to eliminate
        /// per-allocation hash set overhead. Any tolerant query still falls
        /// back safely to `headerForPayloadSlowLocked`.
        /// Enable or disable zero-OOM mark-stack overflow recovery. When enabled,
        /// failing to grow `mark_stack` marks overflowing cells in their header
        /// and rescans them once the stack drains, allowing collection to free
        /// memory even when scratch allocation fails completely.
        /// Configure the number of threads used during stop-the-world full
        /// marking (`1` = single-threaded default). When set `> 1`, `aux` must
        /// be thread-safe (e.g. `std.heap.page_allocator` or `c_allocator`).
        pub fn setMarkThreads(self: *Self, threads: usize) void {
            std.debug.assert(!self.marking.load(.acquire));
            const clamped = @max(threads, 1);
            if (clamped != self.mark_threads) {
                self.destroyMarkPool();
                self.mark_threads = clamped;
            }
        }

        pub fn setMarkOverflowRecoveryEnabled(self: *Self, enabled: bool) void {
            std.debug.assert(!self.marking.load(.acquire));
            self.mark_overflow_recovery = enabled;
        }

        /// Control whether sweep automatically shrinks oversized collector
        /// scratch buffers on completion (default `true`). Latency-sensitive
        /// embedders using incremental `sweepStep` can disable auto-trimming
        /// and invoke `trimCollectorScratch()` manually during idle frames.
        pub fn setAutoTrimScratch(self: *Self, enabled: bool) void {
            std.debug.assert(!self.marking.load(.acquire));
            self.auto_trim_scratch = enabled;
        }

        pub fn setPayloadIndexEnabled(self: *Self, enabled: bool) void {
            std.debug.assert(!self.marking.load(.acquire));
            self.finishSweeping();
            if (self.syncAllocMetadata()) self.lockAlloc();
            defer if (self.syncAllocMetadata()) self.unlockAlloc();
            self.payload_index_enabled = enabled;
            if (!enabled) {
                self.payload_index.clearAndFree(self.backing);
                self.payload_index_complete = false;
            } else if (self.live_cells == 0) {
                self.payload_index_complete = true;
            }
        }

        pub fn setParallel(self: *Self, parallel: bool) void {
            std.debug.assert(!self.marking.load(.acquire));
            self.parallel = parallel;
        }

        /// Serialize allocation metadata against a single dedicated marker
        /// thread. Use this for concurrent marking without enabling the
        /// multi-mutator `parallel` collector protocol.
        pub fn setConcurrentMarkerMetadata(self: *Self, enabled: bool) void {
            std.debug.assert(!self.marking.load(.acquire));
            self.concurrent_marker_metadata = enabled;
        }

        /// Enable the nursery. New cells start at age zero; a minor
        /// collection reclaims unreachable young cells, advances live survivors,
        /// and tenures cells that reach `tenuring_age`. Existing cells stay old,
        /// so enabling this after heap initialization is safe. Disabling with a
        /// pending nursery tenures that entire young prefix without collecting:
        /// later old allocations can therefore never split the prefix before a
        /// re-enable.
        inline fn isNurseryEnabled(self: *const Self) bool {
            if (self.parallel) return @atomicLoad(bool, &self.nursery_enabled, .acquire);
            return self.nursery_enabled;
        }

        inline fn loadMarkingHot(self: *const Self) bool {
            if (self.parallel) return self.marking.load(.acquire);
            return self.marking.load(.monotonic);
        }

        pub fn setNurseryEnabled(self: *Self, enabled: bool) void {
            std.debug.assert(!self.marking.load(.acquire));
            self.finishSweeping();
            if (self.parallel) self.lockAlloc();
            defer if (self.parallel) self.unlockAlloc();
            const reopen_shards = self.closeAndFoldPublicationShards();
            defer if (reopen_shards) self.reopenShardedPublication();
            if (!enabled and self.isNurseryEnabled() and self.young_cells != 0)
                self.tenureYoungPrefix();
            if (!enabled) self.clearRemembered();
            // Cells published while the nursery was off were born old and never
            // considered for the unbarriered-kind remembered set.
            self.old_on_minor_scan_pending = true;
            @atomicStore(bool, &self.nursery_enabled, enabled, .release);
        }

        /// Move every live young survivor after weak processing and sweep.
        /// Embedders must still open their relocation/root-rewrite token at the
        /// stop window; enabling the policy alone never makes an unsafe stack
        /// movable.
        pub fn setMovingNurseryEnabled(self: *Self, enabled: bool) void {
            if (comptime !supports_relocation) {
                std.debug.assert(!enabled);
                self.moving_nursery_enabled = false;
                return;
            }
            std.debug.assert(!self.marking.load(.acquire));
            self.moving_nursery_enabled = enabled;
        }

        pub fn movingNurseryEnabled(self: *const Self) bool {
            return self.moving_nursery_enabled;
        }

        /// Raise or lower the floor the adaptive nursery threshold decays to
        /// (and start from it). Each minor cycle pays a fixed cost for roots and
        /// remembered owners, and a larger nursery lets more short-lived cells
        /// die before they are traced, at the price of that many more young
        /// bytes resident between cycles.
        pub fn setNurseryMinimumBytes(self: *Self, bytes: usize) void {
            std.debug.assert(bytes > 0);
            std.debug.assert(!self.marking.load(.acquire));
            self.nursery_minimum_bytes = bytes;
            self.nursery_threshold_bytes = @min(self.nursery_max_bytes, @max(self.nursery_threshold_bytes, bytes));
        }

        /// Cap the adaptive nursery threshold so sustained high-survival bursts
        /// cannot grow nursery residency indefinitely.
        pub fn setNurseryMaxBytes(self: *Self, bytes: usize) void {
            std.debug.assert(bytes > 0);
            std.debug.assert(!self.marking.load(.acquire));
            self.nursery_max_bytes = bytes;
            self.nursery_threshold_bytes = @min(self.nursery_threshold_bytes, bytes);
        }

        /// Select how many successful minor collections a young cell must
        /// survive before promotion. One preserves the original single-cycle
        /// nursery policy; larger values retain a measured multi-age nursery.
        pub fn setNurseryTenuringAge(self: *Self, age: u8) void {
            std.debug.assert(age > 0 and age < tenured_age);
            std.debug.assert(!self.marking.load(.acquire));
            self.tenuring_age = age;
        }

        /// Configure the minimum full-heap collection threshold (default 64 KiB).
        pub fn setMinThresholdBytes(self: *Self, bytes: usize) void {
            std.debug.assert(bytes > 0);
            std.debug.assert(!self.marking.load(.acquire));
            self.min_threshold_bytes = bytes;
            self.threshold_bytes = @min(self.max_threshold_bytes, @max(self.threshold_bytes, bytes));
        }

        /// Configure an upper bound on the full-heap collection threshold
        /// (default unbounded). Useful for memory-constrained environments.
        pub fn setMaxThresholdBytes(self: *Self, bytes: usize) void {
            std.debug.assert(bytes > 0);
            std.debug.assert(!self.marking.load(.acquire));
            self.max_threshold_bytes = bytes;
            self.threshold_bytes = @min(self.threshold_bytes, bytes);
        }

        /// Configure the post-full-collection growth multiplier as a percentage
        /// (e.g. `200` = 2.0× live bytes, `150` = 1.5×). Must be at least 100.
        pub fn setGrowthFactorPercent(self: *Self, percent: u16) void {
            std.debug.assert(percent >= 100);
            std.debug.assert(!self.marking.load(.acquire));
            self.growth_factor_pct = percent;
        }

        /// Account for native/external memory retained by a GC cell (e.g. an
        /// ArrayBuffer or string backing store). Thread-safe.
        pub fn addExternalBytes(self: *Self, bytes: usize) void {
            if (bytes == 0) return;
            var cur = self.external_bytes.load(.monotonic);
            while (true) {
                const next = cur +| bytes;
                if (self.external_bytes.cmpxchgWeak(cur, next, .release, .monotonic)) |obs| {
                    cur = obs;
                    continue;
                }
                return;
            }
        }

        /// Release previously reported native/external memory (saturating at 0).
        /// Safe to call from finalizers and peer mutators.
        pub fn subExternalBytes(self: *Self, bytes: usize) void {
            if (bytes == 0) return;
            var cur = self.external_bytes.load(.monotonic);
            while (true) {
                const next = cur -| bytes;
                if (self.external_bytes.cmpxchgWeak(cur, next, .release, .monotonic)) |obs| {
                    cur = obs;
                    continue;
                }
                return;
            }
        }

        pub fn externalBytes(self: *const Self) usize {
            return self.external_bytes.load(.acquire);
        }

        pub fn isMarking(self: *const Self) bool {
            return self.marking.load(.acquire);
        }

        pub fn isConcurrentMarking(self: *const Self) bool {
            return self.concurrent.load(.acquire);
        }

        pub fn isSweeping(self: *const Self) bool {
            return self.sweeping;
        }

        /// Race-safe accounting snapshot for embedders that expose heap usage
        /// or collection telemetry. `live_bytes` includes the collector header
        /// and payload allocation for every currently live cell. The
        /// last-full value changes only after a completed full sweep, never
        /// after a nursery-only cycle or an in-progress concurrent mark.
        pub const Accounting = struct {
            live_cells: usize,
            live_bytes: usize,
            external_bytes: usize,
            last_full_collection_bytes: usize,
            collections: usize,
            full_collections: usize,
            minor_collections: usize,
            young_cells: usize,
            young_bytes: usize,
            promoted_cells: usize,
            promoted_bytes: usize,
            tenuring_age: u8,
            last_minor_young_bytes: usize,
            last_minor_reclaimed_bytes: usize,
            last_minor_survived_cells: usize,
            last_minor_survived_bytes: usize,
            last_minor_promoted_bytes: usize,
            /// Historical byte totals across successful minor collections.
            /// These do not reset during a full collection or nursery toggle.
            total_minor_young_bytes: usize,
            total_minor_reclaimed_bytes: usize,
            total_minor_survived_bytes: usize,
            total_minor_promoted_bytes: usize,
            moving_minor_collections: usize,
            last_minor_moved_cells: usize,
            last_minor_moved_bytes: usize,
            total_minor_moved_cells: usize,
            total_minor_moved_bytes: usize,
            minor_move_failures: usize,
            full_compactions: usize,
            total_compacted_cells: usize,
            total_compacted_bytes: usize,
            total_allocated_cells: usize,
            total_allocated_bytes: usize,
            total_reclaimed_cells: usize,
            total_reclaimed_bytes: usize,
            peak_live_cells: usize,
            peak_live_bytes: usize,
            aborted_collections: usize,
        };

        pub const CompactionStatus = enum {
            unsupported,
            no_candidates,
            out_of_memory,
            compacted,
        };

        pub const CompactionResult = struct {
            status: CompactionStatus,
            moved_cells: usize = 0,
            moved_bytes: usize = 0,
        };

        /// Invoke `callback` for every currently live cell at a quiescent
        /// boundary (heap snapshots, leak debugging, diagnostics). Folds
        /// sharded publication deltas first and respects `ownedCellIterator`.
        pub fn forEachCell(
            self: *Self,
            context: anytype,
            comptime callback: fn (@TypeOf(context), CellEntry) void,
        ) void {
            self.finishSweeping();
            if (self.syncAllocMetadata()) self.lockAlloc();
            defer if (self.syncAllocMetadata()) self.unlockAlloc();
            const reopen_shards = self.closeAndFoldPublicationShards();
            defer if (reopen_shards and !self.marking.load(.acquire)) self.reopenShardedPublication();
            var it = self.cellIterator();
            while (it.next()) |h| {
                callback(context, .{
                    .payload = payloadOf(h),
                    .metadata = .{
                        .id = h.stable_id,
                        .kind = h.kind,
                        .size = headerPayloadSize(h),
                    },
                    .young = headerFlagLoad(h, header_young, .acquire),
                    .age = h.age,
                });
            }
        }

        /// Return live cell and byte totals broken down by `Binding.Kind`.
        /// Call at a quiescent boundary.
        pub fn statsByKind(self: *Self) std.EnumArray(Kind, KindStats) {
            self.finishSweeping();
            var stats = std.EnumArray(Kind, KindStats).initFill(.{});
            if (self.syncAllocMetadata()) self.lockAlloc();
            defer if (self.syncAllocMetadata()) self.unlockAlloc();
            const reopen_shards = self.closeAndFoldPublicationShards();
            defer if (reopen_shards and !self.marking.load(.acquire)) self.reopenShardedPublication();
            var it = self.cellIterator();
            while (it.next()) |h| {
                const entry = stats.getPtr(h.kind);
                entry.cells += 1;
                entry.bytes += header_stride + headerPayloadSize(h);
            }
            return stats;
        }

        /// Audit internal heap invariants at a quiescent boundary: header
        /// magics, non-zero stable IDs, live/young cell and byte counters,
        /// intrusive young-before-old prefix ordering, `payload_index`
        /// completeness, and remembered-set flag consistency.
        pub fn verifyHeap(self: *Self) VerifyError!void {
            std.debug.assert(!self.marking.load(.acquire));
            self.finishSweeping();
            if (self.syncAllocMetadata()) self.lockAlloc();
            defer if (self.syncAllocMetadata()) self.unlockAlloc();
            const reopen_shards = self.closeAndFoldPublicationShards();
            defer if (reopen_shards) self.reopenShardedPublication();

            const owned_enumeration = self.bindingEnumeratesOwnedCells();
            var seen_cells: usize = 0;
            var seen_bytes: usize = 0;
            var seen_young_cells: usize = 0;
            var seen_young_bytes: usize = 0;
            var seen_indexed_cells: usize = 0;
            var seen_remembered_owners: usize = 0;
            var seen_remembered_targets: usize = 0;
            var seen_old = false;
            var prev_young_age: u8 = 0;
            const transient_mask = header_minor_survivor | header_young_edge | header_weak_queued | header_overflow;
            var it = self.cellIterator();
            while (it.next()) |h| {
                if (h.magic != header_magic) return error.BadMagic;
                if (@backingInt(h.stable_id) == 0) return error.ZeroStableId;
                const total = header_stride + headerPayloadSize(h);
                seen_cells += 1;
                seen_bytes += total;
                const flags = @atomicLoad(u8, &h.flags, .acquire);
                if ((flags & transient_mask) != 0) return error.StaleTransientFlag;
                const young = (flags & header_young) != 0;
                if (young) {
                    if (!owned_enumeration and seen_old) return error.YoungAfterOldInList;
                    if (h.age >= tenured_age) return error.InvalidCellAge;
                    if (!owned_enumeration and h.age < prev_young_age) return error.InvalidCellAge;
                    prev_young_age = h.age;
                    if (self.young_marks_clear and (flags & header_marked) != 0)
                        return error.UnexpectedYoungMark;
                    seen_young_cells += 1;
                    seen_young_bytes += total;
                } else {
                    if (h.age != tenured_age) return error.InvalidCellAge;
                    seen_old = true;
                }
                if ((flags & header_remembered_owner) != 0) seen_remembered_owners += 1;
                if ((flags & header_remembered_target) != 0) seen_remembered_targets += 1;
                if (self.payload_index_enabled and self.payload_index_complete and
                    !self.bindingUsesOwnedCellStorage(total))
                {
                    seen_indexed_cells += 1;
                    if (!self.payload_index.contains(payloadKey(payloadOf(h))))
                        return error.MissingFromPayloadIndex;
                }
            }
            if (seen_cells != self.live_cells) return error.LiveCellCountMismatch;
            if (seen_bytes != self.bytes_live) return error.LiveBytesMismatch;
            if (seen_young_cells != self.young_cells) return error.YoungCellCountMismatch;
            if (seen_young_bytes != self.young_bytes) return error.YoungBytesMismatch;
            if (self.payload_index_enabled and self.payload_index_complete and
                self.payload_index.count() != seen_indexed_cells)
            {
                return error.PayloadIndexCountMismatch;
            }

            if (owned_enumeration) {
                var young_walk_cells: usize = 0;
                var young_walk_bytes: usize = 0;
                var cursor = self.young_all;
                while (cursor) |h| : (cursor = h.next) {
                    if (h.magic != header_magic) return error.BadMagic;
                    if (!headerFlagLoad(h, header_young, .acquire)) return error.YoungAfterOldInList;
                    young_walk_cells += 1;
                    young_walk_bytes += header_stride + headerPayloadSize(h);
                }
                if (young_walk_cells != self.young_cells) return error.YoungCellCountMismatch;
                if (young_walk_bytes != self.young_bytes) return error.YoungBytesMismatch;
            }

            self.lockRemember();
            defer self.unlockRemember();
            var live_owner_entries: usize = 0;
            for (self.remembered_owners.items) |h| {
                if (h.magic != header_magic) return error.InvalidRememberedOwner;
                if (!headerFlagLoad(h, header_remembered_owner, .acquire))
                    return error.RememberedFlagMismatch;
                live_owner_entries += 1;
            }
            if (live_owner_entries != seen_remembered_owners) return error.RememberedCountMismatch;
            var live_target_entries: usize = 0;
            for (self.remembered_targets.items) |h| {
                if (h.magic != header_magic) return error.InvalidRememberedTarget;
                if (!headerFlagLoad(h, header_remembered_target, .acquire))
                    return error.RememberedFlagMismatch;
                live_target_entries += 1;
            }
            if (live_target_entries != seen_remembered_targets) return error.RememberedCountMismatch;
        }

        /// Estimate current memory consumed by GC headers and internal
        /// collector scratch structures (excluding user payload bytes).
        pub fn memoryOverhead(self: *Self) MemoryOverhead {
            if (self.syncAllocMetadata()) self.lockAlloc();
            defer if (self.syncAllocMetadata()) self.unlockAlloc();
            const reopen_shards = self.closeAndFoldPublicationShards();
            defer if (reopen_shards and !self.marking.load(.acquire)) self.reopenShardedPublication();

            const header_bytes = self.live_cells *| header_stride;
            var mark_stack_bytes = self.mark_stack.capacity *| @sizeOf(*Header);
            if (self.mark_pool) |pool| {
                for (pool.workers[0..pool.worker_count]) |*entry| {
                    const w = &entry.worker;
                    mark_stack_bytes +|= (w.local_stack.capacity +|
                        w.local_weak_slots.capacity +|
                        w.local_weak_atomic_slots.capacity +|
                        w.local_weak_containers.capacity) *| @sizeOf(*Header);
                }
            }
            self.lockWeak();
            const weak_scratch_bytes = (self.weak_slots.capacity *| @sizeOf(*?*anyopaque)) +|
                (self.weak_atomic_slots.capacity *| @sizeOf(*std.atomic.Value(?*anyopaque))) +|
                (self.weak_containers.capacity *| @sizeOf(*Header));
            self.unlockWeak();
            self.lockRemember();
            const remembered_bytes = (self.remembered_owners.capacity *| @sizeOf(*Header)) +|
                (self.remembered_targets.capacity *| @sizeOf(*Header));
            self.unlockRemember();
            // AutoHashMap stores 1 metadata byte + key per capacity slot.
            const payload_index_bytes = @as(usize, self.payload_index.capacity()) *| (@sizeOf(usize) + 1);
            const addr_index_bytes = self.addr_index.capacity *| @sizeOf(AddrEntry);
            const concurrent_scratch_bytes = (self.barrier_buf.capacity +|
                self.born_concurrent.capacity +|
                self.deferred_trace.capacity +|
                self.minor_survivors.capacity +|
                self.minor_retired_owners.capacity) *| @sizeOf(*Header) +|
                (self.relocation_records.capacity *| @sizeOf(RelocationRecordType));
            const shard_bytes = @sizeOf(@TypeOf(self.publication_shards));
            const total_bytes = header_bytes +| mark_stack_bytes +| weak_scratch_bytes +|
                remembered_bytes +| payload_index_bytes +| addr_index_bytes +|
                concurrent_scratch_bytes +| shard_bytes;
            return .{
                .header_bytes = header_bytes,
                .mark_stack_bytes = mark_stack_bytes,
                .weak_scratch_bytes = weak_scratch_bytes,
                .remembered_bytes = remembered_bytes,
                .payload_index_bytes = payload_index_bytes,
                .addr_index_bytes = addr_index_bytes,
                .concurrent_scratch_bytes = concurrent_scratch_bytes,
                .shard_bytes = shard_bytes,
                .total_bytes = total_bytes,
            };
        }

        inline fn cellEntryOf(h: *Header) CellEntry {
            return .{
                .payload = payloadOf(h),
                .metadata = .{
                    .id = h.stable_id,
                    .kind = h.kind,
                    .size = headerPayloadSize(h),
                },
                .young = headerFlagLoad(h, header_young, .acquire),
                .age = h.age,
            };
        }

        /// Quiescent write-barrier audit: walks every un-carded old cell (whose
        /// kind is neither leaf nor `traceOldOnMinor`) and checks all strong,
        /// weak, and ephemeron references for any pointer to a young cell that
        /// is not in `remembered_targets`. Returns the first `(owner, child)`
        /// violation found, or `null` if every old→young edge is properly carded.
        pub fn verifyGenerationalEdges(self: *Self) ?GenerationalEdgeViolation {
            std.debug.assert(!self.marking.load(.acquire));
            self.finishSweeping();
            if (!self.isNurseryEnabled()) return null;
            if (self.syncAllocMetadata()) self.lockAlloc();
            defer if (self.syncAllocMetadata()) self.unlockAlloc();
            const reopen_shards = self.closeAndFoldPublicationShards();
            defer if (reopen_shards) self.reopenShardedPublication();
            if (self.young_cells == 0) return null;

            const EdgeCheckVisitor = struct {
                const V = @This();
                heap: *Self,
                owner: *Header,
                violation: ?GenerationalEdgeViolation = null,
                oom: bool = false,
                young_edge: bool = false,

                inline fn checkHeader(v: *V, child: *Header) void {
                    if (v.violation != null) return;
                    const cflags = @atomicLoad(u8, &child.flags, .acquire);
                    if ((cflags & header_young) != 0 and (cflags & header_remembered_target) == 0) {
                        v.violation = .{
                            .owner = cellEntryOf(v.owner),
                            .child = cellEntryOf(child),
                        };
                    }
                }

                pub fn mark(v: *V, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    v.markNonNull(p);
                }
                pub fn markNonNull(v: *V, cell: *anyopaque) void {
                    const h = Self.headerOf(cell);
                    if (h.magic != header_magic) return;
                    v.checkHeader(h);
                }
                pub fn markSlice(v: *V, cells: []const ?*anyopaque) void {
                    for (cells) |c| v.mark(c);
                }
                pub fn markProperty(v: *V, _: []const u8, cell: ?*anyopaque) void {
                    v.mark(cell);
                }
                pub fn markIndex(v: *V, _: usize, cell: ?*anyopaque) void {
                    v.mark(cell);
                }
                pub fn markVariable(v: *V, _: []const u8, cell: ?*anyopaque) void {
                    v.mark(cell);
                }
                pub fn markInternal(v: *V, _: []const u8, cell: ?*anyopaque) void {
                    v.mark(cell);
                }
                pub fn isManaged(v: *V, cell: ?*anyopaque) bool {
                    const p = cell orelse return false;
                    const addr = @intFromPtr(p);
                    if (addr < header_stride or (addr & 15) != 0) return false;
                    const candidate = Self.headerOf(p);
                    if (comptime @hasDecl(Binding, "ownsCellAllocation")) {
                        if (v.heap.bindingOwnsCellAllocation(@ptrCast(candidate)))
                            return candidate.magic == header_magic;
                        if (v.heap.bindingAllCellsUseOwnedStorage()) return false;
                    }
                    return v.heap.payload_index.contains(addr) or
                        (!v.heap.payload_index_complete and v.heap.headerForPayloadSlowLocked(p) != null);
                }
                pub fn isMarked(_: *V, cell: ?*anyopaque) bool {
                    const p = cell orelse return false;
                    const h = Self.headerOf(p);
                    return h.magic == header_magic;
                }
                pub fn markConservativeWord(_: *V, _: usize) void {}
                pub fn markConservativeWords(_: *V, _: [*]const usize, _: usize) void {}
                pub fn minorTraceEpoch(_: *V) u64 {
                    return 0;
                }
                pub fn concurrent(_: *V) bool {
                    return false;
                }
                pub fn deferToFinish(_: *V, _: *anyopaque) void {}
                pub fn markWeak(v: *V, slot: *?*anyopaque) void {
                    if (slot.*) |target| v.markNonNull(target);
                }
                pub fn markWeakAtomic(v: *V, slot: *std.atomic.Value(?*anyopaque)) void {
                    if (slot.load(.acquire)) |target| v.markNonNull(target);
                }
            };

            const check_ephemeron = @hasDecl(Binding, "traceEphemeron") and self.bindingHasWeakWork();
            var it = self.cellIterator();
            while (it.next()) |h| {
                const flags = @atomicLoad(u8, &h.flags, .acquire);
                if ((flags & header_young) != 0) continue;
                if ((flags & header_remembered_owner) != 0) continue;
                if (isLeafKind(h.kind) or traceOldOnMinorKind(h.kind)) continue;
                var checker = EdgeCheckVisitor{ .heap = self, .owner = h };
                Binding.trace(payloadOf(h), h.kind, &checker);
                if (checker.violation) |viol| return viol;
                if (check_ephemeron) {
                    const check_this = if (comptime @hasDecl(Binding, "isWeakContainer"))
                        Binding.isWeakContainer(h.kind)
                    else
                        true;
                    if (check_this) {
                        Binding.traceEphemeron(self.ctx, payloadOf(h), h.kind, &checker);
                        if (checker.violation) |viol| return viol;
                    }
                }
            }
            return null;
        }

        /// Quiescent leak-debugging helper: run a BFS from `Binding.traceRoots`
        /// through strong `Binding.trace` and ephemeron `Binding.traceEphemeron`
        /// edges and return the shortest labeled retaining path (`[root, ..., target]`).
        /// Returns `null` if `target` is unmanaged or unreachable from roots.
        /// Caller owns the returned slice and must free it with `allocator`.
        pub fn findRetainingPathDetailed(
            self: *Self,
            allocator: std.mem.Allocator,
            target: *anyopaque,
        ) !?[]RetainingStep {
            std.debug.assert(!self.marking.load(.acquire));
            self.finishSweeping();
            {
                if (self.syncAllocMetadata()) self.lockAlloc();
                defer if (self.syncAllocMetadata()) self.unlockAlloc();
                const reopen_shards = self.closeAndFoldPublicationShards();
                if (reopen_shards) self.reopenShardedPublication();
            }
            const target_header = self.headerForPayload(target) orelse return null;

            const ParentEdge = struct {
                parent: ?*Header,
                kind: RetainingEdgeKind,
                name: []const u8 = "",
                index: usize = 0,
            };

            const BfsState = struct {
                heap: *Self,
                allocator: std.mem.Allocator,
                queue: std.ArrayListUnmanaged(*Header) = .empty,
                parents: std.AutoHashMapUnmanaged(*Header, ParentEdge) = .empty,
                current_parent: ?*Header = null,
                ephemeron_mode: bool = false,
                target: *Header,
                found: bool = false,
                err: ?error{OutOfMemory} = null,

                fn visit(st: *@This(), h: *Header, kind: RetainingEdgeKind, name: []const u8, index: usize) void {
                    if (st.found or st.err != null) return;
                    if (st.parents.contains(h)) return;
                    const effective_kind: RetainingEdgeKind = if (st.current_parent == null)
                        (if (kind == .conservative or kind == .variable or kind == .internal or kind == .property or kind == .index) kind else .root)
                    else if (st.ephemeron_mode)
                        .ephemeron
                    else
                        kind;
                    st.parents.put(st.allocator, h, .{
                        .parent = st.current_parent,
                        .kind = effective_kind,
                        .name = name,
                        .index = index,
                    }) catch |e| {
                        st.err = e;
                        return;
                    };
                    if (h == st.target) {
                        st.found = true;
                        return;
                    }
                    st.queue.append(st.allocator, h) catch |e| {
                        st.err = e;
                        return;
                    };
                }
            };

            const PathVisitor = struct {
                const PV = @This();
                state: *BfsState,
                heap: *Self,
                oom: bool = false,
                young_edge: bool = false,

                pub fn mark(pv: *PV, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    pv.markNonNull(p);
                }
                pub fn markNonNull(pv: *PV, cell: *anyopaque) void {
                    const h = Self.headerOf(cell);
                    if (h.magic != header_magic) return;
                    pv.state.visit(h, .strong, "", 0);
                }
                pub fn markSlice(pv: *PV, cells: []const ?*anyopaque) void {
                    for (cells, 0..) |c, i| {
                        if (c) |p| {
                            const h = Self.headerOf(p);
                            if (h.magic != header_magic) continue;
                            pv.state.visit(h, .index, "", i);
                        }
                    }
                }
                pub fn markProperty(pv: *PV, name: []const u8, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    const h = Self.headerOf(p);
                    if (h.magic != header_magic) return;
                    pv.state.visit(h, .property, name, 0);
                }
                pub fn markIndex(pv: *PV, index: usize, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    const h = Self.headerOf(p);
                    if (h.magic != header_magic) return;
                    pv.state.visit(h, .index, "", index);
                }
                pub fn markVariable(pv: *PV, name: []const u8, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    const h = Self.headerOf(p);
                    if (h.magic != header_magic) return;
                    pv.state.visit(h, .variable, name, 0);
                }
                pub fn markInternal(pv: *PV, name: []const u8, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    const h = Self.headerOf(p);
                    if (h.magic != header_magic) return;
                    pv.state.visit(h, .internal, name, 0);
                }
                pub fn isManaged(pv: *PV, cell: ?*anyopaque) bool {
                    const p = cell orelse return false;
                    return pv.heap.headerForPayload(p) != null;
                }
                pub fn isMarked(pv: *PV, cell: ?*anyopaque) bool {
                    const p = cell orelse return false;
                    const h = Self.headerOf(p);
                    if (h.magic != header_magic) return false;
                    return pv.state.parents.contains(h);
                }
                pub fn markConservativeWord(pv: *PV, word: usize) void {
                    const h = pv.heap.headerForInteriorAddress(word) orelse return;
                    pv.state.visit(h, .conservative, "", 0);
                }
                pub fn markConservativeWords(pv: *PV, start: [*]const usize, words: usize) void {
                    for (0..words) |i| pv.markConservativeWord(start[i]);
                }
                pub fn minorTraceEpoch(_: *PV) u64 {
                    return 0;
                }
                pub fn concurrent(_: *PV) bool {
                    return false;
                }
                pub fn deferToFinish(_: *PV, _: *anyopaque) void {}
                pub fn markWeak(_: *PV, _: *?*anyopaque) void {}
                pub fn markWeakAtomic(_: *PV, _: *std.atomic.Value(?*anyopaque)) void {}
            };

            var state = BfsState{
                .heap = self,
                .allocator = allocator,
                .target = target_header,
            };
            defer state.queue.deinit(allocator);
            defer state.parents.deinit(allocator);

            var pv = PathVisitor{ .state = &state, .heap = self };
            self.addr_index_built.store(false, .release);
            Binding.traceRoots(self.ctx, &pv);
            if (state.err) |e| return e;

            var qhead: usize = 0;
            while (!state.found) {
                while (!state.found and qhead < state.queue.items.len) : (qhead += 1) {
                    const cur = state.queue.items[qhead];
                    state.current_parent = cur;
                    state.ephemeron_mode = false;
                    if (!isLeafKind(cur.kind)) Binding.trace(payloadOf(cur), cur.kind, &pv);
                    if (state.err) |e| return e;
                }
                if (state.found) break;
                if (@hasDecl(Binding, "traceEphemeron") and self.bindingHasWeakWork()) {
                    const before_len = state.queue.items.len;
                    var i: usize = 0;
                    while (!state.found and i < before_len) : (i += 1) {
                        const cur = state.queue.items[i];
                        const is_weak = if (comptime @hasDecl(Binding, "isWeakContainer"))
                            Binding.isWeakContainer(cur.kind)
                        else
                            true;
                        if (!is_weak) continue;
                        state.current_parent = cur;
                        state.ephemeron_mode = true;
                        Binding.traceEphemeron(self.ctx, payloadOf(cur), cur.kind, &pv);
                        if (state.err) |e| return e;
                    }
                    state.ephemeron_mode = false;
                    if (!state.found and state.queue.items.len == before_len) break;
                } else {
                    break;
                }
            }
            if (!state.found) return null;

            var len: usize = 0;
            var walk: ?*Header = target_header;
            while (walk) |h| : (walk = state.parents.get(h).?.parent) len += 1;

            const result = try allocator.alloc(RetainingStep, len);
            var idx = len;
            walk = target_header;
            while (walk) |h| {
                const edge = state.parents.get(h).?;
                idx -= 1;
                result[idx] = .{
                    .cell = cellEntryOf(h),
                    .edge_kind = edge.kind,
                    .edge_name = edge.name,
                    .edge_index = edge.index,
                };
                walk = edge.parent;
            }
            return result;
        }

        /// Quiescent leak-debugging helper: return the shortest chain of
        /// `CellEntry` values keeping `target` alive (`[root, ..., target]`),
        /// traversing strong and ephemeron edges. Use `findRetainingPathDetailed`
        /// to also inspect edge labels (`property`, `index`, `ephemeron`, etc.).
        pub fn findRetainingPath(
            self: *Self,
            allocator: std.mem.Allocator,
            target: *anyopaque,
        ) !?[]CellEntry {
            const detailed = (try self.findRetainingPathDetailed(allocator, target)) orelse return null;
            defer allocator.free(detailed);
            const result = try allocator.alloc(CellEntry, detailed.len);
            for (detailed, 0..) |step, i| result[i] = step.cell;
            return result;
        }

        pub fn accounting(self: *Self) Accounting {
            if (self.syncAllocMetadata()) self.lockAlloc();
            defer if (self.syncAllocMetadata()) self.unlockAlloc();
            const reopen_shards = self.closeAndFoldPublicationShards();
            defer if (reopen_shards and !self.marking.load(.acquire)) self.reopenShardedPublication();
            return .{
                .live_cells = self.live_cells,
                .live_bytes = self.bytes_live,
                .external_bytes = self.external_bytes.load(.acquire),
                .last_full_collection_bytes = self.last_full_collection_bytes,
                .collections = self.collections,
                .full_collections = self.full_collections,
                .minor_collections = self.minor_collections,
                .young_cells = self.young_cells,
                .young_bytes = self.young_bytes,
                .promoted_cells = self.promoted_cells,
                .promoted_bytes = self.promoted_bytes,
                .tenuring_age = self.tenuring_age,
                .last_minor_young_bytes = self.last_minor_young_bytes,
                .last_minor_reclaimed_bytes = self.last_minor_reclaimed_bytes,
                .last_minor_survived_cells = self.last_minor_survived_cells,
                .last_minor_survived_bytes = self.last_minor_survived_bytes,
                .last_minor_promoted_bytes = self.last_minor_promoted_bytes,
                .total_minor_young_bytes = self.total_minor_young_bytes,
                .total_minor_reclaimed_bytes = self.total_minor_reclaimed_bytes,
                .total_minor_survived_bytes = self.total_minor_survived_bytes,
                .total_minor_promoted_bytes = self.total_minor_promoted_bytes,
                .moving_minor_collections = self.moving_minor_collections,
                .last_minor_moved_cells = self.last_minor_moved_cells,
                .last_minor_moved_bytes = self.last_minor_moved_bytes,
                .total_minor_moved_cells = self.total_minor_moved_cells,
                .total_minor_moved_bytes = self.total_minor_moved_bytes,
                .minor_move_failures = self.minor_move_failures,
                .full_compactions = self.full_compactions,
                .total_compacted_cells = self.total_compacted_cells,
                .total_compacted_bytes = self.total_compacted_bytes,
                .total_allocated_cells = self.total_allocated_cells,
                .total_allocated_bytes = self.total_allocated_bytes,
                .total_reclaimed_cells = self.total_reclaimed_cells,
                .total_reclaimed_bytes = self.total_reclaimed_bytes,
                .peak_live_cells = self.peak_live_cells,
                .peak_live_bytes = self.peak_live_bytes,
                .aborted_collections = self.aborted_collections,
            };
        }

        fn tenureYoungPrefix(self: *Self) void {
            var promoted_cells: usize = 0;
            var promoted_bytes: usize = 0;
            const owned_enumeration = self.bindingEnumeratesOwnedCells();
            var cursor = if (owned_enumeration) self.young_all else self.all;
            while (cursor) |h| {
                const next = h.next;
                if (next) |nxt| @prefetch(nxt, .{ .rw = .read, .locality = 0 });
                if (!headerFlagLoad(h, header_young, .monotonic)) break;
                if (self.parallel)
                    headerFlagStore(h, header_young, false, .release)
                else
                    headerFlagClearPlain(h, header_young);
                h.age = tenured_age;
                if (owned_enumeration) h.next = null;
                promoted_cells += 1;
                promoted_bytes += header_stride + headerPayloadSize(h);
                cursor = next;
            }
            if (owned_enumeration) self.young_all = null;
            std.debug.assert(promoted_cells == self.young_cells);
            std.debug.assert(promoted_bytes == self.young_bytes);
            self.young_cells = 0;
            self.young_bytes = 0;
            // These promotions are not carded; find unbarriered kinds again.
            self.old_on_minor_scan_pending = true;
            self.promoted_cells += promoted_cells;
            self.promoted_bytes += promoted_bytes;
        }

        fn nextFullThreshold(self: *const Self, live_bytes: usize) usize {
            const scaled_wide: u128 = (@as(u128, live_bytes) * @as(u128, self.growth_factor_pct)) / 100;
            const scaled: usize = if (scaled_wide > std.math.maxInt(usize))
                std.math.maxInt(usize)
            else
                @intCast(scaled_wide);
            const floor = @min(self.min_threshold_bytes, self.max_threshold_bytes);
            return @min(self.max_threshold_bytes, @max(floor, scaled));
        }

        fn doubledBytes(bytes: usize) usize {
            return bytes *| 2;
        }

        pub fn nextNurseryThreshold(self: *Self, young_bytes: usize, survivor_bytes: usize) usize {
            const floor_min = @min(self.nursery_minimum_bytes, self.nursery_max_bytes);
            const survivor_target = @max(floor_min, doubledBytes(survivor_bytes));
            const decay_floor = @max(floor_min, self.nursery_threshold_bytes / 2);
            const adaptive = @min(self.nursery_max_bytes, @max(survivor_target, decay_floor));
            // Decay remains gradual, but growth should not jump past the young
            // batch that was just measured. Otherwise high-survival bursts can
            // skip the next quiescent minor and carry a whole dead batch until a
            // later boundary.
            if (adaptive <= self.nursery_threshold_bytes or young_bytes == 0) return adaptive;
            const observed_cap = @min(self.nursery_max_bytes, @max(self.nursery_threshold_bytes, @max(floor_min, young_bytes)));
            return @min(adaptive, observed_cap);
        }

        pub fn headerOf(payload: *anyopaque) *Header {
            const raw: [*]u8 = @ptrCast(payload);
            return @ptrCast(@alignCast(raw - header_stride));
        }

        pub fn payloadOf(h: *Header) *anyopaque {
            const raw: [*]u8 = @ptrCast(h);
            return @ptrCast(raw + header_stride);
        }

        fn payloadKey(payload: *anyopaque) usize {
            return @intFromPtr(payload);
        }

        inline fn bindingOwnsCellAllocation(self: *Self, allocation: *anyopaque) bool {
            if (@hasDecl(Binding, "ownsCellAllocation"))
                return self.ctx.ownsCellAllocation(allocation);
            return false;
        }

        inline fn bindingUsesOwnedCellStorage(self: *Self, total: usize) bool {
            if (@hasDecl(Binding, "usesOwnedCellStorage"))
                return self.ctx.usesOwnedCellStorage(total);
            return false;
        }

        inline fn bindingClassifyConservativeInterior(self: *Self, address: usize) ?InteriorOwnership {
            if (@hasDecl(Binding, "classifyConservativeInterior"))
                return self.ctx.classifyConservativeInterior(address);
            return null;
        }

        inline fn bindingAllCellsUseOwnedStorage(self: *Self) bool {
            if (@hasDecl(Binding, "allCellsUseOwnedStorage"))
                return self.ctx.allCellsUseOwnedStorage();
            return false;
        }

        inline fn bindingEnumeratesOwnedCells(self: *Self) bool {
            if (comptime !has_owned_cell_iterator) return false;
            return self.bindingAllCellsUseOwnedStorage();
        }

        fn reserveRelocationCell(self: *Self, total: usize) ?*anyopaque {
            if (@hasDecl(Binding, "reserveRelocationCell"))
                return self.ctx.reserveRelocationCell(total);
            const slab = self.backing.alignedAlloc(u8, .@"16", total) catch return null;
            return slab.ptr;
        }

        fn releaseRelocationReservation(self: *Self, allocation: *anyopaque, total: usize) void {
            if (@hasDecl(Binding, "releaseRelocationReservation")) {
                self.ctx.releaseRelocationReservation(allocation, total);
                return;
            }
            const base: [*]align(16) u8 = @ptrCast(@alignCast(allocation));
            self.backing.free(base[0..total]);
        }

        fn commitRelocationCell(self: *Self, old: *Header, new: *Header, total: usize) void {
            if (@hasDecl(Binding, "commitRelocationCell")) {
                self.ctx.commitRelocationCell(old, new, total);
                return;
            }
            self.bindingUnpublishCellAllocation(old, total);
            self.bindingPublishCellAllocation(new, total);
            const base: [*]align(16) u8 = @ptrCast(@alignCast(old));
            self.backing.free(base[0..total]);
        }

        inline fn cellIterator(self: *Self) CellIterator {
            return CellIterator.init(self);
        }

        fn currentPublicationShard(self: *Self) *PublicationShard {
            // Mix the current OS thread ID into a fixed-size shard table in O(1)
            // without owning slots permanently, so arbitrary numbers of
            // short-lived threads can publish concurrently without exhaustion.
            const tid: u64 = @intCast(std.Thread.getCurrentId());
            const mixed = tid *% 0x9e37_79b9_7f4a_7c15;
            const shift: u6 = comptime @intCast(64 - @as(usize, std.math.log2_int(usize, publication_shard_count)));
            const index: usize = @intCast(mixed >> shift);
            return &self.publication_shards[index].shard;
        }

        fn beginShardedPublication(self: *Self, nursery_snapshot: bool) ?*PublicationShard {
            if (comptime publication_shard_count == 0) {
                return null;
            } else {
                if (!self.parallel or !self.bindingEnumeratesOwnedCells()) return null;
                if (!self.sharded_publication_gate.load(.seq_cst)) return null;
                const shard = self.currentPublicationShard();
                _ = shard.active.fetchAdd(1, .seq_cst);
                if (!self.sharded_publication_gate.load(.seq_cst) or
                    self.marking.load(.acquire) or self.isNurseryEnabled() != nursery_snapshot)
                {
                    _ = shard.active.fetchSub(1, .seq_cst);
                    return null;
                }
                return shard;
            }
        }

        fn finishShardedPublication(
            self: *Self,
            shard: *PublicationShard,
            count: usize,
            bytes: usize,
            young_head: ?*Header,
            young_tail: ?*Header,
        ) void {
            if (young_head) |head| {
                spinLockAcquire(&shard.young_lock);
                young_tail.?.next = shard.young_head;
                shard.young_head = head;
                if (shard.young_tail == null) shard.young_tail = young_tail;
                spinLockRelease(&shard.young_lock);
            }
            _ = shard.live_cells.fetchAdd(count, .monotonic);
            _ = shard.live_bytes.fetchAdd(bytes, .monotonic);
            if (builtin.is_test) _ = self.sharded_publications_for_testing.fetchAdd(1, .monotonic);
            _ = shard.active.fetchSub(1, .seq_cst);
        }

        fn publicationTotals(self: *Self) PublicationTotals {
            if (comptime publication_shard_count == 0) return .{};
            if (!self.parallel or !self.bindingEnumeratesOwnedCells()) return .{};
            var totals = PublicationTotals{};
            for (&self.publication_shards) |*entry| {
                const shard = &entry.shard;
                totals.live_cells += shard.live_cells.load(.acquire);
                totals.live_bytes += shard.live_bytes.load(.acquire);
            }
            if (self.isNurseryEnabled()) {
                totals.young_cells = totals.live_cells;
                totals.young_bytes = totals.live_bytes;
            }
            return totals;
        }

        /// Stop new private publishers, wait for any batch that passed the gate,
        /// and fold every shard exactly once. Sequentially consistent gate/
        /// active handshakes close the "collector saw idle while publisher saw
        /// open" race without any heap-wide publisher RMW.
        inline fn noteAllocationAccounting(self: *Self, cells: usize, bytes: usize) void {
            self.live_cells += cells;
            self.bytes_live += bytes;
            self.total_allocated_cells +|= cells;
            self.total_allocated_bytes +|= bytes;
            if (self.live_cells > self.peak_live_cells) self.peak_live_cells = self.live_cells;
            if (self.bytes_live > self.peak_live_bytes) self.peak_live_bytes = self.bytes_live;
        }

        fn closeAndFoldPublicationShards(self: *Self) bool {
            if (comptime publication_shard_count == 0) return false;
            if (!self.bindingEnumeratesOwnedCells()) return false;
            const was_open = self.sharded_publication_gate.swap(false, .seq_cst);
            for (&self.publication_shards) |*entry| {
                const shard = &entry.shard;
                var spins: usize = 0;
                while (shard.active.load(.seq_cst) != 0) : (spins += 1) {
                    if ((spins & 0x3f) == 0x3f)
                        std.Thread.yield() catch {}
                    else
                        std.atomic.spinLoopHint();
                }
                const cells = shard.live_cells.swap(0, .acq_rel);
                const bytes = shard.live_bytes.swap(0, .acq_rel);
                if (shard.young_head) |head| {
                    shard.young_tail.?.next = self.young_all;
                    self.young_all = head;
                    shard.young_head = null;
                    shard.young_tail = null;
                }
                self.noteAllocationAccounting(cells, bytes);
                if (self.isNurseryEnabled()) {
                    self.young_cells += cells;
                    self.young_bytes += bytes;
                }
            }
            return was_open;
        }

        inline fn reopenShardedPublication(self: *Self) void {
            if (self.bindingEnumeratesOwnedCells())
                self.sharded_publication_gate.store(true, .seq_cst);
        }

        inline fn bindingPublishCellAllocation(self: *Self, allocation: *anyopaque, total: usize) void {
            if (@hasDecl(Binding, "publishCellAllocation"))
                self.ctx.publishCellAllocation(allocation, total);
        }

        inline fn bindingPublishCellAllocationBatch(self: *Self, payloads: []*anyopaque, total: usize, payload_offset: usize) void {
            if (@hasDecl(Binding, "publishCellAllocationBatch")) {
                self.ctx.publishCellAllocationBatch(payloads, total, payload_offset);
            } else if (@hasDecl(Binding, "publishCellAllocation")) {
                for (payloads) |payload| {
                    const base: *anyopaque = @ptrFromInt(@intFromPtr(payload) - payload_offset);
                    self.ctx.publishCellAllocation(base, total);
                }
            }
        }

        inline fn bindingUnpublishCellAllocation(self: *Self, allocation: *anyopaque, total: usize) void {
            if (@hasDecl(Binding, "unpublishCellAllocation"))
                self.ctx.unpublishCellAllocation(allocation, total);
        }

        fn syncAllocMetadata(self: *Self) bool {
            return self.parallel or self.concurrent_marker_metadata;
        }

        fn headerForPayloadSlowLocked(self: *Self, payload: *anyopaque) ?*Header {
            var it = self.cellIterator();
            while (it.next()) |h| {
                if (payloadOf(h) == payload) return h;
            }
            if (self.sweeping) {
                var cur = self.sweep_cursor;
                while (cur) |h| : (cur = h.next) {
                    if (payloadOf(h) == payload) return h;
                }
                cur = self.sweep_survivors_head;
                while (cur) |h| : (cur = h.next) {
                    if (payloadOf(h) == payload) return h;
                }
            }
            return null;
        }

        fn headerForPayload(self: *Self, payload: *anyopaque) ?*Header {
            const addr = @intFromPtr(payload);
            // Every managed payload is 16-byte aligned and preceded by a full
            // header. Rejecting low or unaligned addresses up front prevents
            // underflow / `@alignCast` UB on wild or tagged pointers.
            if (addr < header_stride or (addr & 15) != 0) return null;
            if (self.syncAllocMetadata()) self.lockAlloc();
            defer if (self.syncAllocMetadata()) self.unlockAlloc();
            const candidate = headerOf(payload);
            // An embedder with exact slab ownership metadata can validate the
            // candidate address before we dereference it. Header magic supplies
            // liveness; the hash/list path remains authoritative otherwise.
            if (comptime @hasDecl(Binding, "ownsCellAllocation")) {
                if (self.bindingOwnsCellAllocation(@ptrCast(candidate))) {
                    return if (candidate.magic == header_magic) candidate else null;
                }
                if (self.bindingAllCellsUseOwnedStorage()) return null;
            }
            if (self.payload_index.contains(addr)) return candidate;
            if (self.payload_index_complete) return null;
            return self.headerForPayloadSlowLocked(payload);
        }

        /// Return immutable diagnostics metadata for a live cell. The embedder
        /// must call this at a heap-quiescent boundary, so collection cannot
        /// reclaim the returned cell between lookup and the metadata reads.
        /// Null and unmanaged/stale payloads return null.
        pub fn cellMetadata(self: *Self, payload: ?*anyopaque) ?CellMetadata {
            const ptr = payload orelse return null;
            const h = self.headerForPayload(ptr) orelse return null;
            return .{ .id = h.stable_id, .kind = h.kind, .size = headerPayloadSize(h) };
        }

        fn indexPayloadLocked(self: *Self, h: *Header) void {
            if (!self.payload_index_enabled or self.bindingUsesOwnedCellStorage(header_stride + headerPayloadSize(h))) return;
            self.payload_index.put(self.backing, payloadKey(payloadOf(h)), {}) catch {
                self.payload_index_complete = false;
            };
        }

        fn unindexPayloadLocked(self: *Self, h: *Header) void {
            if (!self.payload_index_enabled or self.bindingUsesOwnedCellStorage(header_stride + headerPayloadSize(h))) return;
            _ = self.payload_index.remove(payloadKey(payloadOf(h)));
        }

        /// Whether `p` is a live (marked) cell — O(1). `p` must be null or a
        /// pointer to a cell allocated by this heap. This is the read a binding
        /// uses for **isMarked-based weak clearing**: deciding a weak key's /
        /// finalizer target's liveness in the world-stopped finish pass by its
        /// mark bit, instead of pre-registering an interior `&slot` weak pointer
        /// that a concurrent mutator append could dangle by reallocating the
        /// buffer it points into. Call only with marks still valid (before sweep).
        pub fn isLive(self: *Self, p: ?*anyopaque) bool {
            const ptr = p orelse return false;
            const h = headerOf(ptr);
            std.debug.assert(h.magic == header_magic);
            const raw = @atomicLoad(u8, &h.flags, .monotonic);
            if (self.collection_kind == .minor) {
                if ((raw & header_young) == 0) return true;
                const live = (raw & header_marked) != 0;
                // Only a surviving young referent that remains young after this
                // cycle needs its weak container to retain a remembered card.
                if (live and h.age +| 1 < self.tenuring_age) self.weak_probe_young = true;
                return live;
            }
            return (raw & header_marked) != 0; // vs concurrent claimMark CAS
        }

        fn headerForInteriorAddress(self: *Self, address: usize) ?*Header {
            if (self.bindingClassifyConservativeInterior(address)) |ownership| switch (ownership) {
                .allocation => |base| {
                    const h: *Header = @ptrCast(@alignCast(base));
                    if (h.magic != header_magic) return null;
                    const start = @intFromPtr(payloadOf(h));
                    const size = @max(headerPayloadSize(h), 1);
                    return if (address >= start and address < start + size) h else null;
                },
                .owned_empty => return null,
                .outside => if (self.bindingAllCellsUseOwnedStorage()) return null,
            };
            // Lazily build the address-sorted index on first use within a
            // collection (reset by `collect`). The mark phase never allocates or
            // frees cells, so a snapshot stays valid for the whole phase.
            // Double-checked locking makes lazy construction TSan-clean when
            // parallel STW marking workers trace conservative words.
            if (!self.addr_index_built.load(.acquire)) {
                if (self.markWorkPublicationFailed()) return null;
                spinLockAcquire(&self.addr_index_lock);
                if (!self.addr_index_built.load(.acquire)) {
                    const ok = self.buildAddrIndex();
                    spinLockRelease(&self.addr_index_lock);
                    if (!ok) return null;
                } else {
                    spinLockRelease(&self.addr_index_lock);
                }
            }
            const items = self.addr_index.items;
            // Disjoint extents sorted by `start`: reject out-of-range stack
            // words (small ints, floats, stack/code addresses) in 2 compares.
            if (items.len == 0 or address < items[0].start or address >= items[items.len - 1].end)
                return null;
            // Binary search for the rightmost extent whose `start <= address`.
            var lo: usize = 0;
            var hi: usize = items.len;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                if (items[mid].start <= address) lo = mid + 1 else hi = mid;
            }
            if (lo == 0) return null;
            const e = items[lo - 1];
            if (address < e.end) return e.header;
            return null;
        }

        fn buildAddrIndex(self: *Self) bool {
            // Snapshot the all-list under `alloc_lock` so a peer mutator's
            // `create` (which prepends to `all`) can't race the walk. New cells
            // born after this snapshot aren't in the index — fine: they are born
            // marked, so a conservative pointer into one needs no index hit.
            if (self.syncAllocMetadata()) self.lockAlloc();
            defer if (self.syncAllocMetadata()) self.unlockAlloc();
            self.addr_index.clearRetainingCapacity();
            self.addr_index.ensureTotalCapacity(self.aux, self.live_cells) catch {
                self.noteMarkWorkFailure();
                return false;
            };
            var it = self.cellIterator();
            while (it.next()) |h| {
                const start = @intFromPtr(payloadOf(h));
                // A zero-size payload would make an empty extent that no interior
                // address can fall into; record at least one byte so an exact
                // payload pointer still resolves.
                const size = @max(headerPayloadSize(h), 1);
                self.addr_index.append(self.aux, .{
                    .start = start,
                    .end = start + size,
                    .header = h,
                }) catch {
                    self.addr_index.clearRetainingCapacity();
                    self.noteMarkWorkFailure();
                    return false;
                };
            }
            std.mem.sort(AddrEntry, self.addr_index.items, {}, struct {
                fn lessThan(_: void, a: AddrEntry, b: AddrEntry) bool {
                    return a.start < b.start;
                }
            }.lessThan);
            self.addr_index_built.store(true, .release);
            return true;
        }

        inline fn allocateRawCellSlab(self: *Self, total: usize) ![]align(16) u8 {
            return self.backing.alignedAlloc(u8, .@"16", total) catch |err| blk: {
                if (err == error.OutOfMemory and @hasDecl(Binding, "recoverAllocationFailure")) {
                    if (Binding.recoverAllocationFailure(self.ctx)) {
                        break :blk try self.backing.alignedAlloc(u8, .@"16", total);
                    }
                }
                return err;
            };
        }

        inline fn allocateCellSlab(self: *Self, comptime T: type) ![]align(16) u8 {
            return self.allocateRawCellSlab(cellAllocationBytes(T));
        }

        /// Publish one privately allocated header with a runtime payload byte
        /// size. Used by both fixed-size `create` and variable-size `createExtra`
        /// / `createSized`.
        inline fn publishSizedCellLocked(
            self: *Self,
            payload_bytes: usize,
            kind: Kind,
            h: *Header,
            born_grey: bool,
            publish_binding: bool,
            stable_id: StableCellId,
        ) *anyopaque {
            const total = header_stride + payload_bytes;
            // Field-wise init (not a struct literal) so packed flags are written
            // *atomically*: under a parallel concurrent mark the marker may
            // `claimMark` this born-grey cell (an atomic CAS) the instant a peer
            // links it behind a traced object, and a non-atomic store racing
            // that CAS is a data race. The CAS only fails (born grey ⇒ already
            // marked), so the marker never traces the half-built payload — the
            // other header fields stay private until the world-stopped finish.
            // `magic`/`next`/`size`/`kind` are only read at that finish (or by
            // sweep under `alloc_lock`), so they need no atomic.
            h.magic = header_magic;
            h.stable_id = stable_id;
            const owned_enumeration = self.bindingEnumeratesOwnedCells();
            const nursery = self.isNurseryEnabled();
            h.next = if (owned_enumeration) (if (nursery) self.young_all else null) else self.all;
            h.size = @intCast(payload_bytes);
            h.kind = kind;
            const flags: u8 = (if (born_grey) header_marked else 0) |
                (if (nursery) header_young else 0);
            if (born_grey or self.syncAllocMetadata()) {
                @atomicStore(u8, &h.flags, flags, .release);
            } else {
                h.flags = flags;
            }
            h.age = if (nursery) 0 else tenured_age;
            // An owned backing may reserve a slot before this private header is
            // initialized. Publish only after every field is complete so its
            // classifier's synchronization makes later header reads race-free.
            if (publish_binding) self.bindingPublishCellAllocation(h, total);
            if (owned_enumeration) {
                if (nursery) self.young_all = h;
            } else {
                if (self.sweeping) {
                    @branchHint(.unlikely);
                    if (self.all == null) self.sweep_new_tail = h;
                }
                self.all = h;
            }
            self.indexPayloadLocked(h);
            self.noteAllocationAccounting(1, total);
            if (nursery) {
                self.young_cells += 1;
                self.young_bytes += total;
            }
            if (born_grey) {
                @branchHint(.unlikely);
                self.noteAllMarksClear(false);
                if (self.concurrent.load(.acquire)) {
                    // Allocated on the mutator thread during a concurrent mark.
                    // Born marked (survives this cycle). Leaf kinds have no
                    // outgoing edges so they are born black immediately without
                    // deferring to finish.
                    _ = @atomicRmw(usize, &self.marked_count, .Add, 1, .monotonic);
                    if (!isLeafKind(kind))
                        self.born_concurrent.append(self.aux, h) catch self.noteMarkWorkFailure();
                } else {
                    if (!self.parallel) {
                        self.marked_count += 1;
                        if (!isLeafKind(kind))
                            self.mark_stack.append(self.aux, h) catch self.noteMarkWorkFailure();
                    }
                }
            }
            return @ptrCast(@as([*]u8, @ptrCast(h)) + header_stride);
        }

        /// Publish one privately allocated header. The caller serializes
        /// allocation metadata when required and supplies one marking-state
        /// snapshot for the complete publication batch.
        inline fn publishCellLocked(
            self: *Self,
            comptime T: type,
            kind: Kind,
            h: *Header,
            born_grey: bool,
            publish_binding: bool,
            stable_id: StableCellId,
        ) *T {
            return @ptrCast(@alignCast(self.publishSizedCellLocked(@sizeOf(T), kind, h, born_grey, publish_binding, stable_id)));
        }

        /// Allocate a GC-managed cell of type `T` tagged `kind`. The returned
        /// pointer is uninitialized payload; the caller writes it before the
        /// next safepoint (so a collection never traces a half-built cell).
        pub fn create(self: *Self, comptime T: type, kind: Kind) !*T {
            comptime {
                if (@alignOf(T) > 16)
                    @compileError("zig-gc cell payload alignment exceeds 16 bytes");
            }
            // The slab alloc happens before the lock: `backing` is thread-safe in
            // `parallel` mode, and `h` is private until linked into `all` below.
            const slab = try self.allocateCellSlab(T);
            const h: *Header = @ptrCast(@alignCast(slab.ptr));
            // Shared-state bookkeeping (all-list prepend, counters, born-cell
            // hand-off) is serialized across mutators in `parallel` mode and
            // against a dedicated marker in single-mutator concurrent mode;
            // otherwise it remains lock-free.
            if (self.syncAllocMetadata()) self.lockAlloc();
            defer if (self.syncAllocMetadata()) self.unlockAlloc();
            return self.publishCellLocked(T, kind, h, self.loadMarkingHot(), true, allocateStableCellId());
        }

        /// Allocate and initialize a GC-managed cell of type `T` in one call.
        pub inline fn createInit(self: *Self, comptime T: type, kind: Kind, value: T) !*T {
            const cell = try self.create(T, kind);
            cell.* = value;
            return cell;
        }

        /// Allocate a GC-managed cell of type `T` followed by `extra_bytes` of
        /// contiguous uninitialized trailing storage (flexible array member
        /// pattern for variable-length strings, inline slots, or bytecode).
        /// The full `@sizeOf(T) + extra_bytes` extent is recorded in the cell
        /// header for accounting, conservative scanning, sweep, and relocation.
        pub fn createExtra(self: *Self, comptime T: type, extra_bytes: usize, kind: Kind) !*T {
            comptime {
                if (@alignOf(T) > 16)
                    @compileError("zig-gc cell payload alignment exceeds 16 bytes");
            }
            const total = try cellAllocationBytesExtra(T, extra_bytes);
            const payload_bytes = total - header_stride;
            const slab = try self.allocateRawCellSlab(total);
            const h: *Header = @ptrCast(@alignCast(slab.ptr));
            if (self.syncAllocMetadata()) self.lockAlloc();
            defer if (self.syncAllocMetadata()) self.unlockAlloc();
            return @ptrCast(@alignCast(self.publishSizedCellLocked(payload_bytes, kind, h, self.loadMarkingHot(), true, allocateStableCellId())));
        }

        /// Allocate a dynamically-sized GC-managed cell with `payload_bytes`
        /// of 16-byte-aligned uninitialized storage.
        pub fn createSized(self: *Self, payload_bytes: usize, kind: Kind) !*anyopaque {
            if (payload_bytes > std.math.maxInt(u32)) return error.OutOfMemory;
            const total = std.math.add(usize, header_stride, payload_bytes) catch return error.OutOfMemory;
            const slab = try self.allocateRawCellSlab(total);
            const h: *Header = @ptrCast(@alignCast(slab.ptr));
            if (self.syncAllocMetadata()) self.lockAlloc();
            defer if (self.syncAllocMetadata()) self.unlockAlloc();
            return self.publishSizedCellLocked(payload_bytes, kind, h, self.loadMarkingHot(), true, allocateStableCellId());
        }

        /// Allocate several same-kind cells privately, then publish the
        /// successfully allocated prefix under one metadata lock. Returning a
        /// short prefix defers recovery/OOM until the caller has initialized and
        /// consumed those cells, preserving sequential allocation failure
        /// ordering. Every returned payload is uninitialized and must be fully
        /// initialized before the caller's next safepoint, just like `create`.
        pub fn createBatch(self: *Self, comptime T: type, kind: Kind, out: []*T) !usize {
            comptime {
                if (@alignOf(T) > 16)
                    @compileError("zig-gc cell payload alignment exceeds 16 bytes");
            }
            if (out.len == 0) return 0;

            var allocated: usize = 0;
            if (@hasDecl(Binding, "allocateCellBatch")) {
                // Reuse the caller's pointer array as scratch for private slab
                // bases. Pointer representations are identical; the binding
                // fills only the prefix it reports, and we replace that prefix
                // with payload pointers before publishing it below.
                const raw: []*anyopaque = @as([*]*anyopaque, @ptrCast(out.ptr))[0..out.len];
                allocated = Binding.allocateCellBatch(self.ctx, cellAllocationBytes(T), raw);
                std.debug.assert(allocated <= out.len);
                for (raw[0..allocated], 0..) |slab, i| {
                    const base: [*]u8 = @ptrCast(slab);
                    out[i] = @ptrCast(@alignCast(base + header_stride));
                }
                // A short non-empty prefix means the backing reached its local
                // limit. Publish it now so the caller can initialize and commit
                // the matching work before a later request performs recovery.
                if (allocated != 0) return self.publishBatch(T, kind, out[0..allocated]);
            }
            while (allocated < out.len) {
                // Only the first allocation uses recovery. If a later private
                // slab fails, publish the successful prefix and let the caller
                // commit its corresponding work before requesting another
                // batch, at which point normal recovery/OOM ordering resumes.
                const slab = self.backing.alignedAlloc(u8, .@"16", cellAllocationBytes(T)) catch {
                    if (allocated != 0) break;
                    const recovered = try self.allocateCellSlab(T);
                    out[allocated] = @ptrCast(@alignCast(recovered.ptr + header_stride));
                    allocated += 1;
                    continue;
                };
                out[allocated] = @ptrCast(@alignCast(slab.ptr + header_stride));
                allocated += 1;
            }

            return self.publishBatch(T, kind, out[0..allocated]);
        }

        inline fn publishBatch(self: *Self, comptime T: type, kind: Kind, out: []*T) usize {
            const total = cellAllocationBytes(T);
            // Private header chaining pays for itself on genuinely amortized
            // batches. Keep short batches on the compact proven loop: their
            // lock hold is already small, while building a second private
            // chain adds work without relieving meaningful contention.
            const owned_fast_path = self.bindingAllCellsUseOwnedStorage() and out.len >= 64;
            const owned_enumeration = self.bindingEnumeratesOwnedCells();
            const nursery_snapshot = self.isNurseryEnabled();
            if (owned_fast_path) {
                if (self.beginShardedPublication(nursery_snapshot)) |shard| {
                    const id_base = allocateStableCellIdRange(out.len);
                    var young_head: ?*Header = null;
                    var young_tail: ?*Header = null;
                    for (out, 0..) |payload, i| {
                        const h = headerOf(payload);
                        h.magic = header_magic;
                        h.stable_id = .init(id_base + i);
                        h.next = if (nursery_snapshot) young_head else null;
                        h.size = @intCast(@sizeOf(T));
                        h.kind = kind;
                        @atomicStore(u8, &h.flags, if (nursery_snapshot) header_young else 0, .release);
                        h.age = if (nursery_snapshot) 0 else tenured_age;
                        if (nursery_snapshot) {
                            if (young_tail == null) young_tail = h;
                            young_head = h;
                        }
                    }
                    const raw: []*anyopaque = @as([*]*anyopaque, @ptrCast(out.ptr))[0..out.len];
                    self.bindingPublishCellAllocationBatch(raw, total, header_stride);
                    self.finishShardedPublication(shard, out.len, total * out.len, young_head, young_tail);
                    return out.len;
                }
            }
            const chain_headers = !owned_enumeration or nursery_snapshot;
            var private_head: ?*Header = null;
            var private_tail: ?*Header = null;
            if (owned_fast_path and !self.marking.load(.acquire)) {
                const id_base = allocateStableCellIdRange(out.len);
                for (out, 0..) |payload, i| {
                    const h = headerOf(payload);
                    h.magic = header_magic;
                    h.stable_id = .init(id_base + i);
                    h.next = if (chain_headers) private_head else null;
                    h.size = @intCast(@sizeOf(T));
                    h.kind = kind;
                    @atomicStore(u8, &h.flags, if (nursery_snapshot) header_young else 0, .release);
                    h.age = if (nursery_snapshot) 0 else tenured_age;
                    if (chain_headers) {
                        if (private_tail == null) private_tail = h;
                        private_head = h;
                    }
                }
            }

            if (self.syncAllocMetadata()) self.lockAlloc();
            if (owned_fast_path and !self.marking.load(.acquire) and self.isNurseryEnabled() == nursery_snapshot) {
                if (owned_enumeration) {
                    if (nursery_snapshot) {
                        private_tail.?.next = self.young_all;
                        self.young_all = private_head;
                    }
                } else {
                    if (self.sweeping and self.all == null) self.sweep_new_tail = private_tail;
                    private_tail.?.next = self.all;
                    self.all = private_head;
                }
                if (self.payload_index_enabled and !self.bindingUsesOwnedCellStorage(total)) {
                    if (std.math.cast(u32, out.len)) |n|
                        self.payload_index.ensureUnusedCapacity(self.backing, n) catch {};
                    for (out) |payload| self.indexPayloadLocked(headerOf(payload));
                }
                self.noteAllocationAccounting(out.len, total * out.len);
                if (nursery_snapshot) {
                    self.young_cells += out.len;
                    self.young_bytes += total * out.len;
                }
                const raw: []*anyopaque = @as([*]*anyopaque, @ptrCast(out.ptr))[0..out.len];
                if (owned_enumeration) {
                    // For `ownedCellIterator` bindings, the bitmap IS the
                    // authoritative cell list; publish before releasing
                    // `alloc_lock` so a concurrent collector never sees
                    // `live_cells`/`young_all` ahead of the bitmap.
                    self.bindingPublishCellAllocationBatch(raw, total, header_stride);
                    if (self.syncAllocMetadata()) self.unlockAlloc();
                    return out.len;
                }
                if (self.syncAllocMetadata()) self.unlockAlloc();

                // Every header is complete and linked into `all` before the
                // binding publishes its ownership bitmap. Release `alloc_lock`
                // first so per-size-class bitmap locks don't convoy behind it.
                self.bindingPublishCellAllocationBatch(raw, total, header_stride);
                return out.len;
            } else {
                const born_grey = self.loadMarkingHot();
                const id_base = allocateStableCellIdRange(out.len);
                const index_cells = self.payload_index_enabled and !self.bindingUsesOwnedCellStorage(total);
                if (index_cells) {
                    if (std.math.cast(u32, out.len)) |n|
                        self.payload_index.ensureUnusedCapacity(self.backing, n) catch {};
                }
                if (!born_grey) {
                    const nursery = self.isNurseryEnabled();
                    const flags: u8 = if (nursery) header_young else 0;
                    const age: u8 = if (nursery) 0 else tenured_age;
                    const sync_meta = self.syncAllocMetadata();
                    const chain = !owned_enumeration or nursery;
                    var batch_head: ?*Header = if (owned_enumeration)
                        (if (nursery) self.young_all else null)
                    else
                        self.all;
                    var first_hdr: ?*Header = null;
                    for (out, 0..) |payload, i| {
                        const h = headerOf(payload);
                        h.magic = header_magic;
                        h.stable_id = .init(id_base + i);
                        h.next = if (chain) batch_head else null;
                        h.size = @intCast(@sizeOf(T));
                        h.kind = kind;
                        if (sync_meta) {
                            @atomicStore(u8, &h.flags, flags, .release);
                        } else {
                            h.flags = flags;
                        }
                        h.age = age;
                        if (chain) {
                            if (first_hdr == null) first_hdr = h;
                            batch_head = h;
                        }
                        if (index_cells) self.indexPayloadLocked(h);
                    }
                    if (owned_enumeration) {
                        if (nursery) self.young_all = batch_head;
                    } else {
                        if (self.sweeping) {
                            @branchHint(.unlikely);
                            if (self.all == null) self.sweep_new_tail = first_hdr;
                        }
                        self.all = batch_head;
                    }
                    self.noteAllocationAccounting(out.len, total * out.len);
                    if (nursery) {
                        self.young_cells += out.len;
                        self.young_bytes += total * out.len;
                    }
                } else {
                    for (out, 0..) |payload, i| {
                        const h = headerOf(payload);
                        const published = self.publishCellLocked(T, kind, h, born_grey, false, .init(id_base + i));
                        std.debug.assert(published == payload);
                    }
                }
            }
            const raw: []*anyopaque = @as([*]*anyopaque, @ptrCast(out.ptr))[0..out.len];
            self.bindingPublishCellAllocationBatch(raw, total, header_stride);
            if (self.syncAllocMetadata()) self.unlockAlloc();
            return out.len;
        }

        /// Collect if the heap has grown past the threshold. Call at safepoints
        /// (the engine's `(steps & 1023)` checkpoints) and after large allocs.
        pub fn maybeCollect(self: *Self) void {
            if (self.isNurseryEnabled() and self.shouldCollectYoung()) {
                self.collectYoung();
            } else if (self.shouldCollect()) {
                self.collect();
            }
        }

        /// Dijkstra insertion write barrier. The embedder calls this whenever it
        /// stores a reference to `cell` into a heap object during an incremental
        /// mark: it shades `cell` grey so a reference newly hidden behind an
        /// already-black object is never missed (the black→white invariant). A
        /// no-op when not marking, when `cell` is null, or when `cell` is not a
        /// managed payload (the embedder may store non-cell pointers) — so it is
        /// cheap and safe to call broadly. Idempotent (already-grey/black: skip).
        pub fn writeBarrier(self: *Self, cell: ?*anyopaque) void {
            self.writeBarrierUnified(null, cell);
        }

        /// Owner-aware insertion barrier. In nursery mode an old `owner` is
        /// remembered when it receives a young child, so minor collection only
        /// rescans dirty old containers. The incremental/full barrier remains
        /// identical to `writeBarrier`.
        pub fn writeBarrierFrom(self: *Self, owner: ?*anyopaque, cell: ?*anyopaque) void {
            self.writeBarrierUnified(owner, cell);
        }

        inline fn isBarrierOwnerOld(self: *const Self, flags: u8) bool {
            return (flags & header_young) == 0 or (self.sweeping and (flags & header_marked) != 0);
        }

        inline fn isBarrierChildYoung(self: *const Self, flags: u8) bool {
            return (flags & header_young) != 0 and (!self.sweeping or (flags & header_marked) == 0);
        }

        /// Fast owner-aware barrier for exact live managed payloads allocated by
        /// this heap. Unlike `writeBarrierFrom`, this deliberately does not
        /// classify arbitrary pointers through the live-payload index. The
        /// caller must provide non-null payload starts from this heap; use the
        /// tolerant barrier whenever either pointer may be external or stale.
        pub fn writeBarrierFromManaged(self: *Self, owner: *anyopaque, cell: *anyopaque) void {
            const nursery = self.isNurseryEnabled();
            const is_marking = self.loadMarkingHot();
            if (!nursery and !is_marking) return;
            if (nursery) {
                // Check the owner's header first — the mutator just wrote to
                // `owner` so it is hot in L1, and if `owner` is young or
                // already carded we avoid touching a potentially cold `child`
                // cache line when marking is inactive.
                const parent = headerOf(owner);
                std.debug.assert(parent.magic == header_magic);
                const parent_flags = @atomicLoad(u8, &parent.flags, .acquire);
                if (self.isBarrierOwnerOld(parent_flags) and (parent_flags & header_remembered_owner) == 0) {
                    const child = headerOf(cell);
                    std.debug.assert(child.magic == header_magic);
                    if (self.isBarrierChildYoung(@atomicLoad(u8, &child.flags, .acquire)))
                        self.rememberOwner(parent);
                }
            }
            if (is_marking) {
                const child = headerOf(cell);
                std.debug.assert(child.magic == header_magic);
                self.incrementalBarrierHeader(child);
            }
        }

        /// Batched write barrier for bulk element/property copies into one
        /// `owner` (e.g. array splice, object clone). Checks nursery and
        /// marking state once, short-circuits in O(1) when an owner needs no
        /// card and marking is inactive, and cards an old owner at most once.
        pub fn writeBarrierSlice(self: *Self, owner: ?*anyopaque, children: []const ?*anyopaque) void {
            if (children.len == 0) return;
            const nursery = self.isNurseryEnabled();
            const is_marking = self.marking.load(.acquire);
            if (!nursery and !is_marking) return;

            var old_parent: ?*Header = null;
            var owner_checked = false;
            var owner_carded = false;
            if (nursery) {
                if (owner) |owner_ptr| {
                    owner_checked = true;
                    if (self.headerForPayload(owner_ptr)) |parent| {
                        const pflags = @atomicLoad(u8, &parent.flags, .acquire);
                        if (self.isBarrierOwnerOld(pflags)) {
                            old_parent = parent;
                            if ((pflags & header_remembered_owner) != 0) owner_carded = true;
                        } else {
                            owner_carded = true;
                        }
                    }
                    if (owner_carded and !is_marking) return;
                }
            }
            for (children) |child_opt| {
                const ptr = child_opt orelse continue;
                const child = self.headerForPayload(ptr) orelse continue;
                if (nursery and !owner_carded and self.isBarrierChildYoung(@atomicLoad(u8, &child.flags, .acquire))) {
                    if (!owner_checked) {
                        owner_checked = true;
                    }
                    if (old_parent) |parent| {
                        self.rememberOwner(parent);
                        owner_carded = true;
                        if (!is_marking) return;
                    } else if (headerFlagSetIfClear(child, header_remembered_target, .acq_rel)) {
                        self.lockRemember();
                        self.remembered_targets.append(self.aux, child) catch {
                            headerFlagStore(child, header_remembered_target, false, .release);
                            self.nursery_force_full.store(true, .release);
                            if (self.marking.load(.acquire)) self.noteMarkWorkFailure();
                        };
                        self.unlockRemember();
                    }
                }
                if (is_marking) self.incrementalBarrierHeader(child);
            }
        }

        /// Fast batched write barrier for exact managed `owner` and `children`
        /// payloads (no `headerForPayload` lookups). Short-circuits in O(1)
        /// when marking is inactive and `owner` is young or already carded.
        pub fn writeBarrierSliceManaged(self: *Self, owner: *anyopaque, children: []const ?*anyopaque) void {
            if (children.len == 0) return;
            const nursery = self.isNurseryEnabled();
            const is_marking = self.marking.load(.acquire);
            if (!nursery and !is_marking) return;

            var parent: *Header = undefined;
            var need_card = false;
            if (nursery) {
                parent = headerOf(owner);
                std.debug.assert(parent.magic == header_magic);
                const pflags = @atomicLoad(u8, &parent.flags, .acquire);
                need_card = self.isBarrierOwnerOld(pflags) and (pflags & header_remembered_owner) == 0;
                if (!need_card and !is_marking) return;
            }
            for (children) |child_opt| {
                const ptr = child_opt orelse continue;
                const child = headerOf(ptr);
                std.debug.assert(child.magic == header_magic);
                if (need_card and self.isBarrierChildYoung(@atomicLoad(u8, &child.flags, .acquire))) {
                    self.rememberOwner(parent);
                    need_card = false;
                    if (!is_marking) return;
                }
                if (is_marking) self.incrementalBarrierHeader(child);
            }
        }

        /// Remember an old container whose weak slots changed. This does not mark
        /// the weak target; it merely ensures minor GC revisits the container to
        /// apply normal weak/ephemeron semantics.
        pub fn writeBarrierWeak(self: *Self, owner: ?*anyopaque) void {
            if (!self.isNurseryEnabled()) return;
            const p = owner orelse {
                self.nursery_force_full.store(true, .release);
                return;
            };
            const h = self.headerForPayload(p) orelse {
                self.nursery_force_full.store(true, .release);
                return;
            };
            if (self.isBarrierOwnerOld(@atomicLoad(u8, &h.flags, .acquire))) self.rememberOwner(h);
        }

        fn writeBarrierUnified(self: *Self, owner: ?*anyopaque, cell: ?*anyopaque) void {
            const nursery = self.isNurseryEnabled();
            const is_marking = self.marking.load(.acquire);
            if (!nursery and !is_marking) return;
            const child_ptr = cell orelse return;
            var resolved_parent: ?*Header = null;
            var parent_resolved = false;
            if (nursery and !is_marking and (!debug_build or !@hasDecl(Binding, "classifyConservativeInterior"))) {
                if (owner) |owner_ptr| {
                    parent_resolved = true;
                    if (self.headerForPayload(owner_ptr)) |parent| {
                        const pflags = @atomicLoad(u8, &parent.flags, .acquire);
                        if (!self.isBarrierOwnerOld(pflags) or (pflags & header_remembered_owner) != 0)
                            return;
                        resolved_parent = parent;
                    }
                }
            }
            const child = self.headerForPayload(child_ptr) orelse {
                if (nursery and debug_build) {
                    if (self.bindingClassifyConservativeInterior(@intFromPtr(child_ptr))) |ownership| switch (ownership) {
                        .outside => {},
                        .owned_empty, .allocation => std.debug.panic(
                            "GC write barrier received stale owned cell at 0x{x}",
                            .{@intFromPtr(child_ptr)},
                        ),
                    };
                }
                return;
            };
            const child_flags = @atomicLoad(u8, &child.flags, .acquire);
            if (nursery and self.isBarrierChildYoung(child_flags)) {
                if (resolved_parent) |parent| {
                    self.rememberOwner(parent);
                } else if (parent_resolved) {
                    self.rememberYoungChild(null, child);
                } else {
                    self.rememberYoungChild(owner, child);
                }
            }
            if (is_marking) {
                self.incrementalBarrierHeader(child);
            }
        }

        fn rememberYoungChild(self: *Self, owner: ?*anyopaque, child: *Header) void {
            if (owner) |owner_ptr| {
                if (self.headerForPayload(owner_ptr)) |parent| {
                    const parent_flags = @atomicLoad(u8, &parent.flags, .acquire);
                    if (self.isBarrierOwnerOld(parent_flags) and (parent_flags & header_remembered_owner) == 0)
                        self.rememberOwner(parent);
                    return;
                }
            }
            // Compatibility path for embedders that only provide the child. It
            // is conservative but sound: retain that target for this nursery
            // cycle, then tenure it and discard the entry.
            if (!headerFlagSetIfClear(child, header_remembered_target, .acq_rel)) return;
            self.lockRemember();
            self.remembered_targets.append(self.aux, child) catch {
                headerFlagStore(child, header_remembered_target, false, .release);
                self.nursery_force_full.store(true, .release);
                if (self.marking.load(.acquire)) self.noteMarkWorkFailure();
            };
            self.unlockRemember();
        }

        fn rememberOwner(self: *Self, h: *Header) void {
            if (!headerFlagSetIfClear(h, header_remembered_owner, .acq_rel)) return;
            self.lockRemember();
            self.remembered_owners.append(self.aux, h) catch {
                headerFlagStore(h, header_remembered_owner, false, .release);
                self.nursery_force_full.store(true, .release);
                if (self.marking.load(.acquire)) self.noteMarkWorkFailure();
            };
            self.unlockRemember();
        }

        fn incrementalBarrierHeader(self: *Self, h: *Header) void {
            if (!self.claimMark(h)) return;
            // Leaf cells have no outgoing pointers: shading their mark bit
            // completes blackening with zero lock or mark-stack traffic.
            if (isLeafKind(h.kind)) return;
            if (self.concurrent.load(.acquire)) {
                // Hand the greyed cell to the marker thread (it owns mark_stack).
                self.lockBarrier();
                // A parallel collector can abort between the lock-free
                // `concurrent` check above and this critical section. Re-check
                // while holding the hand-off lock so a stale mutator cannot
                // append into `barrier_buf` after abort cleared it.
                if (self.marking.load(.acquire) and self.concurrent.load(.acquire))
                    self.barrier_buf.append(self.aux, h) catch self.noteMarkWorkFailure();
                self.unlockBarrier();
            } else {
                // In a parallel heap, mutators must never append to the
                // marker-private stack. This branch is reachable only from a
                // stale `marking=true` observation during abort/finish, after
                // `concurrent` has been cleared; the claim is harmless and the
                // next cycle re-whitens every cell.
                if (self.parallel) return;
                self.mark_stack.append(self.aux, h) catch self.noteMarkWorkFailure();
            }
        }

        inline fn noteMarkWorkFailure(self: *Self) void {
            self.mark_work_failed.store(true, .release);
        }

        fn appendMarkSlice(self: *Self, items: []const *Header) bool {
            self.mark_stack.appendSlice(self.aux, items) catch {
                self.noteMarkWorkFailure();
                return false;
            };
            return true;
        }

        inline fn beginMarkAttempt(self: *Self) void {
            self.mark_work_failed.store(false, .release);
            self.mark_overflow.store(false, .release);
        }

        fn drainMarkOverflow(self: *Self, v: anytype, comptime minor: bool) void {
            while (self.mark_overflow.swap(false, .acq_rel)) {
                if (minor) {
                    const owned_enumeration = self.bindingEnumeratesOwnedCells();
                    var cursor = if (owned_enumeration) self.young_all else self.all;
                    while (cursor) |h| : (cursor = h.next) {
                        if (!headerFlagLoad(h, header_young, .monotonic)) break;
                        if ((h.flags & header_overflow) != 0) {
                            headerFlagClearPlain(h, header_overflow);
                            self.noteWeakContainer(h);
                            traceMinorCell(v, h);
                        }
                    }
                } else {
                    var it = self.cellIterator();
                    while (it.next()) |h| {
                        if (headerFlagLoad(h, header_overflow, .acquire)) {
                            if (self.parallel or self.concurrent.load(.acquire))
                                headerFlagStore(h, header_overflow, false, .release)
                            else
                                headerFlagClearPlain(h, header_overflow);
                            self.noteWeakContainer(h);
                            Binding.trace(payloadOf(h), h.kind, v);
                        }
                    }
                }
                while (self.mark_stack.pop()) |h| {
                    if (self.mark_stack.items.len != 0)
                        @prefetch(self.mark_stack.items[self.mark_stack.items.len - 1], .{ .rw = .read, .locality = 1 });
                    self.noteWeakContainer(h);
                    if (minor) traceMinorCell(v, h) else Binding.trace(payloadOf(h), h.kind, v);
                }
            }
        }

        pub fn markWorkPublicationFailed(self: *const Self) bool {
            return self.mark_work_failed.load(.acquire);
        }

        /// Record whether no cell carries a mark. Mutators of a parallel heap
        /// publish born-grey cells at the same time, so the store is atomic. It
        /// needs no order: a parallel heap whitens whatever the flag says.
        inline fn noteAllMarksClear(self: *Self, clear: bool) void {
            @atomicStore(bool, &self.all_marks_clear, clear, .monotonic);
        }

        /// Atomically claim a white cell as grey (returns true once per cell).
        /// Under a concurrent mark the claim is a compare-and-set so the marker
        /// and a mutator's `writeBarrier` never both push the same cell; the
        /// single-threaded path is a plain check.
        fn claimMark(self: *Self, h: *Header) bool {
            if (self.parallel or self.concurrent.load(.acquire)) {
                if (!headerFlagSetIfClear(h, header_marked, .acq_rel)) return false;
                _ = @atomicRmw(usize, &self.marked_count, .Add, 1, .monotonic);
                return true;
            }
            if ((h.flags & header_marked) != 0) return false;
            self.noteAllMarksClear(false);
            headerFlagSetPlain(h, header_marked);
            self.marked_count += 1;
            return true;
        }

        pub inline fn lockBarrier(self: *Self) void {
            spinLockAcquire(&self.barrier_lock);
        }
        pub inline fn unlockBarrier(self: *Self) void {
            spinLockRelease(&self.barrier_lock);
        }

        inline fn lockRemember(self: *Self) void {
            spinLockAcquire(&self.remember_lock);
        }
        inline fn unlockRemember(self: *Self) void {
            spinLockRelease(&self.remember_lock);
        }

        inline fn lockWeak(self: *Self) void {
            _ = self;
            global_weak_lock.lock();
        }
        inline fn unlockWeak(self: *Self) void {
            _ = self;
            global_weak_lock.unlock();
        }

        inline fn lockAlloc(self: *Self) void {
            spinLockAcquire(&self.alloc_lock);
            if (builtin.is_test) self.alloc_lock_acquisitions_for_testing += 1;
        }
        inline fn unlockAlloc(self: *Self) void {
            spinLockRelease(&self.alloc_lock);
        }

        inline fn publishCollectionPhase(self: *Self, boundary: CollectionPhaseBoundary) void {
            if (comptime @hasDecl(Binding, "collectionPhaseBoundary"))
                Binding.collectionPhaseBoundary(self.ctx, boundary);
        }

        /// Begin an incremental mark: whiten all cells and grey the roots. The
        /// mutator then runs between `markStep`s with the `writeBarrier` active.
        /// Single-mutator only; multi-mutator heaps must use `collect()` (STW)
        /// or `beginConcurrentMarkParallel()`.
        pub fn startMarking(self: *Self) void {
            std.debug.assert(!self.parallel);
            self.startMarkingInternal();
        }

        inline fn noteWeakContainer(self: *Self, h: *Header) void {
            if (comptime @hasDecl(Binding, "isWeakContainer")) {
                if (Binding.isWeakContainer(h.kind)) {
                    const claimed = if (self.parallel or self.concurrent.load(.acquire))
                        headerFlagSetIfClear(h, header_weak_queued, .acq_rel)
                    else blk: {
                        if ((h.flags & header_weak_queued) != 0) break :blk false;
                        headerFlagSetPlain(h, header_weak_queued);
                        break :blk true;
                    };
                    if (!claimed) return;
                    if (self.weak_containers.items.len < self.weak_containers.capacity) {
                        self.weak_containers.appendAssumeCapacity(h);
                        return;
                    }
                    self.weak_containers.append(self.aux, h) catch self.noteMarkWorkFailure();
                }
            }
        }

        fn clearWeakQueuedFlags(self: *Self) void {
            if (comptime @hasDecl(Binding, "isWeakContainer")) {
                for (self.weak_containers.items) |h| {
                    if (h.magic == header_magic) {
                        if (self.parallel)
                            headerFlagStore(h, header_weak_queued, false, .release)
                        else
                            headerFlagClearPlain(h, header_weak_queued);
                    }
                }
                self.last_weak_containers_peak = @max(self.last_weak_containers_peak, self.weak_containers.items.len);
            }
            self.weak_containers.clearRetainingCapacity();
        }

        inline fn bindingHasWeakWork(self: *Self) bool {
            return if (@hasDecl(Binding, "hasWeakWork")) Binding.hasWeakWork(self.ctx) else true;
        }

        fn reserveConcurrentWeakScratch(self: *Self) void {
            if (!self.bindingHasWeakWork()) return;
            const weak_bound = @max(self.live_cells, self.last_weak_slots_peak);
            const atomic_bound = @max(self.live_cells, self.last_weak_atomic_slots_peak);
            if (comptime @hasDecl(Binding, "isWeakContainer")) {
                if (self.last_weak_containers_peak != 0) {
                    self.weak_containers.ensureTotalCapacity(self.aux, self.last_weak_containers_peak) catch
                        self.noteMarkWorkFailure();
                }
            }
            self.lockWeak();
            defer self.unlockWeak();
            self.weak_slots.ensureTotalCapacity(self.aux, weak_bound) catch self.noteMarkWorkFailure();
            self.weak_atomic_slots.ensureTotalCapacity(self.aux, atomic_bound) catch self.noteMarkWorkFailure();
        }

        fn startMarkingInternal(self: *Self) void {
            self.finishSweeping();
            self.beginMarkAttempt();
            self.publishCollectionPhase(.full_prepare_begin);
            self.collection_kind = .full;
            _ = self.closeAndFoldPublicationShards();
            if (self.parallel or !@atomicLoad(bool, &self.all_marks_clear, .monotonic)) {
                var it = self.cellIterator();
                while (it.next()) |h| {
                    if (!it.use_owned) {
                        if (h.next) |nxt| @prefetch(nxt, .{ .rw = .read, .locality = 0 });
                    }
                    headerFlagClearPlain(h, header_marked);
                }
            } else if (debug_build) {
                self.assertAllMarksClear();
            }
            self.noteAllMarksClear(false);
            self.marked_count = 0;
            self.mark_stack.clearRetainingCapacity();
            self.weak_containers.clearRetainingCapacity();
            // Reserve the mark stack to the live-cell count up front — the grey
            // set can never exceed it (each cell is greyed at most once). When
            // overflow recovery is enabled, an OOM here is non-fatal and falls
            // back to in-header overflow rescanning.
            self.mark_stack.ensureTotalCapacity(self.aux, self.live_cells) catch {
                if (!self.mark_overflow_recovery) self.noteMarkWorkFailure();
            };
            self.lockWeak();
            self.weak_slots.clearRetainingCapacity();
            self.weak_atomic_slots.clearRetainingCapacity();
            self.unlockWeak();
            self.addr_index_built.store(false, .release);
            self.marking.store(true, .release);
            self.publishCollectionPhase(.full_trace_begin);
            var v = VisitorFor(.full_stw){ .heap = self };
            Binding.traceRoots(self.ctx, &v);
        }

        /// Process up to `budget` grey cells (0 = unbounded). Returns true when
        /// the mark stack is empty (the grey set is drained for now). Because the
        /// barrier keeps shading during mutation, "drained" is not final until
        /// `finishMarking` re-checks under a stop.
        pub fn markStep(self: *Self, budget: usize) bool {
            std.debug.assert(!self.parallel);
            return self.markStepInternal(budget);
        }

        fn markStepComptime(self: *Self, comptime bounded: bool, budget: usize) bool {
            var v = VisitorFor(.full_stw){ .heap = self };
            var n: usize = 0;
            while (self.mark_stack.pop()) |h| {
                const rem = self.mark_stack.items.len;
                if (rem >= 2)
                    @prefetch(self.mark_stack.items[rem - 2], .{ .rw = .read, .locality = 1 })
                else if (rem == 1)
                    @prefetch(self.mark_stack.items[0], .{ .rw = .read, .locality = 1 });
                self.noteWeakContainer(h);
                Binding.trace(payloadOf(h), h.kind, &v);
                if (comptime bounded) {
                    n += 1;
                    if (n >= budget) return self.mark_stack.items.len == 0 and !self.mark_overflow.load(.acquire);
                }
            }
            if (comptime !bounded) {
                if (self.mark_overflow.load(.acquire)) {
                    self.drainMarkOverflow(&v, false);
                }
            }
            return self.mark_stack.items.len == 0 and !self.mark_overflow.load(.acquire);
        }

        fn markStepInternal(self: *Self, budget: usize) bool {
            if (budget == 0) return self.markStepComptime(false, 0);
            return self.markStepComptime(true, budget);
        }

        /// Finish an incremental mark (stop-the-world tail): re-scan the roots,
        /// drain the grey set, run the ephemeron fixpoint and weak processing,
        /// then sweep. The root re-scan closes the one gap the heap-store
        /// insertion barrier doesn't: a reachable-but-white cell the mutator
        /// moved onto a *root* (an operand stack, a native frame, the microtask
        /// queue) after `startMarking` snapshotted them. Heap→heap moves are
        /// covered by the barrier; root moves are covered here.
        pub fn finishMarking(self: *Self) void {
            self.finishMarkingInternal(true);
        }

        fn finishMarkingInternal(self: *Self, rescan_roots: bool) void {
            std.debug.assert(self.marking.load(.acquire));
            var v = VisitorFor(.full_stw){ .heap = self };
            if (rescan_roots) {
                Binding.traceRoots(self.ctx, &v);
                while (self.mark_stack.pop()) |h| {
                    if (self.mark_stack.items.len != 0)
                        @prefetch(self.mark_stack.items[self.mark_stack.items.len - 1], .{ .rw = .read, .locality = 1 });
                    self.noteWeakContainer(h);
                    Binding.trace(payloadOf(h), h.kind, &v);
                }
            }
            if (self.mark_overflow.load(.acquire)) self.drainMarkOverflow(&v, false);
            if (self.markWorkPublicationFailed()) {
                self.abortMarkAttempt();
                return;
            }
            self.marking.store(false, .release);
            self.publishCollectionPhase(.full_sweep_begin);
            if (!self.sweepPhase(&v)) {
                self.abortMarkAttempt();
                return;
            }
            self.publishCollectionPhase(.full_sweep_end);
            self.reopenShardedPublication();
            self.runAfterSweep();
            self.publishCollectionPhase(.full_post_sweep_end);
        }

        /// Finish marking and begin **incremental sweeping**: rescans roots,
        /// drains any remaining mark work, runs ephemeron/weak passes (so no
        /// weak slot can ever dangle), and detaches the old cell list so the
        /// embedder can reclaim dead cells in bounded `sweepStep(budget)` slices
        /// while mutators allocate fresh cells into `self.all`.
        /// Single-mutator only; owned-enumeration bindings complete immediately.
        pub fn finishMarkingIncrementalSweep(self: *Self) void {
            std.debug.assert(!self.parallel);
            std.debug.assert(self.marking.load(.acquire));
            std.debug.assert(!self.sweeping);
            var v = VisitorFor(.full_stw){ .heap = self };
            Binding.traceRoots(self.ctx, &v);
            while (self.mark_stack.pop()) |h| {
                if (self.mark_stack.items.len != 0)
                    @prefetch(self.mark_stack.items[self.mark_stack.items.len - 1], .{ .rw = .read, .locality = 1 });
                self.noteWeakContainer(h);
                Binding.trace(payloadOf(h), h.kind, &v);
            }
            if (self.mark_overflow.load(.acquire)) self.drainMarkOverflow(&v, false);
            if (self.markWorkPublicationFailed()) {
                self.abortMarkAttempt();
                return;
            }
            self.marking.store(false, .release);
            self.publishCollectionPhase(.full_sweep_begin);
            if (self.bindingEnumeratesOwnedCells()) {
                if (!self.sweepPhase(&v)) {
                    self.abortMarkAttempt();
                    return;
                }
                self.publishCollectionPhase(.full_sweep_end);
                self.reopenShardedPublication();
                self.runAfterSweep();
                self.publishCollectionPhase(.full_post_sweep_end);
                return;
            }
            if (!self.runWeakAndEphemeronPass(&v)) {
                self.abortMarkAttempt();
                return;
            }
            // Detach the marked-and-weak-cleaned list for stepped reclamation.
            // Every survivor in `sweep_cursor` will be tenured; reset young
            // counters so new allocations during incremental sweep track only
            // the fresh young prefix in `self.all`.
            self.sweep_cursor = self.all;
            self.all = null;
            self.young_cells = 0;
            self.young_bytes = 0;
            self.sweep_survivors_head = null;
            self.sweep_survivors_tail = null;
            self.sweep_new_tail = null;
            self.sweeping = true;
            if (self.sweep_cursor == null) _ = self.sweepStep(0);
        }

        /// Reclaim up to `budget` cells (`0` = drain completely) from an
        /// in-progress incremental sweep. Returns `true` when the sweep has
        /// finished (including firing `afterSweep` and phase boundaries).
        pub fn sweepStep(self: *Self, budget: usize) bool {
            if (!self.sweeping) return true;
            var release_cache: if (@hasDecl(Binding, "freeCellStorageBatch")) ReleaseBatchCache else void =
                if (@hasDecl(Binding, "freeCellStorageBatch")) .{} else {};
            var processed: usize = 0;
            var reclaimed_cells: usize = 0;
            var reclaimed_bytes: usize = 0;
            var promoted_cells: usize = 0;
            var promoted_bytes: usize = 0;

            while (self.sweep_cursor) |h| {
                const next = h.next;
                if (next) |nxt| @prefetch(nxt, .{ .rw = .read, .locality = 0 });
                self.sweep_cursor = next;
                const total = header_stride + headerPayloadSize(h);
                if (headerFlagLoad(h, header_marked, .monotonic)) {
                    if ((h.flags & header_young) != 0) {
                        h.flags &= ~(header_young | header_young_edge | header_marked);
                        h.age = tenured_age;
                        promoted_cells += 1;
                        promoted_bytes += total;
                    } else {
                        headerFlagClearPlain(h, header_marked);
                    }
                    h.next = null;
                    if (self.sweep_survivors_tail) |tail| {
                        tail.next = h;
                    } else {
                        self.sweep_survivors_head = h;
                    }
                    self.sweep_survivors_tail = h;
                } else {
                    const needs_fin = bindingNeedsFinalize(h.kind);
                    if (needs_fin or !binding_free_batch_unpublishes)
                        self.bindingUnpublishCellAllocation(h, total);
                    if (needs_fin) Binding.finalize(self.ctx, payloadOf(h), h.kind);
                    self.unindexPayloadLocked(h);
                    h.magic = 0;
                    reclaimed_cells += 1;
                    reclaimed_bytes += total;
                    if (@hasDecl(Binding, "freeCellStorageBatch")) {
                        release_cache.push(self.ctx, total, h);
                    } else {
                        const base: [*]align(16) u8 = @ptrCast(@alignCast(h));
                        self.backing.free(base[0..total]);
                    }
                }
                processed += 1;
                if (budget != 0 and processed >= budget) break;
            }
            if (@hasDecl(Binding, "freeCellStorageBatch"))
                release_cache.flushAll(self.ctx);

            std.debug.assert(self.live_cells >= reclaimed_cells);
            std.debug.assert(self.bytes_live >= reclaimed_bytes);
            self.live_cells -= reclaimed_cells;
            self.bytes_live -= reclaimed_bytes;
            self.total_reclaimed_cells +|= reclaimed_cells;
            self.total_reclaimed_bytes +|= reclaimed_bytes;
            self.promoted_cells += promoted_cells;
            self.promoted_bytes += promoted_bytes;

            if (self.sweep_cursor != null) return false;

            // Splice tenured survivors onto the tail of `self.all` in O(1) so
            // newly allocated young cells remain strictly ahead of old cells.
            if (self.sweep_survivors_head) |surv_head| {
                if (self.sweep_new_tail) |tail| {
                    std.debug.assert(self.all != null and tail.next == null);
                    tail.next = surv_head;
                } else {
                    std.debug.assert(self.all == null);
                    self.all = surv_head;
                }
            }
            self.sweep_survivors_head = null;
            self.sweep_survivors_tail = null;
            self.sweep_new_tail = null;
            self.sweeping = false;
            if (self.live_cells == 0) self.payload_index_complete = true;
            self.collections += 1;
            self.full_collections += 1;
            self.last_full_collection_bytes = self.bytes_live - self.young_bytes;
            self.threshold_bytes = self.nextFullThreshold((self.bytes_live - self.young_bytes) +| self.external_bytes.load(.acquire));
            self.young_marks_clear = true;
            self.noteAllMarksClear(true);
            self.nursery_force_full.store(false, .release);
            if (self.auto_trim_scratch) self.trimCollectorScratch();
            self.publishCollectionPhase(.full_sweep_end);
            self.reopenShardedPublication();
            self.runAfterSweep();
            self.publishCollectionPhase(.full_post_sweep_end);
            return true;
        }

        /// Drain any in-progress incremental sweep to completion.
        pub fn finishSweeping(self: *Self) void {
            if (self.sweeping) _ = self.sweepStep(0);
        }

        /// A full stop-the-world cycle: mark from roots, clear dead weak edges,
        /// sweep (finalizing) the white cells. Avoids the redundant second root
        /// scan that incremental `finishMarking` needs after mutator execution.
        /// Uses parallel worker threads when `setMarkThreads(n > 1)` is enabled
        /// on sufficiently large heaps.
        pub fn collect(self: *Self) void {
            self.startMarkingInternal();
            if (!builtin.single_threaded and self.mark_threads > 1 and
                !self.mark_overflow_recovery and self.mark_stack.items.len > 0 and
                self.live_cells >= 512)
            {
                self.drainMarkStackParallel();
            } else {
                _ = self.markStepInternal(0); // drain fully
            }
            self.finishMarkingInternal(false);
        }

        const max_mark_workers = 16;

        const ParallelWorker = struct {
            const W = @This();
            heap: *Self,
            pool: *MarkPool,
            local_stack: std.ArrayListUnmanaged(*Header) = .empty,
            local_weak_slots: std.ArrayListUnmanaged(*?*anyopaque) = .empty,
            local_weak_atomic_slots: std.ArrayListUnmanaged(*std.atomic.Value(?*anyopaque)) = .empty,
            local_weak_containers: std.ArrayListUnmanaged(*Header) = .empty,
            local_marked: usize = 0,

            const ParallelVisitor = struct {
                const PV = @This();
                worker: *W,
                heap: *Self,
                oom: bool = false,
                young_edge: bool = false,

                inline fn markHeader(pv: *PV, h: *Header) void {
                    // World is stopped and the heap graph is immutable during
                    // parallel STW marking; `.monotonic` atomically deduplicates
                    // claims without emitting per-cell acquire/release fences.
                    if (!headerFlagSetIfClear(h, header_marked, .monotonic)) return;
                    pv.worker.local_marked += 1;
                    if (!isLeafKind(h.kind)) {
                        if (pv.worker.local_stack.items.len < pv.worker.local_stack.capacity) {
                            pv.worker.local_stack.appendAssumeCapacity(h);
                        } else {
                            @branchHint(.cold);
                            pv.worker.local_stack.append(pv.heap.aux, h) catch {
                                pv.oom = true;
                                pv.worker.pool.oom.store(true, .release);
                            };
                        }
                    }
                }

                pub fn mark(pv: *PV, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    pv.markNonNull(p);
                }
                pub inline fn markNonNull(pv: *PV, cell: *anyopaque) void {
                    const h = Self.headerOf(cell);
                    if (h.magic != header_magic) std.debug.panic("GC mark of non-GC cell at 0x{x}", .{@intFromPtr(cell)});
                    pv.markHeader(h);
                }
                pub fn markSlice(pv: *PV, cells: []const ?*anyopaque) void {
                    for (cells, 0..) |cell, i| {
                        if (i + 2 < cells.len) {
                            if (cells[i + 2]) |ahead|
                                @prefetch(Self.headerOf(ahead), .{ .rw = .read, .locality = 1 });
                        }
                        if (cell) |p| pv.markNonNull(p);
                    }
                }
                pub fn markProperty(pv: *PV, name: []const u8, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    const h = Self.headerOf(p);
                    if (h.magic != header_magic) std.debug.panic("GC mark of non-GC cell at 0x{x} from property {s}", .{ @intFromPtr(p), name });
                    pv.markHeader(h);
                }
                pub fn markIndex(pv: *PV, index: usize, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    const h = Self.headerOf(p);
                    if (h.magic != header_magic) std.debug.panic("GC mark of non-GC cell at 0x{x} from index {d}", .{ @intFromPtr(p), index });
                    pv.markHeader(h);
                }
                pub fn markVariable(pv: *PV, name: []const u8, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    const h = Self.headerOf(p);
                    if (h.magic != header_magic) std.debug.panic("GC mark of non-GC cell at 0x{x} from variable {s}", .{ @intFromPtr(p), name });
                    pv.markHeader(h);
                }
                pub fn markInternal(pv: *PV, name: []const u8, cell: ?*anyopaque) void {
                    const p = cell orelse return;
                    const h = Self.headerOf(p);
                    if (h.magic != header_magic) std.debug.panic("GC mark of non-GC cell at 0x{x} from internal slot {s}", .{ @intFromPtr(p), name });
                    pv.markHeader(h);
                }
                pub fn isManaged(pv: *PV, cell: ?*anyopaque) bool {
                    const p = cell orelse return false;
                    return pv.heap.headerForPayload(p) != null;
                }
                pub fn isMarked(_: *PV, cell: ?*anyopaque) bool {
                    const p = cell orelse return false;
                    const h = Self.headerOf(p);
                    std.debug.assert(h.magic == header_magic);
                    return headerFlagLoad(h, header_marked, .monotonic);
                }
                pub fn markConservativeWord(pv: *PV, word: usize) void {
                    const h = pv.heap.headerForInteriorAddress(word) orelse return;
                    pv.markHeader(h);
                }
                pub fn markConservativeWords(pv: *PV, start: [*]const usize, words: usize) void {
                    var i: usize = 0;
                    while (i < words) : (i += 1) pv.markConservativeWord(start[i]);
                }
                pub fn minorTraceEpoch(_: *PV) u64 {
                    return 0;
                }
                pub fn concurrent(_: *PV) bool {
                    return false;
                }
                pub fn deferToFinish(pv: *PV, cell: *anyopaque) void {
                    pv.worker.local_stack.append(pv.heap.aux, Self.headerOf(cell)) catch {
                        pv.oom = true;
                        pv.worker.pool.oom.store(true, .release);
                    };
                }
                pub fn markWeak(pv: *PV, slot: *?*anyopaque) void {
                    pv.worker.local_weak_slots.append(pv.heap.aux, slot) catch {
                        pv.oom = true;
                        pv.worker.pool.oom.store(true, .release);
                    };
                }
                pub fn markWeakAtomic(pv: *PV, slot: *std.atomic.Value(?*anyopaque)) void {
                    pv.worker.local_weak_atomic_slots.append(pv.heap.aux, slot) catch {
                        pv.oom = true;
                        pv.worker.pool.oom.store(true, .release);
                    };
                }
            };

            inline fn noteWeakContainerLocal(w: *W, h: *Header) void {
                if (comptime @hasDecl(Binding, "isWeakContainer")) {
                    if (Binding.isWeakContainer(h.kind)) {
                        if (headerFlagSetIfClear(h, header_weak_queued, .acq_rel)) {
                            w.local_weak_containers.append(w.heap.aux, h) catch {
                                w.pool.oom.store(true, .release);
                            };
                        }
                    }
                }
            }

            fn runCycle(w: *W) void {
                var pv = ParallelVisitor{ .worker = w, .heap = w.heap };
                var is_active = w.local_stack.items.len != 0;
                var traced: usize = 0;
                while (true) {
                    while (w.local_stack.pop()) |h| {
                        const rem = w.local_stack.items.len;
                        if (rem >= 2)
                            @prefetch(w.local_stack.items[rem - 2], .{ .rw = .read, .locality = 1 })
                        else if (rem == 1)
                            @prefetch(w.local_stack.items[0], .{ .rw = .read, .locality = 1 });
                        // Share half of our local stack when other workers are idle
                        // (checked every 16 pops to avoid reading contended state per cell).
                        traced += 1;
                        if ((traced & 15) == 0 and rem >= 32 and w.pool.idle_count.load(.monotonic) > 0) {
                            const donate = rem / 2;
                            const start = rem - donate;
                            spinLockAcquire(&w.pool.lock);
                            if (w.pool.shared_stack.appendSlice(w.heap.aux, w.local_stack.items[start..])) {
                                w.local_stack.items.len = start;
                                w.pool.shared_len.store(w.pool.shared_stack.items.len, .release);
                            } else |_| {
                                w.pool.oom.store(true, .release);
                            }
                            spinLockRelease(&w.pool.lock);
                        }
                        w.noteWeakContainerLocal(h);
                        Binding.trace(payloadOf(h), h.kind, &pv);
                    }

                    spinLockAcquire(&w.pool.lock);
                    if (w.pool.oom.load(.acquire)) {
                        if (is_active) {
                            w.pool.active_workers -= 1;
                            is_active = false;
                        }
                        w.pool.done = true;
                        w.pool.done_flag.store(true, .release);
                        spinLockRelease(&w.pool.lock);
                        break;
                    }
                    const avail = w.pool.shared_stack.items.len;
                    if (avail > 0) {
                        const take = @min(@as(usize, 64), @max(@as(usize, 1), avail / w.pool.worker_count));
                        const start = avail - take;
                        if (w.local_stack.appendSlice(w.heap.aux, w.pool.shared_stack.items[start..])) {
                            w.pool.shared_stack.items.len = start;
                            w.pool.shared_len.store(start, .release);
                            if (!is_active) {
                                w.pool.active_workers += 1;
                                is_active = true;
                            }
                            spinLockRelease(&w.pool.lock);
                            continue;
                        } else |_| {
                            w.pool.oom.store(true, .release);
                            if (is_active) {
                                w.pool.active_workers -= 1;
                                is_active = false;
                            }
                            w.pool.done = true;
                            w.pool.done_flag.store(true, .release);
                            spinLockRelease(&w.pool.lock);
                            break;
                        }
                    }
                    if (is_active) {
                        w.pool.active_workers -= 1;
                        is_active = false;
                    }
                    if (w.pool.active_workers == 0 or w.pool.done) {
                        w.pool.done = true;
                        w.pool.done_flag.store(true, .release);
                        spinLockRelease(&w.pool.lock);
                        break;
                    }
                    _ = w.pool.idle_count.fetchAdd(1, .monotonic);
                    spinLockRelease(&w.pool.lock);
                    // Wait lock-free until work is donated or all workers finish,
                    // avoiding hammering `pool.lock` while other cores are tracing.
                    var spins: usize = 0;
                    while (w.pool.shared_len.load(.acquire) == 0 and !w.pool.done_flag.load(.acquire)) : (spins += 1) {
                        if (spins < 32)
                            std.atomic.spinLoopHint()
                        else
                            std.Thread.yield() catch std.atomic.spinLoopHint();
                    }
                    _ = w.pool.idle_count.fetchSub(1, .monotonic);
                    if (w.pool.done_flag.load(.acquire)) break;
                }
            }

            fn bgMain(w: *W) void {
                const pool = w.pool;
                var seen_epoch: u32 = 0;
                while (true) {
                    while (true) {
                        const cur = pool.epoch.load(.acquire);
                        if (cur != seen_epoch) {
                            seen_epoch = cur;
                            break;
                        }
                        if (comptime !builtin.single_threaded and @hasDecl(std.Thread, "Futex")) {
                            std.Thread.Futex.wait(&pool.epoch, seen_epoch);
                        } else {
                            std.Thread.yield() catch std.atomic.spinLoopHint();
                        }
                    }
                    if (pool.stop.load(.acquire)) return;
                    w.runCycle();
                    if (pool.finished_bg.fetchAdd(1, .acq_rel) + 1 == pool.spawned) {
                        if (comptime !builtin.single_threaded and @hasDecl(std.Thread, "Futex")) {
                            std.Thread.Futex.wake(&pool.finished_bg, 1);
                        }
                    }
                }
            }
        };

        const CacheAlignedWorker = struct {
            worker: ParallelWorker align(std.atomic.cache_line) = undefined,
        };

        const MarkPool = struct {
            heap: *Self,
            worker_count: usize,
            spawned: usize = 0,
            threads: [max_mark_workers - 1]std.Thread = undefined,
            workers: [max_mark_workers]CacheAlignedWorker = undefined,
            epoch: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
            stop: std.atomic.Value(bool) = .init(false),
            finished_bg: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
            lock: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
            idle_count: std.atomic.Value(usize) align(std.atomic.cache_line) = .init(0),
            shared_len: std.atomic.Value(usize) align(std.atomic.cache_line) = .init(0),
            done_flag: std.atomic.Value(bool) = .init(false),
            oom: std.atomic.Value(bool) = .init(false),
            shared_stack: std.ArrayListUnmanaged(*Header) = .empty,
            active_workers: usize = 0,
            done: bool = false,
        };

        fn ensureMarkPool(self: *Self) ?*MarkPool {
            if (comptime builtin.single_threaded) return null;
            if (self.mark_pool) |pool| return pool;
            const target_workers = @min(self.mark_threads, max_mark_workers);
            if (target_workers <= 1) return null;
            const pool = self.aux.create(MarkPool) catch return null;
            pool.* = .{
                .heap = self,
                .worker_count = target_workers,
            };
            for (0..target_workers) |i| {
                pool.workers[i].worker = .{ .heap = self, .pool = pool };
            }
            var spawned: usize = 0;
            for (1..target_workers) |i| {
                pool.threads[spawned] = std.Thread.spawn(.{}, ParallelWorker.bgMain, .{&pool.workers[i].worker}) catch break;
                spawned += 1;
            }
            if (spawned == 0) {
                self.aux.destroy(pool);
                return null;
            }
            pool.spawned = spawned;
            pool.worker_count = spawned + 1;
            self.mark_pool = pool;
            return pool;
        }

        fn destroyMarkPool(self: *Self) void {
            const pool = self.mark_pool orelse return;
            self.mark_pool = null;
            if (comptime !builtin.single_threaded) {
                pool.stop.store(true, .release);
                _ = pool.epoch.fetchAdd(1, .release);
                if (comptime @hasDecl(std.Thread, "Futex")) {
                    std.Thread.Futex.wake(&pool.epoch, std.math.maxInt(u32));
                }
                for (pool.threads[0..pool.spawned]) |*t| t.join();
            }
            for (pool.workers[0..pool.worker_count]) |*entry| {
                const w = &entry.worker;
                w.local_stack.deinit(self.aux);
                w.local_weak_slots.deinit(self.aux);
                w.local_weak_atomic_slots.deinit(self.aux);
                w.local_weak_containers.deinit(self.aux);
            }
            pool.shared_stack.deinit(self.aux);
            self.aux.destroy(pool);
        }

        fn drainMarkStackParallel(self: *Self) void {
            const pool = self.ensureMarkPool() orelse {
                _ = self.markStepInternal(0);
                return;
            };
            pool.heap = self;
            pool.oom.store(false, .monotonic);
            pool.idle_count.store(0, .monotonic);
            pool.shared_len.store(0, .monotonic);
            pool.done_flag.store(false, .monotonic);
            pool.done = false;
            pool.finished_bg.store(0, .monotonic);
            pool.shared_stack.clearRetainingCapacity();

            // Pre-distribute root work across workers before waking them so
            // multi-root graphs start tracing with zero initial lock contention.
            var initial_active: usize = 0;
            const total_roots = self.mark_stack.items.len;
            const n_workers = pool.worker_count;
            const pre_reserve = @min(@as(usize, 2048), @max(@as(usize, 256), self.live_cells / n_workers));
            for (0..n_workers) |i| {
                const w = &pool.workers[i].worker;
                w.heap = self;
                w.local_marked = 0;
                w.local_stack.clearRetainingCapacity();
                if (w.local_stack.capacity < pre_reserve)
                    w.local_stack.ensureTotalCapacity(self.aux, pre_reserve) catch {};
                w.local_weak_slots.clearRetainingCapacity();
                w.local_weak_atomic_slots.clearRetainingCapacity();
                w.local_weak_containers.clearRetainingCapacity();
            }
            if (total_roots >= n_workers) {
                const base = total_roots / n_workers;
                const rem = total_roots % n_workers;
                var offset: usize = 0;
                for (0..n_workers) |i| {
                    const count = base + @as(usize, if (i < rem) 1 else 0);
                    pool.workers[i].worker.local_stack.appendSlice(self.aux, self.mark_stack.items[offset .. offset + count]) catch {
                        pool.oom.store(true, .release);
                    };
                    offset += count;
                    if (pool.workers[i].worker.local_stack.items.len != 0) initial_active += 1;
                }
                self.mark_stack.clearRetainingCapacity();
            } else {
                for (self.mark_stack.items, 0..) |h, i| {
                    pool.workers[i].worker.local_stack.append(self.aux, h) catch {
                        pool.oom.store(true, .release);
                    };
                    if (pool.workers[i].worker.local_stack.items.len != 0) initial_active += 1;
                }
                self.mark_stack.clearRetainingCapacity();
            }
            pool.active_workers = initial_active;

            if (pool.oom.load(.acquire)) {
                self.noteMarkWorkFailure();
                return;
            }

            // Wake persistent background workers via Futex epoch increment.
            _ = pool.epoch.fetchAdd(1, .release);
            if (comptime !builtin.single_threaded and @hasDecl(std.Thread, "Futex")) {
                std.Thread.Futex.wake(&pool.epoch, std.math.maxInt(u32));
            }

            // Main thread participates as worker 0.
            pool.workers[0].worker.runCycle();

            // Wait for all background workers to complete this cycle.
            while (true) {
                const done_bg = pool.finished_bg.load(.acquire);
                if (done_bg == pool.spawned) break;
                if (comptime !builtin.single_threaded and @hasDecl(std.Thread, "Futex")) {
                    std.Thread.Futex.wait(&pool.finished_bg, done_bg);
                } else {
                    std.Thread.yield() catch std.atomic.spinLoopHint();
                }
            }

            if (pool.oom.load(.acquire)) self.noteMarkWorkFailure();

            self.lockWeak();
            for (pool.workers[0..n_workers]) |*entry| {
                const w = &entry.worker;
                self.marked_count += w.local_marked;
                if (w.local_weak_slots.items.len != 0) {
                    self.weak_slots.appendSlice(self.aux, w.local_weak_slots.items) catch self.noteMarkWorkFailure();
                    w.local_weak_slots.clearRetainingCapacity();
                }
                if (w.local_weak_atomic_slots.items.len != 0) {
                    self.weak_atomic_slots.appendSlice(self.aux, w.local_weak_atomic_slots.items) catch self.noteMarkWorkFailure();
                    w.local_weak_atomic_slots.clearRetainingCapacity();
                }
                if (w.local_weak_containers.items.len != 0) {
                    self.weak_containers.appendSlice(self.aux, w.local_weak_containers.items) catch self.noteMarkWorkFailure();
                    w.local_weak_containers.clearRetainingCapacity();
                }
            }
            self.unlockWeak();
        }

        /// Run a full collection and then compact every live cell accepted by
        /// the binding. Destination reservation is failure-atomic: allocation
        /// and the old→new index complete before the first old byte, root, edge,
        /// publication bit, or heap index is changed. Rewrite/commit hooks are
        /// therefore infallible and execute only with a complete plan.
        pub fn collectAndCompact(self: *Self) CompactionResult {
            if (comptime !supports_relocation) return .{ .status = .unsupported };
            self.collect();
            if (self.markWorkPublicationFailed()) return .{ .status = .out_of_memory };
            return self.compactLiveCells();
        }

        const RelocationSelection = enum {
            binding,
            minor_survivor,
        };

        fn compactLiveCells(self: *Self) CompactionResult {
            const result = self.compactSelectedCells(.binding);
            if (result.status == .compacted) {
                self.full_compactions += 1;
                self.total_compacted_cells +|= result.moved_cells;
                self.total_compacted_bytes +|= result.moved_bytes;
            }
            return result;
        }

        fn repairHeaderList(head: *?*Header, visitor: *const RelocationVisitorType, comptime minor_prefix_only: bool) void {
            const first = head.* orelse return;
            if (minor_prefix_only and (first.flags & (header_young | header_minor_survivor)) == 0) return;
            var resolved_cur = headerOf(visitor.resolve(payloadOf(first)));
            head.* = resolved_cur;
            var old_cursor: ?*Header = first;
            while (old_cursor) |old_header| {
                const old_next = old_header.next;
                if (old_next) |next| {
                    if (minor_prefix_only and (next.flags & (header_young | header_minor_survivor)) == 0) {
                        resolved_cur.next = next;
                        break;
                    }
                    if (next.next) |nxt2| @prefetch(nxt2, .{ .rw = .read, .locality = 0 });
                    const resolved_next = headerOf(visitor.resolve(payloadOf(next)));
                    resolved_cur.next = resolved_next;
                    resolved_cur = resolved_next;
                } else {
                    resolved_cur.next = null;
                }
                old_cursor = old_next;
            }
        }

        fn selectRelocationCandidate(
            self: *Self,
            selection: RelocationSelection,
            old_header: *Header,
            records: *std.ArrayListUnmanaged(RelocationRecordType),
            forwarding: ?*std.AutoHashMapUnmanaged(usize, relocation_mod.ForwardingEntry),
            min_old: *usize,
            max_old: *usize,
            moved_bytes: *usize,
        ) bool {
            const old_payload = payloadOf(old_header);
            const selected = switch (selection) {
                .binding => Binding.canRelocate(self.ctx, old_payload, old_header.kind),
                .minor_survivor => headerFlagLoad(old_header, header_minor_survivor, .monotonic) and
                    (if (@hasDecl(Binding, "canRelocateYoung"))
                        Binding.canRelocateYoung(self.ctx, old_payload, old_header.kind)
                    else
                        Binding.canRelocate(self.ctx, old_payload, old_header.kind)),
            };
            if (!selected) return true;
            const payload_size = old_header.size;
            const total = header_stride + @as(usize, payload_size);
            const new_header = self.reserveRelocationCell(total) orelse return false;
            std.debug.assert(new_header != @as(*anyopaque, @ptrCast(old_header)));
            std.debug.assert(@intFromPtr(new_header) % 16 == 0);
            const new_payload = payloadOf(@ptrCast(@alignCast(new_header)));
            const old_addr = @intFromPtr(old_payload);
            records.appendAssumeCapacity(.{
                .id = old_header.stable_id,
                .kind = old_header.kind,
                .size = payload_size,
                .old_payload = old_payload,
                .new_payload = new_payload,
            });
            if (forwarding) |fwd| {
                fwd.putAssumeCapacity(old_addr, .{
                    .new_payload = new_payload,
                    .id = old_header.stable_id,
                });
            }
            if (old_addr < min_old.*) min_old.* = old_addr;
            if (old_addr > max_old.*) max_old.* = old_addr;
            moved_bytes.* += total;
            return true;
        }

        fn compactSelectedCells(self: *Self, selection: RelocationSelection) CompactionResult {
            if (comptime !supports_relocation) return .{ .status = .unsupported };
            std.debug.assert(!self.marking.load(.acquire));
            std.debug.assert(!self.concurrent.load(.acquire));
            self.finishSweeping();

            if (self.parallel) self.lockAlloc();
            defer if (self.parallel) self.unlockAlloc();
            const reopen_shards = self.closeAndFoldPublicationShards();
            defer if (reopen_shards) self.reopenShardedPublication();

            const candidate_bound = switch (selection) {
                .binding => self.live_cells,
                .minor_survivor => self.last_minor_survived_cells,
            };
            if (candidate_bound == 0) return .{ .status = .no_candidates };

            self.relocation_records.clearRetainingCapacity();
            defer self.relocation_records.clearRetainingCapacity();
            self.relocation_records.ensureTotalCapacity(self.aux, candidate_bound) catch
                return .{ .status = .out_of_memory };
            const records = &self.relocation_records;

            // Only allocate a hash forwarding map when post-commit verification
            // hooks are compiled in (they inspect addresses AFTER old headers
            // are freed). Rewrite itself uses O(1) in-header forwarding!
            var verify_forwarding: std.AutoHashMapUnmanaged(usize, relocation_mod.ForwardingEntry) = .empty;
            defer if (comptime relocation_verify_hooks == 2) verify_forwarding.deinit(self.aux);
            if (comptime relocation_verify_hooks == 2) {
                const index_capacity = std.math.cast(u32, candidate_bound) orelse
                    return .{ .status = .out_of_memory };
                verify_forwarding.ensureTotalCapacity(self.aux, index_capacity) catch
                    return .{ .status = .out_of_memory };
            }
            const fwd_ptr: ?*std.AutoHashMapUnmanaged(usize, relocation_mod.ForwardingEntry) =
                if (comptime relocation_verify_hooks == 2) &verify_forwarding else null;

            var moved_bytes: usize = 0;
            var min_old: usize = std.math.maxInt(usize);
            var max_old: usize = 0;
            if (selection == .minor_survivor and self.minor_survivors_complete) {
                for (self.minor_survivors.items) |old_header| {
                    if (!self.selectRelocationCandidate(selection, old_header, records, fwd_ptr, &min_old, &max_old, &moved_bytes)) {
                        for (records.items) |record|
                            self.releaseRelocationReservation(headerOf(record.new_payload), header_stride + @as(usize, record.size));
                        return .{ .status = .out_of_memory };
                    }
                }
            } else {
                var cells = self.cellIterator();
                while (cells.next()) |old_header| {
                    if (!self.selectRelocationCandidate(selection, old_header, records, fwd_ptr, &min_old, &max_old, &moved_bytes)) {
                        for (records.items) |record|
                            self.releaseRelocationReservation(headerOf(record.new_payload), header_stride + @as(usize, record.size));
                        return .{ .status = .out_of_memory };
                    }
                }
            }
            if (records.items.len == 0) return .{ .status = .no_candidates };

            // Pre-reserve payload_index capacity before mutating any graph
            // state so commit-time re-indexing stays infallible.
            if (self.payload_index_enabled and !self.bindingAllCellsUseOwnedStorage()) {
                const need = std.math.cast(u32, records.items.len) orelse {
                    for (records.items) |record|
                        self.releaseRelocationReservation(headerOf(record.new_payload), header_stride + @as(usize, record.size));
                    return .{ .status = .out_of_memory };
                };
                self.payload_index.ensureUnusedCapacity(self.backing, need) catch {
                    for (records.items) |record|
                        self.releaseRelocationReservation(headerOf(record.new_payload), header_stride + @as(usize, record.size));
                    return .{ .status = .out_of_memory };
                };
            }

            const owned_enumeration = self.bindingEnumeratesOwnedCells();
            const all_moved_intrusive = selection == .binding and !owned_enumeration and records.items.len == self.live_cells;

            for (records.items, 0..) |*record, i| {
                if (i + 2 < records.items.len) {
                    @prefetch(headerOf(records.items[i + 2].old_payload), .{ .rw = .read, .locality = 0 });
                    @prefetch(headerOf(records.items[i + 2].new_payload), .{ .rw = .write, .locality = 0 });
                }
                const total = header_stride + @as(usize, record.size);
                const old_header = headerOf(record.old_payload);
                const new_header = headerOf(record.new_payload);
                const old_bytes: [*]const u8 = @ptrCast(old_header);
                const new_bytes: [*]u8 = @ptrCast(new_header);
                @memcpy(new_bytes[0..total], old_bytes[0..total]);
                // When every intrusive cell moves, `records` is in exact `all`
                // order — link `new_header.next` right here while hot in L1 so
                // we skip the entire `repairHeaderList(&self.all)` pass!
                if (all_moved_intrusive) {
                    new_header.next = if (i + 1 < records.items.len)
                        headerOf(records.items[i + 1].new_payload)
                    else
                        null;
                }
                // Stamp O(1) in-header forwarding pointer on old_header after
                // copying the real `magic`/`stable_id` to `new_header`.
                // `old_header.next` and `old_header.flags` remain untouched.
                old_header.magic = relocation_mod.forwarded_magic;
                old_header.stable_id = @fromBackingInt(@as(u64, @intFromPtr(record.new_payload)));
                record.state = .copied;
            }

            const visitor = RelocationVisitorType{
                .records = records.items,
                .header_stride = header_stride,
                .use_inline_forwarding = true,
                .min_old = min_old,
                .max_old = max_old,
            };
            Binding.relocateRoots(self.ctx, &visitor);
            // For moving minor collections with complete survivor/card tracking
            // (and no un-owned child-only remembered targets), only young
            // survivors, remembered owners, and owners whose cards retired this
            // cycle can point at moved young cells — keeping rewrites O(young +
            // remembered) instead of scanning the entire old generation!
            if (selection == .minor_survivor and self.minor_survivors_complete and !self.minor_had_remembered_targets) {
                for (self.minor_survivors.items) |old_header| {
                    if (isLeafKind(old_header.kind)) continue;
                    const current_payload = visitor.resolve(payloadOf(old_header));
                    Binding.relocateCell(self.ctx, current_payload, old_header.kind, &visitor);
                }
                for (self.remembered_owners.items) |owner_header| {
                    // Newly promoted survivors are already in `minor_survivors`.
                    if (headerFlagLoad(owner_header, header_minor_survivor, .monotonic)) continue;
                    if (owner_header.magic != header_magic) continue;
                    if (isLeafKind(owner_header.kind)) continue;
                    Binding.relocateCell(self.ctx, payloadOf(owner_header), owner_header.kind, &visitor);
                }
                for (self.minor_retired_owners.items) |retired_header| {
                    if (retired_header.magic != header_magic) continue;
                    if (isLeafKind(retired_header.kind)) continue;
                    Binding.relocateCell(self.ctx, payloadOf(retired_header), retired_header.kind, &visitor);
                }
            } else if (selection == .binding and records.items.len == self.live_cells) {
                // Every live cell moved (zero pinned cells): iterate `records`
                // linearly with prefetching, avoiding linked-list chasing and
                // per-cell `visitor.resolve()` lookups.
                for (records.items, 0..) |record, i| {
                    if (i + 2 < records.items.len)
                        @prefetch(records.items[i + 2].new_payload, .{ .rw = .read, .locality = 1 });
                    if (isLeafKind(record.kind)) continue;
                    Binding.relocateCell(self.ctx, record.new_payload, record.kind, &visitor);
                }
            } else {
                // Pinned cells can still point at moved cells, so rewrite the
                // complete live graph. Moved cells are visited at their copied
                // destination; pinned cells remain at their original address.
                var rewrite_cells = self.cellIterator();
                while (rewrite_cells.next()) |old_header| {
                    if (isLeafKind(old_header.kind)) continue;
                    const current_payload = visitor.resolve(payloadOf(old_header));
                    Binding.relocateCell(self.ctx, current_payload, old_header.kind, &visitor);
                }
            }
            if (selection == .minor_survivor) self.rewriteRememberedAfterRelocation(&visitor);

            // Repair the intrusive list(s) before freeing any old header.
            if (all_moved_intrusive) {
                self.all = headerOf(records.items[0].new_payload);
            } else if (selection == .minor_survivor) {
                repairHeaderList(&self.all, &visitor, true);
            } else {
                repairHeaderList(&self.all, &visitor, false);
            }
            repairHeaderList(&self.young_all, &visitor, false);

            if (selection == .minor_survivor and self.minor_survivors_complete) {
                // Clear survivor flags on pinned (unmoved) minor survivors
                // before commit frees moved old headers, so `minor_survivors`
                // never retains dangling pointers into freed storage.
                for (self.minor_survivors.items) |header| {
                    if (!visitor.moved(payloadOf(header)))
                        headerFlagClearPlain(header, header_minor_survivor);
                }
                self.minor_survivors.clearRetainingCapacity();
            }

            var commit_cache: if (@hasDecl(Binding, "commitRelocationBatch")) CommitBatchCache else void =
                if (@hasDecl(Binding, "commitRelocationBatch")) .{} else {};
            for (records.items, 0..) |record, i| {
                if (i + 2 < records.items.len) {
                    @prefetch(headerOf(records.items[i + 2].old_payload), .{ .rw = .write, .locality = 0 });
                }
                const old_header = headerOf(record.old_payload);
                const new_header = headerOf(record.new_payload);
                const total = header_stride + @as(usize, record.size);
                self.unindexPayloadLocked(old_header);
                self.indexPayloadLocked(new_header);
                if (selection == .minor_survivor)
                    headerFlagClearPlain(new_header, header_minor_survivor);
                // The old liveness witness disappears only after roots, edges,
                // and the generic list/index all point at the destination.
                old_header.magic = 0;
                if (@hasDecl(Binding, "commitRelocationBatch")) {
                    commit_cache.push(self.ctx, total, old_header, new_header);
                } else {
                    self.commitRelocationCell(old_header, new_header, total);
                }
            }
            if (@hasDecl(Binding, "commitRelocationBatch"))
                commit_cache.flushAll(self.ctx);
            if (comptime relocation_verify_hooks == 2) {
                // Old headers have now been freed; use the hash-backed visitor
                // so verification never dereferences reclaimed storage.
                const verify_visitor = RelocationVisitorType{
                    .records = records.items,
                    .forwarding = &verify_forwarding,
                    .min_old = min_old,
                    .max_old = max_old,
                };
                Binding.verifyRelocationRoots(self.ctx, &verify_visitor);
                var verify_cells = self.cellIterator();
                while (verify_cells.next()) |header| {
                    if (isLeafKind(header.kind)) continue;
                    Binding.verifyRelocationCell(self.ctx, payloadOf(header), header.kind, &verify_visitor);
                }
            }
            self.lockWeak();
            self.weak_slots.clearRetainingCapacity();
            self.weak_atomic_slots.clearRetainingCapacity();
            self.unlockWeak();
            self.addr_index_built.store(false, .release);
            return .{
                .status = .compacted,
                .moved_cells = records.items.len,
                .moved_bytes = moved_bytes,
            };
        }

        fn rewriteRememberedAfterRelocation(self: *Self, visitor: anytype) void {
            self.lockRemember();
            defer self.unlockRemember();

            for (self.remembered_owners.items) |*header| {
                const m = header.*.magic;
                if (m != header_magic and m != relocation_mod.forwarded_magic) continue;
                header.* = headerOf(visitor.resolve(payloadOf(header.*)));
            }

            var retained_targets: usize = 0;
            for (self.remembered_targets.items) |header| {
                const m = header.magic;
                if (m != header_magic and m != relocation_mod.forwarded_magic) continue;
                const current = headerOf(visitor.resolve(payloadOf(header)));
                if (headerFlagLoad(current, header_young, .monotonic)) {
                    self.remembered_targets.items[retained_targets] = current;
                    retained_targets += 1;
                } else {
                    headerFlagStore(current, header_remembered_target, false, .release);
                }
            }
            self.remembered_targets.items.len = retained_targets;
        }

        pub fn collectYoung(self: *Self) void {
            _ = self.collectYoungInternal(false);
        }

        /// Run the same exact minor trace/weak/sweep contract, then relocate
        /// every survivor (including cells promoted by this cycle). Destination
        /// reservation completes before roots or graph bytes change.
        pub fn collectYoungAndCompact(self: *Self) CompactionResult {
            if (!self.moving_nursery_enabled) return .{ .status = .unsupported };
            return self.collectYoungInternal(true);
        }

        /// Run a stop-the-world nursery cycle. Old roots are not recursively
        /// rescanned; dirty old containers and conservative child-only barrier
        /// targets supply the old-to-young frontier. Live young cells advance
        /// one age and are tenured only when they reach `tenuring_age`.
        fn collectYoungInternal(self: *Self, moving: bool) CompactionResult {
            std.debug.assert(!self.marking.load(.acquire));
            std.debug.assert(!self.concurrent.load(.acquire));
            self.finishSweeping();
            if (!self.isNurseryEnabled()) return .{ .status = .unsupported };
            if (self.nursery_force_full.load(.acquire)) {
                self.collect();
                return .{ .status = if (self.markWorkPublicationFailed()) .out_of_memory else .unsupported };
            }
            {
                if (self.parallel) self.lockAlloc();
                defer if (self.parallel) self.unlockAlloc();
                if (self.young_bytes +| self.publicationTotals().young_bytes == 0)
                    return .{ .status = .no_candidates };
            }
            self.moving_minor_cycle = moving;
            defer self.moving_minor_cycle = false;
            self.minor_had_remembered_targets = false;
            self.minor_retired_owners.clearRetainingCapacity();
            self.minor_survivors_complete = true;
            self.beginMarkAttempt();
            self.last_minor_moved_cells = 0;
            self.last_minor_moved_bytes = 0;

            self.publishCollectionPhase(.minor_prepare_begin);
            if (self.parallel) self.lockAlloc();
            _ = self.closeAndFoldPublicationShards();
            self.collection_kind = .minor;
            self.minor_trace_epoch = next_minor_trace_epoch.fetchAdd(1, .monotonic);
            const owned_enumeration = self.bindingEnumeratesOwnedCells();
            var old_head: ?*Header = null;
            if (owned_enumeration) {
                if (!self.young_marks_clear) {
                    var young = self.young_all;
                    while (young) |h| : (young = h.next) {
                        if (h.next) |nxt| @prefetch(nxt, .{ .rw = .read, .locality = 0 });
                        headerFlagClearPlain(h, header_marked);
                    }
                }
            } else if (!self.young_marks_clear or
                (@hasDecl(Binding, "traceOldOnMinor") and self.old_on_minor_scan_pending))
            {
                // The traceOldOnMinor search below starts from the first old cell.
                old_head = self.all;
                while (old_head) |h| {
                    if ((h.flags & header_young) == 0) break;
                    if (h.next) |nxt| @prefetch(nxt, .{ .rw = .read, .locality = 0 });
                    if (!self.young_marks_clear) headerFlagClearPlain(h, header_marked);
                    old_head = h.next;
                }
            }
            if (debug_build) self.assertYoungMarksClear();
            self.young_marks_clear = false;
            self.marked_count = 0;
            self.mark_stack.clearRetainingCapacity();
            self.weak_containers.clearRetainingCapacity();
            self.mark_stack.ensureTotalCapacity(self.aux, self.young_cells) catch {
                if (!self.mark_overflow_recovery) self.noteMarkWorkFailure();
            };
            self.lockWeak();
            self.weak_slots.clearRetainingCapacity();
            self.weak_atomic_slots.clearRetainingCapacity();
            self.unlockWeak();
            self.addr_index_built.store(false, .release);
            self.marking.store(true, .release);
            if (self.parallel) self.unlockAlloc();

            self.publishCollectionPhase(.minor_trace_begin);
            var v = VisitorFor(.minor){ .heap = self };
            Binding.traceRoots(self.ctx, &v);
            // Bindings may identify mutable side-cell kinds whose post-creation
            // stores are not fully owner-barriered. Those old cells must be
            // remembered owners on every minor cycle. Promotion cards each one
            // and pruning never retires one, so the whole old generation is
            // searched only after an event sets `old_on_minor_scan_pending`
            // (the set was emptied, or cells became old without promotion).
            if (@hasDecl(Binding, "traceOldOnMinor") and self.old_on_minor_scan_pending) {
                self.old_on_minor_scan_pending = false;
                if (owned_enumeration) {
                    var old_it = self.cellIterator();
                    while (old_it.next()) |h| {
                        if (!headerFlagLoad(h, header_young, .monotonic) and Binding.traceOldOnMinor(h.kind))
                            self.rememberOwner(h);
                    }
                } else {
                    var old_it = old_head;
                    while (old_it) |h| : (old_it = h.next) {
                        if (Binding.traceOldOnMinor(h.kind)) self.rememberOwner(h);
                    }
                }
            }
            // Minor collection is stop-the-world; iterate remembered sets
            // without holding the non-reentrant `remember_lock` across
            // `Binding.trace` callbacks.
            for (self.remembered_owners.items) |h| {
                if (h.magic == header_magic and !headerFlagLoad(h, header_young, .monotonic)) {
                    self.noteWeakContainer(h);
                    traceMinorCell(&v, h);
                }
            }
            self.minor_had_remembered_targets = self.remembered_targets.items.len != 0;
            for (self.remembered_targets.items) |h| v.mark(payloadOf(h));
            while (self.mark_stack.pop()) |h| {
                if (self.mark_stack.items.len != 0)
                    @prefetch(self.mark_stack.items[self.mark_stack.items.len - 1], .{ .rw = .read, .locality = 1 });
                self.noteWeakContainer(h);
                traceMinorCell(&v, h);
            }
            if (self.mark_overflow.load(.acquire)) self.drainMarkOverflow(&v, true);
            if (self.markWorkPublicationFailed()) {
                self.abortMarkAttempt();
                return .{ .status = .out_of_memory };
            }
            self.retainRememberedForMinorSweep();
            self.marking.store(false, .release);
            self.publishCollectionPhase(.minor_sweep_begin);
            if (!self.sweepPhase(&v)) {
                self.abortMarkAttempt();
                return .{ .status = .out_of_memory };
            }
            const relocation = if (moving)
                self.compactSelectedCells(.minor_survivor)
            else
                CompactionResult{ .status = .unsupported };
            if (moving) {
                self.clearMinorSurvivorFlags();
                switch (relocation.status) {
                    .compacted => {
                        self.moving_minor_collections += 1;
                        self.last_minor_moved_cells = relocation.moved_cells;
                        self.last_minor_moved_bytes = relocation.moved_bytes;
                        self.total_minor_moved_cells +|= relocation.moved_cells;
                        self.total_minor_moved_bytes +|= relocation.moved_bytes;
                    },
                    .no_candidates => self.moving_minor_collections += 1,
                    .unsupported, .out_of_memory => self.minor_move_failures += 1,
                }
            }
            self.publishCollectionPhase(.minor_sweep_end);
            self.collection_kind = .full;
            self.reopenShardedPublication();
            self.runAfterSweep();
            self.publishCollectionPhase(.minor_post_sweep_end);
            return relocation;
        }

        /// Trace one cell during a minor cycle and record whether it refers to
        /// a cell that stays young, which decides whether it keeps a card.
        inline fn traceMinorCell(v: anytype, h: *Header) void {
            v.young_edge = false;
            Binding.trace(payloadOf(h), h.kind, v);
            if (v.young_edge) headerFlagSetPlain(h, header_young_edge);
        }

        inline fn traceOldOnMinorKind(kind: Kind) bool {
            if (@hasDecl(Binding, "traceOldOnMinor")) return Binding.traceOldOnMinor(kind);
            return false;
        }

        inline fn isLeafKind(kind: Kind) bool {
            if (comptime @hasDecl(Binding, "isLeafKind")) return Binding.isLeafKind(kind);
            return false;
        }

        inline fn bindingNeedsFinalize(kind: Kind) bool {
            if (comptime @hasDecl(Binding, "needsFinalize")) return Binding.needsFinalize(kind);
            return true;
        }

        /// Drop every remembered owner that this minor cycle proved holds no
        /// strong or weak reference to a cell that stays young. Its next young
        /// referent arrives through an owner barrier, which re-cards it. Kinds
        /// the binding cannot barrier stay carded unconditionally. Runs after
        /// the weak passes (which also observe young referents) and before the
        /// sweep cards this cycle's promotions.
        fn pruneRememberedOwnersAfterMinorTrace(self: *Self) void {
            self.lockRemember();
            defer self.unlockRemember();
            var kept: usize = 0;
            for (self.remembered_owners.items) |h| {
                if (h.magic != header_magic) continue;
                const observed = (h.flags & header_young_edge) != 0;
                if (observed or traceOldOnMinorKind(h.kind) or (h.flags & header_young) != 0) {
                    if (observed) headerFlagClearPlain(h, header_young_edge);
                    self.remembered_owners.items[kept] = h;
                    kept += 1;
                } else {
                    headerFlagClearPlain(h, header_remembered_owner);
                    // During a moving minor cycle, this old owner may still
                    // point at a young child being promoted AND relocated this
                    // cycle — record it so the O(young+remembered) rewrite pass
                    // updates its pointers before retirement completes.
                    if (self.moving_minor_cycle and self.minor_survivors_complete) {
                        self.minor_retired_owners.append(self.aux, h) catch {
                            self.minor_survivors_complete = false;
                        };
                    }
                }
            }
            self.remembered_owners.items.len = kept;
        }

        /// Debug check of the `young_marks_clear` invariant, over the young
        /// prefix (`young_all` for owned-enumeration bindings, `all` prefix otherwise).
        fn assertYoungMarksClear(self: *Self) void {
            const owned_enumeration = self.bindingEnumeratesOwnedCells();
            var cursor = if (owned_enumeration) self.young_all else self.all;
            while (cursor) |h| : (cursor = h.next) {
                if (!headerFlagLoad(h, header_young, .monotonic)) break;
                std.debug.assert(!headerFlagLoad(h, header_marked, .monotonic));
            }
        }

        fn assertAllMarksClear(self: *Self) void {
            var it = self.cellIterator();
            while (it.next()) |h| {
                std.debug.assert(!headerFlagLoad(h, header_marked, .monotonic));
            }
        }

        fn clearMinorSurvivorFlags(self: *Self) void {
            if (self.minor_survivors_complete) {
                for (self.minor_survivors.items) |header| {
                    if (header.magic == header_magic)
                        headerFlagClearPlain(header, header_minor_survivor);
                }
            } else {
                var cells = self.cellIterator();
                while (cells.next()) |header|
                    headerFlagClearPlain(header, header_minor_survivor);
            }
            self.minor_survivors.clearRetainingCapacity();
            self.minor_retired_owners.clearRetainingCapacity();
            self.minor_survivors_complete = true;
            self.trimEmptyScratchList(*Header, &self.minor_survivors);
            self.trimEmptyScratchList(*Header, &self.minor_retired_owners);
        }

        // ---- Concurrent marking (M3) -------------------------------------
        //
        // The marker runs on its own thread while mutators keep executing. The
        // mutator publishes greyed cells (insertion barrier + born-grey allocs)
        // into `barrier_buf`; the marker drains its private `mark_stack` and
        // folds in `barrier_buf` each round. White→grey claims are atomic
        // (`claimMark`), so no cell is double-pushed. Roots are traced at
        // `beginConcurrentMark` while the world is stopped, and re-scanned at
        // `finishConcurrentMark` (also stopped) to catch cells the mutator moved
        // onto a root mid-mark. This is the "make the collector concurrent" step
        // of M3 (docs/threads/P7-gc-design.md); dropping the GIL is the rest.

        /// Begin a concurrent mark. Call with the world stopped (no mutator
        /// running): whitens all cells and greys the roots into `mark_stack`,
        /// then flips `concurrent` on so mutators route through `barrier_buf`.
        pub fn beginConcurrentMark(self: *Self) void {
            self.startMarkingInternal(); // whiten + trace roots into mark_stack
            self.reserveConcurrentWeakScratch();
            self.barrier_buf.clearRetainingCapacity();
            // Every pre-existing cell can win the white->grey claim at most
            // once. Reserve that exact upper bound before mutators resume so
            // the write barrier only publishes into owned storage.
            self.barrier_buf.ensureTotalCapacity(self.aux, self.live_cells) catch self.noteMarkWorkFailure();
            self.born_concurrent.clearRetainingCapacity();
            self.deferred_trace.clearRetainingCapacity();
            self.concurrent.store(true, .release);
        }

        /// Begin a concurrent mark for the *parallel* (multi-mutator, GIL-free)
        /// model: peer mutators keep allocating and mutating on other threads
        /// while this runs. Unlike `beginConcurrentMark`, the world is NOT
        /// stopped, so:
        ///   - The whiten pass + state reset run under `alloc_lock`, the same
        ///     leaf lock `create` takes, so the O(n) `all`-list walk and the
        ///     born-grey mark-bit set can't race a peer's prepend. `alloc_lock`
        ///     is a leaf (never held across a safepoint or a per-structure
        ///     lock), so guarding the walk with it cannot deadlock a mutator
        ///     that is parked or spinning for an object lock. The whiten *stores*
        ///     to `marked` are atomic because `alloc_lock` does NOT serialize the
        ///     barrier path: a peer still finishing a store from the *previous*
        ///     cycle (it read `marking` true before the prior finish cleared it)
        ///     reaches `claimMark`, whose CAS atomically touches `marked` without
        ///     `alloc_lock`. That CAS is always a benign no-op here — its target
        ///     was reachable-and-marked last cycle, so the strong CAS fails and
        ///     `writeBarrier` returns before mutating any list (a successful CAS
        ///     would mean a swept-garbage target, which the terminal root
        ///     handshake already rules out). Atomic-vs-atomic is race-free; the
        ///     new cycle's happens-before is the `marking`=true release below.
        ///   - `marking`+`concurrent` are published *while still holding*
        ///     `alloc_lock`, so no cell can be prepended between "whitened" and
        ///     "barrier armed": a `create` that wins the lock after us already
        ///     sees `marking` true and is born grey.
        ///   - After arming the barrier, `Binding.traceRoots` greys the
        ///     embedder's roots. The embedder is responsible for making that
        ///     trace touch only roots that are *safe* to read while peers run
        ///     (its global/realm state, parked-peer stacks, the collector's own
        ///     stack) and for layering each *running* peer's own roots in via a
        ///     safepoint handshake (`src/root_handshake.zig`) — a running peer's
        ///     live VM/native stack can't be read by another thread. Peers'
        ///     concurrent stores shade through `barrier_buf` and their
        ///     allocations are born grey, so nothing reachable is missed.
        /// Requires `parallel`.
        pub fn beginConcurrentMarkParallel(self: *Self) void {
            std.debug.assert(self.parallel);
            self.finishSweeping();
            self.beginMarkAttempt();
            self.publishCollectionPhase(.full_prepare_begin);
            self.collection_kind = .full;
            self.lockAlloc();
            _ = self.closeAndFoldPublicationShards();
            var it = self.cellIterator();
            // Atomic store: a lagging peer's `claimMark` CAS (barrier path, no
            // `alloc_lock`) can touch the same `marked` byte concurrently. See
            // the whiten note in the doc comment above.
            while (it.next()) |h| {
                if (!it.use_owned) {
                    if (h.next) |nxt| @prefetch(nxt, .{ .rw = .read, .locality = 0 });
                }
                headerFlagStore(h, header_marked, false, .monotonic);
            }
            self.noteAllMarksClear(false);
            self.marked_count = 0;
            self.mark_stack.clearRetainingCapacity();
            self.weak_containers.clearRetainingCapacity();
            // Pre-reserve the mark stack to the live-cell count so the
            // concurrent/parallel marker never reallocates from `aux` mid-mark.
            self.mark_stack.ensureTotalCapacity(self.aux, self.live_cells) catch self.noteMarkWorkFailure();
            self.lockWeak();
            self.weak_slots.clearRetainingCapacity();
            self.weak_atomic_slots.clearRetainingCapacity();
            self.unlockWeak();
            self.reserveConcurrentWeakScratch();
            self.barrier_buf.clearRetainingCapacity();
            self.barrier_buf.ensureTotalCapacity(self.aux, self.live_cells) catch self.noteMarkWorkFailure();
            self.born_concurrent.clearRetainingCapacity();
            self.deferred_trace.clearRetainingCapacity();
            self.addr_index_built.store(false, .release);
            self.marking.store(true, .release);
            self.concurrent.store(true, .release);
            self.unlockAlloc();
            // Grey the embedder's roots into `mark_stack` (only the collector
            // pushes there; peers route through `barrier_buf`). Mark claims are
            // atomic now that `concurrent` is set, so this is safe to run while
            // peers allocate.
            self.publishCollectionPhase(.full_trace_begin);
            var v = VisitorFor(.full_concurrent){ .heap = self };
            Binding.traceRoots(self.ctx, &v);
        }

        /// One marker-thread round: trace everything currently grey, then fold
        /// in whatever the mutator handed off. Returns true when both the local
        /// stack and the hand-off buffer were empty this round (a quiescent
        /// point — not final until the world is stopped for `finishConcurrentMark`).
        pub fn concurrentMarkRound(self: *Self) bool {
            if (self.markWorkPublicationFailed()) return true;
            var v = VisitorFor(.full_concurrent){ .heap = self };
            while (self.mark_stack.pop()) |h| {
                if (self.mark_stack.items.len != 0)
                    @prefetch(self.mark_stack.items[self.mark_stack.items.len - 1], .{ .rw = .read, .locality = 1 });
                self.noteWeakContainer(h);
                Binding.trace(payloadOf(h), h.kind, &v);
            }
            self.lockBarrier();
            const handed = self.barrier_buf.items.len;
            if (handed > 0) {
                // `mark_stack` was just drained to empty. Swapping backing
                // buffers hands off in O(1) with zero copy or allocation under
                // `barrier_lock` while preserving pre-reserved capacity.
                std.debug.assert(self.mark_stack.items.len == 0);
                std.mem.swap(std.ArrayListUnmanaged(*Header), &self.mark_stack, &self.barrier_buf);
            }
            self.unlockBarrier();
            return handed == 0 and self.mark_stack.items.len == 0;
        }

        /// Finish a concurrent mark (call with the world stopped): fold in any
        /// remaining hand-off, re-scan roots, drain, run the ephemeron/weak pass,
        /// and sweep. After this `concurrent`/`marking` are off.
        pub fn finishConcurrentMark(self: *Self) void {
            std.debug.assert(self.marking.load(.acquire) and self.concurrent.load(.acquire));
            self.concurrent.store(false, .release); // world is stopped; claims need not be atomic now
            if (self.markWorkPublicationFailed()) {
                self.abortMarkAttempt();
                return;
            }
            var v = VisitorFor(.full_stw){ .heap = self };
            if (self.appendMarkSlice(self.barrier_buf.items)) self.barrier_buf.clearRetainingCapacity();
            // Fold in cells born during the cycle: now world-stopped, their
            // payloads are complete, so tracing them is safe. They are already
            // marked; tracing discovers and marks their children.
            if (self.appendMarkSlice(self.born_concurrent.items)) self.born_concurrent.clearRetainingCapacity();
            // Cells whose tracing was deferred (mutable storage unsafe to read
            // mid-mark) are traced now — world stopped, storage stable. They are
            // already marked; trace discovers their (possibly white) children.
            for (self.deferred_trace.items) |h| {
                self.noteWeakContainer(h);
                Binding.trace(payloadOf(h), h.kind, &v);
            }
            self.deferred_trace.clearRetainingCapacity();
            Binding.traceRoots(self.ctx, &v); // catch cells moved onto a root mid-mark
            while (self.mark_stack.pop()) |h| {
                if (self.mark_stack.items.len != 0)
                    @prefetch(self.mark_stack.items[self.mark_stack.items.len - 1], .{ .rw = .read, .locality = 1 });
                self.noteWeakContainer(h);
                Binding.trace(payloadOf(h), h.kind, &v);
            }
            if (self.markWorkPublicationFailed()) {
                self.abortMarkAttempt();
                return;
            }
            self.marking.store(false, .release);
            self.publishCollectionPhase(.full_sweep_begin);
            if (!self.sweepPhase(&v)) {
                self.abortMarkAttempt();
                return;
            }
            self.publishCollectionPhase(.full_sweep_end);
            self.reopenShardedPublication();
            self.runAfterSweep();
            self.publishCollectionPhase(.full_post_sweep_end);
        }

        /// Pending mutator-allocated cells not yet folded into the mark (M3
        /// parallel). The driver watches this for *stability* across two
        /// all-published handshake rounds: a stable count means no peer is
        /// mid-allocation, so every born cell's payload is fully initialized and
        /// safe to fold at `finishConcurrentMarkParallel`.
        pub fn bornPendingLen(self: *Self) usize {
            self.lockAlloc();
            defer self.unlockAlloc();
            return self.born_concurrent.items.len;
        }

        /// Cells whose tracing the marker deferred to finish (generators /
        /// iterator helpers whose mutable `exec`/`inner` can't be read while the
        /// owning mutator runs). The parallel driver refuses to finish (aborts)
        /// while this is non-empty, because a *running* peer's deferred cell
        /// can't be traced soundly — only a world-stopped or quiescent finish can.
        pub fn deferredPendingLen(self: *Self) usize {
            return self.deferred_trace.items.len;
        }

        /// Finish a concurrent mark in the PARALLEL model — peers keep running,
        /// no stop-the-world. The caller (the engine's mid-script driver) must
        /// have confirmed via the root handshake that **every peer published the
        /// current generation**, that `born_concurrent` is **stable** (no peer
        /// mid-allocation, so every born payload is initialized), and that
        /// `deferred_trace` is **empty**. Given that, marking has reached closure
        /// over all live roots, and any store a peer makes from here can only
        /// shade a cell reachable from its already-published (and traced) roots —
        /// i.e. an already-marked cell — so it is sound to drain and sweep
        /// without freezing the world. Claims stay atomic until the final
        /// `marking=false`; the sweep runs under `alloc_lock` (`sweepPhase`).
        /// Returns true if it swept, false if it had to bail (a peer allocated
        /// during the finish, so newly-born cells would be untraced and their
        /// un-barriered creation-time references could be missed); on false the
        /// caller aborts (`abortConcurrentMarkParallel`), freeing nothing.
        pub fn finishConcurrentMarkParallel(self: *Self) bool {
            std.debug.assert(self.parallel and self.marking.load(.acquire) and self.concurrent.load(.acquire));
            var v = VisitorFor(.full_concurrent){ .heap = self };
            if (self.markWorkPublicationFailed()) return false;
            self.lockAlloc();
            if (self.appendMarkSlice(self.born_concurrent.items)) self.born_concurrent.clearRetainingCapacity();
            if (self.appendMarkSlice(self.deferred_trace.items)) self.deferred_trace.clearRetainingCapacity();
            self.unlockAlloc();
            if (self.markWorkPublicationFailed()) return false;
            // Re-scan the collector-safe roots (the driver leaves `traceRoots` in
            // parallel mode: realm roots locked + the collector's own interpreter;
            // running peers self-published), then drain to closure, folding any
            // late barrier hand-offs. Post-closure hand-offs are necessarily
            // already-marked (see the doc comment), so the loop terminates.
            Binding.traceRoots(self.ctx, &v);
            var passes: usize = 0;
            var drained = false;
            while (passes < 64) : (passes += 1) {
                while (self.mark_stack.pop()) |h| {
                    if (self.mark_stack.items.len != 0)
                        @prefetch(self.mark_stack.items[self.mark_stack.items.len - 1], .{ .rw = .read, .locality = 1 });
                    self.noteWeakContainer(h);
                    Binding.trace(payloadOf(h), h.kind, &v);
                }
                self.lockBarrier();
                const handed = self.barrier_buf.items.len;
                if (handed > 0) {
                    std.debug.assert(self.mark_stack.items.len == 0);
                    std.mem.swap(std.ArrayListUnmanaged(*Header), &self.mark_stack, &self.barrier_buf);
                }
                self.unlockBarrier();
                if (self.markWorkPublicationFailed()) return false;
                if (handed == 0 and self.mark_stack.items.len == 0) {
                    drained = true;
                    break;
                }
            }
            if (!drained or self.mark_stack.items.len != 0 or self.markWorkPublicationFailed()) return false;
            // Sweep ONLY if no peer allocated during the trace/drain above — i.e.
            // `born_concurrent` is still empty. A non-empty list means new cells
            // were born whose creation-time references we didn't trace and whose
            // (possibly white) targets could be swept; rather than risk that, bail
            // and let the caller abort (freeing nothing is always sound). Hold
            // `alloc_lock` across the check AND the sweep so no cell can be born
            // between them. The sweep takes no other lock that a peer holds while
            // waiting on `alloc_lock`, so this can't deadlock.
            self.lockAlloc();
            if (self.born_concurrent.items.len != 0) {
                self.unlockAlloc();
                return false;
            }
            // Closure reached, no new allocation. Disarm the barrier, then
            // confirm no lagging peer appended an untraced grey cell into
            // `barrier_buf` between the last drain and disarm.
            self.marking.store(false, .release);
            self.concurrent.store(false, .release);
            self.lockBarrier();
            const late_barrier = self.barrier_buf.items.len != 0;
            self.unlockBarrier();
            if (late_barrier) {
                self.unlockAlloc();
                return false;
            }
            self.publishCollectionPhase(.full_sweep_begin);
            if (!self.sweepPhaseLocked(&v)) { // alloc_lock already held
                self.unlockAlloc();
                return false;
            }
            self.publishCollectionPhase(.full_sweep_end);
            self.reopenShardedPublication();
            self.unlockAlloc();
            self.runAfterSweep();
            self.publishCollectionPhase(.full_post_sweep_end);
            return true;
        }

        /// Whether live bytes have crossed the collection threshold, read under
        /// `alloc_lock` in `parallel` mode so a mid-script collector's safepoint
        /// check doesn't race a peer's `create` updating `bytes_live`.
        pub fn shouldCollect(self: *Self) bool {
            if (self.parallel) self.lockAlloc();
            defer if (self.parallel) self.unlockAlloc();
            const pending = self.publicationTotals();
            return (self.bytes_live +| pending.live_bytes +| self.external_bytes.load(.acquire)) >= self.threshold_bytes;
        }

        /// Whether tenured bytes alone have crossed the full-heap threshold.
        /// Generational embedders use this at quiescent boundaries so a large
        /// young batch receives a minor collection before it can force a full
        /// trace. Mid-script collectors that cannot run minor GC should continue
        /// using `shouldCollect()` over total bytes.
        pub fn shouldCollectOld(self: *Self) bool {
            if (self.parallel) self.lockAlloc();
            defer if (self.parallel) self.unlockAlloc();
            const ext = self.external_bytes.load(.acquire);
            if (self.isNurseryEnabled()) {
                // Pending sharded bytes are all young, so they cancel out of
                // `old = live - young`; skip scanning publication shards.
                return ((self.bytes_live - self.young_bytes) +| ext) >= self.threshold_bytes;
            }
            const pending = self.publicationTotals();
            return (self.bytes_live +| pending.live_bytes +| ext) >= self.threshold_bytes;
        }

        /// Whether the nursery has reached its collection threshold, or a
        /// remembered-set allocation failure requires the next nursery request
        /// to fall back to a full collection.
        pub fn shouldCollectYoung(self: *Self) bool {
            if (!self.isNurseryEnabled()) return false;
            if (self.nursery_force_full.load(.acquire)) return true;
            if (self.parallel) self.lockAlloc();
            defer if (self.parallel) self.unlockAlloc();
            const pending = self.publicationTotals();
            return self.young_bytes +| pending.young_bytes >= self.nursery_threshold_bytes;
        }

        /// Abandon any mark attempt without weak clearing or sweep. Partial mark
        /// bits are disposable: the next attempt whitens the eligible graph.
        fn abortMarkAttempt(self: *Self) void {
            const aborted_kind = self.collection_kind;
            self.young_marks_clear = false;
            self.noteAllMarksClear(false);
            self.marking.store(false, .release);
            self.concurrent.store(false, .release);
            self.lockBarrier();
            self.barrier_buf.clearRetainingCapacity();
            self.unlockBarrier();
            self.lockAlloc();
            self.born_concurrent.clearRetainingCapacity();
            self.aborted_collections += 1;
            self.unlockAlloc();
            if (self.mark_overflow.swap(false, .acq_rel)) {
                var oit = self.cellIterator();
                while (oit.next()) |h| {
                    if (headerFlagLoad(h, header_overflow, .acquire))
                        headerFlagStore(h, header_overflow, false, .release);
                }
            }
            self.mark_stack.clearRetainingCapacity();
            self.clearWeakQueuedFlags();
            self.lockWeak();
            self.weak_slots.clearRetainingCapacity();
            self.weak_atomic_slots.clearRetainingCapacity();
            self.unlockWeak();
            self.deferred_trace.clearRetainingCapacity();
            self.addr_index_built.store(false, .release);
            self.collection_kind = .full;
            self.reopenShardedPublication();
            self.publishCollectionPhase(if (aborted_kind == .minor) .minor_abort else .full_abort);
        }

        /// Abort an in-progress parallel concurrent mark after the embedding's
        /// terminal handshake could not reach a stable finish. Frees no cells.
        pub fn abortConcurrentMarkParallel(self: *Self) void {
            self.abortMarkAttempt();
        }

        /// The ephemeron-fixpoint + weak-edge + sweep tail shared by the
        /// stop-the-world and incremental paths. `v` is a live Visitor over self.
        ///
        /// Under `parallel` the whole tail runs holding `alloc_lock`: the sweep
        /// free-loop unlinks from `all` and adjusts the live/bytes counters, and
        /// the ephemeron/weak walks read `all` + mark bits — all of which a peer
        /// mutator's `create` touches under the same lock. The collector reaches
        /// this only after the embedder's terminal root handshake, so peer
        /// mutators are at safepoints and not tracing the cells being read.
        /// Finalizers run here must not allocate from this heap (they would
        /// re-enter `lockAlloc` — a non-reentrant leaf spinlock); this engine's
        /// finalizers only release native side storage, never allocate cells.
        fn sweepPhase(self: *Self, v: anytype) bool {
            if (self.parallel) self.lockAlloc();
            defer if (self.parallel) self.unlockAlloc();
            return self.sweepPhaseLocked(v);
        }

        /// Let the embedder drain work queued by cell finalizers after the
        /// collector has completed sweep accounting and released alloc_lock.
        /// The hook is optional and is invoked exactly once per successful
        /// full, nursery, or concurrent sweep; aborted cycles do not invoke it.
        fn runAfterSweep(self: *Self) void {
            if (@hasDecl(Binding, "afterSweep")) Binding.afterSweep(self.ctx);
        }

        fn runWeakAndEphemeronPass(self: *Self, v: anytype) bool {
            const minor = self.collection_kind == .minor;
            const owned_enumeration = self.bindingEnumeratesOwnedCells();
            const young_list_head = if (owned_enumeration) self.young_all else self.all;
            const has_weak_work = self.bindingHasWeakWork();
            if (has_weak_work) {
                // 2b. Ephemerons (WeakMap-style edges): if a marked table has a
                // marked key, its value becomes strong. Iterate to a fixed point
                // so values can keep further keys alive through weak-map chains.
                if (@hasDecl(Binding, "traceEphemeron")) {
                    while (true) {
                        const before = self.marked_count;
                        if (comptime @hasDecl(Binding, "isWeakContainer")) {
                            var i: usize = 0;
                            while (i < self.weak_containers.items.len) : (i += 1) {
                                const h = self.weak_containers.items[i];
                                if (h.magic == header_magic) self.traceEphemeronOf(v, h);
                            }
                        } else if (minor) {
                            var young = young_list_head;
                            while (young) |h| : (young = h.next) {
                                if (!headerFlagLoad(h, header_young, .monotonic)) break;
                                if (headerFlagLoad(h, header_marked, .monotonic)) self.traceEphemeronOf(v, h);
                            }
                            var i: usize = 0;
                            while (i < self.remembered_owners.items.len) : (i += 1) {
                                const h = self.remembered_owners.items[i];
                                if (rememberedOwnerLive(h)) self.traceEphemeronOf(v, h);
                            }
                        } else {
                            var eit = self.cellIterator();
                            while (eit.next()) |h| {
                                if (self.shouldProcessMarkedCell(h)) self.traceEphemeronOf(v, h);
                            }
                        }
                        while (self.mark_stack.pop()) |h| {
                            self.noteWeakContainer(h);
                            if (minor) traceMinorCell(v, h) else Binding.trace(payloadOf(h), h.kind, v);
                        }
                        if (self.mark_overflow.load(.acquire)) {
                            if (minor) self.drainMarkOverflow(v, true) else self.drainMarkOverflow(v, false);
                        }
                        if (self.deferred_trace.items.len != 0) self.noteMarkWorkFailure();
                        if (self.marked_count == before) break;
                    }
                }

                // A white->grey claim without durable work ownership makes
                // the graph closure incomplete. Stop before clearing a weak
                // slot or freeing a cell; abort cleanup resets the attempt and
                // a later collection whitens and traces the full graph again.
                if (self.markWorkPublicationFailed()) return false;

                // 3. weak edges whose target died are cleared *before* the
                // sweep frees it, so no slot ever dangles.
                self.lockWeak();
                self.last_weak_slots_peak = @max(self.last_weak_slots_peak, self.weak_slots.items.len);
                self.last_weak_atomic_slots_peak = @max(self.last_weak_atomic_slots_peak, self.weak_atomic_slots.items.len);
                for (self.weak_slots.items) |slot| {
                    if (slot.*) |target| {
                        if (!self.isLive(target)) slot.* = null;
                    }
                }
                for (self.weak_atomic_slots.items) |slot| {
                    if (slot.load(.acquire)) |target| {
                        if (!self.isLive(target))
                            _ = slot.cmpxchgStrong(target, null, .acq_rel, .acquire);
                    }
                }
                self.unlockWeak();

                // External weak owners may need to publish host cleanup after
                // an atomic slot is cleared. Run that hook outside `weak_lock`:
                // host finalizers can release handles or otherwise re-enter the
                // embedder and must never execute under collector scratch locks.
                if (@hasDecl(Binding, "afterWeakRoots")) Binding.afterWeakRoots(self.ctx);

                if (@hasDecl(Binding, "afterWeak")) {
                    if (comptime @hasDecl(Binding, "isWeakContainer")) {
                        for (self.weak_containers.items) |h| {
                            if (h.magic == header_magic) self.afterWeakOf(h);
                        }
                    } else if (minor) {
                        var young = young_list_head;
                        while (young) |h| : (young = h.next) {
                            if (!headerFlagLoad(h, header_young, .monotonic)) break;
                            if (headerFlagLoad(h, header_marked, .monotonic)) self.afterWeakOf(h);
                        }
                        var i: usize = 0;
                        while (i < self.remembered_owners.items.len) : (i += 1) {
                            const h = self.remembered_owners.items[i];
                            if (rememberedOwnerLive(h)) self.afterWeakOf(h);
                        }
                    } else {
                        var wit = self.cellIterator();
                        while (wit.next()) |h| {
                            if (self.shouldProcessMarkedCell(h)) self.afterWeakOf(h);
                        }
                    }
                }
            }

            if (self.markWorkPublicationFailed()) return false;
            self.clearWeakQueuedFlags();
            // Full marking does not consume the generational frontier. Drop its
            // pre-mark snapshot only after closure is proven and immediately
            // before freeing anything: an aborted attempt preserves every old
            // card, while a successful full sweep may reclaim their headers.
            if (self.collection_kind == .full) self.clearRemembered();
            // Past the last abort point: retire cards this cycle proved clean.
            if (minor) self.pruneRememberedOwnersAfterMinorTrace();
            return true;
        }

        const SweepCounts = struct {
            young_bytes: usize = 0,
            reclaimed_young_bytes: usize = 0,
            reclaimed_cells: usize = 0,
            reclaimed_bytes: usize = 0,
            survived_cells: usize = 0,
            survived_bytes: usize = 0,
            retained_young_cells: usize = 0,
            retained_young_bytes: usize = 0,
            promoted_cells: usize = 0,
            promoted_bytes: usize = 0,
        };

        fn sweepLoopComptime(self: *Self, comptime minor: bool, comptime parallel_mode: bool, owned_enumeration: bool) SweepCounts {
            var counts = SweepCounts{};
            if (comptime !minor and !parallel_mode) {
                // Fast path: 100% of live cells survived and none are young —
                // skip all dead-cell, promotion, and size bookkeeping and clear
                // `header_marked` in a minimal tight loop.
                if (self.marked_count == self.live_cells and self.young_cells == 0) {
                    if (!owned_enumeration) {
                        var cur = self.all;
                        while (cur) |h| {
                            const next = h.next;
                            if (next) |n1| {
                                if (n1.next) |n2| @prefetch(n2, .{ .rw = .write, .locality = 0 });
                            }
                            if (debug_build) std.debug.assert((h.flags & header_marked) != 0);
                            h.flags &= ~header_marked;
                            cur = next;
                        }
                    } else {
                        var cells = self.cellIterator();
                        while (cells.next()) |h| {
                            if (debug_build) std.debug.assert((h.flags & header_marked) != 0);
                            h.flags &= ~header_marked;
                        }
                    }
                    return counts;
                }
            }

            var release_cache: if (@hasDecl(Binding, "freeCellStorageBatch")) ReleaseBatchCache else void =
                if (@hasDecl(Binding, "freeCellStorageBatch")) .{} else {};
            const walk_young_all = minor and owned_enumeration;
            var prev: ?*Header = null;
            var young_cursor: ?*Header = if (walk_young_all) self.young_all else null;
            var cells = if (walk_young_all) CellIterator{ .heap = self, .intrusive = null } else self.cellIterator();
            while (if (walk_young_all) blk: {
                const cur = young_cursor;
                if (cur) |c| young_cursor = c.next;
                break :blk cur;
            } else cells.next()) |h| {
                const next = h.next;
                if (!owned_enumeration or walk_young_all) {
                    if (next) |nxt| @prefetch(nxt, .{ .rw = .read, .locality = 0 });
                }
                const flags = if (comptime parallel_mode) @atomicLoad(u8, &h.flags, .monotonic) else h.flags;
                const young = (flags & header_young) != 0;
                if (comptime minor) {
                    if (!young) break;
                }
                if ((flags & header_marked) != 0) {
                    var unlink_from_young_all = false;
                    if (young) {
                        const total = header_stride + headerPayloadSize(h);
                        if (comptime minor) counts.young_bytes += total;
                        counts.survived_cells += 1;
                        counts.survived_bytes += total;
                        const young_edge = (flags & header_young_edge) != 0;
                        const next_age = h.age + 1;
                        const promote = !minor or next_age >= self.tenuring_age;
                        const set_survivor = minor and self.moving_minor_cycle;
                        if (set_survivor and self.minor_survivors_complete) {
                            self.minor_survivors.append(self.aux, h) catch {
                                self.minor_survivors_complete = false;
                            };
                        }
                        if (comptime !parallel_mode) {
                            var updated = flags & ~(header_young_edge | header_marked);
                            if (set_survivor) updated |= header_minor_survivor;
                            if (promote) updated &= ~header_young;
                            h.flags = updated;
                        } else {
                            var clear_mask: u8 = if (young_edge) header_young_edge else 0;
                            if (promote) clear_mask |= header_young else clear_mask |= header_marked;
                            if (clear_mask != 0) _ = @atomicRmw(u8, &h.flags, .And, ~clear_mask, .release);
                            if (set_survivor) _ = @atomicRmw(u8, &h.flags, .Or, header_minor_survivor, .release);
                        }
                        if (promote) {
                            h.age = tenured_age;
                            if (owned_enumeration) {
                                h.next = null;
                                unlink_from_young_all = true;
                            }
                            if (minor and !isLeafKind(h.kind) and (young_edge or traceOldOnMinorKind(h.kind)))
                                self.rememberOwner(h);
                            counts.promoted_cells += 1;
                            counts.promoted_bytes += total;
                        } else {
                            h.age = next_age;
                            counts.retained_young_cells += 1;
                            counts.retained_young_bytes += total;
                        }
                    } else if (comptime !parallel_mode) {
                        h.flags = flags & ~header_marked;
                    }
                    if (walk_young_all and unlink_from_young_all) {
                        if (prev) |p| p.next = next else self.young_all = next;
                    } else {
                        prev = h;
                    }
                } else {
                    const total = header_stride + headerPayloadSize(h);
                    if (comptime minor) counts.young_bytes += total;
                    // Stop owned classifiers from returning this slot before
                    // finalization clears side state or its header is reused.
                    const needs_fin = bindingNeedsFinalize(h.kind);
                    if (needs_fin or !binding_free_batch_unpublishes)
                        self.bindingUnpublishCellAllocation(h, total);
                    if (needs_fin) Binding.finalize(self.ctx, payloadOf(h), h.kind);
                    self.unindexPayloadLocked(h);
                    h.magic = 0;
                    if (walk_young_all) {
                        if (prev) |p| p.next = next else self.young_all = next;
                    } else if (!owned_enumeration) {
                        if (prev) |p| p.next = next else self.all = next;
                    }
                    counts.reclaimed_cells += 1;
                    counts.reclaimed_bytes += total;
                    if (young) counts.reclaimed_young_bytes += total;
                    if (@hasDecl(Binding, "freeCellStorageBatch")) {
                        release_cache.push(self.ctx, total, h);
                    } else {
                        const base: [*]align(16) u8 = @ptrCast(@alignCast(h));
                        self.backing.free(base[0..total]);
                    }
                }
            }
            if (@hasDecl(Binding, "freeCellStorageBatch"))
                release_cache.flushAll(self.ctx);
            return counts;
        }

        /// The sweep tail proper, assuming `alloc_lock` is already held under
        /// `parallel` (the parallel finish holds it across its born-empty check
        /// and the sweep so no cell is born in between).
        fn sweepPhaseLocked(self: *Self, v: anytype) bool {
            const minor = self.collection_kind == .minor;
            const owned_enumeration = self.bindingEnumeratesOwnedCells();
            if (!self.runWeakAndEphemeronPass(v)) return false;

            // 4. sweep the white cells.
            if (minor and self.moving_minor_cycle) {
                self.minor_survivors.clearRetainingCapacity();
                // Preserve any `minor_survivors_complete = false` set when
                // `minor_retired_owners` failed to grow during pruning.
            }
            const counts = if (minor)
                (if (self.parallel)
                    self.sweepLoopComptime(true, true, owned_enumeration)
                else
                    self.sweepLoopComptime(true, false, owned_enumeration))
            else
                (if (self.parallel)
                    self.sweepLoopComptime(false, true, owned_enumeration)
                else
                    self.sweepLoopComptime(false, false, owned_enumeration));

            // Binding calls inside the sweep can otherwise force these hot
            // heap fields to be reloaded and stored for every dead cell. The
            // list/header mutations remain immediate; publish their exact
            // aggregate accounting after every finalizer and backing release
            // has completed.
            std.debug.assert(self.live_cells >= counts.reclaimed_cells);
            std.debug.assert(self.bytes_live >= counts.reclaimed_bytes);
            self.live_cells -= counts.reclaimed_cells;
            self.bytes_live -= counts.reclaimed_bytes;
            self.total_reclaimed_cells +|= counts.reclaimed_cells;
            self.total_reclaimed_bytes +|= counts.reclaimed_bytes;
            if (self.live_cells == 0) self.payload_index_complete = true;
            // Every collection kind traverses the complete young prefix. A
            // minor retains sub-threshold survivors in that prefix; a full
            // explicitly tenures every survivor and resets the frontier.
            self.young_cells = if (minor) counts.retained_young_cells else 0;
            self.young_bytes = if (minor) counts.retained_young_bytes else 0;
            if (!minor and owned_enumeration) self.young_all = null;

            self.collections += 1;
            self.promoted_cells += counts.promoted_cells;
            self.promoted_bytes += counts.promoted_bytes;
            if (minor) {
                self.minor_collections += 1;
                self.last_minor_young_bytes = counts.young_bytes;
                self.last_minor_reclaimed_bytes = counts.reclaimed_young_bytes;
                self.last_minor_survived_cells = counts.survived_cells;
                self.last_minor_survived_bytes = counts.survived_bytes;
                self.last_minor_promoted_bytes = counts.promoted_bytes;
                self.total_minor_young_bytes +|= counts.young_bytes;
                self.total_minor_reclaimed_bytes +|= counts.reclaimed_young_bytes;
                self.total_minor_survived_bytes +|= counts.survived_bytes;
                self.total_minor_promoted_bytes +|= counts.promoted_bytes;
                self.nursery_threshold_bytes = self.nextNurseryThreshold(counts.young_bytes, counts.survived_bytes);
            } else {
                self.full_collections += 1;
                self.last_full_collection_bytes = self.bytes_live;
                self.threshold_bytes = self.nextFullThreshold(self.bytes_live +| self.external_bytes.load(.acquire));
            }
            if (!minor and (self.remembered_owners.items.len != 0 or self.remembered_targets.items.len != 0))
                self.clearRemembered();
            self.young_marks_clear = true;
            if (!minor) {
                self.noteAllMarksClear(!self.parallel);
            } else if (self.parallel) {
                self.noteAllMarksClear(false);
            }
            self.nursery_force_full.store(false, .release);
            if (self.auto_trim_scratch) self.trimCollectorScratch();
            return true;
        }

        inline fn rememberedOwnerLive(h: *Header) bool {
            return h.magic == header_magic and !headerFlagLoad(h, header_young, .monotonic);
        }

        fn traceEphemeronOf(self: *Self, v: anytype, h: *Header) void {
            if (self.collection_kind != .minor) {
                Binding.traceEphemeron(self.ctx, payloadOf(h), h.kind, v);
                return;
            }
            v.young_edge = false;
            Binding.traceEphemeron(self.ctx, payloadOf(h), h.kind, v);
            if (v.young_edge) headerFlagSetPlain(h, header_young_edge);
        }

        fn afterWeakOf(self: *Self, h: *Header) void {
            self.weak_probe_young = false;
            Binding.afterWeak(self.ctx, payloadOf(h), h.kind);
            if (self.collection_kind == .minor and self.weak_probe_young)
                headerFlagStore(h, header_young_edge, true, .monotonic);
        }

        fn shouldProcessMarkedCell(self: *Self, h: *Header) bool {
            if (self.collection_kind == .full) return headerFlagLoad(h, header_marked, .monotonic);
            if (headerFlagLoad(h, header_young, .monotonic)) return headerFlagLoad(h, header_marked, .monotonic);
            return headerFlagLoad(h, header_remembered_owner, .monotonic);
        }

        pub fn clearRemembered(self: *Self) void {
            self.lockRemember();
            for (self.remembered_owners.items) |h| headerFlagStore(h, header_remembered_owner, false, .release);
            for (self.remembered_targets.items) |h| headerFlagStore(h, header_remembered_target, false, .release);
            self.remembered_owners.clearRetainingCapacity();
            self.remembered_targets.clearRetainingCapacity();
            self.unlockRemember();
            // Unbarriered old kinds just lost their cards; find them again.
            self.old_on_minor_scan_pending = true;
        }

        /// Keep old-container cards across repeated minor collections. Without
        /// this, a multi-age child reachable only through an unchanged old edge
        /// would disappear on its second cycle. Conservative target-only cards
        /// retain only targets proven live in this cycle, so sweep never leaves
        /// a dangling header in the card list.
        fn retainRememberedForMinorSweep(self: *Self) void {
            self.lockRemember();
            defer self.unlockRemember();
            var retained: usize = 0;
            for (self.remembered_targets.items) |h| {
                const stays_young = h.magic == header_magic and
                    headerFlagLoad(h, header_young, .monotonic) and
                    headerFlagLoad(h, header_marked, .monotonic) and
                    h.age +| 1 < self.tenuring_age;
                if (stays_young) {
                    self.remembered_targets.items[retained] = h;
                    retained += 1;
                } else if (h.magic == header_magic) {
                    headerFlagStore(h, header_remembered_target, false, .release);
                }
            }
            self.remembered_targets.items.len = retained;
        }

        fn retainedScratchEntryLimit(self: *Self) usize {
            return @max(min_retained_scratch_entries, doubledBytes(self.live_cells));
        }

        fn trimEmptyScratchList(self: *Self, comptime T: type, list: *std.ArrayListUnmanaged(T)) void {
            if (list.items.len != 0) return;
            if (list.capacity <= self.retainedScratchEntryLimit()) return;
            list.clearAndFree(self.aux);
        }

        pub fn trimCollectorScratch(self: *Self) void {
            self.trimEmptyScratchList(*Header, &self.mark_stack);
            self.weak_containers.clearRetainingCapacity();
            self.trimEmptyScratchList(*Header, &self.weak_containers);
            self.addr_index.clearRetainingCapacity();
            self.addr_index_built.store(false, .release);
            self.trimEmptyScratchList(AddrEntry, &self.addr_index);
            if (self.payload_index.count() == 0 and
                self.payload_index.capacity() > self.retainedScratchEntryLimit())
            {
                self.payload_index.clearAndFree(self.backing);
            }
            const need_sync = self.syncAllocMetadata();
            if (need_sync) self.lockWeak();
            self.weak_slots.clearRetainingCapacity();
            self.weak_atomic_slots.clearRetainingCapacity();
            self.trimEmptyScratchList(*?*anyopaque, &self.weak_slots);
            self.trimEmptyScratchList(*std.atomic.Value(?*anyopaque), &self.weak_atomic_slots);
            if (need_sync) self.unlockWeak();
            if (need_sync) self.lockRemember();
            self.trimEmptyScratchList(*Header, &self.remembered_owners);
            self.trimEmptyScratchList(*Header, &self.remembered_targets);
            if (need_sync) self.unlockRemember();
            self.trimEmptyScratchList(*Header, &self.barrier_buf);
            self.trimEmptyScratchList(*Header, &self.born_concurrent);
            self.trimEmptyScratchList(*Header, &self.deferred_trace);
            self.trimEmptyScratchList(RelocationRecordType, &self.relocation_records);
            if (self.mark_pool) |pool| {
                self.trimEmptyScratchList(*Header, &pool.shared_stack);
                for (pool.workers[0..pool.worker_count]) |*entry| {
                    const w = &entry.worker;
                    self.trimEmptyScratchList(*Header, &w.local_stack);
                    self.trimEmptyScratchList(*?*anyopaque, &w.local_weak_slots);
                    self.trimEmptyScratchList(*std.atomic.Value(?*anyopaque), &w.local_weak_atomic_slots);
                    self.trimEmptyScratchList(*Header, &w.local_weak_containers);
                }
            }
        }

        fn deinitImpl(self: *Self, free_cell_storage: bool) void {
            self.destroyMarkPool();
            self.finishSweeping();
            _ = self.closeAndFoldPublicationShards();
            var release_cache: if (@hasDecl(Binding, "freeCellStorageBatch")) ReleaseBatchCache else void =
                if (@hasDecl(Binding, "freeCellStorageBatch")) .{} else {};
            var cells = self.cellIterator();
            while (cells.next()) |h| {
                const total = header_stride + headerPayloadSize(h);
                const needs_fin = bindingNeedsFinalize(h.kind);
                if (needs_fin or !free_cell_storage or !binding_free_batch_unpublishes)
                    self.bindingUnpublishCellAllocation(h, total);
                if (needs_fin) Binding.finalize(self.ctx, payloadOf(h), h.kind);
                h.magic = 0;
                if (free_cell_storage) {
                    if (@hasDecl(Binding, "freeCellStorageBatch")) {
                        release_cache.push(self.ctx, total, h);
                    } else {
                        const base: [*]align(16) u8 = @ptrCast(@alignCast(h));
                        self.backing.free(base[0..total]);
                    }
                }
            }
            if (free_cell_storage and @hasDecl(Binding, "freeCellStorageBatch"))
                release_cache.flushAll(self.ctx);
            self.all = null;
            self.young_all = null;
            self.addr_index_built.store(false, .release);
            self.young_marks_clear = true;
            self.noteAllMarksClear(true);
            self.payload_index.deinit(self.backing);
            self.payload_index = .empty;
            self.payload_index_complete = true;
            self.live_cells = 0;
            self.bytes_live = 0;
            self.external_bytes.store(0, .release);
            self.last_full_collection_bytes = 0;
            self.young_cells = 0;
            self.young_bytes = 0;
            self.mark_stack.deinit(self.aux);
            self.weak_slots.deinit(self.aux);
            self.weak_atomic_slots.deinit(self.aux);
            self.weak_containers.deinit(self.aux);
            self.minor_survivors.deinit(self.aux);
            self.minor_retired_owners.deinit(self.aux);
            self.relocation_records.deinit(self.aux);
            self.addr_index.deinit(self.aux);
            self.barrier_buf.deinit(self.aux);
            self.born_concurrent.deinit(self.aux);
            self.deferred_trace.deinit(self.aux);
            self.remembered_owners.deinit(self.aux);
            self.remembered_targets.deinit(self.aux);
        }

        /// Free every remaining cell (finalizing each) and the internal lists.
        /// The embedder calls this at context teardown — equivalent to the old
        /// arena `deinit`, but finalizers run.
        pub fn deinit(self: *Self) void {
            self.deinitImpl(true);
        }

        /// Finalize every remaining cell and release collector side buffers, but
        /// do not return individual cell allocations to `backing`. Use only when
        /// the embedder owns those allocations through a slab/arena that it will
        /// reclaim wholesale immediately afterward. Cell finalizers still run in
        /// full, so side storage and host resources are released normally.
        pub fn deinitRetainingCellStorage(self: *Self) void {
            self.deinitImpl(false);
        }
    };
}
