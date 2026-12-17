//! zig-gc — a precise, non-moving, tri-color mark-sweep garbage collector
//! generic over an embedder binding. See `heap.zig` and the design note in
//! zig-utils/zig-js `docs/threads/P7-gc-design.md`.

pub const Heap = @import("heap.zig").Heap;
pub const SlabPool = @import("slab_pool.zig").SlabPool;
pub const RootStack = @import("roots.zig").RootStack;
pub const RootNode = @import("roots.zig").RootNode;
pub const RootSliceNode = @import("roots.zig").RootSliceNode;
pub const RootHandle = @import("roots.zig").RootHandle;
pub const RootArray = @import("roots.zig").RootArray;
pub const GlobalRoots = @import("roots.zig").GlobalRoots;
pub const GlobalHandle = @import("roots.zig").GlobalHandle;
pub const PhaseTracker = @import("stats.zig").PhaseTracker;
pub const PhaseSummary = @import("stats.zig").PhaseSummary;
pub const monotonicNowNs = @import("stats.zig").monotonicNowNs;
pub const CollectionPhaseBoundary = @import("heap.zig").CollectionPhaseBoundary;
pub const InteriorOwnership = @import("heap.zig").InteriorOwnership;
pub const ForwardingEntry = @import("relocation.zig").ForwardingEntry;
pub const RelocationRecord = @import("heap.zig").RelocationRecord;
pub const RelocationState = @import("heap.zig").RelocationState;
pub const RelocationVisitor = @import("heap.zig").RelocationVisitor;
pub const StableCellId = @import("heap.zig").StableCellId;

test {
    _ = @import("heap.zig");
    _ = @import("slab_pool.zig");
    _ = @import("roots.zig");
    _ = @import("stats.zig");
    _ = @import("heap_test.zig");
}
