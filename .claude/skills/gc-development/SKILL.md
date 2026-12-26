---
name: gc-development
description: Develop and verify zig-gc — the pure-Zig, runtime-agnostic precise tri-color mark-sweep garbage collector (and optional failure-atomic compaction) embedded by zig-js. Use when editing src/heap.zig, src/relocation.zig, src/roots.zig, src/slab_pool.zig, src/sync.zig, running TSan (-Dtsan=true), testing without libc (-Dlink-libc=false), or benchmarking GC throughput.
---

# zig-gc development

`zig-gc` is a zero-dependency, precise, tri-color mark-sweep garbage collector
generic over an embedder binding (MMTk-style), powering `zig-js` (Phase 7
GIL-free parallelism; design rationale in `../zig-js/docs/threads/P7-gc-design.md`).
Minimum Zig version: `0.17.0-dev`.

## 1. Source map

- Public module: [`src/root.zig`](../../../src/root.zig) (exported as module `gc`)
- Core collector: [`src/heap.zig`](../../../src/heap.zig), [`src/roots.zig`](../../../src/roots.zig), [`src/slab_pool.zig`](../../../src/slab_pool.zig), [`src/sync.zig`](../../../src/sync.zig), [`src/stats.zig`](../../../src/stats.zig)
- Opt-in failure-atomic STW compaction: [`src/relocation.zig`](../../../src/relocation.zig)
- Tests & benchmarks: [`src/heap_test.zig`](../../../src/heap_test.zig), [`src/bench.zig`](../../../src/bench.zig)

## 2. Core invariants

1. **Precise, non-moving default:** Bindings must pay zero relocation metadata
   or read-barrier cost unless they opt into full rewrite coverage.
2. **Failure-atomic compaction & OOM recovery:** Compaction must reserve all
   destinations before moving/rewriting so an OOM mid-STW cleanly leaves the
   heap consistent without dangling pointers or leaked scratch buffers.
3. **Allocator-change & mark-state safety:** Reset/drop cached collection
   scratch whenever the backing allocator changes, and keep `all_marks_clear`
   safe under parallel marking/sweeping (`src/heap.zig`, `src/sync.zig`).
4. **Zero libc requirement:** Default builds must pass BOTH with and without
   libc (`-Dlink-libc=false`), plus `ReleaseSafe` and ThreadSanitizer (`-Dtsan=true`).

## 3. Verification matrix

```bash
zig build fmt                               # verify Zig formatting
zig build test                              # default Debug + libc
zig build test -Dlink-libc=false            # freestanding/no-libc check
zig build test -Doptimize=ReleaseSafe       # safety & overflow checks
zig build test -Dtsan=true                  # ThreadSanitizer race check
zig build test -Dtest-filter=<substr>       # focused single test
zig build build-tests                       # compile binary only
zig build bench -Doptimize=ReleaseFast      # microbenchmarks
```

`bun run test:all` runs the standard + no-libc + `ReleaseSafe` triad.

## 4. Commit conventions

- Push small conventional commits directly to `origin/main` as the human author
  (no PR branches, no `Co-Authored-By` trailers).
