//! Copy-on-write branch set: N decode branches sharing one frozen KV prefix.
//!
//! Multi-branch searches (contrastive beam search's {base, c+, c-} triad)
//! keep several continuations alive that diverge from a shared prompt.
//! Private caches cost N copies of the prefix; a fork binds the donor's
//! buffers once — each branch's first `update` freezes rows [0, fork_at)
//! read-only on layers that can split, and copy-on-write privatizes the
//! rest. Shared bytes are paid once; every branch bills only its tail.
//!
//! `refork` descends the radix: a child spawns off a live sibling at its
//! current depth, sharing the sibling's frozen prefix and binding its tail
//! shared until the child's first write privatizes it.
//!
//! Invariant: no writer may rewind a shared entry below its `fork_at`
//! while branches hold it. A donor that must rewind restores its own
//! snapshot first; its next write then detaches copy-on-write like any
//! branch's.

const std = @import("std");
const cache = @import("cache.zig");
const mlx = @import("../../mlx/ffi.zig");

pub const KVCache = cache.KVCache;
pub const KVCacheSnapshot = cache.KVCacheSnapshot;

pub const Branches = struct {
    allocator: std.mem.Allocator,
    /// One live cache per branch; order is caller-owned.
    caches: []KVCache,
    /// The snapshot the branches were restored from; its handles keep the
    /// shared buffers alive past the donor cache's own deinit.
    spine: KVCacheSnapshot,
    /// Token depth every branch diverged at — the shared prefix length.
    fork_at: usize,

    /// Fork `count` branches off `donor` sharing rows [0, fork_at)
    /// (0 = the donor's current offset). Each branch splits its prefix on
    /// first write where the layer can; `min_split` overrides the split
    /// threshold (0 = the cache's own default).
    pub fn fork(allocator: std.mem.Allocator, donor: *const KVCache, fork_at: usize, count: usize, min_split: usize, s: mlx.mlx_stream) !Branches {
        var spine = try donor.snapshot();
        errdefer spine.deinit();
        const caches = try allocator.alloc(KVCache, count);
        var made: usize = 0;
        errdefer {
            for (caches[0..made]) |*c| c.deinit();
            allocator.free(caches);
        }
        const at = if (fork_at == 0) donor.step else fork_at;
        for (caches) |*c| {
            c.* = try KVCache.initWithConfig(allocator, @intCast(donor.entries.len), donor.config);
            made += 1;
            c.split_prefix_enabled = true;
            if (min_split != 0) c.min_split_prefix = min_split;
            try c.restore(&spine);
            try c.truncate(at, s);
        }
        return .{ .allocator = allocator, .caches = caches, .spine = spine, .fork_at = at };
    }

    /// Replace branch `i` with a fork off `src` at `at` tokens (0 = src's
    /// offset). The new branch's first write freezes only `at` shared
    /// rows; sibling state is untouched.
    pub fn refork(self: *Branches, i: usize, src: *const KVCache, at: usize, s: mlx.mlx_stream) !void {
        var snap = try src.snapshot();
        defer snap.deinit();
        var fresh = try KVCache.initWithConfig(self.allocator, @intCast(src.entries.len), src.config);
        errdefer fresh.deinit();
        fresh.split_prefix_enabled = true;
        fresh.min_split_prefix = self.caches[i].min_split_prefix;
        try fresh.restore(&snap);
        try fresh.truncate(if (at == 0) src.step else at, s);
        self.caches[i].deinit();
        self.caches[i] = fresh;
    }

    /// GPU bytes the set owns: the spine's shared buffers plus every
    /// branch's private tail.
    pub fn residentBytes(self: *const Branches) u64 {
        var total = self.spine.bytes();
        for (self.caches) |*c| total += c.residentBytes();
        return total;
    }

    pub fn deinit(self: *Branches) void {
        for (self.caches) |*c| c.deinit();
        self.allocator.free(self.caches);
        self.spine.deinit();
    }
};
