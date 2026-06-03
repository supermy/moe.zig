//! Inference session: owns the live KV cache, logits, and token timeline.

const std = @import("std");
const model = @import("model.zig");
const cpu = @import("cpu_kernels.zig");
const attention = @import("attention.zig");
const moe_mod = @import("moe.zig");
const eval_mod = @import("eval.zig");

pub const Tokens = struct {
    items: std.array_list.Managed(i32),

    pub fn init(allocator: std.mem.Allocator) Tokens {
        return .{ .items = std.array_list.Managed(i32).init(allocator) };
    }

    pub fn deinit(self: *Tokens) void {
        self.items.deinit();
    }

    pub fn push(self: *Tokens, token: i32) !void {
        try self.items.append(token);
    }

    pub fn startsWith(self: *const Tokens, prefix: *const Tokens) bool {
        const plen = prefix.items.items.len;
        if (plen > self.items.items.len) return false;
        return std.mem.eql(i32, self.items.items[0..plen], prefix.items.items);
    }

    pub fn len(self: *const Tokens) usize {
        return self.items.items.len;
    }
};

pub const TokenScore = struct {
    id: i32,
    logit: f32,
    logprob: f32,
};

/// Per-layer KV cache
pub const LayerCache = struct {
    raw_kv: std.array_list.Managed(f32),
    n_raw: u32,
    comp_cap: u32,

    pub fn init(allocator: std.mem.Allocator, comp_cap: u32) LayerCache {
        return .{
            .raw_kv = std.array_list.Managed(f32).init(allocator),
            .n_raw = 0,
            .comp_cap = comp_cap,
        };
    }

    pub fn deinit(self: *LayerCache) void {
        self.raw_kv.deinit();
    }

    pub fn push(self: *LayerCache, kv: []const f32) !void {
        try self.raw_kv.appendSlice(kv);
        self.n_raw += 1;
    }

    pub fn rewind(self: *LayerCache, position: u32) void {
        if (position >= self.n_raw) return;
        const kv_per_token = if (self.n_raw > 0) self.raw_kv.items.len / self.n_raw else 0;
        self.n_raw = position;
        self.raw_kv.shrinkRetainingCapacity(position * kv_per_token);
    }
};

pub const Session = struct {
    allocator: std.mem.Allocator,
    engine: *model.Engine,
    ctx_size: u32,
    tokens: Tokens,
    logits: []f32,
    pos: u32,
    layer_caches: []LayerCache,
    attn_scratch: attention.AttentionScratch,

    pub fn create(allocator: std.mem.Allocator, engine: *model.Engine, ctx_size: u32) !*Session {
        const s = try allocator.create(Session);
        errdefer allocator.destroy(s);

        s.* = .{
            .allocator = allocator,
            .engine = engine,
            .ctx_size = ctx_size,
            .tokens = Tokens.init(allocator),
            .logits = try allocator.alloc(f32, model.N_VOCAB),
            .pos = 0,
            .layer_caches = try allocator.alloc(LayerCache, model.N_LAYER),
            .attn_scratch = undefined,
        };
        @memset(s.logits, 0);

        for (0..model.N_LAYER) |il| {
            s.layer_caches[il] = LayerCache.init(allocator, ctx_size);
        }

        s.attn_scratch = try attention.AttentionScratch.alloc(allocator, model.N_HEAD, model.N_HEAD_DIM, ctx_size);
        errdefer s.attn_scratch.free(allocator);

        return s;
    }

    pub fn free(self: *Session) void {
        self.tokens.deinit();
        self.allocator.free(self.logits);
        for (self.layer_caches) |*lc| lc.deinit();
        self.allocator.free(self.layer_caches);
        self.attn_scratch.free(self.allocator);
        self.allocator.destroy(self);
    }

    /// Synchronize the live session to a full prompt token prefix.
    pub fn sync(self: *Session, prompt: *const Tokens) !void {
        const prefix = self.commonPrefix(prompt);
        if (prefix < prompt.len()) {
            if (prefix < self.pos) {
                self.rewind(@intCast(prefix));
            }
            while (self.pos < prompt.len()) {
                const token = prompt.items.items[self.pos];
                try self.eval(token);
            }
        }
    }

    /// Find the length of the common prefix between session tokens and prompt.
    pub fn commonPrefix(self: *const Session, prompt: *const Tokens) usize {
        const a = self.tokens.items.items;
        const b = prompt.items.items;
        const min_len = @min(a.len, b.len);
        var i: usize = 0;
        while (i < min_len and a[i] == b[i]) : (i += 1) {}
        return i;
    }

    /// Greedy argmax sampling.
    pub fn argmax(self: *const Session) i32 {
        var best_id: i32 = 0;
        var best_logit: f32 = self.logits[0];
        for (self.logits, 0..) |val, idx| {
            if (val > best_logit) {
                best_logit = val;
                best_id = @intCast(idx);
            }
        }
        return best_id;
    }

    /// Temperature + top-k + top-p + min-p sampling.
    pub fn sample(self: *Session, temperature: f32, top_k: i32, top_p: f32, min_p: f32, rng: *std.Random.DefaultPrng) i32 {
        const vocab = model.N_VOCAB;
        var probs = self.allocator.alloc(f32, vocab) catch return 0;
        defer self.allocator.free(probs);

        // Temperature scaling
        const temp = if (temperature <= 0) 1e-6 else temperature;
        for (0..vocab) |i| {
            probs[i] = self.logits[i] / temp;
        }

        // Find max logit for numerical stability
        var max_logit = probs[0];
        for (probs[1..]) |v| {
            if (v > max_logit) max_logit = v;
        }

        // Exp and sum
        var sum: f32 = 0;
        for (0..vocab) |i| {
            const e = std.math.exp(probs[i] - max_logit);
            probs[i] = e;
            sum += e;
        }
        for (probs) |*p| p.* /= sum;

        // Find max prob for min-p filter
        var max_prob: f32 = probs[0];
        for (probs[1..]) |v| {
            if (v > max_prob) max_prob = v;
        }
        const min_p_threshold = max_prob * min_p;

        // Top-k: collect indices, sort by prob descending
        var indices = self.allocator.alloc(u32, vocab) catch return 0;
        defer self.allocator.free(indices);
        for (0..vocab) |i| indices[i] = @intCast(i);

        // Simple selection sort for top-k (vocab is large but top_k is small)
        const k = @min(@as(usize, @intCast(top_k)), vocab);
        for (0..k) |i| {
            var max_idx = i;
            for (i + 1..vocab) |j| {
                if (probs[indices[j]] > probs[indices[max_idx]]) max_idx = j;
            }
            const tmp = indices[i];
            indices[i] = indices[max_idx];
            indices[max_idx] = tmp;
        }

        // Top-p and min-p filtering over top-k candidates
        var filtered_probs = self.allocator.alloc(f32, k) catch return 0;
        defer self.allocator.free(filtered_probs);
        var filtered_indices = self.allocator.alloc(u32, k) catch return 0;
        defer self.allocator.free(filtered_indices);

        var cumsum: f32 = 0;
        var n_filtered: usize = 0;
        for (0..k) |i| {
            const idx = indices[i];
            const p = probs[idx];
            if (p < min_p_threshold) continue;
            filtered_probs[n_filtered] = p;
            filtered_indices[n_filtered] = idx;
            cumsum += p;
            n_filtered += 1;
            if (cumsum >= top_p) break;
        }
        if (n_filtered == 0) n_filtered = 1;

        // Renormalize filtered distribution
        var fsum: f32 = 0;
        for (0..n_filtered) |i| fsum += filtered_probs[i];
        for (0..n_filtered) |i| filtered_probs[i] /= fsum;

        // Cumulative sampling
        const r = rng.random().float(f32);
        var cum: f32 = 0;
        for (0..n_filtered) |i| {
            cum += filtered_probs[i];
            if (r <= cum) return @intCast(filtered_indices[i]);
        }
        return @intCast(filtered_indices[n_filtered - 1]);
    }

    /// Evaluate one token and update logits.
    pub fn eval(self: *Session, token: i32) !void {
        try eval_mod.evalOne(self, token);
    }

    /// Rewind session to a previous position.
    pub fn rewind(self: *Session, position: u32) void {
        if (position >= self.pos) return;
        self.pos = position;
        self.tokens.items.shrinkRetainingCapacity(position);
        for (self.layer_caches) |*lc| lc.rewind(position);
    }

    /// Invalidate the session (force full re-evaluation next sync).
    pub fn invalidate(self: *Session) void {
        self.pos = 0;
        self.tokens.items.items.shrinkRetainingCapacity(0);
        for (self.layer_caches) |*lc| {
            lc.n_raw = 0;
            lc.raw_kv.items.clearRetainingCapacity();
        }
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "Tokens startsWith" {
    var a = Tokens.init(std.testing.allocator);
    defer a.deinit();
    try a.push(1);
    try a.push(2);
    try a.push(3);

    var b = Tokens.init(std.testing.allocator);
    defer b.deinit();
    try b.push(1);
    try b.push(2);

    try std.testing.expect(a.startsWith(&b));
    try std.testing.expect(!b.startsWith(&a));
}

test "Session commonPrefix" {
    const allocator = std.testing.allocator;
    var dummy_engine: model.Engine = undefined;
    var s = try Session.create(allocator, &dummy_engine, 1024);
    defer s.free();

    try s.tokens.push(1);
    try s.tokens.push(2);
    try s.tokens.push(3);

    var prompt = Tokens.init(allocator);
    defer prompt.deinit();
    try prompt.push(1);
    try prompt.push(2);
    try prompt.push(4);

    try std.testing.expectEqual(@as(usize, 2), s.commonPrefix(&prompt));
}
