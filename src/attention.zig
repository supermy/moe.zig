//! Simplified attention mechanism (reference CPU implementation).

const std = @import("std");
const model = @import("model.zig");
const cpu = @import("cpu_kernels.zig");

pub const AttentionScratch = struct {
    q: []f32,
    k: []f32,
    v: []f32,
    scores: []f32,
    out: []f32,

    pub fn alloc(allocator: std.mem.Allocator, n_head: u32, head_dim: u32, max_ctx: u32) !AttentionScratch {
        const n = n_head * head_dim;
        return .{
            .q = try allocator.alloc(f32, n),
            .k = try allocator.alloc(f32, n),
            .v = try allocator.alloc(f32, n),
            .scores = try allocator.alloc(f32, max_ctx),
            .out = try allocator.alloc(f32, n),
        };
    }

    pub fn free(self: *AttentionScratch, allocator: std.mem.Allocator) void {
        allocator.free(self.q);
        allocator.free(self.k);
        allocator.free(self.v);
        allocator.free(self.scores);
        allocator.free(self.out);
    }
};

/// Standard multi-head attention for one decode token.
pub fn attentionDecodeOne(
    out: []f32,
    q_proj: []const f32,
    kv_cache: []const f32, // flat [pos, n_head_kv, head_dim + value_dim]
    n_raw: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    value_dim: u32,
    scratch: *AttentionScratch,
) void {
    std.debug.assert(q_proj.len >= n_head * head_dim);
    std.debug.assert(out.len >= n_head * head_dim);

    // Split Q into per-head vectors
    @memcpy(scratch.q[0..n_head * head_dim], q_proj);

    const kv_stride = n_head_kv * (head_dim + value_dim);

    for (0..n_head) |h| {
        // For each head, compute attention over all past positions
        const q_head = scratch.q[h * head_dim ..][0..head_dim];
        var max_score: f32 = -std.math.inf(f32);

        // Compute scores
        for (0..n_raw) |pos| {
            const kv_offset = pos * kv_stride;
            const kv_h = h % n_head_kv;
            const k_head_offset = kv_offset + kv_h * (head_dim + value_dim);
            const k_head = kv_cache[k_head_offset..][0..head_dim];

            var score: f32 = 0;
            for (0..head_dim) |d| {
                score += q_head[d] * k_head[d];
            }
            score /= std.math.sqrt(@as(f32, @floatFromInt(head_dim)));
            scratch.scores[pos] = score;
            if (score > max_score) max_score = score;
        }

        // Softmax
        var sum: f32 = 0;
        for (0..n_raw) |pos| {
            const e = std.math.exp(scratch.scores[pos] - max_score);
            scratch.scores[pos] = e;
            sum += e;
        }
        const inv_sum = 1.0 / sum;
        for (0..n_raw) |pos| {
            scratch.scores[pos] *= inv_sum;
        }

        // Weighted sum of values
        for (0..head_dim) |d| {
            scratch.out[h * head_dim + d] = 0;
        }
        for (0..n_raw) |pos| {
            const kv_offset = pos * kv_stride;
            const kv_h = h % n_head_kv;
            const v_head_offset = kv_offset + kv_h * (head_dim + value_dim) + head_dim;
            const v_head = kv_cache[v_head_offset..][0..value_dim];
            const w = scratch.scores[pos];
            for (0..value_dim) |d| {
                scratch.out[h * head_dim + d] += w * v_head[d];
            }
        }
    }

    @memcpy(out[0..n_head * head_dim], scratch.out);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "attention scratch alloc" {
    const allocator = std.testing.allocator;
    var scratch = try AttentionScratch.alloc(allocator, 4, 64, 128);
    defer scratch.free(allocator);
    try std.testing.expectEqual(@as(usize, 4 * 64), scratch.q.len);
}
