//! Mixture-of-Experts routing and FFN (simplified reference).

const std = @import("std");
const cpu = @import("cpu_kernels.zig");
const model = @import("model.zig");

/// MoE gate: top-k routing from gate logits using partial selection sort.
pub fn moeRoute(
    gate_logits: []const f32,
    n_expert: u32,
    n_used: u32,
    out_experts: []u32,
    out_weights: []f32,
) void {
    std.debug.assert(out_experts.len >= n_used);
    std.debug.assert(out_weights.len >= n_used);
    std.debug.assert(gate_logits.len >= n_expert);

    // Partial selection: find top-n_used in O(n_expert * n_used)
    // For small n_used (e.g. 6) this is faster than heapify overhead
    var selected = [_]bool{false} ** 256;
    for (0..n_used) |k| {
        var best_idx: u32 = 0;
        var best_val: f32 = -std.math.inf(f32);
        for (0..n_expert) |i| {
            if (!selected[i] and gate_logits[i] > best_val) {
                best_val = gate_logits[i];
                best_idx = @intCast(i);
            }
        }
        selected[best_idx] = true;
        out_experts[k] = best_idx;
        out_weights[k] = best_val;
    }

    // Softmax over selected weights
    var max_w = out_weights[0];
    for (out_weights[1..n_used]) |w| {
        if (w > max_w) max_w = w;
    }
    var sum: f32 = 0;
    for (0..n_used) |k| {
        const e = std.math.exp(out_weights[k] - max_w);
        out_weights[k] = e;
        sum += e;
    }
    const inv_sum = 1.0 / sum;
    for (0..n_used) |k| out_weights[k] *= inv_sum;
}

/// Single expert FFN: SiLU(gate) * up, then down projection.
pub fn expertFfn(
    out: []f32,
    inp: []const f32,
    gate: []const f32, // [n_ff_exp x n_embd] f32
    up: []const f32, // [n_ff_exp x n_embd] f32
    down: []const f32, // [n_embd x n_ff_exp] f32
    n_embd: u32,
    n_ff: u32,
    scratch: []f32, // size: n_ff * 2
) void {
    const gate_out = scratch[0..n_ff];
    const up_out = scratch[n_ff..][0..n_ff];

    cpu.matvec(gate_out, gate, inp, n_ff, n_embd);
    cpu.matvec(up_out, up, inp, n_ff, n_embd);

    for (0..n_ff) |i| {
        gate_out[i] = cpu.silu(gate_out[i]) * up_out[i];
    }

    cpu.matvec(out, down, gate_out, n_embd, n_ff);
}

/// MoE FFN: route to top-k experts and sum weighted outputs.
pub fn moeFfn(
    out: []f32,
    inp: []const f32,
    gate_inp: []const f32, // [n_expert x n_embd]
    gate_exps: []const f32, // [n_expert x n_ff x n_embd]
    up_exps: []const f32,
    down_exps: []const f32,
    n_expert: u32,
    n_used: u32,
    n_embd: u32,
    n_ff: u32,
    scratch: []f32, // size: n_ff * 2 + n_expert + n_used
) void {
    const gate_logits = scratch[0..n_expert];
    const exp_scratch = scratch[n_expert..];
    const ffn_scratch = exp_scratch[n_used * 2 ..];

    // Compute gate logits
    cpu.matvec(gate_logits, gate_inp, inp, n_expert, n_embd);

    var experts: [model.N_EXPERT_USED]u32 = undefined;
    var weights: [model.N_EXPERT_USED]f32 = undefined;
    moeRoute(gate_logits, n_expert, n_used, &experts, &weights);

    @memset(out[0..n_embd], 0);

    for (0..n_used) |k| {
        const eid = experts[k];
        const exp_gate = gate_exps[eid * n_ff * n_embd ..][0 .. n_ff * n_embd];
        const exp_up = up_exps[eid * n_ff * n_embd ..][0 .. n_ff * n_embd];
        const exp_down = down_exps[eid * n_embd * n_ff ..][0 .. n_embd * n_ff];

        var exp_out: [model.N_EMBD]f32 = undefined;
        expertFfn(&exp_out, inp, exp_gate, exp_up, exp_down, n_embd, n_ff, ffn_scratch);

        const w = weights[k];
        for (0..n_embd) |i| out[i] += w * exp_out[i];
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "moeRoute" {
    const gate_logits = [_]f32{ 0.1, 0.5, 0.3, 0.2 };
    var experts: [2]u32 = undefined;
    var weights: [2]f32 = undefined;
    moeRoute(&gate_logits, 4, 2, &experts, &weights);
    try std.testing.expectEqual(@as(u32, 1), experts[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), weights[0] + weights[1], 1e-5);
}
