//! Simplified transformer forward pass for single-token decode.

const std = @import("std");
const model = @import("model.zig");
const session = @import("session.zig");
const cpu = @import("cpu_kernels.zig");
const attention = @import("attention.zig");
const moe_mod = @import("moe.zig");

/// Evaluate one token and produce logits.
pub fn evalOne(s: *session.Session, token_id: i32) !void {
    const e = s.engine;
    const allocator = s.allocator;

    // Scratch buffers
    const embd_size = model.N_EMBD;
    var cur = try allocator.alloc(f32, embd_size);
    defer allocator.free(cur);
    var residual = try allocator.alloc(f32, embd_size);
    defer allocator.free(residual);
    const normed = try allocator.alloc(f32, embd_size);
    defer allocator.free(normed);

    // Embedding lookup (f16 -> f32)
    if (e.weights.token_embeddings) |emb| {
        cpu.embedTokenF16(token_id, emb.data, model.N_EMBD, cur);
    } else {
        return error.MissingWeights;
    }

    // Transformer layers
    for (0..model.N_LAYER) |il| {
        const lw = e.weights.layers[il];

        // ----- Attention block -----
        @memcpy(residual[0..embd_size], cur);

        // RMS Norm
        if (lw.attn_norm) |w| {
            const w_f32 = std.mem.bytesAsSlice(f32, w.data);
            cpu.rmsNorm(normed, cur, w_f32, 1e-6);
        } else return error.MissingWeights;

        // Q projection (simplified: use attn_q_a directly)
        const q = try allocator.alloc(f32, model.N_HEAD * model.N_HEAD_DIM);
        defer allocator.free(q);
        if (lw.attn_q_a) |w| {
            const w_f32 = std.mem.bytesAsSlice(f32, w.data);
            cpu.matvec(q, w_f32, normed, model.N_HEAD * model.N_HEAD_DIM, model.N_EMBD);
        } else return error.MissingWeights;

        // KV projection (simplified)
        var kv = try allocator.alloc(f32, model.N_HEAD_KV * (model.N_HEAD_DIM + model.N_VALUE_DIM));
        defer allocator.free(kv);
        if (lw.attn_kv) |w| {
            const w_f32 = std.mem.bytesAsSlice(f32, w.data);
            cpu.matvec(kv, w_f32, normed, model.N_HEAD_KV * (model.N_HEAD_DIM + model.N_VALUE_DIM), model.N_EMBD);
        } else return error.MissingWeights;

        // RoPE on Q and K
        cpu.ropeInplace(q, model.N_HEAD, model.N_HEAD_DIM, model.N_ROT, s.pos, @intCast(il), false);
        const k_slice = kv[0..model.N_HEAD_KV * model.N_HEAD_DIM];
        cpu.ropeInplace(k_slice, model.N_HEAD_KV, model.N_HEAD_DIM, model.N_ROT, s.pos, @intCast(il), false);

        // Push KV to cache
        try s.layer_caches[il].push(kv);

        // Attention
        const attn_out = try allocator.alloc(f32, model.N_HEAD * model.N_HEAD_DIM);
        defer allocator.free(attn_out);
        attention.attentionDecodeOne(
            attn_out,
            q,
            s.layer_caches[il].raw_kv.items,
            s.layer_caches[il].n_raw,
            model.N_HEAD,
            model.N_HEAD_KV,
            model.N_HEAD_DIM,
            model.N_VALUE_DIM,
            &s.attn_scratch,
        );

        // Output projection (simplified)
        if (lw.attn_output_a) |w| {
            const w_f32 = std.mem.bytesAsSlice(f32, w.data);
            cpu.matvec(cur, w_f32, attn_out, model.N_EMBD, model.N_HEAD * model.N_HEAD_DIM);
        } else return error.MissingWeights;

        // Residual
        for (0..embd_size) |i| cur[i] += residual[i];

        // ----- FFN block -----
        @memcpy(residual[0..embd_size], cur);

        if (lw.ffn_norm) |w| {
            const w_f32 = std.mem.bytesAsSlice(f32, w.data);
            cpu.rmsNorm(normed, cur, w_f32, 1e-6);
        } else return error.MissingWeights;

        // MoE FFN
        if (lw.ffn_gate_inp) |gate_inp_w| {
            const gate_inp_f32 = std.mem.bytesAsSlice(f32, gate_inp_w.data);
            const gate_exps_f32 = if (lw.ffn_gate_exps) |w| std.mem.bytesAsSlice(f32, w.data) else return error.MissingWeights;
            const up_exps_f32 = if (lw.ffn_up_exps) |w| std.mem.bytesAsSlice(f32, w.data) else return error.MissingWeights;
            const down_exps_f32 = if (lw.ffn_down_exps) |w| std.mem.bytesAsSlice(f32, w.data) else return error.MissingWeights;

            const moe_scratch = try allocator.alloc(f32, model.N_FF_EXP * 2 + model.N_EXPERT + model.N_EXPERT_USED);
            defer allocator.free(moe_scratch);

            moe_mod.moeFfn(
                cur,
                normed,
                gate_inp_f32,
                gate_exps_f32,
                up_exps_f32,
                down_exps_f32,
                model.N_EXPERT,
                model.N_EXPERT_USED,
                model.N_EMBD,
                model.N_FF_EXP,
                moe_scratch,
            );
        } else return error.MissingWeights;

        // Residual
        for (0..embd_size) |i| cur[i] += residual[i];
    }

    // Final RMS Norm
    if (e.weights.output_norm) |w| {
        const w_f32 = std.mem.bytesAsSlice(f32, w.data);
        cpu.rmsNorm(cur, cur, w_f32, 1e-6);
    } else return error.MissingWeights;

    // Output projection
    if (e.weights.output_weight) |w| {
        const w_f32 = std.mem.bytesAsSlice(f32, w.data);
        cpu.matvec(s.logits, w_f32, cur, model.N_VOCAB, model.N_EMBD);
    } else return error.MissingWeights;

    s.pos += 1;
}
