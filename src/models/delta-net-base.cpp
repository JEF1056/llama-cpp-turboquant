#include "models.h"

#include "llama-impl.h"
#include "llama-memory-recurrent.h"

llm_build_delta_net_base::llm_build_delta_net_base(const llm_graph_params & params) : llm_graph_context(params) {}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    // output carries the final state. state s is 4D [S_v, S_v, H_v, n_seqs].
    ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor * output = ggml_view_4d(ctx0, result,
            S_v, H_v, n_tokens, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens), 0);

    ggml_tensor * new_state = ggml_view_4d(ctx0, result,
            S_v, S_v, H_v, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * S_v),
            ggml_row_size(result->type, S_v * S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens * n_seqs));

    return {output, new_state};
}

ggml_tensor * llm_build_delta_net_base::build_conv_state(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        qkv_mixed,
        int64_t              conv_kernel_size,
        int64_t              conv_channels,
        int                  il) {
    const int64_t n_seqs = ubatch.n_seqs;

    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, qkv_mixed, conv_kernel_size - 1, conv_channels, il);
    }

    const auto * mctx_cur = inp->mctx;
    const uint32_t mem_size = mctx_cur->get_size();

    // gdn_replay rolls the GDN recurrent state back by replaying ingredients, so seq_rm records
    // replay_len INSTEAD of calling set_rs_idx (llama-memory-recurrent.cpp) -- rs_idx stays pinned
    // at 0 for the whole run. The conv state has no replay path: it still keeps its (1 + n_rs_seq)
    // rollback groups and is selected purely by rs_idx through s_copy_idx(). With rs_idx stuck at
    // 0, build_rs would always hand back the OPTIMISTIC group 0, i.e. a convolution window that
    // still contains the rejected draft tokens, while the recurrent state around it was correctly
    // rewound. The wanted depth is the very same `rollback` value seq_rm saw, so select the group
    // explicitly here.
    ggml_tensor * conv_src = conv_states_all;

    const uint32_t conv_rollback = mctx_cur->get_replay_len();
    if (conv_rollback > 0) {
        GGML_ASSERT((uint32_t) conv_states_all->ne[1] >= (conv_rollback + 1) * mem_size);
        conv_src = ggml_view_2d(ctx0, conv_states_all,
                conv_states_all->ne[0], mem_size,
                conv_states_all->nb[1],
                (size_t) conv_rollback * mem_size * conv_states_all->nb[1]);
    }

    ggml_tensor * conv_states = build_rs(inp, conv_src, hparams.n_embd_r(), n_seqs);
    cb(conv_states, "conv_states", il);

    conv_states = ggml_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
    cb(conv_states, "conv_states_reshaped", il);

    qkv_mixed = ggml_transpose(ctx0, qkv_mixed);
    cb(qkv_mixed, "qkv_mixed_transposed", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, conv_states, qkv_mixed, 0);
    cb(conv_input, "conv_input", il);

    build_conv_state_store(inp, conv_states_all, conv_input, conv_kernel_size - 1, 0);

    return conv_input;
}

// qkv selects one third of the shared convolution state row: Q, K or V.
ggml_tensor * llm_build_delta_net_base::build_kda_conv1d(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        conv_states_seq,
        int64_t              qkv,
        ggml_tensor *        x_proj,
        ggml_tensor *        conv_w,
        int64_t              d_conv,
        int64_t              head_dim,
        int64_t              n_heads,
        int64_t              n_seq_tokens,
        int64_t              n_seqs,
        int                  il) {
    const int64_t d_inner         = head_dim * n_heads;
    const int64_t conv_state_size = (d_conv - 1) * d_inner;
    const int64_t n_embd_r_total  = 3 * conv_state_size;

    ggml_tensor * x_3d = ggml_reshape_3d(ctx0, x_proj, d_inner, n_seq_tokens, n_seqs);

    ggml_tensor * conv_x = nullptr;
    if (cparams.rs_replay) {
        // the row holds the q, k and v conv histories one after the other
        conv_x = build_conv_state_replay(inp, conv_states_all, x_3d, d_conv - 1, d_inner, il, conv_states_seq, qkv);
    } else {
        ggml_tensor * conv_state = ggml_view_3d(ctx0, conv_states_seq, d_conv - 1, d_inner, n_seqs,
            (d_conv - 1)   * ggml_element_size(conv_states_seq),
            n_embd_r_total * ggml_element_size(conv_states_seq),
            qkv * conv_state_size * ggml_element_size(conv_states_seq));

        conv_x = ggml_concat(ctx0, conv_state, ggml_transpose(ctx0, x_3d), 0);

        build_conv_state_store(inp, conv_states_all, conv_x, d_conv - 1,
            ggml_row_size(conv_states_all->type, qkv * conv_state_size));
    }

    ggml_tensor * conv_weight = ggml_reshape_2d(ctx0, conv_w, d_conv, d_inner);
    ggml_tensor * conv_out    = ggml_ssm_conv(ctx0, conv_x, conv_weight);
    conv_out = ggml_reshape_2d(ctx0, conv_out, d_inner, n_tokens);
    conv_out = ggml_silu(ctx0, conv_out);

    return ggml_reshape_4d(ctx0, conv_out, head_dim, n_heads, n_seq_tokens, n_seqs);
}

// [TAG_RECURRENT_REPLAY]
// rs_replay keeps one committed state per seq plus the inputs of the last ubatch when it is short enough to be rolled
// back (2 <= n_seq_tokens <= n_rs_seq + 1). The next ubatch first replays the pending tokens that seq_rm kept, commits
// the result and then runs its own tokens. Must match the rule in llama_memory_recurrent::find_slot.
// Every ubatch builds the same nodes, with or without pending tokens, so the allocation planned at reserve time
// stays valid and the scheduler never re-plans.
static bool rs_replay_keep(const llama_cparams & cparams, int64_t n_seq_tokens) {
    return n_seq_tokens >= 2 && n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1;
}

ggml_tensor * llm_build_delta_net_base::build_conv_state_replay(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              n_conv,
        int64_t              channels,
        int                  il,
        ggml_tensor *        hist_rows,
        int64_t              blk) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_hist       = n_conv + cparams.n_rs_seq + 1;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(conv_states_all->ne[0] % (channels*n_hist) == 0);
    const int64_t n_blk = conv_states_all->ne[0] / (channels*n_hist);

    GGML_ASSERT(blk >= 0 && blk < n_blk);
    GGML_ASSERT(x->ne[0] == channels && x->ne[1] == n_seq_tokens && x->ne[2] == n_seqs);
    GGML_ASSERT(n_conv <= inp->n_conv);

    if (hist_rows == nullptr) {
        hist_rows = build_rs(inp, conv_states_all, conv_states_all->ne[0], n_seqs);
    }
    GGML_ASSERT(hist_rows->ne[0] == conv_states_all->ne[0] && hist_rows->ne[1] == n_seqs);

    // channels first: [window | pending], the histories of a row one after the other
    ggml_tensor * hist = nullptr;
    if (n_blk == 1) {
        hist = ggml_reshape_3d(ctx0, hist_rows, channels, n_hist, n_seqs);
    } else {
        hist = ggml_reshape_4d(ctx0, hist_rows, channels, n_hist, n_blk, n_seqs);
        hist = ggml_view_3d(ctx0, hist, channels, n_hist, n_seqs, hist->nb[1], hist->nb[3], blk*hist->nb[2]);
    }
    cb(hist, "conv_hist", il);

    ggml_tensor * win_cols = n_conv == inp->rep_cols_r->ne[0] ? inp->rep_cols_r : inp->rep_cols_p;
    GGML_ASSERT(win_cols && win_cols->ne[0] == n_conv);

    // [channels, n_conv + n_seq_tokens]: the window after the kept pending tokens, then the new tokens
    // (built channels first, a transposed concat is much slower than a concat and a transpose)
    ggml_tensor * cols = ggml_concat(ctx0, ggml_get_rows(ctx0, hist, win_cols), x, 1);

    ggml_tensor * conv_input = ggml_cont(ctx0, ggml_transpose(ctx0, cols));
    cb(conv_input, "conv_input", il);

    // keep: the new tokens stay pending behind the committed window, else commit the last n_conv columns
    const int64_t n_dst = rs_replay_keep(cparams, n_seq_tokens) ? n_conv + n_seq_tokens : n_conv;

    ggml_tensor * tail = ggml_view_3d(ctx0, cols, channels, n_dst, n_seqs, cols->nb[1], cols->nb[2],
            (n_conv + n_seq_tokens - n_dst)*cols->nb[1]);
    // the rows as [channels, n_blk*n_hist, cells], so that the view of the ubatch cells keeps their strides (-sm tensor)
    ggml_tensor * hist_all = ggml_reshape_3d(ctx0, conv_states_all, channels, n_blk*n_hist, conv_states_all->ne[1]);
    ggml_tensor * hist_dst = ggml_view_3d(ctx0, hist_all, channels, n_dst, n_seqs, hist_all->nb[1], hist_all->nb[2],
            kv_head*hist_all->nb[2] + blk*n_hist*hist_all->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, hist_dst));

    return conv_input;
}

ggml_tensor * llm_build_delta_net_base::build_recurrent_attn_replay(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_pend       = cparams.n_rs_seq + 1;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    const int64_t S_k = k->ne[0];
    const int64_t H_k = k->ne[1];
    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    const int64_t g0  = g->ne[0];

    const size_t row_size = ggml_row_size(ssm_states_all->type, hparams.n_embd_s());

    // the pending inputs of the cells: k [S_k, H_k, n_pend], v [S_v, H_v, n_pend], gb [g0, H_v, 2*n_pend] (the gates,
    // then the betas). The views of the ubatch cells keep the strides of these 4D views, so that -sm tensor can split
    // them by heads
    ggml_tensor * spk  = mctx_cur->get_spk_l(il);
    ggml_tensor * spv  = mctx_cur->get_spv_l(il);
    ggml_tensor * spgb = mctx_cur->get_spgb_l(il);

    ggml_tensor * ck  = ggml_reshape_4d(ctx0, spk,  S_k, H_k,   n_pend, spk->ne[1]);
    ggml_tensor * cv  = ggml_reshape_4d(ctx0, spv,  S_v, H_v,   n_pend, spv->ne[1]);
    ggml_tensor * cgb = ggml_reshape_4d(ctx0, spgb, g0,  H_v, 2*n_pend, spgb->ne[1]);

    const auto gather = [&](ggml_tensor * rows, ggml_tensor * c) {
        // the gdn op can store the new inputs into these rows while it replays them, so it reads a copy
        return ggml_reshape_4d(ctx0, build_rs(inp, rows, rows->ne[0], n_seqs, nullptr, true), c->ne[0], c->ne[1], c->ne[2], n_seqs);
    };

    ggml_tensor * pk  = gather(spk,  ck);
    ggml_tensor * pv  = gather(spv,  cv);
    ggml_tensor * pgb = gather(spgb, cgb);

    const bool keep = rs_replay_keep(cparams, n_seq_tokens);

    ggml_tensor * state_dst = ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1], kv_head*row_size);

    // store the inputs of the new tokens as pending; only used when keep, a longer ubatch stores its first n_pend tokens
    const auto store_inputs = [&]() {
        const int64_t n_st = std::min(n_seq_tokens, n_pend);

        const auto store = [&](ggml_tensor * x, ggml_tensor * c, int64_t t0) {
            ggml_tensor * x_st = ggml_view_4d(ctx0, x, x->ne[0], x->ne[1], n_st, n_seqs, x->nb[1], x->nb[2], x->nb[3], 0);
            ggml_tensor * dst  = ggml_view_4d(ctx0, c, x->ne[0], x->ne[1], n_st, n_seqs, c->nb[1], c->nb[2], c->nb[3],
                    kv_head*c->nb[3] + t0*c->nb[2]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, x_st, dst));
        };

        store(k, ck,  0);
        store(v, cv,  0);
        store(g, cgb, 0);
        store(b, cgb, n_pend);
    };

    // the gdn op replays the kept pending tokens, then runs the new tokens
    ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q, k, v, g, b, s, pk, pv, pgb, inp->rep_n, keep);

    ggml_tensor * output = ggml_view_4d(ctx0, result, S_v, H_v, n_seq_tokens, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v*H_v),
            ggml_row_size(result->type, S_v*H_v*n_seq_tokens), 0);
    cb(output, "attn_output", il);

    // keep: the state after the replay, else the final state
    ggml_tensor * new_state = ggml_view_2d(ctx0, result, hparams.n_embd_s(), n_seqs,
            ggml_row_size(result->type, hparams.n_embd_s()),
            ggml_row_size(result->type, S_v*H_v*n_seq_tokens*n_seqs));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, state_dst));

    store_inputs();

    return output;
}

ggml_tensor * llm_build_delta_net_base::build_recurrent_attn(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il) {
    if (cparams.rs_replay) {
        return build_recurrent_attn_replay(inp, ssm_states_all, q, k, v, g, b, s, il);
    }

    const auto * mctx_cur   = inp->mctx;
    const auto   kv_head    = mctx_cur->get_head();
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t S_v          = s->ne[0];
    const int64_t H_v          = s->ne[2];
    const int64_t n_seqs       = s->ne[3];
    const int64_t n_seq_tokens = q->ne[2];

    if (cparams.n_rs_seq == 0) {
        auto attn_out = build_delta_net(q, k, v, g, b, s);
        ggml_tensor * output    = attn_out.first;
        ggml_tensor * new_state = attn_out.second;
        cb(output, "attn_output", il);
        cb(new_state, "new_state", il);

        ggml_build_forward_expand(gf,
                ggml_cpy(ctx0, new_state,
                    ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                        kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));

        return output;
    }

    ggml_tensor * ingr_all = mctx_cur->get_ingr_l(il);
    const bool gdn_replay = ingr_all != nullptr;

    // helper: extract the [S_v,S_v,H_v,n_seqs] final-state block from a K=1, emit_mode=0
    // gated_delta_net output computed over `ntok` tokens.
    auto extract_state_k1 = [&](ggml_tensor * out, int64_t ntok) {
        const int64_t attn_elems = S_v * H_v * ntok * n_seqs;
        return ggml_view_4d(ctx0, out, S_v, S_v, H_v, n_seqs,
            ggml_row_size(out->type, S_v),
            ggml_row_size(out->type, S_v * S_v),
            ggml_row_size(out->type, S_v * S_v * H_v),
            attn_elems * ggml_element_size(out));
    };

    if (!gdn_replay) {
        const int64_t D = S_v * S_v * H_v;
        const int64_t K = cparams.n_rs_seq + 1;

        // state s is 4D [S_v, S_v, H_v, n_seqs]; K snapshot slots are written into the output.
        ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, K, /*emit_mode=*/0);

        const int64_t attn_score_elems    = S_v * H_v * n_seq_tokens * n_seqs;
        const int64_t state_size_per_snap = S_v * S_v * H_v * n_seqs;

        ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
            S_v, H_v, n_seq_tokens, n_seqs,
            ggml_row_size(gdn_out->type, S_v),
            ggml_row_size(gdn_out->type, S_v * H_v),
            ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
            0);
        cb(output, "attn_output", il);

        const size_t row_size = hparams.n_embd_s() * ggml_element_size(ssm_states_all);

        // op writes the last min(n_seq_tokens, K) snapshots; trailing slots are left unwritten
        const int64_t n_written = std::min<int64_t>(n_seq_tokens, K);

        // write the produced snapshots into the recurrent cache (snapshot slot i -> rollback group i)
        ggml_tensor * src = ggml_view_3d(ctx0, gdn_out,
            D, n_seqs, n_written,
            ggml_row_size(gdn_out->type, D),
            ggml_row_size(gdn_out->type, state_size_per_snap),
            ggml_row_size(gdn_out->type, attn_score_elems));

        ggml_tensor * dst = ggml_view_3d(ctx0, ssm_states_all,
            D, n_seqs, n_written,
            ssm_states_all->nb[1],
            (size_t) mem_size * row_size,
            (size_t) kv_head * row_size);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));

        return output;
    }

    // --- DRC phase 2: gdn_replay path ---
    //
    // s_l holds the OPTIMISTIC final state (as if every token in the last decode's batch got
    // accepted) -- correct to use directly when nothing rolls back. But delta-net's rank-1
    // update has no inverse: once a rollback is discovered, s_l already holds the (now known
    // wrong) state that ran past the rejected tail, and there is no way to "undo" that from its
    // own ingredients. Replaying ingredients only ever moves state forward, so the checkpoint to
    // replay from must predate the whole uncertain trailing window -- that's s_ckpt_l, the state
    // as of n_rs_seq tokens before the end of the last decode (the window's oldest edge).
    ggml_tensor * ckpt_all = mctx_cur->get_s_ckpt_l(il);
    GGML_ASSERT(ckpt_all != nullptr);

    ggml_tensor * s_ckpt = build_rs(inp, ckpt_all, hparams.n_embd_s(), n_seqs);
    s_ckpt = ggml_reshape_4d(ctx0, s_ckpt, S_v, S_v, H_v, n_seqs);

    const uint32_t n_rs_seq   = cparams.n_rs_seq;
    const uint32_t replay_len = mctx_cur->get_replay_len();
    GGML_ASSERT(replay_len <= n_rs_seq);

    ggml_tensor * base_state = s; // no rollback pending: the optimistic state is already correct

    if (replay_len > 0) {
        // Replay the accepted (n_rs_seq - replay_len) ingredients forward from s_ckpt in ONE
        // batched call, not a chain of single-token ones. This works because emit_mode=1 stores
        // ingredients in CHRONOLOGICAL order (slot 0 = oldest of the K retained tokens; see the
        // op-level write-side comment in ggml-cpu/ops.cpp and gated_delta_net.cu) specifically so
        // that "the accepted prefix" is exactly slots [0, m) -- a plain forward-order view, no
        // reversal needed. An earlier version of this code chained m separate K=1 kernel launches
        // instead (avoiding a per-slot reversal some other way), which measured as a real
        // per-launch overhead cost at higher depth in the --spec-chain 8 benchmark.
        const uint32_t m            = n_rs_seq - replay_len;
        const bool     kda          = (g->ne[0] == S_v);
        const size_t   ingr_elemsize = ggml_element_size(ingr_all);
        const size_t   ingr_row_size = (size_t) hparams.n_embd_s_ingredient() * ingr_elemsize;
        const size_t   slot0_off     = (size_t) kv_head * ingr_row_size; // slot 0 = oldest accepted

        // ggml_gated_delta_net requires g/beta (and, transitively via q_dummy, q) to be fully
        // contiguous; these are strided views into the packed per-head ingredient ring, so
        // materialize them. k/v only need contiguous *rows*, which the views already satisfy,
        // but ggml_cont them too for safety against stricter checks in other backends later.
        ggml_tensor * k_batch = ggml_cont(ctx0, ggml_view_4d(ctx0, ingr_all, S_v, H_v, m, n_seqs,
            4 * S_v * ingr_elemsize, mem_size * ingr_row_size, ingr_all->nb[1],
            slot0_off));
        ggml_tensor * v_batch = ggml_cont(ctx0, ggml_view_4d(ctx0, ingr_all, S_v, H_v, m, n_seqs,
            4 * S_v * ingr_elemsize, mem_size * ingr_row_size, ingr_all->nb[1],
            slot0_off + S_v * ingr_elemsize));
        ggml_tensor * g_batch = ggml_cont(ctx0, ggml_view_4d(ctx0, ingr_all, kda ? S_v : 1, H_v, m, n_seqs,
            4 * S_v * ingr_elemsize, mem_size * ingr_row_size, ingr_all->nb[1],
            slot0_off + 2 * S_v * ingr_elemsize));
        ggml_tensor * beta_batch = ggml_cont(ctx0, ggml_view_4d(ctx0, ingr_all, 1, H_v, m, n_seqs,
            4 * S_v * ingr_elemsize, mem_size * ingr_row_size, ingr_all->nb[1],
            slot0_off + 3 * S_v * ingr_elemsize));
        ggml_tensor * q_dummy = ggml_scale(ctx0, k_batch, 0.0f); // q doesn't affect state, only the (discarded) attn output

        ggml_tensor * replay_out = ggml_gated_delta_net(ctx0, q_dummy, k_batch, v_batch, g_batch, beta_batch, s_ckpt, /*K=*/1, /*emit_mode=*/0);
        base_state = extract_state_k1(replay_out, /*ntok=*/(int64_t) m);
    }

    // main call: emit_mode=1 records ingredients (+ the trailing final-state block) instead of
    // K full snapshots.
    const int64_t K = n_rs_seq;
    ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, base_state, K, /*emit_mode=*/1);

    ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
        S_v, H_v, n_seq_tokens, n_seqs,
        ggml_row_size(gdn_out->type, S_v),
        ggml_row_size(gdn_out->type, S_v * H_v),
        ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
        0);
    cb(output, "attn_output", il);

    const int64_t attn_score_elems      = S_v * H_v * n_seq_tokens * n_seqs;
    const int64_t ingr_size_per_snap    = 4 * S_v * H_v * n_seqs;
    const int64_t ingr_elems_total      = K * ingr_size_per_snap;
    const int64_t n_written             = std::min<int64_t>(n_seq_tokens, K);
    const size_t  ingr_row_size_bytes   = (size_t) hparams.n_embd_s_ingredient() * ggml_element_size(ingr_all);
    const size_t  state_row_size_bytes  = (size_t) hparams.n_embd_s() * ggml_element_size(ssm_states_all);

    // scatter the K produced ingredient slots into the ring (slot i -> rollback group i, same
    // most-recent-first convention as the old K-snapshot scatter).
    ggml_tensor * ingr_src = ggml_view_3d(ctx0, gdn_out,
        4 * S_v * H_v, n_seqs, n_written,
        ggml_row_size(gdn_out->type, 4 * S_v * H_v),
        ggml_row_size(gdn_out->type, ingr_size_per_snap),
        ggml_row_size(gdn_out->type, attn_score_elems));
    ggml_tensor * ingr_dst = ggml_view_3d(ctx0, ingr_all,
        4 * S_v * H_v, n_seqs, n_written,
        ingr_all->nb[1],
        (size_t) mem_size * ingr_row_size_bytes,
        (size_t) kv_head * ingr_row_size_bytes);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, ingr_src, ingr_dst));

    // scatter the trailing final-state block into s_l (single row, no widening).
    ggml_tensor * final_state = ggml_view_2d(ctx0, gdn_out, S_v * H_v, S_v * n_seqs,
        ggml_row_size(gdn_out->type, S_v * H_v),
        (attn_score_elems + ingr_elems_total) * ggml_element_size(gdn_out));
    ggml_tensor * final_dst = ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs,
        ssm_states_all->nb[1], (size_t) kv_head * state_row_size_bytes);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0, ggml_reshape_2d(ctx0, final_state, hparams.n_embd_s(), n_seqs), final_dst));

    // update the oldest-edge-of-window checkpoint for the NEXT decode's replay base.
    //
    // Perf note: n_seq_tokens > n_rs_seq is NOT the rare case it looks like -- the verify batch
    // is always exactly one token longer than the retained window by construction (n_draft + 1
    // vs n_rs_seq = n_draft), so this branch fires on every decode, not occasionally. An earlier
    // version of this code recomputed the prefix via a second ggml_gated_delta_net(K=1) call here,
    // which measured as a real per-round latency regression (+0.6 to +2.0 ms/round across
    // --spec-chain 2/4/6/8 against the real model). Fixed by having the *main* call above capture
    // this same state as a further fixed-cost trailing block when n_tokens > K (ggml.h's emit_mode
    // == 1 contract) -- the recurrence already passes through it on the way to the final state, so
    // extracting it here is a view, not a second kernel launch.
    if (n_seq_tokens > (int64_t) n_rs_seq) {
        ggml_tensor * new_ckpt = ggml_view_2d(ctx0, gdn_out, S_v * H_v, S_v * n_seqs,
            ggml_row_size(gdn_out->type, S_v * H_v),
            (attn_score_elems + ingr_elems_total + S_v * S_v * H_v * n_seqs) * ggml_element_size(gdn_out));
        ggml_tensor * ckpt_dst = ggml_view_2d(ctx0, ckpt_all, hparams.n_embd_s(), n_seqs,
            ckpt_all->nb[1], (size_t) kv_head * state_row_size_bytes);
        ggml_build_forward_expand(gf,
            ggml_cpy(ctx0, ggml_reshape_2d(ctx0, new_ckpt, hparams.n_embd_s(), n_seqs), ckpt_dst));
    } else {
        // batch shorter than the retained window: base_state itself is still "before the window".
        //
        // CBA: that claim only holds when n_seq_tokens == n_rs_seq. For a strictly shorter batch
        // base_state is the state at (end - n_seq_tokens), i.e. INSIDE the uncertain window, so a
        // later rollback deeper than n_seq_tokens would replay from a too-recent checkpoint and
        // there is no way to recover the true one (the ingredient ring only retains the last
        // n_rs_seq steps, and delta-net's rank-1 update has no inverse). Unreachable with the
        // current verify-batch shape (n_draft + 1 > n_draft == n_rs_seq); the one-shot warning is
        // here to catch it if that ever stops being true. Upgrade path: refuse a rollback deeper
        // than the checkpoint's actual age instead of silently returning a wrong state.
        if (n_seq_tokens < (int64_t) n_rs_seq) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                LLAMA_LOG_WARN("%s: gdn_replay: checkpoint taken with n_seq_tokens (%d) < n_rs_seq (%u); "
                               "a rollback deeper than %d tokens would be incorrect\n",
                               __func__, (int) n_seq_tokens, n_rs_seq, (int) n_seq_tokens);
            }
        }
        ggml_tensor * ckpt_dst = ggml_view_2d(ctx0, ckpt_all, hparams.n_embd_s(), n_seqs,
            ckpt_all->nb[1], (size_t) kv_head * state_row_size_bytes);
        ggml_build_forward_expand(gf,
            ggml_cpy(ctx0, ggml_reshape_2d(ctx0, base_state, hparams.n_embd_s(), n_seqs), ckpt_dst));
    }

    return output;
}
