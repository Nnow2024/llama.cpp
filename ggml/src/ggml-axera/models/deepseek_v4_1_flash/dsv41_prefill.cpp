#include "dsv41_internal.h"

namespace axera {

bool dsv41_rank_engine::macro_prefill_2048_ready() const {
    if (mp_active()) return mp_->caps().macro_prefill_2048_ready != 0;
    if (!ready_ || (int) resolved_.size() < cfg_.world) return false;
    if (!batched_attn_carry_ready(5)) return false;  // T=256 attention_prefill_v2_opt must be ready
    for (int r = 0; r < cfg_.world; ++r) {
        if (!resolved_[(size_t) r].moe_macro_2048) return false;
    }
    return true;
}

bool dsv41_rank_engine::ced_macro_prefill_2048_ready() const {
    if (mp_active()) return mp_->caps().ced_macro_prefill_2048_ready != 0;
    if (!macro_prefill_2048_ready()) return false;
    for (int r = 0; r < cfg_.world; ++r) {
        if (!resolved_[(size_t) r].ced_l20_kv_write) return false;
    }
    return true;
}

bool dsv41_rank_engine::ensure_macro_2048_resources() {
    if (!macro_prefill_2048_ready()) return false;
    constexpr int    kMacroRows = 2048;
    constexpr int    kChunkRows = 256;
    const size_t     full_bytes = (size_t) kMacroRows * (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t     res_bytes  = (size_t) DSV41_HC_STREAMS * full_bytes;
    const size_t     pre_bytes  = (size_t) kMacroRows * DSV41_HC_STREAMS * sizeof(float);
    const size_t     comb_bytes = (size_t) kMacroRows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t     c_i32      = (size_t) kChunkRows * sizeof(int32_t);
    const size_t     c_rot      = (size_t) kChunkRows * 32u * sizeof(float);

    if ((int) macro_2048_bufs_.size() < cfg_.world) {
        macro_2048_bufs_.resize((size_t) cfg_.world);
    }
    if ((int) macro_2048_plans_.size() < cfg_.world) {
        macro_2048_plans_.resize((size_t) cfg_.world);
    }
    const std::vector<uint8_t> ones_2048((size_t) kMacroRows, 1u);
    for (int r = 0; r < cfg_.world; ++r) {
        ensure_ar_host_ptr(r, (size_t) kMacroRows * (size_t) cfg_.hidden);
        auto & mb = macro_2048_bufs_[(size_t) r];
        if (mb.allocated) continue;
        mb.residual     = rt_.alloc(r, res_bytes);
        mb.residual_alt = rt_.alloc(r, res_bytes);
        if (rt_.shmem_active() && rt_.shmem_attn_partial() && rt_.shmem_moe_partial() &&
            full_bytes <= rt_.shmem_partial_bytes()) {
            mb.attn_full = { r, rt_.shmem_attn_partial(), rt_.shmem_partial_bytes() };
            mb.ar_recv   = { r, rt_.shmem_moe_partial(),  rt_.shmem_partial_bytes() };
        } else {
            mb.attn_full = rt_.alloc(r, full_bytes);
            mb.ar_recv   = rt_.alloc(r, full_bytes);
        }
        mb.moe_partial  = rt_.alloc(r, full_bytes);
        mb.tmp_x        = rt_.alloc(r, full_bytes);
        const size_t macro_q_cols = (macro_attn_tp4_ && shard_world() > 1) ? 8192u : 32768u;
        mb.tmp_q        = rt_.alloc(r, (size_t) kChunkRows * macro_q_cols * sizeof(uint16_t));
        mb.mhc_pre_a    = rt_.alloc(r, pre_bytes);
        mb.mhc_pre_b    = rt_.alloc(r, pre_bytes);
        mb.mhc_post_a   = rt_.alloc(r, pre_bytes);
        mb.mhc_post_b   = rt_.alloc(r, pre_bytes);
        mb.mhc_comb_a   = rt_.alloc(r, comb_bytes);
        mb.mhc_comb_b   = rt_.alloc(r, comb_bytes);
        mb.valid_mask   = rt_.alloc(r, (size_t) kMacroRows);
        mb.selected     = rt_.alloc(r, (size_t) kMacroRows * 512u * sizeof(int32_t));
        mb.blocks       = rt_.alloc(r, (size_t) kMacroRows * 2048u * sizeof(int32_t));
        if (!mb.residual.ptr || !mb.residual_alt.ptr || !mb.attn_full.ptr || !mb.moe_partial.ptr ||
            !mb.ar_recv.ptr || !mb.tmp_x.ptr || !mb.tmp_q.ptr || !mb.selected.ptr || !mb.blocks.ptr) {
            return false;
        }
        if (rt_.kind() == mc_backend_kind::HOST_SIM) {
            std::memset(mb.valid_mask.ptr, 1, (size_t) kMacroRows);
        } else {
            rt_.memcpy_h2d(r, mb.valid_mask.ptr, ones_2048.data(), ones_2048.size(), false);
        }
        for (int fi = 0; fi < 3; ++fi) {
            mb.verify_carry[(size_t) fi] = rt_.alloc(r, (size_t) kChunkRows * DSV41_CARRY_ROW_BYTES);
            if (!mb.verify_carry[(size_t) fi].ptr) return false;
        }
        for (int c = 0; c < 8; ++c) {
            for (int ratio = 0; ratio <= 2; ++ratio) {
                auto & mr          = mb.meta_chunks[(size_t) c][(size_t) ratio];
                mr.positions       = rt_.alloc(r, c_i32);
                mr.valid_lengths   = rt_.alloc(r, c_i32);
                mr.block_counts    = rt_.alloc(r, c_i32);
                mr.swa_base        = rt_.alloc(r, c_i32);
                mr.swa_write_dest  = rt_.alloc(r, c_i32);
                mr.main_base       = rt_.alloc(r, c_i32);
                mr.pair_a_idx      = rt_.alloc(r, c_i32);
                mr.pair_b_idx      = rt_.alloc(r, c_i32);
                mr.main_write_dest = rt_.alloc(r, c_i32);
                mr.cos             = rt_.alloc(r, c_rot);
                mr.sin             = rt_.alloc(r, c_rot);
                mr.ccos            = rt_.alloc(r, c_rot);
                mr.csin            = rt_.alloc(r, c_rot);
            }
        }
        const size_t ar_tile_bytes = (size_t) kChunkRows * (size_t) cfg_.hidden * sizeof(uint16_t);
        mb.ar_pinned       = rt_.alloc_pinned_host(ar_tile_bytes);
        mb.ar_pinned_bytes = mb.ar_pinned ? ar_tile_bytes : 0;
        mb.allocated = true;
    }
    return true;
}

bool dsv41_rank_engine::build_macro_2048_exec_plan() {
    if (!ensure_macro_2048_resources()) return false;
    constexpr int kMacroRows = 2048;
    constexpr int kChunkRows = 256;
    const size_t  m_full_b   = (size_t) kMacroRows * (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t  m_res_b    = (size_t) DSV41_HC_STREAMS * m_full_b;
    const size_t  m_pre_b    = (size_t) kMacroRows * DSV41_HC_STREAMS * sizeof(float);
    const size_t  m_comb_b   = (size_t) kMacroRows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);

    const size_t  c_full_b   = (size_t) kChunkRows * (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t  c_res_b    = (size_t) DSV41_HC_STREAMS * c_full_b;
    const size_t  c_pre_b    = (size_t) kChunkRows * DSV41_HC_STREAMS * sizeof(float);
    const size_t  c_comb_b   = (size_t) kChunkRows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t  c_sel_b    = (size_t) kChunkRows * 512u * sizeof(int32_t);
    const size_t  c_blk_b    = (size_t) kChunkRows * 2048u * sizeof(int32_t);
    const size_t  c_i32_b    = (size_t) kChunkRows * sizeof(int32_t);
    const size_t  c_rot_b    = (size_t) kChunkRows * 32u * sizeof(float);

    auto ptr_off = [](void * base, size_t off) -> void * {
        return static_cast<uint8_t *>(base) + off;
    };

    for (int r = 0; r < cfg_.world; ++r) {
        auto &       plan = macro_2048_plans_[(size_t) r];
        auto &       mb   = macro_2048_bufs_[(size_t) r];
        auto &       ka_p = kv_all_[(size_t) r];
        const auto * rw   = (r < (int) weights_.size() && weights_[(size_t) r].loaded) ? &weights_[(size_t) r] : nullptr;
        const mc_kernel_handle * km = resolved_[(size_t) r].moe_macro_2048;
        if (!km) return false;

        for (int l = 0; l < DSV41_LAYERS; ++l) {
            auto &                 ls    = plan.layers[(size_t) l];
            const dsv41_layer_spec lspec = dsv41_describe_layer(l);
            const bool             is_cf = (lspec.mode == dsv41_layer_mode::FULL);
            const mc_kernel_handle * ka  = is_cf ? resolve_bucket_attn_batched_carry(r, kChunkRows)
                                                 : resolve_bucket_attn_batched(r, kChunkRows, l);
            if (!ka) return false;
            const int fi = (l == 2) ? 0 : (l == 8 ? 1 : (l == 14 ? 2 : -1));

            for (int c = 0; c < 8; ++c) {
                const auto & mr = mb.meta_chunks[(size_t) c][(size_t) std::clamp(lspec.ratio, 0, 2)];
                std::map<std::string, mc_io_tensor> in_a = {
                    { "residual",       { ptr_off(mb.residual.ptr,   (size_t) c * c_res_b),  c_res_b  } },
                    { "incoming_pre",   { ptr_off(mb.mhc_pre_a.ptr,  (size_t) c * c_pre_b),  c_pre_b  } },
                    { "prev_branch",    { ptr_off(mb.ar_recv.ptr,    (size_t) c * c_full_b), c_full_b } },
                    { "prev_post",      { ptr_off(mb.mhc_post_a.ptr, (size_t) c * c_pre_b),  c_pre_b  } },
                    { "prev_comb",      { ptr_off(mb.mhc_comb_a.ptr, (size_t) c * c_comb_b), c_comb_b } },
                    { "positions",      { mr.positions.ptr, c_i32_b } },
                    { "cos",            { mr.cos.ptr, c_rot_b } },
                    { "sin",            { mr.sin.ptr, c_rot_b } },
                    { "swa_base",       { mr.swa_base.ptr, c_i32_b } },
                    { "swa_write_dest", { mr.swa_write_dest.ptr, c_i32_b } },
                    { "swa",            { ka_p.layers[l].swa.ptr, ka_p.layers[l].swa.bytes } },
                    { "swa_scale",      { ka_p.layers[l].swa_scale.ptr, ka_p.layers[l].swa_scale.bytes } },
                    { "main_base",      { mr.main_base.ptr, c_i32_b } },
                    { "pair_a_idx",     { mr.pair_a_idx.ptr, c_i32_b } },
                    { "pair_b_idx",     { mr.pair_b_idx.ptr, c_i32_b } },
                    { "main_write_dest",{ mr.main_write_dest.ptr, c_i32_b } },
                    { "ccos",           { mr.ccos.ptr, c_rot_b } },
                    { "csin",           { mr.csin.ptr, c_rot_b } },
                    { "tmp_q",          { mb.tmp_q.ptr, mb.tmp_q.bytes } },
                };
                if (ka_p.layers[l].main.ptr) {
                    in_a["main"]          = { ka_p.layers[l].main.ptr, ka_p.layers[l].main.bytes };
                    in_a["main_scale"]    = { ka_p.layers[l].main_scale.ptr, ka_p.layers[l].main_scale.bytes };
                    in_a["valid_lengths"] = { mr.valid_lengths.ptr, c_i32_b };
                    in_a["selected"]      = { ptr_off(mb.selected.ptr, (size_t) c * c_sel_b), c_sel_b };
                    in_a["blocks"]        = { ptr_off(mb.blocks.ptr,   (size_t) c * c_blk_b), c_blk_b };
                    in_a["block_counts"]  = { mr.block_counts.ptr, c_i32_b };
                }
                if (ka_p.layers[l].index.ptr) {
                    in_a["index"]       = { ka_p.layers[l].index.ptr, ka_p.layers[l].index.bytes };
                    in_a["index_scale"] = { ka_p.layers[l].index_scale.ptr, ka_p.layers[l].index_scale.bytes };
                }
                if (is_cf && fi >= 0 && ka_p.layers[l].carry_pool.ptr) {
                    in_a["carry_pool"]   = { ka_p.layers[l].carry_pool.ptr, ka_p.layers[l].carry_pool.bytes };
                    in_a["verify_carry"] = { mb.verify_carry[(size_t) fi].ptr, (size_t) kChunkRows * DSV41_CARRY_ROW_BYTES };
                }
                if (rw) {
                    for (const auto & [wn, wb] : rw->attn[l]) {
                        if (wb.ptr) in_a[wn] = { wb.ptr, wb.bytes };
                    }
                    if (macro_attn_tp4_ && shard_world() > 1) {
                        for (const auto & [wn, wb] : rw->attn_tp4[l]) {
                            if (wb.ptr) in_a[wn] = { wb.ptr, wb.bytes };
                        }
                    }
                }
                std::map<std::string, mc_io_tensor> out_a = {
                    { "residual_out", { ptr_off(mb.residual_alt.ptr, (size_t) c * c_res_b),  c_res_b  } },
                    { "next_pre",     { ptr_off(mb.mhc_pre_b.ptr,    (size_t) c * c_pre_b),  c_pre_b  } },
                    { "partial",      { ptr_off(mb.attn_full.ptr,    (size_t) c * c_full_b), c_full_b } },
                    { "post",         { ptr_off(mb.mhc_post_b.ptr,   (size_t) c * c_pre_b),  c_pre_b  } },
                    { "comb",         { ptr_off(mb.mhc_comb_b.ptr,   (size_t) c * c_comb_b), c_comb_b } },
                    { "swa",          { ka_p.layers[l].swa.ptr, ka_p.layers[l].swa.bytes } },
                    { "swa_scale",    { ka_p.layers[l].swa_scale.ptr, ka_p.layers[l].swa_scale.bytes } },
                    { "tmp_q",        { mb.tmp_q.ptr, mb.tmp_q.bytes } },
                };
                if (ka_p.layers[l].main.ptr) {
                    out_a["main"]       = { ka_p.layers[l].main.ptr, ka_p.layers[l].main.bytes };
                    out_a["main_scale"] = { ka_p.layers[l].main_scale.ptr, ka_p.layers[l].main_scale.bytes };
                    out_a["selected"]   = { ptr_off(mb.selected.ptr, (size_t) c * c_sel_b), c_sel_b };
                    out_a["blocks"]     = { ptr_off(mb.blocks.ptr,   (size_t) c * c_blk_b), c_blk_b };
                }
                if (ka_p.layers[l].index.ptr) {
                    out_a["index"]       = { ka_p.layers[l].index.ptr, ka_p.layers[l].index.bytes };
                    out_a["index_scale"] = { ka_p.layers[l].index_scale.ptr, ka_p.layers[l].index_scale.bytes };
                }
                if (is_cf && fi >= 0) {
                    out_a["verify_carry"] = { mb.verify_carry[(size_t) fi].ptr, (size_t) kChunkRows * DSV41_CARRY_ROW_BYTES };
                }
                if (!dsv41_bind_named_io(*ka, in_a, out_a, ls.attn_chunks[(size_t) c], 0)) {
                    std::fprintf(stderr, "[dsv41] ERROR: macro2048 attn bind failed rank=%d layer=%d chunk=%d\n", r, l, c);
                    std::fflush(stderr);
                    return false;
                }
            }

            std::map<std::string, mc_io_tensor> in_m = {
                { "residual",     { mb.residual_alt.ptr, m_res_b  } },
                { "incoming_pre", { mb.mhc_pre_b.ptr,    m_pre_b  } },
                { "prev_branch",  { mb.attn_full.ptr,    m_full_b } },
                { "prev_post",    { mb.mhc_post_b.ptr,   m_pre_b  } },
                { "prev_comb",    { mb.mhc_comb_b.ptr,   m_comb_b } },
                { "valid",        { mb.valid_mask.ptr,   (size_t) kMacroRows } },
                { "tmp_x",        { mb.tmp_x.ptr,        m_full_b } },
            };
            if (rw) {
                for (const auto & [wn, wb] : rw->moe[l]) {
                    if (wb.ptr) in_m[wn] = { wb.ptr, wb.bytes };
                }
            }
            const std::map<std::string, mc_io_tensor> out_m = {
                { "residual_out", { mb.residual.ptr,  m_res_b  } },
                { "next_pre",     { mb.mhc_pre_a.ptr, m_pre_b  } },
                { "partial",      { mb.ar_recv.ptr,   m_full_b } },
                { "post",         { mb.mhc_post_a.ptr, m_pre_b } },
                { "comb",         { mb.mhc_comb_a.ptr, m_comb_b } },
                { "tmp_x",        { mb.tmp_x.ptr,     m_full_b } },
            };
            if (!dsv41_bind_named_io(*km, in_m, out_m, ls.moe, 0)) {
                std::fprintf(stderr, "[dsv41] ERROR: macro2048 moe bind failed rank=%d layer=%d\n", r, l);
                std::fflush(stderr);
                return false;
            }
            if (macro_attn_tp4_ && shard_world() > 1) {
                ls.attn_ar_send  = mb.attn_full.ptr;
                ls.attn_ar_recv  = mb.attn_full.ptr;
                ls.attn_ar_count = (size_t) kMacroRows * (size_t) cfg_.hidden;
            }
            const bool moe_nl_fused = km->neulink_fused && rt_.shmem_active() && shard_world() > 1;
            ls.ar_send  = moe_nl_fused ? nullptr : mb.ar_recv.ptr;
            ls.ar_recv  = moe_nl_fused ? nullptr : mb.ar_recv.ptr;
            ls.ar_count = moe_nl_fused ? 0u : ((size_t) kMacroRows * (size_t) cfg_.hidden);
            if (rt_.shmem_active() && shard_world() > 1 && macro_attn_tp4_) {
                const mc_kernel_handle * k_even = resolve_neulink_add(r, kMacroRows, false);
                const mc_kernel_handle * k_odd  = moe_nl_fused ? nullptr : resolve_neulink_add(r, kMacroRows, true);
                if (k_even && (moe_nl_fused || k_odd)) {
                    if (!bind_neulink_add_call(r, k_even, mb.attn_full.ptr, m_full_b, ls.neulink_attn_ar) ||
                        (k_odd && !bind_neulink_add_call(r, k_odd, mb.ar_recv.ptr, m_full_b, ls.neulink_moe_ar))) {
                        std::fprintf(stderr, "[dsv41] ERROR: macro2048 neulink_add bind failed rank=%d layer=%d\n", r, l);
                        return false;
                    }
                }
            }
        }
        plan.ced_ready = false;
        if (const mc_kernel_handle * k_ced = resolved_[(size_t) r].ced_l20_kv_write) {
            bool ced_ok = (ka_p.layers[20].main.ptr != nullptr && ka_p.layers[20].index.ptr != nullptr);
            for (int c = 0; c < 8 && ced_ok; ++c) {
                const auto & mr = mb.meta_chunks[(size_t) c][1]; // Layer 20 ratio=1
                std::map<std::string, mc_io_tensor> in_c = {
                    { "residual",        { ptr_off(mb.residual.ptr,   (size_t) c * c_res_b),  c_res_b  } },
                    { "incoming_pre",    { ptr_off(mb.mhc_pre_a.ptr,  (size_t) c * c_pre_b),  c_pre_b  } },
                    { "prev_branch",     { ptr_off(mb.ar_recv.ptr,    (size_t) c * c_full_b), c_full_b } },
                    { "prev_post",       { ptr_off(mb.mhc_post_a.ptr, (size_t) c * c_pre_b),  c_pre_b  } },
                    { "prev_comb",       { ptr_off(mb.mhc_comb_a.ptr, (size_t) c * c_comb_b), c_comb_b } },
                    { "pair_a_idx",      { mr.pair_a_idx.ptr, c_i32_b } },
                    { "pair_b_idx",      { mr.pair_b_idx.ptr, c_i32_b } },
                    { "main_write_dest", { mr.main_write_dest.ptr, c_i32_b } },
                    { "ccos",            { mr.ccos.ptr, c_rot_b } },
                    { "csin",            { mr.csin.ptr, c_rot_b } },
                    { "main",            { ka_p.layers[20].main.ptr, ka_p.layers[20].main.bytes } },
                    { "main_scale",      { ka_p.layers[20].main_scale.ptr, ka_p.layers[20].main_scale.bytes } },
                    { "index",           { ka_p.layers[20].index.ptr, ka_p.layers[20].index.bytes } },
                    { "index_scale",     { ka_p.layers[20].index_scale.ptr, ka_p.layers[20].index_scale.bytes } },
                };
                if (rw) {
                    for (const auto & [wn, wb] : rw->attn[20]) {
                        if (wb.ptr) in_c[wn] = { wb.ptr, wb.bytes };
                    }
                }
                const std::map<std::string, mc_io_tensor> out_c = {
                    { "residual_out", { ptr_off(mb.residual_alt.ptr, (size_t) c * c_res_b),  c_res_b  } },
                    { "next_pre",     { ptr_off(mb.mhc_pre_b.ptr,    (size_t) c * c_pre_b),  c_pre_b  } },
                    { "post",         { ptr_off(mb.mhc_post_b.ptr,   (size_t) c * c_pre_b),  c_pre_b  } },
                    { "comb",         { ptr_off(mb.mhc_comb_b.ptr,   (size_t) c * c_comb_b), c_comb_b } },
                    { "main",         { ka_p.layers[20].main.ptr, ka_p.layers[20].main.bytes } },
                    { "main_scale",   { ka_p.layers[20].main_scale.ptr, ka_p.layers[20].main_scale.bytes } },
                    { "index",        { ka_p.layers[20].index.ptr, ka_p.layers[20].index.bytes } },
                    { "index_scale",  { ka_p.layers[20].index_scale.ptr, ka_p.layers[20].index_scale.bytes } },
                };
                if (!dsv41_bind_named_io(*k_ced, in_c, out_c, plan.ced_l20_chunks[(size_t) c], 0)) {
                    std::fprintf(stderr, "[dsv41] WARN: macro2048 ced_l20 bind failed rank=%d chunk=%d (disabling CED 20L)\n", r, c);
                    std::fflush(stderr);
                    ced_ok = false;
                }
            }
            plan.ced_ready = ced_ok;
        }
        plan.ready = true;
    }
    return true;
}

bool dsv41_rank_engine::run_macro_prefill_2048_all_ranks_slot(int                   slot_id,
                                                              int                   start_pos,
                                                              const uint16_t *      emb_2048_bf16,
                                                              int                   context_len,
                                                              comm_group &          comm,
                                                              multichip_scheduler & sched,
                                                              bool                  in_graph_comm,
                                                              bool                  ced_enc_only) {
    if (mp_active()) return mp_->run_macro_prefill_2048_all_ranks_slot(slot_id, start_pos, emb_2048_bf16, context_len, in_graph_comm, ced_enc_only);
    if (!macro_prefill_2048_ready() || !emb_2048_bf16) return false;
    if (macro_2048_plans_.empty() || !macro_2048_plans_[0].ready) {
        if (!build_macro_2048_exec_plan()) return false;
    }
    constexpr int kMacroRows = 2048;
    constexpr int kChunkRows = 256;
    const int     sl         = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    const int     kv_max_b   = (!kv_all_.empty() && kv_all_[0].max_bucket > 0) ? kv_all_[0].max_bucket : 256;

    ensure_rope_tables(std::max(context_len, start_pos + kMacroRows) + 64);

    // Prepare 2048-row Layer-0 mHC inputs + 8x256 chunk metadata on host
    const size_t          h         = (size_t) cfg_.hidden;
    const size_t          row_bytes = h * sizeof(uint16_t);
    std::vector<uint16_t> res4((size_t) kMacroRows * DSV41_HC_STREAMS * h);
    for (int t = 0; t < kMacroRows; ++t) {
        const uint16_t * src = emb_2048_bf16 + (size_t) t * h;
        for (int s = 0; s < DSV41_HC_STREAMS; ++s) {
            std::memcpy(res4.data() + ((size_t) t * DSV41_HC_STREAMS + (size_t) s) * h, src, row_bytes);
        }
    }
    std::vector<uint16_t> l00_branch((size_t) kMacroRows * h, 0);
    std::vector<float>    l00_post((size_t) kMacroRows * DSV41_HC_STREAMS, 0.0f);
    std::vector<float>    l00_pre((size_t) kMacroRows * DSV41_HC_STREAMS, 0.0f);
    std::vector<float>    l00_comb((size_t) kMacroRows * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
    for (int t = 0; t < kMacroRows; ++t) {
        l00_pre[(size_t) t * DSV41_HC_STREAMS] = 1.0f;
        for (int d = 0; d < DSV41_HC_STREAMS; ++d) {
            l00_comb[((size_t) t * DSV41_HC_STREAMS + (size_t) d) * DSV41_HC_STREAMS + (size_t) d] = 1.0f;
        }
    }

    struct chunk_host_meta {
        dsv41_batched_attn_meta           meta;
        std::array<std::vector<float>, 3> hcos, hsin, hccos, hcsin;
    };
    std::array<chunk_host_meta, 8> cmeta;
    for (int c = 0; c < 8; ++c) {
        const std::vector<dsv41_batched_seq_item> it = { { sl, start_pos + c * kChunkRows, kChunkRows, 0 } };
        cmeta[(size_t) c].meta = dsv41_build_batched_attn_meta(it, kChunkRows, context_len, kv_max_b, true, kv_all_[0].total_slots);
        for (int ratio = 0; ratio <= 2; ++ratio) {
            auto & hc = cmeta[(size_t) c].hcos[(size_t) ratio];
            auto & hs = cmeta[(size_t) c].hsin[(size_t) ratio];
            hc.resize((size_t) kChunkRows * 32u);
            hs.resize((size_t) kChunkRows * 32u);
            for (int t = 0; t < kChunkRows; ++t) {
                const int p = std::clamp(cmeta[(size_t) c].meta.positions[(size_t) t], 0, rope_max_pos_ - 1);
                std::memcpy(hc.data() + (size_t) t * 32u, rope_cos_tbl_[(size_t) ratio].data() + (size_t) p * 32u, 32u * sizeof(float));
                std::memcpy(hs.data() + (size_t) t * 32u, rope_sin_tbl_[(size_t) ratio].data() + (size_t) p * 32u, 32u * sizeof(float));
            }
            if (ratio > 0) {
                const auto & rm = cmeta[(size_t) c].meta.ratio_meta[(size_t) ratio];
                auto & hcc = cmeta[(size_t) c].hccos[(size_t) ratio];
                auto & hcs = cmeta[(size_t) c].hcsin[(size_t) ratio];
                hcc.resize((size_t) rm.n_pairs * 32u);
                hcs.resize((size_t) rm.n_pairs * 32u);
                for (int m = 0; m < rm.n_pairs; ++m) {
                    const int cp = std::clamp(rm.pair_rope_pos[(size_t) m], 0, rope_max_pos_ - 1);
                    std::memcpy(hcc.data() + (size_t) m * 32u, rope_cos_tbl_[(size_t) ratio].data() + (size_t) cp * 32u, 32u * sizeof(float));
                    std::memcpy(hcs.data() + (size_t) m * 32u, rope_sin_tbl_[(size_t) ratio].data() + (size_t) cp * 32u, 32u * sizeof(float));
                }
            }
        }
    }

    std::atomic<bool> all_ok{ true };
    sched.run_ranks([&](int rank) {
        rt_.bind_thread(rank);
        comm.reset_step_counters(rank);
        auto &       mb   = macro_2048_bufs_[(size_t) rank];
        const auto & plan = macro_2048_plans_[(size_t) rank];
        uint16_t *   ar_h = ar_host_ptr(rank);

        // Parallel H2D upload of 2048-row embeddings + L00 mHC + 8x256 chunk metadata
        rt_.memcpy_h2d(rank, mb.residual.ptr,   res4.data(),       res4.size() * sizeof(uint16_t), false);
        rt_.memcpy_h2d(rank, mb.ar_recv.ptr,    l00_branch.data(), l00_branch.size() * sizeof(uint16_t), false);
        rt_.memcpy_h2d(rank, mb.mhc_post_a.ptr, l00_post.data(),   l00_post.size() * sizeof(float), false);
        rt_.memcpy_h2d(rank, mb.mhc_pre_a.ptr,  l00_pre.data(),    l00_pre.size() * sizeof(float), false);
        rt_.memcpy_h2d(rank, mb.mhc_comb_a.ptr, l00_comb.data(),   l00_comb.size() * sizeof(float), false);
        for (int c = 0; c < 8; ++c) {
            const auto & cm = cmeta[(size_t) c];
            for (int ratio = 0; ratio <= 2; ++ratio) {
                auto & mr = mb.meta_chunks[(size_t) c][(size_t) ratio];
                rt_.memcpy_h2d(rank, mr.positions.ptr,      cm.meta.positions.data(),      cm.meta.positions.size() * sizeof(int32_t), false);
                rt_.memcpy_h2d(rank, mr.swa_base.ptr,       cm.meta.swa_base.data(),       cm.meta.swa_base.size() * sizeof(int32_t), false);
                rt_.memcpy_h2d(rank, mr.swa_write_dest.ptr, cm.meta.swa_write_dest.data(), cm.meta.swa_write_dest.size() * sizeof(int32_t), false);
                rt_.memcpy_h2d(rank, mr.cos.ptr,            cm.hcos[(size_t) ratio].data(), cm.hcos[(size_t) ratio].size() * sizeof(float), false);
                rt_.memcpy_h2d(rank, mr.sin.ptr,            cm.hsin[(size_t) ratio].data(), cm.hsin[(size_t) ratio].size() * sizeof(float), false);
                if (ratio > 0) {
                    const auto & rm = cm.meta.ratio_meta[(size_t) ratio];
                    rt_.memcpy_h2d(rank, mr.main_base.ptr,       rm.main_base.data(),       rm.main_base.size() * sizeof(int32_t), false);
                    rt_.memcpy_h2d(rank, mr.valid_lengths.ptr,   rm.valid_lengths.data(),   rm.valid_lengths.size() * sizeof(int32_t), false);
                    rt_.memcpy_h2d(rank, mr.block_counts.ptr,    rm.block_counts.data(),    rm.block_counts.size() * sizeof(int32_t), false);
                    rt_.memcpy_h2d(rank, mr.pair_a_idx.ptr,      rm.pair_a_idx.data(),      rm.pair_a_idx.size() * sizeof(int32_t), false);
                    rt_.memcpy_h2d(rank, mr.pair_b_idx.ptr,      rm.pair_b_idx.data(),      rm.pair_b_idx.size() * sizeof(int32_t), false);
                    rt_.memcpy_h2d(rank, mr.main_write_dest.ptr, rm.main_write_dest.data(), rm.main_write_dest.size() * sizeof(int32_t), false);
                    rt_.memcpy_h2d(rank, mr.ccos.ptr,            cm.hccos[(size_t) ratio].data(), cm.hccos[(size_t) ratio].size() * sizeof(float), false);
                    rt_.memcpy_h2d(rank, mr.csin.ptr,            cm.hcsin[(size_t) ratio].data(), cm.hcsin[(size_t) ratio].size() * sizeof(float), false);
                }
            }
        }

        // Layer-by-layer decoupled Macro-Prefill:
        //   8x256 Attention (TP=4 or Replicated) -> 1x2048 MoE (EP=4) -> C2C or L3-hot pinned 8x2.6MB AllReduce
        if (kv_all_[(size_t) rank].allocated && kv_all_[(size_t) rank].sb_swa_scale[0].ptr) {
            auto & ka_s = kv_all_[(size_t) rank];
            for (int sl_i = 0; sl_i < DSV41_LAYERS; ++sl_i) {
                int idx_in = 0;
                const int g = dsv41_find_sb_group(sl_i, idx_in);
                if (g < 0 || idx_in == 0) continue;
                auto & e = ka_s.layers[sl_i];
                uint8_t * packed_p = static_cast<uint8_t *>(ka_s.sb_swa_scale[(size_t) g].ptr) + (size_t) idx_in * e.swa_scale.bytes;
                if (e.swa_scale.ptr && e.swa_scale.ptr != packed_p) {
                    rt_.memcpy_d2d(rank, e.swa_scale.ptr, packed_p, e.swa_scale.bytes, cfg_.async_stream);
                }
            }
        }
        uint16_t * const ar_tile = mb.ar_pinned ? static_cast<uint16_t *>(mb.ar_pinned) : ar_h;
        const bool do_ced_20l = ced_enc_only && plan.ced_ready;
        const int  n_run_l    = do_ced_20l ? 20 : DSV41_LAYERS;
        for (int l = 0; l < n_run_l; ++l) {
            const auto & ls = plan.layers[(size_t) l];
            auto do_macro_ar = [&](const void * s_buf, void * r_buf, size_t cnt) {
                if (rt_.kind() == mc_backend_kind::AXCL &&
                    rt_.ccl_allreduce_bf16(rank, s_buf, r_buf, cnt, false)) {
                    return;
                }
                const size_t tile_elems = cnt / 8u;
                const size_t tile_bytes = tile_elems * sizeof(uint16_t);
                rt_.sync(rank);
                for (size_t ci = 0; ci < 8u; ++ci) {
                    const void * s_ptr = static_cast<const uint8_t *>(s_buf) + ci * tile_bytes;
                    void *       r_ptr = static_cast<uint8_t *>(r_buf) + ci * tile_bytes;
                    rt_.memcpy_d2h(rank, ar_tile, s_ptr, tile_bytes, false);
                    comm.all_reduce_sum_bf16(rank, ar_tile, tile_elems);
                    rt_.memcpy_h2d(rank, r_ptr, ar_tile, tile_bytes, false);
                }
            };
            for (int c = 0; c < 8; ++c) {
                const auto & ac = ls.attn_chunks[(size_t) c];
                if (!rt_.execute_raw(*ac.handle, ac.group, ac.inputs.data(), ac.inputs.size(),
                                     ac.outputs.data(), ac.outputs.size(), cfg_.async_stream)) {
                    std::fprintf(stderr, "[dsv41] ERROR: macro2048 attn failed rank=%d layer=%d chunk=%d\n", rank, l, c);
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            if (!in_graph_comm && (comm.world() > 1 || shard_world() > 1) && ls.attn_ar_count > 0 && ls.attn_ar_send && ls.attn_ar_recv) {
                if (ls.neulink_attn_ar.handle) {
                    if (!rt_.execute_raw(*ls.neulink_attn_ar.handle, ls.neulink_attn_ar.group,
                                         ls.neulink_attn_ar.inputs.data(), ls.neulink_attn_ar.inputs.size(),
                                         ls.neulink_attn_ar.outputs.data(), ls.neulink_attn_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        std::fprintf(stderr, "[dsv41] ERROR: macro2048 neulink_add_even failed rank=%d layer=%d\n", rank, l);
                        std::fflush(stderr);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else {
                    do_macro_ar(ls.attn_ar_send, ls.attn_ar_recv, ls.attn_ar_count);
                }
            }
            if (!rt_.execute_raw(*ls.moe.handle, ls.moe.group, ls.moe.inputs.data(), ls.moe.inputs.size(),
                                 ls.moe.outputs.data(), ls.moe.outputs.size(), cfg_.async_stream)) {
                std::fprintf(stderr, "[dsv41] ERROR: macro2048 moe failed rank=%d layer=%d\n", rank, l);
                std::fflush(stderr);
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            if (!in_graph_comm && (comm.world() > 1 || shard_world() > 1) && ls.ar_count > 0 && ls.ar_send && ls.ar_recv) {
                if (ls.neulink_moe_ar.handle) {
                    if (!rt_.execute_raw(*ls.neulink_moe_ar.handle, ls.neulink_moe_ar.group,
                                         ls.neulink_moe_ar.inputs.data(), ls.neulink_moe_ar.inputs.size(),
                                         ls.neulink_moe_ar.outputs.data(), ls.neulink_moe_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        std::fprintf(stderr, "[dsv41] ERROR: macro2048 neulink_add_odd failed rank=%d layer=%d\n", rank, l);
                        std::fflush(stderr);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else {
                    do_macro_ar(ls.ar_send, ls.ar_recv, ls.ar_count);
                }
            }
            // Fence per layer in macro2048 so long-context (128K/256K) chunks never backlog >10 tasks or trigger AXCCL peer timeout (0x80315b20).
            if (cfg_.async_stream) {
                if (!rt_.sync(rank)) {
                    std::fprintf(stderr, "[dsv41] ERROR: macro2048 layer sync failed rank=%d layer=%d\n", rank, l);
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        }
        if (do_ced_20l) {
            for (int c = 0; c < 8; ++c) {
                const auto & cc = plan.ced_l20_chunks[(size_t) c];
                if (!rt_.execute_raw(*cc.handle, cc.group, cc.inputs.data(), cc.inputs.size(),
                                     cc.outputs.data(), cc.outputs.size(), cfg_.async_stream)) {
                    std::fprintf(stderr, "[dsv41] ERROR: macro2048 ced_l20 failed rank=%d chunk=%d\n", rank, c);
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            if (cfg_.async_stream) {
                if (!rt_.sync(rank)) {
                    std::fprintf(stderr, "[dsv41] ERROR: macro2048 ced_l20 sync failed rank=%d\n", rank);
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        }
        if (kv_all_[(size_t) rank].allocated && kv_all_[(size_t) rank].sb_swa_scale[0].ptr) {
            auto & ka_s = kv_all_[(size_t) rank];
            for (int sl_i = 0; sl_i < DSV41_LAYERS; ++sl_i) {
                int idx_in = 0;
                const int g = dsv41_find_sb_group(sl_i, idx_in);
                if (g < 0 || idx_in == 0) continue;
                auto & e = ka_s.layers[sl_i];
                uint8_t * packed_p = static_cast<uint8_t *>(ka_s.sb_swa_scale[(size_t) g].ptr) + (size_t) idx_in * e.swa_scale.bytes;
                if (e.swa_scale.ptr && e.swa_scale.ptr != packed_p) {
                    rt_.memcpy_d2d(rank, packed_p, e.swa_scale.ptr, e.swa_scale.bytes, cfg_.async_stream);
                }
            }
        }
        // Fence NPU compute stream before staging chunk-7 last row (255) verify_carry -> slot_verify_carry_
        rt_.sync(rank);
        if (!slot_verify_carry_.empty()) {
            for (int fi = 0; fi < 3; ++fi) {
                const uint8_t * src = static_cast<const uint8_t *>(mb.verify_carry[(size_t) fi].ptr) +
                                      (size_t) (kChunkRows - 1) * DSV41_CARRY_ROW_BYTES;
                uint8_t * dst = static_cast<uint8_t *>(slot_verify_carry_[(size_t) rank][(size_t) sl][(size_t) fi].ptr);
                rt_.memcpy_d2d(rank, dst, src, DSV41_CARRY_ROW_BYTES, /*async=*/false);
            }
        }
    });
    if (!all_ok.load(std::memory_order_acquire)) return false;

    slot_carry_state_[(size_t) sl].valid         = true;
    slot_carry_state_[(size_t) sl].base_pos      = start_pos + kMacroRows - 1;
    slot_carry_state_[(size_t) sl].n_rows        = 1;
    slot_carry_state_[(size_t) sl].committed_pos = -1;

    return true;
}




}  // namespace axera
