// Axera NPU backend: DeepSeek-V4.1-Flash 4-chip TP4+EP4 + CED + DSpark planner and executor.
#include "dsv41_plan.h"
#include <mutex>

#include <algorithm>
#include <cmath>
#include <cstring>
#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)))
#include <immintrin.h>
#endif
#include <future>
#include <unordered_map>
#include <cassert>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

namespace axera {

dsv41_layer_spec dsv41_describe_layer(int layer) {
    dsv41_layer_spec s;
    s.layer         = layer;
    s.has_engram    = (layer == 1 || layer == 14);
    s.is_dspark_tap = (layer >= 37 && layer <= 39);
    if (layer < 2) {
        s.mode = dsv41_layer_mode::SWA;
        return s;
    }
    if (layer < 20) {
        s.ratio = 2;
        if (layer == 2 || layer == 8 || layer == 14) {
            s.mode             = dsv41_layer_mode::FULL;
            s.kv_source        = layer;
            s.selection_source = layer;
        } else {
            s.mode             = dsv41_layer_mode::REUSE_R2;
            s.kv_source        = layer < 8 ? 2 : (layer < 14 ? 8 : 14);
            s.selection_source = s.kv_source;
        }
        return s;
    }
    s.ratio     = 1;
    s.kv_source = 20;
    if (layer == 20) {
        s.mode             = dsv41_layer_mode::PUBLISH;
        s.selection_source = 20;
    } else if (layer == 24 || layer == 28 || layer == 32 || layer == 36) {
        s.mode             = dsv41_layer_mode::REINDEX;
        s.selection_source = layer;
    } else {
        s.mode             = dsv41_layer_mode::REUSE_R1;
        s.selection_source = layer < 24 ? 20 : (layer < 28 ? 24 : (layer < 32 ? 28 : (layer < 36 ? 32 : 36)));
    }
    return s;
}

const char * dsv41_layer_role_prefix(dsv41_layer_mode mode) {
    switch (mode) {
        case dsv41_layer_mode::SWA:      return "attn_swa";
        case dsv41_layer_mode::FULL:     return "attn_full";
        case dsv41_layer_mode::REUSE_R2: return "attn_reuse_r2";
        case dsv41_layer_mode::PUBLISH:  return "attn_publish";
        case dsv41_layer_mode::REINDEX:  return "attn_reindex";
        case dsv41_layer_mode::REUSE_R1: return "attn_reuse_r1";
    }
    return "attn_swa";
}

dsv41_ced_plan dsv41_plan_prefill(int n_tokens, bool enable_ced, int replay_rows) {
    dsv41_ced_plan p;
    p.n_tokens  = std::max(0, n_tokens);
    p.enc_waves = (p.n_tokens + DSV41_PREFILL_WAVE_ROWS - 1) / DSV41_PREFILL_WAVE_ROWS;
    if (enable_ced && p.n_tokens > replay_rows) {
        p.use_ced       = true;
        p.replay_rows   = replay_rows;
        p.replay_offset = p.n_tokens - replay_rows;
        p.dec_waves     = (p.replay_rows + DSV41_PREFILL_WAVE_ROWS - 1) / DSV41_PREFILL_WAVE_ROWS;
    } else {
        p.use_ced       = false;
        p.replay_rows   = p.n_tokens;
        p.replay_offset = 0;
        p.dec_waves     = p.enc_waves;
    }
    // Each executed (layer, wave) runs 1 Attention AllGather + 1 MoE AllReduce = 2 collectives.
    // CED projection between layer 19 and 20 adds 1 AllGather per encoder wave (when CED active).
    const uint64_t enc_coll = (uint64_t) 20 * (uint64_t) p.enc_waves * 2ULL;
    const uint64_t ced_coll = p.use_ced ? (uint64_t) p.enc_waves : 0ULL;
    const uint64_t dec_coll = (uint64_t) 20 * (uint64_t) p.dec_waves * 2ULL;
    p.expected_collectives  = enc_coll + ced_coll + dec_coll;
    return p;
}

void dsv41_dspark_state::commit_verify(int accepted, int n_verify) {
    assert(accepted >= 1 && accepted <= n_verify);
    committed_pos += accepted;
    carry_pending  = ((committed_pos & 1) != 0);
    if (n_verify > 1) {
        ++rounds;
        total_accepted += accepted;
        if (rounds >= min_gate_rounds) {
            const float avg_tau = (float) total_accepted / (float) rounds;
            if (avg_tau < close_tau) {
                dspark_active = false;
            }
        }
    }
}

void dsv41_dspark_state::commit_ngram_tokens(const int32_t * tokens, int accepted) {
    for (int i = 0; i < accepted; ++i) {
        ngram_hist[0] = ngram_hist[1];
        ngram_hist[1] = ngram_hist[2];
        ngram_hist[2] = tokens[i];
    }
}

void dsv41_dspark_state::reset(int64_t pos) {
    committed_pos  = pos;
    carry_pending  = ((pos & 1) != 0);
    dspark_active  = true;
    rounds         = 0;
    total_accepted = 0;
    ngram_hist[0] = ngram_hist[1] = ngram_hist[2] = 0;
}

static inline uint64_t dsv41_mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

dsv41_engram_coalesced dsv41_coalesce_engram_hashes(int layer,
                                                    const int32_t * token_ids,
                                                    const int32_t * prev3_per_token,
                                                    int n_tokens,
                                                    const uint8_t * valid_mask) {
    dsv41_engram_coalesced out;
    out.layer    = layer;
    out.n_tokens = n_tokens;
    out.gather_idx.assign((size_t) n_tokens * DSV41_ENGRAM_FEATURES, 0);
    const uint64_t table_n = (layer == 1) ? DSV41_ENGRAM_TABLE_L1 : DSV41_ENGRAM_TABLE_L14;
    std::unordered_map<uint32_t, uint32_t> dedup;
    dedup.reserve((size_t) n_tokens * DSV41_ENGRAM_FEATURES);
    for (int t = 0; t < n_tokens; ++t) {
        if (valid_mask && !valid_mask[t]) continue;
        const int32_t t0 = token_ids[t];
        const int32_t p1 = prev3_per_token[t * 3 + 2];
        const int32_t p2 = prev3_per_token[t * 3 + 1];
        const int32_t p3 = prev3_per_token[t * 3 + 0];
        const uint64_t ng[3] = {
            dsv41_mix64((uint64_t) (uint32_t) p1 ^ ((uint64_t) (uint32_t) t0 << 32)),
            dsv41_mix64((uint64_t) (uint32_t) p2 ^ dsv41_mix64((uint64_t) (uint32_t) p1 ^ ((uint64_t) (uint32_t) t0 << 32))),
            dsv41_mix64((uint64_t) (uint32_t) p3 ^ dsv41_mix64((uint64_t) (uint32_t) p2 ^ dsv41_mix64((uint64_t) (uint32_t) p1 ^ ((uint64_t) (uint32_t) t0 << 32)))),
        };
        for (int ord = 0; ord < 3; ++ord) {
            for (int h = 0; h < 8; ++h) {
                const uint64_t seed = ((uint64_t) layer << 8) | (uint64_t) (ord * 8 + h);
                const uint32_t row  = (uint32_t) (dsv41_mix64(ng[ord] ^ (seed * 0x9e3779b97f4a7c15ULL)) % table_n);
                auto [it, inserted] = dedup.emplace(row, (uint32_t) out.unique_rows.size());
                if (inserted) out.unique_rows.push_back(row);
                out.gather_idx[(size_t) t * DSV41_ENGRAM_FEATURES + (size_t) (ord * 8 + h)] = it->second;
                ++out.raw_lookups;
            }
        }
    }
    return out;
}

vocab_shard_top1 dsv41_reduce_vocab_top1(const vocab_shard_top1 * rank_top1, int world) {
    vocab_shard_top1 best = rank_top1[0];
    for (int r = 1; r < world; ++r) {
        if (rank_top1[r].val > best.val) {
            best = rank_top1[r];
        }
    }
    return best;
}

dsv41_run_summary dsv41_execute_prefill(comm_group & comm,
                                        multichip_scheduler & sched,
                                        const dsv41_ced_plan & plan,
                                        int wave_rows,
                                        int hidden,
                                        const dsv41_step_ops & ops) {
    const int    W          = comm.world();
    const int    local_rows = std::max(1, wave_rows / W);
    const size_t shard_n    = (size_t) local_rows * (size_t) hidden;
    const size_t full_n     = (size_t) W * shard_n;

    // Double-buffered per-rank staging for dual-wave overlap (2 slots per rank).
    std::vector<std::vector<uint16_t>> local_buf((size_t) W * 2, std::vector<uint16_t>(shard_n, 0));
    std::vector<std::vector<uint16_t>> full_buf((size_t) W * 2, std::vector<uint16_t>(full_n, 0));
    std::vector<std::vector<uint16_t>> moe_buf((size_t) W * 2, std::vector<uint16_t>(full_n, 0));

    sched.run_ranks([&](int r) { comm.reset_step_counters(r); });

    auto run_stage_layers = [&](int l_beg, int l_end, int n_waves) {
        for (int l = l_beg; l < l_end; ++l) {
            // Attention stage (overlapped across waves when sched.config().async_overlap && n_waves >= 2)
            sched.run_pipelined_waves(
                n_waves,
                [&](int r, int w) {
                    const size_t slot = (size_t) r * 2 + (size_t) (w & 1);
                    ops.attn(r, l, w, local_buf[slot].data());
                },
                [&](int r, int w) {
                    const size_t slot = (size_t) r * 2 + (size_t) (w & 1);
                    comm.all_gather(r, local_buf[slot].data(), full_buf[slot].data(), shard_n * sizeof(uint16_t));
                });
            // MoE stage
            sched.run_pipelined_waves(
                n_waves,
                [&](int r, int w) {
                    const size_t slot = (size_t) r * 2 + (size_t) (w & 1);
                    ops.moe(r, l, w, full_buf[slot].data(), moe_buf[slot].data());
                },
                [&](int r, int w) {
                    const size_t slot = (size_t) r * 2 + (size_t) (w & 1);
                    comm.all_reduce_sum_bf16(r, moe_buf[slot].data(), full_n);
                });
        }
    };

    // 1. Encoder layers 0..19 across all prompt waves
    run_stage_layers(0, 20, plan.enc_waves);

    // 2. CED layer-19 -> layer-20 global KV projection when prompt exceeds replay window
    if (plan.use_ced) {
        sched.run_ranks([&](int r) {
            for (int w = 0; w < plan.enc_waves; ++w) {
                if (ops.ced_project) ops.ced_project(r, w);
                comm.all_gather(r, local_buf[(size_t) r * 2].data(), full_buf[(size_t) r * 2].data(),
                                shard_n * sizeof(uint16_t));
            }
        });
    }

    // 3. Decoder layers 20..39 across replay waves only (saves 44-47% on long prompts)
    run_stage_layers(20, DSV41_LAYERS, plan.dec_waves);

    sched.run_ranks([&](int r) { comm.commit(r, plan.expected_collectives); });

    return {
        plan.expected_collectives,
        DSV41_LAYERS,
        plan.enc_waves + plan.dec_waves,
        plan.use_ced,
    };
}

dsv41_run_summary dsv41_execute_verify_step(comm_group & comm,
                                            multichip_scheduler & sched,
                                            int n_verify,
                                            int hidden,
                                            const dsv41_step_ops & ops,
                                            bool run_dspark_draft) {
    const int    W          = comm.world();
    const int    local_rows = std::max(1, (n_verify + W - 1) / W);
    const size_t shard_n    = (size_t) local_rows * (size_t) hidden;
    const size_t full_n     = (size_t) W * shard_n;
    const int    n_layers   = DSV41_LAYERS + (run_dspark_draft ? DSV41_DSPARK_LAYERS : 0);
    const bool   skip_ag    = (ops.attn_mode == dsv41_attn_parallel_mode::REPLICATED_NO_COMM);
    const uint64_t expected = skip_ag ? (uint64_t) n_layers : (uint64_t) n_layers * 2ULL;

    std::atomic<bool> eng_l1_done{ !ops.engram_prefetch };
    std::atomic<bool> eng_l14_done{ !ops.engram_prefetch };
    if (ops.engram_prefetch) {
        sched.enqueue_bg([&]() { ops.engram_prefetch(1); eng_l1_done.store(true, std::memory_order_release); });
        sched.enqueue_bg([&]() { ops.engram_prefetch(14); eng_l14_done.store(true, std::memory_order_release); });
    }

    // Single persistent SPMD dispatch with thread_local buffers (0 per-step heap allocs) & async Engram overlap.
    sched.run_ranks([&](int r) {
        thread_local std::vector<uint16_t> local_buf, full_buf, moe_buf;
        if (!skip_ag && local_buf.size() < shard_n) local_buf.assign(shard_n, 0);
        if (full_buf.size() < full_n) full_buf.assign(full_n, 0);
        if (moe_buf.size() < full_n)  moe_buf.assign(full_n, 0);
        comm.reset_step_counters(r);
        for (int l = 0; l < n_layers; ++l) {
            if (l == 1)  while (!eng_l1_done.load(std::memory_order_acquire))  std::this_thread::yield();
            if (l == 14) while (!eng_l14_done.load(std::memory_order_acquire)) std::this_thread::yield();
            if ((l == 1 || l == 14) && ops.engram_apply) ops.engram_apply(r, l, 0);
            if (skip_ag) {
                ops.attn(r, l, 0, full_buf.data());
            } else if (ops.attn_mode == dsv41_attn_parallel_mode::TP4_ALLREDUCE) {
                ops.attn(r, l, 0, full_buf.data());
                comm.all_reduce_sum_bf16(r, full_buf.data(), full_n);
            } else {
                ops.attn(r, l, 0, local_buf.data());
                comm.all_gather(r, local_buf.data(), full_buf.data(), shard_n * sizeof(uint16_t));
            }
            ops.moe(r, l, 0, full_buf.data(), moe_buf.data());
            comm.all_reduce_sum_bf16(r, moe_buf.data(), full_n);
        }
        if (ops.sync_rank) ops.sync_rank(r);
        comm.commit(r, expected);
    });
    if (ops.engram_prefetch) sched.wait_bg();

    return { expected, n_layers, 1, false };
}

dsv41_run_summary dsv41_execute_pingpong_decode(comm_group & comm,
                                                multichip_scheduler & sched,
                                                int n_microbatches,
                                                int rows_per_mb,
                                                int hidden,
                                                const dsv41_step_ops & ops,
                                                bool run_dspark_draft) {
    const int      W        = comm.world();
    const int      n_mb     = std::max(1, n_microbatches);
    const size_t   full_n   = (size_t) std::max(1, rows_per_mb) * (size_t) hidden;
    const int      n_layers = DSV41_LAYERS + (run_dspark_draft ? DSV41_DSPARK_LAYERS : 0);
    const uint64_t expected = (uint64_t) n_layers * (uint64_t) n_mb;

    // 2 ping-pong buffer slots per rank so compute(slot w) overlaps comm(slot w-1) without race.
    std::vector<std::vector<uint16_t>> attn_buf((size_t) W * 2, std::vector<uint16_t>(full_n, 0));
    std::vector<std::vector<uint16_t>> moe_buf((size_t) W * 2, std::vector<uint16_t>(full_n, 0));

    sched.run_ranks([&](int r) { comm.reset_step_counters(r); });
    for (int l = 0; l < n_layers; ++l) {
        sched.run_pipelined_waves(
            n_mb,
            [&](int r, int mb) {
                const size_t slot = (size_t) r * 2 + (size_t) (mb & 1);
                // Replicated full-T Attention -> MoE directly on same device stream (0 Attention AllGather).
                ops.attn(r, l, mb, attn_buf[slot].data());
                ops.moe(r, l, mb, attn_buf[slot].data(), moe_buf[slot].data());
            },
            [&](int r, int mb) {
                const size_t slot = (size_t) r * 2 + (size_t) (mb & 1);
                comm.all_reduce_sum_bf16(r, moe_buf[slot].data(), full_n);
            });
    }
    sched.run_ranks([&](int r) {
        if (ops.sync_rank) ops.sync_rank(r);
        comm.commit(r, expected);
    });
    return { expected, n_layers, n_mb, false };
}

const char * dsv41_dispatch_mode_name(dsv41_dispatch_mode mode) {
    switch (mode) {
        case dsv41_dispatch_mode::SP4_SINGLE: return "sp4_single";
        case dsv41_dispatch_mode::DP4_1SLOT:  return "dp4_1slot";
        case dsv41_dispatch_mode::DP4_2SLOT:  return "dp4_2slot";
    }
    return "sp4_single";
}

int dsv41_snap_moe_batch_rows(int rows) {
    if (rows <= 4)  return 4;
    if (rows <= 8)  return 8;
    if (rows <= 16) return 16;
    if (rows <= 20) return 20;
    if (rows <= 24) return 24;
    if (rows <= 32) return 32;
    return 40;
}

int dsv41_snap_prefill_moe_rows(int rows) {
    if (rows <= 64)  return 64;
    if (rows <= 128) return 128;
    if (rows <= 256) return 256;
    if (rows <= 512) return 512;
    return DSV41_PREFILL_WAVE_ROWS;
}

const char * dsv41_moe_role_for_rows(int rows, bool is_prefill) {
    if (is_prefill) {
        switch (dsv41_snap_prefill_moe_rows(rows)) {
            case 64:  return "moe_pre64";
            case 128: return "moe_pre128";
            case 256: return "moe_pre256";
            case 512: return "moe_pre512";
            default:  return "moe_pre";
        }
    }
    const int snapped = dsv41_snap_moe_batch_rows(rows);
    switch (snapped) {
        case 4:  return "moe_ver4";
        case 8:  return "moe_batch8";
        case 16: return "moe_batch16";
        case 20: return "moe_batch20";
        case 24: return "moe_batch24";
        case 32: return "moe_batch32";
        default: return "moe_batch40";
    }
}

std::vector<dsv41_req_desc> dsv41_select_affinity_batch(const std::vector<dsv41_req_desc> & queue, int max_batch) {
    if ((int) queue.size() <= max_batch || max_batch <= 0) {
        return queue;
    }
    // Count group sizes; group requests by descending affinity-cluster size (preserving FIFO inside each group).
    std::vector<std::pair<uint64_t, int>> counts;
    for (const auto & r : queue) {
        auto it = std::find_if(counts.begin(), counts.end(),
                               [&](const auto & kv) { return kv.first == r.affinity_group; });
        if (it == counts.end()) counts.push_back({ r.affinity_group, 1 });
        else it->second += 1;
    }
    std::stable_sort(counts.begin(), counts.end(),
                     [](const auto & a, const auto & b) { return a.second > b.second; });

    std::vector<dsv41_req_desc> out;
    out.reserve((size_t) max_batch);
    for (const auto & [grp, _] : counts) {
        for (const auto & r : queue) {
            if (r.affinity_group == grp) {
                out.push_back(r);
                if ((int) out.size() == max_batch) return out;
            }
        }
    }
    return out;
}

static inline float jaccard_mask64(uint64_t a, uint64_t b) {
    const uint64_t u = a | b;
    if (u == 0) return 0.0f;
    return (float) __builtin_popcountll(a & b) / (float) __builtin_popcountll(u);
}

std::vector<dsv41_req_desc> dsv41_select_expert_affinity_batch(const std::vector<dsv41_req_desc> & queue, int max_batch) {
    if ((int) queue.size() <= max_batch || max_batch <= 0) return queue;
    std::vector<uint8_t> used(queue.size(), 0);
    std::vector<dsv41_req_desc> out;
    out.reserve((size_t) max_batch);
    // Anchor on oldest request (FIFO fairness), greedily pair highest Jaccard expert-bitmap overlap.
    used[0] = 1;
    out.push_back(queue[0]);
    uint64_t cluster_mask = queue[0].expert_mask;
    while ((int) out.size() < max_batch) {
        int   best_i   = -1;
        float best_sim = -1.0f;
        for (size_t i = 0; i < queue.size(); ++i) {
            if (used[i]) continue;
            const float sim = jaccard_mask64(cluster_mask, queue[i].expert_mask);
            if (sim > best_sim) {
                best_sim = sim;
                best_i   = (int) i;
            }
        }
        if (best_i < 0) break;
        used[(size_t) best_i] = 1;
        out.push_back(queue[(size_t) best_i]);
        cluster_mask |= queue[(size_t) best_i].expert_mask;
    }
    return out;
}

dsv41_slot_pool::dsv41_slot_pool(int world, int max_slots, int kv_pages_total)
    : world_(std::max(1, world)),
      max_slots_(std::clamp(max_slots, 1, DSV41_MAX_SLOTS)),
      pages_per_slot_(kv_pages_total > 0 ? std::max(1, kv_pages_total / std::max(1, max_slots_)) : 0),
      slots_((size_t) max_slots_) {
    for (int i = 0; i < max_slots_; ++i) {
        slots_[i].kv_page_base = i * pages_per_slot_;
    }
}

dsv41_slot_entry * dsv41_slot_pool::find(int32_t seq_id) {
    for (auto & s : slots_) {
        if (s.active && s.seq_id == seq_id) return &s;
    }
    return nullptr;
}

int dsv41_slot_pool::active_count() const {
    int n = 0;
    for (const auto & s : slots_) {
        if (s.active) ++n;
    }
    return n;
}

int dsv41_slot_pool::rank_slot_count(int rank) const {
    int n = 0;
    for (const auto & s : slots_) {
        if (s.active && s.owner_rank == rank) ++n;
    }
    return n;
}

int64_t dsv41_slot_pool::rank_ctx_load(int rank) const {
    int64_t sum = 0;
    for (const auto & s : slots_) {
        if (s.active && s.owner_rank == rank) sum += s.ctx_len;
    }
    return sum;
}

dsv41_slot_entry & dsv41_slot_pool::allocate_or_get(int32_t seq_id, int64_t est_ctx_len) {
    if (dsv41_slot_entry * existing = find(seq_id)) {
        if (est_ctx_len > existing->ctx_len) existing->ctx_len = est_ctx_len;
        return *existing;
    }

    // Weighted load-balanced rank placement:
    // Primary key: fewest active slots on rank (ensures 1:1 at B=4 and 2:2:2:2 at B=8).
    // Secondary key: lowest cumulative ctx_len (prevents two 64K requests colliding on one chip).
    int     best_rank  = 0;
    int     best_cnt   = 1 << 30;
    int64_t best_load  = (1LL << 60);
    for (int r = 0; r < world_; ++r) {
        const int     cnt  = rank_slot_count(r);
        const int64_t load = rank_ctx_load(r);
        if (cnt < best_cnt || (cnt == best_cnt && load < best_load)) {
            best_rank = r;
            best_cnt  = cnt;
            best_load = load;
        }
    }

    for (auto & s : slots_) {
        if (!s.active) {
            s.active     = true;
            s.seq_id     = seq_id;
            s.owner_rank = best_rank;
            s.ctx_len    = est_ctx_len;
            s.tx.reset(est_ctx_len);
            return s;
        }
    }
    // Slot table saturated: reuse slot 0 deterministically.
    slots_[0].active     = true;
    slots_[0].seq_id     = seq_id;
    slots_[0].owner_rank = best_rank;
    slots_[0].ctx_len    = est_ctx_len;
    slots_[0].tx.reset(est_ctx_len);
    return slots_[0];
}

void dsv41_slot_pool::release_seq(int32_t seq_id) {
    for (auto & s : slots_) {
        if (s.active && s.seq_id == seq_id) {
            s.active  = false;
            s.seq_id  = -1;
            s.ctx_len = 0;
            s.tx.reset(0);
            return;
        }
    }
}

dsv41_batch_plan dsv41_slot_pool::build_batch_plan(const std::vector<dsv41_req_desc> & reqs, bool run_dspark_draft) {
    dsv41_batch_plan bp;
    bp.world       = world_;
    bp.active_reqs = (int) reqs.size();

    if (reqs.empty()) {
        return bp;
    }

    // Ensure every request in this step has a load-balanced owner rank.
    int max_tok_req = 1;
    for (const auto & r : reqs) {
        auto & slot = allocate_or_get(r.seq_id, r.ctx_len);
        const int eff_tok = slot.tx.dspark_active ? r.n_tokens : 1;
        if (eff_tok > max_tok_req) max_tok_req = eff_tok;
    }

    if (bp.active_reqs == 1 || world_ == 1) {
        bp.mode                = dsv41_dispatch_mode::SP4_SINGLE;
        bp.slots_per_rank      = 1;
        bp.slot_width          = std::min(max_tok_req, DSV41_DSPARK_BLOCK_SIZE);
        bp.local_rows_per_rank = std::max(1, (bp.slot_width + world_ - 1) / world_);
        bp.merged_moe_rows     = dsv41_snap_moe_batch_rows(bp.slot_width);
        bp.rank_slot_seqs.assign((size_t) world_, reqs[0].seq_id);
        bp.valid_mask.assign((size_t) bp.merged_moe_rows, 0);
        for (int t = 0; t < std::min(reqs[0].n_tokens, bp.merged_moe_rows); ++t) bp.valid_mask[t] = 1;
        const int n_layers      = DSV41_LAYERS + (run_dspark_draft ? DSV41_DSPARK_LAYERS : 0);
        bp.expected_collectives = (uint64_t) n_layers * 2ULL;
        return bp;
    }

    // Count max active slots assigned to any single rank in this batch.
    std::vector<std::vector<dsv41_req_desc>> per_rank((size_t) world_);
    int max_per_rank = 1;
    for (const auto & r : reqs) {
        dsv41_slot_entry * slot = find(r.seq_id);
        const int          rk   = slot ? slot->owner_rank : 0;
        per_rank[rk].push_back(r);
        if ((int) per_rank[rk].size() > max_per_rank) max_per_rank = (int) per_rank[rk].size();
    }

    bp.slots_per_rank      = std::min(max_per_rank, 2);
    bp.mode                = (bp.slots_per_rank <= 1) ? dsv41_dispatch_mode::DP4_1SLOT : dsv41_dispatch_mode::DP4_2SLOT;
    bp.slot_width          = std::clamp(max_tok_req, 1, DSV41_DSPARK_BLOCK_SIZE);
    bp.local_rows_per_rank = bp.slots_per_rank * bp.slot_width;
    bp.merged_moe_rows     = dsv41_snap_moe_batch_rows(world_ * bp.local_rows_per_rank);

    bp.rank_slot_seqs.assign((size_t) (world_ * bp.slots_per_rank), -1);
    bp.valid_mask.assign((size_t) bp.merged_moe_rows, 0);

    for (int r = 0; r < world_; ++r) {
        for (int s = 0; s < (int) per_rank[r].size() && s < bp.slots_per_rank; ++s) {
            const auto &       req   = per_rank[r][s];
            dsv41_slot_entry * entry = find(req.seq_id);
            bp.rank_slot_seqs[(size_t) (r * bp.slots_per_rank + s)] = req.seq_id;

            // Ragged verify / independent DSpark gate: gated-down slots keep valid=1 only on anchor row 0.
            const int live = (entry && !entry->tx.dspark_active) ? 1 : std::min(req.n_tokens, bp.slot_width);
            const int base = (r * bp.slots_per_rank + s) * bp.slot_width;
            for (int t = 0; t < live && (base + t) < bp.merged_moe_rows; ++t) {
                bp.valid_mask[(size_t) (base + t)] = 1;
            }
        }
    }

    const int n_layers      = DSV41_LAYERS + (run_dspark_draft ? DSV41_DSPARK_LAYERS : 0);
    bp.expected_collectives = (uint64_t) n_layers * 2ULL;  // 1 AllGather + 1 ReduceScatter per layer
    return bp;
}

void dsv41_slot_pool::update_accept_ema(int32_t seq_id, int accepted) {
    if (auto * e = find(seq_id)) {
        const float clamped = (float) std::max(1, std::min(5, accepted));
        e->ema_accept = 0.7f * e->ema_accept + 0.3f * clamped;
    }
}

void dsv41_slot_pool::update_expert_mask(int32_t seq_id, uint64_t mask) {
    if (auto * e = find(seq_id)) e->expert_mask = mask;
}

int dsv41_slot_pool::adaptive_dspark_width(int active_reqs) const {
    float sum = 0.0f;
    int   cnt = 0;
    for (const auto & s : slots_) {
        if (s.active) {
            sum += s.ema_accept;
            ++cnt;
        }
    }
    const float avg = (cnt > 0) ? (sum / (float) cnt) : 3.2f;
    if (avg < 1.25f) return 1;                             // high-entropy: skip wasted draft verify
    if (avg < 2.0f || (active_reqs >= 8 && avg < 2.5f)) return 3;
    if (avg >= 3.0f && active_reqs <= 8) return 5;         // high-accept: full DSpark-5
    return 4;
}

dsv41_mixed_step_plan dsv41_next_mixed_step(int pending_prefill_tokens,
                                            int active_decode_reqs,
                                            int chunk_budget,
                                            int decode_streak) {
    dsv41_mixed_step_plan p;
    p.decode_reqs = std::max(0, active_decode_reqs);
    if (pending_prefill_tokens <= 0) {
        p.is_prefill_chunk = false;
        return p;
    }
    // Interleave: if decode requests are active and haven't had a turn since last prefill chunk,
    // let 1 decode step run first so Decode TPOT never stalls behind a multi-second prompt.
    if (active_decode_reqs > 0 && decode_streak == 0) {
        p.is_prefill_chunk = false;
        p.remaining_prompt = pending_prefill_tokens;
        return p;
    }
    int raw_budget = chunk_budget;
    if (raw_budget <= 0) {
        // SLA-driven auto sizing: 2048 full-throughput when idle, 128/256 short chunk under live Decode.
        raw_budget = (active_decode_reqs == 0) ? 2048 : (active_decode_reqs >= 4 ? 128 : 256);
    } else if (active_decode_reqs > 0) {
        raw_budget = std::min(raw_budget, 512);
    }
    const int budget   = (raw_budget >= 1024) ? 2048 : dsv41_snap_prefill_moe_rows(std::max(64, raw_budget));
    const int take     = std::min(pending_prefill_tokens, budget);
    p.is_prefill_chunk = true;
    p.prefill_tokens   = take;
    p.remaining_prompt = pending_prefill_tokens - take;
    return p;
}

static inline void wait_flag(const std::atomic<bool> & flag) {
    while (!flag.load(std::memory_order_acquire)) std::this_thread::yield();
}

static inline void apply_engram_if_needed(int r, int l, const dsv41_step_ops & ops,
                                          const std::atomic<bool> & l1_done,
                                          const std::atomic<bool> & l14_done) {
    if (l == 1)  wait_flag(l1_done);
    if (l == 14) wait_flag(l14_done);
    if ((l == 1 || l == 14) && ops.engram_apply) ops.engram_apply(r, l, 0);
}

static dsv41_run_summary run_40l_step(
    multichip_scheduler & sched,
    int n_layers,
    const dsv41_step_ops & ops,
    const std::function<void(int, const std::atomic<bool> &, const std::atomic<bool> &)> & host_comm_body) {
    const uint64_t exp = (uint64_t) n_layers * 2ULL;
    std::atomic<bool> eng_l1_done{ !ops.engram_prefetch };
    std::atomic<bool> eng_l14_done{ !ops.engram_prefetch };
    if (ops.engram_prefetch) {
        sched.enqueue_bg([&]() { ops.engram_prefetch(1); eng_l1_done.store(true, std::memory_order_release); });
        sched.enqueue_bg([&]() { ops.engram_prefetch(14); eng_l14_done.store(true, std::memory_order_release); });
    }
    if (ops.device_side_comm) {
        sched.run_ranks([&](int r) {
            for (int l = 0; l < n_layers; ++l) {
                apply_engram_if_needed(r, l, ops, eng_l1_done, eng_l14_done);
                ops.attn(r, l, 0, nullptr);
                ops.moe(r, l, 0, nullptr, nullptr);
            }
            if (ops.sync_rank) ops.sync_rank(r);
        });
    } else {
        sched.run_ranks([&](int r) { host_comm_body(r, eng_l1_done, eng_l14_done); });
    }
    if (ops.engram_prefetch) sched.wait_bg();
    return { exp, n_layers, 1, false };
}

dsv41_run_summary dsv41_execute_dp4_step(comm_group & comm,
                                         multichip_scheduler & sched,
                                         const dsv41_batch_plan & bp,
                                         int hidden,
                                         const dsv41_step_ops & ops,
                                         bool run_dspark_draft) {
    const size_t   local_n  = (size_t) std::max(1, bp.local_rows_per_rank) * (size_t) hidden;
    const size_t   moe_n    = std::max((size_t) comm.world() * local_n, (size_t) bp.merged_moe_rows * (size_t) hidden);
    const int      n_layers = DSV41_LAYERS + (run_dspark_draft ? DSV41_DSPARK_LAYERS : 0);
    const uint64_t exp      = (uint64_t) n_layers * 2ULL;

    return run_40l_step(sched, n_layers, ops, [&](int r, const auto & l1_done, const auto & l14_done) {
        thread_local std::vector<uint16_t> local_in, full_attn, moe_part, local_out;
        if (local_in.size()  < local_n) local_in.assign(local_n, 0);
        if (full_attn.size() < moe_n)   full_attn.assign(moe_n, 0);
        if (moe_part.size()  < moe_n)   moe_part.assign(moe_n, 0);
        if (local_out.size() < local_n) local_out.assign(local_n, 0);
        comm.reset_step_counters(r);
        for (int l = 0; l < n_layers; ++l) {
            apply_engram_if_needed(r, l, ops, l1_done, l14_done);
            ops.attn(r, l, 0, local_in.data());
            comm.all_gather(r, local_in.data(), full_attn.data(), local_n * sizeof(uint16_t));
            ops.moe(r, l, 0, full_attn.data(), moe_part.data());
            comm.reduce_scatter_sum_bf16(r, moe_part.data(), local_out.data(), local_n);
        }
        if (ops.sync_rank) ops.sync_rank(r);
        comm.commit(r, exp);
    });
}

dsv41_run_summary dsv41_execute_tp4_step(comm_group & comm,
                                         multichip_scheduler & sched,
                                         int rows,
                                         int hidden,
                                         const dsv41_step_ops & ops,
                                         bool run_dspark_draft) {
    const size_t   full_n   = (size_t) std::max(1, rows) * (size_t) hidden;
    const int      n_layers = DSV41_LAYERS + (run_dspark_draft ? DSV41_DSPARK_LAYERS : 0);
    const uint64_t exp      = (uint64_t) n_layers * 2ULL;

    return run_40l_step(sched, n_layers, ops, [&](int r, const auto & l1_done, const auto & l14_done) {
        thread_local std::vector<uint16_t> attn_buf, moe_buf;
        if (attn_buf.size() < full_n) attn_buf.assign(full_n, 0);
        if (moe_buf.size()  < full_n) moe_buf.assign(full_n, 0);
        comm.reset_step_counters(r);
        for (int l = 0; l < n_layers; ++l) {
            apply_engram_if_needed(r, l, ops, l1_done, l14_done);
            ops.attn(r, l, 0, attn_buf.data());
            comm.all_reduce_sum_bf16(r, attn_buf.data(), full_n);
            ops.moe(r, l, 0, attn_buf.data(), moe_buf.data());
            comm.all_reduce_sum_bf16(r, moe_buf.data(), full_n);
        }
        if (ops.sync_rank) ops.sync_rank(r);
        comm.commit(r, exp);
    });
}

dsv41_tree_draft dsv41_build_binary_draft_tree(int32_t root_token,
                                               const std::vector<std::pair<int32_t, int32_t>> & branch_top2,
                                               int max_nodes) {
    dsv41_tree_draft t;
    t.token_ids.push_back(root_token);
    t.parents.push_back(-1);
    for (size_t p = 0; p < branch_top2.size() && p < t.token_ids.size() && (int) t.token_ids.size() < max_nodes; ++p) {
        t.token_ids.push_back(branch_top2[p].first);
        t.parents.push_back((int32_t) p);
        if ((int) t.token_ids.size() < max_nodes) {
            t.token_ids.push_back(branch_top2[p].second);
            t.parents.push_back((int32_t) p);
        }
    }
    return t;
}

dsv41_tree_verify_result dsv41_verify_draft_tree(const dsv41_tree_draft & tree,
                                                 const std::vector<int32_t> & target_argmax) {
    dsv41_tree_verify_result res;
    if (tree.token_ids.empty() || target_argmax.size() < tree.token_ids.size()) return res;
    int32_t cur = 0;
    res.accepted_nodes.push_back(0);
    res.accepted_tokens.push_back(tree.token_ids[0]);
    while (true) {
        const int32_t want = target_argmax[(size_t) cur];
        res.accepted_tokens.push_back(want);
        int32_t match = -1;
        for (int32_t i = cur + 1; i < (int32_t) tree.token_ids.size(); ++i) {
            if (tree.parents[(size_t) i] == cur && tree.token_ids[(size_t) i] == want) {
                match = i;
                break;
            }
        }
        if (match < 0) break;
        res.accepted_nodes.push_back(match);
        cur = match;
    }
    return res;
}

dsv41_run_summary dsv41_execute_dual_microbatch_step(comm_group & comm,
                                                     multichip_scheduler & sched,
                                                     int rows_per_mb,
                                                     int hidden,
                                                     const dsv41_step_ops & ops_a,
                                                     const dsv41_step_ops & ops_b,
                                                     bool run_dspark_draft) {
    const size_t   mb_n     = (size_t) std::max(1, rows_per_mb) * (size_t) hidden;
    const int      n_layers = DSV41_LAYERS + (run_dspark_draft ? DSV41_DSPARK_LAYERS : 0);
    // 2 microbatches x 2 collectives/layer (Attn AllReduce + MoE AllReduce)
    const uint64_t exp      = (uint64_t) n_layers * 4ULL;

    // 2 waves (0 = MB-A, 1 = MB-B) pipelined across all layers via persistent comm lane:
    // Compute: [Attn A] [Attn B] [MoE A]  [MoE B]
    // Comm:             [AR A  ] [AR B ]  [ARm A] [ARm B]
    const int n_stages = n_layers * 2;
    sched.run_pipelined_waves(
        2,
        [&](int r, int w) {
            if (w == 0) comm.reset_step_counters(r);
            const auto & ops = (w == 0) ? ops_a : ops_b;
            thread_local std::vector<uint16_t> attn_a, attn_b, moe_a, moe_b;
            auto & attn_buf = (w == 0) ? attn_a : attn_b;
            auto & moe_buf  = (w == 0) ? moe_a : moe_b;
            if (attn_buf.size() < mb_n) attn_buf.assign(mb_n, 0);
            if (moe_buf.size()  < mb_n) moe_buf.assign(mb_n, 0);
            for (int l = 0; l < n_layers; ++l) {
                ops.attn(r, l, w, ops.device_side_comm ? nullptr : attn_buf.data());
                ops.moe(r, l, w, ops.device_side_comm ? nullptr : attn_buf.data(),
                        ops.device_side_comm ? nullptr : moe_buf.data());
            }
            if (ops.sync_rank) ops.sync_rank(r);
        },
        [&](int r, int w) {
            const auto & ops = (w == 0) ? ops_a : ops_b;
            if (ops.device_side_comm) return;
            thread_local std::vector<uint16_t> comm_a, comm_b;
            auto & buf = (w == 0) ? comm_a : comm_b;
            if (buf.size() < mb_n) buf.assign(mb_n, 0);
            for (int l = 0; l < n_layers; ++l) {
                comm.all_reduce_sum_bf16(r, buf.data(), mb_n);
                comm.all_reduce_sum_bf16(r, buf.data(), mb_n);
            }
            if (w == 1) comm.commit(r, exp);
        });
    (void) n_stages;
    return { exp, n_layers, 2, false };
}

void dsv41_prefix_ced_cache::publish_l20(uint64_t prefix_hash, int32_t prefix_len, int32_t kv_page, int32_t idx_page) {
    for (auto & e : entries_) {
        if (e.prefix_hash == prefix_hash) {
            e.prefix_len   = prefix_len;
            e.l20_kv_page  = kv_page;
            e.l20_idx_page = idx_page;
            e.ref_count   += 1;
            return;
        }
    }
    entries_.push_back({ prefix_hash, prefix_len, kv_page, idx_page, 1 });
}

const dsv41_prefix_ced_entry * dsv41_prefix_ced_cache::lookup_reuse(uint64_t prefix_hash, int32_t prefix_len) {
    for (auto & e : entries_) {
        if (e.prefix_hash == prefix_hash && e.prefix_len == prefix_len) {
            e.ref_count += 1;
            return &e;
        }
    }
    return nullptr;
}

void dsv41_prefix_ced_cache::release(uint64_t prefix_hash) {
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->prefix_hash == prefix_hash) {
            if (--it->ref_count <= 0) entries_.erase(it);
            return;
        }
    }
}

static inline float apply_repeat_pen(float v, float rp) {
    if (rp == 1.0f) return v;
    return (v <= 0.0f) ? (v * rp) : (v / rp);
}

static inline bool topk_better(const dsv41_topk_item & a, const dsv41_topk_item & b) {
    return (a.logit != b.logit) ? (a.logit > b.logit) : (a.id < b.id);
}

std::vector<dsv41_topk_item> dsv41_fast_sparse_penalty_topk(const float * logits,
                                                            int32_t vocab_size,
                                                            int32_t top_k,
                                                            const int32_t * recent_ids,
                                                            int32_t n_recent,
                                                            float repeat_penalty,
                                                            int n_threads) {
    const int32_t k = std::clamp(top_k, 1, vocab_size);
    // Deduplicate sparse recent tokens (typically <= 64) once.
    std::vector<int32_t> pen_ids;
    if (recent_ids && n_recent > 0 && repeat_penalty != 1.0f) {
        pen_ids.assign(recent_ids, recent_ids + n_recent);
        std::sort(pen_ids.begin(), pen_ids.end());
        pen_ids.erase(std::unique(pen_ids.begin(), pen_ids.end()), pen_ids.end());
    }
    const int nt = std::clamp(n_threads, 1, 16);
    const int32_t keep = std::min(vocab_size, k + (int32_t) pen_ids.size());
    std::vector<std::vector<dsv41_topk_item>> local(nt);
    std::vector<std::thread> threads;
    threads.reserve((size_t) (nt - 1));

    auto scan_chunk = [&](int tid) {
        const int32_t lo = (int32_t) ((int64_t) vocab_size * tid / nt);
        const int32_t hi = (int32_t) ((int64_t) vocab_size * (tid + 1) / nt);
        auto & buf = local[(size_t) tid];
        buf.reserve((size_t) keep + 1);
        auto heap_cmp = [](const dsv41_topk_item & a, const dsv41_topk_item & b) { return topk_better(a, b); };
        for (int32_t id = lo; id < hi; ++id) {
            float v = logits[id];
            if (!pen_ids.empty() && std::binary_search(pen_ids.begin(), pen_ids.end(), id)) {
                v = apply_repeat_pen(v, repeat_penalty);
            }
            const dsv41_topk_item item{ v, id };
            if ((int32_t) buf.size() < keep) {
                buf.push_back(item);
                std::push_heap(buf.begin(), buf.end(), heap_cmp);
            } else if (topk_better(item, buf.front())) {
                std::pop_heap(buf.begin(), buf.end(), heap_cmp);
                buf.back() = item;
                std::push_heap(buf.begin(), buf.end(), heap_cmp);
            }
        }
    };
    for (int t = 1; t < nt; ++t) threads.emplace_back(scan_chunk, t);
    scan_chunk(0);
    for (auto & th : threads) th.join();

    std::vector<dsv41_topk_item> merged;
    merged.reserve((size_t) nt * (size_t) keep);
    for (auto & b : local) merged.insert(merged.end(), b.begin(), b.end());
    const size_t out_n = std::min<size_t>((size_t) k, merged.size());
    std::partial_sort(merged.begin(), merged.begin() + out_n, merged.end(), topk_better);
    merged.resize(out_n);
    return merged;
}


bool dsv41_tribucket_enabled() {
    return true;
}

bool dsv41_prefill_skip_tail_enabled() {
    return true;
}

bool dsv41_fast_pack_enabled() {
    return true;
}

int dsv41_load_threads() {
    if (const char * env = std::getenv("GGML_AXERA_LOAD_THREADS")) {
        const int v = std::atoi(env);
        if (v >= 1 && v <= 64) return v;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return std::clamp(hw > 0 ? static_cast<int>(hw) : 4, 1, 12);
}

int dsv41_bucket_index(int rows) {
    if (rows <= 8) return 0;
    if (rows <= 16) return 1;
    if (rows <= 32) return 2;
    if (rows <= 64) return 3;
    if (rows <= 128) return 4;
    return 5;
}

int dsv41_exact_bucket_index(int rows) {
    for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
        if (DSV41_BUCKET_ROWS[bi] == rows) return bi;
    }
    return dsv41_bucket_index(rows);
}

int dsv41_bucket_rows(int rows) {
    return DSV41_BUCKET_ROWS[dsv41_bucket_index(rows)];
}

dsv41_tribucket_plan dsv41_plan_tribucket_steps(int  start_pos,
                                                int  n_tokens,
                                                int  context_len,
                                                int  max_bucket,
                                                bool zero_replay_carry,
                                                int  max_final_bucket) {
    dsv41_tribucket_plan plan;
    plan.start_pos   = start_pos;
    plan.n_tokens    = n_tokens;
    plan.context_len = context_len;
    if (context_len <= 0 || start_pos < 0 || n_tokens <= 0 || start_pos + n_tokens > context_len) {
        plan.ok = false;
        return plan;
    }
    int cap = 32;
    if (max_bucket <= 8) cap = 8;
    else if (max_bucket <= 16) cap = 16;
    else if (max_bucket <= 32) cap = 32;
    else if (max_bucket <= 64) cap = 64;
    else if (max_bucket <= 128) cap = 128;
    else cap = 256;

    const int final_cap = (max_final_bucket > 0 && max_final_bucket < cap) ? max_final_bucket : cap;

    int cur_pos   = start_pos;
    int remaining = n_tokens;
    while (remaining > 0) {
        const int carry      = zero_replay_carry ? 0 : (cur_pos & 1);
        const int step_start = cur_pos - carry;
        const int max_new    = cap - carry;
        int       take       = std::min(remaining, max_new);
        if (take == remaining && carry + take > final_cap && remaining > (final_cap - carry)) {
            const int leave = std::max(1, std::min(final_cap - carry, 32));
            const int big   = remaining - leave;
            if (big > 0) {
                take = std::min(big, max_new);
            }
        }
        const int total_rows = carry + take;
        const int bi         = dsv41_bucket_index(total_rows);

        dsv41_tribucket_step st;
        st.start_pos      = step_start;
        st.valid_tokens   = take;
        st.replay_tokens  = carry;
        st.bucket_idx     = bi;
        st.bucket_rows    = DSV41_BUCKET_ROWS[bi];
        st.carry_replayed = (carry != 0);
        st.is_final_chunk = (take == remaining);
        plan.steps.push_back(st);

        cur_pos   += take;
        remaining -= take;
    }
    plan.end_pos           = cur_pos;
    plan.end_carry_pending = ((cur_pos & 1) != 0);
    plan.ok                = true;
    return plan;
}

namespace {

bool extract_json_string_after(const std::string & text, size_t start, const char * key, std::string & val, size_t limit) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t            pos = text.find(pat, start);
    if (pos == std::string::npos || pos >= limit) return false;
    pos = text.find(':', pos + pat.size());
    if (pos == std::string::npos || pos >= limit) return false;
    pos = text.find('"', pos + 1);
    if (pos == std::string::npos || pos >= limit) return false;
    const size_t end = text.find('"', pos + 1);
    if (end == std::string::npos || end >= limit) return false;
    val = text.substr(pos + 1, end - pos - 1);
    return true;
}

bool extract_json_bool_after(const std::string & text, size_t start, const char * key, bool & val, size_t limit) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t            pos = text.find(pat, start);
    if (pos == std::string::npos || pos >= limit) return false;
    pos = text.find(':', pos + pat.size());
    if (pos == std::string::npos || pos >= limit) return false;
    ++pos;
    while (pos < limit && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r')) {
        ++pos;
    }
    if (pos + 4 <= limit && text.compare(pos, 4, "true") == 0) {
        val = true;
        return true;
    }
    if (pos + 5 <= limit && text.compare(pos, 5, "false") == 0) {
        val = false;
        return true;
    }
    return false;
}

std::string map_attn_mode_suffix(const std::string & mode_val) {
    if (mode_val.rfind("swa_", 0) == 0) return "swa";
    if (mode_val.rfind("full_", 0) == 0) return "full";
    if (mode_val == "reuse_L03") return "reuse_r2";
    if (mode_val.rfind("publish_", 0) == 0) return "publish";
    if (mode_val == "reuse_L21") return "reuse_r1";
    if (mode_val.rfind("reindex_", 0) == 0) return "reindex";
    return {};
}

bool extract_json_int(const std::string & text, const char * key, int & val) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t            pos = text.find(pat);
    if (pos == std::string::npos) return false;
    pos = text.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r' || text[pos] == '[')) {
        ++pos;
    }
    if (pos >= text.size() || (text[pos] != '-' && (text[pos] < '0' || text[pos] > '9'))) return false;
    val = std::atoi(text.c_str() + pos);
    return true;
}

bool parse_kv_token(const std::string & entry_key, const std::string & field, std::string & out) {
    const std::string pat = field + "=";
    size_t            pos = 0;
    while (pos < entry_key.size()) {
        size_t next = entry_key.find('|', pos);
        if (next == std::string::npos) next = entry_key.size();
        if (next - pos >= pat.size() && entry_key.compare(pos, pat.size(), pat) == 0) {
            out = entry_key.substr(pos + pat.size(), next - pos - pat.size());
            return true;
        }
        pos = next + 1;
    }
    return false;
}

bool parse_rank_suffix(const std::string & k, const std::string & prefix, int & rank_out) {
    if (k.size() <= prefix.size() || k.compare(0, prefix.size(), prefix) != 0) return false;
    const std::string tail = k.substr(prefix.size());
    for (char c : tail) {
        if (c < '0' || c > '9') return false;
    }
    rank_out = std::atoi(tail.c_str());
    return true;
}

}  // namespace

bool dsv41_parse_aot_manifest_json(const std::string & json_text, int world, dsv41_aot_manifest & out) {
    out = {};
    if (world <= 0) world = 1;
    out.rank_roles.resize((size_t) world);
    out.rank_neulink_meta.resize((size_t) world);

    extract_json_int(json_text, "schema_version", out.schema_version);
    extract_json_int(json_text, "count", out.entry_count);
    extract_json_int(json_text, "contexts", out.context_len);
    extract_json_int(json_text, "slab", out.slab);
    out.dspark_v2 = (json_text.find("\"dspark_v2\": true") != std::string::npos) ||
                    (json_text.find("\"dspark_v2\":true") != std::string::npos);

    const size_t entries_key = json_text.find("\"entries\"");
    if (entries_key == std::string::npos) return false;
    const size_t entries_open = json_text.find('{', entries_key);
    if (entries_open == std::string::npos) return false;

    // Locate matching closing brace of "entries" object.
    int    depth       = 0;
    size_t entries_end = std::string::npos;
    for (size_t i = entries_open; i < json_text.size(); ++i) {
        if (json_text[i] == '{') ++depth;
        else if (json_text[i] == '}') {
            if (--depth == 0) {
                entries_end = i;
                break;
            }
        }
    }
    if (entries_end == std::string::npos) return false;

    size_t pos = entries_open + 1;
    while (pos < entries_end) {
        const size_t q0 = json_text.find("\"k=", pos);
        if (q0 == std::string::npos || q0 >= entries_end) break;
        const size_t q1 = json_text.find('"', q0 + 1);
        if (q1 == std::string::npos || q1 >= entries_end) break;
        const std::string entry_key = json_text.substr(q0 + 1, q1 - q0 - 1);

        const size_t obj_open = json_text.find('{', q1 + 1);
        if (obj_open == std::string::npos || obj_open >= entries_end) break;
        const size_t obj_close = json_text.find('}', obj_open + 1);
        if (obj_close == std::string::npos || obj_close > entries_end) break;

        std::string filename;
        if (extract_json_string_after(json_text, obj_open, "filename", filename, obj_close)) {
            dsv41_neulink_patch_meta nl_meta;
            bool                     is_nl_fused = false;
            if (extract_json_bool_after(json_text, obj_open, "neulink_fused", is_nl_fused, obj_close) && is_nl_fused) {
                nl_meta.neulink_fused = true;
                extract_json_string_after(json_text, obj_open, "neulink_parity", nl_meta.parity, obj_close);
                extract_json_string_after(json_text, obj_open, "neulink_sym_slot", nl_meta.sym_slot, obj_close);
                extract_json_string_after(json_text, obj_open, "patch_table", nl_meta.patch_table, obj_close);
            }
            auto record_nl_meta = [&](int rank_idx, const std::string & role_name, const std::string & fallback_parity) {
                if (!nl_meta.neulink_fused) return;
                dsv41_neulink_patch_meta m = nl_meta;
                if (m.parity.empty()) m.parity = fallback_parity;
                if (m.sym_slot.empty()) m.sym_slot = (m.parity == "both") ? "both" : ((m.parity == "odd") ? "moe" : "attn");
                if (rank_idx >= 0 && rank_idx < world) {
                    out.rank_neulink_meta[(size_t) rank_idx][role_name] = std::move(m);
                } else {
                    out.shared_neulink_meta[role_name] = std::move(m);
                }
                out.has_neulink_fused = true;
            };

            std::string k_val, t_val, mode_val;
            if (parse_kv_token(entry_key, "k", k_val) && parse_kv_token(entry_key, "T", t_val)) {
                const int rows = std::atoi(t_val.c_str());
                if (rows == 2048) {
                    int         rank = -1;
                    std::string parity_val;
                    if (parse_rank_suffix(k_val, "moe_prefill_opt_r", rank) && rank >= 0 && rank < world) {
                        out.rank_roles[(size_t) rank]["moe_t2048"] = filename;
                        record_nl_meta(rank, "moe_t2048", "odd");
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "neulink_add_r", rank) && rank >= 0 && rank < world &&
                               parse_kv_token(entry_key, "parity", parity_val) &&
                               (parity_val == "even" || parity_val == "odd")) {
                        const std::string role = "neulink_add_" + parity_val + "_t2048";
                        out.rank_roles[(size_t) rank][role] = filename;
                        record_nl_meta(rank, role, parity_val);
                        ++out.mapped_entries;
                    }
                } else if (rows == 5 || rows == 20 || rows == 40) {
                    const std::string tsfx = "_t" + std::to_string(rows);
                    int rank = -1;
                    if (parse_rank_suffix(k_val, "mtp_layer_fused_r", rank) && rank >= 0 && rank < world) {
                        const std::string role = "mtp_layer_fused" + tsfx;
                        out.rank_roles[(size_t) rank][role] = filename;
                        record_nl_meta(rank, role, "both");
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "mtp_batched_layer_fused_r", rank) && rank >= 0 && rank < world) {
                        const std::string role = "mtp_batched_layer_fused" + tsfx;
                        out.rank_roles[(size_t) rank][role] = filename;
                        record_nl_meta(rank, role, "both");
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "mtp_batched8_layer_fused_r", rank) && rank >= 0 && rank < world) {
                        const std::string role = "mtp_batched8_layer_fused" + tsfx;
                        out.rank_roles[(size_t) rank][role] = filename;
                        record_nl_meta(rank, role, "both");
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "mtp_head_mxfp8_r", rank) && rank >= 0 && rank < world) {
                        out.rank_roles[(size_t) rank]["mtp_head_mxfp8" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "mtp_head_fused_r", rank) && rank >= 0 && rank < world) {
                        out.rank_roles[(size_t) rank]["mtp_head_fused" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else if (k_val == "mtp_head_mxfp8") {
                        out.shared_roles["mtp_head_mxfp8" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else if (k_val == "mtp_head_fused") {
                        out.shared_roles["mtp_head_fused" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else {
                        out.optional_roles[entry_key] = filename;
                        ++out.optional_entries;
                    }
                } else if (rows == 1 || rows == 6 || rows == 8 || rows == 16 || rows == 32 || rows == 64 || rows == 128 || rows == 256) {
                    const std::string tsfx = "_t" + std::to_string(rows);
                    int               rank = -1;
                    std::string       parity_val;
                    if (k_val == "attention_opt" && parse_kv_token(entry_key, "mode", mode_val)) {
                        const std::string ms = map_attn_mode_suffix(mode_val);
                        if (!ms.empty()) {
                            const std::string role = "attn_" + ms + tsfx;
                            out.shared_roles[role] = filename;
                            record_nl_meta(-1, role, "even");
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "attention_opt_r", rank) &&
                               parse_kv_token(entry_key, "mode", mode_val)) {
                        const std::string ms = map_attn_mode_suffix(mode_val);
                        if (rank >= 0 && rank < world && !ms.empty()) {
                            const std::string role = "attn_" + ms + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "even");
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "moe_prefill_opt_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "moe" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "odd");
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "moe_opt_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "moe" + tsfx;
                            if (out.rank_roles[(size_t) rank].find(role) == out.rank_roles[(size_t) rank].end() ||
                                nl_meta.neulink_fused) {
                                out.rank_roles[(size_t) rank][role] = filename;
                                record_nl_meta(rank, role, "odd");
                            }
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "layer_fused_r", rank) &&
                               parse_kv_token(entry_key, "mode", mode_val)) {
                        const std::string ms = map_attn_mode_suffix(mode_val);
                        if (rank >= 0 && rank < world && !ms.empty()) {
                            const std::string role = "layer_fused_" + ms + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "both");
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "layer_fused_carry_r", rank) &&
                               parse_kv_token(entry_key, "mode", mode_val)) {
                        if (rank >= 0 && rank < world && mode_val.rfind("full_", 0) == 0) {
                            const std::string role = "layer_fused_carry_full" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "both");
                            out.has_batched_attn_carry = true;
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "neulink_add_even_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "neulink_add_even" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "even");
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "neulink_add_odd_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "neulink_add_odd" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "odd");
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "neulink_add_r", rank) &&
                               parse_kv_token(entry_key, "parity", parity_val) &&
                               (parity_val == "even" || parity_val == "odd")) {
                        if (rank >= 0 && rank < world) {
                            const std::string role = "neulink_add_" + parity_val + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, parity_val);
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "lm_head_fused_mxfp8_r", rank) ||
                               parse_rank_suffix(k_val, "lmh_mxfp8_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            out.rank_roles[(size_t) rank]["lm_head_fused_mxfp8" + tsfx] = filename;
                            out.has_mxfp8_lm_head = true;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "lm_head_fused_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            std::string prec_val;
                            parse_kv_token(entry_key, "prec", prec_val);
                            if (prec_val == "mxfp8") {
                                out.rank_roles[(size_t) rank]["lm_head_fused_mxfp8" + tsfx] = filename;
                                out.has_mxfp8_lm_head = true;
                            } else {
                                out.rank_roles[(size_t) rank]["lm_head_fused" + tsfx] = filename;
                            }
                            ++out.mapped_entries;
                        }
                    } else if ((k_val == "attention_batched_opt_carry" || k_val == "attention_prefill_opt_carry") &&
                               parse_kv_token(entry_key, "mode", mode_val)) {
                        if (mode_val.rfind("full_", 0) == 0) {
                            const std::string role = "attn_batched_carry_full" + tsfx;
                            out.shared_roles[role]    = filename;
                            record_nl_meta(-1, role, "even");
                            out.has_batched_attn_carry = true;
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if ((parse_rank_suffix(k_val, "attention_batched_opt_carry_r", rank) ||
                                parse_rank_suffix(k_val, "attention_prefill_opt_carry_r", rank)) &&
                               parse_kv_token(entry_key, "mode", mode_val)) {
                        if (rank >= 0 && rank < world && mode_val.rfind("full_", 0) == 0) {
                            const std::string role = "attn_batched_carry_full" + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "even");
                            out.has_batched_attn_carry = true;
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if ((k_val == "attention_batched_opt" || k_val == "attention_prefill_opt") &&
                               parse_kv_token(entry_key, "mode", mode_val)) {
                        const std::string ms = map_attn_mode_suffix(mode_val);
                        if (!ms.empty()) {
                            const std::string role = "attn_batched_" + ms + tsfx;
                            out.shared_roles[role] = filename;
                            record_nl_meta(-1, role, "even");
                            out.has_batched_attn   = true;
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if ((parse_rank_suffix(k_val, "attention_batched_opt_r", rank) ||
                                parse_rank_suffix(k_val, "attention_prefill_opt_r", rank)) &&
                               parse_kv_token(entry_key, "mode", mode_val)) {
                        const std::string ms = map_attn_mode_suffix(mode_val);
                        if (rank >= 0 && rank < world && !ms.empty()) {
                            const std::string role = "attn_batched_" + ms + tsfx;
                            out.rank_roles[(size_t) rank][role] = filename;
                            record_nl_meta(rank, role, "even");
                            out.has_batched_attn = true;
                            if (rows > out.max_bucket_rows) out.max_bucket_rows = rows;
                            ++out.mapped_entries;
                        }
                    } else if (k_val == "mtp_attn_batched8" || k_val == "dspark_mtp_attn_batched8_c4") {
                        out.shared_roles["dspark_mtp_attn_batched8" + tsfx] = filename;
                        out.has_batched_mtp8                                = true;
                        ++out.mapped_entries;
                    } else if (k_val == "mtp_attn_batched" || k_val == "dspark_mtp_attn_batched_c4") {
                        out.shared_roles["dspark_mtp_attn_batched" + tsfx] = filename;
                        out.has_batched_mtp                                = true;
                        ++out.mapped_entries;
                    } else if (k_val == "dspark_main_proj" || k_val == "dspark_main_proj_c4") {
                        out.shared_roles["dspark_main_proj" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else if (k_val == "dspark_mtp_attn_c4") {
                        out.shared_roles["dspark_mtp_attn" + tsfx] = filename;
                        ++out.mapped_entries;
                    } else if (parse_rank_suffix(k_val, "mtp_moe_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            out.rank_roles[(size_t) rank]["mtp_moe" + tsfx] = filename;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "mtp_head_mxfp8_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            out.rank_roles[(size_t) rank]["mtp_head_mxfp8" + tsfx] = filename;
                            ++out.mapped_entries;
                        }
                    } else if (parse_rank_suffix(k_val, "mtp_head_fused_r", rank)) {
                        if (rank >= 0 && rank < world) {
                            out.rank_roles[(size_t) rank]["mtp_head_fused" + tsfx] = filename;
                            ++out.mapped_entries;
                        }
                    } else if (k_val == "attention_opt_tree" && parse_kv_token(entry_key, "mode", mode_val)) {
                        std::string pfx;
                        if (mode_val.rfind("swa_", 0) == 0) pfx = "attn_tree_swa";
                        else if (mode_val.rfind("full_", 0) == 0) pfx = "attn_tree_full";
                        else if (mode_val == "reuse_L03") pfx = "attn_tree_reuse_r2";
                        else if (mode_val.rfind("publish_", 0) == 0) pfx = "attn_tree_publish";
                        else if (mode_val == "reuse_L21") pfx = "attn_tree_reuse_r1";
                        else if (mode_val.rfind("reindex_", 0) == 0) pfx = "attn_tree_reindex";
                        if (!pfx.empty()) {
                            out.optional_roles[pfx + tsfx] = filename;
                        } else {
                            out.optional_roles[entry_key] = filename;
                        }
                        ++out.optional_entries;
                    } else {
                        // Gracefully record/ignore extra optional entries (e.g. future spec-tree variants).
                        out.optional_roles[entry_key] = filename;
                        ++out.optional_entries;
                    }
                } else {
                    out.optional_roles[entry_key] = filename;
                    ++out.optional_entries;
                }
            } else {
                out.optional_roles[entry_key] = filename;
                ++out.optional_entries;
            }
        }
        pos = obj_close + 1;
    }

    return out.mapped_entries > 0;
}

dsv41_lm_head_fmt dsv41_resolve_lm_head_fmt_from_env() {
    if (const char * e = std::getenv("GGML_AXERA_LM_HEAD_FMT")) {
        if (std::strcmp(e, "mxfp8") == 0 || std::strcmp(e, "MXFP8") == 0) return dsv41_lm_head_fmt::MXFP8;
        if (std::strcmp(e, "bf16") == 0 || std::strcmp(e, "BF16") == 0) return dsv41_lm_head_fmt::BF16;
    }
    return dsv41_lm_head_fmt::AUTO;
}

dsv41_weight_precision dsv41_resolve_precision_from_env() {
    if (const char * e = std::getenv("GGML_AXERA_DSV41_PRECISION")) {
        if (std::strcmp(e, "mxfp4") == 0 || std::strcmp(e, "MXFP4") == 0) return dsv41_weight_precision::MXFP4;
        if (std::strcmp(e, "hybrid4") == 0 || std::strcmp(e, "HYBRID4") == 0) return dsv41_weight_precision::HYBRID4;
    }
    return dsv41_weight_precision::NATIVE;
}

bool dsv41_ngram_draft_enabled() {
    if (const char * e = std::getenv("GGML_AXERA_NGRAM_DRAFT")) {
        return std::atoi(e) != 0;
    }
    return true;
}

bool dsv41_dspark_draft_enabled() {
    const char * e = std::getenv("GGML_AXERA_DSPARK_DRAFT");
    if (!e || !e[0]) return true;
    return std::atoi(e) != 0;
}

bool dsv41_adaptive_draft_enabled() {
    return true;
}

std::array<int, 4> dsv41_parse_draft_k_table(const char * spec) {
    std::array<int, 4> tbl = { 5, 5, 3, 3 };
    if (!spec || !spec[0]) return tbl;
    const char * p   = spec;
    int          idx = 0;
    while (*p && idx < 4) {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (!*p) break;
        char * endp = nullptr;
        long   v    = std::strtol(p, &endp, 10);
        if (endp == p) break;
        tbl[(size_t) idx] = std::clamp((int) v, 0, DSV41_DSPARK_BLOCK_SIZE);
        ++idx;
        p = endp;
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    for (int i = idx; i < 4 && idx > 0; ++i) {
        tbl[(size_t) i] = tbl[(size_t) (idx - 1)];
    }
    return tbl;
}

int dsv41_adaptive_draft_k(int active_seqs, int user_n_max) {
    const int base_max = std::clamp(user_n_max, 0, DSV41_DSPARK_BLOCK_SIZE);
    constexpr std::array<int, 4> tbl = { 5, 5, 3, 3 };
    const int tier = (active_seqs <= 1) ? 0 : (active_seqs == 2 ? 1 : (active_seqs <= 4 ? 2 : 3));
    return std::min(base_max, tbl[(size_t) tier]);
}

bool dsv41_batched_attn_enabled() {
    return true;
}

bool dsv41_batched_mtp_enabled() {
    return true;
}

bool dsv41_zero_replay_carry_enabled() {
    return true;
}

bool dsv41_iso_zerocopy_enabled() {
    return true;
}

namespace {
std::mutex                    g_dspark_cb_mu;
dsv41_dspark_draft_callbacks  g_dspark_cbs;

int dspark_c_available() {
    std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
    if (!g_dspark_cbs.available || !g_dspark_cbs.user_data) return 0;
    return g_dspark_cbs.available(g_dspark_cbs.user_data);
}

int dspark_c_draft(int32_t seq_id, const int32_t * prompt_tokens, int32_t n_prompt,
                   int32_t anchor_token, int32_t anchor_pos, int32_t n_max, int32_t * out_drafts) {
    dsv41_dspark_draft_callbacks cbs;
    {
        std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
        cbs = g_dspark_cbs;
    }
    if (!cbs.draft || !cbs.user_data) return 0;
    return cbs.draft(cbs.user_data, seq_id, prompt_tokens, n_prompt, anchor_token, anchor_pos, n_max, out_drafts);
}

void dspark_c_on_accept(int32_t seq_id, int32_t n_accepted) {
    dsv41_dspark_draft_callbacks cbs;
    {
        std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
        cbs = g_dspark_cbs;
    }
    if (cbs.on_accept && cbs.user_data) {
        cbs.on_accept(cbs.user_data, seq_id, n_accepted);
    }
}

void dspark_c_on_reset(int32_t seq_id, int32_t pos_from) {
    dsv41_dspark_draft_callbacks cbs;
    {
        std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
        cbs = g_dspark_cbs;
    }
    if (cbs.on_reset && cbs.user_data) {
        cbs.on_reset(cbs.user_data, seq_id, pos_from);
    }
}

void dspark_c_draft_batch(int32_t n_seqs,
                          const int32_t * seq_ids,
                          const int32_t * const * prompt_tokens,
                          const int32_t * n_prompts,
                          const int32_t * anchor_tokens,
                          const int32_t * anchor_pos,
                          const int32_t * n_max_per_seq,
                          int32_t * const * out_drafts,
                          int32_t * out_n_drafts) {
    dsv41_dspark_draft_callbacks cbs;
    {
        std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
        cbs = g_dspark_cbs;
    }
    if (cbs.draft_batch && cbs.user_data) {
        cbs.draft_batch(cbs.user_data, n_seqs, seq_ids, prompt_tokens, n_prompts,
                        anchor_tokens, anchor_pos, n_max_per_seq, out_drafts, out_n_drafts);
        return;
    }
    if (!cbs.draft || !cbs.user_data || !out_n_drafts) return;
    for (int32_t i = 0; i < n_seqs; ++i) {
        out_n_drafts[i] = cbs.draft(cbs.user_data, seq_ids[i],
                                    prompt_tokens ? prompt_tokens[i] : nullptr,
                                    n_prompts ? n_prompts[i] : 0,
                                    anchor_tokens[i], anchor_pos[i],
                                    n_max_per_seq[i], out_drafts[i]);
    }
}

struct dsv41_dspark_c_vtable {
    int  (*available)(void);
    int  (*draft)(int32_t, const int32_t *, int32_t, int32_t, int32_t, int32_t, int32_t *);
    void (*on_accept)(int32_t, int32_t);
    void (*on_reset)(int32_t, int32_t);
    void (*draft_batch)(int32_t, const int32_t *, const int32_t * const *, const int32_t *,
                        const int32_t *, const int32_t *, const int32_t *,
                        int32_t * const *, int32_t *);
};
const dsv41_dspark_c_vtable g_dspark_c_api = {
    /* .available   = */ dspark_c_available,
    /* .draft       = */ dspark_c_draft,
    /* .on_accept   = */ dspark_c_on_accept,
    /* .on_reset    = */ dspark_c_on_reset,
    /* .draft_batch = */ dspark_c_draft_batch,
};
}  // namespace

void dsv41_register_dspark_draft_callbacks(const dsv41_dspark_draft_callbacks & cbs) {
    std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
    g_dspark_cbs = cbs;
}

void dsv41_unregister_dspark_draft_callbacks(void * user_data) {
    std::lock_guard<std::mutex> lk(g_dspark_cb_mu);
    if (g_dspark_cbs.user_data == user_data) {
        g_dspark_cbs = {};
    }
}

const void * dsv41_dspark_draft_c_api() {
    return &g_dspark_c_api;
}

int dsv41_kv_pool_capacity(int context_len, int max_bucket, int ratio) {
    const int eff_ratio  = std::max(1, ratio);
    if (context_len >= 65536 && (context_len & (context_len - 1)) == 0) {
        return std::max(8, context_len / eff_ratio);
    }
    const int compressed = std::max(1, (std::max(0, context_len) + std::max(0, max_bucket)) / eff_ratio);
    int       bits       = 0;
    int       v          = compressed - 1;
    while (v > 0) {
        ++bits;
        v >>= 1;
    }
    const int shift = std::max(3, bits);
    return 1 << shift;
}

dsv41_batched_attn_meta dsv41_build_batched_attn_meta(const std::vector<dsv41_batched_seq_item> & items,
                                                      int                                         bucket_rows,
                                                      int                                         context_len,
                                                      int                                         max_bucket,
                                                      bool                                        use_carry_pool) {
    dsv41_batched_attn_meta out;
    const int T         = std::max(1, bucket_rows);
    const int swa_trash = DSV41_MAX_SLOTS * DSV41_SWA_RING_SLOTS;  // 2048
    out.bucket_rows     = T;
    const int solo_sl = (items.size() == 1) ? std::clamp(items[0].slot_id, 0, DSV41_MAX_SLOTS - 1) : 0;
    out.positions.assign((size_t) T, 0);
    out.swa_base.assign((size_t) T, solo_sl * DSV41_SWA_RING_SLOTS);
    out.swa_write_dest.assign((size_t) T, swa_trash);
    out.valid_mask.assign((size_t) T, 0u);

    std::vector<int> row_slot((size_t) T, -1);
    for (const auto & it : items) {
        const int sl = std::clamp(it.slot_id, 0, DSV41_MAX_SLOTS - 1);
        for (int k = 0; k < it.active_rows; ++k) {
            const int r = it.dst_row_off + k;
            if (r < 0 || r >= T) continue;
            const int p                    = std::max(0, it.start_pos + k);
            out.positions[(size_t) r]      = p;
            out.swa_base[(size_t) r]       = sl * DSV41_SWA_RING_SLOTS;
            out.swa_write_dest[(size_t) r] = sl * DSV41_SWA_RING_SLOTS + (p % DSV41_SWA_RING_SLOTS);
            out.valid_mask[(size_t) r]     = 1u;
            row_slot[(size_t) r]           = sl;
        }
    }

    for (int ratio = 1; ratio <= 2; ++ratio) {
        auto &    rm    = out.ratio_meta[(size_t) ratio];
        const int cap   = dsv41_kv_pool_capacity(context_len, max_bucket, ratio);
        const int trash = DSV41_MAX_SLOTS * cap;
        const int M     = (ratio == 2 && use_carry_pool) ? T : std::max(1, T / ratio);
        rm.cap_per_seq  = cap;
        rm.trash_row    = trash;
        rm.n_pairs      = M;
        rm.main_base.assign((size_t) T, solo_sl * cap);
        rm.valid_lengths.assign((size_t) T, 0);
        rm.block_counts.assign((size_t) T, 0);
        rm.pair_a_idx.assign((size_t) M, 0);
        rm.pair_b_idx.assign((size_t) M, 0);
        rm.main_write_dest.assign((size_t) M, trash);
        rm.pair_rope_pos.assign((size_t) M, 0);

        for (int r = 0; r < T; ++r) {
            if (out.valid_mask[(size_t) r] == 0u || row_slot[(size_t) r] < 0) continue;
            const int sl                 = row_slot[(size_t) r];
            const int vl                 = std::min(cap, (out.positions[(size_t) r] + 1) / ratio);
            rm.main_base[(size_t) r]     = sl * cap;
            rm.valid_lengths[(size_t) r] = vl;
            rm.block_counts[(size_t) r]  = std::min(std::max(1, cap / 8), (vl + 7) / 8);
        }

        if (ratio == 1) {
            for (int r = 0; r < M && r < T; ++r) {
                rm.pair_a_idx[(size_t) r] = r;
                rm.pair_b_idx[(size_t) r] = r;
                if (out.valid_mask[(size_t) r] != 0u && row_slot[(size_t) r] >= 0) {
                    const int p                    = out.positions[(size_t) r];
                    const int idx_in_slot          = std::clamp(p, 0, cap - 1);
                    rm.main_write_dest[(size_t) r] = row_slot[(size_t) r] * cap + idx_in_slot;
                    rm.pair_rope_pos[(size_t) r]   = p;
                }
            }
        } else if (use_carry_pool) {
            // Hardware carry_pool (attention_batched_opt_carry): M == T, all_val = concat(carry_pool[0..7], new[0..T-1]).
            // Any odd position p completes pair (p-1, p) without replaying p-1.
            int m = 0;
            for (const auto & it : items) {
                const int sl = std::clamp(it.slot_id, 0, DSV41_MAX_SLOTS - 1);
                for (int k = 0; k < it.active_rows && m < M; ++k) {
                    const int r = it.dst_row_off + k;
                    if (r < 0 || r >= T) continue;
                    const int p = out.positions[(size_t) r];
                    if (((p + 1) % 2) == 0) {
                        rm.pair_a_idx[(size_t) m]      = (k == 0) ? sl : (DSV41_MAX_SLOTS + r - 1);
                        rm.pair_b_idx[(size_t) m]      = DSV41_MAX_SLOTS + r;
                        rm.main_write_dest[(size_t) m] = sl * cap + std::clamp(p / 2, 0, cap - 1);
                        rm.pair_rope_pos[(size_t) m]   = std::max(0, p - 1);
                        ++m;
                    }
                }
            }
        } else {
            // Legacy even-aligned batched attention: every sequence starts on an even start_pos, pairs are intra-seq (r, r+1).
            int m = 0;
            for (const auto & it : items) {
                const int sl = std::clamp(it.slot_id, 0, DSV41_MAX_SLOTS - 1);
                for (int k = 0; k + 1 < it.active_rows && m < M; k += 2) {
                    const int ra = it.dst_row_off + k;
                    const int rb = ra + 1;
                    if (ra < 0 || rb >= T) continue;
                    const int pos_b                = out.positions[(size_t) rb];
                    const int idx_in_slot          = std::clamp(pos_b / 2, 0, cap - 1);
                    rm.pair_a_idx[(size_t) m]      = ra;
                    rm.pair_b_idx[(size_t) m]      = rb;
                    rm.main_write_dest[(size_t) m] = sl * cap + idx_in_slot;
                    rm.pair_rope_pos[(size_t) m]   = std::max(0, pos_b + 1 - 2);
                    ++m;
                }
            }
        }
    }
    return out;
}

bool dsv41_load_aot_manifest_file(const std::string & path, int world, dsv41_aot_manifest & out) {
    std::ifstream ifs(path);
    if (!ifs.good()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return dsv41_parse_aot_manifest_json(oss.str(), world, out);
}


void dsv41_write_output_logits_row(float * row_logits,
                                   int32_t vocab_size,
                                   int32_t best_id,
                                   float   best_val,
                                   bool    clear_background) {
    if (!row_logits || vocab_size <= 0) return;
    if (clear_background) {
        std::fill(row_logits, row_logits + vocab_size, -1e9f);
    }
    if (best_id >= 0 && best_id < vocab_size) {
        row_logits[best_id] = best_val;
    }
}

namespace {

inline float fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    float val = 0.0f;
    if (e == 0) {
        val = std::ldexp(static_cast<float>(m), -9);
    } else if (e == 15 && m == 7) {
        return 0.0f;
    } else {
        val = std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
    }
    return s ? -val : val;
}

inline uint8_t encode_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float   av   = std::fabs(v);
    uint8_t       c    = 0;
    if (av > 5.00f) c = 7;
    else if (av >= 3.50f) c = 6;
    else if (av > 2.50f) c = 5;
    else if (av >= 1.75f) c = 4;
    else if (av > 1.25f) c = 3;
    else if (av >= 0.75f) c = 2;
    else if (av > 0.25f) c = 1;
    return static_cast<uint8_t>(sign | c);
}

inline float dot_f32_fast(const float * a, const float * b, int n) {
    float acc = 0.0f;
    int   k   = 0;
#if defined(__AVX2__)
    if (n >= 8) {
        __m256 vsum = _mm256_setzero_ps();
        for (; k + 8 <= n; k += 8) {
            const __m256 va = _mm256_loadu_ps(a + k);
            const __m256 vb = _mm256_loadu_ps(b + k);
            vsum            = _mm256_add_ps(vsum, _mm256_mul_ps(va, vb));
        }
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, vsum);
        acc = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
    }
#endif
    for (; k < n; ++k) {
        acc += a[k] * b[k];
    }
    return acc;
}

}  // namespace

namespace {

constexpr float kE2M1Mag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

struct pack_luts {
    std::array<float, 256> fp8_f32{};
    std::array<float, 256> byte_max_e2m1{};

    pack_luts() {
        for (int b = 0; b < 256; ++b) {
            fp8_f32[(size_t) b]       = fp8_e4m3_to_f32(static_cast<uint8_t>(b));
            const float m0            = kE2M1Mag[b & 0x07];
            const float m1            = kE2M1Mag[(b >> 4) & 0x07];
            byte_max_e2m1[(size_t) b] = (m0 > m1) ? m0 : m1;
        }
    }
};

inline const pack_luts & get_pack_luts() {
    static const pack_luts kLuts;
    return kLuts;
}

inline uint8_t encode_e2m1_mag(float av) {
    return static_cast<uint8_t>((av > 0.25f) + (av >= 0.75f) + (av > 1.25f) + (av >= 1.75f) +
                                (av > 2.50f) + (av >= 3.50f) + (av > 5.00f));
}

// Bit-exact IEEE-754 replacement for ceil(log2(double(amax / max_repr))) + ldexp(1.0f, -exp_i).
inline uint8_t compute_e8m0_scale_fast(float amax, float max_repr, float & inv_scale_out) {
    if (amax == 0.0f) {
        inv_scale_out = 1.0f;
        return 127u;
    }
    const double ratio = static_cast<double>(amax / max_repr);
    uint64_t     bits  = 0;
    std::memcpy(&bits, &ratio, sizeof(bits));
    int exp_i = static_cast<int>((bits >> 52) & 0x7FFu) - 1023;
    if ((bits & 0x000FFFFFFFFFFFFFULL) != 0ULL) {
        ++exp_i;
    }
    if (exp_i < -127) exp_i = -127;
    if (exp_i > 127) exp_i = 127;
    const uint32_t inv_bits = (exp_i == 127) ? 0x00400000u : (static_cast<uint32_t>(127 - exp_i) << 23);
    std::memcpy(&inv_scale_out, &inv_bits, sizeof(inv_scale_out));
    return static_cast<uint8_t>(exp_i + 127);
}

inline void build_e2m1_nibble_map(float scale, uint8_t map[16]) {
    map[0] = 0u;
    map[8] = 0u;
    const float af = std::fabs(scale);
    if (af == 0.0f) {
        std::memset(map, 0, 16);
        return;
    }
    const uint8_t sgn = (scale < 0.0f) ? 8u : 0u;
    for (int m = 1; m < 8; ++m) {
        const uint8_t c = encode_e2m1_mag(kE2M1Mag[m] * af);
        map[m]          = static_cast<uint8_t>(c | sgn);
        map[m + 8]      = static_cast<uint8_t>(c | (sgn ^ 8u));
    }
}

template <typename Fn>
inline void parallel_for_rows(int64_t rows, int64_t work_elems, Fn && fn) {
    const int nt = dsv41_load_threads();
    if (nt <= 1 || rows < 64 || work_elems < (1LL << 20)) {
        fn(0, rows);
        return;
    }
    const int n_workers = static_cast<int>(std::min<int64_t>(nt, rows));
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_workers - 1));
    for (int t = 1; t < n_workers; ++t) {
        const int64_t r0 = (rows * t) / n_workers;
        const int64_t r1 = (rows * (t + 1)) / n_workers;
        threads.emplace_back([&, r0, r1]() { fn(r0, r1); });
    }
    fn(0, rows / n_workers);
    for (auto & th : threads) th.join();
}

}  // namespace

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static void nvfp4_g16_to_mxfp4_g32_avx2(const uint8_t *   packed_in,
                                        const uint8_t *   scale_fp8,
                                        float             scale2,
                                        uint8_t *         packed_out,
                                        uint8_t *         scale_e8m0_out,
                                        int64_t           rows,
                                        int64_t           half_cols,
                                        int64_t           scale_cols,
                                        const pack_luts & luts) {
    const int64_t g32    = (half_cols * 2) / 32;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i mask07 = _mm_set1_epi8(0x07);
    const __m256  vmag   = _mm256_loadu_ps(kE2M1Mag);
    const __m256  vt1 = _mm256_set1_ps(0.25f), vt2 = _mm256_set1_ps(0.75f);
    const __m256  vt3 = _mm256_set1_ps(1.25f), vt4 = _mm256_set1_ps(1.75f);
    const __m256  vt5 = _mm256_set1_ps(2.50f), vt6 = _mm256_set1_ps(3.50f);
    const __m256  vt7 = _mm256_set1_ps(5.00f);

    auto build_map = [&](float s) __attribute__((target("avx2"))) -> __m128i {
        const float af = std::fabs(s);
        if (af == 0.0f) return _mm_setzero_si128();
        const __m256 v = _mm256_mul_ps(vmag, _mm256_set1_ps(af));
        __m256i      c = _mm256_setzero_si256();
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt1, _CMP_GT_OQ)));
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt2, _CMP_GE_OQ)));
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt3, _CMP_GT_OQ)));
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt4, _CMP_GE_OQ)));
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt5, _CMP_GT_OQ)));
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt6, _CMP_GE_OQ)));
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt7, _CMP_GT_OQ)));
        const __m128i lo4 = _mm256_castsi256_si128(c);
        const __m128i hi4 = _mm256_extracti128_si256(c, 1);
        const __m128i p16 = _mm_packus_epi32(lo4, hi4);
        const __m128i p8  = _mm_packus_epi16(p16, p16);
        const char    sp  = (s < 0.0f) ? static_cast<char>(8) : static_cast<char>(0);
        const char    sn  = static_cast<char>(sp ^ 8);
        const __m128i sm  = _mm_setr_epi8(0, sp, sp, sp, sp, sp, sp, sp, 0, sn, sn, sn, sn, sn, sn, sn);
        return _mm_or_si128(p8, sm);
    };

    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t * pin  = packed_in + r * half_cols;
        const uint8_t * sin  = scale_fp8 + r * scale_cols;
        uint8_t *       pout = packed_out + r * half_cols;
        uint8_t *       sout = scale_e8m0_out + r * g32;
        for (int64_t g = 0; g < g32; ++g) {
            const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pin + g * 16));
            const __m128i lo  = _mm_and_si128(v16, mask0f);
            const __m128i hi  = _mm_and_si128(_mm_srli_epi16(v16, 4), mask0f);
            __m128i       m   = _mm_max_epu8(_mm_and_si128(lo, mask07), _mm_and_si128(hi, mask07));
            m                 = _mm_max_epu8(m, _mm_srli_epi64(m, 32));
            m                 = _mm_max_epu8(m, _mm_srli_epi64(m, 16));
            m                 = _mm_max_epu8(m, _mm_srli_epi64(m, 8));
            const int idx0    = _mm_extract_epi8(m, 0);
            const int idx1    = _mm_extract_epi8(m, 8);

            const uint8_t sc0_b = sin[g * 2];
            const uint8_t sc1_b = sin[g * 2 + 1];
            const float   s0    = luts.fp8_f32[sc0_b] * scale2;
            const float   s1    = luts.fp8_f32[sc1_b] * scale2;
            const float   a0    = kE2M1Mag[idx0] * std::fabs(s0);
            const float   a1    = kE2M1Mag[idx1] * std::fabs(s1);
            const float   amax  = (a0 > a1) ? a0 : a1;

            float inv_s = 1.0f;
            sout[g]     = compute_e8m0_scale_fast(amax, 6.0f, inv_s);

            const __m128i vmap0 = build_map(s0 * inv_s);
            __m128i       qlo, qhi;
            if (sc0_b == sc1_b) {
                qlo = _mm_shuffle_epi8(vmap0, lo);
                qhi = _mm_shuffle_epi8(vmap0, hi);
            } else {
                const __m128i vmap1 = build_map(s1 * inv_s);
                qlo = _mm_blend_epi32(_mm_shuffle_epi8(vmap0, lo), _mm_shuffle_epi8(vmap1, lo), 0x0C);
                qhi = _mm_blend_epi32(_mm_shuffle_epi8(vmap0, hi), _mm_shuffle_epi8(vmap1, hi), 0x0C);
            }
            const __m128i res = _mm_or_si128(qlo, _mm_slli_epi16(qhi, 4));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(pout + g * 16), res);
        }
    }
}
#endif

void dsv41_nvfp4_g16_to_mxfp4_g32(const uint8_t * packed_in,
                                  const uint8_t * scale_fp8,
                                  float           scale2,
                                  uint8_t *       packed_out,
                                  uint8_t *       scale_e8m0_out,
                                  int64_t         rows,
                                  int64_t         half_cols,
                                  int64_t         scale_cols) {
    static constexpr float kE2M1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    if (!packed_in || !scale_fp8 || !packed_out || !scale_e8m0_out || rows <= 0 || half_cols <= 0 || scale_cols <= 0) {
        return;
    }
    const int64_t width  = half_cols * 2;
    const int64_t g32    = width / 32;
    const int64_t grp_in = width / scale_cols;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (dsv41_fast_pack_enabled() && grp_in == 16 && __builtin_cpu_supports("avx2")) {
        nvfp4_g16_to_mxfp4_g32_avx2(packed_in, scale_fp8, scale2, packed_out, scale_e8m0_out,
                                    rows, half_cols, scale_cols, get_pack_luts());
        return;
    }
#endif
    if (dsv41_fast_pack_enabled()) {
        const auto & luts = get_pack_luts();
        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t * pin  = packed_in + r * half_cols;
            const uint8_t * sin  = scale_fp8 + r * scale_cols;
            uint8_t *       pout = packed_out + r * half_cols;
            uint8_t *       sout = scale_e8m0_out + r * g32;

            if (grp_in == 16) {
                for (int64_t g = 0; g < g32; ++g) {
                    const uint8_t * p0 = pin + g * 16;
                    uint8_t *       q0 = pout + g * 16;
                    const float     s0 = luts.fp8_f32[sin[g * 2]] * scale2;
                    const float     s1 = luts.fp8_f32[sin[g * 2 + 1]] * scale2;

                    float max_m0 = 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        const float m = luts.byte_max_e2m1[p0[i]];
                        if (m > max_m0) max_m0 = m;
                    }
                    float max_m1 = 0.0f;
                    for (int i = 8; i < 16; ++i) {
                        const float m = luts.byte_max_e2m1[p0[i]];
                        if (m > max_m1) max_m1 = m;
                    }
                    const float a0   = max_m0 * std::fabs(s0);
                    const float a1   = max_m1 * std::fabs(s1);
                    const float amax = (a0 > a1) ? a0 : a1;

                    float inv_s = 1.0f;
                    sout[g]     = compute_e8m0_scale_fast(amax, 6.0f, inv_s);

                    uint8_t map0[16];
                    uint8_t map1[16];
                    build_e2m1_nibble_map(s0 * inv_s, map0);
                    build_e2m1_nibble_map(s1 * inv_s, map1);
                    for (int i = 0; i < 8; ++i) {
                        const uint8_t b = p0[i];
                        q0[i]           = static_cast<uint8_t>((map0[b >> 4] << 4) | map0[b & 0x0Fu]);
                    }
                    for (int i = 8; i < 16; ++i) {
                        const uint8_t b = p0[i];
                        q0[i]           = static_cast<uint8_t>((map1[b >> 4] << 4) | map1[b & 0x0Fu]);
                    }
                }
            } else {
                for (int64_t g = 0; g < g32; ++g) {
                    const uint8_t * p0 = pin + g * 16;
                    uint8_t *       q0 = pout + g * 16;
                    const float     s0 = luts.fp8_f32[sin[g]] * scale2;
                    float           max_m = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        const float m = luts.byte_max_e2m1[p0[i]];
                        if (m > max_m) max_m = m;
                    }
                    float inv_s = 1.0f;
                    sout[g]     = compute_e8m0_scale_fast(max_m * std::fabs(s0), 6.0f, inv_s);
                    uint8_t map0[16];
                    build_e2m1_nibble_map(s0 * inv_s, map0);
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t b = p0[i];
                        q0[i]           = static_cast<uint8_t>((map0[b >> 4] << 4) | map0[b & 0x0Fu]);
                    }
                }
            }
        }
        return;
    }

    // Verified reference scalar fallback (GGML_AXERA_FAST_PACK=0).
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t * pin  = packed_in + r * half_cols;
        const uint8_t * sin  = scale_fp8 + r * scale_cols;
        uint8_t *       pout = packed_out + r * half_cols;
        uint8_t *       sout = scale_e8m0_out + r * g32;
        float           buf[32];

        for (int64_t g = 0; g < g32; ++g) {
            const int64_t base_b = g * 16;
            float         amax   = 0.0f;
            if (grp_in == 16) {
                const float s0 = fp8_e4m3_to_f32(sin[g * 2]) * scale2;
                const float s1 = fp8_e4m3_to_f32(sin[g * 2 + 1]) * scale2;
                for (int i = 0; i < 8; ++i) {
                    const uint8_t byte = pin[base_b + i];
                    const float   v0   = kE2M1[byte & 0x0Fu] * s0;
                    const float   v1   = kE2M1[byte >> 4] * s0;
                    buf[i * 2]         = v0;
                    buf[i * 2 + 1]     = v1;
                    amax               = std::max(amax, std::max(std::fabs(v0), std::fabs(v1)));
                }
                for (int i = 8; i < 16; ++i) {
                    const uint8_t byte = pin[base_b + i];
                    const float   v0   = kE2M1[byte & 0x0Fu] * s1;
                    const float   v1   = kE2M1[byte >> 4] * s1;
                    buf[i * 2]         = v0;
                    buf[i * 2 + 1]     = v1;
                    amax               = std::max(amax, std::max(std::fabs(v0), std::fabs(v1)));
                }
            } else {
                const float s0 = fp8_e4m3_to_f32(sin[g]) * scale2;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = pin[base_b + i];
                    const float   v0   = kE2M1[byte & 0x0Fu] * s0;
                    const float   v1   = kE2M1[byte >> 4] * s0;
                    buf[i * 2]         = v0;
                    buf[i * 2 + 1]     = v1;
                    amax               = std::max(amax, std::max(std::fabs(v0), std::fabs(v1)));
                }
            }

            int exp_i = 0;
            if (amax > 0.0f) {
                exp_i = static_cast<int>(std::ceil(std::log2(amax / 6.0f)));
                if (exp_i < -127) exp_i = -127;
                if (exp_i > 127) exp_i = 127;
            }
            sout[g]           = static_cast<uint8_t>(exp_i + 127);
            const float inv_s = std::ldexp(1.0f, -exp_i);
            for (int i = 0; i < 16; ++i) {
                const uint8_t q0 = encode_e2m1(buf[i * 2] * inv_s);
                const uint8_t q1 = encode_e2m1(buf[i * 2 + 1] * inv_s);
                pout[base_b + i] = static_cast<uint8_t>((q1 << 4) | (q0 & 0x0Fu));
            }
        }
    }
}

bool dsv41_markov_draft_step(const uint16_t * base_logits_shard_bf16,
                             const float *    markov_embed_f32,
                             const float *    markov_head_shard_f32,
                             int              v_shard,
                             int              markov_rank,
                             int              rank_vocab_offset,
                             int32_t          anchor_token,
                             int              block_size,
                             int              rank,
                             comm_group &     comm,
                             int32_t *        out_drafts) {
    if (!base_logits_shard_bf16 || !markov_embed_f32 || !markov_head_shard_f32 || !out_drafts ||
        v_shard <= 0 || markov_rank <= 0 || block_size <= 0) {
        return false;
    }
    const int world = comm.world();
    std::vector<vocab_shard_top1> gathered((size_t) world);
    int32_t prev_t = anchor_token;

    for (int di = 0; di < block_size; ++di) {
        const float *    emb      = markov_embed_f32 + (size_t) prev_t * (size_t) markov_rank;
        const uint16_t * base_row = base_logits_shard_bf16 + (size_t) di * (size_t) v_shard;

        vocab_shard_top1 local_best;
        local_best.val = -1e38f;
        local_best.id  = rank_vocab_offset;
        for (int j = 0; j < v_shard; ++j) {
            const float * wrow  = markov_head_shard_f32 + (size_t) j * (size_t) markov_rank;
            const float   score = bf16_to_f32(base_row[j]) + dot_f32_fast(wrow, emb, markov_rank);
            if (score > local_best.val) {
                local_best.val = score;
                local_best.id  = rank_vocab_offset + j;
            }
        }

        comm.all_gather(rank, &local_best, gathered.data(), sizeof(vocab_shard_top1));
        const vocab_shard_top1 best = dsv41_reduce_vocab_top1(gathered.data(), world);
        out_drafts[di]              = best.id;
        prev_t                      = best.id;
    }
    return true;
}

namespace {

inline float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float    f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint8_t encode_fp8_e4m3fn(float v) {
    const uint8_t sign = (v < 0.0f) ? 0x80u : 0x00u;
    float av = std::fabs(v);
    if (!(av > 0.0f)) return sign;
    if (av > 448.0f) av = 448.0f;
    int exp2 = 0;
    float m = std::frexp(av, &exp2);  // av = m * 2^exp2, m in [0.5, 1)
    int e = exp2 - 1 + 7;             // unbiased exp = exp2 - 1, bias = 7
    if (e <= 0) {
        int q = static_cast<int>(std::nearbyint(std::ldexp(av, 9)));
        if (q <= 0) return sign;
        if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    int mant = static_cast<int>(std::nearbyint((m * 2.0f - 1.0f) * 8.0f));
    if (mant >= 8) {
        mant = 0;
        ++e;
    }
    if (e >= 15) {
        if (e > 15 || mant >= 7) {
            return static_cast<uint8_t>(sign | 0x7Eu);  // max finite E4M3FN = 448.0
        }
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3) | static_cast<uint8_t>(mant & 7));
}

inline uint8_t encode_fp8_e4m3fn_fast(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint8_t  sign = (v < 0.0f) ? 0x80u : 0x00u;
    const uint32_t au   = u & 0x7FFFFFFFu;
    if (au == 0u || au > 0x7F800000u) return sign;       // zero or NaN
    if (au >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);  // >= 448.0f
    int e = static_cast<int>(au >> 23) - 127 + 7;
    if (e > 0) {
        const uint32_t m23        = au & 0x7FFFFFu;
        const uint32_t round_bias = 0x7FFFFu + ((m23 >> 20) & 1u);
        uint32_t       mant       = (m23 + round_bias) >> 20;
        if (mant >= 8u) {
            mant = 0u;
            ++e;
        }
        if (e >= 15 && (e > 15 || mant >= 7u)) {
            return static_cast<uint8_t>(sign | 0x7Eu);
        }
        return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3) | static_cast<uint8_t>(mant));
    }
    // Subnormal E4M3FN (< 2^-6): round-to-nearest-even of |v| * 2^9
    float av = 0.0f;
    std::memcpy(&av, &au, sizeof(av));
    const float scaled = av * 512.0f;
    const float fl     = std::floor(scaled);
    const float frac   = scaled - fl;
    int         q      = static_cast<int>(fl);
    if (frac > 0.5f || (frac == 0.5f && (q & 1))) ++q;
    if (q <= 0) return sign;
    if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
}

inline uint8_t compute_e8m0_scale(float amax, float max_repr, float & inv_scale_out) {
    if (amax == 0.0f) {
        inv_scale_out = 1.0f;
        return 127u;
    }
    int exp_i = static_cast<int>(std::ceil(std::log2(static_cast<double>(amax / max_repr))));
    if (exp_i < -127) exp_i = -127;
    if (exp_i > 127) exp_i = 127;
    inv_scale_out = std::ldexp(1.0f, -exp_i);
    return static_cast<uint8_t>(exp_i + 127);
}

}  // namespace

void dsv41_pack_bf16_to_mxfp8_g32(const uint16_t * src_bf16,
                                  uint8_t *        dst_fp8,
                                  uint8_t *        dst_e8m0,
                                  int64_t          rows,
                                  int64_t          cols) {
    if (!src_bf16 || !dst_fp8 || !dst_e8m0 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return;
    const int64_t g32 = cols / 32;
    if (dsv41_fast_pack_enabled()) {
        parallel_for_rows(rows, rows * cols, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint16_t * srow = src_bf16 + r * cols;
                uint8_t *        qrow = dst_fp8 + r * cols;
                uint8_t *        erow = dst_e8m0 + r * g32;
                for (int64_t g = 0; g < g32; ++g) {
                    const uint16_t * sg = srow + g * 32;
                    uint8_t *        qg = qrow + g * 32;
                    float            vals[32];
                    float            amax = 0.0f;
                    for (int k = 0; k < 32; ++k) {
                        const float v = bf16_u16_to_f32(sg[k]);
                        vals[k]       = v;
                        const float a = std::fabs(v);
                        if (a > amax) amax = a;
                    }
                    float inv = 1.0f;
                    erow[g]   = compute_e8m0_scale_fast(amax, 448.0f, inv);
                    for (int k = 0; k < 32; ++k) {
                        qg[k] = encode_fp8_e4m3fn_fast(vals[k] * inv);
                    }
                }
            }
        });
        return;
    }
    for (int64_t r = 0; r < rows; ++r) {
        const uint16_t * srow = src_bf16 + r * cols;
        uint8_t *        qrow = dst_fp8 + r * cols;
        uint8_t *        erow = dst_e8m0 + r * g32;
        for (int64_t g = 0; g < g32; ++g) {
            float vals[32];
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const float v = bf16_u16_to_f32(srow[g * 32 + k]);
                vals[k]       = v;
                const float a = std::fabs(v);
                if (a > amax) amax = a;
            }
            float inv = 1.0f;
            erow[g]   = compute_e8m0_scale(amax, 448.0f, inv);
            for (int k = 0; k < 32; ++k) {
                qrow[g * 32 + k] = encode_fp8_e4m3fn(vals[k] * inv);
            }
        }
    }
}

void dsv41_mxfp8_g32_to_mxfp4_g32(const uint8_t * src_fp8,
                                  const uint8_t * src_e8m0,
                                  uint8_t *       dst_packed,
                                  uint8_t *       dst_e8m0,
                                  int64_t         rows,
                                  int64_t         cols) {
    if (!src_fp8 || !src_e8m0 || !dst_packed || !dst_e8m0 || rows <= 0 || cols <= 0 || (cols % 32) != 0) {
        return;
    }
    const int64_t g32       = cols / 32;
    const int64_t half_cols = cols / 2;
    const auto &  luts      = get_pack_luts();
    parallel_for_rows(rows, rows * cols, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t * srow = src_fp8 + r * cols;
            const uint8_t * erin = src_e8m0 + r * g32;
            uint8_t *       prow = dst_packed + r * half_cols;
            uint8_t *       erow = dst_e8m0 + r * g32;
            for (int64_t g = 0; g < g32; ++g) {
                const uint32_t sbits = static_cast<uint32_t>(erin[g]) << 23;
                float          bs    = 0.0f;
                std::memcpy(&bs, &sbits, sizeof(float));
                const uint8_t * sg   = srow + g * 32;
                uint8_t *       pg   = prow + g * 16;
                float           vals[32];
                float           amax = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    const float v = luts.fp8_f32[sg[k]] * bs;
                    vals[k]       = v;
                    const float a = std::fabs(v);
                    if (a > amax) amax = a;
                }
                float inv = 1.0f;
                erow[g]   = compute_e8m0_scale_fast(amax, 6.0f, inv);
                for (int b = 0; b < 16; ++b) {
                    const uint8_t lo = encode_e2m1(vals[b * 2] * inv);
                    const uint8_t hi = encode_e2m1(vals[b * 2 + 1] * inv);
                    pg[b]            = static_cast<uint8_t>((hi << 4) | lo);
                }
            }
        }
    });
}

void dsv41_pack_bf16_to_mxfp4_g32(const uint16_t * src_bf16,
                                  uint8_t *        dst_packed,
                                  uint8_t *        dst_e8m0,
                                  int64_t          rows,
                                  int64_t          cols) {
    if (!src_bf16 || !dst_packed || !dst_e8m0 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return;
    const int64_t g32       = cols / 32;
    const int64_t half_cols = cols / 2;
    if (dsv41_fast_pack_enabled()) {
        parallel_for_rows(rows, rows * cols, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint16_t * srow = src_bf16 + r * cols;
                uint8_t *        prow = dst_packed + r * half_cols;
                uint8_t *        erow = dst_e8m0 + r * g32;
                for (int64_t g = 0; g < g32; ++g) {
                    const uint16_t * sg = srow + g * 32;
                    uint8_t *        pg = prow + g * 16;
                    float            vals[32];
                    float            amax = 0.0f;
                    for (int k = 0; k < 32; ++k) {
                        const float v = bf16_u16_to_f32(sg[k]);
                        vals[k]       = v;
                        const float a = std::fabs(v);
                        if (a > amax) amax = a;
                    }
                    float inv = 1.0f;
                    erow[g]   = compute_e8m0_scale_fast(amax, 6.0f, inv);
                    for (int b = 0; b < 16; ++b) {
                        const uint8_t lo = encode_e2m1(vals[b * 2] * inv);
                        const uint8_t hi = encode_e2m1(vals[b * 2 + 1] * inv);
                        pg[b]            = static_cast<uint8_t>((hi << 4) | lo);
                    }
                }
            }
        });
        return;
    }
    for (int64_t r = 0; r < rows; ++r) {
        const uint16_t * srow = src_bf16 + r * cols;
        uint8_t *        prow = dst_packed + r * half_cols;
        uint8_t *        erow = dst_e8m0 + r * g32;
        for (int64_t g = 0; g < g32; ++g) {
            float vals[32];
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const float v = bf16_u16_to_f32(srow[g * 32 + k]);
                vals[k]       = v;
                const float a = std::fabs(v);
                if (a > amax) amax = a;
            }
            float inv = 1.0f;
            erow[g]   = compute_e8m0_scale(amax, 6.0f, inv);
            for (int b = 0; b < 16; ++b) {
                const uint8_t lo = encode_e2m1(vals[b * 2] * inv);
                const uint8_t hi = encode_e2m1(vals[b * 2 + 1] * inv);
                prow[g * 16 + b] = static_cast<uint8_t>((hi << 4) | lo);
            }
        }
    }
}

void dsv41_fp8_block128_to_mxfp8_g32(const uint8_t * src_fp8,
                                     const float *   block_scale,
                                     uint8_t *       dst_fp8,
                                     uint8_t *       dst_e8m0,
                                     int64_t         rows,
                                     int64_t         cols,
                                     int64_t         scale_cols) {
    if (!src_fp8 || !block_scale || !dst_fp8 || !dst_e8m0 || rows <= 0 || cols <= 0 || (cols % 32) != 0 || scale_cols <= 0) {
        return;
    }
    const int64_t g32 = cols / 32;
    if (dsv41_fast_pack_enabled()) {
        const auto & luts = get_pack_luts();
        parallel_for_rows(rows, rows * cols, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t * srow  = src_fp8 + r * cols;
                const float *   bsrow = block_scale + (r / 128) * scale_cols;
                uint8_t *       qrow  = dst_fp8 + r * cols;
                uint8_t *       erow  = dst_e8m0 + r * g32;
                for (int64_t g = 0; g < g32; ++g) {
                    const float     bs = bsrow[std::min<int64_t>(scale_cols - 1, g >> 2)];
                    const uint8_t * sg = srow + g * 32;
                    uint8_t *       qg = qrow + g * 32;
                    float           vals[32];
                    float           amax = 0.0f;
                    for (int k = 0; k < 32; ++k) {
                        const float v = luts.fp8_f32[sg[k]] * bs;
                        vals[k]       = v;
                        const float a = std::fabs(v);
                        if (a > amax) amax = a;
                    }
                    float inv = 1.0f;
                    erow[g]   = compute_e8m0_scale_fast(amax, 448.0f, inv);
                    for (int k = 0; k < 32; ++k) {
                        qg[k] = encode_fp8_e4m3fn_fast(vals[k] * inv);
                    }
                }
            }
        });
        return;
    }
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t * srow  = src_fp8 + r * cols;
        const float *   bsrow = block_scale + (r / 128) * scale_cols;
        uint8_t *       qrow  = dst_fp8 + r * cols;
        uint8_t *       erow  = dst_e8m0 + r * g32;
        for (int64_t g = 0; g < g32; ++g) {
            const float bs = bsrow[std::min<int64_t>(scale_cols - 1, (g * 32) / 128)];
            float       vals[32];
            float       amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const float v = fp8_e4m3_to_f32(srow[g * 32 + k]) * bs;
                vals[k]       = v;
                const float a = std::fabs(v);
                if (a > amax) amax = a;
            }
            float inv = 1.0f;
            erow[g]   = compute_e8m0_scale(amax, 448.0f, inv);
            for (int k = 0; k < 32; ++k) {
                qrow[g * 32 + k] = encode_fp8_e4m3fn(vals[k] * inv);
            }
        }
    }
}

void dsv41_fp8_block128_to_mxfp4_g32(const uint8_t * src_fp8,
                                     const float *   block_scale,
                                     uint8_t *       dst_packed,
                                     uint8_t *       dst_e8m0,
                                     int64_t         rows,
                                     int64_t         cols,
                                     int64_t         scale_cols) {
    if (!src_fp8 || !block_scale || !dst_packed || !dst_e8m0 || rows <= 0 || cols <= 0 || (cols % 32) != 0 || scale_cols <= 0) {
        return;
    }
    const int64_t g32       = cols / 32;
    const int64_t half_cols = cols / 2;
    if (dsv41_fast_pack_enabled()) {
        const auto & luts = get_pack_luts();
        parallel_for_rows(rows, rows * cols, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t * srow  = src_fp8 + r * cols;
                const float *   bsrow = block_scale + (r / 128) * scale_cols;
                uint8_t *       prow  = dst_packed + r * half_cols;
                uint8_t *       erow  = dst_e8m0 + r * g32;
                for (int64_t g = 0; g < g32; ++g) {
                    const float     bs = bsrow[std::min<int64_t>(scale_cols - 1, g >> 2)];
                    const uint8_t * sg = srow + g * 32;
                    uint8_t *       pg = prow + g * 16;
                    float           vals[32];
                    float           amax = 0.0f;
                    for (int k = 0; k < 32; ++k) {
                        const float v = luts.fp8_f32[sg[k]] * bs;
                        vals[k]       = v;
                        const float a = std::fabs(v);
                        if (a > amax) amax = a;
                    }
                    float inv = 1.0f;
                    erow[g]   = compute_e8m0_scale_fast(amax, 6.0f, inv);
                    for (int b = 0; b < 16; ++b) {
                        const uint8_t lo = encode_e2m1(vals[b * 2] * inv);
                        const uint8_t hi = encode_e2m1(vals[b * 2 + 1] * inv);
                        pg[b]            = static_cast<uint8_t>((hi << 4) | lo);
                    }
                }
            }
        });
        return;
    }
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t * srow  = src_fp8 + r * cols;
        const float *   bsrow = block_scale + (r / 128) * scale_cols;
        uint8_t *       prow  = dst_packed + r * half_cols;
        uint8_t *       erow  = dst_e8m0 + r * g32;
        for (int64_t g = 0; g < g32; ++g) {
            const float bs = bsrow[std::min<int64_t>(scale_cols - 1, (g * 32) / 128)];
            float       vals[32];
            float       amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const float v = fp8_e4m3_to_f32(srow[g * 32 + k]) * bs;
                vals[k]       = v;
                const float a = std::fabs(v);
                if (a > amax) amax = a;
            }
            float inv = 1.0f;
            erow[g]   = compute_e8m0_scale(amax, 6.0f, inv);
            for (int b = 0; b < 16; ++b) {
                const uint8_t lo = encode_e2m1(vals[b * 2] * inv);
                const uint8_t hi = encode_e2m1(vals[b * 2 + 1] * inv);
                prow[g * 16 + b] = static_cast<uint8_t>((hi << 4) | lo);
            }
        }
    }
}

dsv41_multiseq_pack_plan dsv41_plan_multiseq_batch(const std::vector<dsv41_req_desc> & reqs,
                                                   int                                 max_bucket,
                                                   bool                                allow_pp2) {
    dsv41_multiseq_pack_plan plan;
    if (reqs.empty()) return plan;
    const int eff_max = (max_bucket >= 128) ? 128
                      : (max_bucket >= 64)  ? 64
                      : (max_bucket >= 32)  ? 32
                      : (max_bucket >= 16)  ? 16
                                            : 8;

    std::vector<dsv41_packed_seq_slice> all_slices;
    all_slices.reserve(reqs.size());
    int cursor = 0;
    for (size_t i = 0; i < reqs.size(); ++i) {
        const int nr = std::max(0, reqs[i].n_tokens);
        if (nr <= 0) continue;
        dsv41_packed_seq_slice sl;
        sl.seq_id        = reqs[i].seq_id;
        sl.slot_id       = (reqs[i].seq_id >= 0) ? (reqs[i].seq_id % DSV41_MAX_SLOTS) : (int) (i % DSV41_MAX_SLOTS);
        sl.src_row_start = cursor;
        sl.n_rows        = nr;
        all_slices.push_back(sl);
        cursor += nr;
    }
    if (all_slices.empty()) return plan;
    plan.total_rows = cursor;

    // PP2 split when C >= 8 (max concurrency ping-pong) or total_rows exceeds single max bucket (and >= 2 sequences).
    const bool want_pp2 = allow_pp2 && all_slices.size() >= 2 &&
                          (all_slices.size() >= 8 || plan.total_rows > eff_max);

    auto pack_into_mb = [&](const std::vector<dsv41_packed_seq_slice> & group, int bank, bool run_tails = true) -> bool {
        int rows_sum = 0;
        for (const auto & s : group) rows_sum += s.n_rows;
        if (rows_sum <= 0 || rows_sum > eff_max) return false;
        dsv41_packed_microbatch mb;
        mb.buf_bank    = bank & 1;
        mb.bucket_idx  = dsv41_bucket_index(rows_sum);
        mb.bucket_rows = DSV41_BUCKET_ROWS[mb.bucket_idx];
        mb.valid_rows  = rows_sum;
        mb.run_tails   = run_tails;
        int dst_off    = 0;
        for (auto s : group) {
            s.dst_row_start = dst_off;
            dst_off += s.n_rows;
            mb.slices.push_back(s);
        }
        plan.microbatches.push_back(std::move(mb));
        return true;
    };

    if (want_pp2) {
        // Balanced two-way split (first half -> MB0, second half -> MB1) while respecting eff_max per microbatch.
        const size_t mid = all_slices.size() / 2;
        std::vector<dsv41_packed_seq_slice> g0(all_slices.begin(), all_slices.begin() + (ptrdiff_t) mid);
        std::vector<dsv41_packed_seq_slice> g1(all_slices.begin() + (ptrdiff_t) mid, all_slices.end());
        int r0 = 0, r1 = 0;
        for (const auto & s : g0) r0 += s.n_rows;
        for (const auto & s : g1) r1 += s.n_rows;
        if (r0 <= eff_max && r1 <= eff_max) {
            plan.use_pp2 = true;
            plan.ok      = pack_into_mb(g0, 0) && pack_into_mb(g1, 1);
            return plan;
        }
    }

    // Single microbatch packing (or greedy chunking into multiple <= eff_max microbatches for large prompt batches).
    std::vector<dsv41_packed_seq_slice> cur;
    int cur_rows = 0;
    int bank     = 0;
    for (const auto & s : all_slices) {
        if (s.n_rows > eff_max) {
            // Split oversized single-sequence prefill slice across consecutive buckets.
            if (!cur.empty()) {
                if (!pack_into_mb(cur, bank++)) return plan;
                cur.clear();
                cur_rows = 0;
            }
            int rem = s.n_rows;
            int off = s.src_row_start;
            while (rem > 0) {
                const int take = std::min(rem, eff_max);
                dsv41_packed_seq_slice sub = s;
                sub.src_row_start = off;
                sub.n_rows        = take;
                // Intermediate prefill chunks skip LM-Head/DSpark tails; only the final chunk runs tails.
                const bool is_last = (rem - take == 0);
                if (!pack_into_mb({ sub }, bank++, is_last)) return plan;
                off += take;
                rem -= take;
            }
            continue;
        }
        if (cur_rows + s.n_rows > eff_max && !cur.empty()) {
            if (!pack_into_mb(cur, bank++)) return plan;
            cur.clear();
            cur_rows = 0;
        }
        cur.push_back(s);
        cur_rows += s.n_rows;
    }
    if (!cur.empty()) {
        if (!pack_into_mb(cur, bank++)) return plan;
    }
    plan.use_pp2 = (plan.microbatches.size() == 2 && allow_pp2);
    plan.ok      = !plan.microbatches.empty();
    return plan;
}

dsv41_ngram_draft::dsv41_ngram_draft() {
    reset();
}

void dsv41_ngram_draft::reset() {
    len_ = 0;
    pos2_.fill(-1);
    pos3_.fill(-1);
    pos4_.fill(-1);
}

uint32_t dsv41_ngram_draft::hash2(int32_t a, int32_t b) {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B185EBCA87ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xC2B2AE3D27D4EB4FULL);
    h ^= h >> 33;
    return static_cast<uint32_t>(h) & (kTableSize - 1u);
}

uint32_t dsv41_ngram_draft::hash3(int32_t a, int32_t b, int32_t c) {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B185EBCA87ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xC2B2AE3D27D4EB4FULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x165667B19E3779F9ULL);
    h ^= h >> 33;
    return static_cast<uint32_t>(h) & (kTableSize - 1u);
}

uint32_t dsv41_ngram_draft::hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B185EBCA87ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xC2B2AE3D27D4EB4FULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x165667B19E3779F9ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0x85EBCA77C2B2AE63ULL);
    h ^= h >> 33;
    return static_cast<uint32_t>(h) & (kTableSize - 1u);
}

void dsv41_ngram_draft::observe(int32_t token_id) {
    if (len_ >= (int) kMaxHistory) {
        // Shift left by half window and re-index once every 2048 tokens (zero heap alloc).
        const int keep = (int) kMaxHistory / 2;
        std::memmove(hist_.data(), hist_.data() + keep, (size_t) keep * sizeof(int32_t));
        len_ = keep;
        pos2_.fill(-1);
        pos3_.fill(-1);
        pos4_.fill(-1);
        for (int i = 0; i < len_; ++i) {
            if (i >= 1) pos2_[hash2(hist_[i - 1], hist_[i])] = i;
            if (i >= 2) pos3_[hash3(hist_[i - 2], hist_[i - 1], hist_[i])] = i;
            if (i >= 3) pos4_[hash4(hist_[i - 3], hist_[i - 2], hist_[i - 1], hist_[i])] = i;
        }
    }
    const int idx = len_++;
    hist_[(size_t) idx] = token_id;
    // Index the PREVIOUS n-gram ending at idx-1 (so it can predict hist_[idx] and subsequent tokens!).
    const int prev = idx - 1;
    if (prev >= 1) pos2_[hash2(hist_[prev - 1], hist_[prev])] = prev;
    if (prev >= 2) pos3_[hash3(hist_[prev - 2], hist_[prev - 1], hist_[prev])] = prev;
    if (prev >= 3) pos4_[hash4(hist_[prev - 3], hist_[prev - 2], hist_[prev - 1], hist_[prev])] = prev;
}

void dsv41_ngram_draft::observe_batch(const int32_t * tokens, int n_tokens) {
    if (!tokens || n_tokens <= 0) return;
    for (int i = 0; i < n_tokens; ++i) {
        observe(tokens[i]);
    }
}

int dsv41_ngram_draft::propose(int32_t * out_draft, int max_draft, bool enabled) const {
    if (!enabled || !out_draft || max_draft <= 0 || len_ < 3) return 0;
    const int tail = len_ - 1;
    int match_end  = -1;

    // Try 4-gram -> 3-gram -> 2-gram (exact verification against hist_ to reject hash collisions).
    if (tail >= 3) {
        const int p = pos4_[hash4(hist_[tail - 3], hist_[tail - 2], hist_[tail - 1], hist_[tail])];
        if (p >= 3 && p < tail &&
            hist_[p - 3] == hist_[tail - 3] && hist_[p - 2] == hist_[tail - 2] &&
            hist_[p - 1] == hist_[tail - 1] && hist_[p] == hist_[tail]) {
            match_end = p;
        }
    }
    if (match_end < 0 && tail >= 2) {
        const int p = pos3_[hash3(hist_[tail - 2], hist_[tail - 1], hist_[tail])];
        if (p >= 2 && p < tail &&
            hist_[p - 2] == hist_[tail - 2] && hist_[p - 1] == hist_[tail - 1] && hist_[p] == hist_[tail]) {
            match_end = p;
        }
    }
    if (match_end < 0 && tail >= 1) {
        const int p = pos2_[hash2(hist_[tail - 1], hist_[tail])];
        if (p >= 1 && p < tail && hist_[p - 1] == hist_[tail - 1] && hist_[p] == hist_[tail]) {
            match_end = p;
        }
    }
    if (match_end < 0) return 0;

    int count = 0;
    for (int k = 1; k <= max_draft && match_end + k < len_; ++k) {
        out_draft[count++] = hist_[(size_t) (match_end + k)];
    }
    return count;
}

}  // namespace axera
