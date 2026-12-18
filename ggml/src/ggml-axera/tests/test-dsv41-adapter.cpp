// Host unit tests for DeepSeek-V4.1-Flash TP4+EP4 + CED + DSpark planner and multi-chip executor.
#include "../models/deepseek_v4_1_flash/dsv41_plan.h"

#include <cassert>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <sstream>
#include <string>
#include <vector>

using namespace axera;

static void test_layer_schedule_40() {
    for (int l = 0; l < DSV41_LAYERS; ++l) {
        const auto s = dsv41_describe_layer(l);
        assert(s.layer == l);
        assert(s.has_engram == (l == 1 || l == 14));
        assert(s.is_dspark_tap == (l >= 37 && l <= 39));
        if (l < 2) {
            assert(s.mode == dsv41_layer_mode::SWA && s.ratio == 0 && s.kv_source == -1);
        } else if (l == 2 || l == 8 || l == 14) {
            assert(s.mode == dsv41_layer_mode::FULL && s.ratio == 2 && s.kv_source == l);
        } else if (l < 20) {
            assert(s.mode == dsv41_layer_mode::REUSE_R2 && s.ratio == 2);
            assert(s.kv_source == (l < 8 ? 2 : (l < 14 ? 8 : 14)));
        } else if (l == 20) {
            assert(s.mode == dsv41_layer_mode::PUBLISH && s.ratio == 1 && s.kv_source == 20);
        } else if (l == 24 || l == 28 || l == 32 || l == 36) {
            assert(s.mode == dsv41_layer_mode::REINDEX && s.ratio == 1 && s.kv_source == 20 && s.selection_source == l);
        } else {
            assert(s.mode == dsv41_layer_mode::REUSE_R1 && s.ratio == 1 && s.kv_source == 20);
        }
    }
}

static void test_ced_planner_boundaries() {
    // Boundary lengths from dsv4_1_fourChip_design.md §5.5
    const int no_ced_lens[] = { 1, 127, 128, 255, 256, 257, 2048, 2560 };
    for (int n : no_ced_lens) {
        const auto p = dsv41_plan_prefill(n, /*enable_ced=*/true);
        assert(!p.use_ced);
        assert(p.replay_offset == 0 && p.replay_rows == n);
        assert(p.enc_waves == p.dec_waves);
        assert(p.expected_collectives == (uint64_t) 40 * (uint64_t) p.enc_waves * 2ULL);
    }
    // N > 2560 triggers CED exact replay
    const auto p2561 = dsv41_plan_prefill(2561, true);
    assert(p2561.use_ced && p2561.replay_offset == 1 && p2561.replay_rows == 2560);
    assert(p2561.enc_waves == 2 && p2561.dec_waves == 2);

    const auto p32k = dsv41_plan_prefill(32768, true);
    assert(p32k.use_ced && p32k.enc_waves == 16 && p32k.dec_waves == 2 && p32k.replay_offset == 32768 - 2560);
    // 20*16*2 + 16 + 20*2*2 = 640 + 16 + 80 = 736 collectives (vs 1280 without CED -> 42.5% reduction!)
    assert(p32k.expected_collectives == 736ULL);
}

static void test_4chip_vs_1chip_40layer_n0_exact() {
    // Execute full 40-layer verify step (T=4, hidden=64) on world=1 vs world=4 (inproc SHM)
    // and verify bit-identical N0 output on every rank and exact collective counts.
    constexpr int T = 4, H = 64;
    std::vector<uint16_t> out_w1(T * H, 0);
    std::vector<std::vector<uint16_t>> out_w4(4, std::vector<uint16_t>(T * H, 0));

    auto run_config = [&](int world, bool run_dspark, std::vector<std::vector<uint16_t>> & sink) {
        comm_group          cg({ world, world == 1 ? comm_mode::NONE : comm_mode::INPROC_SHM, 2048 });
        multichip_scheduler sched({ world, true, 2048, false });
        const int local_rows = T / world;

        dsv41_step_ops ops;
        ops.attn = [&](int rank, int layer, int /*wave*/, uint16_t * local_out) {
            for (int r = 0; r < local_rows; ++r) {
                const int global_row = rank * local_rows + r;
                for (int c = 0; c < H; ++c) {
                    local_out[r * H + c] = f32_to_bf16((float) (global_row + 1) * 0.05f + (float) (layer % 7) * 0.01f);
                }
            }
        };
        ops.moe = [&](int rank, int layer, int /*wave*/, const uint16_t * attn_full, uint16_t * moe_partial) {
            // Simulate 4-way EP4 expert partition: each rank produces 1/world contribution from its 96 experts
            // (for world=1, rank 0 sums all 4 shards in the exact same deterministic 0->1->2->3 order)
            for (int i = 0; i < T * H; ++i) {
                const float x = bf16_to_f32(attn_full[i]);
                if (world == 1) {
                    float acc = 0.0f;
                    for (int er = 0; er < 4; ++er) {
                        acc += bf16_to_f32(f32_to_bf16(x * (0.25f + 0.01f * (float) er) + 0.001f * (float) layer));
                    }
                    moe_partial[i] = f32_to_bf16(acc);
                } else {
                    moe_partial[i] = f32_to_bf16(x * (0.25f + 0.01f * (float) rank) + 0.001f * (float) layer);
                }
            }
            if (layer == (run_dspark ? DSV41_LAYERS + DSV41_DSPARK_LAYERS - 1 : DSV41_LAYERS - 1)) {
                // Capture final reduced output after comm via separate check below
                std::memcpy(sink[rank].data(), attn_full, (size_t) T * H * sizeof(uint16_t));
            }
        };
        return dsv41_execute_verify_step(cg, sched, T, H, ops, run_dspark);
    };

    std::vector<std::vector<uint16_t>> s1(1, std::vector<uint16_t>(T * H));
    std::vector<std::vector<uint16_t>> s4(4, std::vector<uint16_t>(T * H));
    const auto sum1 = run_config(1, true, s1);
    const auto sum4 = run_config(4, true, s4);
    assert(sum1.layers_executed == 43 && sum4.layers_executed == 43);
    assert(sum1.collectives_per_rank == 86 && sum4.collectives_per_rank == 86);
    for (int r = 0; r < 4; ++r) {
        assert(std::memcmp(s1[0].data(), s4[r].data(), (size_t) T * H * sizeof(uint16_t)) == 0);
    }
    (void) out_w1; (void) out_w4;
}

static void test_dspark_tx_and_vocab_argmax() {
    // 1. Confidence truncation
    const float conf[4] = { 0.91f, 0.72f, 0.21f, 0.88f };
    assert(dspark_truncate_by_confidence(conf, 4, 0.50f) == 2);
    assert(dspark_truncate_by_confidence(conf, 4, 0.95f) == 0);
    assert(dspark_truncate_by_confidence(conf, 4, 0.10f) == 4);

    // 2. 4-chip vocab-sharded top1 reduction
    const vocab_shard_top1 shards[4] = {
        { 3.1f, 1024 }, { 7.8f, 32320 + 55 }, { 5.2f, 64640 + 9 }, { 7.79f, 96960 + 12 }
    };
    const auto best = dsv41_reduce_vocab_top1(shards, 4);
    assert(best.id == 32320 + 55 && std::fabs(best.val - 7.8f) < 1e-6f);

    // 3. Adaptive DSpark gate: stays active during 10-round warmup, disables if avg tau < 1.6
    dsv41_dspark_state tx;
    for (int i = 0; i < 9; ++i) {
        tx.commit_verify(1, 5);
        assert(tx.dspark_active);  // never false-killed before min_gate_rounds=10
    }
    tx.commit_verify(1, 5);        // round 10: avg_tau = 1.0 < 1.6 -> closes cleanly
    assert(!tx.dspark_active);
    assert(tx.committed_pos == 10 && !tx.carry_pending);

    tx.reset(3);
    assert(tx.dspark_active && tx.committed_pos == 3 && tx.carry_pending);
}

static void test_prefill_ced_dual_wave_executor() {
    comm_group          cg({ 4, comm_mode::INPROC_SHM, 2048 });
    multichip_scheduler sched({ 4, true, 2048, /*async_overlap=*/true });
    const auto          plan = dsv41_plan_prefill(4096, /*enable_ced=*/true);  // 2 enc waves, 2 dec waves + CED
    int                 ced_calls[4] = { 0, 0, 0, 0 };

    dsv41_step_ops ops;
    ops.attn = [](int, int, int, uint16_t *) {};
    ops.moe  = [](int, int, int, const uint16_t *, uint16_t *) {};
    ops.ced_project = [&](int r, int) { ++ced_calls[r]; };

    const auto s = dsv41_execute_prefill(cg, sched, plan, 16, 64, ops);
    assert(s.used_ced);
    assert(s.collectives_per_rank == plan.expected_collectives);
    for (int r = 0; r < 4; ++r) assert(ced_calls[r] == plan.enc_waves);
}

static void test_engram_host_prefetch_and_rollback() {
    // 1. Per-slot n-gram history commits ONLY accepted tokens (DSpark rejection rolls back draft tail).
    dsv41_dspark_state tx;
    const int32_t draft[5] = { 101, 202, 303, 404, 505 };
    tx.commit_ngram_tokens(draft, /*accepted=*/3);
    assert(tx.ngram_hist[0] == 101 && tx.ngram_hist[1] == 202 && tx.ngram_hist[2] == 303);
    tx.reset(0);
    assert(tx.ngram_hist[0] == 0 && tx.ngram_hist[2] == 0);

    // 2. Batch hash coalescing deduplicates shared-prefix n-grams across 8 concurrent requests.
    std::vector<int32_t> toks(8, 777);
    std::vector<int32_t> prev3(8 * 3, 0);
    for (int i = 0; i < 8; ++i) { prev3[i*3+0] = 10; prev3[i*3+1] = 20; prev3[i*3+2] = 30; }
    const auto coal = dsv41_coalesce_engram_hashes(1, toks.data(), prev3.data(), 8);
    assert(coal.raw_lookups == 8 * 24);
    assert(coal.unique_rows.size() <= 24);  // 8 identical prefix tokens collapse by 8x!
    assert(coal.dedup_ratio() >= 7.99f);

    // 3. Zero-stall async prefetch runs BEFORE L1/L14 apply in DP4 step.
    comm_group          cg({ 4, comm_mode::INPROC_SHM, 256 });
    multichip_scheduler sched({ 4, true, 256, true });
    dsv41_slot_pool     pool(4, 8, 1024);
    std::vector<dsv41_req_desc> reqs;
    for (int i = 0; i < 4; ++i) { pool.allocate_or_get(i, 4096); reqs.push_back({ i, 4, 4096, 1 }); }
    const auto bp = pool.build_batch_plan(reqs, false);
    std::atomic<int> prefetched_l1{0}, prefetched_l14{0}, applied_l1{0}, applied_l14{0};
    dsv41_step_ops ops;
    ops.engram_prefetch = [&](int l) { if (l == 1) prefetched_l1 = 1; if (l == 14) prefetched_l14 = 1; };
    ops.engram_apply    = [&](int, int l, int) {
        if (l == 1)  { assert(prefetched_l1.load() == 1);  ++applied_l1; }
        if (l == 14) { assert(prefetched_l14.load() == 1); ++applied_l14; }
    };
    ops.attn = [](int, int, int, uint16_t *) {};
    ops.moe  = [](int, int, int, const uint16_t *, uint16_t *) {};
    const auto sum = dsv41_execute_dp4_step(cg, sched, bp, 64, ops, false);
    assert(sum.collectives_per_rank == bp.expected_collectives);
    assert(applied_l1.load() == 4 && applied_l14.load() == 4);
}

static void test_replicated_decode_zero_attn_allgather() {
    const int T = 4, H = 64;
    auto run_mode = [&](dsv41_attn_parallel_mode mode, std::vector<std::vector<uint16_t>> & sink) {
        comm_group          cg({ 4, comm_mode::INPROC_SHM, 256 });
        multichip_scheduler sched({ 4, true, 256, true });
        dsv41_step_ops ops;
        ops.attn_mode = mode;
        ops.attn = [&](int rank, int layer, int, uint16_t * out) {
            if (mode == dsv41_attn_parallel_mode::REPLICATED_NO_COMM) {
                for (int r = 0; r < T; ++r)
                    for (int h = 0; h < H; ++h)
                        out[r * H + h] = (uint16_t) (((layer + 1) * 31 + r * 7 + h) & 0x3FFF);
            } else {
                for (int h = 0; h < H; ++h)
                    out[h] = (uint16_t) (((layer + 1) * 31 + rank * 7 + h) & 0x3FFF);
            }
        };
        ops.moe = [&](int rank, int layer, int, const uint16_t * attn_full, uint16_t * moe_partial) {
            std::memcpy(moe_partial, attn_full, (size_t) T * H * sizeof(uint16_t));
            if (layer == DSV41_LAYERS - 1) {
                std::memcpy(sink[rank].data(), attn_full, (size_t) T * H * sizeof(uint16_t));
            }
        };
        return dsv41_execute_verify_step(cg, sched, T, H, ops, /*run_dspark_draft=*/false);
    };

    std::vector<std::vector<uint16_t>> s_dp4(4, std::vector<uint16_t>(T * H));
    std::vector<std::vector<uint16_t>> s_rep(4, std::vector<uint16_t>(T * H));
    const auto sum_dp4 = run_mode(dsv41_attn_parallel_mode::DP4_ALLGATHER, s_dp4);
    const auto sum_rep = run_mode(dsv41_attn_parallel_mode::REPLICATED_NO_COMM, s_rep);
    assert(sum_dp4.collectives_per_rank == 80);
    assert(sum_rep.collectives_per_rank == 40);
    for (int r = 0; r < 4; ++r) {
        assert(s_dp4[r] == s_rep[r]);
    }
}

static void test_pingpong_dual_microbatch_overlap() {
    const int T = 8, H = 64, N_MB = 2;
    comm_group          cg({ 4, comm_mode::INPROC_SHM, 256 });
    multichip_scheduler sched({ 4, true, 256, /*async_overlap=*/true });

    std::vector<std::vector<uint16_t>> mb_out(N_MB, std::vector<uint16_t>(T * H, 0));
    dsv41_step_ops ops;
    ops.attn_mode = dsv41_attn_parallel_mode::REPLICATED_NO_COMM;
    ops.attn = [&](int /*rank*/, int layer, int mb, uint16_t * out) {
        for (int i = 0; i < T * H; ++i) out[i] = f32_to_bf16(0.25f * (float) ((layer + mb + i) % 7 + 1));
    };
    ops.moe = [&](int rank, int layer, int mb, const uint16_t * attn_full, uint16_t * moe_partial) {
        for (int i = 0; i < T * H; ++i) {
            const float v = bf16_to_f32(attn_full[i]) * (float) (rank + 1) * 0.1f;
            moe_partial[i] = f32_to_bf16(v);
        }
        if (layer == DSV41_LAYERS - 1 && rank == 0) {
            std::memcpy(mb_out[mb].data(), attn_full, (size_t) T * H * sizeof(uint16_t));
        }
    };
    const auto sum = dsv41_execute_pingpong_decode(cg, sched, N_MB, T, H, ops, /*run_dspark_draft=*/false);
    // 40 layers x 2 microbatches = 80 collectives (50% fewer than 160 without REPLICATED_NO_COMM!)
    assert(sum.collectives_per_rank == 80);
    assert(sum.waves_executed == N_MB);
    assert(mb_out[0][0] != mb_out[1][0]);
}


static void test_tribucket_routing_and_edge_cases() {
    assert(dsv41_bucket_rows(1) == 8 && dsv41_bucket_index(1) == 0);
    assert(dsv41_bucket_rows(8) == 8 && dsv41_bucket_index(8) == 0);
    assert(dsv41_bucket_rows(9) == 16 && dsv41_bucket_index(9) == 1);
    assert(dsv41_bucket_rows(16) == 16 && dsv41_bucket_index(16) == 1);
    assert(dsv41_bucket_rows(17) == 32 && dsv41_bucket_index(17) == 2);
    assert(dsv41_bucket_rows(32) == 32 && dsv41_bucket_index(32) == 2);

    // Edge case 1: n_tokens=1 at pos=0 -> T=8, end_carry_pending=true.
    const auto p1 = dsv41_plan_tribucket_steps(/*start_pos=*/0, /*n_tokens=*/1, /*context_len=*/4096);
    assert(p1.ok && p1.steps.size() == 1);
    assert(p1.steps[0].start_pos == 0 && p1.steps[0].valid_tokens == 1 && !p1.steps[0].carry_replayed);
    assert(p1.steps[0].bucket_rows == 8 && p1.end_pos == 1 && p1.end_carry_pending);

    // Edge case 2: odd pos=1 with n_tokens=1 -> replays pos=0, writes even-aligned pair in T=8.
    const auto p2 = dsv41_plan_tribucket_steps(/*start_pos=*/1, /*n_tokens=*/1, /*context_len=*/4096);
    assert(p2.ok && p2.steps.size() == 1);
    assert(p2.steps[0].start_pos == 0 && p2.steps[0].replay_tokens == 1 && p2.steps[0].valid_tokens == 1);
    assert(p2.steps[0].carry_replayed && p2.steps[0].bucket_rows == 8 && p2.end_pos == 2 && !p2.end_carry_pending);

    // Edge case 3: odd pos=7 with n_tokens=32 -> Step0: pos=6 replay 1 + 31 = 32 (T=32), Step1: pos=38 + 1 (T=8).
    const auto p3 = dsv41_plan_tribucket_steps(/*start_pos=*/7, /*n_tokens=*/32, /*context_len=*/4096);
    assert(p3.ok && p3.steps.size() == 2);
    assert(p3.steps[0].start_pos == 6 && p3.steps[0].replay_tokens == 1 && p3.steps[0].valid_tokens == 31 && p3.steps[0].bucket_rows == 32);
    assert(p3.steps[1].start_pos == 38 && p3.steps[1].replay_tokens == 0 && p3.steps[1].valid_tokens == 1 && p3.steps[1].bucket_rows == 8);
    assert(p3.end_pos == 39 && p3.end_carry_pending);

    // Edge case 4: multi-bucket prompt n_tokens=48 -> T=32 + T=16.
    const auto p4 = dsv41_plan_tribucket_steps(0, 48, 4096);
    assert(p4.ok && p4.steps.size() == 2);
    assert(p4.steps[0].bucket_rows == 32 && p4.steps[1].bucket_rows == 16 && p4.end_pos == 48 && !p4.end_carry_pending);

    // Edge case 5: exact context_len boundary (pos=4095, n_tokens=1, ctx=4096) succeeds; overflow rejected cleanly.
    const auto p_edge = dsv41_plan_tribucket_steps(4095, 1, 4096);
    assert(p_edge.ok && p_edge.steps.size() == 1 && p_edge.steps[0].start_pos == 4094 && p_edge.end_pos == 4096);
    assert(!dsv41_plan_tribucket_steps(4096, 1, 4096).ok);
    assert(!dsv41_plan_tribucket_steps(4090, 10, 4096).ok);
    assert(!dsv41_plan_tribucket_steps(-1, 1, 4096).ok);
    assert(!dsv41_plan_tribucket_steps(0, 0, 4096).ok);
}

static std::string make_synthetic_54_aot_manifest_json() {
    std::ostringstream oss;
    oss << "{\n  \"count\": 54,\n  \"entries\": {\n";
    bool first = true;
    auto add = [&](const std::string & key, const std::string & fn) {
        if (!first) oss << ",\n";
        first = false;
        oss << "    \"" << key << "\": { \"filename\": \"" << fn << "\" }";
    };
    const int buckets[3] = { 8, 16, 32 };
    for (int t : buckets) {
        const std::string ts = std::to_string(t);
        add("k=attention_opt|prec=native|T=" + ts + "|mode=swa_L00|ctx=4096|slab=256", "attn_swa_t" + ts + ".axmodel");
        add("k=attention_opt|prec=native|T=" + ts + "|mode=full_L02|ctx=4096|slab=256", "attn_full_t" + ts + ".axmodel");
        add("k=attention_opt|prec=native|T=" + ts + "|mode=reuse_L03|ctx=4096|slab=256", "attn_r2_t" + ts + ".axmodel");
        add("k=attention_opt|prec=native|T=" + ts + "|mode=publish_L20|ctx=4096|slab=256", "attn_pub_t" + ts + ".axmodel");
        add("k=attention_opt|prec=native|T=" + ts + "|mode=reuse_L21|ctx=4096|slab=256", "attn_r1_t" + ts + ".axmodel");
        add("k=attention_opt|prec=native|T=" + ts + "|mode=" + (t == 16 ? "reindex_L24" : "reindex_L32") + "|ctx=4096|slab=256",
            "attn_reidx_t" + ts + ".axmodel");
        add("k=dspark_main_proj|prec=mxfp8|T=" + ts, "dspark_main_proj_t" + ts + ".axmodel");
        for (int r = 0; r < 4; ++r) {
            const std::string rs = std::to_string(r);
            add("k=moe_opt_r" + rs + "|prec=native|T=" + ts, "moe_r" + rs + "_t" + ts + ".axmodel");
            add("k=lm_head_fused_r" + rs + "|prec=bf16|T=" + ts, "lm_r" + rs + "_t" + ts + ".axmodel");
        }
    }
    add("k=dspark_mtp_attn_c4|prec=native|T=8", "dspark_mtp_attn_t8.axmodel");
    for (int r = 0; r < 4; ++r) {
        const std::string rs = std::to_string(r);
        add("k=mtp_moe_r" + rs + "|prec=native|T=8", "mtp_moe_r" + rs + "_t8.axmodel");
        add("k=mtp_head_fused_r" + rs + "|prec=bf16|T=8", "mtp_head_r" + rs + "_t8.axmodel");
    }
    oss << "\n  },\n  \"metadata\": { \"contexts\": [4096], \"decode_rows\": [8, 16, 32], \"dspark_v2\": true, \"slab\": 256 },\n  \"schema_version\": 1\n}\n";
    return oss.str();
}

static void test_strict_aot_54_model_manifest_parse() {
    dsv41_aot_manifest aot;
    const bool ok = dsv41_parse_aot_manifest_json(make_synthetic_54_aot_manifest_json(), 4, aot);
    assert(ok);
    assert(aot.schema_version == 1);
    assert(aot.entry_count == 54);
    assert(aot.mapped_entries == 54);
    assert(aot.context_len == 4096);
    assert(aot.slab == 256);
    assert(aot.dspark_v2);
    // 18 attn + 3 dspark_main_proj + 1 dspark_mtp_attn = 22 shared roles.
    assert(aot.shared_roles.size() == 22);
    assert(aot.rank_roles.size() == 4);
    for (int r = 0; r < 4; ++r) {
        // 3 moe + 3 lm_head_fused + 1 mtp_moe + 1 mtp_head_fused = 8 rank-specific roles.
        assert(aot.rank_roles[(size_t) r].size() == 8);
    }
}


static void test_nvfp4_to_mxfp4_and_markov_and_logits_writeback() {
    // 1. NVFP4-g16 -> MXFP4-g32 bit-exact conversion check (non-zero & zero blocks)
    {
        const int64_t rows = 2, width = 64, half_cols = 32, scale_cols = 4;
        std::vector<uint8_t> packed_in((size_t) (rows * half_cols), 0);
        std::vector<uint8_t> scale_fp8((size_t) (rows * scale_cols), 0x38u);  // 1.0 in FP8-E4M3 (e=7, m=0)
        // Row 0: code 4 (+2.0) and code 12 (-2.0); Row 1: all zeros
        for (int64_t i = 0; i < half_cols; ++i) {
            packed_in[(size_t) i] = static_cast<uint8_t>((12u << 4) | 4u);
        }
        std::vector<uint8_t> packed_out((size_t) (rows * half_cols), 0);
        std::vector<uint8_t> scale_e8m0((size_t) (rows * (width / 32)), 0);
        dsv41_nvfp4_g16_to_mxfp4_g32(packed_in.data(), scale_fp8.data(), 1.0f,
                                     packed_out.data(), scale_e8m0.data(), rows, half_cols, scale_cols);
        // Row 0 amax = 2.0 -> ceil(log2(2/6)) = -1 -> e8m0 = 126, inv = 2.0 -> +/-4.0 encodes to codes 6 & 14
        assert(scale_e8m0[0] == 126u && scale_e8m0[1] == 126u);
        for (int64_t i = 0; i < half_cols; ++i) {
            assert((packed_out[(size_t) i] & 0x0Fu) == 6u);
            assert((packed_out[(size_t) i] >> 4) == 14u);
        }
        // Row 1 all zero -> exp_i = 0 -> e8m0 = 127, codes = 0
        assert(scale_e8m0[2] == 127u && scale_e8m0[3] == 127u);
        for (int64_t i = 0; i < half_cols; ++i) {
            assert(packed_out[(size_t) (half_cols + i)] == 0u);
        }
    }

    // 2. DSpark 5-step Markov rank-256 draft across 4 vocab shards (N0 bit-exact vs scalar reference)
    {
        constexpr int W = 4, V_SHARD = 32, MR = 32, BS = 5;
        constexpr int V_TOTAL = W * V_SHARD;
        std::vector<float> embed((size_t) V_TOTAL * MR);
        for (int t = 0; t < V_TOTAL; ++t) {
            for (int k = 0; k < MR; ++k) {
                embed[(size_t) t * MR + k] = 0.05f * (float) (((t * 7 + k * 3) % 11) - 5);
            }
        }
        std::vector<std::vector<float>>    head_shard(W, std::vector<float>((size_t) V_SHARD * MR));
        std::vector<std::vector<uint16_t>> base_shard(W, std::vector<uint16_t>((size_t) BS * V_SHARD));
        for (int r = 0; r < W; ++r) {
            for (int j = 0; j < V_SHARD; ++j) {
                for (int k = 0; k < MR; ++k) {
                    head_shard[r][(size_t) j * MR + k] = 0.04f * (float) (((r * 13 + j * 5 + k) % 9) - 4);
                }
            }
            for (int di = 0; di < BS; ++di) {
                for (int j = 0; j < V_SHARD; ++j) {
                    base_shard[r][(size_t) di * V_SHARD + j] = f32_to_bf16(0.1f * (float) ((r + di + j) % 7));
                }
            }
        }
        // Compute sequential reference
        std::vector<int32_t> ref_drafts(BS, 0);
        int32_t prev = 7;
        for (int di = 0; di < BS; ++di) {
            float best_v = -1e38f;
            int32_t best_id = 0;
            for (int r = 0; r < W; ++r) {
                for (int j = 0; j < V_SHARD; ++j) {
                    float dot = 0.0f;
                    for (int k = 0; k < MR; ++k) {
                        dot += head_shard[r][(size_t) j * MR + k] * embed[(size_t) prev * MR + k];
                    }
                    const float sc = bf16_to_f32(base_shard[r][(size_t) di * V_SHARD + j]) + dot;
                    if (sc > best_v) {
                        best_v  = sc;
                        best_id = r * V_SHARD + j;
                    }
                }
            }
            ref_drafts[di] = best_id;
            prev           = best_id;
        }
        comm_group          cg({ W, comm_mode::INPROC_SHM, 256 });
        multichip_scheduler sched({ W, true, 256, false });
        std::vector<std::vector<int32_t>> rank_drafts(W, std::vector<int32_t>(BS, -1));
        sched.run_ranks([&](int r) {
            assert(dsv41_markov_draft_step(base_shard[r].data(), embed.data(), head_shard[r].data(),
                                           V_SHARD, MR, r * V_SHARD, 7, BS, r, cg, rank_drafts[r].data()));
        });
        for (int r = 0; r < W; ++r) {
            assert(rank_drafts[r] == ref_drafts);
        }
    }

    // 3. Logits row writeback check (clear_background=true & false)
    {
        std::vector<float> logits(128, 0.0f);
        dsv41_write_output_logits_row(logits.data(), 128, 42, 9.75f, true);
        for (int i = 0; i < 128; ++i) {
            if (i == 42) assert(logits[(size_t) i] == 9.75f);
            else assert(logits[(size_t) i] < -1e8f);
        }
        dsv41_write_output_logits_row(logits.data(), 128, 99, 12.5f, false);
        assert(logits[42] == 9.75f && logits[99] == 12.5f);
    }
}

static void test_wave2_60_entry_manifest_and_kv_capacity() {
    assert(dsv41_kv_pool_capacity(4096, 32, 2) == 4096);
    assert(dsv41_kv_pool_capacity(4096, 32, 1) == 8192);
    assert(dsv41_kv_pool_capacity(4096, 8, 2) == 4096);
    assert(dsv41_kv_pool_capacity(16, 8, 2) == 16);

    // 54 core entries + 6 optional attention_opt_tree entries for T=16 (60 total) + 1 unknown optional entry.
    const std::string json = R"({
        "schema_version": 1,
        "count": 61,
        "metadata": {"contexts": [4096], "decode_rows": [8, 16, 32], "slab": 256, "dspark_v2": true, "wave2_rba": true},
        "entries": {
            "k=attention_opt|prec=native|T=16|mode=swa_L00|ctx=4096|slab=256": {"filename": "attn_swa_16.axmodel"},
            "k=attention_opt|prec=native|T=16|mode=full_L02|ctx=4096|slab=256": {"filename": "attn_full_16.axmodel"},
            "k=attention_opt|prec=native|T=16|mode=reuse_L03|ctx=4096|slab=256": {"filename": "attn_r2_16.axmodel"},
            "k=attention_opt|prec=native|T=16|mode=publish_L20|ctx=4096|slab=256": {"filename": "attn_pub_16.axmodel"},
            "k=attention_opt|prec=native|T=16|mode=reuse_L21|ctx=4096|slab=256": {"filename": "attn_r1_16.axmodel"},
            "k=attention_opt|prec=native|T=16|mode=reindex_L32|ctx=4096|slab=256": {"filename": "attn_reidx_16.axmodel"},
            "k=attention_opt_tree|prec=native|T=16|mode=swa_L00|ctx=4096|slab=256": {"filename": "tree_swa_16.axmodel"},
            "k=attention_opt_tree|prec=native|T=16|mode=full_L02|ctx=4096|slab=256": {"filename": "tree_full_16.axmodel"},
            "k=attention_opt_tree|prec=native|T=16|mode=reuse_L03|ctx=4096|slab=256": {"filename": "tree_r2_16.axmodel"},
            "k=attention_opt_tree|prec=native|T=16|mode=publish_L20|ctx=4096|slab=256": {"filename": "tree_pub_16.axmodel"},
            "k=attention_opt_tree|prec=native|T=16|mode=reuse_L21|ctx=4096|slab=256": {"filename": "tree_r1_16.axmodel"},
            "k=attention_opt_tree|prec=native|T=16|mode=reindex_L32|ctx=4096|slab=256": {"filename": "tree_reidx_16.axmodel"},
            "k=future_optional_kernel|prec=native|T=64": {"filename": "future_64.axmodel"},
            "k=moe_opt_r0|prec=native|T=16": {"filename": "moe_r0_16.axmodel"},
            "k=lm_head_fused_r0|prec=bf16|T=16": {"filename": "lm_r0_16.axmodel"},
            "k=dspark_main_proj|prec=mxfp8|T=16": {"filename": "mp_16.axmodel"}
        }
    })";
    dsv41_aot_manifest m;
    assert(dsv41_parse_aot_manifest_json(json, 4, m));
    assert(m.mapped_entries == 9);
    assert(m.optional_entries == 7);
    assert(m.shared_roles.at("attn_swa_t16") == "attn_swa_16.axmodel");
    assert(m.shared_roles.at("attn_full_t16") == "attn_full_16.axmodel");
    assert(m.optional_roles.at("attn_tree_swa_t16") == "tree_swa_16.axmodel");
    assert(m.optional_roles.at("attn_tree_reindex_t16") == "tree_reidx_16.axmodel");
    assert(m.rank_roles[0].at("moe_t16") == "moe_r0_16.axmodel");
    assert(m.rank_roles[0].at("lm_head_fused_t16") == "lm_r0_16.axmodel");
}

static void test_multiseq_packing_pp2_ngram_and_packers() {
    // 1. Multi-sequence dynamic packing (-np 1, 2, 4, 8): C=1/2/4 share 1 weight read, C=8 splits to PP2!
    {
        auto p1 = dsv41_plan_multiseq_batch({ { 0, 1, 0 } }, 32, true);
        assert(p1.ok && !p1.use_pp2 && p1.microbatches.size() == 1 && p1.microbatches[0].bucket_rows == 8);

        auto p2 = dsv41_plan_multiseq_batch({ { 0, 4, 0 }, { 1, 4, 0 } }, 32, true);
        assert(p2.ok && !p2.use_pp2 && p2.microbatches.size() == 1 && p2.microbatches[0].bucket_rows == 8);
        assert(p2.microbatches[0].slices.size() == 2 && p2.microbatches[0].slices[1].dst_row_start == 4);

        auto p4 = dsv41_plan_multiseq_batch({ { 0, 4, 0 }, { 1, 4, 0 }, { 2, 4, 0 }, { 3, 4, 0 } }, 32, true);
        assert(p4.ok && !p4.use_pp2 && p4.microbatches.size() == 1 && p4.microbatches[0].bucket_rows == 16);

        std::vector<dsv41_req_desc> c8;
        for (int s = 0; s < 8; ++s) c8.push_back({ s, 4, 0 });
        auto p8 = dsv41_plan_multiseq_batch(c8, 32, true);
        assert(p8.ok && p8.use_pp2 && p8.microbatches.size() == 2);
        assert(p8.microbatches[0].buf_bank == 0 && p8.microbatches[0].bucket_rows == 16 && p8.microbatches[0].slices.size() == 4);
        assert(p8.microbatches[1].buf_bank == 1 && p8.microbatches[1].bucket_rows == 16 && p8.microbatches[1].slices.size() == 4);

        // Verified OFF fallback (allow_pp2=false) packs C=8 x 4 into single T=32 bucket.
        auto p8_off = dsv41_plan_multiseq_batch(c8, 32, false);
        assert(p8_off.ok && !p8_off.use_pp2 && p8_off.microbatches.size() == 1 && p8_off.microbatches[0].bucket_rows == 32);
    }

    // 2. Zero-alloc CPU P0 N-gram / Prompt-Lookup draft (4-gram / 3-gram / 2-gram + OFF fallback)
    {
        dsv41_ngram_draft ng;
        const int32_t seq[] = { 10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40 };
        ng.observe_batch(seq, 12);
        int32_t draft[4] = {};
        const int n = ng.propose(draft, 4, /*enabled=*/true);
        assert(n == 4 && draft[0] == 50 && draft[1] == 60 && draft[2] == 70 && draft[3] == 80);
        // Verified OFF toggle returns 0
        assert(ng.propose(draft, 4, /*enabled=*/false) == 0);
        ng.reset();
        assert(ng.history_len() == 0 && ng.propose(draft, 4, true) == 0);
    }

    // 3. MXFP8 LM-Head manifest parsing alongside BF16 + optional tree models
    {
        const std::string j = R"({
            "schema_version": 1,
            "count": 4,
            "metadata": {"contexts": [4096], "decode_rows": [8, 16, 32], "slab": 256, "dspark_v2": true},
            "entries": {
                "k=lm_head_fused_r0|prec=bf16|T=8": {"filename": "lm_bf16_r0_8.axmodel"},
                "k=lm_head_fused_r0|prec=mxfp8|T=8": {"filename": "lm_fp8_r0_8.axmodel"},
                "k=attention_opt|prec=native|T=8|mode=swa_L00|ctx=4096|slab=256": {"filename": "swa_8.axmodel"},
                "k=attention_opt_tree|prec=native|T=16|mode=swa_L00|ctx=4096|slab=256": {"filename": "tree_swa_16.axmodel"}
            }
        })";
        dsv41_aot_manifest m;
        assert(dsv41_parse_aot_manifest_json(j, 4, m));
        assert(m.has_mxfp8_lm_head);
        assert(m.rank_roles[0].at("lm_head_fused_t8") == "lm_bf16_r0_8.axmodel");
        assert(m.rank_roles[0].at("lm_head_fused_mxfp8_t8") == "lm_fp8_r0_8.axmodel");
        assert(m.optional_roles.at("attn_tree_swa_t16") == "tree_swa_16.axmodel");
    }

    // 4. Bit-exact BF16->MXFP8-g32 & BF16->MXFP4-g32 & FP8-block128->MXFP4-g32 packers
    {
        auto to_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        };
        std::vector<uint16_t> bf16(64);
        for (int i = 0; i < 32; ++i) bf16[(size_t) i] = to_bf16(static_cast<float>(i - 16) * 0.25f);
        for (int i = 32; i < 64; ++i) bf16[(size_t) i] = to_bf16(0.0f);

        std::vector<uint8_t> q8(64), s8(2), q4(32), s4(2);
        dsv41_pack_bf16_to_mxfp8_g32(bf16.data(), q8.data(), s8.data(), 1, 64);
        dsv41_pack_bf16_to_mxfp4_g32(bf16.data(), q4.data(), s4.data(), 1, 64);
        assert(s8[1] == 127u && s4[1] == 127u);  // zero block -> e8m0=127
        assert(s8[0] != 0u && s4[0] != 0u);

        std::vector<uint8_t> fp8_in(64, 0x38u);  // 1.0 in E4M3FN
        float bs[1] = { 2.0f };
        std::vector<uint8_t> q8b(64), s8b(2), q4b(32), s4b(2);
        dsv41_fp8_block128_to_mxfp8_g32(fp8_in.data(), bs, q8b.data(), s8b.data(), 1, 64, 1);
        dsv41_fp8_block128_to_mxfp4_g32(fp8_in.data(), bs, q4b.data(), s4b.data(), 1, 64, 1);
        assert(q8b[0] != 0u && q4b[0] != 0u);
    }
}

static void test_prefill_t64_t128_buckets_and_skip_tail() {
    assert(dsv41_bucket_rows(33) == 64 && dsv41_bucket_index(33) == 3);
    assert(dsv41_bucket_rows(64) == 64 && dsv41_bucket_index(64) == 3);
    assert(dsv41_bucket_rows(65) == 128 && dsv41_bucket_index(65) == 4);
    assert(dsv41_bucket_rows(128) == 128 && dsv41_bucket_index(128) == 4);

    // 1. Default max_bucket=32 falls back to T=32 chunks with is_final_chunk only on the last step.
    auto p32 = dsv41_plan_tribucket_steps(0, 96, 4096, 32);
    assert(p32.ok && p32.steps.size() == 3);
    assert(!p32.steps[0].is_final_chunk && !p32.steps[1].is_final_chunk && p32.steps[2].is_final_chunk);
    assert(p32.steps[0].bucket_rows == 32 && p32.steps[2].bucket_rows == 32);

    // 2. max_bucket=64 chunks 96 tokens into [T=64 (skip tail), T=32 (final tail)].
    auto p64 = dsv41_plan_tribucket_steps(0, 96, 4096, 64);
    assert(p64.ok && p64.steps.size() == 2);
    assert(p64.steps[0].bucket_rows == 64 && !p64.steps[0].is_final_chunk);
    assert(p64.steps[1].bucket_rows == 32 && p64.steps[1].is_final_chunk);

    // 3. max_bucket=128 handles 96 tokens in a single T=128 pass (final tail on).
    auto p128 = dsv41_plan_tribucket_steps(0, 96, 4096, 128);
    assert(p128.ok && p128.steps.size() == 1 && p128.steps[0].bucket_rows == 128 && p128.steps[0].is_final_chunk);

    // 4. Multi-seq oversized prefill chunking marks intermediate chunks run_tails=false.
    auto pm = dsv41_plan_multiseq_batch({ { 0, 128, 0 } }, 64, false);
    assert(pm.ok && pm.microbatches.size() == 2);
    assert(pm.microbatches[0].bucket_rows == 64 && !pm.microbatches[0].run_tails);
    assert(pm.microbatches[1].bucket_rows == 64 && pm.microbatches[1].run_tails);

    // 5. Manifest parses T=64/128 attention_opt, moe_opt_r*, lmh_mxfp8_r*, dspark_main_proj_c4 cleanly.
    const std::string jm = R"({
        "schema_version": 1,
        "count": 6,
        "metadata": {"contexts": [4096], "decode_rows": [8, 16, 32, 64, 128], "slab": 256, "dspark_v2": true},
        "entries": {
            "k=attention_opt|prec=native|T=64|mode=swa_L00|ctx=4096|slab=256": {"filename": "swa_64.axmodel"},
            "k=attention_opt|prec=native|T=128|mode=swa_L00|ctx=4096|slab=256": {"filename": "swa_128.axmodel"},
            "k=moe_opt_r0|prec=native|T=64": {"filename": "moe_r0_64.axmodel"},
            "k=moe_opt_r0|prec=native|T=128": {"filename": "moe_r0_128.axmodel"},
            "k=lmh_mxfp8_r0|prec=mxfp8|T=64": {"filename": "lmh_r0_64.axmodel"},
            "k=dspark_main_proj_c4|prec=mxfp8|T=64": {"filename": "mp_64.axmodel"}
        }
    })";
    dsv41_aot_manifest m;
    assert(dsv41_parse_aot_manifest_json(jm, 4, m));
    assert(m.max_bucket_rows == 128 && m.has_mxfp8_lm_head);
    assert(m.shared_roles.at("attn_swa_t64") == "swa_64.axmodel");
    assert(m.shared_roles.at("attn_swa_t128") == "swa_128.axmodel");
    assert(m.rank_roles[0].at("moe_t64") == "moe_r0_64.axmodel");
    assert(m.rank_roles[0].at("moe_t128") == "moe_r0_128.axmodel");
    assert(m.rank_roles[0].at("lm_head_fused_mxfp8_t64") == "lmh_r0_64.axmodel");
    assert(m.shared_roles.at("dspark_main_proj_t64") == "mp_64.axmodel");
}

static void test_fast_packers_bit_exact_and_optional_bench() {
    // 1. Exhaustive bit-exactness verification: GGML_AXERA_FAST_PACK=1 vs GGML_AXERA_FAST_PACK=0
    //    across all 5 packers (NVFP4->MXFP4, BF16->MXFP8, BF16->MXFP4, FP8-b128->MXFP8, FP8-b128->MXFP4).
    const int64_t R = 64, C = 256, H = C / 2, G32 = C / 32, G16 = C / 16, SC128 = C / 128;
    std::vector<uint8_t>  nv_in((size_t) R * H), nv_sc((size_t) R * G16);
    std::vector<uint16_t> bf_in((size_t) R * C);
    std::vector<uint8_t>  fp8_in((size_t) R * C);
    std::vector<float>    blk_sc((size_t) ((R + 127) / 128) * SC128);

    uint32_t rng = 0x13579BDFu;
    auto next_u32 = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (size_t i = 0; i < nv_in.size(); ++i) nv_in[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
    for (size_t i = 0; i < nv_sc.size(); ++i) nv_sc[i] = static_cast<uint8_t>(i & 0xFFu);
    for (size_t i = 0; i < fp8_in.size(); ++i) fp8_in[i] = static_cast<uint8_t>((i + (next_u32() & 0xFFu)) & 0xFFu);
    for (size_t i = 0; i < blk_sc.size(); ++i) blk_sc[i] = 0.01f * static_cast<float>((i % 7) + 1) * ((i & 1) ? -1.0f : 1.0f);
    for (size_t i = 0; i < bf_in.size(); ++i) {
        // Cover zeros, negative zeros, subnormals, normal values, large values (>448)
        float v = 0.0f;
        if (i % 17 == 0) v = 0.0f;
        else if (i % 17 == 1) v = -0.0f;
        else if (i % 17 == 2) v = 1e-3f * ((i & 2) ? -1.0f : 1.0f);
        else if (i % 17 == 3) v = 500.0f * ((i & 2) ? -1.0f : 1.0f);
        else v = (static_cast<float>(static_cast<int32_t>(next_u32() % 20001u) - 10000) * 0.0137f);
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        bf_in[i] = static_cast<uint16_t>(u >> 16);
    }

    auto run_all = [&](int fast_flag,
                       std::vector<uint8_t> & o1q, std::vector<uint8_t> & o1s,
                       std::vector<uint8_t> & o2q, std::vector<uint8_t> & o2s,
                       std::vector<uint8_t> & o3q, std::vector<uint8_t> & o3s,
                       std::vector<uint8_t> & o4q, std::vector<uint8_t> & o4s,
                       std::vector<uint8_t> & o5q, std::vector<uint8_t> & o5s) {
        setenv("GGML_AXERA_FAST_PACK", fast_flag ? "1" : "0", 1);
        o1q.assign((size_t) R * H, 0); o1s.assign((size_t) R * G32, 0);
        dsv41_nvfp4_g16_to_mxfp4_g32(nv_in.data(), nv_sc.data(), 0.375f, o1q.data(), o1s.data(), R, H, G16);
        o2q.assign((size_t) R * C, 0); o2s.assign((size_t) R * G32, 0);
        dsv41_pack_bf16_to_mxfp8_g32(bf_in.data(), o2q.data(), o2s.data(), R, C);
        o3q.assign((size_t) R * H, 0); o3s.assign((size_t) R * G32, 0);
        dsv41_pack_bf16_to_mxfp4_g32(bf_in.data(), o3q.data(), o3s.data(), R, C);
        o4q.assign((size_t) R * C, 0); o4s.assign((size_t) R * G32, 0);
        dsv41_fp8_block128_to_mxfp8_g32(fp8_in.data(), blk_sc.data(), o4q.data(), o4s.data(), R, C, SC128);
        o5q.assign((size_t) R * H, 0); o5s.assign((size_t) R * G32, 0);
        dsv41_fp8_block128_to_mxfp4_g32(fp8_in.data(), blk_sc.data(), o5q.data(), o5s.data(), R, C, SC128);
    };

    const char * prev_fp_env = std::getenv("GGML_AXERA_FAST_PACK");
    const std::string prev_fp_str = prev_fp_env ? std::string(prev_fp_env) : std::string();
    std::vector<uint8_t> f1q, f1s, f2q, f2s, f3q, f3s, f4q, f4s, f5q, f5s;
    std::vector<uint8_t> r1q, r1s, r2q, r2s, r3q, r3s, r4q, r4s, r5q, r5s;
    run_all(1, f1q, f1s, f2q, f2s, f3q, f3s, f4q, f4s, f5q, f5s);
    run_all(0, r1q, r1s, r2q, r2s, r3q, r3s, r4q, r4s, r5q, r5s);
    if (prev_fp_env) setenv("GGML_AXERA_FAST_PACK", prev_fp_str.c_str(), 1);
    else unsetenv("GGML_AXERA_FAST_PACK");

    assert(f1q == r1q && f1s == r1s);
    assert(f2q == r2q && f2s == r2s);
    assert(f3q == r3q && f3s == r3s);
    assert(f4q == r4q && f4s == r4s);
    assert(f5q == r5q && f5s == r5s);

    // 2. Optional 1-layer real-shape CPU packing microbenchmark (DSV41_RUN_PACK_BENCH=1)
    if (const char * b = std::getenv("DSV41_RUN_PACK_BENCH"); b && b[0] == '1') {
        const int nt = dsv41_load_threads();
        // Attention dense (~130M FP8 elements, packed ONCE per layer)
        const int64_t ar = 25344, ac = 5120;
        std::vector<uint8_t> afp8((size_t) ar * ac, 0x38u);
        std::vector<float>   abs((size_t) ((ar + 127) / 128) * (ac / 128), 0.25f);
        std::vector<uint8_t> aq((size_t) ar * ac), asc((size_t) ar * (ac / 32));
        const auto t0 = std::chrono::steady_clock::now();
        dsv41_fp8_block128_to_mxfp8_g32(afp8.data(), abs.data(), aq.data(), asc.data(), ar, ac, ac / 128);
        const auto t1 = std::chrono::steady_clock::now();

        // 96 local experts x 3 projections ([2304, 2560] x2 + [5120, 1152] x1 = 17.7MB/expert)
        const int64_t er = 2304, eh = 2560, eg16 = 320, eg32 = 160;
        std::vector<uint8_t> ein((size_t) er * eh, 0x5Au), esc((size_t) er * eg16, 0x3Cu);
        std::vector<uint8_t> eout((size_t) nt * (size_t) er * eh), eout_s((size_t) nt * (size_t) er * eg32);
        const auto t2 = std::chrono::steady_clock::now();
        std::atomic<int> next_p{ 0 };
        const int total_projs = 96 * 3;  // 1 card's 96 experts (x4 = 384 experts for all 4 cards)
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) {
            ths.emplace_back([&, t]() {
                uint8_t * dq = eout.data() + (size_t) t * (size_t) er * eh;
                uint8_t * ds = eout_s.data() + (size_t) t * (size_t) er * eg32;
                while (next_p.fetch_add(1, std::memory_order_relaxed) < total_projs) {
                    dsv41_nvfp4_g16_to_mxfp4_g32(ein.data(), esc.data(), 0.25f, dq, ds, er, eh, eg16);
                }
            });
        }
        for (auto & th : ths) th.join();
        const auto t3 = std::chrono::steady_clock::now();

        // TP4 LM-Head shard [32320, 5120] BF16 -> MXFP8 (once per rank across whole model)
        const int64_t lr = 32320, lc = 5120;
        std::vector<uint16_t> lbf((size_t) lr * lc, 0x3F80u);
        std::vector<uint8_t>  lq((size_t) lr * lc), lsc((size_t) lr * (lc / 32));
        const auto t4 = std::chrono::steady_clock::now();
        dsv41_pack_bf16_to_mxfp8_g32(lbf.data(), lq.data(), lsc.data(), lr, lc);
        const auto t5 = std::chrono::steady_clock::now();

        const double attn_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double exp1_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        const double lmh1_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();
        const double layer_4card_s = (attn_ms + 4.0 * exp1_ms) / 1000.0;
        const double total_40l_4card_s = 40.0 * layer_4card_s + 4.0 * (lmh1_ms / 1000.0);
        std::printf("[PACK_BENCH threads=%d] attn_1x=%.1fms exp_96(1card)=%.1fms lmh_shard=%.1fms => 1_layer(4cards)=%.2fs, 40L_pack(4cards)=%.1fs\n",
                    nt, attn_ms, exp1_ms, lmh1_ms, layer_4card_s, total_40l_4card_s);
    }
}

int main() {
    test_layer_schedule_40();
    test_ced_planner_boundaries();
    test_4chip_vs_1chip_40layer_n0_exact();
    test_dspark_tx_and_vocab_argmax();
    test_prefill_ced_dual_wave_executor();
    test_engram_host_prefetch_and_rollback();
    test_replicated_decode_zero_attn_allgather();
    test_pingpong_dual_microbatch_overlap();
    test_tribucket_routing_and_edge_cases();
    test_strict_aot_54_model_manifest_parse();
    test_nvfp4_to_mxfp4_and_markov_and_logits_writeback();
    test_wave2_60_entry_manifest_and_kv_capacity();
    test_multiseq_packing_pp2_ngram_and_packers();
    test_prefill_t64_t128_buckets_and_skip_tail();
    test_fast_packers_bit_exact_and_optional_bench();
    std::printf("test-dsv41-adapter: ALL PASS\n");
    return 0;
}
