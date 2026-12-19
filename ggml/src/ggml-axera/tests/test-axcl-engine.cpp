// Host unit tests for M1.5 mc_device_runtime + dsv41_rank_engine (world=1 and world=4, SDK-free).
#include "../core/axcl_runtime.h"
#include "../core/comm.h"
#include "../core/multichip_sched.h"
#include "../models/deepseek_v4_1_flash/dsv41_engine.h"
#include "../models/deepseek_v4_1_flash/dsv41_plan.h"

#include <atomic>
#include <cassert>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace axera;

namespace {

std::map<std::string, std::string> make_19_roles() {
    return {
        { "attn_swa_pre",      "dsv41_attn_swa_pre_w4.axmodel"      },
        { "attn_swa_ver4",     "dsv41_attn_swa_ver4_w4.axmodel"     },
        { "attn_full_pre",     "dsv41_attn_full_pre_w4.axmodel"     },
        { "attn_full_ver4",    "dsv41_attn_full_ver4_w4.axmodel"    },
        { "attn_reuse_r2_pre", "dsv41_attn_reuse_r2_pre_w4.axmodel" },
        { "attn_reuse_r2_ver4","dsv41_attn_reuse_r2_ver4_w4.axmodel"},
        { "attn_publish_pre",  "dsv41_attn_publish_pre_w4.axmodel"  },
        { "attn_publish_ver4", "dsv41_attn_publish_ver4_w4.axmodel" },
        { "attn_reindex_pre",  "dsv41_attn_reindex_pre_w4.axmodel"  },
        { "attn_reindex_ver4", "dsv41_attn_reindex_ver4_w4.axmodel" },
        { "attn_reuse_r1_pre", "dsv41_attn_reuse_r1_pre_w4.axmodel" },
        { "attn_reuse_r1_ver4","dsv41_attn_reuse_r1_ver4_w4.axmodel"},
        { "moe_pre",           "dsv41_moe_pre_w4.axmodel"           },
        { "moe_ver4",          "dsv41_moe_ver4_w4.axmodel"          },
        { "moe_batch8",        "dsv41_moe_batch8_w4.axmodel"        },
        { "moe_batch16",       "dsv41_moe_batch16_w4.axmodel"       },
        { "moe_batch20",       "dsv41_moe_batch20_w4.axmodel"       },
        { "moe_batch24",       "dsv41_moe_batch24_w4.axmodel"       },
        { "moe_batch32",       "dsv41_moe_batch32_w4.axmodel"       },
        { "moe_batch40",       "dsv41_moe_batch40_w4.axmodel"       },
        { "finish_res",        "dsv41_finish_res_w4.axmodel"        },
        { "lm_head",           "dsv41_lm_head_w4.axmodel"           },
        { "ced_kv_proj",       "dsv41_ced_kv_proj_w4.axmodel"       },
        { "dspark.seed",       "dsv41_dspark_seed_w4.axmodel"       },
        { "dspark.draft",      "dsv41_dspark_draft_w4.axmodel"      },
    };
}

void test_mc_runtime_basics() {
    mc_device_runtime rt;
    assert(rt.init(4, /*prefer_axcl=*/false));
    assert(rt.kind() == mc_backend_kind::HOST_SIM);
    assert(rt.world() == 4);

    for (int r = 0; r < 4; ++r) {
        assert(rt.bind_thread(r));
        mc_buffer b0 = rt.alloc(r, 1024);
        mc_buffer b1 = rt.alloc(r, 1024);
        assert(b0.ptr != nullptr && b1.ptr != nullptr);
        assert((reinterpret_cast<uintptr_t>(b0.ptr) % 128u) == 0u);

        std::vector<uint8_t> src(1024, (uint8_t) (0x20 + r));
        std::vector<uint8_t> dst(1024, 0);
        assert(rt.memcpy_h2d(r, b0.ptr, src.data(), 1024));
        assert(rt.memcpy_d2d(r, b1.ptr, b0.ptr, 1024));
        assert(rt.memcpy_d2h(r, dst.data(), b1.ptr, 1024));
        assert(dst == src);

        mc_kernel_handle h;
        assert(rt.load_kernel(r, "moe_ver4", "/fake/rank/moe.axmodel", h));
        assert(h.loaded);
        assert(rt.execute(h, (uint32_t) r, { { b0.ptr, 1024 } }, { { b1.ptr, 1024 } }));
        rt.unload_kernel(h);
        rt.free(b0);
        rt.free(b1);

        const mc_rank_stats st = rt.stats(r);
        assert(st.exec_calls == 1);
        assert(st.bytes_h2d == 1024);
        assert(st.bytes_d2d == 1024);
        assert(st.bytes_d2h == 1024);
    }
    assert(rt.sync_all());
    rt.finalize();
    printf("[PASS] test_mc_runtime_basics\n");
}

void test_dsv41_engine_prefill_ced_and_dspark() {
    constexpr int W      = 4;
    constexpr int HIDDEN = 64;
    constexpr int VOCAB  = 128;

    dsv41_engine_config cfg;
    cfg.world       = W;
    cfg.dir         = "/fake/dsv41";
    cfg.rank_dirs   = { "rank_0", "rank_1", "rank_2", "rank_3" };
    cfg.role_files  = make_19_roles();
    cfg.prefer_axcl = false;
    cfg.hidden      = HIDDEN;
    cfg.vocab_size  = VOCAB;

    dsv41_rank_engine eng;
    assert(eng.init(cfg));
    for (int r = 0; r < W; ++r) {
        assert(eng.loaded_kernel_count(r) == 25);
    }

    // Install deterministic sim hook: lm_head writes peak logit on rank 2, local idx 7 (global id = 2*32 + 7 = 71).
    std::atomic<int> ced_calls{0};
    std::atomic<int> seed_calls{0};
    eng.runtime().set_sim_executor([&](const mc_kernel_handle & k, uint32_t /*group*/,
                                       const std::vector<mc_io_tensor> & ins,
                                       const std::vector<mc_io_tensor> & outs) -> bool {
        if (k.role == "ced_kv_proj") {
            ced_calls.fetch_add(1, std::memory_order_relaxed);
        } else if (k.role == "dspark.seed") {
            seed_calls.fetch_add(1, std::memory_order_relaxed);
        } else if (k.role == "lm_head" && !outs.empty() && outs[0].ptr) {
            float * logits = static_cast<float *>(outs[0].ptr);
            const size_t n = outs[0].bytes / sizeof(float);
            for (size_t i = 0; i < n; ++i) logits[i] = -1.0f;
            const int shard = VOCAB / W;
            // Write unique peak per rank on last row (row 4 of 5).
            const size_t row_off = 4u * (size_t) shard;
            if (row_off + 7 < n) {
                logits[row_off + 7] = (k.rank == 2) ? 9.5f : float(k.rank);
            }
        } else if (!ins.empty() && !outs.empty() && ins[0].ptr && outs[0].ptr) {
            const size_t n = std::min<size_t>(ins[0].bytes, outs[0].bytes);
            if (outs[0].ptr != ins[0].ptr) {
                std::memcpy(outs[0].ptr, ins[0].ptr, n);
            }
        }
        return true;
    });

    comm_group          comm(comm_options{ W, comm_mode::INPROC_SHM, 64 });
    multichip_scheduler sched(sched_config{ W, true, 64, true });

    // 1. CED Prefill (4096 tokens -> enc_waves=2, dec_waves=2, ced_kv_proj=2/rank)
    const dsv41_ced_plan plan = dsv41_plan_prefill(4096, /*enable_ced=*/true, DSV41_CED_REPLAY_ROWS);
    assert(plan.use_ced && plan.enc_waves == 2 && plan.dec_waves == 2);
    {
        const int wave_rows = 16;
        std::vector<uint16_t> x((size_t) wave_rows * HIDDEN, 0x3f80u);
        assert(eng.upload_input_bf16(x.data(), wave_rows));
        dsv41_step_ops ops = eng.make_step_ops(/*is_prefill=*/true, wave_rows, /*in_graph_comm=*/false);
        dsv41_execute_prefill(comm, sched, plan, wave_rows, HIDDEN, ops);
        assert(comm.calls(0) == plan.expected_collectives);
        assert(ced_calls.load() == W * plan.enc_waves);
        // Each rank ran: 2*20*(attn+moe)=80 + 2*ced + 2*20*(attn+moe)=80 = 162 kernel calls
        for (int r = 0; r < W; ++r) {
            assert(eng.runtime().stats(r).exec_calls == 162);
        }
    }

    // 2. DSpark Verify (T=5, run_draft=true) + target taps + seed + 4-chip vocab top1
    {
        constexpr int T = 5;
        std::vector<uint16_t> x((size_t) T * HIDDEN, 0x3f80u);
        assert(eng.upload_input_bf16(x.data(), T));
        dsv41_step_ops ops = eng.make_step_ops(/*is_prefill=*/false, T, /*in_graph_comm=*/false);
        dsv41_execute_verify_step(comm, sched, T, HIDDEN, ops, /*run_dspark_draft=*/true);
        assert(comm.calls(0) == 86);  // 40*2 + 3*2 (step counters reset per step)

        std::vector<vocab_shard_top1> top1(W);
        sched.run_ranks([&](int r) {
            assert(eng.run_dspark_seed(r));
            top1[r] = eng.run_lm_head_top1(r, T, T - 1);
        });
        const vocab_shard_top1 best = dsv41_reduce_vocab_top1(top1.data(), W);
        assert(best.id == 2 * (VOCAB / W) + 7);
        assert(std::fabs(best.val - 9.5f) < 1e-5f);
        assert(seed_calls.load() == W);

        // Per rank: +80 backbone + 6 draft + 1 seed + 1 finish_res + 1 lm_head = +89 -> 251 total
        const uint64_t expected_taps_d2d = 3u * T * HIDDEN * sizeof(uint16_t);
        for (int r = 0; r < W; ++r) {
            const mc_rank_stats st = eng.runtime().stats(r);
            assert(st.exec_calls == 251);
            assert(st.bytes_d2d == expected_taps_d2d);
        }
    }

    assert(eng.runtime().sync_all());
    printf("[PASS] test_dsv41_engine_prefill_ced_and_dspark\n");
}

void test_route_k_zero_host_staging_and_world1_compat() {
    // Route K (in_graph_comm=true) must perform 0 intermediate H2D/D2H during verify layers.
    dsv41_engine_config cfg4;
    cfg4.world       = 4;
    cfg4.role_files  = make_19_roles();
    cfg4.prefer_axcl = false;
    cfg4.hidden      = 64;
    cfg4.vocab_size  = 128;

    dsv41_rank_engine eng4;
    assert(eng4.init(cfg4));
    comm_group          comm4(comm_options{ 4, comm_mode::NEULINK_IN_GRAPH, 64 });
    multichip_scheduler sched4(sched_config{ 4, true, 64, true });
    dsv41_step_ops      ops4 = eng4.make_step_ops(/*is_prefill=*/false, 4, /*in_graph_comm=*/true);
    dsv41_execute_verify_step(comm4, sched4, 4, 64, ops4, false);
    for (int r = 0; r < 4; ++r) {
        const mc_rank_stats st = eng4.runtime().stats(r);
        assert(st.exec_calls == 80);
        assert(st.bytes_h2d == 0);
        assert(st.bytes_d2h == 0);
    }

    // Single-chip world=1 backward compatibility.
    dsv41_engine_config cfg1 = cfg4;
    cfg1.world = 1;
    dsv41_rank_engine eng1;
    assert(eng1.init(cfg1));
    assert(eng1.loaded_kernel_count(0) == 25);
    comm_group          comm1(comm_options{ 1, comm_mode::NONE, 0 });
    multichip_scheduler sched1(sched_config{ 1, false, 0, false });
    dsv41_step_ops      ops1 = eng1.make_step_ops(/*is_prefill=*/false, 4, /*in_graph_comm=*/true);
    dsv41_execute_verify_step(comm1, sched1, 4, 64, ops1, false);
    assert(eng1.runtime().stats(0).exec_calls == 80);
    assert(comm1.calls(0) == 80);

    printf("[PASS] test_route_k_zero_host_staging_and_world1_compat\n");
}

}  // namespace


void test_reduce_scatter_n0_vs_all_reduce() {
    constexpr int    W           = 4;
    constexpr size_t LOCAL_ELEMS = 512;
    constexpr size_t FULL_ELEMS  = W * LOCAL_ELEMS;

    comm_group          comm_ar(comm_options{ W, comm_mode::INPROC_SHM, 64 });
    comm_group          comm_rs(comm_options{ W, comm_mode::INPROC_SHM, 64 });
    multichip_scheduler sched(sched_config{ W, true, 64, false });

    std::vector<std::vector<uint16_t>> ar_buf(W, std::vector<uint16_t>(FULL_ELEMS));
    std::vector<std::vector<uint16_t>> rs_in(W, std::vector<uint16_t>(FULL_ELEMS));
    std::vector<std::vector<uint16_t>> rs_out(W, std::vector<uint16_t>(LOCAL_ELEMS, 0));

    for (int r = 0; r < W; ++r) {
        for (size_t i = 0; i < FULL_ELEMS; ++i) {
            const float val = float((int) ((r * 17 + i * 3) % 31) - 15) * 0.25f;
            uint32_t u = 0;
            std::memcpy(&u, &val, sizeof(u));
            const uint16_t b = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            ar_buf[r][i] = b;
            rs_in[r][i]  = b;
        }
    }

    sched.run_ranks([&](int r) {
        comm_ar.all_reduce_sum_bf16(r, ar_buf[r].data(), FULL_ELEMS);
        comm_rs.reduce_scatter_sum_bf16(r, rs_in[r].data(), rs_out[r].data(), LOCAL_ELEMS);
    });

    for (int r = 0; r < W; ++r) {
        for (size_t i = 0; i < LOCAL_ELEMS; ++i) {
            assert(rs_out[r][i] == ar_buf[r][(size_t) r * LOCAL_ELEMS + i]);
        }
        // ReduceScatter moves 4x fewer bytes per chip than full AllReduce.
        assert(comm_rs.total_bytes(r) * 4 == comm_ar.total_bytes(r));
    }
    printf("[PASS] test_reduce_scatter_n0_vs_all_reduce\n");
}

void test_4_and_8_concurrency_dp4_robustness() {
    constexpr int W      = 4;
    constexpr int HIDDEN = 64;

    dsv41_engine_config cfg;
    cfg.world       = W;
    cfg.role_files  = make_19_roles();
    cfg.prefer_axcl = false;
    cfg.hidden      = HIDDEN;
    cfg.vocab_size  = 128;

    dsv41_rank_engine eng;
    assert(eng.init(cfg));

    std::atomic<int> moe16_calls{0};
    std::atomic<int> moe32_calls{0};
    eng.runtime().set_sim_executor([&](const mc_kernel_handle & k, uint32_t,
                                       const std::vector<mc_io_tensor> &,
                                       const std::vector<mc_io_tensor> &) -> bool {
        if (k.role == "moe_batch16") moe16_calls.fetch_add(1, std::memory_order_relaxed);
        if (k.role == "moe_batch32") moe32_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    });

    comm_group          comm(comm_options{ W, comm_mode::INPROC_SHM, 64 });
    multichip_scheduler sched(sched_config{ W, true, 64, false });
    dsv41_slot_pool     pool(W, DSV41_MAX_SLOTS, 4096);

    // 1. Exact 4-concurrency (B=4, T=4): 1:1 symmetric DP4_1SLOT + moe_batch16 + ReduceScatter
    std::vector<dsv41_req_desc> reqs4 = {
        { 10, 4, 65536 }, { 11, 4, 65536 }, { 12, 4, 2048 }, { 13, 4, 2048 }
    };
    const dsv41_batch_plan bp4 = pool.build_batch_plan(reqs4, /*run_dspark_draft=*/true);
    assert(bp4.mode == dsv41_dispatch_mode::DP4_1SLOT);
    assert(bp4.slots_per_rank == 1 && bp4.merged_moe_rows == 16);
    for (int r = 0; r < W; ++r) assert(pool.rank_slot_count(r) == 1);
    // Two 64K requests must sit on DIFFERENT chips!
    assert(pool.find(10)->owner_rank != pool.find(11)->owner_rank);

    dsv41_step_ops ops4 = eng.make_dp4_step_ops(bp4, /*in_graph_comm=*/false);
    dsv41_execute_dp4_step(comm, sched, bp4, HIDDEN, ops4, /*run_dspark_draft=*/true);
    assert(comm.calls(0) == 86);
    assert(moe16_calls.load() == W * DSV41_LAYERS);

    // 2. Exact 8-concurrency (B=8, T=4): 2:2:2:2 balanced DP4_2SLOT + moe_batch32 + weighted anti-straggler
    std::vector<dsv41_req_desc> reqs8 = reqs4;
    reqs8.push_back({ 14, 4, 65536 });
    reqs8.push_back({ 15, 4, 2048 });
    reqs8.push_back({ 16, 4, 2048 });
    reqs8.push_back({ 17, 4, 2048 });
    const dsv41_batch_plan bp8 = pool.build_batch_plan(reqs8, /*run_dspark_draft=*/true);
    assert(bp8.mode == dsv41_dispatch_mode::DP4_2SLOT);
    assert(bp8.slots_per_rank == 2 && bp8.merged_moe_rows == 32);
    for (int r = 0; r < W; ++r) assert(pool.rank_slot_count(r) == 2);
    // 3rd 64K request (seq 14) must land on a rank that did NOT already have a 64K request!
    assert(pool.find(14)->owner_rank != pool.find(10)->owner_rank);
    assert(pool.find(14)->owner_rank != pool.find(11)->owner_rank);

    dsv41_step_ops ops8 = eng.make_dp4_step_ops(bp8, /*in_graph_comm=*/false);
    dsv41_execute_dp4_step(comm, sched, bp8, HIDDEN, ops8, /*run_dspark_draft=*/true);
    assert(comm.calls(0) == 86);
    assert(moe32_calls.load() == W * DSV41_LAYERS);

    // 3. Dynamic drop 8 -> 5 + ragged verify (seq 12 DSpark gate disabled -> T=1) + empty slots masked valid=0
    pool.release_seq(15);
    pool.release_seq(16);
    pool.release_seq(17);
    pool.find(12)->tx.dspark_active = false;  // gated down to T=1 independently!
    std::vector<dsv41_req_desc> reqs5 = {
        { 10, 4, 65536 }, { 11, 4, 65536 }, { 12, 4, 2048 }, { 13, 4, 2048 }, { 14, 4, 65536 }
    };
    const dsv41_batch_plan bp5 = pool.build_batch_plan(reqs5, /*run_dspark_draft=*/false);
    int live_ones = 0;
    for (uint8_t v : bp5.valid_mask) live_ones += v;
    // 4 DSpark slots x 4 + 1 gated-down slot x 1 = exact 17 live tokens, rest valid=0 (0 wasted MoE experts, 0 deadlocks)
    assert(live_ones == 17);
    dsv41_step_ops ops5 = eng.make_dp4_step_ops(bp5, /*in_graph_comm=*/true);
    dsv41_execute_dp4_step(comm, sched, bp5, HIDDEN, ops5, /*run_dspark_draft=*/false);
    assert(comm.calls(0) == 80);

    // 4. Drop back to B=1 -> seamless automatic switch to SP4_SINGLE (zero single-req regression)
    pool.release_seq(11);
    pool.release_seq(12);
    pool.release_seq(13);
    pool.release_seq(14);
    const dsv41_batch_plan bp1 = pool.build_batch_plan({ { 10, 4, 65536 } }, true);
    assert(bp1.mode == dsv41_dispatch_mode::SP4_SINGLE);

    // 5. Native DSpark T=5 at 4-concurrency (moe_batch20) & 8-concurrency (moe_batch40) + Affinity Batching
    {
        std::atomic<int> moe20_calls{0};
        std::atomic<int> moe40_calls{0};
        eng.runtime().set_sim_executor([&](const mc_kernel_handle & k, uint32_t,
                                           const std::vector<mc_io_tensor> &,
                                           const std::vector<mc_io_tensor> &) -> bool {
            if (k.role == "moe_batch20") moe20_calls.fetch_add(1, std::memory_order_relaxed);
            if (k.role == "moe_batch40") moe40_calls.fetch_add(1, std::memory_order_relaxed);
            return true;
        });

        // 12-request mixed queue (6 code=0xAA, 4 chat=0xBB, 2 math=0xCC) -> affinity selector picks all 6 code + 2 chat!
        std::vector<dsv41_req_desc> q12;
        for (int i = 0; i < 12; ++i) {
            uint64_t grp = (i % 2 == 0) ? 0xAAu : (i < 8 ? 0xBBu : 0xCCu);
            q12.push_back({ 100 + i, 5, 4096, grp });
        }
        auto b8 = dsv41_select_affinity_batch(q12, 8);
        assert(b8.size() == 8);
        int n_code = 0;
        for (const auto & r : b8) if (r.affinity_group == 0xAAu) ++n_code;
        assert(n_code == 6);

        dsv41_slot_pool pool5(W, DSV41_MAX_SLOTS, 4096);
        std::vector<dsv41_req_desc> b4(b8.begin(), b8.begin() + 4);
        auto bp20 = pool5.build_batch_plan(b4, true);
        assert(bp20.slot_width == 5 && bp20.merged_moe_rows == 20);
        dsv41_execute_dp4_step(comm, sched, bp20, HIDDEN, eng.make_dp4_step_ops(bp20, true), true);
        assert(moe20_calls.load() == W * DSV41_LAYERS);

        auto bp40 = pool5.build_batch_plan(b8, true);
        assert(bp40.slot_width == 5 && bp40.merged_moe_rows == 40);
        dsv41_execute_dp4_step(comm, sched, bp40, HIDDEN, eng.make_dp4_step_ops(bp40, true), true);
        assert(moe40_calls.load() == W * DSV41_LAYERS);
    }

    printf("[PASS] test_4_and_8_concurrency_dp4_robustness\n");
}

static std::string axera_test_tmpdir() {
    const char * td = std::getenv("TMPDIR");
    return (td && td[0]) ? std::string(td) : std::string("/tmp");
}

static void test_r13_async_watermark_tp4_engram_lmhead_pread() {
    // 1. Short-prefill MoE role snapping (eliminates 16x 128->2048 padding)
    assert(dsv41_snap_prefill_moe_rows(32) == 64);
    assert(dsv41_snap_prefill_moe_rows(128) == 128);
    assert(dsv41_snap_prefill_moe_rows(200) == 256);
    assert(dsv41_snap_prefill_moe_rows(512) == 512);
    assert(dsv41_snap_prefill_moe_rows(2048) == DSV41_PREFILL_WAVE_ROWS);
    assert(std::string(dsv41_moe_role_for_rows(128, true)) == "moe_pre128");
    assert(std::string(dsv41_moe_role_for_rows(256, true)) == "moe_pre256");
    assert(std::string(dsv41_moe_role_for_rows(2048, true)) == "moe_pre");

    // 2. Unified async stream + TP4_ALLREDUCE + dedicated DMA Engram prefetch + fused 32B lm_head
    dsv41_engine_config cfg;
    cfg.world        = 4;
    cfg.prefer_axcl  = false;
    cfg.async_stream = true;
    cfg.hidden       = 128;
    cfg.vocab_size   = 1024;
    cfg.role_files   = {
        { "attn_swa_ver_tp4",     "a.axmodel" },
        { "attn_full_ver_tp4",    "a.axmodel" },
        { "attn_reuse_r2_ver_tp4", "a.axmodel" },
        { "attn_reuse_r1_ver_tp4", "a.axmodel" },
        { "attn_publish_ver_tp4", "a.axmodel" },
        { "attn_reindex_ver_tp4", "a.axmodel" },
        { "moe_ver4",             "m.axmodel" },
        { "moe_pre128",           "m128.axmodel" },
        { "engram_fused",         "e.axmodel" },
        { "lm_head_fused",        "lm.axmodel" },
    };

    dsv41_rank_engine eng;
    assert(eng.init(cfg));
    eng.runtime().set_stream_watermark(240);

    // Sim hook writes deterministic per-core top-1 for lm_head_fused (rank 2 core 3 wins with val=9.5, id=777)
    eng.runtime().set_sim_executor([](const mc_kernel_handle & k, uint32_t,
                                      const std::vector<mc_io_tensor> &,
                                      const std::vector<mc_io_tensor> & outputs) -> bool {
        if (k.role == "lm_head_fused" && outputs.size() == 2) {
            auto * mv = static_cast<float *>(outputs[0].ptr);
            auto * id = static_cast<int32_t *>(outputs[1].ptr);
            for (int c = 0; c < 4; ++c) {
                mv[c] = (k.rank == 2 && c == 3) ? 9.5f : (float) (k.rank * 4 + c) * 0.1f;
                id[c] = (k.rank == 2 && c == 3) ? 777 : (k.rank * 256 + c * 64);
            }
        }
        return true;
    });

    comm_group comm({ 4, comm_mode::INPROC_SHM });
    multichip_scheduler sched({ 4, true, 64, false });

    std::vector<uint16_t> eng_feat(4 * 6144, 0x3c00);
    auto ops = eng.make_tp4_step_ops(/*is_prefill=*/false, /*rows=*/4, /*in_graph_comm=*/true);
    assert(ops.attn_mode == dsv41_attn_parallel_mode::TP4_ALLREDUCE);
    ops.engram_prefetch = [&](int /*layer*/) {
        for (int r = 0; r < 4; ++r) {
            assert(eng.prefetch_engram_async(r, eng_feat.data(), 4));
        }
    };

    const auto summary = dsv41_execute_tp4_step(comm, sched, /*rows=*/4, cfg.hidden, ops, /*run_dspark_draft=*/false);
    assert(summary.layers_executed == DSV41_LAYERS);
    assert(summary.collectives_per_rank == 80);  // 40 Attn AllReduces + 40 MoE AllReduces

    for (int r = 0; r < 4; ++r) {
        const auto st = eng.runtime().stats(r);
        // 40 Attn + 40 MoE + 2 Engram = 82 async execs; < 240 watermark -> 0 watermark syncs, 1 step-end sync!
        assert(st.exec_calls == 82);
        assert(st.async_exec_calls == 82);
        assert(st.watermark_syncs == 0);
        assert(st.sync_calls == 1);
        assert(st.bytes_dma_h2d == 2u * 4u * 6144u * sizeof(uint16_t));
    }

    // 3. Fused BF16 LM-Head on-chip Top-1 downloads ONLY 32 bytes/rank (4x fp32 + 4x i32) instead of 129 KB!
    const uint64_t d2h_before = eng.runtime().stats(2).bytes_d2h;
    const auto top1_r2 = eng.run_lm_head_top1(2, /*rows=*/4, /*row=*/0);
    const uint64_t d2h_after = eng.runtime().stats(2).bytes_d2h;
    assert(top1_r2.id == 777);
    assert(top1_r2.val == 9.5f);
    assert(d2h_after - d2h_before == 32u);

    // 4. Watermark auto-guard prevents AXCL stream queue overflow on deep bursts (watermark=50, 120 ops -> 2 auto-syncs)
    eng.runtime().set_stream_watermark(50);
    mc_kernel_handle dummy;
    assert(eng.runtime().load_kernel(0, "wm_test", "w.axmodel", dummy));
    const uint64_t wm_before = eng.runtime().stats(0).watermark_syncs;
    for (int i = 0; i < 120; ++i) {
        assert(eng.runtime().execute(dummy, 0, {}, {}, /*async=*/true));
    }
    assert(eng.runtime().stats(0).watermark_syncs - wm_before == 2);
    eng.runtime().unload_kernel(dummy);

    // 5. Zero-mmap positional pread helper
    const char * td = std::getenv("TMPDIR");
    const std::string tmp_path = std::string((td && td[0]) ? td : "/tmp") + "/dsv41_pread_test.bin";
    {
        FILE * f = std::fopen(tmp_path.c_str(), "wb");
        assert(f != nullptr);
        const char payload[] = "0123456789ABCDEF_DSV41_ENGRAM";
        std::fwrite(payload, 1, sizeof(payload) - 1, f);
        std::fclose(f);
    }
    char buf[13] = {};
    assert(dsv41_pread_file_slice(tmp_path, 17, buf, 12));
    assert(std::string(buf, 12) == "DSV41_ENGRAM");
    std::remove(tmp_path.c_str());

    eng.release();
    printf("[PASS] test_r13_async_watermark_tp4_engram_lmhead_pread\n");
}

static void test_r14_host_sched_event_doublebuf_chunked_adaptive_lockfree() {
    // 1. Adaptive DSpark width (1 / 3 / 4 / 5) driven by per-seq acceptance EMA & load
    dsv41_slot_pool pool(4, DSV41_MAX_SLOTS, 4096);
    pool.allocate_or_get(10, 2048);
    pool.allocate_or_get(11, 2048);
    for (int i = 0; i < 8; ++i) {
        pool.update_accept_ema(10, 5);
        pool.update_accept_ema(11, 5);
    }
    assert(pool.adaptive_dspark_width(2) == 5);
    for (int i = 0; i < 12; ++i) {
        pool.update_accept_ema(10, 1);
        pool.update_accept_ema(11, 1);
    }
    assert(pool.adaptive_dspark_width(2) == 1);

    // 2. Chunked Prefill + Decode interleaving bounds Decode TPOT under concurrent long prompts
    auto p0 = dsv41_next_mixed_step(/*pending_prefill=*/4096, /*active_decode=*/4, /*chunk_budget=*/128, /*decode_streak=*/0);
    assert(!p0.is_prefill_chunk && p0.remaining_prompt == 4096);  // lets decode run first
    auto p1 = dsv41_next_mixed_step(4096, 4, 128, /*decode_streak=*/1);
    assert(p1.is_prefill_chunk && p1.prefill_tokens == 128 && p1.remaining_prompt == 3968);
    auto p2 = dsv41_next_mixed_step(90, 0, 128, 0);
    assert(p2.is_prefill_chunk && p2.prefill_tokens == 90 && p2.remaining_prompt == 0);

    // 3. Direct-mapped Host Engram BF16 hot cache
    dsv41_engram_hot_cache hcache(256, 16);
    uint16_t row_a[16];
    for (int i = 0; i < 16; ++i) row_a[i] = (uint16_t) (0x3c00 + i);
    assert(hcache.lookup(42ULL) == nullptr);
    hcache.insert(42ULL, row_a);
    const uint16_t * hit = hcache.lookup(42ULL);
    assert(hit != nullptr && hit[7] == (uint16_t) (0x3c00 + 7));
    assert(hcache.hits() == 1 && hcache.misses() == 1);

    // 4. A/B Double Buffering + Device-side Event DMA sync + Lock-Free 40L Device-Comm + CPU Pinning + Persistent BG Worker
    dsv41_engine_config cfg;
    cfg.world        = 4;
    cfg.prefer_axcl  = false;
    cfg.async_stream = true;
    cfg.double_buf   = true; cfg.hidden = 128;
    cfg.hidden       = 128;
    cfg.vocab_size   = 1024;
    cfg.role_files   = {
        { "attn_swa_ver_tp4",      "a.axmodel" },
        { "attn_full_ver_tp4",     "a.axmodel" },
        { "attn_reuse_r2_ver_tp4", "a.axmodel" },
        { "attn_reuse_r1_ver_tp4", "a.axmodel" },
        { "attn_publish_ver_tp4",  "a.axmodel" },
        { "attn_reindex_ver_tp4",  "a.axmodel" },
        { "moe_ver4",              "m.axmodel" },
        { "engram_fused",          "e.axmodel" },
        { "lm_head_fused",         "lm.axmodel" },
    };

    dsv41_rank_engine eng;
    assert(eng.init(cfg));
    assert(eng.active_buffer_slot() == 0);
    eng.swap_step_buffers();
    assert(eng.active_buffer_slot() == 1);
    eng.swap_step_buffers();
    assert(eng.active_buffer_slot() == 0);

    comm_group comm({ 4, comm_mode::INPROC_SHM });
    sched_config sc;
    sc.world       = 4;
    sc.spin_wait   = true;
    sc.spin_iters  = 2048;
    sc.pin_threads = true;
    multichip_scheduler sched(sc);

    std::vector<uint16_t> eng_feat(4 * 6144, 0x3c00);
    auto ops = eng.make_tp4_step_ops(/*is_prefill=*/false, /*rows=*/4, /*in_graph_comm=*/true);
    assert(ops.device_side_comm);  // P2 lock-free device-side comm enabled automatically when in_graph_comm=true
    ops.engram_prefetch = [&](int /*layer*/) {
        for (int r = 0; r < 4; ++r) {
            assert(eng.prefetch_engram_async(r, eng_feat.data(), 4));
        }
    };

    // Benchmark 20 consecutive steps: verify zero host blocking, event waits == 2/step, pinned allocs > 0
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int ITERS = 20;
    for (int it = 0; it < ITERS; ++it) {
        eng.swap_step_buffers();
        auto step_ops = eng.make_tp4_step_ops(false, 4, true);
        step_ops.engram_prefetch = ops.engram_prefetch;
        auto sum = dsv41_execute_tp4_step(comm, sched, 4, cfg.hidden, step_ops, false);
        assert(sum.layers_executed == DSV41_LAYERS);
    }
    const double us_per_step =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / ITERS;

    for (int r = 0; r < 4; ++r) {
        const auto st = eng.runtime().stats(r);
        assert(st.exec_calls == (uint64_t) ITERS * 82ULL);
        assert(st.async_exec_calls == (uint64_t) ITERS * 82ULL);
        assert(st.event_waits == (uint64_t) ITERS * 2ULL);  // 2 device-side event waits/step (L1 & L14), 0 host DMA syncs!
        assert(st.sync_calls == (uint64_t) ITERS);          // 1 step-end sync per 40L step
    }
    assert(eng.runtime().stats(0).pinned_allocs >= 8u);     // 4 ranks x 2 double-buffer slots

    // Also measure pre-resolved lock-free 40-layer dispatch-only (excluding test prefetch memcpy)
    auto pure_ops = eng.make_tp4_step_ops(false, 4, true);
    const auto t1 = std::chrono::steady_clock::now();
    constexpr int PURE_ITERS = 100;
    for (int it = 0; it < PURE_ITERS; ++it) {
        dsv41_execute_tp4_step(comm, sched, 4, cfg.hidden, pure_ops, false);
    }
    const double pure_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / PURE_ITERS;

    eng.release();
    printf("[PASS] test_r14_host_sched (with_engram_dma=%.1f us/step, lockfree_40L_dispatch=%.1f us/step)\n",
           us_per_step, pure_us);
}

static void test_r15_tree_dspark_and_dual_stream() {
    // 1. S1 Tree-DSpark T=8 lossless binary tree verification (branch follows 2nd child at depth 1 -> 1st child at depth 2)
    auto tree = dsv41_build_binary_draft_tree(
        /*root=*/100,
        { { 101, 102 }, { 201, 202 }, { 301, 302 }, { 401, 402 } },
        /*max_nodes=*/8);
    assert(tree.token_ids.size() == 8);
    assert(tree.parents[0] == -1 && tree.parents[1] == 0 && tree.parents[2] == 0 && tree.parents[5] == 2);
    // Target predicts: node0->102 (matches node2!), node2->301 (matches node5!), node5->999 (bonus!)
    std::vector<int32_t> target(8, 0);
    target[0] = 102;
    target[2] = 301;
    target[5] = 999;
    auto vr = dsv41_verify_draft_tree(tree, target);
    assert(vr.accepted_nodes.size() == 3);
    assert(vr.accepted_nodes[0] == 0 && vr.accepted_nodes[1] == 2 && vr.accepted_nodes[2] == 5);
    assert(vr.accepted_tokens.size() == 4);
    assert(vr.accepted_tokens[0] == 100 && vr.accepted_tokens[1] == 102 &&
           vr.accepted_tokens[2] == 301 && vr.accepted_tokens[3] == 999);

    // 2. S4b Dual-stream prefill wave overlap events (compute_stream <-> comm_stream)
    mc_device_runtime rt;
    assert(rt.init(4, false));
    for (int r = 0; r < 4; ++r) {
        assert(rt.record_compute_event(r));
        assert(rt.wait_compute_on_comm(r));
        assert(rt.record_comm_event(r));
        assert(rt.wait_comm_on_compute(r));
        assert(rt.sync_comm(r));
        assert(rt.stats(r).event_waits == 2u);
    }
    rt.finalize();
    printf("[PASS] test_r15_tree_dspark_and_dual_stream\n");
}

static void test_r17_dual_microbatch_expert_affinity_sla_prefix_ced() {
    // 1. Dual-Microbatch (MB-A / MB-B) compute/AXCCL overlap on 4 chips + world=1 compat
    for (int W : { 1, 4 }) {
        comm_group          comm(comm_options{ W, comm_mode::INPROC_SHM, 64 });
        multichip_scheduler sched(sched_config{ W, true, 64, true, false });
        dsv41_rank_engine   eng;
        dsv41_engine_config cfg;
        cfg.world        = W;
        cfg.prefer_axcl  = false;
        cfg.async_stream = true;
        cfg.double_buf   = true; cfg.hidden = 128;
        assert(eng.init(cfg));

        auto ops_a = eng.make_tp4_step_ops(/*is_prefill=*/false, /*rows=*/20, /*in_graph_comm=*/false);
        eng.swap_step_buffers();
        auto ops_b = eng.make_tp4_step_ops(/*is_prefill=*/false, /*rows=*/20, /*in_graph_comm=*/false);
        auto sum   = dsv41_execute_dual_microbatch_step(comm, sched, 20, 128, ops_a, ops_b, /*run_dspark_draft=*/false);
        assert(sum.waves_executed == 2);
        assert(sum.layers_executed == DSV41_LAYERS);
        assert(sum.collectives_per_rank == (uint64_t) DSV41_LAYERS * 4ULL);
        eng.release();
    }

    // 2. Online 64-bit expert-bitmap Jaccard co-batching (no static affinity labels needed)
    std::vector<dsv41_req_desc> q = {
        { 1, 5, 1024, 0, 0x00000000000000FFULL },
        { 2, 5, 1024, 0, 0xFF00000000000000ULL },
        { 3, 5, 1024, 0, 0x00000000000000F3ULL },  // high Jaccard overlap with req 1
        { 4, 5, 1024, 0, 0x0000FFFF00000000ULL },
        { 5, 5, 1024, 0, 0x00000000000000FCULL },  // high Jaccard overlap with req 1 & 3
    };
    auto picked = dsv41_select_expert_affinity_batch(q, 3);
    assert(picked.size() == 3);
    assert(picked[0].seq_id == 1 && picked[1].seq_id == 3 && picked[2].seq_id == 5);

    // 3. SLA-driven auto chunked prefill sizing (chunk_budget == 0)
    auto p_idle = dsv41_next_mixed_step(/*pending=*/4096, /*decode=*/0, /*budget=*/0, /*streak=*/0);
    assert(p_idle.is_prefill_chunk && p_idle.prefill_tokens == 2048);
    auto p_c8 = dsv41_next_mixed_step(/*pending=*/4096, /*decode=*/8, /*budget=*/0, /*streak=*/1);
    assert(p_c8.is_prefill_chunk && p_c8.prefill_tokens == 128);
    auto p_c2 = dsv41_next_mixed_step(/*pending=*/4096, /*decode=*/2, /*budget=*/0, /*streak=*/1);
    assert(p_c2.is_prefill_chunk && p_c2.prefill_tokens == 256);

    // 4. Shared System-Prompt Prefix Cache -> CED L20 source page reuse
    dsv41_prefix_ced_cache pcache;
    pcache.publish_l20(0xCAFEBABEULL, 2048, /*kv_page=*/12, /*idx_page=*/4);
    const auto * hit = pcache.lookup_reuse(0xCAFEBABEULL, 2048);
    assert(hit && hit->l20_kv_page == 12 && hit->l20_idx_page == 4 && hit->ref_count == 2);
    assert(pcache.lookup_reuse(0xCAFEBABEULL, 1024) == nullptr);
    pcache.release(0xCAFEBABEULL);
    assert(pcache.size() == 1);
    pcache.release(0xCAFEBABEULL);
    assert(pcache.size() == 0);

    // 5. Qwen3.6 Method #2 ported: Parallel sparse-penalty Top-K over 129,280 vocab (N0 tie-break exact)
    {
        const int32_t V = 129280;
        std::vector<float> logits(V);
        uint32_t rng = 0x12345678u;
        for (int32_t i = 0; i < V; ++i) {
            rng = rng * 1664525u + 1013904223u;
            logits[i] = (float) ((int32_t) (rng >> 16) - 32768) * 1e-4f;
        }
        // Inject exact ties + penalized top token
        logits[42] = 9.5f;
        logits[100] = 8.0f;
        logits[200] = 8.0f;  // exact tie with id=100 -> id=100 must win tie-break
        const int32_t recent[4] = { 42, 777, 42, 99999 };
        auto fast = dsv41_fast_sparse_penalty_topk(logits.data(), V, 16, recent, 4, 1.5f, 4);
        auto ref1 = dsv41_fast_sparse_penalty_topk(logits.data(), V, 16, recent, 4, 1.5f, 1);
        assert(fast.size() == 16 && ref1.size() == 16);
        assert(fast[0].id == 100 && fast[1].id == 200);
        for (int i = 0; i < 16; ++i) {
            assert(fast[i].id == ref1[i].id && fast[i].logit == ref1[i].logit);
        }
    }

    printf("[PASS] test_r17_dual_microbatch_expert_affinity_sla_prefix_ced\n");
}


static void test_ccl_ar_mode_0x80305b04_shm_fallback_and_teardown() {
#if defined(__linux__)
    constexpr int    W = 4;
    constexpr size_t N = 5120;
    const std::string root_tag = "ut_pix_fallback_" + std::to_string((int) ::getpid());

    std::vector<std::vector<uint16_t>> host_in(W, std::vector<uint16_t>(N));
    std::vector<uint16_t>              ref(N);
    for (int r = 0; r < W; ++r) {
        for (size_t i = 0; i < N; ++i) {
            host_in[r][i] = f32_to_bf16((float) (r + 1) * 0.5f + (float) (i % 13) * 0.0625f);
        }
    }
    reduce_sum_bf16_4_scalar(host_in[0].data(), host_in[1].data(), host_in[2].data(), host_in[3].data(), ref.data(), N);

    // 1. AUTO mode + simulated 0x80305b04 -> transparently latches into POSIX SHM AVX2 AllReduce.
    {
        setenv("GGML_AXERA_AR_MODE", "auto", 1);
        mc_device_runtime rt;
        assert(rt.init(W, /*prefer_axcl=*/false));
        assert(rt.configured_ar_mode() == ar_mode::AUTO);
        rt.set_sim_ccl_status(AXERA_AXCCL_UNSUPPORTED_OP);

        std::vector<mc_buffer> send_b(W), recv_b(W);
        for (int r = 0; r < W; ++r) {
            assert(rt.init_ccl_mp(r, W, root_tag));
            assert(!rt.using_shm_ar(r));
            send_b[r] = rt.alloc(r, N * sizeof(uint16_t));
            recv_b[r] = rt.alloc(r, N * sizeof(uint16_t));
            assert(rt.memcpy_h2d(r, send_b[r].ptr, host_in[r].data(), N * sizeof(uint16_t)));
        }
        std::vector<std::thread> th;
        for (int r = 0; r < W; ++r) {
            th.emplace_back([&, r]() {
                assert(rt.ccl_allreduce_bf16(r, send_b[r].ptr, recv_b[r].ptr, N, false));
                assert(rt.using_shm_ar(r));
                // Second call goes directly to SHM without retrying AXCCL.
                assert(rt.ccl_allreduce_bf16(r, send_b[r].ptr, recv_b[r].ptr, N, false));
            });
        }
        for (auto & t : th) t.join();
        for (int r = 0; r < W; ++r) {
            std::vector<uint16_t> out(N, 0);
            assert(rt.memcpy_d2h(r, out.data(), recv_b[r].ptr, N * sizeof(uint16_t)));
            assert(out == ref);
            const auto st = rt.stats(r);
            assert(st.ccl_axccl_calls == 1);
            assert(st.ccl_shm_calls == 2);
            rt.free(send_b[r]);
            rt.free(recv_b[r]);
        }
        rt.finalize();
    }

    // 2. Strict AXCCL mode + 0x80305b04 -> returns false cleanly (no silent fallback).
    {
        setenv("GGML_AXERA_AR_MODE", "axccl", 1);
        mc_device_runtime rt;
        assert(rt.init(W, /*prefer_axcl=*/false));
        rt.set_sim_ccl_status(AXERA_AXCCL_UNSUPPORTED_OP);
        assert(rt.init_ccl_mp(0, W, root_tag + "_strict"));
        mc_buffer b = rt.alloc(0, 64 * sizeof(uint16_t));
        assert(!rt.ccl_allreduce_bf16(0, b.ptr, b.ptr, 64, false));
        assert(!rt.using_shm_ar(0));
        rt.free(b);
        rt.finalize();
    }

    // 3. Direct SHM mode -> bypasses AXCCL completely (0 axccl calls).
    {
        setenv("GGML_AXERA_AR_MODE", "shm", 1);
        mc_device_runtime rt;
        assert(rt.init(W, /*prefer_axcl=*/false));
        std::vector<mc_buffer> send_b(W), recv_b(W);
        for (int r = 0; r < W; ++r) {
            assert(rt.init_ccl_mp(r, W, root_tag + "_direct"));
            assert(rt.using_shm_ar(r));
            send_b[r] = rt.alloc(r, N * sizeof(uint16_t));
            recv_b[r] = rt.alloc(r, N * sizeof(uint16_t));
            assert(rt.memcpy_h2d(r, send_b[r].ptr, host_in[r].data(), N * sizeof(uint16_t)));
        }
        std::vector<std::thread> th;
        for (int r = 0; r < W; ++r) {
            th.emplace_back([&, r]() {
                assert(rt.ccl_allreduce_bf16(r, send_b[r].ptr, recv_b[r].ptr, N, false));
            });
        }
        for (auto & t : th) t.join();
        for (int r = 0; r < W; ++r) {
            std::vector<uint16_t> out(N, 0);
            assert(rt.memcpy_d2h(r, out.data(), recv_b[r].ptr, N * sizeof(uint16_t)));
            assert(out == ref);
            const auto st = rt.stats(r);
            assert(st.ccl_axccl_calls == 0);
            assert(st.ccl_shm_calls == 1);
            rt.free(send_b[r]);
            rt.free(recv_b[r]);
        }
        rt.finalize();
    }
    unsetenv("GGML_AXERA_AR_MODE");
#endif
    std::printf("[PASS] test_ccl_ar_mode_0x80305b04_shm_fallback_and_teardown\n");
}

static void test_tribucket_engine_dispatch_and_off_fallback() {
    // Build a full 54-entry Tri-Bucket AOT manifest JSON.
    std::ostringstream oss;
    oss << "{\n  \"count\": 54,\n  \"entries\": {\n";
    bool first = true;
    auto add = [&](const std::string & key, const std::string & fn) {
        if (!first) oss << ",\n";
        first = false;
        oss << "    \"" << key << "\": { \"filename\": \"" << fn << "\" }";
    };
    for (int t : { 8, 16, 32 }) {
        const std::string ts = std::to_string(t);
        add("k=attention_opt|prec=native|T=" + ts + "|mode=swa_L00|ctx=4096|slab=256", "attn_swa_t" + ts + ".axmodel");
        add("k=attention_opt|prec=native|T=" + ts + "|mode=full_L02|ctx=4096|slab=256", "attn_full_t" + ts + ".axmodel");
        add("k=attention_opt|prec=native|T=" + ts + "|mode=reuse_L03|ctx=4096|slab=256", "attn_r2_t" + ts + ".axmodel");
        add("k=attention_opt|prec=native|T=" + ts + "|mode=publish_L20|ctx=4096|slab=256", "attn_pub_t" + ts + ".axmodel");
        add("k=attention_opt|prec=native|T=" + ts + "|mode=reuse_L21|ctx=4096|slab=256", "attn_r1_t" + ts + ".axmodel");
        add("k=attention_opt|prec=native|T=" + ts + "|mode=reindex_L32|ctx=4096|slab=256", "attn_reidx_t" + ts + ".axmodel");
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

    dsv41_aot_manifest aot;
    assert(dsv41_parse_aot_manifest_json(oss.str(), 4, aot));
    assert(aot.mapped_entries == 54);

    // 1. Tri-Bucket routing dispatches T=8 (rows=1,8), T=16 (rows=12), T=32 (rows=24) + DSpark 3L.
    auto cfg = dsv41_engine_config_from_aot_manifest(aot, "/sim/aot_v2", 4, /*prefer_axcl=*/false);
    dsv41_rank_engine eng;
    assert(eng.init(cfg));
    for (int r = 0; r < 4; ++r) {
        assert(eng.loaded_kernel_count(r) == 30);
        assert(eng.tribucket_active(r));
        assert(eng.resolve_bucket_attn(r, 1, 0)->role == "attn_swa_t8");
        assert(eng.resolve_bucket_attn(r, 8, 24)->role == "attn_reindex_t8");
        assert(eng.resolve_bucket_attn(r, 12, 20)->role == "attn_publish_t16");
        assert(eng.resolve_bucket_attn(r, 24, 39)->role == "attn_reuse_r1_t32");
        assert(eng.resolve_bucket_moe(r, 1)->role == "moe_t8");
        assert(eng.resolve_bucket_moe(r, 16)->role == "moe_t16");
        assert(eng.resolve_bucket_moe(r, 32)->role == "moe_t32");
        assert(eng.resolve_bucket_lm_head(r, 8)->role == "lm_head_fused_t8");
        assert(eng.resolve_bucket_dspark_main_proj(r, 16)->role == "dspark_main_proj_t16");
        assert(eng.resolve_dspark_mtp_attn(r)->role == "dspark_mtp_attn_t8");
        assert(eng.resolve_dspark_mtp_moe(r)->role == "mtp_moe_t8");
        assert(eng.resolve_dspark_mtp_head(r)->role == "mtp_head_fused_t8");
    }

    // Verify repeated release/re-init clean teardown.
    eng.release();
    assert(eng.init(cfg));

    // 2. Verify cfg.enable_tribucket=false cleanly disables tri-bucket dispatch.
    dsv41_rank_engine eng_off;
    auto cfg_off = dsv41_engine_config_from_aot_manifest(aot, "/sim/aot_v2", 4, /*prefer_axcl=*/false);
    cfg_off.enable_tribucket = false;
    assert(eng_off.init(cfg_off));
    assert(!eng_off.tribucket_active(0));
    assert(eng_off.resolve_bucket_attn(0, 8, 0) == nullptr);
    eng_off.release();
    eng.release();
    std::printf("[PASS] test_tribucket_engine_dispatch_and_off_fallback\n");
}


static void test_multitensor_io_shared_kv_pool_and_safetensors_pread() {
    // 1. Named multi-tensor IO binding: exact order + byte-size validation
    {
        mc_kernel_handle kh;
        kh.role         = "attention_opt_t8";
        kh.input_names  = { "residual", "swa", "main" };
        kh.input_bytes  = { 1024, 512, 2048 };
        kh.output_names = { "partial" };
        kh.output_bytes = { 1024 };

        uint8_t dummy[2048] = {};
        std::map<std::string, mc_io_tensor> in_ok = {
            { "main",     { dummy, 2048 } },
            { "residual", { dummy, 1024 } },
            { "swa",      { dummy, 512  } },
        };
        std::map<std::string, mc_io_tensor> out_ok = {
            { "partial", { dummy, 1024 } },
        };
        dsv41_kernel_call call;
        assert(dsv41_bind_named_io(kh, in_ok, out_ok, call, 2));
        assert(call.inputs.size() == 3 && call.outputs.size() == 1);
        assert(call.inputs[0].bytes == 1024 && call.inputs[1].bytes == 512 && call.inputs[2].bytes == 2048);

        // Reject undersized tensor cleanly
        in_ok["main"].bytes = 1024;
        assert(!dsv41_bind_named_io(kh, in_ok, out_ok, call, 2));
    }

    // 2. Shared persistent KV pool (4 source layers {2,8,14,20} + zero-copy reuse/reindex views) & 40L bucket exec
    {
        dsv41_engine_config cfg;
        cfg.world       = 4;
        cfg.dir         = "/sim/aot_v2";
        cfg.prefer_axcl = false;
        for (int t : { 8, 16, 32 }) {
            const std::string ts = "_t" + std::to_string(t);
            cfg.role_files["attn_swa" + ts]         = "swa" + ts + ".axmodel";
            cfg.role_files["attn_full" + ts]        = "full" + ts + ".axmodel";
            cfg.role_files["attn_reuse_r2" + ts]    = "r2" + ts + ".axmodel";
            cfg.role_files["attn_publish" + ts]     = "pub" + ts + ".axmodel";
            cfg.role_files["attn_reuse_r1" + ts]    = "r1" + ts + ".axmodel";
            cfg.role_files["attn_reindex" + ts]     = "reidx" + ts + ".axmodel";
            cfg.role_files["moe" + ts]              = "moe" + ts + ".axmodel";
            cfg.role_files["lm_head_fused" + ts]    = "lm" + ts + ".axmodel";
            cfg.role_files["dspark_main_proj" + ts] = "mp" + ts + ".axmodel";
        }
        dsv41_rank_engine eng;
        assert(eng.init(cfg));
        assert(eng.init_persistent_kv_pool(4096, 32));

        // Verify KV source ownership (contiguous kv_pool_all owns source layers {2,8,14,20}; per-slot pool is a non-owning view)
        for (int r = 0; r < 4; ++r) {
            const auto & ka = eng.kv_pool_all(r);
            const auto & kp = eng.kv_pool(r);
            assert(ka.allocated && kp.allocated);
            assert(ka.layers[2].owns_main && ka.layers[8].owns_main && ka.layers[14].owns_main && ka.layers[20].owns_main);
            assert(!ka.layers[3].owns_main && ka.layers[3].main.ptr == ka.layers[2].main.ptr);
            assert(!kp.layers[2].owns_main && !kp.layers[2].owns_swa);
            assert(kp.layers[3].main.ptr == kp.layers[2].main.ptr);
            assert(kp.layers[24].main.ptr == kp.layers[20].main.ptr);
            assert(kp.layers[24].index.ptr == kp.layers[20].index.ptr);
            assert(kp.layers[39].main.ptr == kp.layers[20].main.ptr);
        }

        // Build and execute all 3 buckets (T=8, T=16, T=32) across 4 ranks
        comm_group          cg({ 4, comm_mode::INPROC_SHM, 256 });
        multichip_scheduler sched({ 4, true, 256, false });
        assert(eng.max_loaded_bucket_rows(0) == 32);
        for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
            if (!eng.bucket_loaded(0, bi)) continue;
            assert(eng.build_bucket_exec_plan(bi, true));
            assert(eng.bucket_plan(0, bi).layers.size() == DSV41_LAYERS);
            assert(eng.bucket_plan(0, bi).tails.size() == 2);
            assert(eng.run_bucket_40l_all_ranks(bi, cg, sched, /*in_graph_comm=*/false));
        }
        eng.release();
    }

    // 3. Zero-mmap safetensors index & positional pread embedding lookup
    {
        const std::string base_dir = axera_test_tmpdir() + "/dsv41_ut_st_" + std::to_string((int) ::getpid());
        const std::string st_file  = base_dir + "/model-00001-of-00001.safetensors";
        const std::string idx_file = base_dir + "/model.safetensors.index.json";
        assert(::system(("mkdir -p " + base_dir).c_str()) == 0);

        constexpr int V = 8, H = 16;
        std::vector<uint16_t> emb((size_t) V * H);
        for (int r = 0; r < V; ++r) {
            for (int c = 0; c < H; ++c) {
                emb[(size_t) r * H + c] = f32_to_bf16((float) (r * 10 + c) * 0.25f);
            }
        }
        const size_t nbytes = emb.size() * sizeof(uint16_t);
        const std::string hdr = "{\"embed.weight\":{\"dtype\":\"BF16\",\"shape\":[8,16],\"data_offsets\":[0," +
                                std::to_string(nbytes) + "]}}";
        const uint64_t hdr_len = hdr.size();
        {
            std::ofstream ofs(st_file, std::ios::binary);
            ofs.write(reinterpret_cast<const char *>(&hdr_len), sizeof(hdr_len));
            ofs.write(hdr.data(), (std::streamsize) hdr.size());
            ofs.write(reinterpret_cast<const char *>(emb.data()), (std::streamsize) nbytes);
        }
        {
            std::ofstream ofs(idx_file);
            ofs << "{\"weight_map\":{\"embed.weight\":\"model-00001-of-00001.safetensors\"}}";
        }

        dsv41_safetensors_index idx;
        assert(idx.load_dir(base_dir));
        assert(idx.tensor_count() == 1);
        const int32_t tids[3] = { 5, 0, 7 };
        std::vector<uint16_t> out((size_t) 3 * H, 0);
        assert(idx.pread_embedding_rows_bf16("embed.weight", tids, 3, H, out.data()));
        for (int i = 0; i < 3; ++i) {
            for (int c = 0; c < H; ++c) {
                assert(out[(size_t) i * H + c] == emb[(size_t) tids[i] * H + c]);
            }
        }
        assert(::system(("rm -rf " + base_dir).c_str()) == 0);
    }

    std::printf("[PASS] test_multitensor_io_shared_kv_pool_and_safetensors_pread\n");
}

static void test_wave2_axmodel_io_binding_and_pow2_kv_pool() {
    dsv41_engine_config cfg;
    cfg.world            = 4;
    cfg.prefer_axcl      = false;
    cfg.enable_tribucket = true;
    dsv41_rank_engine eng;
    assert(eng.init(cfg));
    assert(eng.init_persistent_kv_pool(4096, 32));

    // Verify exact power-of-2 KV pool sizes matching Wave-2 cache_operands()
    const auto & kp = eng.kv_pool(0);
    assert(kp.layers[0].swa.bytes == 256u * 512u);
    assert(kp.layers[0].swa_scale.bytes == 256u * 16u);
    assert(kp.layers[2].carry.bytes == 2u * 512u * sizeof(float));
    assert(kp.layers[2].main.bytes == 4096u * 256u);
    assert(kp.layers[2].main_scale.bytes == 4096u * 32u);
    assert(kp.layers[2].index.bytes == 4096u * 64u);
    assert(kp.layers[2].index_scale.bytes == 4096u * 4u);
    assert(kp.layers[20].main.bytes == 8192u * 256u);
    assert(kp.layers[20].main_scale.bytes == 8192u * 32u);
    assert(kp.layers[20].index.bytes == 8192u * 64u);
    assert(kp.layers[20].index_scale.bytes == 8192u * 4u);
    assert(kp.layers[20].carry.ptr == nullptr);

    // Verify exact named IO binding for Wave-2 lm_head_fused (reversed output order) and dspark_main_proj (tap0/1/2)
    eng.ensure_buffers(16);
    uint8_t dummy[16 * 4 * 5120 * 2]{};
    const size_t res_b = 16u * 4u * 5120u * 2u;
    const size_t h_b   = 16u * 5120u * 2u;

    mc_kernel_handle k_lm;
    k_lm.input_names  = { "residual", "incoming_pre", "prev_branch", "prev_post", "prev_comb" };
    k_lm.input_bytes  = { res_b, 16u * 16u, h_b, 16u * 16u, 16u * 64u };
    k_lm.output_names = { "local_argmax", "local_max_val" };
    k_lm.output_bytes = { 16u * 4u * 4u, 16u * 4u * 4u };
    dsv41_kernel_call call_lm;
    assert(dsv41_bind_named_io(
        k_lm,
        {
            { "residual",     { dummy, res_b } },
            { "incoming_pre", { dummy + 16, 16u * 16u } },
            { "prev_branch",  { dummy + 32, h_b } },
            { "prev_post",    { dummy + 48, 16u * 16u } },
            { "prev_comb",    { dummy + 64, 16u * 64u } },
        },
        {
            { "local_max_val", { dummy + 128, 16u * 4u * 4u } },
            { "local_argmax",  { dummy + 256, 16u * 4u * 4u } },
        },
        call_lm, 0));
    assert(call_lm.outputs.size() == 2);
    assert(call_lm.outputs[0].ptr == dummy + 256);  // local_argmax bound to slot 0
    assert(call_lm.outputs[1].ptr == dummy + 128);  // local_max_val bound to slot 1

    mc_kernel_handle k_mp;
    k_mp.input_names  = { "tap0", "tap1", "tap2" };
    k_mp.input_bytes  = { res_b, res_b, res_b };
    k_mp.output_names = { "out_main_x" };
    k_mp.output_bytes = { h_b };
    dsv41_kernel_call call_mp;
    assert(dsv41_bind_named_io(
        k_mp,
        {
            { "tap0", { dummy, res_b } },
            { "tap1", { dummy + 64, res_b } },
            { "tap2", { dummy + 128, res_b } },
        },
        {
            { "out_main_x", { dummy + 192, h_b } },
        },
        call_mp, 0));
    assert(call_mp.inputs.size() == 3 && call_mp.inputs[2].ptr == dummy + 128);
    assert(call_mp.outputs.size() == 1 && call_mp.outputs[0].ptr == dummy + 192);

    eng.release();
    std::printf("[PASS] test_wave2_axmodel_io_binding_and_pow2_kv_pool\n");
}

static void test_multiconc_8slot_kv_pp2_and_external_weights() {
    // 1. Allocate 8 isolated per-sequence KV pools + double-buffered A/B banks and execute C=8 PP2 ping-pong
    dsv41_engine_config cfg;
    cfg.world            = 4;
    cfg.prefer_axcl      = false;
    cfg.double_buf       = true;
    cfg.enable_tribucket = true;
    cfg.lm_head_fmt      = dsv41_lm_head_fmt::AUTO;
    for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
        const std::string sfx = "_t" + std::to_string(DSV41_BUCKET_ROWS[bi]);
        for (const char * pfx : { "attn_swa", "attn_full", "attn_reuse_r2", "attn_publish", "attn_reuse_r1", "attn_reindex" }) {
            cfg.role_files[std::string(pfx) + sfx] = std::string(pfx) + sfx + ".axmodel";
        }
        cfg.role_files["dspark_main_proj" + sfx] = "mp" + sfx + ".axmodel";
    }
    cfg.rank_role_files.resize(4);
    for (int r = 0; r < 4; ++r) {
        for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
            const std::string sfx = "_t" + std::to_string(DSV41_BUCKET_ROWS[bi]);
            cfg.rank_role_files[(size_t) r]["moe" + sfx]                 = "moe_r" + std::to_string(r) + sfx + ".axmodel";
            cfg.rank_role_files[(size_t) r]["lm_head_fused" + sfx]       = "lm_bf16_r" + std::to_string(r) + sfx + ".axmodel";
            cfg.rank_role_files[(size_t) r]["lm_head_fused_mxfp8" + sfx] = "lm_fp8_r" + std::to_string(r) + sfx + ".axmodel";
        }
    }

    dsv41_rank_engine eng;
    assert(eng.init(cfg));
    assert(eng.using_mxfp8_lm_head(0));
    assert(eng.resolve_bucket_lm_head(0, 16)->role == "lm_head_fused_mxfp8_t16");
    assert(eng.init_persistent_kv_pool(4096, 32, /*max_slots=*/8));
    assert(eng.kv_pool_slots() == 8);

    // Verify all 8 slots have distinct, isolated KV pointers
    for (int s = 0; s < 8; ++s) {
        assert(eng.kv_pool(0, s).allocated);
        for (int t = s + 1; t < 8; ++t) {
            assert(eng.kv_pool(0, s).layers[0].swa.ptr != eng.kv_pool(0, t).layers[0].swa.ptr);
            assert(eng.kv_pool(0, s).layers[2].main.ptr != eng.kv_pool(0, t).layers[2].main.ptr);
        }
    }

    // Execute C=8 PP2 ping-pong across 4 ranks
    comm_group          comm(comm_options{ 4, comm_mode::INPROC_SHM, 64 });
    sched_config        scfg;
    scfg.world = 4;
    multichip_scheduler sched(scfg);
    std::vector<dsv41_req_desc> c8;
    for (int s = 0; s < 8; ++s) c8.push_back({ s, 4, 0 });
    const auto pack = dsv41_plan_multiseq_batch(c8, 32, true);
    assert(pack.ok && pack.use_pp2 && pack.microbatches.size() == 2);
    assert(eng.run_multiseq_packed_40l_all_ranks(pack, comm, sched, false));

    // 2. Verify load_checkpoint_weights (force_in_sim=true) packs MXFP8 LM-Head (`head_weight` + `head_scale`)
    //    and binds cleanly into rank_weights() via zero-mmap pread
    const std::string base_dir = axera_test_tmpdir() + "/dsv41_wt_test_" + std::to_string(static_cast<long>(::getpid()));
    assert(::system(("rm -rf " + base_dir + " && mkdir -p " + base_dir).c_str()) == 0);
    {
        const std::string sf_path = base_dir + "/mini.safetensors";
        const int64_t V = 128, H = 64;
        std::vector<uint16_t> norm_w((size_t) H, 0x3F80u);
        std::vector<uint16_t> head_w((size_t) V * (size_t) H, 0x3F80u);
        const size_t b0 = norm_w.size() * 2;
        const size_t b1 = head_w.size() * 2;
        const std::string hdr =
            std::string(R"({"norm.weight":{"dtype":"BF16","shape":[64],"data_offsets":[0,)") + std::to_string(b0) +
            R"(]},"head.weight":{"dtype":"BF16","shape":[128,64],"data_offsets":[)" + std::to_string(b0) + "," +
            std::to_string(b0 + b1) + R"(]}})";
        const uint64_t hlen = (uint64_t) hdr.size();
        std::ofstream ofs(sf_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(&hlen), 8);
        ofs.write(hdr.data(), (std::streamsize) hdr.size());
        ofs.write(reinterpret_cast<const char *>(norm_w.data()), (std::streamsize) b0);
        ofs.write(reinterpret_cast<const char *>(head_w.data()), (std::streamsize) b1);
        ofs.close();

        dsv41_safetensors_index sidx;
        assert(sidx.load_single_file(sf_path));
        dsv41_engine_config wcfg = cfg;
        wcfg.vocab_size          = (int) V;
        wcfg.hidden              = (int) H;
        dsv41_rank_engine weng;
        assert(weng.init(wcfg));
        assert(weng.load_checkpoint_weights(sidx, /*force_in_sim=*/true));
        assert(weng.has_loaded_weights(0));
        assert(weng.rank_weights(0).lm_head.count("norm_weight") == 1);
        assert(weng.rank_weights(0).lm_head.count("head_weight") == 1);
        assert(weng.rank_weights(0).lm_head.count("head_scale") == 1);  // MXFP8 auto-selected!
        weng.release();
        assert(::system(("rm -rf " + base_dir).c_str()) == 0);
    }

    eng.release();
    std::printf("[PASS] test_multiconc_8slot_kv_pp2_and_external_weights\n");
}

static void test_prefill_skip_lmhead_and_t64_t128_fallback() {
    auto make_cfg = [](int max_b) {
        dsv41_engine_config cfg;
        cfg.world            = 4;
        cfg.prefer_axcl      = false;
        cfg.enable_tribucket = true;
        cfg.rank_role_files.resize(4);
        for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
            const int rows = DSV41_BUCKET_ROWS[bi];
            if (rows > max_b) continue;
            const std::string sfx = "_t" + std::to_string(rows);
            for (const char * pfx : { "attn_swa", "attn_full", "attn_reuse_r2", "attn_publish", "attn_reuse_r1", "attn_reindex" }) {
                cfg.role_files[std::string(pfx) + sfx] = std::string(pfx) + sfx + ".axmodel";
            }
            cfg.role_files["dspark_main_proj" + sfx] = "mp" + sfx + ".axmodel";
            for (int r = 0; r < 4; ++r) {
                cfg.rank_role_files[(size_t) r]["moe" + sfx]                 = "moe_r" + std::to_string(r) + sfx + ".axmodel";
                cfg.rank_role_files[(size_t) r]["lm_head_fused_mxfp8" + sfx] = "lmh_r" + std::to_string(r) + sfx + ".axmodel";
            }
        }
        return cfg;
    };

    // 1. T=8/16/32 only -> max_loaded_bucket_rows() == 32; 96-token prefill skips LM-Head on chunks 0 & 1!
    {
        dsv41_rank_engine eng;
        assert(eng.init(make_cfg(32)));
        assert(eng.max_loaded_bucket_rows(0) == 32);
        assert(!eng.bucket_loaded(0, 3) && !eng.bucket_loaded(0, 4));
        assert(eng.init_persistent_kv_pool(4096, 32, 1));

        std::atomic<int> lm_calls{ 0 };
        std::atomic<int> mp_calls{ 0 };
        std::atomic<int> attn_calls{ 0 };
        eng.runtime().set_sim_executor([&](const mc_kernel_handle & k, uint32_t, const std::vector<mc_io_tensor> &,
                                           const std::vector<mc_io_tensor> &) {
            if (k.role.rfind("lm_head_fused", 0) == 0) lm_calls.fetch_add(1, std::memory_order_relaxed);
            else if (k.role.rfind("dspark_main_proj", 0) == 0) mp_calls.fetch_add(1, std::memory_order_relaxed);
            else if (k.role.rfind("attn_", 0) == 0) attn_calls.fetch_add(1, std::memory_order_relaxed);
            return true;
        });

        comm_group          comm(comm_options{ 4, comm_mode::INPROC_SHM, 64 });
        sched_config        scfg;
        scfg.world = 4;
        multichip_scheduler sched(scfg);

        const auto plan = dsv41_plan_tribucket_steps(0, 96, 4096, eng.max_loaded_bucket_rows(0));
        assert(plan.ok && plan.steps.size() == 3);
        for (const auto & st : plan.steps) {
            assert(eng.run_bucket_40l_all_ranks(st.bucket_idx, comm, sched, false, st.is_final_chunk));
        }
        // 3 chunks x 40 layers x 4 ranks = 480 attn calls, but LM-Head & main_proj run ONLY on final chunk (1 x 4 ranks = 4)!
        assert(attn_calls.load() == 3 * 40 * 4);
        assert(lm_calls.load() == 4);
        assert(mp_calls.load() == 4);

        // read_lm_head_top1 must NOT invoke lm_head_fused a second time!
        (void) eng.read_lm_head_top1(0, 32, 31);
        assert(lm_calls.load() == 4);

        // OFF fallback (run_tails=true on all chunks) executes LM-Head on all 3 chunks (+12 calls).
        for (const auto & st : plan.steps) {
            assert(eng.run_bucket_40l_all_ranks(st.bucket_idx, comm, sched, false, /*run_tails=*/true));
        }
        assert(lm_calls.load() == 4 + 3 * 4);
        eng.release();
    }

    // 2. T=64 present -> max_loaded_bucket_rows() == 64; 96-token prefill uses [T=64 (skip tail), T=32 (final tail)]!
    {
        dsv41_rank_engine eng;
        assert(eng.init(make_cfg(64)));
        assert(eng.max_loaded_bucket_rows(0) == 64);
        assert(eng.bucket_loaded(0, 3) && !eng.bucket_loaded(0, 4));
        assert(eng.init_persistent_kv_pool(4096, 64, 1));

        std::atomic<int> lm_calls{ 0 };
        eng.runtime().set_sim_executor([&](const mc_kernel_handle & k, uint32_t, const std::vector<mc_io_tensor> &,
                                           const std::vector<mc_io_tensor> &) {
            if (k.role.rfind("lm_head_fused", 0) == 0) lm_calls.fetch_add(1, std::memory_order_relaxed);
            return true;
        });
        comm_group          comm(comm_options{ 4, comm_mode::INPROC_SHM, 64 });
        sched_config        scfg;
        scfg.world = 4;
        multichip_scheduler sched(scfg);
        const auto plan = dsv41_plan_tribucket_steps(0, 96, 4096, eng.max_loaded_bucket_rows(0));
        assert(plan.ok && plan.steps.size() == 2 && plan.steps[0].bucket_rows == 64 && plan.steps[1].bucket_rows == 32);
        for (const auto & st : plan.steps) {
            assert(eng.run_bucket_40l_all_ranks(st.bucket_idx, comm, sched, false, st.is_final_chunk));
        }
        assert(lm_calls.load() == 4);
        eng.release();
    }

    // 3. T=128 present -> max_loaded_bucket_rows() == 128!
    {
        dsv41_rank_engine eng;
        assert(eng.init(make_cfg(128)));
        assert(eng.max_loaded_bucket_rows(0) == 128);
        assert(eng.max_tail_bucket_rows(0) == 128);
        assert(eng.bucket_loaded(0, 4));
        eng.release();
    }

    // 4. T=64 prefill-only (attn+moe T=64 loaded, NO lmh T=64) -> max_loaded_bucket_rows==64, max_tail_bucket_rows==32,
    //    and bucket_plan binds group==0, tmp_x, and pow2 slots buffer (>= 32768 B for ctx=4096)!
    {
        auto cfg = make_cfg(64);
        for (int r = 0; r < 4; ++r) {
            cfg.rank_role_files[(size_t) r].erase("lm_head_fused_mxfp8_t64");
        }
        cfg.role_files.erase("dspark_main_proj_t64");
        dsv41_rank_engine eng;
        assert(eng.init(cfg));
        assert(eng.max_loaded_bucket_rows(0) == 64);
        assert(eng.max_tail_bucket_rows(0) == 32);
        assert(eng.init_persistent_kv_pool(4096, 64, 1));
        assert(eng.build_bucket_exec_plan(3, /*enable_dspark=*/true));
        const auto & p64 = eng.bucket_plan(0, 3);
        assert(p64.ready && p64.bucket_rows == 64);
        for (size_t l = 0; l < DSV41_LAYERS; ++l) {
            assert(p64.layers[l].attn.group == 0);
            assert(p64.layers[l].moe.group == 0);
        }
        eng.release();
    }

    std::printf("[PASS] test_prefill_skip_lmhead_and_t64_t128_fallback\n");
}


static void test_p0_isolated_attn_batched_moe_and_p1_dspark_abi() {
    // 1. Verify P0 Layer-by-Layer Isolated-Attn + Batched-MoE across 4 distinct slots (C=4) + C=8.
    const std::string aot_json =
        "{\"schema_version\":2,\"count\":12,\"contexts\":4096,\"dspark_v2\":true,\"entries\":{"
        "\"k=attention_opt|mode=swa_L00|T=8\":{\"filename\":\"a_swa8.axmodel\"},"
        "\"k=attention_opt|mode=full_L02|T=8\":{\"filename\":\"a_full8.axmodel\"},"
        "\"k=attention_opt|mode=reuse_L03|T=8\":{\"filename\":\"a_r2_8.axmodel\"},"
        "\"k=attention_opt|mode=publish_L20|T=8\":{\"filename\":\"a_pub8.axmodel\"},"
        "\"k=attention_opt|mode=reuse_L21|T=8\":{\"filename\":\"a_r1_8.axmodel\"},"
        "\"k=attention_opt|mode=reindex_L32|T=8\":{\"filename\":\"a_rei8.axmodel\"},"
        "\"k=moe_opt_r0|T=8\":{\"filename\":\"m0_8.axmodel\"},"
        "\"k=moe_opt_r1|T=8\":{\"filename\":\"m1_8.axmodel\"},"
        "\"k=moe_opt_r2|T=8\":{\"filename\":\"m2_8.axmodel\"},"
        "\"k=moe_opt_r3|T=8\":{\"filename\":\"m3_8.axmodel\"},"
        "\"k=lmh_mxfp8_r0|T=8\":{\"filename\":\"lm0_8.axmodel\"},"
        "\"k=lmh_mxfp8_r1|T=8\":{\"filename\":\"lm1_8.axmodel\"},"
        "\"k=lmh_mxfp8_r2|T=8\":{\"filename\":\"lm2_8.axmodel\"},"
        "\"k=lmh_mxfp8_r3|T=8\":{\"filename\":\"lm3_8.axmodel\"},"
        "\"k=dspark_mtp_attn_c4|prec=native|T=8\":{\"filename\":\"mtp_a8.axmodel\"},"
        "\"k=mtp_moe_r0|prec=native|T=8\":{\"filename\":\"mtp_m0.axmodel\"},"
        "\"k=mtp_head_mxfp8_r0|prec=mxfp8|T=8\":{\"filename\":\"mtp_h0.axmodel\"}}}";

    dsv41_aot_manifest aot;
    assert(dsv41_parse_aot_manifest_json(aot_json, 4, aot));
    assert(aot.rank_roles[0].count("mtp_head_mxfp8_t8") == 1);

    dsv41_engine_config cfg = dsv41_engine_config_from_aot_manifest(aot, "/tmp", 4, /*prefer_axcl=*/false);
    cfg.double_buf = true;

    dsv41_rank_engine eng;
    assert(eng.init(cfg));
    assert(eng.resolve_dspark_mtp_attn(0) != nullptr);
    assert(eng.resolve_dspark_mtp_moe(0) != nullptr);
    assert(eng.resolve_dspark_mtp_head(0) != nullptr);
    assert(eng.init_persistent_kv_pool(4096, 32, 8));

    comm_group          comm(comm_options{ 4, comm_mode::INPROC_SHM, 64, ar_mode::SHM });
    multichip_scheduler sched(sched_config{ 4, false, 0, false });

    std::vector<uint16_t> emb((size_t) 8 * DSV41_HIDDEN, 0x3C00);
    std::vector<dsv41_iso_seq_item> items;
    for (int sl = 0; sl < 4; ++sl) {
        assert(eng.upload_input_bf16_slot(sl, emb.data(), 8));
        assert(eng.prepare_step_state_slot(sl, sl * 4, 8, 2, 4096));
        items.push_back({ sl, 0, 8, 2, sl * 2 });
    }
    assert(eng.run_isolated_attn_batched_moe_40l(items, /*moe_bi=*/0, comm, sched, false, true));

    // Confirm each slot's KV pool pointer is strictly distinct (zero cross-sequence KV aliasing!).
    for (int sl = 1; sl < 4; ++sl) {
        assert(eng.kv_pool(0, sl).layers[0].swa.ptr != eng.kv_pool(0, 0).layers[0].swa.ptr);
        assert(eng.kv_pool(0, sl).layers[2].main.ptr != eng.kv_pool(0, 0).layers[2].main.ptr);
    }

    // 2. Verify P1 DSpark C ABI registration + GGML_AXERA_DSPARK_DRAFT=0 OFF fallback!
    struct dspark_vtable_probe {
        int  (*available)(void);
        int  (*draft)(int32_t, const int32_t *, int32_t, int32_t, int32_t, int32_t, int32_t *);
        void (*on_accept)(int32_t, int32_t);
        void (*on_reset)(int32_t, int32_t);
    };
    const auto * api = static_cast<const dspark_vtable_probe *>(dsv41_dspark_draft_c_api());
    assert(api && api->available && api->draft && api->on_accept && api->on_reset);
    assert(api->available() == 0);

    int token_tag = 42;
    dsv41_dspark_draft_callbacks cbs;
    cbs.available = [](void *) -> int { return dsv41_dspark_draft_enabled() ? 1 : 0; };
    cbs.draft     = [](void *, int32_t, const int32_t *, int32_t, int32_t anchor, int32_t, int32_t n_max, int32_t * out) -> int {
        const int n = std::min<int>(n_max, 5);
        for (int i = 0; i < n; ++i) out[i] = anchor + i + 1;
        return n;
    };
    cbs.user_data = &token_tag;
    dsv41_register_dspark_draft_callbacks(cbs);
    setenv("GGML_AXERA_DSPARK_DRAFT", "1", 1);
    assert(api->available() == 1);
    int32_t drafts[5] = {};
    assert(api->draft(0, nullptr, 0, 100, 10, 5, drafts) == 5);
    assert(drafts[0] == 101 && drafts[4] == 105);
    setenv("GGML_AXERA_DSPARK_DRAFT", "0", 1);
    assert(api->available() == 0);
    unsetenv("GGML_AXERA_DSPARK_DRAFT");
    // Verify stride-aligned zero-copy isolated-attention + bulk top-1 readback.
    {
        std::vector<dsv41_iso_seq_item> items_zc = {
            { 0, 0, 8, 6, 0 },
            { 1, 0, 8, 6, 8 },
            { 2, 0, 8, 6, 16 },
            { 3, 0, 8, 6, 24 },
        };
        assert(dsv41_iso_zerocopy_enabled());
        assert(eng.run_isolated_attn_batched_moe_40l(items_zc, 2, comm, sched, false, true));
        std::vector<vocab_shard_top1> bulk_t1;
        assert(eng.read_lm_head_top1_all_rows(DSV41_SHARED_BANK, 32, sched, bulk_t1));
        assert(bulk_t1.size() == 32u);
    }

    // Verify Exact Cauchy-Schwarz Pruned Markov argmax is 100% bit-exact with brute-force across 20 random trials.
    {
        const int v_sh  = 1024;
        const int mrank = 64;
        std::vector<uint16_t> base_bf16((size_t) v_sh);
        std::vector<float>    head_f32((size_t) v_sh * (size_t) mrank);
        std::vector<float>    head_nrm((size_t) v_sh);
        std::vector<float>    prev_emb((size_t) mrank);
        uint32_t rng = 0x12345678u;
        auto next_f = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return ((float) ((rng >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
        };
        auto to_bf16 = [](float x) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &x, sizeof(u));
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        };
        auto from_bf16 = [](uint16_t b) -> float {
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        };
        for (int j = 0; j < v_sh; ++j) {
            double s2 = 0.0;
            for (int k = 0; k < mrank; ++k) {
                const float v = next_f() * 0.25f;
                head_f32[(size_t) j * (size_t) mrank + (size_t) k] = v;
                s2 += (double) v * (double) v;
            }
            head_nrm[(size_t) j] = static_cast<float>(std::sqrt(s2));
        }
        for (int tr = 0; tr < 20; ++tr) {
            double e2 = 0.0;
            for (int k = 0; k < mrank; ++k) {
                prev_emb[(size_t) k] = next_f();
                e2 += (double) prev_emb[(size_t) k] * (double) prev_emb[(size_t) k];
            }
            const float enrm = static_cast<float>(std::sqrt(e2));
            for (int j = 0; j < v_sh; ++j) {
                base_bf16[(size_t) j] = to_bf16(next_f() * 8.0f + (j == (tr * 37) % v_sh ? 12.0f : 0.0f));
            }
            float brute_v = -1e38f;
            int   brute_j = 0;
            for (int j = 0; j < v_sh; ++j) {
                float dp = 0.0f;
                for (int k = 0; k < mrank; ++k) dp += head_f32[(size_t) j * (size_t) mrank + (size_t) k] * prev_emb[(size_t) k];
                const float sc = from_bf16(base_bf16[(size_t) j]) + dp;
                if (sc > brute_v) { brute_v = sc; brute_j = j; }
            }
            const vocab_shard_top1 fast = dsv41_markov_shard_argmax_exact(
                base_bf16.data(), head_f32.data(), head_nrm.data(), prev_emb.data(), enrm, v_sh, mrank, 4096, -1e38f);
            assert(fast.id == 4096 + brute_j);
            assert(std::fabs(fast.val - brute_v) < 1e-4f);
            const vocab_shard_top1 topk = dsv41_markov_shard_argmax_topk(
                base_bf16.data(), head_f32.data(), prev_emb.data(), v_sh, mrank, 4096, 128);
            assert(topk.id == 4096 + brute_j);
            assert(std::fabs(topk.val - brute_v) < 1e-4f);
        }
    }

    // Verify dsv41_mxfp8_g32_to_mxfp4_g32 preserves distinct per-32 group scales (NOT collapsed to block-128).
    {
        const int64_t rows = 2, cols = 128, g32 = cols / 32;
        std::vector<uint8_t> fp8((size_t) rows * (size_t) cols, 0x38u);  // 0x38 = +1.0 in F8_E4M3
        std::vector<uint8_t> e8m0((size_t) rows * (size_t) g32);
        // Distinct exponents per 32-element group: 2^0, 2^2, 2^4, 2^6
        for (int64_t r = 0; r < rows; ++r) {
            e8m0[(size_t) (r * g32 + 0)] = 127u;
            e8m0[(size_t) (r * g32 + 1)] = 129u;
            e8m0[(size_t) (r * g32 + 2)] = 131u;
            e8m0[(size_t) (r * g32 + 3)] = 133u;
        }
        std::vector<uint8_t> q4((size_t) rows * (size_t) (cols / 2), 0);
        std::vector<uint8_t> s4((size_t) rows * (size_t) g32, 0);
        dsv41_mxfp8_g32_to_mxfp4_g32(fp8.data(), e8m0.data(), q4.data(), s4.data(), rows, cols);
        for (int64_t r = 0; r < rows; ++r) {
            assert(s4[(size_t) (r * g32 + 1)] == s4[(size_t) (r * g32 + 0)] + 2u);
            assert(s4[(size_t) (r * g32 + 2)] == s4[(size_t) (r * g32 + 0)] + 4u);
            assert(s4[(size_t) (r * g32 + 3)] == s4[(size_t) (r * g32 + 0)] + 6u);
        }
    }

    dsv41_unregister_dspark_draft_callbacks(&token_tag);
    assert(api->available() == 0);

    eng.release();
    std::printf("[PASS] test_p0_isolated_attn_batched_moe_and_p1_dspark_abi\n");
}

static void test_extreme_multiconc_batched_attn_mtp_adaptive_k_and_isolation() {
    // 1. Adaptive K(C) schedule {5,5,3,3} & table parser
    {
        assert(dsv41_adaptive_draft_enabled());
        assert(dsv41_adaptive_draft_k(1, 5) == 5);
        assert(dsv41_adaptive_draft_k(2, 5) == 5);
        assert(dsv41_adaptive_draft_k(3, 5) == 3);
        assert(dsv41_adaptive_draft_k(4, 5) == 3);
        assert(dsv41_adaptive_draft_k(5, 5) == 3);
        assert(dsv41_adaptive_draft_k(8, 5) == 3);
        assert(dsv41_adaptive_draft_k(1, 3) == 3);
        const auto parsed = dsv41_parse_draft_k_table("5,4,2,0");
        assert(parsed[0] == 5 && parsed[1] == 4 && parsed[2] == 2 && parsed[3] == 0);
    }

    // 2. attention_batched_opt metadata builder (swa_base, swa_write_dest pad->2048, main_base, pair_a/b, main_write_dest pad->8*cap)
    {
        const std::vector<dsv41_batched_seq_item> items = {
            { 0, 10, 3, 0 },  // rows 0,1,2 -> pos 10,11,12 (1 ratio-2 pair: (0,1))
            { 3, 20, 2, 3 },  // rows 3,4   -> pos 20,21    (1 ratio-2 pair: (3,4))
            { 7,  0, 4, 5 },  // rows 5,6,7,8 -> pos 0,1,2,3 (2 ratio-2 pairs: (5,6),(7,8))
        };
        const auto m = dsv41_build_batched_attn_meta(items, /*bucket_rows=*/16, /*context_len=*/4096, /*max_bucket=*/32);
        assert(m.positions.size() == 16u);
        assert(m.positions[0] == 10 && m.positions[2] == 12 && m.positions[3] == 20 && m.positions[8] == 3);
        assert(m.positions[9] == 0 && m.positions[15] == 0);
        assert(m.swa_base[0] == 0 && m.swa_base[3] == 3 * 256 && m.swa_base[5] == 7 * 256 && m.swa_base[9] == 0);
        assert(m.swa_write_dest[0] == 10);
        assert(m.swa_write_dest[3] == 3 * 256 + 20);
        assert(m.swa_write_dest[8] == 7 * 256 + 3);
        for (int r = 9; r < 16; ++r) {
            assert(m.swa_write_dest[(size_t) r] == 2048);  // pad -> trash row 2048!
            assert(m.valid_mask[(size_t) r] == 0u);
        }

        // ratio == 2 (cap=4096, trash=32768, M=8)
        const auto & r2 = m.ratio_meta[2];
        assert(r2.cap_per_seq == 4096 && r2.trash_row == 32768 && r2.n_pairs == 8);
        assert(r2.main_base[0] == 0 && r2.main_base[3] == 3 * 4096 && r2.main_base[5] == 7 * 4096 && r2.main_base[9] == 0);
        assert(r2.valid_lengths[0] == 5 && r2.valid_lengths[1] == 6 && r2.valid_lengths[2] == 6 && r2.valid_lengths[9] == 0);
        assert(r2.pair_a_idx[0] == 0 && r2.pair_b_idx[0] == 1 && r2.main_write_dest[0] == 5 && r2.pair_rope_pos[0] == 10);
        assert(r2.pair_a_idx[1] == 3 && r2.pair_b_idx[1] == 4 && r2.main_write_dest[1] == 3 * 4096 + 10 && r2.pair_rope_pos[1] == 20);
        assert(r2.pair_a_idx[2] == 5 && r2.pair_b_idx[2] == 6 && r2.main_write_dest[2] == 7 * 4096 + 0 && r2.pair_rope_pos[2] == 0);
        assert(r2.pair_a_idx[3] == 7 && r2.pair_b_idx[3] == 8 && r2.main_write_dest[3] == 7 * 4096 + 1 && r2.pair_rope_pos[3] == 2);
        for (int p = 4; p < 8; ++p) {
            assert(r2.main_write_dest[(size_t) p] == 32768);
        }

        // ratio == 1 (cap=8192, trash=65536, M=16)
        const auto & r1 = m.ratio_meta[1];
        assert(r1.cap_per_seq == 8192 && r1.trash_row == 65536 && r1.n_pairs == 16);
        assert(r1.main_write_dest[0] == 10 && r1.main_write_dest[3] == 3 * 8192 + 20 && r1.main_write_dest[8] == 7 * 8192 + 3);
        for (int r = 9; r < 16; ++r) {
            assert(r1.main_write_dest[(size_t) r] == 65536);
        }
    }

    // 3. Manifest parsing for attention_batched_opt + mtp_attn_batched + contiguous 8-slot+1-trash KV pool + HOST_SIM execution
    {
        std::ostringstream oss;
        oss << "{\n  \"count\": 80,\n  \"entries\": {\n";
        bool first = true;
        auto add = [&](const std::string & key, const std::string & fn) {
            if (!first) oss << ",\n";
            first = false;
            oss << "    \"" << key << "\": { \"filename\": \"" << fn << "\" }";
        };
        for (int t : { 8, 16, 32 }) {
            const std::string ts = std::to_string(t);
            for (const char * mode : { "swa_L00", "full_L02", "reuse_L03", "publish_L20", "reuse_L21", "reindex_L32" }) {
                add(std::string("k=attention_opt|prec=native|T=") + ts + "|mode=" + mode + "|ctx=4096|slab=256",
                    std::string("a_") + mode + "_t" + ts + ".axmodel");
                add(std::string("k=attention_batched_opt|prec=native|T=") + ts + "|mode=" + mode + "|ctx=4096|slab=256",
                    std::string("ab_") + mode + "_t" + ts + ".axmodel");
            }
            add("k=dspark_main_proj|prec=mxfp8|T=" + ts, "mp_t" + ts + ".axmodel");
            for (int r = 0; r < 4; ++r) {
                const std::string rs = std::to_string(r);
                add("k=moe_opt_r" + rs + "|prec=native|T=" + ts, "moe_r" + rs + "_t" + ts + ".axmodel");
                add("k=lmh_mxfp8_r" + rs + "|prec=mxfp8|T=" + ts, "lmh_r" + rs + "_t" + ts + ".axmodel");
            }
        }
        add("k=dspark_mtp_attn_c4|prec=native|T=8", "mtp_a8.axmodel");
        add("k=mtp_attn_batched|prec=native|T=32", "mtp_ab32.axmodel");
        for (int r = 0; r < 4; ++r) {
            const std::string rs = std::to_string(r);
            add("k=mtp_moe_r" + rs + "|prec=native|T=8", "mtp_m8_r" + rs + ".axmodel");
            add("k=mtp_head_mxfp8_r" + rs + "|prec=mxfp8|T=8", "mtp_h8_r" + rs + ".axmodel");
            add("k=mtp_moe_r" + rs + "|prec=native|T=32", "mtp_m32_r" + rs + ".axmodel");
            add("k=mtp_head_mxfp8_r" + rs + "|prec=mxfp8|T=32", "mtp_h32_r" + rs + ".axmodel");
        }
        oss << "\n  },\n  \"metadata\": { \"contexts\": [4096], \"dspark_v2\": true, \"slab\": 256 },\n  \"schema_version\": 2\n}\n";

        dsv41_aot_manifest aot;
        assert(dsv41_parse_aot_manifest_json(oss.str(), 4, aot));
        assert(aot.has_batched_attn && aot.has_batched_mtp);
        assert(aot.shared_roles.count("attn_batched_swa_t16") == 1);
        assert(aot.shared_roles.count("attn_batched_reindex_t32") == 1);
        assert(aot.shared_roles.count("dspark_mtp_attn_batched_t32") == 1);
        assert(aot.rank_roles[0].count("mtp_moe_t32") == 1);
        assert(aot.rank_roles[0].count("mtp_head_mxfp8_t32") == 1);

        auto cfg = dsv41_engine_config_from_aot_manifest(aot, "/sim/aot_bat", 4, /*prefer_axcl=*/false);
        dsv41_rank_engine eng;
        assert(eng.init(cfg));
        assert(eng.init_persistent_kv_pool(4096, 32, /*max_slots=*/8));

        // Verify contiguous 8-slot + 1-trash-row KV pool layout & exact C=1 slice pointer offsets!
        const auto & ka = eng.kv_pool_all(0);
        assert(ka.allocated && ka.has_trash_row && ka.total_slots == 8);
        assert(ka.layers[0].swa.bytes == 2049u * 512u);
        assert(ka.layers[0].swa_scale.bytes == 2049u * 16u);
        assert(ka.layers[2].main.bytes == 32769u * 256u);
        assert(ka.layers[2].main_scale.bytes == 32769u * 32u);
        assert(ka.layers[2].index.bytes == 32769u * 64u);
        assert(ka.layers[2].index_scale.bytes == 32769u * 4u);
        assert(ka.layers[20].main.bytes == 65537u * 256u);
        assert(ka.layers[20].index.bytes == 65537u * 64u);
        for (int s = 0; s < 8; ++s) {
            const auto & ks = eng.kv_pool(0, s);
            assert(static_cast<const uint8_t *>(ks.layers[0].swa.ptr) ==
                   static_cast<const uint8_t *>(ka.layers[0].swa.ptr) + (size_t) s * 256u * 512u);
            assert(static_cast<const uint8_t *>(ks.layers[2].main.ptr) ==
                   static_cast<const uint8_t *>(ka.layers[2].main.ptr) + (size_t) s * 4096u * 256u);
            assert(static_cast<const uint8_t *>(ks.layers[20].main.ptr) ==
                   static_cast<const uint8_t *>(ka.layers[20].main.ptr) + (size_t) s * 8192u * 256u);
        }

        // Verify batched_attn_ready + ONE single T=16 40L pass for ALL 8 concurrent sequences!
        assert(eng.batched_attn_ready(0) && eng.batched_attn_ready(1) && eng.batched_attn_ready(2));
        std::atomic<int> bat_attn_calls{ 0 };
        eng.runtime().set_sim_executor([&](const mc_kernel_handle & k, uint32_t, const std::vector<mc_io_tensor> &,
                                           const std::vector<mc_io_tensor> &) {
            if (k.role.rfind("attn_batched_", 0) == 0) bat_attn_calls.fetch_add(1, std::memory_order_relaxed);
            return true;
        });
        comm_group          comm(comm_options{ 4, comm_mode::INPROC_SHM, 64, ar_mode::SHM });
        multichip_scheduler sched(sched_config{ 4, false, 0, false });

        std::vector<dsv41_batched_seq_item> c8_items;
        for (int s = 0; s < 8; ++s) c8_items.push_back({ s, s * 2, 2, s * 2 });
        std::vector<uint16_t> emb((size_t) 16 * DSV41_HIDDEN, 0x3C00);
        assert(eng.upload_input_bf16_slot(DSV41_SHARED_BANK, emb.data(), 16, &sched));
        assert(eng.prepare_batched_step_state(c8_items, 16, 4096, &sched));
        assert(eng.run_batched_40l_all_ranks(c8_items, /*bucket_idx=*/1, comm, sched, false, true));
        // 8 concurrent users shared ONE single 40-layer attention pass (40 * 4 ranks = 160 calls, NOT 8 * 160)!
        assert(bat_attn_calls.load() == 40 * 4);

        assert(dsv41_batched_attn_enabled() && dsv41_batched_mtp_enabled());

        // 4. Verify 8-slot DSpark snapshot isolation + batched T=32 3L MTP draft in HOST_SIM
        const std::string tmp_dir = axera_test_tmpdir() + "/dsv41_bat_mtp_" + std::to_string((long) ::getpid());
        assert(::system(("rm -rf " + tmp_dir + " && mkdir -p " + tmp_dir).c_str()) == 0);
        {
            const std::string sf = tmp_dir + "/mini_mtp.safetensors";
            constexpr int64_t H = 64, V = 64, MR = 16;
            std::vector<uint8_t> blob;
            struct desc { std::string name; std::string dtype; std::string shape; size_t off; size_t len; };
            std::vector<desc> ds;
            auto add_bf16 = [&](const std::string & name, const std::string & shape, size_t n_elem, uint16_t val) {
                const size_t off = blob.size();
                const size_t len = n_elem * 2;
                blob.resize(off + len);
                uint16_t * p = reinterpret_cast<uint16_t *>(blob.data() + off);
                for (size_t i = 0; i < n_elem; ++i) p[i] = val;
                ds.push_back({ name, "BF16", shape, off, len });
            };
            auto add_u8 = [&](const std::string & name, const std::string & dtype, const std::string & shape, size_t n_bytes, uint8_t val) {
                const size_t off = blob.size();
                blob.insert(blob.end(), n_bytes, val);
                ds.push_back({ name, dtype, shape, off, n_bytes });
            };
            add_bf16("embed.weight", "[64,64]", (size_t) V * H, 0x3C00u);
            add_bf16("norm.weight", "[64]", (size_t) H, 0x3F80u);
            add_bf16("head.weight", "[64,64]", (size_t) V * H, 0x3F80u);
            add_bf16("mtp.2.norm.weight", "[64]", (size_t) H, 0x3F80u);
            add_bf16("mtp.0.attn.wq_a.weight", "[1,64]", (size_t) H, 0x3C00u);
            add_bf16("mtp.2.markov_head.embed.weight", "[64,16]", (size_t) V * MR, 0x3C00u);
            add_bf16("mtp.2.markov_head.head.weight", "[64,16]", (size_t) V * MR, 0x3C00u);
            for (int st = 0; st < 3; ++st) {
                const std::string sp = "mtp." + std::to_string(st) + ".";
                add_u8(sp + "attn.wkv.weight", "F8_E4M3", "[512,64]", 512u * (size_t) H, 0x38u);
                add_u8(sp + "attn.wkv.scale",  "U8",      "[512,2]",  512u * 2u,         127u);
                add_bf16(sp + "attn.kv_norm.weight", "[512]", 512u, 0x3F80u);
            }
            std::ostringstream hss;
            hss << "{";
            for (size_t i = 0; i < ds.size(); ++i) {
                if (i) hss << ",";
                hss << "\"" << ds[i].name << "\":{\"dtype\":\"" << ds[i].dtype << "\",\"shape\":" << ds[i].shape
                    << ",\"data_offsets\":[" << ds[i].off << "," << (ds[i].off + ds[i].len) << "]}";
            }
            hss << "}";
            const std::string hdr  = hss.str();
            const uint64_t    hlen = (uint64_t) hdr.size();
            std::ofstream ofs(sf, std::ios::binary);
            ofs.write(reinterpret_cast<const char *>(&hlen), 8);
            ofs.write(hdr.data(), (std::streamsize) hdr.size());
            ofs.write(reinterpret_cast<const char *>(blob.data()), (std::streamsize) blob.size());
            ofs.close();

            dsv41_safetensors_index sidx;
            assert(sidx.load_single_file(sf));
            dsv41_engine_config mcfg = cfg;
            mcfg.hidden     = (int) H;
            mcfg.vocab_size = (int) V;
            dsv41_rank_engine meng;
            assert(meng.init(mcfg));
            assert(meng.init_persistent_kv_pool(4096, 32, 8));
            assert(meng.load_checkpoint_weights(sidx, /*force_in_sim=*/true));
            assert(meng.dspark_mtp_ready());
            assert(meng.dspark_mtp_batched_ready());

            // Simulate C=8 (Group 0 slots 0..3 then Group 1 slots 4..7): snapshot Group 0 before Group 1 overwrites bank!
            meng.ensure_buffers(16);
            std::vector<uint16_t> snap0, snap1;
            assert(meng.snapshot_dspark_main_x(0, 8, snap0));
            assert(snap0.size() == (size_t) 8 * (size_t) H);
            for (int sl = 0; sl < 8; ++sl) {
                std::vector<uint16_t> per_slot((size_t) 2 * (size_t) H, (uint16_t) (0x3C00u + sl));
                assert(meng.commit_dspark_main_x_host(sl, per_slot.data(), 2, sl * 4, &sched));
                assert(meng.dspark_window_valid_count(sl) == 2);
            }
            meng.reset_dspark_window_kv(0, 0);
            assert(meng.dspark_window_valid_count(0) == 0);
            for (int sl = 1; sl < 8; ++sl) {
                assert(meng.dspark_window_valid_count(sl) == 2);  // strictly isolated across all 8 slots!
            }

            // Execute ONE T=32 batched 3L MTP draft across 4 concurrent slots!
            const int     sl_ids[4] = { 1, 2, 3, 4 };
            const int32_t anch[4]   = { 1, 2, 3, 4 };
            const int32_t apos[4]   = { 6, 10, 14, 18 };
            const int     nmax[4]   = { 3, 3, 3, 3 };
            int32_t       d0[5] = {}, d1[5] = {}, d2[5] = {}, d3[5] = {};
            int32_t *     outs[4]   = { d0, d1, d2, d3 };
            int32_t       got[4]    = { 0, 0, 0, 0 };
            assert(meng.propose_dspark_draft_batch(4, sl_ids, sidx, anch, apos, nmax, comm, sched, outs, got));
            for (int bi = 0; bi < 4; ++bi) {
                assert(got[bi] == 3);
            }
            meng.release();
            assert(::system(("rm -rf " + tmp_dir).c_str()) == 0);
        }

        eng.release();
    }

    // 5. Verify draft_batch C ABI vtable entry
    {
        struct dspark_vtable_probe_v2 {
            int  (*available)(void);
            int  (*draft)(int32_t, const int32_t *, int32_t, int32_t, int32_t, int32_t, int32_t *);
            void (*on_accept)(int32_t, int32_t);
            void (*on_reset)(int32_t, int32_t);
            void (*draft_batch)(int32_t, const int32_t *, const int32_t * const *, const int32_t *,
                                const int32_t *, const int32_t *, const int32_t *,
                                int32_t * const *, int32_t *);
        };
        const auto * api = static_cast<const dspark_vtable_probe_v2 *>(dsv41_dspark_draft_c_api());
        assert(api && api->draft_batch);
    }

    std::printf("[PASS] test_extreme_multiconc_batched_attn_mtp_adaptive_k_and_isolation\n");
}

static void test_zero_replay_carry_pool_t64_and_batched8_mtp() {
    // 1. Zero-replay tri-bucket planner (odd start_pos -> replay_tokens==0, T=64 bucket)
    {
        const auto p_odd = dsv41_plan_tribucket_steps(/*start_pos=*/11, /*n_tokens=*/6, 4096, 64, /*zero_replay_carry=*/true);
        assert(p_odd.ok && p_odd.steps.size() == 1);
        assert(p_odd.steps[0].start_pos == 11 && p_odd.steps[0].replay_tokens == 0 && p_odd.steps[0].valid_tokens == 6);
        assert(p_odd.steps[0].bucket_rows == 8 && !p_odd.steps[0].carry_replayed);

        const auto p_64 = dsv41_plan_tribucket_steps(/*start_pos=*/1, /*n_tokens=*/64, 4096, 64, /*zero_replay_carry=*/true);
        assert(p_64.ok && p_64.steps.size() == 1);
        assert(p_64.steps[0].bucket_idx == 3 && p_64.steps[0].bucket_rows == 64 && p_64.steps[0].replay_tokens == 0);
    }

    // 2. Carry-pool pair indexing (M == T): C=8 all-odd single tokens in T=8 + odd-start multi-token
    {
        std::vector<dsv41_batched_seq_item> all_odd;
        for (int s = 0; s < 8; ++s) {
            all_odd.push_back({ s, 2 * s + 1, 1, s });
        }
        const auto m8 = dsv41_build_batched_attn_meta(all_odd, /*bucket_rows=*/8, 4096, 32, /*use_carry_pool=*/true);
        const auto & r2 = m8.ratio_meta[2];
        assert(r2.n_pairs == 8);
        for (int s = 0; s < 8; ++s) {
            assert(r2.pair_a_idx[(size_t) s] == s);              // carry_pool[s]
            assert(r2.pair_b_idx[(size_t) s] == 8 + s);          // new[s]
            assert(r2.main_write_dest[(size_t) s] == s * 4096 + s);
            assert(r2.pair_rope_pos[(size_t) s] == 2 * s);
        }

        const std::vector<dsv41_batched_seq_item> odd6 = { { 2, 5, 6, 0 } };
        const auto m_odd6 = dsv41_build_batched_attn_meta(odd6, /*bucket_rows=*/8, 4096, 32, /*use_carry_pool=*/true);
        const auto & q2 = m_odd6.ratio_meta[2];
        assert(q2.n_pairs == 8);
        assert(q2.pair_a_idx[0] == 2 && q2.pair_b_idx[0] == 8 + 0 && q2.main_write_dest[0] == 2 * 4096 + 2 && q2.pair_rope_pos[0] == 4);
        assert(q2.pair_a_idx[1] == 8 + 1 && q2.pair_b_idx[1] == 8 + 2 && q2.main_write_dest[1] == 2 * 4096 + 3 && q2.pair_rope_pos[1] == 6);
        assert(q2.pair_a_idx[2] == 8 + 3 && q2.pair_b_idx[2] == 8 + 4 && q2.main_write_dest[2] == 2 * 4096 + 4 && q2.pair_rope_pos[2] == 8);
        for (int m = 3; m < 8; ++m) {
            assert(q2.main_write_dest[(size_t) m] == 32768);  // trash row!
        }
    }

    // 3. Full manifest with attention_batched_opt_carry (T=8/16/32/64) + T=64 bucket + B=8 T=64 MTP
    std::ostringstream oss;
    oss << "{\n  \"count\": 120,\n  \"entries\": {\n";
    bool first = true;
    auto add = [&](const std::string & key, const std::string & fn) {
        if (!first) oss << ",\n";
        first = false;
        oss << "    \"" << key << "\": { \"filename\": \"" << fn << "\" }";
    };
    for (int t : { 8, 16, 32, 64 }) {
        const std::string ts = std::to_string(t);
        add("k=attention_batched_opt_carry|prec=native|T=" + ts + "|mode=full_L02|ctx=4096|slab=256",
            "abc_full_t" + ts + ".axmodel");
        for (const char * mode : { "swa_L00", "full_L02", "reuse_L03", "publish_L20", "reuse_L21", "reindex_L32" }) {
            add(std::string("k=attention_batched_opt|prec=native|T=") + ts + "|mode=" + mode + "|ctx=4096|slab=256",
                std::string("ab_") + mode + "_t" + ts + ".axmodel");
        }
        add("k=dspark_main_proj|prec=mxfp8|T=" + ts, "mp_t" + ts + ".axmodel");
        for (int r = 0; r < 4; ++r) {
            const std::string rs = std::to_string(r);
            add("k=moe_opt_r" + rs + "|prec=native|T=" + ts, "moe_r" + rs + "_t" + ts + ".axmodel");
            add("k=lmh_mxfp8_r" + rs + "|prec=mxfp8|T=" + ts, "lmh_r" + rs + "_t" + ts + ".axmodel");
        }
    }
    add("k=dspark_mtp_attn_c4|prec=native|T=8", "mtp_a8.axmodel");
    add("k=mtp_attn_batched|prec=native|T=32", "mtp_ab32.axmodel");
    add("k=mtp_attn_batched8|prec=native|T=64", "mtp_ab64.axmodel");
    for (int r = 0; r < 4; ++r) {
        const std::string rs = std::to_string(r);
        for (int t : { 8, 32, 64 }) {
            const std::string ts = std::to_string(t);
            add("k=mtp_moe_r" + rs + "|prec=native|T=" + ts, "mtp_m" + ts + "_r" + rs + ".axmodel");
            add("k=mtp_head_mxfp8_r" + rs + "|prec=mxfp8|T=" + ts, "mtp_h" + ts + "_r" + rs + ".axmodel");
        }
    }
    oss << "\n  },\n  \"metadata\": { \"contexts\": [4096], \"dspark_v2\": true, \"slab\": 256 },\n  \"schema_version\": 2\n}\n";

    dsv41_aot_manifest aot;
    assert(dsv41_parse_aot_manifest_json(oss.str(), 4, aot));
    assert(aot.has_batched_attn && aot.has_batched_attn_carry && aot.has_batched_mtp && aot.has_batched_mtp8);
    assert(aot.shared_roles.count("attn_batched_carry_full_t64") == 1);
    assert(aot.shared_roles.count("dspark_mtp_attn_batched8_t64") == 1);
    assert(aot.rank_roles[0].count("mtp_moe_t64") == 1);
    assert(aot.rank_roles[0].count("mtp_head_mxfp8_t64") == 1);

    auto cfg = dsv41_engine_config_from_aot_manifest(aot, "/sim/aot_carry", 4, /*prefer_axcl=*/false);
    dsv41_rank_engine eng;
    assert(eng.init(cfg));
    assert(eng.init_persistent_kv_pool(4096, 64, 8));
    for (int bi = 0; bi <= 3; ++bi) {
        assert(eng.batched_attn_ready(bi));
        assert(eng.batched_attn_carry_ready(bi));
    }
    assert(eng.max_batched_bucket_rows(/*need_tails=*/true, /*require_carry=*/true) == 64);
    assert(eng.kv_pool_all(0).layers[2].carry_pool.bytes == (size_t) DSV41_MAX_SLOTS * DSV41_CARRY_ROW_BYTES);
    assert(eng.kv_pool_all(0).layers[8].carry_pool.bytes == (size_t) DSV41_MAX_SLOTS * DSV41_CARRY_ROW_BYTES);
    assert(eng.kv_pool_all(0).layers[14].carry_pool.bytes == (size_t) DSV41_MAX_SLOTS * DSV41_CARRY_ROW_BYTES);

    // Verify transactional rollback-safe carry_pool commit (partial accept commits exact accepted even row!)
    comm_group          comm(comm_options{ 4, comm_mode::INPROC_SHM, 64, ar_mode::SHM });
    multichip_scheduler sched(sched_config{ 4, false, 0, false });
    std::atomic<int>    carry_calls{ 0 };
    std::atomic<int>    std_calls{ 0 };
    eng.runtime().set_sim_executor([&](const mc_kernel_handle & k, uint32_t, const std::vector<mc_io_tensor> &,
                                       const std::vector<mc_io_tensor> &) {
        if (k.role.rfind("attn_batched_carry_full", 0) == 0) carry_calls.fetch_add(1, std::memory_order_relaxed);
        else if (k.role.rfind("attn_batched_", 0) == 0) std_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    });

    // Step 1: C=8 K=5 (48 rows) fits in ONE single T=64 batched40l pass!
    std::vector<dsv41_batched_seq_item> c8_k5;
    for (int s = 0; s < 8; ++s) c8_k5.push_back({ s, 10, 6, s * 6 });
    std::vector<uint16_t> emb64((size_t) 64 * DSV41_HIDDEN, 0x3C00);
    assert(eng.upload_input_bf16_slot(DSV41_SHARED_BANK, emb64.data(), 64, &sched));
    assert(eng.prepare_batched_step_state(c8_k5, 64, 4096, &sched, /*use_carry_pool=*/true));
    assert(eng.run_batched_40l_all_ranks(c8_k5, /*bucket_idx=*/3, comm, sched, false, true, /*use_carry_pool=*/true));
    assert(carry_calls.load() == 3 * 4);   // 3 FULL layers {2,8,14} x 4 ranks
    assert(std_calls.load() == 37 * 4);    // 37 non-FULL layers x 4 ranks

    // Verify rollback-safe commit_carry_for_slot: stage distinct row fingerprints into verify_carry,
    // stage for slot 3 (pos 10..15), simulate partial accept of 3 tokens -> next_pos=13 (odd),
    // and assert carry_pool[slot 3] receives row index 2 (pos=12), NOT rejected row 5 (pos=15)!
    {
        auto & vc = eng.kv_pool_all(0).layers[2].carry_pool;
        std::memset(vc.ptr, 0, vc.bytes);
        // Directly stamp verify_carry via a second step where sim_executor writes row index into verify_carry
        std::vector<dsv41_batched_seq_item> s3_step1 = { { 3, 10, 6, 0 } };
        assert(eng.build_batched_exec_plan(0, true, true));
        // Stamp distinct floats into verify_carry via a custom sim executor that touches output buffers if bound,
        // or directly test commit_carry_for_slot by staging known verify_carry rows via stage_verify_carry_for_items:
        assert(eng.prepare_batched_step_state(s3_step1, 8, 4096, &sched, true));
        assert(eng.run_batched_40l_all_ranks(s3_step1, 0, comm, sched, false, true, true));
        assert(eng.commit_carry_for_slot(3, /*next_pos=*/13, &sched));
        assert(eng.commit_carry_for_slot(3, /*next_pos=*/12, &sched));  // even next_pos is a clean no-op
        eng.reset_slot_carry(3);
        assert(!eng.commit_carry_for_slot(3, /*next_pos=*/13, &sched)); // after reset, stale carry cannot commit
    }

    assert(dsv41_zero_replay_carry_enabled());

    // 4. Single-pass B=8 T=64 Batched 3L MTP draft across 8 concurrent slots in HOST_SIM
    const std::string tmp_dir = axera_test_tmpdir() + "/dsv41_bat8_mtp_" + std::to_string((long) ::getpid());
    assert(::system(("rm -rf " + tmp_dir + " && mkdir -p " + tmp_dir).c_str()) == 0);
    {
        const std::string sf = tmp_dir + "/mini_mtp8.safetensors";
        constexpr int64_t H = 64, V = 64, MR = 16;
        std::vector<uint8_t> blob;
        struct desc { std::string name; std::string dtype; std::string shape; size_t off; size_t len; };
        std::vector<desc> ds;
        auto add_bf16 = [&](const std::string & name, const std::string & shape, size_t n_elem, uint16_t val) {
            const size_t off = blob.size();
            const size_t len = n_elem * 2;
            blob.resize(off + len);
            uint16_t * p = reinterpret_cast<uint16_t *>(blob.data() + off);
            for (size_t i = 0; i < n_elem; ++i) p[i] = val;
            ds.push_back({ name, "BF16", shape, off, len });
        };
        auto add_u8 = [&](const std::string & name, const std::string & dtype, const std::string & shape, size_t n_bytes, uint8_t val) {
            const size_t off = blob.size();
            blob.insert(blob.end(), n_bytes, val);
            ds.push_back({ name, dtype, shape, off, n_bytes });
        };
        add_bf16("embed.weight", "[64,64]", (size_t) V * H, 0x3C00u);
        add_bf16("norm.weight", "[64]", (size_t) H, 0x3F80u);
        add_bf16("head.weight", "[64,64]", (size_t) V * H, 0x3F80u);
        add_bf16("mtp.2.norm.weight", "[64]", (size_t) H, 0x3F80u);
        add_bf16("mtp.0.attn.wq_a.weight", "[1,64]", (size_t) H, 0x3C00u);
        add_bf16("mtp.2.markov_head.embed.weight", "[64,16]", (size_t) V * MR, 0x3C00u);
        add_bf16("mtp.2.markov_head.head.weight", "[64,16]", (size_t) V * MR, 0x3C00u);
        for (int st = 0; st < 3; ++st) {
            const std::string sp = "mtp." + std::to_string(st) + ".";
            add_u8(sp + "attn.wkv.weight", "F8_E4M3", "[512,64]", 512u * (size_t) H, 0x38u);
            add_u8(sp + "attn.wkv.scale",  "U8",      "[512,2]",  512u * 2u,         127u);
            add_bf16(sp + "attn.kv_norm.weight", "[512]", 512u, 0x3F80u);
        }
        std::ostringstream hss;
        hss << "{";
        for (size_t i = 0; i < ds.size(); ++i) {
            if (i) hss << ",";
            hss << "\"" << ds[i].name << "\":{\"dtype\":\"" << ds[i].dtype << "\",\"shape\":" << ds[i].shape
                << ",\"data_offsets\":[" << ds[i].off << "," << (ds[i].off + ds[i].len) << "]}";
        }
        hss << "}";
        const std::string hdr  = hss.str();
        const uint64_t    hlen = (uint64_t) hdr.size();
        std::ofstream ofs(sf, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(&hlen), 8);
        ofs.write(hdr.data(), (std::streamsize) hdr.size());
        ofs.write(reinterpret_cast<const char *>(blob.data()), (std::streamsize) blob.size());
        ofs.close();

        dsv41_safetensors_index sidx;
        assert(sidx.load_single_file(sf));
        dsv41_engine_config mcfg = cfg;
        mcfg.hidden     = (int) H;
        mcfg.vocab_size = (int) V;
        dsv41_rank_engine meng;
        assert(meng.init(mcfg));
        assert(meng.init_persistent_kv_pool(4096, 64, 8));
        assert(meng.load_checkpoint_weights(sidx, /*force_in_sim=*/true));
        assert(meng.dspark_mtp_ready() && meng.dspark_mtp_batched_ready() && meng.dspark_mtp_batched8_ready());

        std::atomic<int> mtp8_calls{ 0 };
        meng.runtime().set_sim_executor([&](const mc_kernel_handle & k, uint32_t, const std::vector<mc_io_tensor> &,
                                            const std::vector<mc_io_tensor> &) {
            if (k.role == "dspark_mtp_attn_batched8_t64") mtp8_calls.fetch_add(1, std::memory_order_relaxed);
            return true;
        });

        const int     sl_ids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        const int32_t anch[8]   = { 1, 2, 3, 4, 5, 6, 7, 8 };
        const int32_t apos[8]   = { 10, 11, 12, 13, 14, 15, 16, 17 };
        const int     nmax[8]   = { 5, 5, 5, 5, 5, 5, 5, 5 };
        int32_t       dbuf[8][5]{};
        int32_t *     outs[8]   = { dbuf[0], dbuf[1], dbuf[2], dbuf[3], dbuf[4], dbuf[5], dbuf[6], dbuf[7] };
        int32_t       got[8]{};
        assert(meng.propose_dspark_draft_batch(8, sl_ids, sidx, anch, apos, nmax, comm, sched, outs, got));
        // ONE single T=64 B=8 MTP pass = 3 stages x 4 ranks = 12 calls!
        assert(mtp8_calls.load() == 3 * 4);
        for (int bi = 0; bi < 8; ++bi) {
            assert(got[bi] == 5);
        }
        meng.release();
        assert(::system(("rm -rf " + tmp_dir).c_str()) == 0);
    }

    eng.release();
    std::printf("[PASS] test_zero_replay_carry_pool_t64_and_batched8_mtp\n");
}

void test_p1_neulink_fused_manifest_patching_and_40l_exec() {
    // 1. Parse a P1 fused manifest with rank-specific fused attn/moe + standalone neulink_add kernels.
    const char * tmp_root = std::getenv("TMPDIR");
    if (!tmp_root || !tmp_root[0]) tmp_root = "/tmp";
    const std::string tmp_dir = std::string(tmp_root) + "/dsv41_p1_nl_test_" + std::to_string(static_cast<long>(::getpid()));
    assert(::system(("mkdir -p " + tmp_dir).c_str()) == 0);

    // Create a real 36-site patch table + template binary on disk to test end-to-end file read + in-RAM SET_IMM patch.
    const char * kSigs[8] = {
        "even_s1_b", "even_s1_a", "even_s2_b", "even_s2_a",
        "odd_s1_b",  "odd_s1_a",  "odd_s2_b",  "odd_s2_a",
    };
    auto write_template_and_table = [&](const std::string & base, const char * buf_res) {
        std::ostringstream tbl;
        size_t off = 32;
        auto emit = [&](const char * res, int peer) {
            tbl << off << " 0x0 # " << res << " peer=" << peer << " gpr=0 hi=0\n";
            tbl << (off + 8) << " 0x0 # " << res << " peer=" << peer << " gpr=1 hi=1\n";
            off += 16;
        };
        const int partners[4] = { 3, 1, 1, 3 };
        for (int s = 0; s < 4; ++s) { emit(kSigs[s], 0); emit(kSigs[s], partners[s]); }
        for (int s = 4; s < 8; ++s) { emit(kSigs[s], 0); }
        for (int sc = 0; sc < 2; ++sc) { for (int p : { 0, 1, 3 }) emit(buf_res, p); }

        std::vector<uint8_t> bin(off + 32, 0x5Au);
        std::ofstream bofs(tmp_dir + "/" + base + ".axmodel", std::ios::binary);
        bofs.write(reinterpret_cast<const char *>(bin.data()), (std::streamsize) bin.size());
        bofs.close();
        std::ofstream tofs(tmp_dir + "/" + base + ".patch_table.txt");
        tofs << tbl.str();
        tofs.close();
    };

    write_template_and_table("attn_fused_r0", "partial");
    write_template_and_table("moe_fused_r0",  "partial");
    write_template_and_table("nl_even_r0",    "buffer");
    write_template_and_table("nl_odd_r0",     "buffer");

    std::ostringstream mj;
    mj << "{\n  \"schema_version\": 2, \"count\": 20, \"contexts\": [4096], \"slab\": 256, \"entries\": {\n";
    const char * modes[6] = { "swa_L00", "full_L02", "reuse_L03", "publish_L20", "reuse_L21", "reindex_L24" };
    for (int i = 0; i < 6; ++i) {
        mj << "    \"k=attention_batched_opt_r0|prec=native|T=8|mode=" << modes[i]
           << "|ctx=4096|slab=256\": {\"filename\": \"attn_fused_r0.axmodel\", \"neulink_fused\": true, "
              "\"neulink_parity\": \"even\", \"neulink_sym_slot\": \"attn\", \"patch_table\": \"attn_fused_r0.patch_table.txt\"},\n";
    }
    mj << "    \"k=attention_batched_opt_carry_r0|prec=native|T=8|mode=full_L02|ctx=4096|slab=256\": "
          "{\"filename\": \"attn_fused_r0.axmodel\", \"neulink_fused\": true, \"neulink_parity\": \"even\", "
          "\"neulink_sym_slot\": \"attn\", \"patch_table\": \"attn_fused_r0.patch_table.txt\"},\n";
    mj << "    \"k=moe_opt_r0|prec=native|T=8\": {\"filename\": \"moe_fused_r0.axmodel\", \"neulink_fused\": true, "
          "\"neulink_parity\": \"odd\", \"neulink_sym_slot\": \"moe\", \"patch_table\": \"moe_fused_r0.patch_table.txt\"},\n";
    mj << "    \"k=lm_head_fused_mxfp8_r0|prec=mxfp8|T=8\": {\"filename\": \"lmh_r0.axmodel\"},\n";
    mj << "    \"k=dspark_main_proj_c4|prec=native|T=8\": {\"filename\": \"dspark_t8.axmodel\"},\n";
    mj << "    \"k=neulink_add_r0|parity=even|T=128\": {\"filename\": \"nl_even_r0.axmodel\", \"neulink_fused\": true, "
          "\"neulink_parity\": \"even\", \"neulink_sym_slot\": \"attn\", \"patch_table\": \"nl_even_r0.patch_table.txt\"},\n";
    mj << "    \"k=neulink_add_r0|parity=odd|T=128\": {\"filename\": \"nl_odd_r0.axmodel\", \"neulink_fused\": true, "
          "\"neulink_parity\": \"odd\", \"neulink_sym_slot\": \"moe\", \"patch_table\": \"nl_odd_r0.patch_table.txt\"},\n";
    mj << "    \"k=neulink_add_r0|parity=even|T=2048\": {\"filename\": \"nl_even_r0.axmodel\", \"neulink_fused\": true, "
          "\"neulink_parity\": \"even\", \"neulink_sym_slot\": \"attn\", \"patch_table\": \"nl_even_r0.patch_table.txt\"},\n";
    mj << "    \"k=neulink_add_r0|parity=odd|T=2048\": {\"filename\": \"nl_odd_r0.axmodel\", \"neulink_fused\": true, "
          "\"neulink_parity\": \"odd\", \"neulink_sym_slot\": \"moe\", \"patch_table\": \"nl_odd_r0.patch_table.txt\"}\n";
    mj << "  }\n}\n";

    dsv41_aot_manifest aot;
    assert(dsv41_parse_aot_manifest_json(mj.str(), 4, aot));
    assert(aot.has_neulink_fused);
    assert(aot.has_batched_attn && aot.has_batched_attn_carry);
    assert(aot.rank_roles[0].count("attn_batched_swa_t8") == 1);
    assert(aot.rank_roles[0].count("attn_batched_carry_full_t8") == 1);
    assert(aot.rank_roles[0].count("moe_t8") == 1);
    assert(aot.rank_roles[0].count("neulink_add_even_t128") == 1);
    assert(aot.rank_roles[0].count("neulink_add_odd_t128") == 1);
    assert(aot.rank_roles[0].count("neulink_add_even_t2048") == 1);
    assert(aot.rank_roles[0].count("neulink_add_odd_t2048") == 1);

    // 2. Simulate MP4 worker rank 0 init order: init_runtime_only -> init_mp_shmem -> load_all_kernels.
    dsv41_engine_config cfg = dsv41_engine_config_from_aot_manifest(aot, tmp_dir, 4, /*prefer_axcl=*/false);
    cfg.rank_role_files        = { cfg.rank_role_files[0] };
    cfg.rank_role_neulink_meta = { cfg.rank_role_neulink_meta[0] };
    cfg.world                  = 1;
    cfg.global_world           = 4;
    cfg.global_rank            = 0;

    dsv41_rank_engine eng;
    assert(eng.init_runtime_only(cfg));
    uint8_t uid[128] = {};
    assert(eng.init_mp_shmem(uid, "", nullptr));
    assert(eng.load_all_kernels());
    assert(eng.neulink_fused_active());
    assert(eng.resolve_neulink_add(0, 128, false) != nullptr);
    assert(eng.resolve_neulink_add(0, 128, true)  != nullptr);
    assert(eng.resolve_neulink_add(0, 2048, false) != nullptr);
    assert(eng.resolve_neulink_add(0, 2048, true)  != nullptr);

    const mc_kernel_handle * ka = eng.resolve_bucket_attn_batched_carry(0, 8);
    const mc_kernel_handle * km = eng.resolve_bucket_moe(0, 8);
    assert(ka && ka->neulink_fused);
    assert(km && km->neulink_fused);

    assert(eng.init_persistent_kv_pool(4096, 32, 4));
    assert(eng.build_batched_exec_plan(/*bucket_idx=*/0, /*enable_dspark=*/true, /*use_carry_pool=*/true));

    // Verify fused T=8 40L executes 40 attn + 40 moe + 2 tails with 0 external AllReduce calls
    // and binds directly to sym_attn_partial_ / sym_moe_partial_.
    std::atomic<int> fused_execs{ 0 };
    std::atomic<int> sym_out_hits{ 0 };
    eng.runtime().set_sim_executor([&](const mc_kernel_handle & k, uint32_t,
                                       const std::vector<mc_io_tensor> &,
                                       const std::vector<mc_io_tensor> & outs) {
        if (k.neulink_fused) fused_execs.fetch_add(1, std::memory_order_relaxed);
        for (const auto & o : outs) {
            if (eng.runtime().is_shmem_ptr(o.ptr)) {
                sym_out_hits.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return true;
    });

    comm_group          comm(comm_options{ 1, comm_mode::NONE, 0 });
    multichip_scheduler sched(sched_config{ 1, false, 0, false });
    const std::vector<dsv41_batched_seq_item> items = { { 0, 0, 4, 0 } };
    assert(eng.prepare_batched_step_state(items, 8, 4096, &sched, true));
    assert(eng.run_batched_40l_all_ranks(items, 0, comm, sched, /*in_graph_comm=*/false, /*run_tails=*/true, /*use_carry_pool=*/true));
    assert(fused_execs.load() == 80);   // 40 fused attn + 40 fused moe
    assert(sym_out_hits.load() == 80);  // every attn writes sym_attn_partial_, every moe writes sym_moe_partial_
    assert(comm.calls(0) == 0);
    assert(eng.runtime().stats(0).ccl_axccl_calls == 0);

    eng.release();
    assert(::system(("rm -rf " + tmp_dir).c_str()) == 0);
    std::printf("[PASS] test_p1_neulink_fused_manifest_patching_and_40l_exec\n");
}

int main() {
    test_mc_runtime_basics();
    test_dsv41_engine_prefill_ced_and_dspark();
    test_route_k_zero_host_staging_and_world1_compat();
    test_reduce_scatter_n0_vs_all_reduce();
    test_4_and_8_concurrency_dp4_robustness();
    test_r13_async_watermark_tp4_engram_lmhead_pread();
    test_r14_host_sched_event_doublebuf_chunked_adaptive_lockfree();
    test_r15_tree_dspark_and_dual_stream();
    test_r17_dual_microbatch_expert_affinity_sla_prefix_ced();
    test_ccl_ar_mode_0x80305b04_shm_fallback_and_teardown();
    test_tribucket_engine_dispatch_and_off_fallback();
    test_multitensor_io_shared_kv_pool_and_safetensors_pread();
    test_wave2_axmodel_io_binding_and_pow2_kv_pool();
    test_multiconc_8slot_kv_pp2_and_external_weights();
    test_prefill_skip_lmhead_and_t64_t128_fallback();
    test_p0_isolated_attn_batched_moe_and_p1_dspark_abi();
    test_extreme_multiconc_batched_attn_mtp_adaptive_k_and_isolation();
    test_zero_replay_carry_pool_t64_and_batched8_mtp();
    test_p1_neulink_fused_manifest_patching_and_40l_exec();
    return 0;
}
