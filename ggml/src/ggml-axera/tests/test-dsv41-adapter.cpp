// Host unit tests for active DeepSeek-V4.1-Flash planner, manifest parser, KV metadata & quant packers.
#include "../models/deepseek_v4_1_flash/dsv41_plan.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace axera;

static void test_layer_schedule_40() {
    assert(dsv41_describe_layer(0).mode == dsv41_layer_mode::SWA);
    assert(dsv41_describe_layer(1).mode == dsv41_layer_mode::SWA);
    assert(dsv41_describe_layer(2).mode == dsv41_layer_mode::FULL);
    assert(dsv41_describe_layer(2).ratio == 2);
    assert(dsv41_describe_layer(5).mode == dsv41_layer_mode::REUSE_R2);
    assert(dsv41_describe_layer(8).mode == dsv41_layer_mode::FULL);
    assert(dsv41_describe_layer(14).mode == dsv41_layer_mode::FULL);
    assert(dsv41_describe_layer(20).mode == dsv41_layer_mode::PUBLISH);
    assert(dsv41_describe_layer(20).ratio == 1);
    assert(dsv41_describe_layer(24).mode == dsv41_layer_mode::REINDEX);
    assert(dsv41_describe_layer(36).mode == dsv41_layer_mode::REINDEX);
    assert(dsv41_describe_layer(37).is_dspark_tap);
    assert(dsv41_describe_layer(38).is_dspark_tap);
    assert(dsv41_describe_layer(39).is_dspark_tap);
}

static void test_vocab_top1_and_logits_writeback() {
    vocab_shard_top1 shards[4] = {
        { 1.5f, 100 }, { 4.25f, 35000 }, { 3.0f, 70000 }, { 4.25f, 99999 }
    };
    const auto best = dsv41_reduce_vocab_top1(shards, 4);
    assert(best.id == 35000 && std::fabs(best.val - 4.25f) < 1e-6f);

    std::vector<float> logits(256, 0.0f);
    dsv41_write_output_logits_row(logits.data(), 256, 42, 7.5f, /*clear_background=*/true);
    assert(logits[42] == 7.5f);
    assert(logits[0] < -1e8f && logits[255] < -1e8f);
}

static void test_tribucket_zero_replay_and_adaptive_k() {
    assert(dsv41_bucket_index(1) == 0);
    assert(dsv41_bucket_index(8) == 0);
    assert(dsv41_bucket_index(16) == 1);
    assert(dsv41_bucket_index(32) == 2);
    assert(dsv41_bucket_index(64) == 3);
    assert(dsv41_exact_bucket_index(1) == DSV41_BUCKET_IDX_T1);
    assert(dsv41_exact_bucket_index(6) == DSV41_BUCKET_IDX_T6);

    // Zero-replay carry mode must never emit replay_tokens on odd start_pos.
    const auto p_odd = dsv41_plan_tribucket_steps(/*start_pos=*/17, /*n_tokens=*/6, /*ctx=*/4096,
                                                  /*max_b=*/64, /*zero_replay_carry=*/true, /*max_final=*/64);
    assert(p_odd.ok && p_odd.steps.size() == 1);
    assert(p_odd.steps[0].replay_tokens == 0);
    assert(p_odd.steps[0].valid_tokens == 6);
    assert(p_odd.end_pos == 23);

    // Adaptive draft_k schedule (C=1..2 -> 5, C=3..8 -> 3, C>8 -> 0).
    assert(dsv41_adaptive_draft_k(1, 5) == 5);
    assert(dsv41_adaptive_draft_k(2, 5) == 5);
    assert(dsv41_adaptive_draft_k(4, 5) == 3);
    assert(dsv41_adaptive_draft_k(8, 5) == 0);
    assert(dsv41_adaptive_draft_k(9, 5) == 0);
}

static void test_kv_capacity_and_batched_meta() {
    assert(dsv41_kv_pool_capacity(4096, 256, 2) >= 2176);
    assert(dsv41_kv_pool_capacity(4096, 256, 1) >= 4352);

    const std::vector<dsv41_batched_seq_item> items = {
        { 0, 10, 4, 0 },
        { 1, 21, 4, 4 },
    };
    const auto meta = dsv41_build_batched_attn_meta(items, /*bucket_rows=*/8, /*ctx=*/4096,
                                                    /*max_bucket=*/256, /*use_carry_pool=*/true, /*pool_slots=*/8);
    assert((int) meta.positions.size() == 8);
    assert(meta.positions[0] == 10 && meta.positions[3] == 13);
    assert(meta.positions[4] == 21 && meta.positions[7] == 24);
    assert(meta.valid_mask[0] == 1 && meta.valid_mask[7] == 1);
}

static void test_aot_manifest_parse_and_quant_packers() {
    const std::string j = R"({
      "schema_version": 2,
      "context": 4096,
      "slab": 256,
      "entries": {
        "k=sb_swa2_r0|prec=nvfp4|T=1|ctx=4096|slots=8": {
          "filename": "sb_swa2_nvfp4_t1_r0.axmodel",
          "neulink_fused": true,
          "neulink_parity": "even",
          "neulink_sym_slot": "attn",
          "patch_table": "sb_swa2_nvfp4_t1_r0.axmodel.patch_table.txt"
        },
        "k=lm_head_fused_mxfp8_r0|prec=mxfp8|T=1": {
          "filename": "lm_head_fused_mxfp8_t1_r0.axmodel"
        }
      }
    })";
    dsv41_aot_manifest m;
    assert(dsv41_parse_aot_manifest_json(j, 4, m));
    assert(m.context_len == 4096);
    assert(m.has_neulink_fused);
    assert(m.has_mxfp8_lm_head);

    // Quant packers smoke (NVFP4-G16 + MXFP8-G32).
    const int64_t rows = 4, cols = 64;
    std::vector<uint16_t> bf16((size_t) (rows * cols), 0x3F80u);  // 1.0f
    std::vector<uint8_t>  q8((size_t) (rows * cols)), s8((size_t) (rows * (cols / 32)));
    std::vector<uint8_t>  q4((size_t) (rows * (cols / 2))), s4((size_t) (rows * (cols / 16)));
    dsv41_pack_bf16_to_mxfp8_g32(bf16.data(), q8.data(), s8.data(), rows, cols);
    dsv41_pack_bf16_to_nvfp4_g16(bf16.data(), q4.data(), s4.data(), rows, cols);
    assert(q8[0] != 0 && q4[0] != 0 && s4[0] != 0);
}

int main() {
    test_layer_schedule_40();
    test_vocab_top1_and_logits_writeback();
    test_tribucket_zero_replay_and_adaptive_k();
    test_kv_capacity_and_batched_meta();
    test_aot_manifest_parse_and_quant_packers();
    std::printf("test-dsv41-adapter: ALL PASS\n");
    return 0;
}
