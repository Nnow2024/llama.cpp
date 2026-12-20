// Axera NPU backend: DeepSeek-V4.1-Flash 4-chip TP4+EP4 + CED + DSpark planner and executor (SDK-free, host-testable).
#pragma once

#include "../../core/comm.h"
#include "../../core/dflash_bridge.h"
#include "../../core/multichip_sched.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace axera {

constexpr int DSV41_LAYERS             = 40;
constexpr int DSV41_HIDDEN             = 5120;
constexpr int DSV41_HC_STREAMS         = 4;
constexpr int DSV41_SWA_WINDOW         = 128;
constexpr int DSV41_SWA_RING_SLOTS     = 256;
constexpr int DSV41_PREFILL_WAVE_ROWS  = 2048;
constexpr int DSV41_CED_REPLAY_ROWS    = 2560;
constexpr int DSV41_DSPARK_LAYERS      = 3;
constexpr int DSV41_DSPARK_BLOCK_SIZE  = 5;
constexpr int DSV41_DSPARK_NOISE_ID    = 128799;
constexpr int      DSV41_MAX_SLOTS          = 8;
constexpr uint64_t DSV41_ENGRAM_TABLE_L1    = 384006168ULL;
constexpr uint64_t DSV41_ENGRAM_TABLE_L14   = 384016682ULL;
constexpr int      DSV41_ENGRAM_FEATURES    = 24;  // 3 n-gram orders {2,3,4} x 8 heads

enum class dsv41_layer_mode : uint8_t {
    SWA      = 0,  // layers 0, 1 (ratio 0)
    FULL     = 1,  // layers 2, 8, 14 (ratio 2, write main KV + full Top-512)
    REUSE_R2 = 2,  // layers 3-7, 9-13, 15-19 (ratio 2, reuse KV & Top-512)
    PUBLISH  = 3,  // layer 20 (ratio 1, write main KV + Top-512 + publish 2048 candidate blocks)
    REINDEX  = 4,  // layers 24, 28, 32, 36 (ratio 1, rescore layer-20 candidate blocks)
    REUSE_R1 = 5,  // layers 21-23, 25-27, 29-31, 33-35, 37-39 (ratio 1, reuse L20 KV & latest Top-512)
};

struct dsv41_layer_spec {
    int              layer            = 0;
    dsv41_layer_mode mode             = dsv41_layer_mode::SWA;
    int              ratio            = 0;
    int              kv_source        = -1;
    int              selection_source = -1;
    bool             has_engram       = false;
    bool             is_dspark_tap    = false;  // layers 37, 38, 39
};

dsv41_layer_spec dsv41_describe_layer(int layer);
const char *     dsv41_layer_role_prefix(dsv41_layer_mode mode);

// Exact CED (Compressed Encoder-Decoder) execution plan for a prompt of `n_tokens`.
struct dsv41_ced_plan {
    int  n_tokens      = 0;
    bool use_ced       = false;
    int  enc_waves     = 0;  // waves of <=2048 rows for encoder layers 0..19
    int  dec_waves     = 0;  // waves for decoder layers 20..39
    int  replay_offset = 0;  // starting token index for decoder replay
    int  replay_rows   = 0;  // rows executed by decoder layers 20..39
    uint64_t expected_collectives = 0;  // golden count for comm_group::commit()
};

dsv41_ced_plan dsv41_plan_prefill(int n_tokens, bool enable_ced = true, int replay_rows = DSV41_CED_REPLAY_ROWS);

// Transactional speculative state for one sequence (SWA ring cursor + ratio-2 carry parity + adaptive DSpark gate).
// Mirrors deepseek_v4_1_flash_c4 verification_buffers / commit_verified and avoids mid-request graph topology churn.
struct dsv41_dspark_state {
    int64_t committed_pos     = 0;
    bool    carry_pending     = false;  // odd parity on ratio-2 encoder source layers {2, 8, 14}
    bool    dspark_active     = true;
    int     rounds            = 0;
    int     total_accepted    = 0;
    int     min_gate_rounds   = 10;     // RBA Round 3 lesson (Qwen3_opt_pipeline_1214): >=10 rounds avoids preamble false-kill
    float   close_tau         = 1.6f;   // disable DSpark if rolling accepted/round falls below close_tau
    int32_t ngram_hist[3]     = { 0, 0, 0 };  // per-slot rolling 3-token window for Engram {2,3,4}-grams

    // Commit `accepted` tokens (1..n_verify, anchor included) and update rolling acceptance gate.
    void commit_verify(int accepted, int n_verify);
    // Atomically advances per-slot Engram n-gram history for accepted tokens only (rolls back rejected draft tokens).
    void commit_ngram_tokens(const int32_t * tokens, int accepted);
    void reset(int64_t pos = 0);
};

// 4-chip vocab-sharded argmax reduction (exchanges 8 bytes per row per rank instead of 2.58 MB full logits).
struct vocab_shard_top1 {
    float   val = -1e30f;
    int32_t id  = 0;
};

vocab_shard_top1 dsv41_reduce_vocab_top1(const vocab_shard_top1 * rank_top1, int world);

enum class dsv41_attn_parallel_mode : uint8_t {
    DP4_ALLGATHER      = 0,  // Token-sharded DP4 Attention + AllGather (L=2048 chunked prefill)
    TP4_ALLREDUCE      = 1,  // Head-sharded TP4 Attention + AllReduce
    REPLICATED_NO_COMM = 2,  // Full-T replicated Attention on all 4 chips: 0 Attention collectives (-40 C2C/step in Decode)
};

// Callbacks representing per-rank kernel launches (bound to real AXCL/AX_ENGINE kernels on board, or reference ops in host tests).
struct dsv41_step_ops {
    dsv41_attn_parallel_mode attn_mode        = dsv41_attn_parallel_mode::DP4_ALLGATHER;
    // When true (Route-K in-graph NeuLink or AXCCL device-side async comm), skips per-layer
    // host staging allocation and 80 host-thread barriers; each rank fires all 40 layers lock-free.
    bool                     device_side_comm = false;
    // Runs Attention on `rank` for `layer` and `wave`, writing `[local_rows, hidden]` (DP4) or `[rows, hidden]` (TP4) BF16.
    std::function<void(int rank, int layer, int wave, uint16_t * attn_out)> attn;
    // Runs EP4 MoE (96 local experts + TP4 shared + fused attn post-mHC) reading `[rows, hidden]` BF16,
    // writing local partial `[rows, hidden]` BF16 into `moe_partial`.
    std::function<void(int rank, int layer, int wave, const uint16_t * attn_full, uint16_t * moe_partial)> moe;
    // Optional layer-19 -> layer-20 CED global KV projection.
    std::function<void(int rank, int wave)> ced_project;
    // Optional Host Engram async prefetch (dispatched BEFORE Layer 0 to hide L1 behind L0 & L14 behind L0..13).
    std::function<void(int layer)> engram_prefetch;
    // Optional Device Engram OC-4 / Route-K fused apply right before Attention at layers {1, 14}.
    std::function<void(int rank, int layer, int wave)> engram_apply;
    // Optional step-end unified-stream sync (invoked ONCE per 40-layer step; zero per-op host barriers).
    std::function<void(int rank)> sync_rank;
};

// Deduplicated Host Engram table lookup plan for a 1/4/8-concurrency batch.
struct dsv41_engram_coalesced {
    int                   layer       = 1;
    int                   n_tokens    = 0;
    int                   raw_lookups = 0;
    std::vector<uint32_t> unique_rows;  // deduplicated table row IDs to fetch once from Host DRAM/mmap
    std::vector<uint32_t> gather_idx;   // [n_tokens * 24] index into unique_rows
    float dedup_ratio() const {
        return unique_rows.empty() ? 1.0f : (float) raw_lookups / (float) unique_rows.size();
    }
};

// Coalesces 24 n-gram hashes per live token across concurrent slots to eliminate redundant Host lookups.
dsv41_engram_coalesced dsv41_coalesce_engram_hashes(int layer,
                                                    const int32_t * token_ids,
                                                    const int32_t * prev3_per_token,
                                                    int n_tokens,
                                                    const uint8_t * valid_mask = nullptr);

// Executes one 40-layer step (prefill with optional CED + dual-wave overlap, or T=1/4/8 verify/decode)
// across `sched.world()` ranks and asserts exact collective counts via `comm.commit()`.
struct dsv41_run_summary {
    uint64_t collectives_per_rank = 0;
    int      layers_executed      = 0;
    int      waves_executed       = 0;
    bool     used_ced             = false;
};

dsv41_run_summary dsv41_execute_prefill(comm_group & comm,
                                        multichip_scheduler & sched,
                                        const dsv41_ced_plan & plan,
                                        int wave_rows,
                                        int hidden,
                                        const dsv41_step_ops & ops);

// 2-slot ping-pong dual-microbatch Decode (C=4/8): overlaps microbatch B NPU compute with
// microbatch A MoE AllReduce across all 40 layers, combined with REPLICATED_NO_COMM (0 Attention AllGather).
dsv41_run_summary dsv41_execute_pingpong_decode(comm_group & comm,
                                                multichip_scheduler & sched,
                                                int n_microbatches,
                                                int rows_per_mb,
                                                int hidden,
                                                const dsv41_step_ops & ops,
                                                bool run_dspark_draft = false);

dsv41_run_summary dsv41_execute_verify_step(comm_group & comm,
                                            multichip_scheduler & sched,
                                            int n_verify,
                                            int hidden,
                                            const dsv41_step_ops & ops,
                                            bool run_dspark_draft = false);

// --- 4/8-Concurrency DP4-Attention + Merged EP4-MoE + ReduceScatter ---

enum class dsv41_dispatch_mode : uint8_t {
    SP4_SINGLE = 0,  // B == 1: 4 chips cooperate on 1 request (zero single-req regression)
    DP4_1SLOT  = 1,  // 2 <= B <= 4: 1:1 symmetric (1 request/chip, zero Attention duplication)
    DP4_2SLOT  = 2,  // 5 <= B <= 8: 2 requests/chip (intra-chip fused linear + merged MoE + ReduceScatter)
};

const char * dsv41_dispatch_mode_name(dsv41_dispatch_mode mode);
int          dsv41_snap_moe_batch_rows(int rows);
int          dsv41_snap_prefill_moe_rows(int rows);
const char * dsv41_moe_role_for_rows(int rows, bool is_prefill);

struct dsv41_slot_entry {
    bool               active         = false;
    int32_t            seq_id         = -1;
    int                owner_rank     = 0;
    int                kv_page_base   = 0;
    int64_t            ctx_len        = 0;
    uint64_t           affinity_group = 0;
    uint64_t           expert_mask    = 0;  // 64-bit recent active-expert bitmap
    float              ema_accept     = 3.2f;  // rolling accepted tokens/step for adaptive DSpark width
    dsv41_dspark_state tx;
};

struct dsv41_req_desc {
    int32_t  seq_id         = 0;
    int      n_tokens       = 1;
    int64_t  ctx_len        = 0;
    uint64_t affinity_group = 0;  // topic/prefix hash for expert-overlap co-batching
    uint64_t expert_mask    = 0;  // online 64-bit active-expert bitmap for Jaccard pairing
};

// Topic/prefix-affinity co-batching: picks up to `max_batch` requests prioritizing largest shared
// affinity_group to maximize MoE active-expert overlap across concurrent requests.
std::vector<dsv41_req_desc> dsv41_select_affinity_batch(const std::vector<dsv41_req_desc> & queue, int max_batch);
std::vector<dsv41_req_desc> dsv41_select_expert_affinity_batch(const std::vector<dsv41_req_desc> & queue, int max_batch);

struct dsv41_batch_plan {
    dsv41_dispatch_mode  mode                = dsv41_dispatch_mode::SP4_SINGLE;
    int                  world               = 1;
    int                  active_reqs         = 0;
    int                  slots_per_rank      = 1;
    int                  slot_width          = 4;
    int                  local_rows_per_rank = 4;
    int                  merged_moe_rows     = 4;
    std::vector<int32_t> rank_slot_seqs;  // [world * slots_per_rank], -1 for empty padded slot
    std::vector<uint8_t> valid_mask;      // [merged_moe_rows], 1 live / 0 padded or gated-down
    uint64_t             expected_collectives = 0;
};

// Production-robust multi-slot pool (B = 1..8):
//  - Weighted context-aware placement prevents two long-context requests colliding on one chip.
//  - Fixed static shapes + valid_mask prevent C2C deadlocks when slots dynamically join/leave or gate down.
//  - Atomic slot release at step boundaries only.
class dsv41_slot_pool {
  public:
    explicit dsv41_slot_pool(int world = 4, int max_slots = DSV41_MAX_SLOTS, int kv_pages_total = 0);

    dsv41_slot_entry & allocate_or_get(int32_t seq_id, int64_t est_ctx_len = 0);
    dsv41_slot_entry * find(int32_t seq_id);
    void               release_seq(int32_t seq_id);

    int     active_count() const;
    int     rank_slot_count(int rank) const;
    int64_t rank_ctx_load(int rank) const;
    int     world() const { return world_; }

    dsv41_batch_plan build_batch_plan(const std::vector<dsv41_req_desc> & reqs, bool run_dspark_draft = true);

    // Adaptive DSpark speculation width (1/3/4/5) driven by per-seq rolling acceptance & load.
    void update_accept_ema(int32_t seq_id, int accepted);
    void update_expert_mask(int32_t seq_id, uint64_t mask);
    int  adaptive_dspark_width(int active_reqs) const;

  private:
    int                           world_          = 4;
    int                           max_slots_      = DSV41_MAX_SLOTS;
    int                           pages_per_slot_ = 0;
    std::vector<dsv41_slot_entry> slots_;
};

// Executes one 4/8-concurrency DP4-Attn + AllGather + Merged EP4-MoE + ReduceScatter step.
dsv41_run_summary dsv41_execute_dp4_step(comm_group & comm,
                                         multichip_scheduler & sched,
                                         const dsv41_batch_plan & bp,
                                         int hidden,
                                         const dsv41_step_ops & ops,
                                         bool run_dspark_draft = false);

// Chunked Prefill + Decode interleaving plan (keeps Decode P99 TPOT bounded during concurrent long prompts).
struct dsv41_mixed_step_plan {
    bool is_prefill_chunk = false;
    int  prefill_tokens   = 0;  // 0 for decode step; snapped to 64/128/256/512 for prefill chunk
    int  decode_reqs      = 0;
    int  remaining_prompt = 0;
};

dsv41_mixed_step_plan dsv41_next_mixed_step(int pending_prefill_tokens,
                                            int active_decode_reqs,
                                            int chunk_budget = 128,
                                            int decode_streak = 0);

// Executes one real-silicon optimal TP4-Attention + AllReduce + EP4-MoE + AllReduce step (C=1/4/8 & short prefill).
dsv41_run_summary dsv41_execute_tp4_step(comm_group & comm,
                                         multichip_scheduler & sched,
                                         int rows,
                                         int hidden,
                                         const dsv41_step_ops & ops,
                                         bool run_dspark_draft = false);

// S1: Lossless Tree-DSpark verification (T=8 depth-3 binary tree or T=12 hybrid tree for C=1).
struct dsv41_tree_draft {
    std::vector<int32_t> token_ids;  // [T], slot 0 is root anchor
    std::vector<int32_t> parents;    // [T], parents[0] == -1
};

struct dsv41_tree_verify_result {
    std::vector<int32_t> accepted_nodes;   // verified path indices (root -> terminal matched node)
    std::vector<int32_t> accepted_tokens;  // accepted tokens including bonus token from target
};

dsv41_tree_draft         dsv41_build_binary_draft_tree(int32_t root_token,
                                                       const std::vector<std::pair<int32_t, int32_t>> & branch_top2,
                                                       int max_nodes = 8);
dsv41_tree_verify_result dsv41_verify_draft_tree(const dsv41_tree_draft & tree,
                                                 const std::vector<int32_t> & target_argmax);

// Dual-Microbatch (MB-A / MB-B) compute/AXCCL overlap executor:
// Overlaps MB-A collective on comm lane with MB-B compute (and vice-versa) across all 40 layers,
// hiding up to 100% of PCIe AXCCL latency on C=8 Decode (2x4) and L=2048 Prefill (2x1024).
dsv41_run_summary dsv41_execute_dual_microbatch_step(comm_group & comm,
                                                     multichip_scheduler & sched,
                                                     int rows_per_mb,
                                                     int hidden,
                                                     const dsv41_step_ops & ops_a,
                                                     const dsv41_step_ops & ops_b,
                                                     bool run_dspark_draft = false);

// Shared System-Prompt Prefix Cache -> reusable CED Layer-20 global KV/Index source pages.
struct dsv41_prefix_ced_entry {
    uint64_t prefix_hash     = 0;
    int32_t  prefix_len      = 0;
    int32_t  l20_kv_page     = -1;
    int32_t  l20_idx_page    = -1;
    int32_t  ref_count       = 0;
};

class dsv41_prefix_ced_cache {
  public:
    void publish_l20(uint64_t prefix_hash, int32_t prefix_len, int32_t kv_page, int32_t idx_page);
    const dsv41_prefix_ced_entry * lookup_reuse(uint64_t prefix_hash, int32_t prefix_len);
    void release(uint64_t prefix_hash);
    size_t size() const { return entries_.size(); }

  private:
    std::vector<dsv41_prefix_ced_entry> entries_;
};

// Parallel sparse-penalty Top-K candidate selection for 129,280-vocab production sampling (N0 tie-break exact).
struct dsv41_topk_item {
    float   logit = -1e30f;
    int32_t id    = -1;
};

std::vector<dsv41_topk_item> dsv41_fast_sparse_penalty_topk(const float * logits,
                                                            int32_t vocab_size,
                                                            int32_t top_k,
                                                            const int32_t * recent_ids,
                                                            int32_t n_recent,
                                                            float repeat_penalty,
                                                            int n_threads = 4);


// --- Strict-AOT Tri-Bucket (T=8/16/32) Router & Manifest Adapter ---
// Controlled by GGML_AXERA_DSV41_TRIBUCKET (default 1; 0 reverts to legacy role dispatch).
// Buckets 0..2 (T=8/16/32) are core decode/prefill; 3..4 (T=64/128) are optional prefill buckets
// activated automatically when present in manifest (0 extra weight CMM, safe fallback to T=32).
constexpr int DSV41_NUM_BUCKETS = 8;
constexpr int DSV41_BUCKET_ROWS[DSV41_NUM_BUCKETS] = { 8, 16, 32, 64, 128, 256, 1, 6 };
constexpr int DSV41_BUCKET_IDX_T1 = 6;
constexpr int DSV41_BUCKET_IDX_T6 = 7;

bool dsv41_tribucket_enabled();
bool dsv41_prefill_skip_tail_enabled();  // GGML_AXERA_PREFILL_SKIP_TAIL=1|0 (default 1)
bool dsv41_fast_pack_enabled();          // GGML_AXERA_FAST_PACK=1|0 (default 1)
int  dsv41_load_threads();               // GGML_AXERA_LOAD_THREADS (default clamp(nproc, 1, 12))
int  dsv41_bucket_index(int rows);
int  dsv41_exact_bucket_index(int rows);
int  dsv41_bucket_rows(int rows);

struct dsv41_tribucket_step {
    int  start_pos      = 0;      // even-aligned starting position for persistent KV write
    int  valid_tokens   = 0;      // new tokens committed in this step
    int  replay_tokens  = 0;      // 1 if an odd tail token was replayed to maintain even alignment
    int  bucket_rows    = 8;      // 8, 16, 32, 64, or 128
    int  bucket_idx     = 0;      // 0 (T=8), 1 (T=16), 2 (T=32), 3 (T=64), 4 (T=128)
    bool carry_replayed = false;
    bool is_final_chunk = false;  // true only on last step (gates LM-Head + DSpark tail execution)
};

struct dsv41_tribucket_plan {
    bool                              ok                = false;
    int                               start_pos         = 0;
    int                               n_tokens          = 0;
    int                               context_len       = 0;
    int                               end_pos           = 0;
    bool                              end_carry_pending = false;
    std::vector<dsv41_tribucket_step> steps;
};

dsv41_tribucket_plan dsv41_plan_tribucket_steps(int  start_pos,
                                                int  n_tokens,
                                                int  context_len,
                                                int  max_bucket        = 32,
                                                bool zero_replay_carry = false,
                                                int  max_final_bucket  = 0);

enum class dsv41_lm_head_fmt {
    AUTO  = 0,  // prefer MXFP8 when lm_head_fused_mxfp8 is present in manifest, else BF16
    MXFP8 = 1,
    BF16  = 2,
};

enum class dsv41_weight_precision {
    NATIVE  = 0,  // MXFP8 Attention/Dense/Shared + MXFP4 Routed Experts + BF16 Vec/Router/mHC
    MXFP4   = 1,  // Full-stack MXFP4 Attention/Dense/Shared/mHC + MXFP4 Routed Experts
    HYBRID4 = 2,  // Lossless hybrid: BF16 mHC/router + FP32 sink + MXFP8 wqa/wkv/indexer + MXFP4 wqb/woa/wob/shared
};

// Runtime env toggles: GGML_AXERA_LM_HEAD_FMT=mxfp8|bf16, GGML_AXERA_DSV41_PRECISION=native|mxfp4,
// GGML_AXERA_NGRAM_DRAFT=1|0, GGML_AXERA_ADAPTIVE_DRAFT=1|0, GGML_AXERA_DRAFT_K_TABLE="5,5,3,1",
// GGML_AXERA_BATCHED_ATTN=1|0, GGML_AXERA_BATCHED_MTP=1|0.
dsv41_lm_head_fmt      dsv41_resolve_lm_head_fmt_from_env();
dsv41_weight_precision dsv41_resolve_precision_from_env();
bool                   dsv41_ngram_draft_enabled();
bool                   dsv41_dspark_draft_enabled();
bool                   dsv41_adaptive_draft_enabled();
std::array<int, 4>     dsv41_parse_draft_k_table(const char * spec);
int                    dsv41_adaptive_draft_k(int active_seqs, int user_n_max);
bool                   dsv41_batched_attn_enabled();
bool                   dsv41_batched_mtp_enabled();
bool                   dsv41_zero_replay_carry_enabled();
bool                   dsv41_iso_zerocopy_enabled();

// Lightweight in-process C ABI bridge for ggml_backend_axera_dspark_draft (common/speculative.cpp).
struct dsv41_dspark_draft_callbacks {
    int  (*available)(void *) = nullptr;
    int  (*draft)(void *, int32_t seq_id, const int32_t * prompt_tokens, int32_t n_prompt,
                  int32_t anchor_token, int32_t anchor_pos, int32_t n_max, int32_t * out_drafts) = nullptr;
    void (*on_accept)(void *, int32_t seq_id, int32_t n_accepted) = nullptr;
    void (*on_reset)(void *, int32_t seq_id, int32_t pos_from) = nullptr;
    void (*draft_batch)(void *, int32_t n_seqs,
                        const int32_t * seq_ids,
                        const int32_t * const * prompt_tokens,
                        const int32_t * n_prompts,
                        const int32_t * anchor_tokens,
                        const int32_t * anchor_pos,
                        const int32_t * n_max_per_seq,
                        int32_t * const * out_drafts,
                        int32_t * out_n_drafts) = nullptr;
    void * user_data = nullptr;
};
void         dsv41_register_dspark_draft_callbacks(const dsv41_dspark_draft_callbacks & cbs);
void         dsv41_unregister_dspark_draft_callbacks(void * user_data);
const void * dsv41_dspark_draft_c_api();

struct dsv41_neulink_patch_meta {
    bool        neulink_fused = false;
    std::string parity;       // "even" or "odd"
    std::string sym_slot;     // "attn" or "moe"
    std::string patch_table;  // filename relative to cache_dir
};

struct dsv41_aot_manifest {
    int                                             schema_version         = 0;
    int                                             entry_count            = 0;
    int                                             mapped_entries         = 0;
    int                                             optional_entries       = 0;
    int                                             context_len            = 4096;
    int                                             slab                   = 256;
    int                                             max_bucket_rows        = 32;
    bool                                            dspark_v2              = false;
    bool                                            has_mxfp8_lm_head      = false;
    bool                                            has_batched_attn       = false;
    bool                                            has_batched_attn_carry = false;
    bool                                            has_batched_mtp        = false;
    bool                                            has_batched_mtp8       = false;
    bool                                            has_neulink_fused      = false;
    std::map<std::string, std::string>              shared_roles;
    std::map<std::string, std::string>              optional_roles;
    std::vector<std::map<std::string, std::string>> rank_roles;
    std::map<std::string, dsv41_neulink_patch_meta>              shared_neulink_meta;
    std::vector<std::map<std::string, dsv41_neulink_patch_meta>> rank_neulink_meta;
};

// Descriptor & metadata builder for multi-sequence attention_batched_opt (T in {8,16,32}, MAX_SEQS=8).
struct dsv41_batched_seq_item {
    int slot_id     = 0;  // 0..DSV41_MAX_SLOTS-1
    int start_pos   = 0;  // even-aligned starting position for this sequence
    int active_rows = 1;  // replay_tokens + valid_tokens
    int dst_row_off = 0;  // contiguous row start inside shared T
};

struct dsv41_batched_ratio_meta {
    int                  cap_per_seq = 0;
    int                  trash_row   = 0;  // DSV41_MAX_SLOTS * cap_per_seq
    int                  n_pairs     = 0;  // T / ratio
    std::vector<int32_t> main_base;        // [T]
    std::vector<int32_t> valid_lengths;    // [T]
    std::vector<int32_t> block_counts;     // [T]
    std::vector<int32_t> pair_a_idx;       // [M]
    std::vector<int32_t> pair_b_idx;       // [M]
    std::vector<int32_t> main_write_dest;  // [M]
    std::vector<int32_t> pair_rope_pos;    // [M]
};

struct dsv41_batched_attn_meta {
    int                                     bucket_rows = 8;
    std::vector<int32_t>                    positions;       // [T]
    std::vector<int32_t>                    swa_base;        // [T]
    std::vector<int32_t>                    swa_write_dest;  // [T] (pad -> 2048)
    std::vector<uint8_t>                    valid_mask;      // [T]
    std::array<dsv41_batched_ratio_meta, 3> ratio_meta;      // indexed by ratio in {1, 2}
};

dsv41_batched_attn_meta dsv41_build_batched_attn_meta(const std::vector<dsv41_batched_seq_item> & items,
                                                      int                                         bucket_rows,
                                                      int                                         context_len,
                                                      int                                         max_bucket     = 32,
                                                      bool                                        use_carry_pool = false);

// Power-of-2 compressed KV/index pool capacity matching Wave-2 .axmodel cache_operands():
// compressed = (context_len + max_bucket) / max(1, ratio); capacity = 1 << max(3, bit_length(compressed - 1)).
int dsv41_kv_pool_capacity(int context_len, int max_bucket, int ratio);

bool dsv41_parse_aot_manifest_json(const std::string & json_text,
                                   int                 world,
                                   dsv41_aot_manifest & out);

bool dsv41_load_aot_manifest_file(const std::string &  path,
                                  int                  world,
                                  dsv41_aot_manifest & out);


// Write top-1 token peak into a llama.cpp output logits row (supports both pure-greedy argmax_publish
// and full-logits fallback chains). When clear_background is true, initializes non-winner entries to -1e9f.
void dsv41_write_output_logits_row(float * row_logits,
                                   int32_t vocab_size,
                                   int32_t best_id,
                                   float   best_val,
                                   bool    clear_background = true);

// Bit-exact NVFP4-g16 (FP8-E4M3 block scale * float scale2) -> MXFP4-g32 (E8M0 block scale + packed E2M1) conversion.
void dsv41_nvfp4_g16_to_mxfp4_g32(const uint8_t * packed_in,
                                  const uint8_t * scale_fp8,
                                  float           scale2,
                                  uint8_t *       packed_out,
                                  uint8_t *       scale_e8m0_out,
                                  int64_t         rows,
                                  int64_t         half_cols,
                                  int64_t         scale_cols);

// Bit-exact BF16 -> MXFP8-g32 (E4M3FN code + E8M0 block-32 scale) & BF16 -> MXFP4-g32 packers.
void dsv41_pack_bf16_to_mxfp8_g32(const uint16_t * src_bf16,
                                  uint8_t *        dst_fp8,
                                  uint8_t *        dst_e8m0,
                                  int64_t          rows,
                                  int64_t          cols);

void dsv41_pack_bf16_to_mxfp4_g32(const uint16_t * src_bf16,
                                  uint8_t *        dst_packed,
                                  uint8_t *        dst_e8m0,
                                  int64_t          rows,
                                  int64_t          cols);

// Checkpoint FP8-E4M3 + F32 block-128x128 scale -> MXFP8-g32 (`native`) or MXFP4-g32 (`mxfp4`).
void dsv41_fp8_block128_to_mxfp8_g32(const uint8_t * src_fp8,
                                     const float *   block_scale,
                                     uint8_t *       dst_fp8,
                                     uint8_t *       dst_e8m0,
                                     int64_t         rows,
                                     int64_t         cols,
                                     int64_t         scale_cols);

void dsv41_fp8_block128_to_mxfp4_g32(const uint8_t * src_fp8,
                                     const float *   block_scale,
                                     uint8_t *       dst_packed,
                                     uint8_t *       dst_e8m0,
                                     int64_t         rows,
                                     int64_t         cols,
                                     int64_t         scale_cols);

// Convert MXFP8 (F8_E4M3 + per-32 E8M0 scales) directly to MXFP4 (packed E2M1 + per-32 E8M0).
void dsv41_mxfp8_g32_to_mxfp4_g32(const uint8_t * src_fp8,
                                  const uint8_t * src_e8m0,
                                  uint8_t *       dst_packed,
                                  uint8_t *       dst_e8m0,
                                  int64_t         rows,
                                  int64_t         cols);

// Dynamic multi-sequence packing into tightest T=8/16/32 buckets with PP2 2-microbatch ping-pong for C=8.
struct dsv41_packed_seq_slice {
    int32_t seq_id        = 0;
    int     slot_id       = 0;  // isolated per-sequence KV slot (0..DSV41_MAX_SLOTS-1)
    int     src_row_start = 0;  // offset into caller's flat ubatch token array
    int     dst_row_start = 0;  // offset inside microbatch's packed bucket [0..bucket_rows)
    int     n_rows        = 0;
};

struct dsv41_packed_microbatch {
    int                                 buf_bank    = 0;     // 0 or 1 (A/B bank for PP2 overlap)
    int                                 bucket_idx  = 0;     // 0=T8, 1=T16, 2=T32, 3=T64, 4=T128
    int                                 bucket_rows = 8;
    int                                 valid_rows  = 0;
    bool                                run_tails   = true;  // false on intermediate prefill chunks (skips LM-Head)
    std::vector<dsv41_packed_seq_slice> slices;
};

struct dsv41_multiseq_pack_plan {
    bool                                 ok         = false;
    bool                                 use_pp2    = false;  // true when split into 2 ping-pong microbatches
    int                                  total_rows = 0;
    std::vector<dsv41_packed_microbatch> microbatches;
};

dsv41_multiseq_pack_plan dsv41_plan_multiseq_batch(const std::vector<dsv41_req_desc> & reqs,
                                                   int                                 max_bucket = 32,
                                                   bool                                allow_pp2  = true);

// Zero-allocation CPU P0 N-gram / Prompt-Lookup speculative draft (matches trailing 4/3/2-grams in <0.02 ms).
class dsv41_ngram_draft {
  public:
    static constexpr size_t kMaxHistory = 4096;
    static constexpr size_t kTableSize  = 8192;  // power of 2

    dsv41_ngram_draft();
    void reset();
    void observe(int32_t token_id);
    void observe_batch(const int32_t * tokens, int n_tokens);
    // Proposes up to `max_draft` tokens into caller-provided `out_draft` with zero heap allocations.
    int  propose(int32_t * out_draft, int max_draft, bool enabled = true) const;
    int  history_len() const { return len_; }

  private:
    static uint32_t hash2(int32_t a, int32_t b);
    static uint32_t hash3(int32_t a, int32_t b, int32_t c);
    static uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d);

    std::array<int32_t, kMaxHistory> hist_{};
    std::array<int32_t, kTableSize>  pos2_{};
    std::array<int32_t, kTableSize>  pos3_{};
    std::array<int32_t, kTableSize>  pos4_{};
    int                              len_ = 0;
};

// In-process multi-rank 5-step DSpark Markov rank-256 draft kernel (AVX2-accelerated when available, N0 exact).
// Computes `block_size` draft tokens starting from `anchor_token` across `comm.world()` vocab shards.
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
                             int32_t *        out_drafts);

}  // namespace axera
