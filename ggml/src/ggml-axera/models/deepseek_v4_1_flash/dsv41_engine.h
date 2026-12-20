// M1.5/R14 DeepSeek-V4.1-Flash per-rank engine binding (AXCL / HOST_SIM, SDK-free & host-testable).
#pragma once

#include "../../core/axcl_runtime.h"
#include "dsv41_plan.h"

#include <array>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace axera {

class dsv41_mp_coordinator;

struct dsv41_engine_config {
    int                                             world            = 1;
    std::string                                     dir;
    std::vector<std::string>                        rank_dirs;
    std::map<std::string, std::string>              role_files;       // shared role -> axmodel filename
    std::vector<std::map<std::string, std::string>> rank_role_files;  // optional [rank][role] -> axmodel filename
    bool                                            prefer_axcl      = true;
    bool                                            async_stream     = true;   // unified single-stream async (0 mid-step host sync)
    bool                                            double_buf       = false;  // A/B device buffer slots for step N/N+1 overlap
    bool                                            enable_tribucket = true;   // Strict-AOT T=8/16/32 tri-bucket routing (GGML_AXERA_DSV41_TRIBUCKET)
    int                                             hidden           = DSV41_HIDDEN;
    int                                             vocab_size       = 129280;
    dsv41_lm_head_fmt                               lm_head_fmt      = dsv41_lm_head_fmt::AUTO;
    dsv41_weight_precision                          precision        = dsv41_weight_precision::NATIVE;
    int                                             global_world     = 0;  // 0 -> same as world; >0 -> total MP world (4)
    int                                             global_rank      = 0;  // 0 -> 1-proc; r -> MP worker global rank
    std::vector<int32_t>                            device_ids;            // optional explicit AXCL device IDs
    bool                                            has_neulink_fused = false;
    std::map<std::string, dsv41_neulink_patch_meta>              role_neulink_meta;
    std::vector<std::map<std::string, dsv41_neulink_patch_meta>> rank_role_neulink_meta;
};

// Populate a dsv41_engine_config directly from a parsed Strict-AOT Tri-Bucket (T=8/16/32) manifest.
dsv41_engine_config dsv41_engine_config_from_aot_manifest(const dsv41_aot_manifest & aot,
                                                          const std::string &        cache_dir,
                                                          int                        world = 4,
                                                          bool                       prefer_axcl = true);

struct dsv41_rank_buffers {
    int       cap_rows = 0;
    mc_buffer residual;      // [rows, 4, hidden] bf16 (mHC stream A)
    mc_buffer residual_alt;  // [rows, 4, hidden] bf16 (mHC stream B ping-pong)
    mc_buffer attn_local;    // [local_rows, hidden] bf16
    mc_buffer attn_full;     // [rows, hidden] bf16 (prev_branch / AR output)
    mc_buffer moe_partial;   // [rows, hidden] bf16 (MoE partial / AR input)
    mc_buffer mhc_pre_a;     // [rows, 4] fp32 (incoming_pre / next_pre ping-pong)
    mc_buffer mhc_pre_b;     // [rows, 4] fp32
    mc_buffer mhc_post_a;    // [rows, 4] fp32 (prev_post / post ping-pong)
    mc_buffer mhc_post_b;    // [rows, 4] fp32
    mc_buffer mhc_comb_a;    // [rows, 4, 4] fp32 (prev_comb / comb ping-pong)
    mc_buffer mhc_comb_b;    // [rows, 4, 4] fp32
    mc_buffer ar_recv;       // [rows, hidden] BF16 (non-aliased AR output / attn prev_branch)
    mc_buffer tmp_x;         // [rows, hidden] BF16 (moe_opt / moe_prefill_opt scratch)
    mc_buffer tmp_q;         // [rows, 32768] BF16 (attention_prefill_opt T>=128 non-SWA DDR scratch)
    struct ratio_meta_bufs {
        mc_buffer positions;       // [rows] i32
        mc_buffer valid_lengths;   // [rows] i32
        mc_buffer slots;           // [kv_cap] i32
        mc_buffer ends;            // [rows] i32
        mc_buffer block_counts;    // [rows] i32
        mc_buffer swa_base;        // [rows] i32 (attention_batched_opt)
        mc_buffer swa_write_dest;  // [rows] i32 (attention_batched_opt)
        mc_buffer main_base;       // [rows] i32 (attention_batched_opt)
        mc_buffer pair_a_idx;      // [rows] i32 (attention_batched_opt)
        mc_buffer pair_b_idx;      // [rows] i32 (attention_batched_opt)
        mc_buffer main_write_dest; // [rows] i32 (attention_batched_opt)
        mc_buffer cos;             // [rows, 32] fp32
        mc_buffer sin;             // [rows, 32] fp32
        mc_buffer ccos;            // [rows, 32] fp32
        mc_buffer csin;            // [rows, 32] fp32
    };
    std::array<ratio_meta_bufs, 3> meta_r{};  // indexed by spec.ratio in {0, 1, 2}
    mc_buffer selected;      // [rows, 512] i32
    mc_buffer blocks;        // [rows, 2048] i32
    mc_buffer valid_mask;    // [rows] u8
    mc_buffer ced_kv;        // [rows, 256] u8
    mc_buffer ced_idx;       // [rows, 64] u8
    mc_buffer dspark_taps;   // [3, rows, 4, hidden] bf16 (layers 37..39 mHC residual taps)
    mc_buffer dspark_seed;   // [rows, hidden] bf16 (out_main_x)
    mc_buffer logits_shard;  // [rows, vocab / world] fp32
    mc_buffer engram_feat;   // [rows, 6144] bf16 (prefetched via dedicated dma_stream)
    mc_buffer lm_max_val;    // [rows, 4] fp32 (on-chip per-core top-1 value: local_max_val)
    mc_buffer lm_argmax;     // [rows, 4] i32  (on-chip per-core top-1 global token id: local_argmax)
    std::array<mc_buffer, 3> verify_carry{};  // [rows, 2, 512] fp32 on shared bank for FULL layers {2,8,14}
    mc_buffer meta_slab;                // packed 256B-aligned per-step metadata slab (shared bank, 1 H2D/step)
    mc_buffer init_branch;              // constant L00 zero branch [rows, hidden] bf16 (uploaded once)
    mc_buffer init_pre;                 // constant L00 identity pre [rows, 4] fp32 (uploaded once)
    mc_buffer init_post;                // constant L00 zero post [rows, 4] fp32 (uploaded once)
    mc_buffer init_comb;                // constant L00 identity comb [rows, 4, 4] fp32 (uploaded once)
    void *    pinned_engram     = nullptr;  // pinned host staging for true async DMA H2D
    size_t    pinned_bytes      = 0;
    void *    pinned_meta       = nullptr;  // pinned host staging for meta_slab H2D
    size_t    pinned_meta_bytes = 0;
    void *    pinned_res4       = nullptr;  // pinned host staging for residual 4-stream H2D
    size_t    pinned_res4_bytes = 0;
};

// Direct-mapped Host RAM hot cache for pre-dequantized BF16 Engram rows (256 BF16 = 512 B/entry).
class dsv41_engram_hot_cache {
  public:
    explicit dsv41_engram_hot_cache(size_t capacity_pow2 = 4096, size_t row_elems = 256);

    const uint16_t * lookup(uint64_t key);
    void             insert(uint64_t key, const uint16_t * row_bf16);

    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    double   hit_rate() const {
        const uint64_t tot = hits_ + misses_;
        return tot ? (double) hits_ / (double) tot : 0.0;
    }

  private:
    size_t                mask_      = 0;
    size_t                row_elems_ = 256;
    std::vector<uint64_t> tags_;
    std::vector<uint8_t>  valid_;
    std::vector<uint16_t> data_;
    uint64_t              hits_   = 0;
    uint64_t              misses_ = 0;
};


// Pre-bound zero-alloc multi-tensor kernel call (mirrors dsv41_cpp_exec.cpp KernelCall).
struct dsv41_kernel_call {
    const mc_kernel_handle *  handle = nullptr;
    uint32_t                  group  = 0;
    std::vector<mc_io_tensor> inputs;
    std::vector<mc_io_tensor> outputs;
};

// Bind named device tensors to a kernel handle's exact IO order (validates byte sizes on AXCL;
// supports positional fallback in HOST_SIM when input_names/output_names are empty).
bool dsv41_bind_named_io(const mc_kernel_handle &                   k,
                         const std::map<std::string, mc_io_tensor> & in_by_name,
                         const std::map<std::string, mc_io_tensor> & out_by_name,
                         dsv41_kernel_call &                         out,
                         uint32_t                                    group = 0);

// Per-layer pre-bound execution slot (Attention + optional DSpark D2D tap + MoE + AllReduce).
struct dsv41_layer_slot {
    bool              has_pre    = false;
    dsv41_kernel_call pre;
    dsv41_kernel_call fused_layer;
    dsv41_kernel_call attn;
    dsv41_kernel_call neulink_attn_ar;
    void *            attn_ar_send  = nullptr;
    void *            attn_ar_recv  = nullptr;
    size_t            attn_ar_count = 0;
    dsv41_kernel_call moe;
    dsv41_kernel_call neulink_moe_ar;
    void *            ar_send       = nullptr;
    void *            ar_recv       = nullptr;
    size_t            ar_count      = 0;
    void *            tap_src    = nullptr;
    void *            tap_dst    = nullptr;
    size_t            tap_bytes  = 0;
};

// Complete 40-layer + tails (fused LM-Head + DSpark main_proj) pre-bound plan for one bucket (T=8/16/32).
struct dsv41_bucket_exec_plan {
    int                            bucket_rows     = 8;
    bool                           uses_carry_pool = false;
    bool                           ready           = false;
    std::vector<dsv41_layer_slot>  layers;  // 40 layers
    std::vector<dsv41_kernel_call> tails;   // Tail 0: lm_head_fused, Tail 1: dspark_main_proj
};

// Shared persistent KV cache pool allocated ONCE per rank and shared 100% across T=8/16/32 buckets.
// Main KV & index buffers are allocated ONLY for the 4 source layers {2, 8, 14, 20}; all reuse/reindex
// layers alias zero-copy pointers to their kv_source layer (matching dsv41_4chip_engine.py).
// Per-rank external weight CMM store bound into .axmodel inputs via dsv41_bind_named_io().
constexpr int     DSV41_SHARED_BANK            = DSV41_MAX_SLOTS;  // non-aliasing shared batched MoE/C2C/LM-Head bank
constexpr int     DSV41_DSPARK_MTP_STAGES      = 3;
constexpr int     DSV41_DSPARK_MTP_ROWS        = 8;
constexpr int     DSV41_DSPARK_MTP_BATCH_SEQS  = 4;
constexpr int     DSV41_DSPARK_MTP_BATCH_ROWS  = 32;  // 4 seqs x 8 rows
constexpr int     DSV41_DSPARK_MTP_BATCH8_SEQS = 8;
constexpr int     DSV41_DSPARK_MTP_BATCH8_ROWS = 64;  // 8 seqs x 8 rows
constexpr int     DSV41_DSPARK_WIN_SIZE        = 128;
constexpr int     DSV41_FULL_LAYERS[3]         = { 2, 8, 14 };
constexpr size_t  DSV41_CARRY_ROW_BYTES        = 2u * 512u * sizeof(float);  // 4096 B per carry row
constexpr int     DSV41_SLOT_CARRY_CAP         = 8;  // per-slot staging rows (8 * 4 KB = 32 KB)

// Descriptor for one sequence in Layer-by-Layer Isolated-Attn + Batched-MoE multi-concurrency execution.
struct dsv41_iso_seq_item {
    int slot_id         = 0;
    int attn_bucket_idx = 0;  // 0=T8, 1=T16, 2=T32
    int attn_rows       = 8;
    int active_rows     = 1;  // replay_tokens + valid_tokens
    int dst_row_off     = 0;  // contiguous row start inside shared T_moe
};

struct dsv41_rank_weights {
    std::array<std::map<std::string, mc_buffer>, DSV41_LAYERS> attn;
    std::array<std::map<std::string, mc_buffer>, DSV41_LAYERS> attn_tp4;
    std::array<std::map<std::string, mc_buffer>, DSV41_LAYERS> moe;
    std::map<std::string, mc_buffer>                           lm_head;
    std::map<std::string, mc_buffer>                           dspark_proj;
    std::array<std::map<std::string, mc_buffer>, 3>            mtp_attn;
    std::array<std::map<std::string, mc_buffer>, 3>            mtp_moe;
    mc_buffer                                                  mtp_norm;
    bool                                                       loaded     = false;
    bool                                                       mtp_loaded = false;

    void free_all(mc_device_runtime & rt) {
        auto free_map = [&](std::map<std::string, mc_buffer> & m) {
            for (auto it = m.rbegin(); it != m.rend(); ++it) {
                rt.free(it->second);
            }
            m.clear();
        };
        rt.free(mtp_norm);
        for (int s = 2; s >= 0; --s) {
            free_map(mtp_moe[(size_t) s]);
            free_map(mtp_attn[(size_t) s]);
        }
        free_map(dspark_proj);
        free_map(lm_head);
        for (int l = DSV41_LAYERS - 1; l >= 0; --l) {
            free_map(moe[l]);
            free_map(attn_tp4[l]);
            free_map(attn[l]);
        }
        loaded     = false;
        mtp_loaded = false;
    }
};

struct dsv41_layer_kv_entry {
    bool      owns_swa  = true;
    mc_buffer swa;
    mc_buffer swa_scale;
    mc_buffer carry;          // non-empty for ratio-2 layers (layers 2..19)
    mc_buffer carry_pool;     // FP32[8, 2, 512] hardware carry pool on kv_all_ for FULL layers {2, 8, 14}
    bool      owns_main = false;
    mc_buffer main;           // owned on source layers {2, 8, 14, 20}; alias ptr on reuse/reindex
    mc_buffer main_scale;
    mc_buffer index;          // owned on {2, 8, 14, 20}; alias ptr on reindex {24, 28, 32, 36}
    mc_buffer index_scale;
};

struct dsv41_persistent_kv_pool {
    int                                              context_len   = 0;
    int                                              max_bucket    = 32;
    int                                              total_slots   = 1;
    bool                                             has_trash_row = false;
    bool                                             allocated     = false;
    std::array<dsv41_layer_kv_entry, DSV41_LAYERS>   layers{};
};

// Zero-mmap positional safetensors index reader (safe for 52 GB+ Engram shards on 30 GiB RAM hosts).
struct dsv41_st_tensor_loc {
    std::string file_path;
    std::string dtype;
    uint64_t    data_offset = 0;  // absolute file offset = 8 + header_len + relative_begin
    uint64_t    nbytes      = 0;
    int         fd          = -1; // cached read-only POSIX fd owned by dsv41_safetensors_index
    std::vector<int64_t> shape;
};

class dsv41_safetensors_index {
  public:
    dsv41_safetensors_index() = default;
    ~dsv41_safetensors_index() { clear(); }
    dsv41_safetensors_index(const dsv41_safetensors_index &)             = delete;
    dsv41_safetensors_index & operator=(const dsv41_safetensors_index &) = delete;

    bool load_dir(const std::string & checkpoint_dir);
    bool load_single_file(const std::string & safetensors_path);
    void clear();

    bool   loaded() const { return !tensors_.empty(); }
    size_t tensor_count() const { return tensors_.size(); }
    const dsv41_st_tensor_loc * find(const std::string & name) const;

    // Positional pread of an entire tensor or byte slice without mmap.
    bool pread_tensor(const std::string & name, void * dst, size_t bytes, uint64_t rel_offset = 0) const;

    // Fetch `n_tokens` BF16 rows of `embed_name` (e.g. "embed.weight") via positional pread.
    bool pread_embedding_rows_bf16(const std::string & embed_name,
                                   const int32_t *     token_ids,
                                   int                 n_tokens,
                                   int                 hidden,
                                   uint16_t *          out_bf16) const;

  private:
    bool parse_safetensors_header(const std::string & file_path);
    std::unordered_map<std::string, dsv41_st_tensor_loc> tensors_;
    std::vector<int>                                     open_fds_;
};

struct dsv41_mp_commit_desc {
    int32_t slot_id          = 0;
    int32_t n_acc            = 0;
    int32_t accept_start_pos = 0;
};

struct dsv41_mp_seed_stage_desc {
    int32_t slot_id     = 0;
    int32_t src_row_off = 0;
    int32_t n_rows      = 0;
};

class dsv41_rank_engine {
  public:
    dsv41_rank_engine();
    ~dsv41_rank_engine();

    dsv41_rank_engine(const dsv41_rank_engine &)             = delete;
    dsv41_rank_engine & operator=(const dsv41_rank_engine &) = delete;

    bool init(const dsv41_engine_config & cfg);
    bool init_runtime_only(const dsv41_engine_config & cfg);
    bool init_mp(const dsv41_engine_config & cfg, const std::string & aot_path, const std::string & ckpt_dir);
    bool init_mp_ccl(uint8_t root_buf[4096], const std::function<void()> & barrier);
    bool init_mp_shmem(uint8_t uid_buf[128], const std::string & shm_ar_name, const std::function<void()> & barrier);
    bool load_all_kernels();
    void release();
    bool mp_active() const;
    bool neulink_fused_active() const;
    bool has_bucket_attn(int bucket_idx) const;
    int  shard_world() const { return cfg_.global_world > 0 ? cfg_.global_world : cfg_.world; }
    int  shard_rank(int local_r) const { return cfg_.global_rank + local_r; }
    bool is_mp_worker() const { return cfg_.global_world > 1 && cfg_.world == 1; }

    void ensure_buffers(int rows);

    // Toggle active A/B device buffer bank for step N / N+1 overlap (no-op when double_buf == false).
    int  active_buffer_slot() const { return active_slot_; }
    void swap_step_buffers() {
        if (cfg_.double_buf) active_slot_ ^= 1;
    }

    // Upload initial BF16 embeddings `[rows, hidden]` replicated across all 4 mHC streams `[rows, 4, hidden]`.
    bool upload_input_bf16(const uint16_t * x_bf16, int rows);
    bool upload_input_bf16_bank(int buf_bank, const uint16_t * x_bf16, int rows);

    // Prepare per-step L00 mHC identity state, valid_mask, and exact RoPE + KV step_metadata across all ranks.
    bool prepare_step_state(int start_pos, int bucket_rows, int valid_tokens, int context_len, int buf_bank = 0);

    // Download stream 0 of rank 0's residual buffer `[rows, hidden]` BF16.
    bool download_output_bf16(uint16_t * out_bf16, int rows);

    // Build dsv41_step_ops bound to pre-resolved per-rank kernel handles and device buffers.
    dsv41_step_ops make_step_ops(bool is_prefill, int rows, bool in_graph_comm);

    // Build DP4-Attention + Merged EP4-MoE step ops for 4/8-concurrency serving.
    dsv41_step_ops make_dp4_step_ops(const dsv41_batch_plan & bp, bool in_graph_comm);

    // Build real-silicon optimal TP4-Attention + AllReduce + EP4-MoE step ops (zero-alloc O(1) dispatch + Event DMA).
    dsv41_step_ops make_tp4_step_ops(bool is_prefill, int rows, bool in_graph_comm);

    // Build Decode replicated full-T Attention (0 Attention AllGather) + EP4-MoE step ops.
    dsv41_step_ops make_replicated_decode_ops(int rows, bool in_graph_comm);

    // Overlap Host Engram features upload on dedicated DMA stream (`L0 -> L1`, `L13 -> L14`) + record device event.
    bool prefetch_engram_async(int rank, const uint16_t * feat_bf16, int rows);

    // Run fused or split finish_res + lm_head on `rank` and return local shard top-1 for `row`.
    vocab_shard_top1 run_lm_head_top1(int rank, int rows, int row);

    // Run dspark.seed / dspark_main_proj on `rank` consuming layers 37..39 taps.
    bool run_dspark_seed(int rank, int rows = DSV41_DSPARK_BLOCK_SIZE);

    // Strict-AOT Tri-Bucket (T=8/16/32) O(1) resolution queries.
    bool                     tribucket_active(int rank) const;
    const mc_kernel_handle * resolve_bucket_attn(int rank, int rows, int layer) const;
    const mc_kernel_handle * resolve_bucket_attn_batched(int rank, int rows, int layer) const;
    const mc_kernel_handle * resolve_bucket_attn_batched_carry(int rank, int rows) const;
    const mc_kernel_handle * resolve_bucket_layer_fused(int rank, int rows, int layer) const;
    const mc_kernel_handle * resolve_bucket_layer_fused_carry(int rank, int rows) const;
    const mc_kernel_handle * resolve_bucket_moe(int rank, int rows) const;
    const mc_kernel_handle * resolve_bucket_lm_head(int rank, int rows) const;
    const mc_kernel_handle * resolve_bucket_dspark_main_proj(int rank, int rows) const;
    const mc_kernel_handle * resolve_neulink_add(int rank, int rows, bool is_odd) const;
    const mc_kernel_handle * resolve_dspark_mtp_attn(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_moe(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_head(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_layer_fused_t5(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_head_t5(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_batched_layer_fused_t20(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_head_t20(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_batched8_layer_fused_t40(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_head_t40(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_attn_batched(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_moe_t32(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_head_t32(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_attn_batched8(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_moe_t64(int rank) const;
    const mc_kernel_handle * resolve_dspark_mtp_head_t64(int rank) const;

    // Load per-rank external weights (40L Attn + EP4 MoE + MXFP8/BF16 LM-Head + DSpark proj) into CMM via pread.
    // Skips real safetensors load in HOST_SIM unless `force_in_sim == true`.
    bool load_checkpoint_weights(const dsv41_safetensors_index & idx, bool force_in_sim = false);
    bool has_loaded_weights(int rank = 0) const {
        return rank >= 0 && rank < (int) weights_.size() && weights_[(size_t) rank].loaded;
    }
    const dsv41_rank_weights & rank_weights(int rank) const { return weights_[(size_t) rank]; }
    bool                       using_mxfp8_lm_head(int rank = 0) const;

    // Allocate isolated per-sequence persistent KV pools (max_slots up to 8, shared across T=8/16/32).
    bool init_persistent_kv_pool(int context_len, int max_bucket = 32, int max_slots = 1);
    int  kv_pool_slots() const;
    const dsv41_persistent_kv_pool & kv_pool(int rank, int slot_id = 0) const {
        const auto & v = kv_pools_[(size_t) rank];
        return v[(size_t) std::clamp(slot_id, 0, (int) v.size() - 1)];
    }
    const dsv41_persistent_kv_pool & kv_pool_all(int rank) const {
        return kv_all_[(size_t) rank];
    }

    // Build pre-bound zero-alloc 40-layer + tails execution plan for bucket `bucket_idx` (0=T8, 1=T16, 2=T32).
    bool build_bucket_exec_plan(int bucket_idx, bool enable_dspark = true, int slot_id = 0);
    const dsv41_bucket_exec_plan & bucket_plan(int rank, int bucket_idx, int slot_id = 0) const {
        const int sl = std::clamp(slot_id, 0, DSV41_SHARED_BANK);
        return slot_bucket_plans_[(size_t) sl][(size_t) rank][(size_t) bucket_idx];
    }

    // Query whether bucket `bucket_idx` (0=T8..4=T128) is loaded, max available bucket rows (32/64/128),
    // and max bucket rows that also have an LM-Head tail kernel loaded (e.g. 32 when T=64 is prefill-only).
    bool bucket_loaded(int rank, int bucket_idx) const;
    int  max_loaded_bucket_rows(int rank = 0) const;
    int  max_tail_bucket_rows(int rank = 0) const;

    // Per-slot isolated input/metadata upload, execution & LM-Head top-1 readback (slots 0..7 + shared bank 8).
    bool             upload_input_bf16_slot(int slot_id, const uint16_t * h_bf16, int rows,
                                            multichip_scheduler * sched = nullptr);
    bool             prepare_step_state_slot(int slot_id, int start_pos, int bucket_rows, int valid_tokens, int context_len,
                                             multichip_scheduler * sched = nullptr);
    vocab_shard_top1 read_lm_head_top1(int rank, int rows, int row);
    vocab_shard_top1 read_lm_head_top1_bank(int rank, int bank, int rows, int row);
    bool             read_lm_head_top1_all_rows(int bank, int rows, multichip_scheduler & sched,
                                                std::vector<vocab_shard_top1> & out_top1);

    // Execute all 40 layers + AllReduce across all ranks for `bucket_idx` on isolated `slot_id`.
    // When `run_tails == false` (intermediate prefill chunks), skips DSpark taps, LM-Head, and main_proj!
    bool run_bucket_40l_all_ranks(int                   bucket_idx,
                                  comm_group &          comm,
                                  multichip_scheduler & sched,
                                  bool                  in_graph_comm = false,
                                  bool                  run_tails     = true);
    bool run_bucket_40l_all_ranks_slot(int                   slot_id,
                                       int                   bucket_idx,
                                       comm_group &          comm,
                                       multichip_scheduler & sched,
                                       bool                  in_graph_comm = false,
                                       bool                  run_tails     = true);

    // P0 zero-corruption multi-concurrency (C=2..8): Layer-by-Layer Isolated-Attn (per-slot KV pool) +
    // Shared Batched-MoE + Shared In-Place C2C AllReduce + Shared LM-Head on dedicated bank DSV41_SHARED_BANK.
    bool run_isolated_attn_batched_moe_40l(const std::vector<dsv41_iso_seq_item> & items,
                                           int                                     moe_bucket_idx,
                                           comm_group &                            comm,
                                           multichip_scheduler &                   sched,
                                           bool                                    in_graph_comm = false,
                                           bool                                    run_tails     = true);

    // Extreme Multi-Concurrency: True Batched Attention (`attention_batched_opt` + `attention_batched_opt_carry`,
    // T=8/16/32/64, MAX_SEQS=8) sharing 100% of Attention weight reads once across all C=1..8 sequences.
    bool batched_attn_ready(int bucket_idx) const;
    bool batched_attn_carry_ready(int bucket_idx) const;
    int  max_batched_bucket_rows(bool need_tails = true, bool require_carry = false) const;
    bool build_batched_exec_plan(int bucket_idx, bool enable_dspark = true, bool use_carry_pool = false);
    bool prepare_batched_step_state(const std::vector<dsv41_batched_seq_item> & items,
                                    int                                         bucket_rows,
                                    int                                         context_len,
                                    multichip_scheduler *                       sched          = nullptr,
                                    bool                                        use_carry_pool = false);
    bool run_batched_40l_all_ranks(const std::vector<dsv41_batched_seq_item> & items,
                                   int                                         bucket_idx,
                                   comm_group &                                comm,
                                   multichip_scheduler &                       sched,
                                   bool                                        in_graph_comm  = false,
                                   bool                                        run_tails      = true,
                                   bool                                        use_carry_pool = false);
    void reset_slot_carry(int slot_id);
    bool commit_carry_for_slot(int slot_id, int next_pos, multichip_scheduler * sched = nullptr);
    bool stage_verify_carry_for_items(const std::vector<dsv41_batched_seq_item> & items, multichip_scheduler & sched);

    // P1 DSpark 3-Layer MTP + AVX2 Markov speculative drafter (in-process, per-slot 128-token SWA window KV).
    bool dspark_mtp_ready() const;
    bool dspark_mtp_batched_ready() const;
    bool dspark_mtp_batched8_ready() const;
    void reset_dspark_window_kv(int slot_id, int pos_from = 0);
    int  dspark_window_valid_count(int slot_id) const;
    bool snapshot_dspark_main_x(int src_bank, int rows, std::vector<uint16_t> & out_bf16);
    bool commit_dspark_main_x_host(int slot_id, const uint16_t * main_x_bf16, int n_acc, int accept_start_pos,
                                   multichip_scheduler * sched = nullptr);
    bool commit_dspark_main_x(int slot_id, int src_bank, int row_start, int n_acc, int accept_start_pos,
                              multichip_scheduler * sched = nullptr);
    int  propose_dspark_draft(int                             slot_id,
                              const dsv41_safetensors_index & idx,
                              int32_t                         anchor_token,
                              int32_t                         anchor_pos,
                              int                             n_max,
                              comm_group &                    comm,
                              multichip_scheduler &           sched,
                              int32_t *                       out_drafts);
    bool propose_dspark_draft_batch(int                             n_batch,
                                    const int *                     slot_ids,
                                    const dsv41_safetensors_index & idx,
                                    const int32_t *                 anchor_tokens,
                                    const int32_t *                 anchor_pos,
                                    const int *                     n_max_per_seq,
                                    comm_group &                    comm,
                                    multichip_scheduler &           sched,
                                    int32_t * const *               out_drafts,
                                    int32_t *                       out_n_drafts);
    int  propose_dspark_draft_mp_worker(int                             slot_id,
                                        const dsv41_safetensors_index & idx,
                                        int32_t                         anchor_token,
                                        int32_t                         anchor_pos,
                                        int                             n_max,
                                        comm_group &                    comm,
                                        multichip_scheduler &           sched,
                                        float *                         shm_lb_row,
                                        vocab_shard_top1 *              shm_best_row,
                                        const std::function<void()> &   barrier,
                                        int32_t *                       out_drafts);
    bool run_batched_mega_mp(int                                           bank,
                             const uint16_t *                              emb_bf16,
                             int                                           bucket_rows,
                             const std::vector<dsv41_batched_seq_item> &   items,
                             int                                           bucket_idx,
                             int                                           context_len,
                             bool                                          in_graph_comm,
                             bool                                          run_tails,
                             bool                                          use_carry_pool,
                             bool                                          want_top1,
                             const std::vector<dsv41_mp_seed_stage_desc> & seed_stages,
                             std::vector<vocab_shard_top1> &               out_top1);
    bool commit_and_propose_dspark_mp(const std::vector<dsv41_mp_commit_desc> & commits,
                                      int                                       n_propose,
                                      const int *                               slot_ids,
                                      const int32_t *                           anchor_tokens,
                                      const int32_t *                           anchor_pos,
                                      const int *                               n_max_per_seq,
                                      int32_t * const *                         out_drafts,
                                      int32_t *                                 out_n_drafts);
    bool commit_dspark_main_x_host_mp_worker(int                           slot_id,
                                             const uint16_t *              main_x_bf16,
                                             int                           n_acc,
                                             int                           accept_start_pos,
                                             float *                       shm_commit_kv,
                                             const std::function<void()> & barrier);
    bool commit_dspark_main_x_batch_mp_worker(int                          n_commits,
                                              const dsv41_mp_commit_desc * commits,
                                              const uint16_t               staged_seed[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS][DSV41_HIDDEN],
                                              float *                      shm_commit_kv,
                                              const std::function<void()> & barrier);
    bool commit_dspark_main_x_mp_worker(int                           slot_id,
                                        int                           src_bank,
                                        int                           row_start,
                                        int                           n_acc,
                                        int                           accept_start_pos,
                                        float *                       shm_commit_kv,
                                        const std::function<void()> & barrier);
    bool propose_dspark_draft_batch_mp_worker(int                             n_batch,
                                              const int *                     slot_ids,
                                              const dsv41_safetensors_index & idx,
                                              const int32_t *                 anchor_tokens,
                                              const int32_t *                 anchor_pos,
                                              const int *                     n_max_per_seq,
                                              comm_group &                    comm,
                                              multichip_scheduler &           sched,
                                              float                           shm_lb[DSV41_MAX_SLOTS][4],
                                              vocab_shard_top1                shm_best[DSV41_MAX_SLOTS][4],
                                              const std::function<void()> &   barrier,
                                              int32_t                         out_drafts[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS],
                                              int32_t *                       out_n_drafts);

    // Execute a packed multi-sequence batch (C=1..8 sharing one 40L weight read, or PP2 ping-pong for C=8).
    bool run_multiseq_packed_40l_all_ranks(const dsv41_multiseq_pack_plan & pack,
                                           comm_group &                     comm,
                                           multichip_scheduler &            sched,
                                           bool                             in_graph_comm = false);

    mc_device_runtime &       runtime() { return rt_; }
    const mc_device_runtime & runtime() const { return rt_; }
    // Macro-Prefill T=2048 (8x256 Attention + 1x2048 MoE + 1x C2C AllReduce; zero regression on T<=256).
    bool macro_prefill_2048_ready() const;
    bool run_macro_prefill_2048_all_ranks_slot(int                   slot_id,
                                               int                   start_pos,
                                               const uint16_t *      emb_2048_bf16,
                                               int                   context_len,
                                               comm_group &          comm,
                                               multichip_scheduler & sched,
                                               bool                  in_graph_comm = false);

    bool                      attn_tp4() const { return attn_tp4_; }
    bool                      has_kernel(int rank, const std::string & role) const;
    int                       loaded_kernel_count(int rank) const;

  private:
    struct resolved_rank_kernels {
        std::array<const mc_kernel_handle *, DSV41_LAYERS> attn_ver_tp4{};
        std::array<const mc_kernel_handle *, DSV41_LAYERS> attn_pre_tp4{};
        std::array<const mc_kernel_handle *, DSV41_LAYERS> attn_ver_dp4{};
        std::array<const mc_kernel_handle *, DSV41_LAYERS> attn_pre_dp4{};
        // Strict-AOT Tri-Bucket (T=8/16/32) O(1) flat tables.
        std::array<std::array<const mc_kernel_handle *, DSV41_LAYERS>, DSV41_NUM_BUCKETS> attn_bucket{};
        std::array<std::array<const mc_kernel_handle *, DSV41_LAYERS>, DSV41_NUM_BUCKETS> attn_batched_bucket{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           attn_batched_carry_full{};
        std::array<std::array<const mc_kernel_handle *, DSV41_LAYERS>, DSV41_NUM_BUCKETS> layer_fused_bucket{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           layer_fused_carry_full{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           moe_bucket{};
        const mc_kernel_handle *                                                          moe_macro_2048 = nullptr;
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           lm_head_bucket{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           lm_head_bucket_mxfp8{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           dspark_main_proj{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           neulink_add_even_bucket{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           neulink_add_odd_bucket{};
        const mc_kernel_handle *                                                          neulink_add_even_2048 = nullptr;
        const mc_kernel_handle *                                                          neulink_add_odd_2048  = nullptr;
        bool                                                                              has_tribucket = false;
        const mc_kernel_handle * dspark_mtp_attn            = nullptr;
        const mc_kernel_handle * dspark_mtp_moe             = nullptr;
        const mc_kernel_handle * dspark_mtp_head_fused      = nullptr;
        const mc_kernel_handle * dspark_mtp_head_mxfp8      = nullptr;
        const mc_kernel_handle * dspark_mtp_layer_fused_t5  = nullptr;
        const mc_kernel_handle * dspark_mtp_head_fused_t5   = nullptr;
        const mc_kernel_handle * dspark_mtp_head_mxfp8_t5   = nullptr;
        const mc_kernel_handle * dspark_mtp_batched_fused_t20  = nullptr;
        const mc_kernel_handle * dspark_mtp_head_fused_t20     = nullptr;
        const mc_kernel_handle * dspark_mtp_head_mxfp8_t20     = nullptr;
        const mc_kernel_handle * dspark_mtp_batched8_fused_t40 = nullptr;
        const mc_kernel_handle * dspark_mtp_head_fused_t40     = nullptr;
        const mc_kernel_handle * dspark_mtp_head_mxfp8_t40     = nullptr;
        const mc_kernel_handle * dspark_mtp_attn_batched    = nullptr;
        const mc_kernel_handle * dspark_mtp_moe_t32         = nullptr;
        const mc_kernel_handle * dspark_mtp_head_fused_t32  = nullptr;
        const mc_kernel_handle * dspark_mtp_head_mxfp8_t32  = nullptr;
        const mc_kernel_handle * dspark_mtp_attn_batched8   = nullptr;
        const mc_kernel_handle * dspark_mtp_moe_t64         = nullptr;
        const mc_kernel_handle * dspark_mtp_head_fused_t64  = nullptr;
        const mc_kernel_handle * dspark_mtp_head_mxfp8_t64  = nullptr;
        const mc_kernel_handle * dspark_draft          = nullptr;
        const mc_kernel_handle * engram_fused          = nullptr;
        const mc_kernel_handle * lm_head_fused         = nullptr;
        const mc_kernel_handle * finish_res            = nullptr;
        const mc_kernel_handle * lm_head               = nullptr;
        const mc_kernel_handle * ced_project           = nullptr;
        const mc_kernel_handle * dspark_seed           = nullptr;
    };

    const mc_kernel_handle * find_kernel(int rank, const std::string & role) const;
    bool                     bind_neulink_add_call(int                      rank,
                                                   const mc_kernel_handle * k,
                                                   void *                   sym_ptr,
                                                   size_t                   full_bytes,
                                                   dsv41_kernel_call &      out_call);
    void                     rebuild_dispatch_table();
    std::vector<const mc_kernel_handle *> resolve_moe_kernels(int rows, bool is_prefill) const;
    decltype(dsv41_step_ops::moe)   make_moe_op(int slot, int rows, size_t full_bytes, bool is_prefill,
                                         bool in_graph_comm, bool with_valid_mask, bool tap_dspark);
    dsv41_rank_buffers &     buf(int rank) { return bufs_[active_slot_][rank]; }
    const dsv41_rank_buffers & buf(int rank) const { return bufs_[active_slot_][rank]; }

    dsv41_engine_config                                  cfg_;
    mc_device_runtime                                    rt_;
    std::vector<std::map<std::string, mc_kernel_handle>> kernels_;   // [rank][role]
    std::vector<resolved_rank_kernels>                   resolved_;  // [rank] O(1) flat dispatch table
    struct dsv41_mtp_rank_buffers {
        bool      allocated = false;
        mc_buffer residual;
        mc_buffer residual_alt;
        mc_buffer attn_full;
        mc_buffer moe_partial;
        mc_buffer ar_recv;
        mc_buffer mhc_pre_a;
        mc_buffer mhc_pre_b;
        mc_buffer mhc_post_a;
        mc_buffer mhc_post_b;
        mc_buffer mhc_comb_a;
        mc_buffer mhc_comb_b;
        mc_buffer valid_mask;
        mc_buffer init_branch;
        mc_buffer init_pre;
        mc_buffer init_post;
        mc_buffer init_comb;
        mc_buffer cos;
        mc_buffer sin;
        std::array<mc_buffer, DSV41_DSPARK_MTP_STAGES> window_kv;
        std::array<mc_buffer, DSV41_DSPARK_MTP_STAGES> window_valid;
        mc_buffer input_slab;            // packed 256B-aligned dynamic MTP inputs (1 H2D/step)
        void *    pinned_input       = nullptr;
        size_t    pinned_input_bytes = 0;
        mc_buffer logits_out;
    };
    struct dsv41_mtp_exec_plan {
        bool                          ready            = false;
        int                           mtp_rows         = DSV41_DSPARK_MTP_ROWS;
        bool                          uses_fused_layer = false;
        std::vector<dsv41_layer_slot> stages;  // 3 MTP stages
        dsv41_kernel_call             head;
    };
    struct dsv41_iso_lane_plan {
        bool                                           ready = false;
        std::array<dsv41_kernel_call, DSV41_LAYERS>    attn{};
    };
    struct dsv41_mtp_host_aux {
        std::array<std::vector<float>, DSV41_DSPARK_MTP_STAGES> stage_wkv_f32;
        std::array<std::vector<float>, DSV41_DSPARK_MTP_STAGES> stage_kvn_f32;
        std::vector<float>                                      markov_embed_f32;
        std::vector<std::vector<float>>                         markov_head_shard_f32;
        std::vector<std::vector<float>>                         markov_head_row_norm_f32;
        std::vector<float>                                      conf_proj_f32;
        int                                                     markov_rank = 0;
        int                                                     vocab_size  = 0;
        int                                                     vocab_shard = 0;
        bool                                                    loaded      = false;
    };

    void ensure_buffers_for_bank(int bank, int rows);
    void ensure_rope_tables(int need_pos);
    bool build_iso_lane_attn_plan(int slot_id, int bucket_idx, int lane);
    bool build_mtp_exec_plan();
    bool build_mtp_batched_exec_plan();
    bool build_mtp_batched8_exec_plan();
    bool build_mtp_batched_plan_impl(int                                     max_seqs,
                                     std::vector<dsv41_mtp_rank_buffers> &   bufs_vec,
                                     std::vector<dsv41_mtp_exec_plan> &      plans_vec,
                                     std::vector<std::vector<uint16_t>> &    logits_host_vec);
    bool propose_dspark_draft_batch_impl(int                                   max_seqs,
                                         int                                   n_batch,
                                         const int *                           slot_ids,
                                         const dsv41_safetensors_index &       idx,
                                         const int32_t *                       anchor_tokens,
                                         const int32_t *                       anchor_pos,
                                         const int *                           n_max_per_seq,
                                         comm_group &                          comm,
                                         multichip_scheduler &                 sched,
                                         int32_t * const *                     out_drafts,
                                         int32_t *                             out_n_drafts,
                                         std::vector<dsv41_mtp_rank_buffers> & bufs_vec,
                                         std::vector<dsv41_mtp_exec_plan> &    plans_vec,
                                         std::vector<std::vector<uint16_t>> &  logits_host_vec);

    struct dsv41_slot_carry_state {
        int  base_pos      = -1;
        int  n_rows        = 0;
        int  committed_pos = -1;
        bool valid         = false;
    };

    std::array<std::vector<dsv41_rank_buffers>, DSV41_SHARED_BANK + 1> bufs_;  // [0..7]=slots, [8]=shared MoE/LMH
    std::vector<dsv41_persistent_kv_pool>                              kv_all_;    // [rank] contiguous 8-slot+1-trash
    std::vector<std::vector<dsv41_persistent_kv_pool>>                 kv_pools_;  // [rank][slot_id] non-owning views
    std::vector<std::array<std::array<mc_buffer, 3>, DSV41_MAX_SLOTS>> slot_verify_carry_;  // [rank][slot][0..2]
    std::array<dsv41_slot_carry_state, DSV41_MAX_SLOTS>                slot_carry_state_{};
    std::vector<dsv41_rank_weights>                                    weights_;   // [rank] external weights in CMM
    std::array<std::vector<std::array<dsv41_bucket_exec_plan, DSV41_NUM_BUCKETS>>, DSV41_SHARED_BANK + 1> slot_bucket_plans_;
    std::vector<std::array<dsv41_bucket_exec_plan, DSV41_NUM_BUCKETS>> batched_plans_;  // [rank][bucket_idx]
    // Zero-copy stride-8 lane-bound isolated attention plans: [slot_id][lane 0..3][rank][bucket_idx].
    std::array<std::array<std::vector<std::array<dsv41_iso_lane_plan, DSV41_NUM_BUCKETS>>, 4>, DSV41_MAX_SLOTS> iso_lane_attn_plans_;
    std::vector<dsv41_mtp_rank_buffers>                                mtp_bufs_;
    std::vector<dsv41_mtp_exec_plan>                                   mtp_plans_;
    std::vector<dsv41_mtp_rank_buffers>                                mtp_bat_bufs_;
    std::vector<dsv41_mtp_exec_plan>                                   mtp_bat_plans_;
    std::vector<dsv41_mtp_rank_buffers>                                mtp_bat8_bufs_;
    std::vector<dsv41_mtp_exec_plan>                                   mtp_bat8_plans_;
    dsv41_mtp_host_aux                                                 mtp_aux_;
    std::array<std::array<std::vector<uint16_t>, DSV41_DSPARK_MTP_STAGES>, DSV41_MAX_SLOTS> mtp_win_kv_host_;
    std::array<std::array<std::vector<uint8_t>,  DSV41_DSPARK_MTP_STAGES>, DSV41_MAX_SLOTS> mtp_win_val_host_;
    std::array<std::array<int32_t, DSV41_DSPARK_WIN_SIZE>, DSV41_MAX_SLOTS>                 mtp_win_pos_host_{};
    std::vector<uint16_t>                                              mtp_commit_bf16_;
    std::vector<uint16_t>                                              mtp_noise_emb_bf16_;
    std::vector<uint16_t>                                              mtp_res4_scratch_;
    std::vector<uint16_t>                                              mtp_l00_branch_scratch_;
    std::vector<float>                                                 mtp_l00_post_scratch_;
    std::vector<float>                                                 mtp_l00_pre_scratch_;
    std::vector<float>                                                 mtp_l00_comb_scratch_;
    std::vector<uint8_t>                                               mtp_vmask_scratch_;
    std::vector<float>                                                 mtp_hcos_scratch_;
    std::vector<float>                                                 mtp_hsin_scratch_;
    std::array<std::vector<uint16_t>, DSV41_DSPARK_MTP_STAGES>         mtp_win_kv_pack_scratch_;
    std::array<std::vector<uint8_t>,  DSV41_DSPARK_MTP_STAGES>         mtp_win_val_pack_scratch_;
    std::vector<float>                                                 mtp_commit_f32_;
    std::vector<float>                                                 mtp_commit_raw_kv_;
    std::vector<std::vector<uint16_t>>                                 mtp_logits_host_;
    std::vector<std::vector<uint16_t>>                                 mtp_bat_logits_host_;
    std::vector<std::vector<uint16_t>>                                 mtp_bat8_logits_host_;
    struct macro_2048_rank_buffers {
        bool      allocated = false;
        void *    ar_pinned = nullptr;
        size_t    ar_pinned_bytes = 0;
        mc_buffer residual;       // [2048, 4, hidden] bf16
        mc_buffer residual_alt;   // [2048, 4, hidden] bf16
        mc_buffer attn_full;      // [2048, hidden] bf16
        mc_buffer moe_partial;    // [2048, hidden] bf16
        mc_buffer ar_recv;        // [2048, hidden] bf16
        mc_buffer tmp_x;          // [2048, hidden] bf16
        mc_buffer tmp_q;          // [256, 32768] bf16 (shared across 8x256 chunks)
        mc_buffer mhc_pre_a;      // [2048, 4] fp32
        mc_buffer mhc_pre_b;      // [2048, 4] fp32
        mc_buffer mhc_post_a;     // [2048, 4] fp32
        mc_buffer mhc_post_b;     // [2048, 4] fp32
        mc_buffer mhc_comb_a;     // [2048, 4, 4] fp32
        mc_buffer mhc_comb_b;     // [2048, 4, 4] fp32
        mc_buffer valid_mask;     // [2048] u8 (all 1s)
        mc_buffer selected;       // [2048, 512] i32 (8 chunks x 256)
        mc_buffer blocks;         // [2048, 2048] i32 (8 chunks x 256)
        std::array<mc_buffer, 3> verify_carry{}; // [256, 2, 512] fp32 for L02/L08/L14
        std::array<std::array<dsv41_rank_buffers::ratio_meta_bufs, 3>, 8> meta_chunks{};
    };
    struct macro_2048_layer_exec {
        std::array<dsv41_kernel_call, 8> attn_chunks{};
        dsv41_kernel_call                neulink_attn_ar{};
        void *                           attn_ar_send  = nullptr;
        void *                           attn_ar_recv  = nullptr;
        size_t                           attn_ar_count = 0;
        dsv41_kernel_call                moe{};
        dsv41_kernel_call                neulink_moe_ar{};
        void *                           ar_send       = nullptr;
        void *                           ar_recv       = nullptr;
        size_t                           ar_count      = 0;
    };
    struct macro_2048_rank_plan {
        bool                                            ready = false;
        std::array<macro_2048_layer_exec, DSV41_LAYERS> layers{};
    };
    bool ensure_macro_2048_resources();
    bool build_macro_2048_exec_plan();
    std::vector<macro_2048_rank_buffers>                            macro_2048_bufs_;
    std::vector<macro_2048_rank_plan>                               macro_2048_plans_;

    uint16_t * ensure_ar_host_ptr(int rank, size_t elems);
    uint16_t * ar_host_ptr(int rank);
    std::unique_ptr<dsv41_mp_coordinator>                mp_;
    std::vector<std::vector<uint16_t>>                   ar_host_buf_;         // [rank] fallback AR staging
    std::vector<void *>                                  ar_host_pinned_;      // [rank] DMA-pinned host AR staging
    std::vector<size_t>                                  ar_host_pinned_bytes_;
    std::vector<mc_buffer>                               neulink_dummy_io_;    // [rank] 256B scratch for optional neulink_add local_in/out

    // Precomputed RoPE tables per ratio {0, 1, 2}: [max_pos, 32] FP32
    std::array<std::vector<float>, 3>                    rope_cos_tbl_;
    std::array<std::vector<float>, 3>                    rope_sin_tbl_;
    int                                                  rope_max_pos_  = 0;

    int                                                  active_slot_   = 0;
    int                                                  max_kv_slots_  = 1;
    int                                                  kv_slots_cap_  = 8192;
    bool                                                 use_tribucket_ = true;
    bool                                                 attn_tp4_       = false;
    bool                                                 attn_need_rep_  = false;
    bool                                                 attn_need_tp4_  = false;
    bool                                                 macro_attn_tp4_ = false;
    std::array<bool, DSV41_NUM_BUCKETS>                  bucket_attn_tp4_{};
    bool                                                 mtp_attn_tp4_   = false;
    size_t                                               attn_q_cols_    = 32768u;
    bool                                                 ready_         = false;
};

// Zero-mmap positional read for 50 GB+ Engram safetensors shards on 30 GiB RAM hosts.
bool dsv41_pread_file_slice(const std::string & path, uint64_t offset, void * dst, size_t bytes);

// Exact Cauchy-Schwarz branch-and-bound AVX2 Markov argmax over one vocab shard.
// Mathematically bit-exact with brute-force `base_bf16[j] + dot(head[j], prev_emb)`.
vocab_shard_top1 dsv41_markov_shard_argmax_exact(const uint16_t * base_bf16,
                                                 const float *    head_f32,
                                                 const float *    head_row_norm_f32,
                                                 const float *    prev_emb_f32,
                                                 float            emb_norm,
                                                 int              v_shard,
                                                 int              mrank,
                                                 int              vocab_offset,
                                                 float            initial_lb = -1e38f);

// Fast Top-K base-logit candidate Markov argmax (<0.4 ms for 5 steps; lossless under speculative verify).
vocab_shard_top1 dsv41_markov_shard_argmax_topk(const uint16_t * base_bf16,
                                                const float *    head_f32,
                                                const float *    prev_emb_f32,
                                                int              v_shard,
                                                int              mrank,
                                                int              vocab_offset,
                                                int              k_cand);

}  // namespace axera
