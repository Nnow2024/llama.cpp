#pragma once

#include "dsv41_engine.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace axera {

constexpr int DSV41_MP_MAX_RANKS     = 4;
constexpr int DSV41_MP_MAX_EMB_ROWS  = 2048;
constexpr int DSV41_MP_MAX_SEED_ROWS = 64;
constexpr int DSV41_MP_MAX_TOP1_ROWS = 256;

enum class dsv41_mp_cmd : uint32_t {
    NONE = 0,
    INIT_KV_POOL,
    LOAD_WEIGHTS,
    BUILD_BUCKET_PLAN,
    BUILD_BATCHED_PLAN,
    UPLOAD_INPUT,
    PREPARE_BATCHED,
    RUN_BATCHED,
    PREPARE_BUCKET,
    RUN_BUCKET,
    MACRO_PREFILL_2048,
    READ_TOP1,
    SNAPSHOT_SEED,
    COMMIT_DSPARK_DEV,
    COMMIT_DSPARK_HOST,
    PROPOSE_DSPARK,
    PROPOSE_DSPARK_BATCH,
    RUN_BATCHED_MEGA,
    COMMIT_AND_PROPOSE,
    RESET_SLOT,
    SHUTDOWN,
};

struct dsv41_mp_caps {
    uint8_t ready                      = 0;
    uint8_t tribucket_active           = 0;
    uint8_t using_mxfp8_lm_head        = 0;
    uint8_t macro_prefill_2048_ready   = 0;
    uint8_t dspark_mtp_ready           = 0;
    uint8_t dspark_mtp_batched_ready   = 0;
    uint8_t dspark_mtp_batched8_ready  = 0;
    uint8_t neulink_fused_active       = 0;
    int32_t loaded_kernel_count        = 0;
    int32_t kv_pool_slots              = 0;
    int32_t max_loaded_bucket_rows     = 0;
    int32_t max_tail_bucket_rows       = 0;
    int32_t max_batched_bucket_rows[2][2] = {};  // [need_tails][require_carry]
    uint8_t bucket_loaded[DSV41_NUM_BUCKETS]            = {};
    uint8_t has_bucket_attn[DSV41_NUM_BUCKETS]          = {};
    uint8_t batched_attn_ready[DSV41_NUM_BUCKETS]       = {};
    uint8_t batched_attn_carry_ready[DSV41_NUM_BUCKETS] = {};
};

struct dsv41_mp_shm {
    std::atomic<uint32_t> ready_mask{ 0 };
    std::atomic<uint32_t> init_failed{ 0 };
    std::atomic<uint32_t> cmd_seq{ 0 };
    std::atomic<uint32_t> done_mask{ 0 };
    std::atomic<uint32_t> cmd_ok_mask{ 0 };

    // Inter-worker barrier (used for AXCCL root handshake & parallel 4-rank Markov argmax).
    std::atomic<uint32_t> bar_cnt{ 0 };
    std::atomic<uint32_t> bar_gen{ 0 };

    // Static init config written by parent before spawning workers.
    int32_t  world       = 4;
    int32_t  context_len = 4096;
    int32_t  max_slots   = 1;
    uint8_t  double_buf    = 0;
    uint8_t  prefer_axcl   = 1;
    uint8_t  neulink_fused = 0;
    uint8_t  probe_mode    = 0;
    int32_t  ring_dev[DSV41_MP_MAX_RANKS] = { 0, 1, 2, 3 };
    uint8_t  topo_1hop[DSV41_MP_MAX_RANKS][DSV41_MP_MAX_RANKS] = {};
    uint8_t  shmem_uid[128]  = {};
    char     shm_ar_name[96] = {};
    char     aot_path[512]   = {};
    char     kernel_dir[512] = {};
    char     ckpt_dir[512]   = {};

    // AXCCL root info published by Rank 0 before barrier.
    uint8_t ccl_root[4096] = {};

    // Current command & scalar parameters.
    dsv41_mp_cmd cmd             = dsv41_mp_cmd::NONE;
    int32_t      arg_i0          = 0;
    int32_t      arg_i1          = 0;
    int32_t      arg_i2          = 0;
    int32_t      arg_i3          = 0;
    int32_t      arg_i4          = 0;
    uint8_t      arg_b0          = 0;
    uint8_t      arg_b1          = 0;
    uint8_t      arg_b2          = 0;
    uint8_t      arg_b3          = 0;
    uint8_t      arg_b4          = 0;
    uint8_t      arg_b5          = 0;
    uint8_t      pad2[2]         = {};

    // Batched step descriptors.
    int32_t                  n_items = 0;
    dsv41_batched_seq_item   items[DSV41_MAX_SLOTS] = {};
    int32_t                  n_seed_stages = 0;
    dsv41_mp_seed_stage_desc seed_stages[DSV41_MAX_SLOTS] = {};
    int32_t                  n_commits = 0;
    dsv41_mp_commit_desc     commits[DSV41_MAX_SLOTS] = {};

    // MTP draft inputs & outputs (supports solo + batch up to 8 seqs).
    int32_t mtp_n_batch = 0;
    int32_t mtp_slots[DSV41_MAX_SLOTS]   = {};
    int32_t mtp_anchors[DSV41_MAX_SLOTS] = {};
    int32_t mtp_pos[DSV41_MAX_SLOTS]     = {};
    int32_t mtp_nmax[DSV41_MAX_SLOTS]    = {};
    int32_t mtp_got[DSV41_MAX_SLOTS]     = {};
    int32_t mtp_drafts[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS] = {};

    // Per-rank Markov reduction scratch (4 workers synchronize via bar_cnt/bar_gen).
    float            mtp_lb[DSV41_MAX_SLOTS][DSV41_MP_MAX_RANKS]   = {};
    vocab_shard_top1 mtp_best[DSV41_MAX_SLOTS][DSV41_MP_MAX_RANKS] = {};

    // 4-rank parallel DSpark commit_main_x KV projection scratch [3 stages, max_seed_rows, 512].
    float            mtp_commit_kv[(size_t) DSV41_DSPARK_MTP_STAGES * (size_t) DSV41_MP_MAX_SEED_ROWS * 512u] = {};

    // Per-rank LM-Head Top-1 outputs.
    vocab_shard_top1 top1[DSV41_MP_MAX_RANKS][DSV41_MP_MAX_TOP1_ROWS] = {};

    // Capabilities refreshed by Rank 0 after init / kv / weights / plan build.
    dsv41_mp_caps caps{};

    // Large activation staging payloads (embeddings up to 2048x4096 BF16, seed snapshot up to 64x4096 BF16).
    uint16_t emb_bf16[(size_t) DSV41_MP_MAX_EMB_ROWS * (size_t) DSV41_HIDDEN]   = {};
    uint16_t seed_bf16[(size_t) DSV41_MP_MAX_SEED_ROWS * (size_t) DSV41_HIDDEN] = {};
    uint16_t staged_seed_bf16[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS][DSV41_HIDDEN] = {};
};

void dsv41_mp_worker_barrier(dsv41_mp_shm * shm, int world);

class dsv41_mp_coordinator {
public:
    dsv41_mp_coordinator() = default;
    ~dsv41_mp_coordinator();

    dsv41_mp_coordinator(const dsv41_mp_coordinator &)             = delete;
    dsv41_mp_coordinator & operator=(const dsv41_mp_coordinator &) = delete;

    bool spawn_and_init(const dsv41_engine_config & cfg,
                        const std::string &         aot_path,
                        const std::string &         ckpt_dir);
    void shutdown();

    bool active() const { return shm_ != nullptr && !pids_.empty(); }
    int  world() const { return world_; }
    const dsv41_mp_caps & caps() const { return shm_->caps; }

    bool init_persistent_kv_pool(int context_len, int max_bucket, int max_slots);
    bool load_checkpoint_weights();
    bool build_bucket_exec_plan(int bucket_idx, bool enable_dspark, int slot_id);
    bool build_batched_exec_plan(int bucket_idx, bool enable_dspark, bool use_carry_pool);
    bool upload_input_bf16_slot(int bank, const uint16_t * data, int rows);
    bool prepare_batched_step_state(const std::vector<dsv41_batched_seq_item> & items,
                                    int                                         bucket_rows,
                                    int                                         context_len,
                                    bool                                        use_carry_pool);
    bool run_batched_40l_all_ranks(const std::vector<dsv41_batched_seq_item> & items,
                                   int                                         bucket_idx,
                                   bool                                        in_graph_comm,
                                   bool                                        run_tails,
                                   bool                                        use_carry_pool);
    bool prepare_step_state_slot(int slot_id, int start_pos, int bucket_rows, int valid_tokens, int context_len);
    bool run_bucket_40l_all_ranks_slot(int slot_id, int bucket_idx, bool in_graph_comm, bool run_tails);
    bool run_macro_prefill_2048_all_ranks_slot(int              slot_id,
                                               int              start_pos,
                                               const uint16_t * emb_2048_bf16,
                                               int              context_len,
                                               bool             in_graph_comm);
    bool read_lm_head_top1_all_rows(int bank, int rows, std::vector<vocab_shard_top1> & out_top1);
    bool snapshot_dspark_main_x(int bank, int rows, std::vector<uint16_t> & out_bf16);
    bool commit_dspark_main_x(int slot_id, int src_bank, int row_start, int n_acc, int accept_start_pos);
    bool commit_dspark_main_x_host(int slot_id, const uint16_t * main_x_bf16, int n_acc, int accept_start_pos);
    int  propose_dspark_draft(int slot_id, int32_t anchor_token, int32_t anchor_pos, int n_max, int32_t * out_drafts);
    bool propose_dspark_draft_batch(int              n_batch,
                                    const int *      slot_ids,
                                    const int32_t *  anchor_tokens,
                                    const int32_t *  anchor_pos,
                                    const int *      n_max_per_seq,
                                    int32_t * const * out_drafts,
                                    int32_t *        out_n_drafts);
    bool run_batched_mega(int                                           bank,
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
    bool commit_and_propose_dspark(const std::vector<dsv41_mp_commit_desc> & commits,
                                   int                                       n_propose,
                                   const int *                               slot_ids,
                                   const int32_t *                           anchor_tokens,
                                   const int32_t *                           anchor_pos,
                                   const int *                               n_max_per_seq,
                                   int32_t * const *                         out_drafts,
                                   int32_t *                                 out_n_drafts);
    void reset_slot(int slot_id, int pos_from, bool reset_carry);

private:
    bool dispatch_cmd(dsv41_mp_cmd cmd);

    dsv41_mp_shm *    shm_   = nullptr;
    int               world_ = 0;
    std::string       shm_name_;
    std::vector<int>  pids_;
};

// Entry point invoked by tools/server/main.cpp when launched with `--axera-mp-worker <shm> <rank> <world>`.
int dsv41_mp_worker_main(int argc, char ** argv);

}  // namespace axera
