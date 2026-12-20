// Axera NPU backend: DeepSeek-V4.1-Flash model adapter (4xAX8860 TP4+EP4 + CED + DSpark, single-chip compatible).
#include "../model.h"
#include "../../core/argmax_state.h"
#include "../../core/comm.h"
#include "../../core/multichip_sched.h"
#include "../../ops/llm.h"
#include "dsv41_engine.h"
#include "dsv41_mp.h"
#include "dsv41_plan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace axera {

namespace {

int env_int_dsv41(const char * name, int fallback) {
    const char * v = std::getenv(name);
    return (v && v[0]) ? std::atoi(v) : fallback;
}

float env_float_dsv41(const char * name, float fallback) {
    const char * v = std::getenv(name);
    return (v && v[0]) ? std::strtof(v, nullptr) : fallback;
}

struct dsv41_slot_seed_info {
    int                   src_bank       = 0;
    int                   row_start      = 0;
    int                   n_rows         = 0;
    int                   base_pos       = 0;
    bool                  pending_commit = false;
    std::vector<uint16_t> staged_main_x;  // per-slot isolated snapshot (prevents C=8 multi-group clobber)
    bool                  worker_staged      = false;
    int                   accepted_to_commit = 0;
};

struct dsv41_flash_model final : model {
    const manifest &                                       man;
    graph_names                                            names;
    std::unique_ptr<comm_group>                            comm;
    std::unique_ptr<multichip_scheduler>                   sched;
    dsv41_rank_engine                                      engine;
    dsv41_safetensors_index                                ckpt_index;
    dsv41_dspark_state                                     tx;
    std::array<dsv41_dspark_state, DSV41_MAX_SLOTS>        slot_tx{};
    std::array<std::vector<uint16_t>, DSV41_MAX_SLOTS>     slot_carry_bf16{};
    std::array<std::vector<int32_t>, DSV41_MAX_SLOTS>      slot_tokens{};
    std::array<dsv41_ngram_draft, DSV41_MAX_SLOTS>         slot_ngram{};
    std::array<dsv41_slot_seed_info, DSV41_MAX_SLOTS>      slot_seed{};
    bool                                                   enable_ngram      = true;
    bool                                                   prefill_skip_tail = true;
    std::unique_ptr<dsv41_slot_pool>                       slots;
    std::vector<uint16_t>                                  host_emb_scratch;
    std::vector<uint16_t>                                  step_emb_scratch;
    std::vector<uint16_t>                                  group_seed_snap;
    std::vector<int32_t>                                   out_rows_scratch;
    std::vector<int32_t>                                   pub_ids_scratch;
    std::vector<float>                                     pub_vals_scratch;
    bool                                                   enable_ced         = true;
    bool                                                   enable_dspark      = true;
    bool                                                   share_verify_index = false;
    float                                                  moe_prune_ratio    = 0.0f;
    int                                                    context_len        = 4096;
    bool                                                   ready              = false;

    explicit dsv41_flash_model(const manifest & m) : man(m) {
        const int       world   = std::max(1, m.mc.world);
        const comm_mode mode    = world == 1 ? comm_mode::NONE : parse_comm_mode(m.mc.comm_mode);
        const int       spin    = env_int_dsv41("GGML_AXERA_SPIN_ITERS", 4096);
        const bool      overlap = env_int_dsv41("GGML_AXERA_ASYNC_OVERLAP", 1) != 0;

        enable_ced         = env_int_dsv41("GGML_AXERA_DSV41_CED", 1) != 0 && m.has("ced_kv_proj");
        enable_dspark      = env_int_dsv41("GGML_AXERA_DSV41_DSPARK", 1) != 0 &&
                             (m.has("dspark.draft") || m.has("dspark_mtp_attn_t8") || !m.aot_manifest_path.empty());
        share_verify_index = env_int_dsv41("GGML_AXERA_ATTN_SHARE_VERIFY_INDEX", 0) != 0;
        moe_prune_ratio    = env_float_dsv41("GGML_AXERA_MOE_PRUNE_RATIO", 0.0f);
        context_len        = (int) (m.context > 0 ? m.context : 4096);

        comm  = std::make_unique<comm_group>(comm_options{ world, mode, spin, resolve_ar_mode_from_env() });
        sched = std::make_unique<multichip_scheduler>(sched_config{ world, spin > 0, spin, overlap });

        dsv41_dspark_draft_callbacks cbs;
        cbs.available   = &dsv41_flash_model::cb_dspark_available;
        cbs.draft       = &dsv41_flash_model::cb_dspark_draft;
        cbs.on_accept   = &dsv41_flash_model::cb_dspark_accept;
        cbs.on_reset    = &dsv41_flash_model::cb_dspark_reset;
        cbs.draft_batch = &dsv41_flash_model::cb_dspark_draft_batch;
        cbs.user_data   = this;
        dsv41_register_dspark_draft_callbacks(cbs);
    }

    ~dsv41_flash_model() override {
        dsv41_unregister_dspark_draft_callbacks(this);
    }

    void stage_slot_seed(int slot_id, int src_bank, const std::vector<uint16_t> & snap_bf16,
                         int row_start, int n_rows, int base_pos) {
        const int sl = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
        auto &    sd = slot_seed[(size_t) sl];
        sd.src_bank  = src_bank;
        sd.row_start = row_start;
        sd.n_rows    = n_rows;
        sd.base_pos  = base_pos;
        const size_t h      = (size_t) DSV41_HIDDEN;
        const size_t off    = (size_t) std::max(0, row_start) * h;
        const size_t elems  = (size_t) std::max(0, n_rows) * h;
        if (elems > 0 && off + elems <= snap_bf16.size()) {
            sd.staged_main_x.resize(elems);
            std::memcpy(sd.staged_main_x.data(), snap_bf16.data() + off, elems * sizeof(uint16_t));
        } else {
            sd.staged_main_x.clear();
        }
        sd.pending_commit = (n_rows > 0);
    }

    void collect_worker_staged_commits(std::vector<dsv41_mp_commit_desc> & out, int only_slot = -1) {
        const int lo = (only_slot >= 0) ? std::clamp(only_slot, 0, DSV41_MAX_SLOTS - 1) : 0;
        const int hi = (only_slot >= 0) ? lo : (DSV41_MAX_SLOTS - 1);
        for (int sl = lo; sl <= hi; ++sl) {
            auto & sd = slot_seed[(size_t) sl];
            if (sd.pending_commit && sd.worker_staged && sd.n_rows > 0) {
                const int cnt = (sd.accepted_to_commit > 0)
                    ? std::clamp(sd.accepted_to_commit, 1, sd.n_rows)
                    : sd.n_rows;
                out.push_back({ sl, cnt, sd.base_pos });
                sd.pending_commit     = false;
                sd.worker_staged      = false;
                sd.accepted_to_commit = 0;
            }
        }
    }

    void flush_worker_staged_commits(int only_slot = -1) {
        if (!engine.mp_active() || !engine.dspark_mtp_ready()) return;
        std::vector<dsv41_mp_commit_desc> commits;
        collect_worker_staged_commits(commits, only_slot);
        if (!commits.empty()) {
            engine.commit_and_propose_dspark_mp(commits, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        }
    }

    void commit_slot_seed(int slot_id, int n_commit) {
        const int sl = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
        auto &    sd = slot_seed[(size_t) sl];
        if (!sd.pending_commit || sd.n_rows <= 0 || !engine.dspark_mtp_ready()) return;
        const int cnt = std::clamp(n_commit, 1, sd.n_rows);
        if (sd.worker_staged && engine.mp_active()) {
            sd.accepted_to_commit = cnt;
            return;
        }
        if (sd.staged_main_x.size() >= (size_t) cnt * (size_t) DSV41_HIDDEN) {
            engine.commit_dspark_main_x_host(sl, sd.staged_main_x.data(), cnt, sd.base_pos, sched.get());
        } else {
            engine.commit_dspark_main_x(sl, sd.src_bank, sd.row_start, cnt, sd.base_pos, sched.get());
        }
        sd.pending_commit     = false;
        sd.worker_staged      = false;
        sd.accepted_to_commit = 0;
        sd.staged_main_x.clear();
    }

    static int try_ngram_lookup(const int32_t * prompt_tokens, int32_t n_prompt,
                                int32_t anchor_token, int lim, int32_t * out_drafts) {
        if (!prompt_tokens || n_prompt < 4 || lim <= 0 || !out_drafts) return 0;
        const int32_t k0 = prompt_tokens[n_prompt - 2];
        const int32_t k1 = prompt_tokens[n_prompt - 1];
        const int32_t k2 = anchor_token;
        for (int32_t p = n_prompt - 4; p >= 0; --p) {
            if (prompt_tokens[p] == k0 && prompt_tokens[p + 1] == k1 && prompt_tokens[p + 2] == k2) {
                const int32_t avail = n_prompt - (p + 3);
                if (avail >= 4) {
                    const int take = std::min<int>(lim, (int) avail);
                    for (int i = 0; i < take; ++i) {
                        out_drafts[i] = prompt_tokens[p + 3 + i];
                    }
                    return take;
                }
            }
        }
        return 0;
    }

    static int cb_dspark_available(void * ud) {
        auto * self = static_cast<dsv41_flash_model *>(ud);
        if (!self) return 0;
        if (!dsv41_dspark_draft_enabled() && !dsv41_ngram_draft_enabled()) return 0;
        return self->enable_dspark ? 1 : 0;
    }

    static int cb_dspark_draft(void * ud, int32_t seq_id, const int32_t * prompt_tokens, int32_t n_prompt,
                               int32_t anchor_token, int32_t anchor_pos, int32_t n_max, int32_t * out_drafts) {
        auto * self = static_cast<dsv41_flash_model *>(ud);
        if (!self || !out_drafts || n_max <= 0) return 0;
        self->init_once();
        const int sl  = std::clamp(seq_id % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1);
        const int lim = dsv41_adaptive_draft_k(/*active_seqs=*/1, (int) n_max);
        if (lim <= 0) return 0;

        std::vector<dsv41_mp_commit_desc> mp_commits;
        if (self->engine.mp_active()) {
            self->collect_worker_staged_commits(mp_commits, sl);
        }
        if (self->slot_seed[(size_t) sl].pending_commit && !self->slot_seed[(size_t) sl].worker_staged) {
            self->commit_slot_seed(sl, self->slot_seed[(size_t) sl].n_rows);
        }

        // P0 N-Gram prompt-lookup fast-path (< 0.02 ms, 0 NPU MTP cost on exact >= 4-token suffix hits).
        if (self->enable_ngram) {
            const int take = try_ngram_lookup(prompt_tokens, n_prompt, anchor_token, lim, out_drafts);
            if (take > 0) {
                if (!mp_commits.empty() && self->engine.dspark_mtp_ready()) {
                    self->engine.commit_and_propose_dspark_mp(mp_commits, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
                }
                return take;
            }
        }

        // P1 DSpark 3-Layer MTP + AVX2 Markov (fused with pending worker-staged commit in 1 MP IPC!).
        if (dsv41_dspark_draft_enabled() && self->engine.dspark_mtp_ready()) {
            if (self->engine.mp_active()) {
                int32_t * out_ptr = out_drafts;
                int32_t   got     = 0;
                if (self->engine.commit_and_propose_dspark_mp(
                        mp_commits, 1, &sl, &anchor_token, &anchor_pos, &lim, &out_ptr, &got)) {
                    return got;
                }
                return 0;
            }
            return self->engine.propose_dspark_draft(sl, self->ckpt_index, anchor_token, anchor_pos,
                                                     lim, *self->comm, *self->sched, out_drafts);
        }
        if (!mp_commits.empty() && self->engine.dspark_mtp_ready()) {
            self->engine.commit_and_propose_dspark_mp(mp_commits, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        }
        return 0;
    }

    static void cb_dspark_draft_batch(void * ud, int32_t n_seqs,
                                      const int32_t * seq_ids,
                                      const int32_t * const * prompt_tokens,
                                      const int32_t * n_prompts,
                                      const int32_t * anchor_tokens,
                                      const int32_t * anchor_pos,
                                      const int32_t * n_max_per_seq,
                                      int32_t * const * out_drafts,
                                      int32_t * out_n_drafts) {
        auto * self = static_cast<dsv41_flash_model *>(ud);
        if (!self || n_seqs <= 0 || !seq_ids || !anchor_tokens || !anchor_pos ||
            !n_max_per_seq || !out_drafts || !out_n_drafts) {
            return;
        }
        self->init_once();

        struct mtp_req {
            int       out_idx  = 0;
            int       slot_id  = 0;
            int32_t   anchor   = 0;
            int32_t   pos      = 0;
            int       lim      = 0;
            int32_t * dst      = nullptr;
        };
        std::vector<mtp_req> mtp_pending;
        mtp_pending.reserve((size_t) n_seqs);

        std::vector<dsv41_mp_commit_desc> mp_commits;
        if (self->engine.mp_active()) {
            self->collect_worker_staged_commits(mp_commits);
        }
        for (int32_t i = 0; i < n_seqs; ++i) {
            out_n_drafts[i] = 0;
            const int sl = std::clamp(seq_ids[i] % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1);
            if (self->slot_seed[(size_t) sl].pending_commit && !self->slot_seed[(size_t) sl].worker_staged) {
                self->commit_slot_seed(sl, self->slot_seed[(size_t) sl].n_rows);
            }

            const int lim = dsv41_adaptive_draft_k((int) n_seqs, (int) n_max_per_seq[i]);
            if (lim <= 0 || !out_drafts[i]) {
                continue;
            }
            if (self->enable_ngram) {
                const int32_t * p_tok = prompt_tokens ? prompt_tokens[i] : nullptr;
                const int32_t   p_len = n_prompts ? n_prompts[i] : 0;
                const int       take  = try_ngram_lookup(p_tok, p_len, anchor_tokens[i], lim, out_drafts[i]);
                if (take > 0) {
                    out_n_drafts[i] = take;
                    continue;
                }
            }
            mtp_pending.push_back({ (int) i, sl, anchor_tokens[i], anchor_pos[i], lim, out_drafts[i] });
        }

        if (mtp_pending.empty() || !dsv41_dspark_draft_enabled()) {
            if (!mp_commits.empty() && self->engine.dspark_mtp_ready()) {
                self->engine.commit_and_propose_dspark_mp(mp_commits, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            }
            return;
        }

        const bool use_bat4_mtp = dsv41_batched_mtp_enabled() && self->engine.dspark_mtp_batched_ready();
        const bool use_bat8_mtp = dsv41_batched_mtp_enabled() && self->engine.dspark_mtp_batched8_ready();
        if (self->engine.mp_active() && self->engine.dspark_mtp_ready()) {
            const size_t max_chunk = (use_bat8_mtp && mtp_pending.size() >= 5)
                ? (size_t) DSV41_DSPARK_MTP_BATCH8_SEQS
                : ((use_bat4_mtp || use_bat8_mtp) ? (size_t) DSV41_DSPARK_MTP_BATCH_SEQS : 1u);
            size_t off = 0;
            while (off < mtp_pending.size()) {
                const int cnt = (int) std::min<size_t>(max_chunk, mtp_pending.size() - off);
                std::array<int, DSV41_DSPARK_MTP_BATCH8_SEQS>       c_slots{};
                std::array<int32_t, DSV41_DSPARK_MTP_BATCH8_SEQS>   c_anch{};
                std::array<int32_t, DSV41_DSPARK_MTP_BATCH8_SEQS>   c_pos{};
                std::array<int, DSV41_DSPARK_MTP_BATCH8_SEQS>       c_lims{};
                std::array<int32_t *, DSV41_DSPARK_MTP_BATCH8_SEQS> c_outs{};
                std::array<int32_t, DSV41_DSPARK_MTP_BATCH8_SEQS>   c_got{};
                for (int k = 0; k < cnt; ++k) {
                    const auto & r      = mtp_pending[off + (size_t) k];
                    c_slots[(size_t) k] = r.slot_id;
                    c_anch[(size_t) k]  = r.anchor;
                    c_pos[(size_t) k]   = r.pos;
                    c_lims[(size_t) k]  = r.lim;
                    c_outs[(size_t) k]  = r.dst;
                }
                if (self->engine.commit_and_propose_dspark_mp(
                        mp_commits, cnt, c_slots.data(), c_anch.data(), c_pos.data(), c_lims.data(),
                        c_outs.data(), c_got.data())) {
                    for (int k = 0; k < cnt; ++k) {
                        out_n_drafts[mtp_pending[off + (size_t) k].out_idx] = c_got[(size_t) k];
                    }
                }
                mp_commits.clear();
                off += (size_t) cnt;
            }
            return;
        }

        if ((use_bat8_mtp || use_bat4_mtp) && mtp_pending.size() >= 2) {
            const size_t max_chunk = (use_bat8_mtp && mtp_pending.size() >= 5)
                ? (size_t) DSV41_DSPARK_MTP_BATCH8_SEQS
                : (use_bat4_mtp ? (size_t) DSV41_DSPARK_MTP_BATCH_SEQS : (size_t) DSV41_DSPARK_MTP_BATCH8_SEQS);
            size_t off = 0;
            while (off < mtp_pending.size()) {
                const int cnt = (int) std::min<size_t>(max_chunk, mtp_pending.size() - off);
                if (cnt >= 2) {
                    std::array<int, DSV41_DSPARK_MTP_BATCH8_SEQS>       c_slots{};
                    std::array<int32_t, DSV41_DSPARK_MTP_BATCH8_SEQS>   c_anch{};
                    std::array<int32_t, DSV41_DSPARK_MTP_BATCH8_SEQS>   c_pos{};
                    std::array<int, DSV41_DSPARK_MTP_BATCH8_SEQS>       c_lims{};
                    std::array<int32_t *, DSV41_DSPARK_MTP_BATCH8_SEQS> c_outs{};
                    std::array<int32_t, DSV41_DSPARK_MTP_BATCH8_SEQS>   c_got{};
                    for (int k = 0; k < cnt; ++k) {
                        const auto & r      = mtp_pending[off + (size_t) k];
                        c_slots[(size_t) k] = r.slot_id;
                        c_anch[(size_t) k]  = r.anchor;
                        c_pos[(size_t) k]   = r.pos;
                        c_lims[(size_t) k]  = r.lim;
                        c_outs[(size_t) k]  = r.dst;
                    }
                    if (self->engine.propose_dspark_draft_batch(cnt, c_slots.data(), self->ckpt_index,
                                                                c_anch.data(), c_pos.data(), c_lims.data(),
                                                                *self->comm, *self->sched, c_outs.data(), c_got.data())) {
                        for (int k = 0; k < cnt; ++k) {
                            out_n_drafts[mtp_pending[off + (size_t) k].out_idx] = c_got[(size_t) k];
                        }
                    } else if (self->engine.dspark_mtp_ready()) {
                        for (int k = 0; k < cnt; ++k) {
                            const auto & r = mtp_pending[off + (size_t) k];
                            out_n_drafts[r.out_idx] = self->engine.propose_dspark_draft(
                                r.slot_id, self->ckpt_index, r.anchor, r.pos, r.lim, *self->comm, *self->sched, r.dst);
                        }
                    }
                } else if (self->engine.dspark_mtp_ready()) {
                    const auto & r = mtp_pending[off];
                    out_n_drafts[r.out_idx] = self->engine.propose_dspark_draft(
                        r.slot_id, self->ckpt_index, r.anchor, r.pos, r.lim, *self->comm, *self->sched, r.dst);
                }
                off += (size_t) cnt;
            }
            return;
        }

        if (self->engine.dspark_mtp_ready()) {
            for (const auto & r : mtp_pending) {
                out_n_drafts[r.out_idx] = self->engine.propose_dspark_draft(
                    r.slot_id, self->ckpt_index, r.anchor, r.pos, r.lim, *self->comm, *self->sched, r.dst);
            }
        }
    }

    static void cb_dspark_accept(void * ud, int32_t seq_id, int32_t n_accepted) {
        auto * self = static_cast<dsv41_flash_model *>(ud);
        if (!self || !self->ready) return;
        const int sl = std::clamp(seq_id % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1);
        self->commit_slot_seed(sl, n_accepted + 1);
    }

    static void cb_dspark_reset(void * ud, int32_t seq_id, int32_t pos_from) {
        auto * self = static_cast<dsv41_flash_model *>(ud);
        if (!self) return;
        const int sl = std::clamp(seq_id % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1);
        self->slot_seed[(size_t) sl] = {};
        self->slot_ngram[(size_t) sl].reset();
        if (pos_from <= 0) {
            self->slot_tokens[(size_t) sl].clear();
            self->slot_carry_bf16[(size_t) sl].clear();
            self->slot_tx[(size_t) sl].committed_pos = 0;
            self->slot_tx[(size_t) sl].carry_pending = false;
        }
        if (self->ready) {
            self->engine.reset_dspark_window_kv(sl, pos_from);
            if (pos_from <= 0) {
                self->engine.reset_slot_carry(sl);
            }
        }
    }

    void init_once() {
        if (ready) return;
        ready = true;

        dsv41_engine_config cfg;
        const char * aot_env = std::getenv("GGML_AXERA_AOT_MANIFEST");
        const std::string aot_path = !man.aot_manifest_path.empty()
            ? man.aot_manifest_path
            : (aot_env && aot_env[0] ? std::string(aot_env) : std::string());

        dsv41_aot_manifest aot;
        if (!aot_path.empty() && dsv41_load_aot_manifest_file(aot_path, comm->world(), aot)) {
            cfg         = dsv41_engine_config_from_aot_manifest(aot, man.dir, comm->world(), comm->world() > 1);
            context_len = aot.context_len > 0 ? aot.context_len : context_len;
        } else {
            cfg.world       = comm->world();
            cfg.dir         = man.dir;
            cfg.rank_dirs   = man.mc.rank_dirs;
            cfg.prefer_axcl = (cfg.world > 1);
            for (const auto & [role, kd] : man.kernels) {
                cfg.role_files[role] = kd.file;
            }
        }
        const int max_slots = std::clamp((int) std::max<uint32_t>(1u, axera_n_seq_max()), 1, DSV41_MAX_SLOTS);
        cfg.double_buf      = (max_slots >= 2);
        enable_ngram        = dsv41_ngram_draft_enabled();
        prefill_skip_tail   = dsv41_prefill_skip_tail_enabled();

        const char * ckpt = std::getenv("GGML_AXERA_DSV41_CHECKPOINT");
        if (!ckpt || !ckpt[0]) {
            ckpt = std::getenv("GGML_AXERA_CHECKPOINT_DIR");
        }
        if (ckpt && ckpt[0]) {
            if (ckpt_index.load_dir(ckpt)) {
                GGML_LOG_INFO("axera dsv41: indexed %zu safetensors from checkpoint (zero-mmap pread)\n",
                              ckpt_index.tensor_count());
            } else {
                std::fprintf(stderr, "[dsv41] ERROR: failed to load safetensors index from checkpoint dir\n");
                std::fflush(stderr);
            }
        }

        const std::string ckpt_dir_str = (ckpt && ckpt[0]) ? std::string(ckpt) : std::string();
        const char * mc_be = std::getenv("GGML_AXERA_MC_BACKEND");
        const bool   is_sim = (mc_be && std::strcmp(mc_be, "sim") == 0);
        if (!is_sim && cfg.world > 1 && cfg.prefer_axcl) {
            if (!engine.init_mp(cfg, aot_path, ckpt_dir_str)) {
                std::fprintf(stderr, "[dsv41] WARN: 4-process MP worker init failed; falling back to 1-process mode\n");
                engine.init(cfg);
            }
        } else {
            engine.init(cfg);
        }
        const int max_bucket = std::max(engine.max_loaded_bucket_rows(0),
                                        engine.max_batched_bucket_rows(/*need_tails=*/false, /*require_carry=*/false));
        engine.init_persistent_kv_pool(context_len, max_bucket, max_slots);
        if (ckpt_index.loaded()) {
            engine.load_checkpoint_weights(ckpt_index, /*force_in_sim=*/false);
        }
        if (engine.tribucket_active(0)) {
            for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
                const int rows = DSV41_BUCKET_ROWS[bi];
                if (rows <= max_bucket && engine.bucket_loaded(0, bi) &&
                    engine.has_bucket_attn(bi)) {
                    engine.build_bucket_exec_plan(bi, enable_dspark, 0);
                }
            }
            if (dsv41_batched_attn_enabled()) {
                const bool want_carry = dsv41_zero_replay_carry_enabled();
                const int  bat_bis[]  = { 0, 1, 2, 3, DSV41_BUCKET_IDX_T1, DSV41_BUCKET_IDX_T6 };
                for (int bi : bat_bis) {
                    if (want_carry && engine.batched_attn_carry_ready(bi)) {
                        engine.build_batched_exec_plan(bi, enable_dspark, /*use_carry_pool=*/true);
                    } else if (engine.batched_attn_ready(bi)) {
                        engine.build_batched_exec_plan(bi, enable_dspark, /*use_carry_pool=*/false);
                    }
                }
            }
        }

        slots = std::make_unique<dsv41_slot_pool>(comm->world(), max_slots,
                                                  std::max(context_len, (int) axera_kv_cells()));
        host_emb_scratch.reserve((size_t) DSV41_PREFILL_WAVE_ROWS * DSV41_HIDDEN);

        const bool any_bat_attn = engine.batched_attn_ready(0) || engine.batched_attn_ready(1) ||
                                  engine.batched_attn_ready(2) || engine.batched_attn_ready(3);
        const bool any_bat_carry = engine.batched_attn_carry_ready(0) || engine.batched_attn_carry_ready(1) ||
                                   engine.batched_attn_carry_ready(2) || engine.batched_attn_carry_ready(3);
        GGML_LOG_INFO("axera dsv41: world=%d backend=%s kernels/rank=%d comm=%s ar_mode=%s neulink_fused=%d tribucket=%d ctx=%d max_slots=%d lm_mxfp8=%d dspark_mtp=%d batched_attn=%d zero_replay=%d batched_mtp=%d batched_mtp8=%d ngram=%d ced=%d dspark=%d async_overlap=%d\n",
                      comm->world(), engine.mp_active() ? "axcl-mp4" : mc_backend_name(engine.runtime().kind()),
                      engine.loaded_kernel_count(0), comm_mode_name(comm->mode()),
                      ar_mode_name(comm->configured_ar_mode()), (int) engine.neulink_fused_active(),
                      (int) engine.tribucket_active(0),
                      context_len, max_slots, (int) engine.using_mxfp8_lm_head(0),
                      (int) engine.dspark_mtp_ready(), (int) (dsv41_batched_attn_enabled() && (any_bat_attn || any_bat_carry)),
                      (int) (dsv41_zero_replay_carry_enabled() && dsv41_batched_attn_enabled() && any_bat_carry),
                      (int) (dsv41_batched_mtp_enabled() && engine.dspark_mtp_batched_ready()),
                      (int) (dsv41_batched_mtp_enabled() && engine.dspark_mtp_batched8_ready()),
                      (int) enable_ngram, (int) enable_ced, (int) enable_dspark, (int) sched->config().async_overlap);
    }

    // Fetch exact BF16 embedding for odd-position carry replay from per-slot token history (survives rollbacks!).
    void fill_carry_row(int slot_id, int carry_pos, uint16_t * dst_bf16) {
        const auto & hist = slot_tokens[(size_t) slot_id];
        if (ckpt_index.loaded() && carry_pos >= 0 && carry_pos < (int) hist.size()) {
            const int32_t prev_tid = hist[(size_t) carry_pos];
            if (prev_tid >= 0 &&
                (ckpt_index.pread_embedding_rows_bf16("embed.weight", &prev_tid, 1, DSV41_HIDDEN, dst_bf16) ||
                 ckpt_index.pread_embedding_rows_bf16("model.embed_tokens.weight", &prev_tid, 1, DSV41_HIDDEN, dst_bf16))) {
                return;
            }
        }
        const auto & carry = slot_carry_bf16[(size_t) slot_id];
        if (carry.size() == (size_t) DSV41_HIDDEN) {
            std::memcpy(dst_bf16, carry.data(), (size_t) DSV41_HIDDEN * sizeof(uint16_t));
        }
    }

    ggml_status compute(ggml_cgraph * g) override {
        if (!scheduler_llm_graph(g)) return GGML_STATUS_FAILED;
        init_once();

        const auto & tensors = names.of(g);
        auto it_norm0        = tensors.find("attn_norm-0");
        if (it_norm0 == tensors.end()) return GGML_STATUS_FAILED;
        ggml_tensor * x0    = llm_input(g, it_norm0->second);
        const int     n_tok = (int) x0->ne[1];
        if (n_tok <= 0) return GGML_STATUS_FAILED;

        const bool in_graph_comm = (comm->mode() == comm_mode::NEULINK_IN_GRAPH);
        const bool use_tribucket = engine.tribucket_active(0);
        const int  stage_rows    = use_tribucket ? std::min(n_tok, context_len)
                                                 : std::min(n_tok, DSV41_PREFILL_WAVE_ROWS);
        const int  wave_rows     = std::min(n_tok, DSV41_PREFILL_WAVE_ROWS);

        auto find_tensor = [&](const char * name) -> ggml_tensor * {
            auto it = tensors.find(name);
            if (it != tensors.end() && it->second) return it->second;
            for (int li = 0; li < g->n_leafs; ++li) {
                ggml_tensor * lf = g->leafs[li];
                if (lf && std::strcmp(lf->name, name) == 0) return lf;
            }
            return nullptr;
        };

        // Stage input activations into host BF16 scratch (zero-mmap pread embed.weight from inp_tokens when
        // checkpoint is attached, else convert llama.cpp's attn_norm-0 input tensor from F32/BF16).
        bool            staged_emb    = false;
        bool            used_ckpt_emb = false;
        ggml_tensor *   t_inp_tok     = find_tensor("inp_tokens");
        ggml_tensor *   t_inp_pos     = find_tensor("inp_pos");
        const int32_t * tids          = (t_inp_tok && t_inp_tok->data && t_inp_tok->type == GGML_TYPE_I32)
            ? static_cast<const int32_t *>(t_inp_tok->data) : nullptr;
        const int32_t * pos_ptr       = (t_inp_pos && t_inp_pos->data && t_inp_pos->type == GGML_TYPE_I32)
            ? static_cast<const int32_t *>(t_inp_pos->data) : nullptr;

        if (ckpt_index.loaded() && tids) {
            host_emb_scratch.resize((size_t) stage_rows * DSV41_HIDDEN);
            if (ckpt_index.pread_embedding_rows_bf16("embed.weight", tids, stage_rows, DSV41_HIDDEN,
                                                     host_emb_scratch.data()) ||
                ckpt_index.pread_embedding_rows_bf16("model.embed_tokens.weight", tids, stage_rows, DSV41_HIDDEN,
                                                     host_emb_scratch.data())) {
                staged_emb    = true;
                used_ckpt_emb = true;
            }
        }
        if (ckpt_index.loaded() && !used_ckpt_emb) {
            std::fprintf(stderr, "[dsv41] WARNING: inp_tokens unavailable (t=%p data=%p n_nodes=%d n_leafs=%d); falling back to attn_norm-0 input\n",
                         (void *) t_inp_tok, t_inp_tok ? t_inp_tok->data : nullptr, g->n_nodes, g->n_leafs);
            std::fflush(stderr);
        }
        if (!staged_emb && x0 && x0->data && (int) x0->ne[0] >= DSV41_HIDDEN) {
            host_emb_scratch.resize((size_t) stage_rows * DSV41_HIDDEN);
            if (x0->type == GGML_TYPE_BF16) {
                std::memcpy(host_emb_scratch.data(), x0->data, host_emb_scratch.size() * sizeof(uint16_t));
            } else if (x0->type == GGML_TYPE_F32) {
                const float * src = static_cast<const float *>(x0->data);
                for (size_t i = 0; i < host_emb_scratch.size(); ++i) {
                    host_emb_scratch[i] = f32_to_bf16(src[i]);
                }
            }
            staged_emb = true;
        }
        if (staged_emb && !use_tribucket) {
            engine.upload_input_bf16(host_emb_scratch.data(), wave_rows);
        }

        // Resolve requested output rows & logits tensor for llama.cpp sampler writeback.
        ggml_tensor * logits = nullptr;
        auto          it_out = tensors.find("result_output");
        if (it_out != tensors.end()) {
            logits = it_out->second;
        }
        const bool need_logits = (logits != nullptr && logits->ne[1] > 0);
        const int  n_out       = need_logits ? (int) logits->ne[1] : 0;
        out_rows_scratch.clear();
        if (need_logits) {
            llm_out_rows(g, names, n_out, n_tok, out_rows_scratch);
            if (out_rows_scratch.empty()) {
                out_rows_scratch.push_back(n_tok - 1);
            }
        }

        const int n_pub = (int) out_rows_scratch.size();
        pub_ids_scratch.assign((size_t) n_pub, 0);
        pub_vals_scratch.assign((size_t) n_pub, -1e30f);
        std::vector<vocab_shard_top1> rank_top1((size_t) comm->world());
        bool                          pub_filled         = false;
        int                           executed_rows      = n_tok;
        int                           executed_bank      = 0;
        int                           last_step_tok_base = 0;
        int                           last_step_replay   = 0;
        bool                          last_ran_tails     = false;

        if (use_tribucket) {
            // Partition ubatch rows by seq_id (preserving per-sequence order & exact per-token positions).
            struct seq_span {
                int32_t          seq_id    = 0;
                int              slot_id   = 0;
                int              start_pos = 0;
                std::vector<int> rows;
            };
            std::vector<seq_span> spans;
            const int32_t *       sids = axera_ubatch_seq_ids(n_tok);
            for (int i = 0; i < n_tok; ++i) {
                const int32_t sid = (sids && sids[i] >= 0) ? sids[i] : 0;
                const int     sl  = std::clamp((int) (sid % DSV41_MAX_SLOTS), 0, std::max(0, engine.kv_pool_slots() - 1));
                auto it = std::find_if(spans.begin(), spans.end(),
                                       [sid](const seq_span & sp) { return sp.seq_id == sid; });
                if (it == spans.end()) {
                    seq_span sp;
                    sp.seq_id    = sid;
                    sp.slot_id   = sl;
                    sp.start_pos = (pos_ptr && pos_ptr[i] >= 0) ? pos_ptr[i]
                                                                : (int) std::max<int64_t>(0, slot_tx[(size_t) sl].committed_pos);
                    sp.rows.push_back(i);
                    spans.push_back(std::move(sp));
                } else {
                    it->rows.push_back(i);
                }
                if (tids) {
                    const int p_i = (pos_ptr && pos_ptr[i] >= 0) ? pos_ptr[i] : (int) slot_tokens[(size_t) sl].size();
                    if (p_i == 0) {
                        slot_tokens[(size_t) sl].clear();
                        slot_carry_bf16[(size_t) sl].clear();
                        slot_tx[(size_t) sl].committed_pos = 0;
                        slot_tx[(size_t) sl].carry_pending = false;
                        slot_ngram[(size_t) sl].reset();
                        slot_seed[(size_t) sl] = {};
                        engine.reset_dspark_window_kv(sl, 0);
                        engine.reset_slot_carry(sl);
                    }
                    if ((int) slot_tokens[(size_t) sl].size() <= p_i) {
                        slot_tokens[(size_t) sl].resize((size_t) p_i + 1u, -1);
                    }
                    slot_tokens[(size_t) sl][(size_t) p_i] = tids[i];
                    if (enable_ngram) {
                        slot_ngram[(size_t) sl].observe(tids[i]);
                    }
                }
            }

            // Build lookup from ubatch row -> output slot oi (supports arbitrary multi-seq output rows!).
            std::vector<int> row_to_oi((size_t) n_tok, -1);
            for (int oi = 0; oi < n_pub; ++oi) {
                const int r = out_rows_scratch[(size_t) oi];
                if (r >= 0 && r < n_tok) row_to_oi[(size_t) r] = oi;
            }

            bool any_bat_carry_raw = false;
            bool any_bat_std_raw   = false;
            for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
                if (engine.batched_attn_carry_ready(bi)) any_bat_carry_raw = true;
                if (engine.batched_attn_ready(bi)) any_bat_std_raw = true;
            }
            const bool any_bat_carry = dsv41_zero_replay_carry_enabled() && dsv41_batched_attn_enabled() && any_bat_carry_raw;
            const bool any_bat_std   = dsv41_batched_attn_enabled() && any_bat_std_raw;

            if (spans.size() >= 2) {
                // P0 ZERO-CORRUPTION MULTI-CONCURRENCY (C=2..8):
                // 1) Any sequence with prompt tokens exceeding chunk cap runs non-final prefill chunks solo (up to T=128/256!).
                // 2) Remaining multi-seq steps pack contiguously into ONE T=8/16/32/64 batched pass (strictly <=64 for attention_batched_opt!).
                const bool use_zero_replay = any_bat_carry;
                const bool use_bat_attn    = use_zero_replay || any_bat_std;
                const int  max_grp_rows    = use_bat_attn ? std::min(64, engine.max_batched_bucket_rows(need_logits, use_zero_replay)) : 32;
                const int  max_prefill_b   = use_zero_replay
                    ? std::min(engine.max_loaded_bucket_rows(0), engine.max_batched_bucket_rows(/*need_tails=*/false, true))
                    : std::min(need_logits ? engine.max_tail_bucket_rows(0) : engine.max_loaded_bucket_rows(0), 32);

                struct pending_step {
                    int              slot_id = 0;
                    dsv41_tribucket_step st;
                    std::vector<int> batch_rows;  // exact ubatch row indices for st.valid_tokens
                    int              orig_start_pos = 0;
                };
                std::vector<pending_step>              ready_steps;
                std::vector<std::vector<pending_step>> prefill_waves;
                ready_steps.reserve(spans.size());

                // Multi-slot wave packing for concurrent mid-length prompts (33..128 tok):
                // splitting into 32-tok non-final chunks + >=4-tok final remainder packs 2x32=64 per T=64 pass
                // instead of running 8 solo T=64 passes (~45% faster C=8 TTFT).
                bool pack_mid_prefill = false;
                if (use_zero_replay && use_bat_attn && max_grp_rows >= 64) {
                    int mid_cnt = 0;
                    for (const auto & sp : spans) {
                        const int n_sp = (int) sp.rows.size();
                        if (n_sp > 32 && n_sp <= 128) ++mid_cnt;
                    }
                    pack_mid_prefill = (mid_cnt >= 2);
                }

                for (const auto & sp : spans) {
                    const int  n_sp       = (int) sp.rows.size();
                    const bool wave_split = pack_mid_prefill && n_sp > 32 && n_sp <= 128;
                    const int  sp_prefill = wave_split ? 32 : max_prefill_b;
                    const int  sp_final   = wave_split ? 32 : max_grp_rows;
                    dsv41_tribucket_plan tb_plan = dsv41_plan_tribucket_steps(sp.start_pos, n_sp, context_len,
                                                                              sp_prefill, use_zero_replay, sp_final);
                    // Ensure final wave retains >= DSV41_DSPARK_WIN_SIZE tokens so non-final waves can safely skip tails.
                    if (wave_split && tb_plan.ok && tb_plan.steps.size() >= 2 &&
                        tb_plan.steps.back().valid_tokens < DSV41_DSPARK_WIN_SIZE) {
                        const int need = DSV41_DSPARK_WIN_SIZE - tb_plan.steps.back().valid_tokens;
                        auto &    prev = tb_plan.steps[tb_plan.steps.size() - 2];
                        auto &    last = tb_plan.steps.back();
                        if (prev.valid_tokens > need + 2) {
                            const int shift = (need + 1) & ~1;  // keep even boundary
                            prev.valid_tokens -= shift;
                            last.start_pos    -= shift;
                            last.valid_tokens += shift;
                        }
                    }
                    if (!tb_plan.ok) {
                        std::fprintf(stderr, "[dsv41] ERROR: multiseq tri-bucket plan failed slot=%d pos=%d n=%d\n",
                                     sp.slot_id, sp.start_pos, n_sp);
                        std::fflush(stderr);
                        return GGML_STATUS_FAILED;
                    }
                    int consumed = 0;
                    for (size_t si = 0; si < tb_plan.steps.size(); ++si) {
                        const auto & st = tb_plan.steps[si];
                        std::vector<int> chunk_rows;
                        chunk_rows.reserve((size_t) st.valid_tokens);
                        for (int k = 0; k < st.valid_tokens && consumed + k < n_sp; ++k) {
                            chunk_rows.push_back(sp.rows[(size_t) (consumed + k)]);
                        }
                        if (si + 1 < tb_plan.steps.size()) {
                            if (wave_split && st.replay_tokens == 0 && st.valid_tokens <= 32) {
                                if (prefill_waves.size() <= si) prefill_waves.resize(si + 1);
                                prefill_waves[si].push_back({ sp.slot_id, st, std::move(chunk_rows), sp.start_pos + consumed });
                                consumed += st.valid_tokens;
                                continue;
                            }
                            // Non-final prefill chunk: execute solo on this slot (zero-replay carry_pool when ready!).
                            const bool in_dspark_win = engine.dspark_mtp_ready() &&
                                (st.start_pos + st.replay_tokens + st.valid_tokens > sp.start_pos + n_sp - DSV41_DSPARK_WIN_SIZE);
                            const bool chunk_tails = in_dspark_win || !prefill_skip_tail;
                            if (use_zero_replay && engine.batched_attn_carry_ready(st.bucket_idx)) {
                                if (staged_emb) {
                                    step_emb_scratch.assign((size_t) st.bucket_rows * DSV41_HIDDEN, 0);
                                    for (size_t k = 0; k < chunk_rows.size(); ++k) {
                                        const int br = chunk_rows[k];
                                        if (br < stage_rows) {
                                            std::memcpy(step_emb_scratch.data() + k * DSV41_HIDDEN,
                                                        host_emb_scratch.data() + (size_t) br * DSV41_HIDDEN,
                                                        (size_t) DSV41_HIDDEN * sizeof(uint16_t));
                                        }
                                    }
                                    engine.upload_input_bf16_slot(DSV41_SHARED_BANK, step_emb_scratch.data(), st.bucket_rows, sched.get());
                                }
                                const std::vector<dsv41_batched_seq_item> solo_it = {
                                    { sp.slot_id, st.start_pos, st.valid_tokens, 0 }
                                };
                                if (!engine.prepare_batched_step_state(solo_it, st.bucket_rows, context_len, sched.get(), true) ||
                                    !engine.run_batched_40l_all_ranks(solo_it, st.bucket_idx, *comm, *sched, in_graph_comm, chunk_tails, true)) {
                                    return GGML_STATUS_FAILED;
                                }
                                if (in_dspark_win) {
                                    engine.commit_dspark_main_x(sp.slot_id, DSV41_SHARED_BANK, 0, st.valid_tokens,
                                                                st.start_pos, sched.get());
                                }
                            } else {
                                if (staged_emb) {
                                    step_emb_scratch.assign((size_t) st.bucket_rows * DSV41_HIDDEN, 0);
                                    if (st.replay_tokens == 1) {
                                        fill_carry_row(sp.slot_id, st.start_pos, step_emb_scratch.data());
                                    }
                                    for (size_t k = 0; k < chunk_rows.size(); ++k) {
                                        const int br = chunk_rows[k];
                                        if (br < stage_rows) {
                                            std::memcpy(step_emb_scratch.data() + ((size_t) st.replay_tokens + k) * DSV41_HIDDEN,
                                                        host_emb_scratch.data() + (size_t) br * DSV41_HIDDEN,
                                                        (size_t) DSV41_HIDDEN * sizeof(uint16_t));
                                        }
                                    }
                                    engine.upload_input_bf16_slot(sp.slot_id, step_emb_scratch.data(), st.bucket_rows, sched.get());
                                }
                                if (!engine.prepare_step_state_slot(sp.slot_id, st.start_pos, st.bucket_rows,
                                                                    st.replay_tokens + st.valid_tokens, context_len, sched.get())) {
                                    return GGML_STATUS_FAILED;
                                }
                                if (!engine.run_bucket_40l_all_ranks_slot(sp.slot_id, st.bucket_idx, *comm, *sched, in_graph_comm, chunk_tails)) {
                                    return GGML_STATUS_FAILED;
                                }
                                if (in_dspark_win) {
                                    engine.commit_dspark_main_x(sp.slot_id, sp.slot_id, st.replay_tokens, st.valid_tokens,
                                                                st.start_pos + st.replay_tokens, sched.get());
                                }
                            }
                        } else {
                            ready_steps.push_back({ sp.slot_id, st, std::move(chunk_rows), sp.start_pos + consumed });
                        }
                        consumed += st.valid_tokens;
                    }
                    // Update per-slot tx & carry
                    if (staged_emb && tb_plan.end_carry_pending && !sp.rows.empty() && sp.rows.back() < stage_rows) {
                        slot_carry_bf16[(size_t) sp.slot_id].resize(DSV41_HIDDEN);
                        std::memcpy(slot_carry_bf16[(size_t) sp.slot_id].data(),
                                    host_emb_scratch.data() + (size_t) sp.rows.back() * DSV41_HIDDEN,
                                    (size_t) DSV41_HIDDEN * sizeof(uint16_t));
                    } else if (!tb_plan.end_carry_pending) {
                        slot_carry_bf16[(size_t) sp.slot_id].clear();
                    }
                    slot_tx[(size_t) sp.slot_id].committed_pos = tb_plan.end_pos;
                    slot_tx[(size_t) sp.slot_id].carry_pending = tb_plan.end_carry_pending;
                }

                // Execute batched non-final prefill waves first (2x32=64 per T=64 pass, tails=0).
                for (const auto & wave : prefill_waves) {
                    size_t wi = 0;
                    while (wi < wave.size()) {
                        std::vector<dsv41_batched_seq_item> w_items;
                        std::vector<size_t>                 w_idx;
                        int                                 w_span = 0;
                        while (wi < wave.size()) {
                            const auto & ps  = wave[wi];
                            const int    act = ps.st.valid_tokens;
                            if (!w_items.empty() && (w_span + act > max_grp_rows || (int) w_items.size() >= DSV41_MAX_SLOTS)) break;
                            w_items.push_back({ ps.slot_id, ps.st.start_pos, act, w_span });
                            w_idx.push_back(wi);
                            w_span += act;
                            ++wi;
                        }
                        int w_bi   = (w_span <= 8) ? 0 : (w_span <= 16 ? 1 : (w_span <= 32 ? 2 : 3));
                        int w_rows = DSV41_BUCKET_ROWS[w_bi];
                        if (staged_emb) {
                            step_emb_scratch.assign((size_t) w_rows * DSV41_HIDDEN, 0);
                            for (size_t ii = 0; ii < w_items.size(); ++ii) {
                                const auto & ps   = wave[w_idx[ii]];
                                const int    dst0 = w_items[ii].dst_row_off;
                                for (size_t k = 0; k < ps.batch_rows.size(); ++k) {
                                    const int br   = ps.batch_rows[k];
                                    const int dstR = dst0 + (int) k;
                                    if (br < stage_rows && dstR < w_rows) {
                                        std::memcpy(step_emb_scratch.data() + (size_t) dstR * DSV41_HIDDEN,
                                                    host_emb_scratch.data() + (size_t) br * DSV41_HIDDEN,
                                                    (size_t) DSV41_HIDDEN * sizeof(uint16_t));
                                    }
                                }
                            }
                            engine.upload_input_bf16_slot(DSV41_SHARED_BANK, step_emb_scratch.data(), w_rows, sched.get());
                        }
                        if (!engine.prepare_batched_step_state(w_items, w_rows, context_len, sched.get(), true) ||
                            !engine.run_batched_40l_all_ranks(w_items, w_bi, *comm, *sched,
                                                              in_graph_comm, !prefill_skip_tail, true)) {
                            std::fprintf(stderr, "[dsv41] ERROR: wave batched prefill failed (n_seq=%zu, T=%d)\n",
                                         w_items.size(), w_rows);
                            std::fflush(stderr);
                            return GGML_STATUS_FAILED;
                        }
                    }
                }

                // Batch ready_steps into groups:
                // - When attention_batched_opt(_carry) is enabled & ready, pack ALL active sequences (up to 8) contiguously
                //   into ONE single T=8/16/32/64 pass whenever sum(active_rows) <= max_grp_rows!
                // - Otherwise fall back cleanly to Zero-Copy Isolated-Attn + Shared Batched-MoE.
                const bool zc_align = !use_bat_attn && dsv41_iso_zerocopy_enabled();
                size_t gi = 0;
                while (gi < ready_steps.size()) {
                    std::vector<dsv41_iso_seq_item>     items;
                    std::vector<dsv41_batched_seq_item> b_items;
                    std::vector<size_t>                 group_idx;
                    int                                 total_span = 0;
                    while (gi < ready_steps.size()) {
                        const auto & ps   = ready_steps[gi];
                        const int    act  = ps.st.replay_tokens + ps.st.valid_tokens;
                        const int    step = zc_align ? ps.st.bucket_rows : act;
                        if (!items.empty() && (total_span + step > max_grp_rows || (int) items.size() >= DSV41_MAX_SLOTS)) break;
                        items.push_back({ ps.slot_id, ps.st.bucket_idx, ps.st.bucket_rows, act, total_span });
                        b_items.push_back({ ps.slot_id, ps.st.start_pos, act, total_span });
                        group_idx.push_back(gi);
                        total_span += step;
                        ++gi;
                    }
                    bool group_need_tails = !prefill_skip_tail;
                    if (need_logits) {
                        for (size_t ii = 0; ii < items.size() && !group_need_tails; ++ii) {
                            const auto & ps = ready_steps[group_idx[ii]];
                            for (int br : ps.batch_rows) {
                                if (br >= 0 && br < n_tok && row_to_oi[(size_t) br] >= 0) {
                                    group_need_tails = true;
                                    break;
                                }
                            }
                        }
                    }

                    int moe_bi   = (total_span <= 8) ? 0 : (total_span <= 16 ? 1 : (total_span <= 32 ? 2 : 3));
                    int moe_rows = DSV41_BUCKET_ROWS[moe_bi];
                    auto bat_ok  = [&](int bi) {
                        return use_zero_replay ? engine.batched_attn_carry_ready(bi) : engine.batched_attn_ready(bi);
                    };
                    if (use_bat_attn && total_span <= 6 && bat_ok(DSV41_BUCKET_IDX_T6)) {
                        moe_bi   = DSV41_BUCKET_IDX_T6;
                        moe_rows = 6;
                    }
                    if (use_bat_attn && !bat_ok(moe_bi)) {
                        for (int cbi = moe_bi + 1; cbi <= 3; ++cbi) {
                            if (bat_ok(cbi)) {
                                moe_bi   = cbi;
                                moe_rows = DSV41_BUCKET_ROWS[cbi];
                                break;
                            }
                        }
                    }

                    bool                          did_mega = false;
                    std::vector<vocab_shard_top1> mega_top1;
                    bool                          mega_staged_seed = false;
                    if (use_bat_attn && bat_ok(moe_bi)) {
                        flush_worker_staged_commits();
                        if (staged_emb) {
                            step_emb_scratch.assign((size_t) moe_rows * DSV41_HIDDEN, 0);
                            for (size_t ii = 0; ii < b_items.size(); ++ii) {
                                const auto & ps     = ready_steps[group_idx[ii]];
                                const int    dst0   = b_items[ii].dst_row_off;
                                if (ps.st.replay_tokens == 1 && dst0 < moe_rows) {
                                    fill_carry_row(ps.slot_id, ps.st.start_pos,
                                                   step_emb_scratch.data() + (size_t) dst0 * DSV41_HIDDEN);
                                }
                                for (size_t k = 0; k < ps.batch_rows.size(); ++k) {
                                    const int br   = ps.batch_rows[k];
                                    const int dstR = dst0 + ps.st.replay_tokens + (int) k;
                                    if (br < stage_rows && dstR < moe_rows) {
                                        std::memcpy(step_emb_scratch.data() + (size_t) dstR * DSV41_HIDDEN,
                                                    host_emb_scratch.data() + (size_t) br * DSV41_HIDDEN,
                                                    (size_t) DSV41_HIDDEN * sizeof(uint16_t));
                                    }
                                }
                            }
                        }
                        if (engine.mp_active()) {
                            std::vector<dsv41_mp_seed_stage_desc> s_descs;
                            if (group_need_tails && engine.dspark_mtp_ready()) {
                                bool all_fit = true;
                                for (size_t ii = 0; ii < items.size(); ++ii) {
                                    const auto & ps = ready_steps[group_idx[ii]];
                                    if ((int) ps.batch_rows.size() > DSV41_DSPARK_MTP_ROWS) { all_fit = false; break; }
                                }
                                if (all_fit) {
                                    s_descs.reserve(items.size());
                                    for (size_t ii = 0; ii < items.size(); ++ii) {
                                        const auto & ps = ready_steps[group_idx[ii]];
                                        s_descs.push_back({ ps.slot_id, items[ii].dst_row_off + ps.st.replay_tokens, (int) ps.batch_rows.size() });
                                    }
                                    mega_staged_seed = true;
                                }
                            }
                            if (!engine.run_batched_mega_mp(DSV41_SHARED_BANK,
                                                            staged_emb ? step_emb_scratch.data() : nullptr,
                                                            moe_rows, b_items, moe_bi, context_len,
                                                            in_graph_comm, group_need_tails, use_zero_replay,
                                                            need_logits && group_need_tails, s_descs, mega_top1)) {
                                std::fprintf(stderr, "[dsv41] ERROR: run_batched_mega_mp failed (n_seq=%zu, T=%d, carry=%d)\n",
                                             b_items.size(), moe_rows, use_zero_replay ? 1 : 0);
                                std::fflush(stderr);
                                return GGML_STATUS_FAILED;
                            }
                            did_mega = true;
                        } else {
                            if (staged_emb) {
                                engine.upload_input_bf16_slot(DSV41_SHARED_BANK, step_emb_scratch.data(), moe_rows, sched.get());
                            }
                            if (!engine.prepare_batched_step_state(b_items, moe_rows, context_len, sched.get(), use_zero_replay)) {
                                std::fprintf(stderr, "[dsv41] ERROR: prepare_batched_step_state failed (n_seq=%zu, T=%d, carry=%d)\n",
                                             b_items.size(), moe_rows, use_zero_replay ? 1 : 0);
                                std::fflush(stderr);
                                return GGML_STATUS_FAILED;
                            }
                            if (!engine.run_batched_40l_all_ranks(b_items, moe_bi, *comm, *sched,
                                                                  in_graph_comm, group_need_tails, use_zero_replay)) {
                                std::fprintf(stderr, "[dsv41] ERROR: run_batched_40l_all_ranks failed (n_seq=%zu, T=%d, carry=%d)\n",
                                             b_items.size(), moe_rows, use_zero_replay ? 1 : 0);
                                std::fflush(stderr);
                                return GGML_STATUS_FAILED;
                            }
                        }
                    } else {
                        for (size_t ii = 0; ii < items.size(); ++ii) {
                            const auto & ps = ready_steps[group_idx[ii]];
                            if (staged_emb) {
                                step_emb_scratch.assign((size_t) ps.st.bucket_rows * DSV41_HIDDEN, 0);
                                if (ps.st.replay_tokens == 1) {
                                    fill_carry_row(ps.slot_id, ps.st.start_pos, step_emb_scratch.data());
                                }
                                for (size_t k = 0; k < ps.batch_rows.size(); ++k) {
                                    const int br = ps.batch_rows[k];
                                    if (br < stage_rows) {
                                        std::memcpy(step_emb_scratch.data() + ((size_t) ps.st.replay_tokens + k) * DSV41_HIDDEN,
                                                    host_emb_scratch.data() + (size_t) br * DSV41_HIDDEN,
                                                    (size_t) DSV41_HIDDEN * sizeof(uint16_t));
                                    }
                                }
                                engine.upload_input_bf16_slot(ps.slot_id, step_emb_scratch.data(), ps.st.bucket_rows, sched.get());
                            }
                            if (!engine.prepare_step_state_slot(ps.slot_id, ps.st.start_pos, ps.st.bucket_rows,
                                                                items[ii].active_rows, context_len, sched.get())) {
                                return GGML_STATUS_FAILED;
                            }
                        }
                        if (!engine.run_isolated_attn_batched_moe_40l(items, moe_bi, *comm, *sched,
                                                                      in_graph_comm, group_need_tails)) {
                            std::fprintf(stderr, "[dsv41] ERROR: run_isolated_attn_batched_moe_40l failed (n_seq=%zu, T_moe=%d)\n",
                                         items.size(), moe_rows);
                            std::fflush(stderr);
                            return GGML_STATUS_FAILED;
                        }
                    }

                    // Snapshot DSpark main_x ONCE for this group (already staged in SHM if did_mega && mega_staged_seed!).
                    bool have_seed_snap = false;
                    if (!mega_staged_seed && group_need_tails && engine.dspark_mtp_ready()) {
                        have_seed_snap = engine.snapshot_dspark_main_x(DSV41_SHARED_BANK, moe_rows, group_seed_snap);
                    }

                    // Bulk read back global Top-1 for all rows (already fetched inside RUN_BATCHED_MEGA if did_mega!).
                    if (need_logits && group_need_tails) {
                        std::vector<vocab_shard_top1> all_top1;
                        if (did_mega) {
                            all_top1 = std::move(mega_top1);
                        } else {
                            engine.read_lm_head_top1_all_rows(DSV41_SHARED_BANK, moe_rows, *sched, all_top1);
                        }
                        for (size_t ii = 0; ii < items.size(); ++ii) {
                            const auto & ps = ready_steps[group_idx[ii]];
                            for (size_t k = 0; k < ps.batch_rows.size(); ++k) {
                                const int br = ps.batch_rows[k];
                                const int oi = (br >= 0 && br < n_tok) ? row_to_oi[(size_t) br] : -1;
                                if (oi < 0) continue;
                                const int row_in_moe = std::clamp(items[ii].dst_row_off + ps.st.replay_tokens + (int) k, 0, moe_rows - 1);
                                pub_ids_scratch[(size_t) oi]  = all_top1[(size_t) row_in_moe].id;
                                pub_vals_scratch[(size_t) oi] = all_top1[(size_t) row_in_moe].val;
                            }
                            if (engine.dspark_mtp_ready()) {
                                if (mega_staged_seed) {
                                    auto & sd = slot_seed[(size_t) std::clamp(ps.slot_id, 0, DSV41_MAX_SLOTS - 1)];
                                    sd.src_bank           = DSV41_SHARED_BANK;
                                    sd.row_start          = items[ii].dst_row_off + ps.st.replay_tokens;
                                    sd.n_rows             = (int) ps.batch_rows.size();
                                    sd.base_pos           = ps.orig_start_pos;
                                    sd.pending_commit     = (sd.n_rows > 0);
                                    sd.worker_staged      = (sd.n_rows > 0);
                                    sd.accepted_to_commit = 0;
                                    sd.staged_main_x.clear();
                                } else if (have_seed_snap) {
                                    stage_slot_seed(ps.slot_id, DSV41_SHARED_BANK, group_seed_snap,
                                                    items[ii].dst_row_off + ps.st.replay_tokens,
                                                    (int) ps.batch_rows.size(), ps.orig_start_pos);
                                } else {
                                    slot_seed[(size_t) ps.slot_id] = {
                                        DSV41_SHARED_BANK,
                                        items[ii].dst_row_off + ps.st.replay_tokens,
                                        (int) ps.batch_rows.size(),
                                        ps.orig_start_pos,
                                        true,
                                        {},
                                        false,
                                        0,
                                    };
                                }
                            }
                        }
                        pub_filled = true;
                    }
                    executed_rows  = moe_rows;
                    executed_bank  = DSV41_SHARED_BANK;
                    last_ran_tails = group_need_tails;
                }
            } else {
                // Single-sequence path: when GGML_AXERA_ZERO_REPLAY_CARRY=1 and attention_batched_opt_carry is ready,
                // route C=1 through hardware carry_pool (0 carry_replay on odd steps + T=64 prefill support)!
                // Otherwise fall back cleanly to solo attention_opt on primary_slot.
                const int  primary_slot    = !spans.empty() ? spans[0].slot_id : 0;
                auto &     stx             = slot_tx[(size_t) primary_slot];
                auto &     carry           = slot_carry_bf16[(size_t) primary_slot];
                const int  start_pos       = !spans.empty() ? spans[0].start_pos : (int) std::max<int64_t>(0, stx.committed_pos);
                const bool use_c1_carry    = any_bat_carry;
                int        step_max_b      = use_c1_carry
                    ? std::min(engine.max_loaded_bucket_rows(0), engine.max_batched_bucket_rows(/*need_tails=*/false, true))
                    : engine.max_loaded_bucket_rows(0);
                if (!use_c1_carry && step_max_b > 32 && !engine.has_bucket_attn(dsv41_bucket_index(step_max_b))) {
                    step_max_b = 32;
                }
                const int  final_max_b     = need_logits
                    ? (use_c1_carry ? std::min(64, engine.max_batched_bucket_rows(/*need_tails=*/true, true))
                                    : engine.max_tail_bucket_rows(0))
                    : 0;
                int macro_consumed = 0;
                if (staged_emb && use_c1_carry && engine.macro_prefill_2048_ready()) {
                    const int reserve_tail = need_logits ? 1 : 0;
                    while ((n_tok - macro_consumed) >= 2048 + reserve_tail && ((start_pos + macro_consumed) & 1) == 0) {
                        const uint16_t * emb_ptr = host_emb_scratch.data() + (size_t) macro_consumed * DSV41_HIDDEN;
                        if (!engine.run_macro_prefill_2048_all_ranks_slot(primary_slot, start_pos + macro_consumed,
                                                                          emb_ptr, context_len, *comm, *sched, in_graph_comm)) {
                            std::fprintf(stderr, "[dsv41] ERROR: macro_prefill_2048 failed slot=%d pos=%d\n",
                                         primary_slot, start_pos + macro_consumed);
                            std::fflush(stderr);
                            return GGML_STATUS_FAILED;
                        }
                        macro_consumed += 2048;
                    }
                }
                if (macro_consumed >= n_tok) {
                    stx.committed_pos = start_pos + macro_consumed;
                    stx.carry_pending = false;
                    tx.committed_pos  = stx.committed_pos;
                    tx.carry_pending  = stx.carry_pending;
                    slot_carry_bf16[(size_t) primary_slot].clear();
                    executed_rows  = 2048;
                    executed_bank  = DSV41_SHARED_BANK;
                    last_ran_tails = false;
                } else {
                const int  rem_start_pos   = start_pos + macro_consumed;
                const int  rem_n_tok       = n_tok - macro_consumed;
                const auto tb_plan         = dsv41_plan_tribucket_steps(rem_start_pos, rem_n_tok, context_len, step_max_b, use_c1_carry, final_max_b);
                if (!tb_plan.ok) {
                    std::fprintf(stderr, "[dsv41] ERROR: tri-bucket step out of bounds (slot=%d, pos=%d, n_tok=%d, ctx=%d, max_b=%d)\n",
                                 primary_slot, start_pos, n_tok, context_len, step_max_b);
                    std::fflush(stderr);
                    return GGML_STATUS_FAILED;
                }
                int consumed = macro_consumed;
                for (auto st : tb_plan.steps) {
                    if (use_c1_carry && st.bucket_rows == 8 && st.replay_tokens == 0) {
                        if (st.valid_tokens == 1 && engine.batched_attn_carry_ready(DSV41_BUCKET_IDX_T1)) {
                            st.bucket_rows = 1;
                            st.bucket_idx  = DSV41_BUCKET_IDX_T1;
                        } else if (st.valid_tokens <= 6 && engine.batched_attn_carry_ready(DSV41_BUCKET_IDX_T6)) {
                            st.bucket_rows = 6;
                            st.bucket_idx  = DSV41_BUCKET_IDX_T6;
                        }
                    }
                    const bool step_use_carry = use_c1_carry && engine.batched_attn_carry_ready(st.bucket_idx);
                    const int  exec_bank      = step_use_carry ? DSV41_SHARED_BANK : primary_slot;
                    if (staged_emb) {
                        const size_t bucket_elems = (size_t) st.bucket_rows * DSV41_HIDDEN;
                        step_emb_scratch.assign(bucket_elems, 0);
                        if (st.replay_tokens == 1) {
                            fill_carry_row(primary_slot, st.start_pos, step_emb_scratch.data());
                        }
                        const int copy_rows = std::min(st.valid_tokens, std::max(0, stage_rows - consumed));
                        if (copy_rows > 0) {
                            std::memcpy(step_emb_scratch.data() + (size_t) st.replay_tokens * DSV41_HIDDEN,
                                        host_emb_scratch.data() + (size_t) consumed * DSV41_HIDDEN,
                                        (size_t) copy_rows * DSV41_HIDDEN * sizeof(uint16_t));
                        }
                    }
                    bool chunk_has_out = false;
                    if (need_logits) {
                        for (int orow : out_rows_scratch) {
                            if (orow >= consumed && orow < consumed + st.valid_tokens) {
                                chunk_has_out = true;
                                break;
                            }
                        }
                    }
                    const bool in_dspark_win = engine.dspark_mtp_ready() && st.bucket_rows <= 64 &&
                        (st.start_pos + st.replay_tokens + st.valid_tokens > start_pos + n_tok - DSV41_DSPARK_WIN_SIZE);
                    const bool run_tails = (need_logits && (st.is_final_chunk || chunk_has_out)) || in_dspark_win || !prefill_skip_tail;

                    bool                          solo_did_mega    = false;
                    bool                          solo_mega_staged = false;
                    std::vector<vocab_shard_top1> solo_mega_top1;
                    flush_worker_staged_commits(primary_slot);

                    if (step_use_carry && engine.mp_active()) {
                        const std::vector<dsv41_batched_seq_item> solo_it = {
                            { primary_slot, st.start_pos, st.valid_tokens, 0 }
                        };
                        std::vector<dsv41_mp_seed_stage_desc> s_descs;
                        if (in_dspark_win && run_tails && st.is_final_chunk &&
                            n_tok <= DSV41_DSPARK_BLOCK_SIZE + 1 && st.valid_tokens <= DSV41_DSPARK_MTP_ROWS) {
                            s_descs.push_back({ primary_slot, st.replay_tokens, st.valid_tokens });
                            solo_mega_staged = true;
                        }
                        if (!engine.run_batched_mega_mp(exec_bank,
                                                        staged_emb ? step_emb_scratch.data() : nullptr,
                                                        st.bucket_rows, solo_it, st.bucket_idx, context_len,
                                                        in_graph_comm, run_tails, true,
                                                        need_logits && chunk_has_out && run_tails,
                                                        s_descs, solo_mega_top1)) {
                            std::fprintf(stderr,
                                         "[dsv41] ERROR: zero-replay C=1 run_batched_mega_mp failed (slot=%d, pos=%d, T=%d, bi=%d, tails=%d)\n",
                                         primary_slot, st.start_pos, st.bucket_rows, st.bucket_idx, run_tails ? 1 : 0);
                            std::fflush(stderr);
                            return GGML_STATUS_FAILED;
                        }
                        solo_did_mega = true;
                    } else {
                        if (staged_emb) {
                            engine.upload_input_bf16_slot(exec_bank, step_emb_scratch.data(), st.bucket_rows, sched.get());
                        }
                        if (step_use_carry) {
                            const std::vector<dsv41_batched_seq_item> solo_it = {
                                { primary_slot, st.start_pos, st.valid_tokens, 0 }
                            };
                            if (!engine.prepare_batched_step_state(solo_it, st.bucket_rows, context_len, sched.get(), true) ||
                                !engine.run_batched_40l_all_ranks(solo_it, st.bucket_idx, *comm, *sched, in_graph_comm, run_tails, true)) {
                                std::fprintf(stderr,
                                             "[dsv41] ERROR: zero-replay C=1 batched40l failed (slot=%d, pos=%d, T=%d, bi=%d, tails=%d)\n",
                                             primary_slot, st.start_pos, st.bucket_rows, st.bucket_idx, run_tails ? 1 : 0);
                                std::fflush(stderr);
                                return GGML_STATUS_FAILED;
                            }
                        } else {
                            if (!engine.prepare_step_state_slot(primary_slot, st.start_pos, st.bucket_rows,
                                                                st.replay_tokens + st.valid_tokens, context_len, sched.get())) {
                                std::fprintf(stderr, "[dsv41] ERROR: prepare_step_state_slot failed (slot=%d, pos=%d, T=%d)\n",
                                             primary_slot, st.start_pos, st.bucket_rows);
                                std::fflush(stderr);
                                return GGML_STATUS_FAILED;
                            }
                            if (!engine.run_bucket_40l_all_ranks_slot(primary_slot, st.bucket_idx, *comm, *sched, in_graph_comm, run_tails)) {
                                std::fprintf(stderr,
                                             "[dsv41] ERROR: run_bucket_40l_all_ranks_slot failed (slot=%d, pos=%d, T=%d, bi=%d, tails=%d)\n",
                                             primary_slot, st.start_pos, st.bucket_rows, st.bucket_idx, run_tails ? 1 : 0);
                                std::fflush(stderr);
                                return GGML_STATUS_FAILED;
                            }
                        }
                    }
                    if (need_logits && chunk_has_out && run_tails) {
                        std::vector<vocab_shard_top1> all_top1;
                        if (solo_did_mega) {
                            all_top1 = std::move(solo_mega_top1);
                        } else {
                            engine.read_lm_head_top1_all_rows(exec_bank, st.bucket_rows, *sched, all_top1);
                        }
                        for (int oi = 0; oi < n_pub; ++oi) {
                            const int orow = out_rows_scratch[(size_t) oi];
                            if (orow >= consumed && orow < consumed + st.valid_tokens) {
                                const int row_in_bucket = std::clamp(orow - consumed + st.replay_tokens, 0, st.bucket_rows - 1);
                                pub_ids_scratch[(size_t) oi]  = all_top1[(size_t) row_in_bucket].id;
                                pub_vals_scratch[(size_t) oi] = all_top1[(size_t) row_in_bucket].val;
                                pub_filled                    = true;
                            }
                        }
                    }
                    if (in_dspark_win && run_tails) {
                        if (!st.is_final_chunk || n_tok > DSV41_DSPARK_BLOCK_SIZE + 1) {
                            // Prefill chunk within last 128 tokens: commit main_x immediately to DSpark window KV.
                            engine.commit_dspark_main_x(primary_slot, exec_bank, st.replay_tokens, st.valid_tokens,
                                                        st.start_pos + st.replay_tokens, sched.get());
                            slot_seed[(size_t) primary_slot].pending_commit = false;
                            slot_seed[(size_t) primary_slot].worker_staged  = false;
                        } else if (solo_mega_staged) {
                            auto & sd = slot_seed[(size_t) std::clamp(primary_slot, 0, DSV41_MAX_SLOTS - 1)];
                            sd.src_bank           = exec_bank;
                            sd.row_start          = st.replay_tokens;
                            sd.n_rows             = st.valid_tokens;
                            sd.base_pos           = st.start_pos + st.replay_tokens;
                            sd.pending_commit     = (st.valid_tokens > 0);
                            sd.worker_staged      = (st.valid_tokens > 0);
                            sd.accepted_to_commit = 0;
                            sd.staged_main_x.clear();
                        } else {
                            // Decode / verify chunk: snapshot main_x into per-slot isolated buffer until on_accept()!
                            if (engine.snapshot_dspark_main_x(exec_bank, st.bucket_rows, group_seed_snap)) {
                                stage_slot_seed(primary_slot, exec_bank, group_seed_snap,
                                                st.replay_tokens, st.valid_tokens, st.start_pos + st.replay_tokens);
                            } else {
                                slot_seed[(size_t) primary_slot] = {
                                    exec_bank,
                                    st.replay_tokens,
                                    st.valid_tokens,
                                    st.start_pos + st.replay_tokens,
                                    true,
                                    {},
                                    false,
                                    0,
                                };
                            }
                        }
                    }
                    last_ran_tails     = run_tails;
                    last_step_tok_base = consumed;
                    last_step_replay   = st.replay_tokens;
                    executed_rows      = st.bucket_rows;
                    executed_bank      = exec_bank;
                    consumed          += st.valid_tokens;
                }
                if (staged_emb && tb_plan.end_carry_pending && stage_rows > 0) {
                    carry.resize(DSV41_HIDDEN);
                    std::memcpy(carry.data(),
                                host_emb_scratch.data() + (size_t) (stage_rows - 1) * DSV41_HIDDEN,
                                (size_t) DSV41_HIDDEN * sizeof(uint16_t));
                } else if (!tb_plan.end_carry_pending) {
                    carry.clear();
                }
                stx.committed_pos = tb_plan.end_pos;
                stx.carry_pending = tb_plan.end_carry_pending;
                tx.committed_pos  = stx.committed_pos;
                tx.carry_pending  = stx.carry_pending;
                }
            }
        } else {
            std::vector<dsv41_req_desc> batch_reqs;
            if (axera_n_seq_max() > 1) {
                if (const int32_t * sids = axera_ubatch_seq_ids(n_tok)) {
                    for (int i = 0; i < n_tok; ++i) {
                        const int32_t sid = sids[i];
                        auto it = std::find_if(batch_reqs.begin(), batch_reqs.end(),
                                               [sid](const dsv41_req_desc & r) { return r.seq_id == sid; });
                        if (it == batch_reqs.end()) {
                            batch_reqs.push_back({ sid, 1, 0 });
                        } else {
                            it->n_tokens += 1;
                        }
                    }
                }
            }

            if (batch_reqs.size() >= 2 && comm->world() > 1) {
                const bool   run_draft = enable_dspark && (batch_reqs[0].n_tokens >= 2);
                const bool   use_pp    = (batch_reqs.size() >= 4) && ((batch_reqs.size() & 1u) == 0);
                if (use_pp) {
                    const int      mb_tok = std::max(1, n_tok / 2);
                    dsv41_step_ops ops    = engine.make_replicated_decode_ops(mb_tok, in_graph_comm);
                    dsv41_execute_pingpong_decode(*comm, *sched, /*n_microbatches=*/2, mb_tok, DSV41_HIDDEN, ops, run_draft);
                } else {
                    const dsv41_batch_plan bp  = slots->build_batch_plan(batch_reqs, run_draft);
                    dsv41_step_ops         ops = engine.make_dp4_step_ops(bp, in_graph_comm);
                    dsv41_execute_dp4_step(*comm, *sched, bp, DSV41_HIDDEN, ops, run_draft);
                }
                for (const auto & r : batch_reqs) {
                    if (auto * entry = slots->find(r.seq_id)) {
                        entry->tx.commit_verify(1, r.n_tokens);
                        entry->ctx_len = entry->tx.committed_pos;
                    }
                }
            } else if (n_tok > DSV41_DSPARK_BLOCK_SIZE) {
                const dsv41_ced_plan plan = dsv41_plan_prefill(n_tok, enable_ced, DSV41_CED_REPLAY_ROWS);
                dsv41_step_ops       ops  = engine.make_step_ops(/*is_prefill=*/true, wave_rows, in_graph_comm);
                dsv41_execute_prefill(*comm, *sched, plan, wave_rows, DSV41_HIDDEN, ops);
                tx.committed_pos += n_tok;
                tx.carry_pending  = ((tx.committed_pos & 1) != 0);
            } else {
                const bool     run_draft = enable_dspark && tx.dspark_active && (n_tok == 4 || n_tok == 5);
                const bool     use_rep   = (n_tok <= 16);
                dsv41_step_ops ops       = use_rep
                    ? engine.make_replicated_decode_ops(n_tok, in_graph_comm)
                    : engine.make_step_ops(/*is_prefill=*/false, n_tok, in_graph_comm);
                dsv41_execute_verify_step(*comm, *sched, n_tok, DSV41_HIDDEN, ops, run_draft);
                if (run_draft) {
                    sched->run_ranks([&](int rank) { engine.run_dspark_seed(rank, n_tok); });
                }
                tx.commit_verify(1, n_tok);
            }
        }

        // Intermediate chunked prefill batch (no logits requested): skip LM-Head & D2H readback completely!
        if (!need_logits && prefill_skip_tail) {
            if (!engine.mp_active()) engine.runtime().sync_all();
            return GGML_STATUS_SUCCESS;
        }

        // Fallback top-1 collection when not already collected per-chunk / per-group above.
        if (!pub_filled) {
            for (int oi = 0; oi < n_pub; ++oi) {
                const int row_in_bucket = std::clamp(out_rows_scratch[(size_t) oi] - last_step_tok_base + last_step_replay, 0, std::max(0, executed_rows - 1));
                sched->run_ranks([&](int rank) {
                    rank_top1[(size_t) rank] = (use_tribucket && last_ran_tails)
                        ? engine.read_lm_head_top1_bank(rank, executed_bank, executed_rows, row_in_bucket)
                        : engine.run_lm_head_top1(rank, executed_rows, row_in_bucket);
                });
                const vocab_shard_top1 best   = dsv41_reduce_vocab_top1(rank_top1.data(), comm->world());
                pub_ids_scratch[(size_t) oi]  = best.id;
                pub_vals_scratch[(size_t) oi] = best.val;
            }
        }

        if (logits && logits->data && logits->type == GGML_TYPE_F32) {
            const int32_t vocab     = (int32_t) logits->ne[0];
            const size_t  row_bytes = (size_t) logits->nb[1];
            for (int oi = 0; oi < n_pub; ++oi) {
                if (pub_ids_scratch[(size_t) oi] < 0 || pub_ids_scratch[(size_t) oi] >= vocab) {
                    pub_ids_scratch[(size_t) oi] = 0;
                }
                if (!std::isfinite(pub_vals_scratch[(size_t) oi])) {
                    pub_vals_scratch[(size_t) oi] = 0.0f;
                }
            }
            (void) argmax_publish(pub_ids_scratch.data(), pub_vals_scratch.data(),
                                  n_pub, logits->data, row_bytes);
            for (int oi = 0; oi < n_pub && oi < (int) logits->ne[1]; ++oi) {
                float * dst_row = reinterpret_cast<float *>(static_cast<char *>(logits->data) + (size_t) oi * row_bytes);
                dsv41_write_output_logits_row(dst_row, vocab, pub_ids_scratch[(size_t) oi],
                                              pub_vals_scratch[(size_t) oi], /*clear_background=*/true);
            }
        }

        if (!engine.mp_active()) engine.runtime().sync_all();
        return GGML_STATUS_SUCCESS;
    }

    size_t state_size(uint32_t) const override {
        return sizeof(int64_t) * 2 + sizeof(int32_t) * 2;
    }

    size_t state_write(void * dst, size_t size, uint32_t flags) override {
        const size_t need = state_size(flags);
        if (size < need) return 0;
        uint8_t *     out   = static_cast<uint8_t *>(dst);
        const int64_t pos   = tx.committed_pos;
        const int64_t carry = tx.carry_pending ? 1 : 0;
        const int32_t w     = comm->world();
        const int32_t act   = tx.dspark_active ? 1 : 0;
        std::memcpy(out,      &pos,   sizeof(pos));
        std::memcpy(out + 8,  &carry, sizeof(carry));
        std::memcpy(out + 16, &w,     sizeof(w));
        std::memcpy(out + 20, &act,   sizeof(act));
        return need;
    }

    size_t state_read(const void * src, size_t size, uint32_t flags) override {
        const size_t need = state_size(flags);
        if (size < need) return 0;
        const uint8_t * in = static_cast<const uint8_t *>(src);
        int64_t pos = 0, carry = 0;
        int32_t w = 1, act = 1;
        std::memcpy(&pos,   in,      sizeof(pos));
        std::memcpy(&carry, in + 8,  sizeof(carry));
        std::memcpy(&w,     in + 16, sizeof(w));
        std::memcpy(&act,   in + 20, sizeof(act));
        tx.committed_pos = pos;
        tx.carry_pending = (carry != 0);
        tx.dspark_active = (act != 0);
        (void) w;
        return need;
    }

    void state_commit(int64_t n_cells) override {
        tx.committed_pos = n_cells;
        tx.carry_pending = ((n_cells & 1) != 0);
    }
};

}  // namespace

std::shared_ptr<model> make_deepseek_v4_1_flash(const manifest & m) {
    return std::make_shared<dsv41_flash_model>(m);
}

}  // namespace axera
