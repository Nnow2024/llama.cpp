#include "dsv41_engine.h"
#include "dsv41_mp.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <thread>
#include <fcntl.h>
#include <unistd.h>

namespace axera {

namespace {

std::string join_path(const std::string & a, const std::string & b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    if (a.back() == '/') return a + b;
    return a + "/" + b;
}

inline void * slab_ptr_off(void * base, size_t off) {
    return base ? static_cast<uint8_t *>(base) + off : nullptr;
}

inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

// Deterministic 256B-aligned packed layout for all dynamic per-step batched attention/MoE metadata.
// Deduplicates positions/swa_* across ratios {0,1,2} and RoPE cos/sin across ratios {1,2}.
struct dsv41_meta_slab_layout {
    size_t valid_mask      = 0;
    size_t positions       = 0;
    size_t swa_base        = 0;
    size_t swa_write_dest  = 0;
    size_t cos0            = 0;
    size_t sin0            = 0;
    size_t cos12           = 0;
    size_t sin12           = 0;
    size_t main_base[2]       = {};
    size_t valid_lengths[2]   = {};
    size_t block_counts[2]    = {};
    size_t pair_a_idx[2]      = {};
    size_t pair_b_idx[2]      = {};
    size_t main_write_dest[2] = {};
    size_t ccos[2]            = {};
    size_t csin[2]            = {};
    size_t total_bytes        = 0;

    static dsv41_meta_slab_layout make(int rows) {
        dsv41_meta_slab_layout l;
        const size_t t_u8  = align256(std::max<size_t>(1u, (size_t) rows));
        const size_t t_i32 = align256((size_t) std::max(1, rows) * sizeof(int32_t));
        const size_t t_rot = align256((size_t) std::max(1, rows) * 32u * sizeof(float));
        size_t cur = 0;
        auto take = [&](size_t sz) -> size_t {
            const size_t off = cur;
            cur += sz;
            return off;
        };
        l.valid_mask     = take(t_u8);
        l.positions      = take(t_i32);
        l.swa_base       = take(t_i32);
        l.swa_write_dest = take(t_i32);
        l.cos0           = take(t_rot);
        l.sin0           = take(t_rot);
        l.cos12          = take(t_rot);
        l.sin12          = take(t_rot);
        for (int k = 0; k < 2; ++k) {
            l.main_base[k]       = take(t_i32);
            l.valid_lengths[k]   = take(t_i32);
            l.block_counts[k]    = take(t_i32);
            l.pair_a_idx[k]      = take(t_i32);
            l.pair_b_idx[k]      = take(t_i32);
            l.main_write_dest[k] = take(t_i32);
            l.ccos[k]            = take(t_rot);
            l.csin[k]            = take(t_rot);
        }
        l.total_bytes = cur;
        return l;
    }
};

// Deterministic 256B-aligned packed layout for dynamic DSpark MTP inputs (1 async DMA H2D/step).
struct dsv41_mtp_input_slab_layout {
    size_t residual = 0;
    size_t valid_mask = 0;
    size_t cos = 0;
    size_t sin = 0;
    size_t window_kv[DSV41_DSPARK_MTP_STAGES]    = {};
    size_t window_valid[DSV41_DSPARK_MTP_STAGES] = {};
    size_t total_bytes = 0;

    static dsv41_mtp_input_slab_layout make(int rows, int max_seqs, int hidden) {
        dsv41_mtp_input_slab_layout l;
        const size_t res_b  = align256((size_t) rows * DSV41_HC_STREAMS * (size_t) hidden * sizeof(uint16_t));
        const size_t vm_b   = align256(std::max<size_t>(1u, (size_t) rows));
        const size_t rot_b  = align256((size_t) rows * 32u * sizeof(float));
        const size_t wkv_b  = align256((size_t) max_seqs * (size_t) DSV41_DSPARK_WIN_SIZE * 512u * sizeof(uint16_t));
        const size_t wval_b = align256((size_t) max_seqs * (size_t) DSV41_DSPARK_WIN_SIZE);
        size_t cur = 0;
        auto take = [&](size_t sz) -> size_t {
            const size_t off = cur;
            cur += sz;
            return off;
        };
        l.residual   = take(res_b);
        l.valid_mask = take(vm_b);
        l.cos        = take(rot_b);
        l.sin        = take(rot_b);
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            l.window_kv[st]    = take(wkv_b);
            l.window_valid[st] = take(wval_b);
        }
        l.total_bytes = cur;
        return l;
    }
};

}  // namespace

dsv41_engine_config dsv41_engine_config_from_aot_manifest(const dsv41_aot_manifest & aot,
                                                          const std::string &        cache_dir,
                                                          int                        world,
                                                          bool                       prefer_axcl) {
    dsv41_engine_config cfg;
    cfg.world             = std::max(1, world);
    cfg.dir               = cache_dir;
    cfg.prefer_axcl       = prefer_axcl;
    cfg.enable_tribucket  = dsv41_tribucket_enabled();
    cfg.lm_head_fmt       = dsv41_resolve_lm_head_fmt_from_env();
    cfg.precision         = dsv41_resolve_precision_from_env();
    cfg.role_files        = aot.shared_roles;
    cfg.has_neulink_fused = aot.has_neulink_fused;
    cfg.role_neulink_meta = aot.shared_neulink_meta;
    cfg.rank_role_files.resize((size_t) cfg.world);
    cfg.rank_role_neulink_meta.resize((size_t) cfg.world);
    for (int r = 0; r < cfg.world; ++r) {
        if (r < (int) aot.rank_roles.size()) {
            cfg.rank_role_files[(size_t) r] = aot.rank_roles[(size_t) r];
        }
        if (r < (int) aot.rank_neulink_meta.size()) {
            cfg.rank_role_neulink_meta[(size_t) r] = aot.rank_neulink_meta[(size_t) r];
        }
    }
    return cfg;
}

dsv41_engram_hot_cache::dsv41_engram_hot_cache(size_t capacity_pow2, size_t row_elems)
    : row_elems_(row_elems) {
    size_t cap = 64;
    while (cap < capacity_pow2) cap <<= 1;
    mask_ = cap - 1;
    tags_.assign(cap, 0);
    valid_.assign(cap, 0);
    data_.assign(cap * row_elems_, 0);
}

const uint16_t * dsv41_engram_hot_cache::lookup(uint64_t key) {
    const size_t idx = (size_t) (key * 11400714819323198485ULL) & mask_;
    if (valid_[idx] && tags_[idx] == key) {
        ++hits_;
        return data_.data() + idx * row_elems_;
    }
    ++misses_;
    return nullptr;
}

void dsv41_engram_hot_cache::insert(uint64_t key, const uint16_t * row_bf16) {
    const size_t idx = (size_t) (key * 11400714819323198485ULL) & mask_;
    tags_[idx]  = key;
    valid_[idx] = 1;
    std::memcpy(data_.data() + idx * row_elems_, row_bf16, row_elems_ * sizeof(uint16_t));
}

dsv41_rank_engine::dsv41_rank_engine() = default;

dsv41_rank_engine::~dsv41_rank_engine() {
    release();
}

bool dsv41_rank_engine::init_runtime_only(const dsv41_engine_config & cfg) {
    release();
    cfg_ = cfg;
    if (cfg_.world <= 0) cfg_.world = 1;
    if (cfg_.hidden <= 0) cfg_.hidden = DSV41_HIDDEN;
    if (cfg_.vocab_size <= 0) cfg_.vocab_size = 129280;
    use_tribucket_ = cfg_.enable_tribucket && dsv41_tribucket_enabled();

    if (!rt_.init(cfg_.world, cfg_.prefer_axcl && (cfg_.world > 1 || is_mp_worker()), cfg_.device_ids)) {
        return false;
    }
    if (cfg_.world > 1 && rt_.kind() == mc_backend_kind::AXCL && !is_mp_worker() && !cfg_.has_neulink_fused) {
        if (!rt_.init_ccl_inproc()) {
            std::fprintf(stderr, "[dsv41] WARN: init_ccl_inproc failed; falling back to host AllReduce\n");
        }
    }

    kernels_.resize(cfg_.world);
    for (int s = 0; s <= DSV41_SHARED_BANK; ++s) {
        bufs_[(size_t) s].assign(cfg_.world, {});
        slot_bucket_plans_[(size_t) s].assign(cfg_.world, {});
    }
    kv_all_.assign(cfg_.world, {});
    kv_pools_.assign(cfg_.world, {});
    slot_verify_carry_.assign(cfg_.world, {});
    slot_carry_state_.fill({});
    batched_plans_.assign(cfg_.world, {});
    weights_.clear();
    weights_.resize(cfg_.world);
    mtp_bufs_.assign(cfg_.world, {});
    mtp_plans_.assign(cfg_.world, {});
    mtp_bat_bufs_.assign(cfg_.world, {});
    mtp_bat_plans_.assign(cfg_.world, {});
    mtp_bat8_bufs_.assign(cfg_.world, {});
    mtp_bat8_plans_.assign(cfg_.world, {});
    mtp_logits_host_.assign(cfg_.world, {});
    mtp_bat_logits_host_.assign(cfg_.world, {});
    mtp_bat8_logits_host_.assign(cfg_.world, {});
    for (int sl = 0; sl < DSV41_MAX_SLOTS; ++sl) {
        for (int ln = 0; ln < 4; ++ln) {
            iso_lane_attn_plans_[(size_t) sl][(size_t) ln].assign((size_t) cfg_.world, {});
        }
        mtp_win_pos_host_[(size_t) sl].fill(-1);
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            mtp_win_kv_host_[(size_t) sl][(size_t) st].assign((size_t) DSV41_DSPARK_WIN_SIZE * 512u, 0);
            mtp_win_val_host_[(size_t) sl][(size_t) st].assign((size_t) DSV41_DSPARK_WIN_SIZE, 0);
        }
    }
    ar_host_buf_.assign(cfg_.world, {});
    ar_host_pinned_.assign(cfg_.world, nullptr);
    ar_host_pinned_bytes_.assign(cfg_.world, 0);
    neulink_dummy_io_.assign(cfg_.world, {});
    active_slot_  = 0;
    max_kv_slots_ = 1;
    return true;
}

bool dsv41_rank_engine::load_all_kernels() {
    auto lookup_nl_meta = [&](int r, const std::string & role) -> const dsv41_neulink_patch_meta * {
        if (r < (int) cfg_.rank_role_neulink_meta.size()) {
            const auto & rm = cfg_.rank_role_neulink_meta[(size_t) r];
            auto it = rm.find(role);
            if (it != rm.end() && it->second.neulink_fused) return &it->second;
        }
        auto it = cfg_.role_neulink_meta.find(role);
        if (it != cfg_.role_neulink_meta.end() && it->second.neulink_fused) return &it->second;
        return nullptr;
    };

    auto load_one_role = [&](int r, const std::string & rank_dir, const std::string & role, const std::string & file) -> bool {
        const std::string full_path = join_path(rank_dir, file);
        const auto *      nl_meta   = lookup_nl_meta(r, role);
        mc_kernel_handle  h;
        if (nl_meta && nl_meta->neulink_fused) {
            if (!rt_.shmem_active()) {
                std::fprintf(stderr, "[dsv41] ERROR: fused role '%s' requires active AXSHMEM domain\n", role.c_str());
                return false;
            }
            const bool is_both_slot = (nl_meta->sym_slot == "both") || (nl_meta->parity == "both");
            const bool is_moe_slot  = !is_both_slot && ((nl_meta->sym_slot == "moe") ||
                                      (nl_meta->sym_slot.empty() && nl_meta->parity == "odd"));
            std::ifstream in(full_path, std::ios::binary | std::ios::ate);
            if (in.good()) {
                const std::streamsize sz = in.tellg();
                if (sz <= 0) {
                    std::fprintf(stderr, "[dsv41] ERROR: empty template axmodel '%s'\n", full_path.c_str());
                    return false;
                }
                in.seekg(0, std::ios::beg);
                std::vector<uint8_t> blob(static_cast<size_t>(sz));
                if (!in.read(reinterpret_cast<char *>(blob.data()), sz)) {
                    std::fprintf(stderr, "[dsv41] ERROR: failed reading template '%s'\n", full_path.c_str());
                    return false;
                }
                if (nl_meta->patch_table.empty()) {
                    std::fprintf(stderr, "[dsv41] ERROR: missing patch_table for fused role '%s'\n", role.c_str());
                    return false;
                }
                const std::string table_path = join_path(rank_dir, nl_meta->patch_table);
                std::ifstream tf(table_path);
                if (!tf.good()) {
                    std::fprintf(stderr, "[dsv41] ERROR: failed opening patch_table '%s'\n", table_path.c_str());
                    return false;
                }
                std::ostringstream toss;
                toss << tf.rdbuf();
                const bool patch_ok = is_both_slot
                    ? patch_neulink_axmodel_blob(blob, toss.str(), shard_rank(r),
                                                 rt_.shmem_patch_addrs(false), 56, &rt_.shmem_patch_addrs(true))
                    : patch_neulink_axmodel_blob(blob, toss.str(), shard_rank(r),
                                                 rt_.shmem_patch_addrs(is_moe_slot), 36);
                if (!patch_ok) {
                    std::fprintf(stderr, "[dsv41] ERROR: SET_IMM patch failed rank=%d role='%s' table='%s'\n",
                                 shard_rank(r), role.c_str(), table_path.c_str());
                    return false;
                }
                if (!rt_.load_kernel_from_mem(r, role, full_path, blob.data(), blob.size(), /*neulink_fused=*/true, h)) {
                    return false;
                }
            } else if (rt_.kind() == mc_backend_kind::HOST_SIM) {
                static const uint8_t kSimBlob[4] = { 1, 2, 3, 4 };
                if (!rt_.load_kernel_from_mem(r, role, full_path, kSimBlob, sizeof(kSimBlob), /*neulink_fused=*/true, h)) {
                    return false;
                }
            } else {
                std::fprintf(stderr, "[dsv41] ERROR: failed opening fused template '%s'\n", full_path.c_str());
                return false;
            }
            kernels_[r][role] = std::move(h);
            return true;
        }
        if (rt_.load_kernel(r, role, full_path, h)) {
            kernels_[r][role] = std::move(h);
        }
        return true;
    };

    for (int r = 0; r < cfg_.world; ++r) {
        const std::string rank_dir =
            (r < (int) cfg_.rank_dirs.size() && !cfg_.rank_dirs[r].empty())
                ? join_path(cfg_.dir, cfg_.rank_dirs[r])
                : cfg_.dir;
        for (const auto & [role, file] : cfg_.role_files) {
            if (!load_one_role(r, rank_dir, role, file)) return false;
        }
        if (r < (int) cfg_.rank_role_files.size()) {
            for (const auto & [role, file] : cfg_.rank_role_files[(size_t) r]) {
                if (!load_one_role(r, rank_dir, role, file)) return false;
            }
        }
    }

    rebuild_dispatch_table();
    ready_ = true;
    return true;
}

bool dsv41_rank_engine::init(const dsv41_engine_config & cfg) {
    if (!init_runtime_only(cfg)) return false;
    return load_all_kernels();
}

bool dsv41_rank_engine::init_mp(const dsv41_engine_config & cfg,
                                const std::string &         aot_path,
                                const std::string &         ckpt_dir) {
    release();
    cfg_ = cfg;
    mp_  = std::make_unique<dsv41_mp_coordinator>();
    if (!mp_->spawn_and_init(cfg_, aot_path, ckpt_dir)) {
        mp_.reset();
        return false;
    }
    ready_ = true;
    return true;
}

bool dsv41_rank_engine::init_mp_ccl(uint8_t root_buf[4096], const std::function<void()> & barrier) {
    if (!ready_ || !is_mp_worker()) return false;
    return rt_.init_ccl_mp_from_root(cfg_.global_rank, shard_world(), root_buf, barrier);
}

bool dsv41_rank_engine::init_mp_shmem(uint8_t                       uid_buf[128],
                                      const std::string &           shm_ar_name,
                                      const std::function<void()> & barrier) {
    if (!rt_.initialized() || !is_mp_worker()) return false;
    return rt_.init_shmem_mp_from_uid(cfg_.global_rank, shard_world(), uid_buf, shm_ar_name, barrier);
}

bool dsv41_rank_engine::mp_active() const {
    return mp_ != nullptr && mp_->active();
}

bool dsv41_rank_engine::neulink_fused_active() const {
    if (mp_active()) return mp_->caps().neulink_fused_active != 0;
    return rt_.shmem_active();
}

int dsv41_rank_engine::kv_pool_slots() const {
    if (mp_active()) return mp_->caps().kv_pool_slots;
    return max_kv_slots_;
}

bool dsv41_rank_engine::has_bucket_attn(int bucket_idx) const {
    if (bucket_idx < 0 || bucket_idx >= DSV41_NUM_BUCKETS) return false;
    if (mp_active()) return mp_->caps().has_bucket_attn[bucket_idx] != 0;
    return resolve_bucket_attn(0, DSV41_BUCKET_ROWS[bucket_idx], 0) != nullptr;
}

void dsv41_rank_engine::rebuild_dispatch_table() {
    resolved_.assign(cfg_.world, {});
    for (int r = 0; r < cfg_.world; ++r) {
        auto & t = resolved_[r];
        for (int l = 0; l < DSV41_LAYERS; ++l) {
            const std::string pfx = dsv41_layer_role_prefix(dsv41_describe_layer(l).mode);
            const auto * ver4     = find_kernel(r, pfx + "_ver4");
            const auto * pre      = find_kernel(r, pfx + "_pre");
            const auto * vtp4     = find_kernel(r, pfx + "_ver_tp4");
            const auto * ptp4     = find_kernel(r, pfx + "_pre_tp4");
            t.attn_ver_dp4[l]     = ver4;
            t.attn_pre_dp4[l]     = pre;
            t.attn_ver_tp4[l]     = vtp4 ? vtp4 : ver4;
            t.attn_pre_tp4[l]     = ptp4 ? ptp4 : pre;

            const std::string mode_sfx = (pfx.rfind("attn_", 0) == 0) ? pfx.substr(5) : pfx;
            const std::string bat_pfx  = "attn_batched_" + mode_sfx;
            const std::string lf_pfx   = "layer_fused_" + mode_sfx;
            for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
                const std::string sfx         = "_t" + std::to_string(DSV41_BUCKET_ROWS[bi]);
                t.attn_bucket[bi][l]          = find_kernel(r, pfx + sfx);
                t.attn_batched_bucket[bi][l]  = find_kernel(r, bat_pfx + sfx);
                t.layer_fused_bucket[bi][l]   = find_kernel(r, lf_pfx + sfx);
            }
        }
        bool any_bucket = false;
        for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
            const std::string sfx  = "_t" + std::to_string(DSV41_BUCKET_ROWS[bi]);
            t.attn_batched_carry_full[bi] = find_kernel(r, "attn_batched_carry_full" + sfx);
            t.layer_fused_carry_full[bi]  = find_kernel(r, "layer_fused_carry_full" + sfx);
            t.moe_bucket[bi]              = find_kernel(r, "moe" + sfx);
            t.lm_head_bucket[bi]          = find_kernel(r, "lm_head_fused" + sfx);
            t.lm_head_bucket_mxfp8[bi]    = find_kernel(r, "lm_head_fused_mxfp8" + sfx);
            t.dspark_main_proj[bi]        = find_kernel(r, "dspark_main_proj" + sfx);
            t.neulink_add_even_bucket[bi] = find_kernel(r, "neulink_add_even" + sfx);
            t.neulink_add_odd_bucket[bi]  = find_kernel(r, "neulink_add_odd" + sfx);
            if (t.attn_bucket[bi][0] || t.attn_batched_bucket[bi][0] || t.layer_fused_bucket[bi][0] || t.moe_bucket[bi]) {
                any_bucket = true;
            }
        }
        t.moe_macro_2048             = find_kernel(r, "moe_t2048");
        t.neulink_add_even_2048      = find_kernel(r, "neulink_add_even_t2048");
        t.neulink_add_odd_2048       = find_kernel(r, "neulink_add_odd_t2048");
        t.has_tribucket              = any_bucket;
        t.dspark_mtp_attn            = find_kernel(r, "dspark_mtp_attn_t8");
        t.dspark_mtp_moe             = find_kernel(r, "mtp_moe_t8");
        t.dspark_mtp_head_fused      = find_kernel(r, "mtp_head_fused_t8");
        t.dspark_mtp_head_mxfp8      = find_kernel(r, "mtp_head_mxfp8_t8");
        t.dspark_mtp_layer_fused_t5    = find_kernel(r, "mtp_layer_fused_t5");
        t.dspark_mtp_head_fused_t5     = find_kernel(r, "mtp_head_fused_t5");
        t.dspark_mtp_head_mxfp8_t5     = find_kernel(r, "mtp_head_mxfp8_t5");
        t.dspark_mtp_batched_fused_t20  = find_kernel(r, "mtp_batched_layer_fused_t20");
        t.dspark_mtp_head_fused_t20     = find_kernel(r, "mtp_head_fused_t20");
        t.dspark_mtp_head_mxfp8_t20     = find_kernel(r, "mtp_head_mxfp8_t20");
        t.dspark_mtp_batched8_fused_t40 = find_kernel(r, "mtp_batched8_layer_fused_t40");
        t.dspark_mtp_head_fused_t40     = find_kernel(r, "mtp_head_fused_t40");
        t.dspark_mtp_head_mxfp8_t40     = find_kernel(r, "mtp_head_mxfp8_t40");
        t.dspark_mtp_attn_batched    = find_kernel(r, "dspark_mtp_attn_batched_t32");
        t.dspark_mtp_moe_t32         = find_kernel(r, "mtp_moe_t32");
        t.dspark_mtp_head_fused_t32  = find_kernel(r, "mtp_head_fused_t32");
        t.dspark_mtp_head_mxfp8_t32  = find_kernel(r, "mtp_head_mxfp8_t32");
        t.dspark_mtp_attn_batched8   = find_kernel(r, "dspark_mtp_attn_batched8_t64");
        t.dspark_mtp_moe_t64         = find_kernel(r, "mtp_moe_t64");
        t.dspark_mtp_head_fused_t64  = find_kernel(r, "mtp_head_fused_t64");
        t.dspark_mtp_head_mxfp8_t64  = find_kernel(r, "mtp_head_mxfp8_t64");
        t.dspark_draft          = find_kernel(r, "dspark.draft");
        if (!t.dspark_draft) t.dspark_draft = t.dspark_mtp_attn;
        t.engram_fused          = find_kernel(r, "engram_fused");
        if (!t.engram_fused) t.engram_fused = find_kernel(r, "engram");
        t.lm_head_fused         = find_kernel(r, "lm_head_fused");
        t.finish_res            = find_kernel(r, "finish_res");
        t.lm_head               = find_kernel(r, "lm_head");
        t.ced_project           = find_kernel(r, "ced_kv_proj");
        t.dspark_seed           = find_kernel(r, "dspark.seed");
    }

    // Auto-detect per-bucket Attention sharding (supports pure Replicated, pure TP=4, or Hybrid: Replicated decode + TP=4 prefill).
    auto kernel_is_tp4 = [](const mc_kernel_handle * k) -> bool {
        if (!k) return false;
        for (size_t i = 0; i < k->input_names.size() && i < k->input_bytes.size(); ++i) {
            if (k->input_names[i] == "sink" && (k->input_bytes[i] == 16u * 4u || k->input_bytes[i] == 16u * 2u)) return true;
            if (k->input_names[i] == "woa" && (k->input_bytes[i] == 2048u * 4096u || k->input_bytes[i] == 2048u * 2048u)) return true;
        }
        return false;
    };
    attn_tp4_       = false;
    attn_need_rep_  = false;
    attn_need_tp4_  = false;
    macro_attn_tp4_ = false;
    bucket_attn_tp4_.fill(false);
    bool prefill_any_rep = false;
    if (!resolved_.empty()) {
        for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
            const mc_kernel_handle * probe = resolved_[0].layer_fused_bucket[bi][0];
            if (!probe) probe = resolved_[0].attn_batched_bucket[bi][0];
            if (!probe) probe = resolved_[0].attn_bucket[bi][0];
            if (!probe) continue;
            const bool is_tp4 = kernel_is_tp4(probe);
            bucket_attn_tp4_[(size_t) bi] = is_tp4;
            if (is_tp4) attn_need_tp4_ = true;
            else        attn_need_rep_ = true;
            if (DSV41_BUCKET_ROWS[bi] >= 128 && !is_tp4) prefill_any_rep = true;
        }
        if (resolved_[0].attn_ver_dp4[0]) {
            if (kernel_is_tp4(resolved_[0].attn_ver_dp4[0])) attn_need_tp4_ = true;
            else                                             attn_need_rep_ = true;
        }
        macro_attn_tp4_ = bucket_attn_tp4_[5];
        attn_tp4_       = attn_need_tp4_ && !attn_need_rep_;
    }
    attn_q_cols_ = (attn_need_tp4_ && !prefill_any_rep) ? 8192u : 32768u;
    if (attn_need_rep_ && attn_need_tp4_) {
        std::fprintf(stderr, "[dsv41] Auto-detected HYBRID Attention mode (Replicated decode T<=64 + TP=4 prefill T>=128/macro2048, tmp_q_cols=%zu)\n", attn_q_cols_);
    } else if (attn_need_tp4_) {
        std::fprintf(stderr, "[dsv41] Auto-detected TP=4 Attention mode (16 heads / 2 o_groups per chip, tmp_q_cols=%zu)\n", attn_q_cols_);
    }
    mtp_attn_tp4_ = false;
    if (!resolved_.empty()) {
        const mc_kernel_handle * mprobe = resolved_[0].dspark_mtp_layer_fused_t5;
        if (!mprobe) mprobe = resolved_[0].dspark_mtp_attn;
        if (!mprobe) mprobe = resolved_[0].dspark_mtp_attn_batched;
        if (mprobe) {
            for (size_t i = 0; i < mprobe->input_names.size() && i < mprobe->input_bytes.size(); ++i) {
                if (mprobe->input_names[i] == "sink" && (mprobe->input_bytes[i] == 16u * 4u || mprobe->input_bytes[i] == 16u * 2u)) {
                    mtp_attn_tp4_ = true;
                    break;
                }
                if (mprobe->input_names[i] == "woa" && mprobe->input_bytes[i] == 2048u * 4096u) {
                    mtp_attn_tp4_ = true;
                    break;
                }
            }
        }
    }
    if (mtp_attn_tp4_) {
        std::fprintf(stderr, "[dsv41] Auto-detected TP=4 3L MTP Attention mode (16 heads / 2 o_groups per chip)\n");
    }
}

void dsv41_rank_engine::release() {
    if (mp_) {
        mp_->shutdown();
        mp_.reset();
        ready_ = false;
        return;
    }
    if (!ready_ && !rt_.initialized()) {
        return;
    }
    for (int r = 0; r < (int) kernels_.size(); ++r) {
        for (auto & [role, h] : kernels_[r]) {
            rt_.unload_kernel(h);
        }
    }
    auto free_mtp_buf_vec = [&](std::vector<dsv41_mtp_rank_buffers> & vec) {
        for (int r = (int) vec.size() - 1; r >= 0; --r) {
            auto & mb = vec[(size_t) r];
            if (!mb.allocated) continue;
            rt_.free(mb.logits_out);
            if (mb.pinned_input) {
                rt_.free_pinned_host(mb.pinned_input);
                mb.pinned_input       = nullptr;
                mb.pinned_input_bytes = 0;
            }
            rt_.free(mb.input_slab);
            for (int st = DSV41_DSPARK_MTP_STAGES - 1; st >= 0; --st) {
                rt_.free(mb.window_valid[(size_t) st]);
                rt_.free(mb.window_kv[(size_t) st]);
            }
            rt_.free(mb.sin);
            rt_.free(mb.cos);
            rt_.free(mb.init_comb);
            rt_.free(mb.init_post);
            rt_.free(mb.init_pre);
            rt_.free(mb.init_branch);
            rt_.free(mb.valid_mask);
            rt_.free(mb.mhc_comb_b);
            rt_.free(mb.mhc_comb_a);
            rt_.free(mb.mhc_post_b);
            rt_.free(mb.mhc_post_a);
            rt_.free(mb.mhc_pre_b);
            rt_.free(mb.mhc_pre_a);
            rt_.free(mb.ar_recv);
            rt_.free(mb.moe_partial);
            rt_.free(mb.attn_full);
            rt_.free(mb.residual_alt);
            rt_.free(mb.residual);
            mb.allocated = false;
        }
        vec.clear();
    };
    for (int r = (int) macro_2048_bufs_.size() - 1; r >= 0; --r) {
        auto & mb = macro_2048_bufs_[(size_t) r];
        if (!mb.allocated) continue;
        for (int c = 7; c >= 0; --c) {
            for (int ratio = 2; ratio >= 0; --ratio) {
                auto & mr = mb.meta_chunks[(size_t) c][(size_t) ratio];
                rt_.free(mr.csin); rt_.free(mr.ccos); rt_.free(mr.sin); rt_.free(mr.cos);
                rt_.free(mr.main_write_dest); rt_.free(mr.pair_b_idx); rt_.free(mr.pair_a_idx);
                rt_.free(mr.main_base); rt_.free(mr.swa_write_dest); rt_.free(mr.swa_base);
                rt_.free(mr.block_counts); rt_.free(mr.ends); rt_.free(mr.slots);
                rt_.free(mr.valid_lengths); rt_.free(mr.positions);
            }
        }
        for (int fi = 2; fi >= 0; --fi) rt_.free(mb.verify_carry[(size_t) fi]);
        rt_.free(mb.blocks); rt_.free(mb.selected); rt_.free(mb.valid_mask);
        rt_.free(mb.mhc_comb_b); rt_.free(mb.mhc_comb_a);
        rt_.free(mb.mhc_post_b); rt_.free(mb.mhc_post_a);
        rt_.free(mb.mhc_pre_b);  rt_.free(mb.mhc_pre_a);
        rt_.free(mb.tmp_q); rt_.free(mb.tmp_x);
        rt_.free(mb.ar_recv); rt_.free(mb.moe_partial); rt_.free(mb.attn_full);
        if (mb.ar_pinned) { rt_.free_pinned_host(mb.ar_pinned); mb.ar_pinned = nullptr; mb.ar_pinned_bytes = 0; }
        rt_.free(mb.residual_alt); rt_.free(mb.residual);
        mb.allocated = false;
    }
    macro_2048_bufs_.clear();
    macro_2048_plans_.clear();
    free_mtp_buf_vec(mtp_bat8_bufs_);
    mtp_bat8_plans_.clear();
    mtp_bat8_logits_host_.clear();
    free_mtp_buf_vec(mtp_bat_bufs_);
    mtp_bat_plans_.clear();
    mtp_bat_logits_host_.clear();
    free_mtp_buf_vec(mtp_bufs_);
    mtp_plans_.clear();
    mtp_logits_host_.clear();
    mtp_aux_ = {};
    for (int s = DSV41_SHARED_BANK; s >= 0; --s) {
        for (auto & b : bufs_[s]) {
            if (b.pinned_res4) {
                rt_.free_pinned_host(b.pinned_res4);
                b.pinned_res4       = nullptr;
                b.pinned_res4_bytes = 0;
            }
            if (b.pinned_meta) {
                rt_.free_pinned_host(b.pinned_meta);
                b.pinned_meta       = nullptr;
                b.pinned_meta_bytes = 0;
            }
            if (b.pinned_engram) {
                rt_.free_pinned_host(b.pinned_engram);
                b.pinned_engram = nullptr;
                b.pinned_bytes  = 0;
            }
            rt_.free(b.init_comb);
            rt_.free(b.init_post);
            rt_.free(b.init_pre);
            rt_.free(b.init_branch);
            rt_.free(b.meta_slab);
            for (int fi = 2; fi >= 0; --fi) {
                rt_.free(b.verify_carry[(size_t) fi]);
            }
            rt_.free(b.lm_argmax);
            rt_.free(b.lm_max_val);
            rt_.free(b.engram_feat);
            rt_.free(b.logits_shard);
            rt_.free(b.dspark_seed);
            rt_.free(b.dspark_taps);
            rt_.free(b.ced_idx);
            rt_.free(b.ced_kv);
            rt_.free(b.valid_mask);
            rt_.free(b.blocks);
            rt_.free(b.selected);
            for (int ri = 2; ri >= 0; --ri) {
                rt_.free(b.meta_r[(size_t) ri].csin);
                rt_.free(b.meta_r[(size_t) ri].ccos);
                rt_.free(b.meta_r[(size_t) ri].sin);
                rt_.free(b.meta_r[(size_t) ri].cos);
                rt_.free(b.meta_r[(size_t) ri].main_write_dest);
                rt_.free(b.meta_r[(size_t) ri].pair_b_idx);
                rt_.free(b.meta_r[(size_t) ri].pair_a_idx);
                rt_.free(b.meta_r[(size_t) ri].main_base);
                rt_.free(b.meta_r[(size_t) ri].swa_write_dest);
                rt_.free(b.meta_r[(size_t) ri].swa_base);
                rt_.free(b.meta_r[(size_t) ri].block_counts);
                rt_.free(b.meta_r[(size_t) ri].ends);
                rt_.free(b.meta_r[(size_t) ri].slots);
                rt_.free(b.meta_r[(size_t) ri].valid_lengths);
                rt_.free(b.meta_r[(size_t) ri].positions);
            }
            rt_.free(b.mhc_comb_b);
            rt_.free(b.mhc_comb_a);
            rt_.free(b.mhc_post_b);
            rt_.free(b.mhc_post_a);
            rt_.free(b.mhc_pre_b);
            rt_.free(b.mhc_pre_a);
            rt_.free(b.tmp_q);
            rt_.free(b.tmp_x);
            rt_.free(b.ar_recv);
            rt_.free(b.moe_partial);
            rt_.free(b.attn_full);
            rt_.free(b.attn_local);
            rt_.free(b.residual_alt);
            rt_.free(b.residual);
            b.cap_rows = 0;
        }
        bufs_[s].clear();
    }
    for (int r = (int) weights_.size() - 1; r >= 0; --r) {
        weights_[(size_t) r].free_all(rt_);
    }
    weights_.clear();
    for (int r = (int) slot_verify_carry_.size() - 1; r >= 0; --r) {
        for (int sl = DSV41_MAX_SLOTS - 1; sl >= 0; --sl) {
            for (int fi = 2; fi >= 0; --fi) {
                rt_.free(slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi]);
            }
        }
    }
    slot_verify_carry_.clear();
    slot_carry_state_.fill({});
    auto free_kv_pool_entry = [&](dsv41_persistent_kv_pool & kp) {
        if (!kp.allocated) return;
        for (int l = DSV41_LAYERS - 1; l >= 0; --l) {
            auto & e = kp.layers[l];
            if (e.owns_main) {
                rt_.free(e.index_scale);
                rt_.free(e.index);
                rt_.free(e.main_scale);
                rt_.free(e.main);
                rt_.free(e.carry_pool);
            } else {
                e.index_scale = {};
                e.index       = {};
                e.main_scale  = {};
                e.main        = {};
                e.carry_pool  = {};
            }
            rt_.free(e.carry);
            if (e.owns_swa) {
                rt_.free(e.swa_scale);
                rt_.free(e.swa);
            } else {
                e.swa_scale = {};
                e.swa       = {};
            }
        }
        kp.allocated = false;
    };
    for (auto & rank_slots : kv_pools_) {
        for (int sl = (int) rank_slots.size() - 1; sl >= 0; --sl) {
            free_kv_pool_entry(rank_slots[(size_t) sl]);
        }
    }
    kv_pools_.clear();
    for (int r = (int) kv_all_.size() - 1; r >= 0; --r) {
        free_kv_pool_entry(kv_all_[(size_t) r]);
    }
    kv_all_.clear();
    max_kv_slots_ = 1;
    for (auto & sp : slot_bucket_plans_) sp.clear();
    batched_plans_.clear();
    for (auto & sl_arr : iso_lane_attn_plans_) {
        for (auto & ln_vec : sl_arr) ln_vec.clear();
    }
    mtp_commit_bf16_.clear();
    mtp_commit_f32_.clear();
    mtp_commit_raw_kv_.clear();
    for (size_t r = 0; r < ar_host_pinned_.size(); ++r) {
        if (ar_host_pinned_[r]) {
            rt_.free_pinned_host(ar_host_pinned_[r]);
            ar_host_pinned_[r] = nullptr;
        }
    }
    ar_host_pinned_.clear();
    ar_host_pinned_bytes_.clear();
    ar_host_buf_.clear();
    for (auto & d : neulink_dummy_io_) {
        rt_.free(d);
    }
    neulink_dummy_io_.clear();
    kernels_.clear();
    resolved_.clear();
    rt_.finalize();
    active_slot_ = 0;
    ready_       = false;
}

void dsv41_rank_engine::ensure_buffers(int rows) {
    if (rows <= 0) return;
    ensure_buffers_for_bank(0, rows);
    if (cfg_.double_buf) {
        ensure_buffers_for_bank(1, rows);
    }
}

uint16_t * dsv41_rank_engine::ensure_ar_host_ptr(int rank, size_t elems) {
    if (rank < 0 || rank >= (int) ar_host_buf_.size()) return nullptr;
    const size_t need_bytes = elems * sizeof(uint16_t);
    if (ar_host_buf_[(size_t) rank].size() < elems) {
        ar_host_buf_[(size_t) rank].assign(elems, 0);
    }
    if (rt_.kind() == mc_backend_kind::AXCL && need_bytes > 0) {
        if (ar_host_pinned_bytes_[(size_t) rank] < need_bytes) {
            if (ar_host_pinned_[(size_t) rank]) {
                rt_.free_pinned_host(ar_host_pinned_[(size_t) rank]);
                ar_host_pinned_[(size_t) rank] = nullptr;
                ar_host_pinned_bytes_[(size_t) rank] = 0;
            }
            void * p = rt_.alloc_pinned_host(need_bytes);
            if (p) {
                ar_host_pinned_[(size_t) rank] = p;
                ar_host_pinned_bytes_[(size_t) rank] = need_bytes;
            }
        }
        if (ar_host_pinned_[(size_t) rank]) {
            return static_cast<uint16_t *>(ar_host_pinned_[(size_t) rank]);
        }
    }
    return ar_host_buf_[(size_t) rank].data();
}

uint16_t * dsv41_rank_engine::ar_host_ptr(int rank) {
    if (rank >= 0 && rank < (int) ar_host_pinned_.size() && ar_host_pinned_[(size_t) rank]) {
        return static_cast<uint16_t *>(ar_host_pinned_[(size_t) rank]);
    }
    return ar_host_buf_[(size_t) rank].data();
}

void dsv41_rank_engine::ensure_buffers_for_bank(int bank, int rows) {
    if (rows <= 0) return;
    const int    s           = std::clamp(bank, 0, DSV41_SHARED_BANK);
    const int    world       = cfg_.world;
    const int    sh_w        = shard_world();
    const int    local_rows  = std::max(1, (rows + sh_w - 1) / sh_w);
    const int    vocab_shard = (cfg_.vocab_size + sh_w - 1) / sh_w;
    const size_t h_bytes     = (size_t) cfg_.hidden * sizeof(uint16_t);

    {
        for (int r = 0; r < world; ++r) {
            auto & b = bufs_[(size_t) s][(size_t) r];
            if (b.cap_rows >= rows && b.meta_r[1].slots.bytes >= (size_t) std::max(kv_slots_cap_, rows) * sizeof(int32_t)) {
                continue;
            }
            if (r < (int) slot_bucket_plans_[(size_t) s].size()) {
                for (auto & bp : slot_bucket_plans_[(size_t) s][(size_t) r]) bp.ready = false;
            }
            if (s == DSV41_SHARED_BANK) {
                if (r < (int) batched_plans_.size()) {
                    for (auto & bp : batched_plans_[(size_t) r]) bp.ready = false;
                }
                for (int sl = 0; sl < DSV41_MAX_SLOTS; ++sl) {
                    for (int ln = 0; ln < 4; ++ln) {
                        if (r < (int) iso_lane_attn_plans_[(size_t) sl][(size_t) ln].size()) {
                            for (auto & lp : iso_lane_attn_plans_[(size_t) sl][(size_t) ln][(size_t) r]) lp.ready = false;
                        }
                    }
                }
            } else if (s >= 0 && s < DSV41_MAX_SLOTS) {
                for (int ln = 0; ln < 4; ++ln) {
                    if (r < (int) iso_lane_attn_plans_[(size_t) s][(size_t) ln].size()) {
                        for (auto & lp : iso_lane_attn_plans_[(size_t) s][(size_t) ln][(size_t) r]) lp.ready = false;
                    }
                }
            }
            if (b.pinned_res4) {
                rt_.free_pinned_host(b.pinned_res4);
                b.pinned_res4       = nullptr;
                b.pinned_res4_bytes = 0;
            }
            if (b.pinned_meta) {
                rt_.free_pinned_host(b.pinned_meta);
                b.pinned_meta       = nullptr;
                b.pinned_meta_bytes = 0;
            }
            if (b.pinned_engram) {
                rt_.free_pinned_host(b.pinned_engram);
                b.pinned_engram = nullptr;
                b.pinned_bytes  = 0;
            }
            rt_.free(b.init_comb);
            rt_.free(b.init_post);
            rt_.free(b.init_pre);
            rt_.free(b.init_branch);
            rt_.free(b.meta_slab);
            for (int fi = 2; fi >= 0; --fi) {
                rt_.free(b.verify_carry[(size_t) fi]);
            }
            rt_.free(b.lm_argmax);
            rt_.free(b.lm_max_val);
            rt_.free(b.engram_feat);
            rt_.free(b.logits_shard);
            rt_.free(b.dspark_seed);
            rt_.free(b.dspark_taps);
            rt_.free(b.ced_idx);
            rt_.free(b.ced_kv);
            rt_.free(b.valid_mask);
            rt_.free(b.blocks);
            rt_.free(b.selected);
            for (int ri = 2; ri >= 0; --ri) {
                rt_.free(b.meta_r[(size_t) ri].csin);
                rt_.free(b.meta_r[(size_t) ri].ccos);
                rt_.free(b.meta_r[(size_t) ri].sin);
                rt_.free(b.meta_r[(size_t) ri].cos);
                rt_.free(b.meta_r[(size_t) ri].main_write_dest);
                rt_.free(b.meta_r[(size_t) ri].pair_b_idx);
                rt_.free(b.meta_r[(size_t) ri].pair_a_idx);
                rt_.free(b.meta_r[(size_t) ri].main_base);
                rt_.free(b.meta_r[(size_t) ri].swa_write_dest);
                rt_.free(b.meta_r[(size_t) ri].swa_base);
                rt_.free(b.meta_r[(size_t) ri].block_counts);
                rt_.free(b.meta_r[(size_t) ri].ends);
                rt_.free(b.meta_r[(size_t) ri].slots);
                rt_.free(b.meta_r[(size_t) ri].valid_lengths);
                rt_.free(b.meta_r[(size_t) ri].positions);
            }
            rt_.free(b.mhc_comb_b);
            rt_.free(b.mhc_comb_a);
            rt_.free(b.mhc_post_b);
            rt_.free(b.mhc_post_a);
            rt_.free(b.mhc_pre_b);
            rt_.free(b.mhc_pre_a);
            rt_.free(b.tmp_q);
            rt_.free(b.tmp_x);
            rt_.free(b.ar_recv);
            rt_.free(b.moe_partial);
            rt_.free(b.attn_full);
            rt_.free(b.attn_local);
            rt_.free(b.residual_alt);
            rt_.free(b.residual);

            const size_t res_bytes  = (size_t) rows * DSV41_HC_STREAMS * h_bytes;
            const size_t pre_bytes  = (size_t) rows * DSV41_HC_STREAMS * sizeof(float);
            const size_t comb_bytes = (size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
            const size_t rot_bytes  = (size_t) rows * 64u * sizeof(float);
            const size_t eng_bytes  = (size_t) rows * 6144u * sizeof(uint16_t);
            const int    tap_rows   = std::max(rows, 5);

            b.residual      = rt_.alloc(r, res_bytes);
            b.residual_alt  = rt_.alloc(r, res_bytes);
            b.attn_local    = rt_.alloc(r, (size_t) local_rows * h_bytes);
            if (rt_.shmem_active() && rt_.shmem_attn_partial() && rt_.shmem_moe_partial() &&
                (size_t) rows * h_bytes <= rt_.shmem_partial_bytes()) {
                b.attn_full = { r, rt_.shmem_attn_partial(), rt_.shmem_partial_bytes() };
                b.ar_recv   = { r, rt_.shmem_moe_partial(),  rt_.shmem_partial_bytes() };
            } else {
                b.attn_full = rt_.alloc(r, (size_t) rows * h_bytes);
                b.ar_recv   = rt_.alloc(r, (size_t) rows * h_bytes);
            }
            b.moe_partial   = rt_.alloc(r, (size_t) rows * h_bytes);
            b.tmp_x         = rt_.alloc(r, (size_t) rows * h_bytes);
            if (rows >= 128) {
                b.tmp_q = rt_.alloc(r, (size_t) rows * attn_q_cols_ * sizeof(uint16_t));
            }
            b.mhc_pre_a     = rt_.alloc(r, pre_bytes);
            b.mhc_pre_b     = rt_.alloc(r, pre_bytes);
            b.mhc_post_a    = rt_.alloc(r, pre_bytes);
            b.mhc_post_b    = rt_.alloc(r, pre_bytes);
            b.mhc_comb_a    = rt_.alloc(r, comb_bytes);
            b.mhc_comb_b    = rt_.alloc(r, comb_bytes);
            const size_t slots_cap = (size_t) std::max(kv_slots_cap_, rows);
            for (int ri = 0; ri < 3; ++ri) {
                auto & m        = b.meta_r[(size_t) ri];
                m.positions     = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
                m.valid_lengths = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
                m.slots         = rt_.alloc(r, slots_cap * sizeof(int32_t));
                {
                    std::vector<int32_t> init_slots(slots_cap, 0);
                    if (rt_.kind() == mc_backend_kind::AXCL) { rt_.memcpy_h2d(r, m.slots.ptr, init_slots.data(), init_slots.size() * sizeof(int32_t), false); } else if (m.slots.ptr) { std::memcpy(m.slots.ptr, init_slots.data(), init_slots.size() * sizeof(int32_t)); }
                }
                m.ends            = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
                m.block_counts    = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
                m.swa_base        = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
                m.swa_write_dest  = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
                m.main_base       = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
                m.pair_a_idx      = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
                m.pair_b_idx      = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
                m.main_write_dest = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
                m.cos             = rt_.alloc(r, rot_bytes);
                m.sin             = rt_.alloc(r, rot_bytes);
                m.ccos            = rt_.alloc(r, rot_bytes);
                m.csin            = rt_.alloc(r, rot_bytes);
            }
            b.selected      = rt_.alloc(r, (size_t) rows * 512u * sizeof(int32_t));
            b.blocks        = rt_.alloc(r, (size_t) rows * 2048u * sizeof(int32_t));
            b.valid_mask    = rt_.alloc(r, (size_t) rows);
            b.ced_kv        = rt_.alloc(r, (size_t) rows * 256u);
            b.ced_idx       = rt_.alloc(r, (size_t) rows * 64u);
            b.dspark_taps   = rt_.alloc(r, 3u * (size_t) tap_rows * DSV41_HC_STREAMS * h_bytes);
            b.dspark_seed   = rt_.alloc(r, (size_t) tap_rows * h_bytes);
            b.logits_shard  = rt_.alloc(r, (size_t) tap_rows * (size_t) vocab_shard * sizeof(float));
            b.engram_feat   = rt_.alloc(r, eng_bytes);
            b.lm_max_val    = rt_.alloc(r, (size_t) rows * 4u * sizeof(float));
            b.lm_argmax     = rt_.alloc(r, (size_t) rows * 4u * sizeof(int32_t));
            if (s == DSV41_SHARED_BANK) {
                for (int fi = 0; fi < 3; ++fi) {
                    b.verify_carry[(size_t) fi] = rt_.alloc(r, (size_t) rows * DSV41_CARRY_ROW_BYTES);
                }
                const auto ml_cap = dsv41_meta_slab_layout::make(rows);
                b.meta_slab   = rt_.alloc(r, ml_cap.total_bytes);
                b.init_branch = rt_.alloc(r, (size_t) rows * h_bytes);
                b.init_pre    = rt_.alloc(r, pre_bytes);
                b.init_post   = rt_.alloc(r, pre_bytes);
                b.init_comb   = rt_.alloc(r, comb_bytes);
                std::vector<uint16_t> z_br((size_t) rows * (size_t) cfg_.hidden, 0);
                std::vector<float>    z_post((size_t) rows * DSV41_HC_STREAMS, 0.0f);
                std::vector<float>    i_pre((size_t) rows * DSV41_HC_STREAMS, 0.0f);
                std::vector<float>    i_comb((size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
                for (int t = 0; t < rows; ++t) {
                    i_pre[(size_t) t * DSV41_HC_STREAMS] = 1.0f;
                    for (int d = 0; d < DSV41_HC_STREAMS; ++d) {
                        i_comb[((size_t) t * DSV41_HC_STREAMS + (size_t) d) * DSV41_HC_STREAMS + (size_t) d] = 1.0f;
                    }
                }
                if (rt_.kind() == mc_backend_kind::AXCL) {
                    rt_.memcpy_h2d(r, b.init_branch.ptr, z_br.data(),   z_br.size() * sizeof(uint16_t), false);
                    rt_.memcpy_h2d(r, b.init_pre.ptr,    i_pre.data(),  i_pre.size() * sizeof(float), false);
                    rt_.memcpy_h2d(r, b.init_post.ptr,   z_post.data(), z_post.size() * sizeof(float), false);
                    rt_.memcpy_h2d(r, b.init_comb.ptr,   i_comb.data(), i_comb.size() * sizeof(float), false);
                } else {
                    if (b.init_branch.ptr) std::memcpy(b.init_branch.ptr, z_br.data(),   z_br.size() * sizeof(uint16_t));
                    if (b.init_pre.ptr)    std::memcpy(b.init_pre.ptr,    i_pre.data(),  i_pre.size() * sizeof(float));
                    if (b.init_post.ptr)   std::memcpy(b.init_post.ptr,   z_post.data(), z_post.size() * sizeof(float));
                    if (b.init_comb.ptr)   std::memcpy(b.init_comb.ptr,   i_comb.data(), i_comb.size() * sizeof(float));
                }
                b.pinned_meta       = rt_.alloc_pinned_host(ml_cap.total_bytes);
                b.pinned_meta_bytes = ml_cap.total_bytes;
                const size_t res4_b = (size_t) rows * DSV41_HC_STREAMS * h_bytes;
                b.pinned_res4       = rt_.alloc_pinned_host(res4_b);
                b.pinned_res4_bytes = res4_b;
            }
            b.pinned_engram = rt_.alloc_pinned_host(eng_bytes);
            b.pinned_bytes  = eng_bytes;
            b.cap_rows      = rows;

            if (b.valid_mask.ptr) {
                if (rt_.kind() == mc_backend_kind::HOST_SIM) {
                    std::memset(b.valid_mask.ptr, 1, (size_t) rows);
                } else {
                    std::vector<uint8_t> ones((size_t) rows, 1u);
                    rt_.memcpy_h2d(r, b.valid_mask.ptr, ones.data(), ones.size());
                }
            }
        }
    }
}

bool dsv41_rank_engine::upload_input_bf16(const uint16_t * x_bf16, int rows) {
    return upload_input_bf16_bank(active_slot_, x_bf16, rows);
}

bool dsv41_rank_engine::bucket_loaded(int rank, int bucket_idx) const {
    if (mp_active()) return bucket_idx >= 0 && bucket_idx < DSV41_NUM_BUCKETS && mp_->caps().bucket_loaded[bucket_idx] != 0;
    if (!tribucket_active(rank) || bucket_idx < 0 || bucket_idx >= DSV41_NUM_BUCKETS) {
        return false;
    }
    const auto & rk = resolved_[(size_t) rank];
    return rk.attn_bucket[bucket_idx][0] != nullptr || rk.moe_bucket[bucket_idx] != nullptr ||
           rk.layer_fused_bucket[bucket_idx][0] != nullptr;
}

int dsv41_rank_engine::max_loaded_bucket_rows(int rank) const {
    if (mp_active()) return mp_->caps().max_loaded_bucket_rows;
    int cap = 32;
    if (rank >= 0 && rank < (int) resolved_.size() && resolved_[(size_t) rank].has_tribucket) {
        if (bucket_loaded(rank, 5)) cap = 256;
        else if (bucket_loaded(rank, 4)) cap = 128;
        else if (bucket_loaded(rank, 3)) cap = 64;
    }
    return cap;
}

int dsv41_rank_engine::max_tail_bucket_rows(int rank) const {
    if (mp_active()) return mp_->caps().max_tail_bucket_rows;
    const int cap = max_loaded_bucket_rows(rank);
    if (rank < 0 || rank >= (int) resolved_.size() || !resolved_[(size_t) rank].has_tribucket) {
        return std::min(cap, 32);
    }
    int best = 0;
    for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
        const int rows = DSV41_BUCKET_ROWS[bi];
        if (rows > cap) continue;
        if (bucket_loaded(rank, bi) && resolve_bucket_lm_head(rank, rows) != nullptr) {
            best = std::max(best, rows);
        }
    }
    return best > 0 ? best : std::min(cap, 32);
}

bool dsv41_rank_engine::upload_input_bf16_slot(int slot_id, const uint16_t * x_bf16, int rows,
                                               multichip_scheduler * sched) {
    if (mp_active()) return mp_->upload_input_bf16_slot(slot_id, x_bf16, rows);
    if (!x_bf16 || rows <= 0) return false;
    const int    bank      = std::clamp(slot_id, 0, DSV41_SHARED_BANK);
    ensure_buffers_for_bank(bank, std::max(rows, max_loaded_bucket_rows(0)));
    const size_t h         = (size_t) cfg_.hidden;
    const size_t row_bytes = h * sizeof(uint16_t);
    const size_t bytes     = (size_t) rows * DSV41_HC_STREAMS * row_bytes;
    auto &       b0        = bufs_[(size_t) bank][0];
    std::vector<uint16_t> fallback_res4;
    uint16_t * dst_host = nullptr;
    bool       use_async = false;
    if (b0.pinned_res4 && b0.pinned_res4_bytes >= bytes) {
        dst_host  = static_cast<uint16_t *>(b0.pinned_res4);
        use_async = false;  // Fence DMA H2D before NPU Layer 0 reads residual
    } else {
        fallback_res4.resize((size_t) rows * DSV41_HC_STREAMS * h);
        dst_host  = fallback_res4.data();
        use_async = false;
    }
    for (int t = 0; t < rows; ++t) {
        const uint16_t * src = x_bf16 + (size_t) t * h;
        for (int s = 0; s < DSV41_HC_STREAMS; ++s) {
            std::memcpy(dst_host + ((size_t) t * DSV41_HC_STREAMS + (size_t) s) * h, src, row_bytes);
        }
    }
    (void) sched;
    for (int r = 0; r < cfg_.world; ++r) {
        if (!rt_.memcpy_h2d(r, bufs_[(size_t) bank][(size_t) r].residual.ptr, dst_host, bytes, use_async)) {
            return false;
        }
    }
    return true;
}

bool dsv41_rank_engine::upload_input_bf16_bank(int buf_bank, const uint16_t * x_bf16, int rows) {
    const int bank = (cfg_.double_buf && (buf_bank & 1)) ? 1 : 0;
    return upload_input_bf16_slot(bank, x_bf16, rows);
}

void dsv41_rank_engine::ensure_rope_tables(int need_pos) {
    if (rope_max_pos_ >= need_pos) return;
    constexpr double kPi = 3.14159265358979323846;
    for (int ratio = 0; ratio <= 2; ++ratio) {
        const double base = (ratio != 0) ? 160000.0 : 10000.0;
        double       freq[32];
        const double low  = std::floor(32.0 * std::log(65536.0 / (32.0 * 2.0 * kPi)) / std::log(base));
        const double high = std::ceil(32.0 * std::log(65536.0 / (2.0 * kPi)) / std::log(base));
        for (int d = 0; d < 32; ++d) {
            double f = std::pow(base, -static_cast<double>(2 * d) / 64.0);
            if (ratio != 0) {
                const double ramp = std::clamp((static_cast<double>(d) - low) / (high - low), 0.0, 1.0);
                f                 = f * (1.0 - ramp) + (f * ramp) / 16.0;
            }
            freq[d] = f;
        }
        auto & ctbl = rope_cos_tbl_[(size_t) ratio];
        auto & stbl = rope_sin_tbl_[(size_t) ratio];
        ctbl.resize((size_t) need_pos * 32u);
        stbl.resize((size_t) need_pos * 32u);
        for (int p = 0; p < need_pos; ++p) {
            for (int d = 0; d < 32; ++d) {
                const double ang                    = static_cast<double>(p) * freq[d];
                ctbl[(size_t) p * 32u + (size_t) d] = static_cast<float>(std::cos(ang));
                stbl[(size_t) p * 32u + (size_t) d] = static_cast<float>(std::sin(ang));
            }
        }
    }
    rope_max_pos_ = need_pos;
}

bool dsv41_rank_engine::prepare_step_state(int start_pos, int bucket_rows, int valid_tokens, int context_len, int buf_bank) {
    const int bank = (cfg_.double_buf && (buf_bank & 1)) ? 1 : 0;
    return prepare_step_state_slot(bank, start_pos, bucket_rows, valid_tokens, context_len);
}

bool dsv41_rank_engine::prepare_step_state_slot(int slot_id, int start_pos, int bucket_rows, int valid_tokens, int context_len,
                                                multichip_scheduler * sched) {
    if (mp_active()) return mp_->prepare_step_state_slot(slot_id, start_pos, bucket_rows, valid_tokens, context_len);
    if (!ready_ || bucket_rows <= 0) return false;
    const int bank = std::clamp(slot_id, 0, DSV41_SHARED_BANK);
    ensure_buffers_for_bank(bank, std::max(bucket_rows, max_loaded_bucket_rows(0)));

    // 1. Lazily precompute exact RoPE tables matching ax_kernels.deepseek_v4_1_flash_c4.benchmark.rotary()
    const int need_pos = std::max(context_len + bucket_rows + 64, start_pos + bucket_rows + 16);
    if (rope_max_pos_ < need_pos) {
        constexpr double kPi = 3.14159265358979323846;
        for (int ratio = 0; ratio <= 2; ++ratio) {
            const double base = (ratio != 0) ? 160000.0 : 10000.0;
            double       freq[32];
            const double low  = std::floor(32.0 * std::log(65536.0 / (32.0 * 2.0 * kPi)) / std::log(base));
            const double high = std::ceil(32.0 * std::log(65536.0 / (2.0 * kPi)) / std::log(base));
            for (int d = 0; d < 32; ++d) {
                double f = std::pow(base, -static_cast<double>(d * 2) / 64.0);
                if (ratio != 0) {
                    const double ramp = std::clamp((static_cast<double>(d) - low) / (high - low), 0.0, 1.0);
                    f                 = f * (1.0 - ramp) + (f * ramp) / 16.0;
                }
                freq[d] = f;
            }
            auto & ctbl = rope_cos_tbl_[(size_t) ratio];
            auto & stbl = rope_sin_tbl_[(size_t) ratio];
            ctbl.resize((size_t) need_pos * 32u);
            stbl.resize((size_t) need_pos * 32u);
            for (int p = 0; p < need_pos; ++p) {
                for (int d = 0; d < 32; ++d) {
                    const double ang        = static_cast<double>(p) * freq[d];
                    ctbl[(size_t) p * 32u + (size_t) d] = static_cast<float>(std::cos(ang));
                    stbl[(size_t) p * 32u + (size_t) d] = static_cast<float>(std::sin(ang));
                }
            }
        }
        rope_max_pos_ = need_pos;
    }

    // 2. Build exact L00 mHC identity inputs & valid_mask (matching init_l00_mhc_state + build_valid_mask)
    std::vector<uint16_t> l00_branch((size_t) bucket_rows * (size_t) cfg_.hidden, 0);
    std::vector<float>    l00_post((size_t) bucket_rows * DSV41_HC_STREAMS, 0.0f);
    std::vector<float>    l00_pre((size_t) bucket_rows * DSV41_HC_STREAMS, 0.0f);
    std::vector<float>    l00_comb((size_t) bucket_rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
    std::vector<uint8_t>  vmask((size_t) bucket_rows, 0u);
    const int             v_cnt = std::clamp(valid_tokens, 0, bucket_rows);
    for (int t = 0; t < bucket_rows; ++t) {
        l00_pre[(size_t) t * DSV41_HC_STREAMS] = 1.0f;
        for (int d = 0; d < DSV41_HC_STREAMS; ++d) {
            l00_comb[((size_t) t * DSV41_HC_STREAMS + (size_t) d) * DSV41_HC_STREAMS + (size_t) d] = 1.0f;
        }
        if (t < v_cnt) vmask[(size_t) t] = 1u;
    }

    // 3. Build per-ratio {0, 1, 2} step metadata matching cache.step_metadata + build_layer_step_metadata
    std::vector<int32_t> pos((size_t) bucket_rows);
    for (int t = 0; t < bucket_rows; ++t) pos[(size_t) t] = start_pos + t;

    struct host_ratio_meta {
        std::vector<float>   cos;
        std::vector<float>   sin;
        std::vector<float>   ccos;
        std::vector<float>   csin;
        std::vector<int32_t> slots;
        std::vector<int32_t> ends;
        std::vector<int32_t> valid_lengths;
        std::vector<int32_t> block_counts;
    };
    host_ratio_meta hmeta[3];
    for (int ratio = 0; ratio <= 2; ++ratio) {
        auto & hm = hmeta[ratio];
        hm.cos.resize((size_t) bucket_rows * 32u);
        hm.sin.resize((size_t) bucket_rows * 32u);
        for (int t = 0; t < bucket_rows; ++t) {
            const int p = std::clamp(pos[(size_t) t], 0, rope_max_pos_ - 1);
            std::memcpy(hm.cos.data() + (size_t) t * 32u, rope_cos_tbl_[(size_t) ratio].data() + (size_t) p * 32u, 32u * sizeof(float));
            std::memcpy(hm.sin.data() + (size_t) t * 32u, rope_sin_tbl_[(size_t) ratio].data() + (size_t) p * 32u, 32u * sizeof(float));
        }
        if (ratio > 0) {
            const int cap   = dsv41_kv_pool_capacity(context_len, bucket_rows, ratio);
            const int count = std::min(cap, (start_pos + bucket_rows) / ratio);
            hm.slots.assign((size_t) cap, 0);
            for (int i = 0; i < count; ++i) hm.slots[(size_t) i] = i;
            hm.ends.reserve((size_t) bucket_rows);
            for (int t = 0; t < bucket_rows; ++t) {
                if (((pos[(size_t) t] + 1) % ratio) == 0) hm.ends.push_back(t);
            }
            hm.ccos.resize(hm.ends.size() * 32u);
            hm.csin.resize(hm.ends.size() * 32u);
            for (size_t ei = 0; ei < hm.ends.size(); ++ei) {
                const int cp = std::clamp(pos[(size_t) hm.ends[ei]] + 1 - ratio, 0, rope_max_pos_ - 1);
                std::memcpy(hm.ccos.data() + ei * 32u, rope_cos_tbl_[(size_t) ratio].data() + (size_t) cp * 32u, 32u * sizeof(float));
                std::memcpy(hm.csin.data() + ei * 32u, rope_sin_tbl_[(size_t) ratio].data() + (size_t) cp * 32u, 32u * sizeof(float));
            }
            hm.valid_lengths.resize((size_t) bucket_rows);
            hm.block_counts.resize((size_t) bucket_rows);
            for (int t = 0; t < bucket_rows; ++t) {
                const int vl                  = (pos[(size_t) t] + 1) / ratio;
                hm.valid_lengths[(size_t) t]  = vl;
                hm.block_counts[(size_t) t]   = std::min(2048, (vl + 7) / 8);
            }
        }
    }

    // 4. Upload to all ranks (parallel across ranks when scheduler is provided)
    auto upload_rank = [&](int r) -> bool {
        rt_.bind_thread(r);
        auto & b = bufs_[bank][r];
        if (!rt_.memcpy_h2d(r, b.ar_recv.ptr,    l00_branch.data(), l00_branch.size() * sizeof(uint16_t), false) ||
            !rt_.memcpy_h2d(r, b.mhc_post_a.ptr, l00_post.data(),   l00_post.size() * sizeof(float), false) ||
            !rt_.memcpy_h2d(r, b.mhc_pre_a.ptr,  l00_pre.data(),    l00_pre.size() * sizeof(float), false) ||
            !rt_.memcpy_h2d(r, b.mhc_comb_a.ptr, l00_comb.data(),   l00_comb.size() * sizeof(float), false) ||
            !rt_.memcpy_h2d(r, b.valid_mask.ptr, vmask.data(),      vmask.size(), false)) {
            return false;
        }
        for (int ratio = 0; ratio <= 2; ++ratio) {
            auto &       m  = b.meta_r[(size_t) ratio];
            const auto & hm = hmeta[ratio];
            if (!rt_.memcpy_h2d(r, m.positions.ptr, pos.data(), pos.size() * sizeof(int32_t), false) ||
                !rt_.memcpy_h2d(r, m.cos.ptr, hm.cos.data(), hm.cos.size() * sizeof(float), false) ||
                !rt_.memcpy_h2d(r, m.sin.ptr, hm.sin.data(), hm.sin.size() * sizeof(float), false)) {
                return false;
            }
            if (ratio > 0) {
                if (!rt_.memcpy_h2d(r, m.slots.ptr, hm.slots.data(), hm.slots.size() * sizeof(int32_t), false) ||
                    (!hm.ends.empty() && !rt_.memcpy_h2d(r, m.ends.ptr, hm.ends.data(), hm.ends.size() * sizeof(int32_t), false)) ||
                    (!hm.ccos.empty() && !rt_.memcpy_h2d(r, m.ccos.ptr, hm.ccos.data(), hm.ccos.size() * sizeof(float), false)) ||
                    (!hm.csin.empty() && !rt_.memcpy_h2d(r, m.csin.ptr, hm.csin.data(), hm.csin.size() * sizeof(float), false)) ||
                    !rt_.memcpy_h2d(r, m.valid_lengths.ptr, hm.valid_lengths.data(), hm.valid_lengths.size() * sizeof(int32_t), false) ||
                    !rt_.memcpy_h2d(r, m.block_counts.ptr, hm.block_counts.data(), hm.block_counts.size() * sizeof(int32_t), false)) {
                    return false;
                }
            }
        }
        return true;
    };
    (void) sched;
    for (int r = 0; r < cfg_.world; ++r) {
        if (!upload_rank(r)) return false;
    }
    return true;
}

bool dsv41_rank_engine::download_output_bf16(uint16_t * out_bf16, int rows) {
    const size_t bytes = (size_t) rows * (size_t) cfg_.hidden * sizeof(uint16_t);
    return rt_.memcpy_d2h(0, out_bf16, buf(0).residual.ptr, bytes);
}

const mc_kernel_handle * dsv41_rank_engine::find_kernel(int rank, const std::string & role) const {
    if (rank < 0 || rank >= (int) kernels_.size()) return nullptr;
    auto it = kernels_[rank].find(role);
    return it == kernels_[rank].end() ? nullptr : &it->second;
}

bool dsv41_rank_engine::has_kernel(int rank, const std::string & role) const {
    return find_kernel(rank, role) != nullptr;
}

int dsv41_rank_engine::loaded_kernel_count(int rank) const {
    if (mp_active()) return mp_->caps().loaded_kernel_count;
    if (rank < 0 || rank >= (int) kernels_.size()) return 0;
    return (int) kernels_[rank].size();
}

bool dsv41_rank_engine::tribucket_active(int rank) const {
    if (mp_active()) return mp_->caps().tribucket_active != 0;
    if (!use_tribucket_ || rank < 0 || rank >= (int) resolved_.size()) return false;
    return resolved_[rank].has_tribucket;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_bucket_attn(int rank, int rows, int layer) const {
    if (!tribucket_active(rank) || layer < 0 || layer >= DSV41_LAYERS) return nullptr;
    const int ebi = dsv41_exact_bucket_index(rows);
    if (const auto * k = resolved_[rank].attn_bucket[ebi][layer]) return k;
    return resolved_[rank].attn_bucket[dsv41_bucket_index(rows)][layer];
}

const mc_kernel_handle * dsv41_rank_engine::resolve_bucket_attn_batched(int rank, int rows, int layer) const {
    if (!tribucket_active(rank) || layer < 0 || layer >= DSV41_LAYERS) return nullptr;
    const int ebi = dsv41_exact_bucket_index(rows);
    if (const auto * k = resolved_[rank].attn_batched_bucket[ebi][layer]) return k;
    return resolved_[rank].attn_batched_bucket[dsv41_bucket_index(rows)][layer];
}

const mc_kernel_handle * dsv41_rank_engine::resolve_bucket_attn_batched_carry(int rank, int rows) const {
    if (!tribucket_active(rank)) return nullptr;
    const int ebi = dsv41_exact_bucket_index(rows);
    if (const auto * k = resolved_[rank].attn_batched_carry_full[ebi]) return k;
    return resolved_[rank].attn_batched_carry_full[dsv41_bucket_index(rows)];
}

const mc_kernel_handle * dsv41_rank_engine::resolve_bucket_layer_fused(int rank, int rows, int layer) const {
    if (!tribucket_active(rank) || layer < 0 || layer >= DSV41_LAYERS) return nullptr;
    return resolved_[rank].layer_fused_bucket[dsv41_exact_bucket_index(rows)][layer];
}

const mc_kernel_handle * dsv41_rank_engine::resolve_bucket_layer_fused_carry(int rank, int rows) const {
    if (!tribucket_active(rank)) return nullptr;
    return resolved_[rank].layer_fused_carry_full[dsv41_exact_bucket_index(rows)];
}

const mc_kernel_handle * dsv41_rank_engine::resolve_bucket_moe(int rank, int rows) const {
    if (!tribucket_active(rank)) return nullptr;
    const int ebi = dsv41_exact_bucket_index(rows);
    if (const auto * k = resolved_[rank].moe_bucket[ebi]) return k;
    return resolved_[rank].moe_bucket[dsv41_bucket_index(rows)];
}

bool dsv41_rank_engine::using_mxfp8_lm_head(int rank) const {
    if (mp_active()) return mp_->caps().using_mxfp8_lm_head != 0;
    if (rank < 0 || rank >= (int) resolved_.size()) return false;
    if (cfg_.lm_head_fmt == dsv41_lm_head_fmt::BF16) return false;
    for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
        if (resolved_[(size_t) rank].lm_head_bucket_mxfp8[bi] != nullptr) return true;
    }
    return false;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_bucket_lm_head(int rank, int rows) const {
    if (!tribucket_active(rank)) return nullptr;
    auto pick = [&](int bi) -> const mc_kernel_handle * {
        if (cfg_.lm_head_fmt != dsv41_lm_head_fmt::BF16 && resolved_[rank].lm_head_bucket_mxfp8[bi]) {
            return resolved_[rank].lm_head_bucket_mxfp8[bi];
        }
        return resolved_[rank].lm_head_bucket[bi];
    };
    const int ebi = dsv41_exact_bucket_index(rows);
    if (const auto * k = pick(ebi)) return k;
    return pick(dsv41_bucket_index(rows));
}

const mc_kernel_handle * dsv41_rank_engine::resolve_bucket_dspark_main_proj(int rank, int rows) const {
    if (!tribucket_active(rank)) return nullptr;
    const int ebi = dsv41_exact_bucket_index(rows);
    if (const auto * k = resolved_[rank].dspark_main_proj[ebi]) return k;
    return resolved_[rank].dspark_main_proj[dsv41_bucket_index(rows)];
}

const mc_kernel_handle * dsv41_rank_engine::resolve_neulink_add(int rank, int rows, bool is_odd) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    if (rows == 2048) {
        return is_odd ? resolved_[rank].neulink_add_odd_2048 : resolved_[rank].neulink_add_even_2048;
    }
    for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
        if (DSV41_BUCKET_ROWS[bi] == rows) {
            return is_odd ? resolved_[rank].neulink_add_odd_bucket[(size_t) bi]
                          : resolved_[rank].neulink_add_even_bucket[(size_t) bi];
        }
    }
    return nullptr;
}

bool dsv41_rank_engine::bind_neulink_add_call(int                      rank,
                                              const mc_kernel_handle * k,
                                              void *                   sym_ptr,
                                              size_t                   full_bytes,
                                              dsv41_kernel_call &      out_call) {
    out_call = {};
    if (!k || !sym_ptr || full_bytes == 0) return false;
    if (rank < 0 || rank >= (int) neulink_dummy_io_.size()) return false;
    if (!neulink_dummy_io_[(size_t) rank].ptr) {
        neulink_dummy_io_[(size_t) rank] = rt_.alloc(rank, 256u);
    }
    void * dummy_p = neulink_dummy_io_[(size_t) rank].ptr;

    out_call.handle = k;
    out_call.group  = 0;
    if (k->input_names.empty() && k->output_names.empty()) {
        // Pure NeuLink kernel with 0 runtime IO or HOST_SIM metadata-free handle.
        return true;
    }

    std::map<std::string, mc_io_tensor> in_m;
    std::map<std::string, mc_io_tensor> out_m;
    for (size_t i = 0; i < k->input_names.size() && i < k->input_bytes.size(); ++i) {
        const std::string & nm = k->input_names[i];
        const uint64_t      nb = k->input_bytes[i];
        if (nm == "buffer" || nm == "partial") {
            in_m[nm] = { sym_ptr, full_bytes };
        } else if (dummy_p && nb <= 256u) {
            in_m[nm] = { dummy_p, nb };
        }
    }
    for (size_t i = 0; i < k->output_names.size() && i < k->output_bytes.size(); ++i) {
        const std::string & nm = k->output_names[i];
        const uint64_t      nb = k->output_bytes[i];
        if (nm == "buffer" || nm == "partial") {
            out_m[nm] = { sym_ptr, full_bytes };
        } else if (dummy_p && nb <= 256u) {
            out_m[nm] = { dummy_p, nb };
        }
    }
    return dsv41_bind_named_io(*k, in_m, out_m, out_call, 0);
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_attn(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    return resolved_[rank].dspark_mtp_attn;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_moe(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    return resolved_[rank].dspark_mtp_moe;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_head(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    if (using_mxfp8_lm_head(rank) && resolved_[rank].dspark_mtp_head_mxfp8) {
        return resolved_[rank].dspark_mtp_head_mxfp8;
    }
    if (resolved_[rank].dspark_mtp_head_fused) return resolved_[rank].dspark_mtp_head_fused;
    return resolved_[rank].dspark_mtp_head_mxfp8;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_layer_fused_t5(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    return resolved_[rank].dspark_mtp_layer_fused_t5;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_head_t5(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    if (using_mxfp8_lm_head(rank) && resolved_[rank].dspark_mtp_head_mxfp8_t5) {
        return resolved_[rank].dspark_mtp_head_mxfp8_t5;
    }
    if (resolved_[rank].dspark_mtp_head_fused_t5) return resolved_[rank].dspark_mtp_head_fused_t5;
    return resolved_[rank].dspark_mtp_head_mxfp8_t5;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_batched_layer_fused_t20(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    return resolved_[rank].dspark_mtp_batched_fused_t20;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_head_t20(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    if (using_mxfp8_lm_head(rank) && resolved_[rank].dspark_mtp_head_mxfp8_t20) {
        return resolved_[rank].dspark_mtp_head_mxfp8_t20;
    }
    if (resolved_[rank].dspark_mtp_head_fused_t20) return resolved_[rank].dspark_mtp_head_fused_t20;
    return resolved_[rank].dspark_mtp_head_mxfp8_t20;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_batched8_layer_fused_t40(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    return resolved_[rank].dspark_mtp_batched8_fused_t40;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_head_t40(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    if (using_mxfp8_lm_head(rank) && resolved_[rank].dspark_mtp_head_mxfp8_t40) {
        return resolved_[rank].dspark_mtp_head_mxfp8_t40;
    }
    if (resolved_[rank].dspark_mtp_head_fused_t40) return resolved_[rank].dspark_mtp_head_fused_t40;
    return resolved_[rank].dspark_mtp_head_mxfp8_t40;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_attn_batched(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    return resolved_[rank].dspark_mtp_attn_batched;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_moe_t32(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    return resolved_[rank].dspark_mtp_moe_t32;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_head_t32(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    if (using_mxfp8_lm_head(rank) && resolved_[rank].dspark_mtp_head_mxfp8_t32) {
        return resolved_[rank].dspark_mtp_head_mxfp8_t32;
    }
    if (resolved_[rank].dspark_mtp_head_fused_t32) return resolved_[rank].dspark_mtp_head_fused_t32;
    return resolved_[rank].dspark_mtp_head_mxfp8_t32;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_attn_batched8(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    return resolved_[rank].dspark_mtp_attn_batched8;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_moe_t64(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    return resolved_[rank].dspark_mtp_moe_t64;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_dspark_mtp_head_t64(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    if (using_mxfp8_lm_head(rank) && resolved_[rank].dspark_mtp_head_mxfp8_t64) {
        return resolved_[rank].dspark_mtp_head_mxfp8_t64;
    }
    if (resolved_[rank].dspark_mtp_head_fused_t64) return resolved_[rank].dspark_mtp_head_fused_t64;
    return resolved_[rank].dspark_mtp_head_mxfp8_t64;
}

std::vector<const mc_kernel_handle *> dsv41_rank_engine::resolve_moe_kernels(int rows, bool is_prefill) const {
    const char * role = dsv41_moe_role_for_rows(rows, is_prefill);
    std::vector<const mc_kernel_handle *> moe_k(cfg_.world, nullptr);
    for (int r = 0; r < cfg_.world; ++r) {
        if (const mc_kernel_handle * bk = resolve_bucket_moe(r, rows)) {
            moe_k[r] = bk;
            continue;
        }
        moe_k[r] = find_kernel(r, role);
        if (!moe_k[r]) moe_k[r] = find_kernel(r, is_prefill ? "moe_pre" : "moe_ver4");
    }
    return moe_k;
}

decltype(dsv41_step_ops::moe) dsv41_rank_engine::make_moe_op(int slot, int rows, size_t full_bytes, bool is_prefill,
                                                      bool in_graph_comm, bool with_valid_mask, bool tap_dspark) {
    auto moe_k = resolve_moe_kernels(rows, is_prefill);
    return [this, slot, moe_k = std::move(moe_k), rows, full_bytes, in_graph_comm, with_valid_mask, is_prefill, tap_dspark](
               int rank, int layer, int /*wave*/, const uint16_t * host_attn_full, uint16_t * host_moe_partial) {
        rt_.bind_thread(rank);
        auto & b = bufs_[slot][rank];
        if (!in_graph_comm && host_attn_full) {
            rt_.memcpy_h2d(rank, b.attn_full.ptr, host_attn_full, full_bytes);
        }
        const mc_kernel_handle * k = nullptr;
        if (layer >= DSV41_LAYERS) {
            k = resolved_[rank].dspark_mtp_moe ? resolved_[rank].dspark_mtp_moe : resolved_[rank].dspark_draft;
        } else {
            k = moe_k[rank];
        }
        const uint32_t group = (layer >= DSV41_LAYERS) ? (uint32_t) (layer - DSV41_LAYERS) : (uint32_t) layer;
        if (k) {
            const mc_io_tensor in[3] = {
                { b.attn_full.ptr, full_bytes },
                { b.residual.ptr, full_bytes },
                { b.valid_mask.ptr, (size_t) rows },
            };
            const mc_io_tensor out[1] = { { b.moe_partial.ptr, full_bytes } };
            rt_.execute_raw(*k, group, in, with_valid_mask ? 3 : 2, out, 1, cfg_.async_stream);
        }
        if (tap_dspark && !is_prefill && layer >= 37 && layer <= 39 && rows <= DSV41_DSPARK_BLOCK_SIZE) {
            const size_t tap_off = (size_t) (layer - 37) * full_bytes;
            rt_.memcpy_d2d(rank, static_cast<uint8_t *>(b.dspark_taps.ptr) + tap_off, b.moe_partial.ptr, full_bytes);
        }
        if (!in_graph_comm && host_moe_partial) {
            rt_.memcpy_d2h(rank, host_moe_partial, b.moe_partial.ptr, full_bytes);
        }
    };
}

dsv41_step_ops dsv41_rank_engine::make_step_ops(bool is_prefill, int rows, bool in_graph_comm) {
    ensure_buffers(rows);
    const int    slot        = active_slot_;
    const size_t h_bytes     = (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t local_bytes = (size_t) std::max(1, (rows + cfg_.world - 1) / cfg_.world) * h_bytes;
    const size_t full_bytes  = (size_t) rows * h_bytes;

    dsv41_step_ops ops;
    ops.attn = [this, slot, is_prefill, rows, local_bytes, in_graph_comm](
                   int rank, int layer, int /*wave*/, uint16_t * host_local_out) {
        rt_.bind_thread(rank);
        auto & b = bufs_[slot][rank];
        const auto & res = resolved_[rank];
        const mc_kernel_handle * k = nullptr;
        if (layer >= DSV41_LAYERS) {
            k = res.dspark_mtp_attn ? res.dspark_mtp_attn : res.dspark_draft;
        } else if (const mc_kernel_handle * bk = resolve_bucket_attn(rank, rows, layer)) {
            k = bk;
        } else {
            k = is_prefill ? res.attn_pre_dp4[layer] : res.attn_ver_dp4[layer];
        }
        const uint32_t group = (layer >= DSV41_LAYERS) ? (uint32_t) (layer - DSV41_LAYERS) : (uint32_t) layer;
        if (k) {
            const mc_io_tensor in[1]  = { { b.residual.ptr, local_bytes } };
            const mc_io_tensor out[1] = { { b.attn_local.ptr, local_bytes } };
            rt_.execute_raw(*k, group, in, 1, out, 1, cfg_.async_stream);
        }
        if (!in_graph_comm && host_local_out) rt_.memcpy_d2h(rank, host_local_out, b.attn_local.ptr, local_bytes);
    };
    ops.moe = make_moe_op(slot, rows, full_bytes, is_prefill, in_graph_comm, /*with_valid_mask=*/false, /*tap_dspark=*/true);
    ops.ced_project = [this, slot](int rank, int wave) {
        rt_.bind_thread(rank);
        auto & b = bufs_[slot][rank];
        if (const mc_kernel_handle * k = resolved_[rank].ced_project) {
            const mc_io_tensor in[1]  = { { b.residual.ptr, b.residual.bytes } };
            const mc_io_tensor out[2] = { { b.ced_kv.ptr, b.ced_kv.bytes }, { b.ced_idx.ptr, b.ced_idx.bytes } };
            rt_.execute_raw(*k, (uint32_t) wave, in, 1, out, 2, cfg_.async_stream);
        }
    };
    if (cfg_.async_stream) ops.sync_rank = [this](int rank) { rt_.sync(rank); };
    return ops;
}

dsv41_step_ops dsv41_rank_engine::make_dp4_step_ops(const dsv41_batch_plan & bp, bool in_graph_comm) {
    const int merged_rows = std::max(1, bp.merged_moe_rows);
    const int local_rows  = std::max(1, bp.local_rows_per_rank);
    ensure_buffers(merged_rows);
    const int slot = active_slot_;
    if (!bp.valid_mask.empty()) {
        for (int r = 0; r < cfg_.world; ++r) {
            rt_.memcpy_h2d(r, bufs_[slot][r].valid_mask.ptr, bp.valid_mask.data(),
                           std::min(bp.valid_mask.size(), bufs_[slot][r].valid_mask.bytes));
        }
    }
    const size_t h_bytes     = (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t local_bytes = (size_t) local_rows * h_bytes;
    const size_t full_bytes  = (size_t) merged_rows * h_bytes;

    dsv41_step_ops ops;
    ops.attn_mode        = dsv41_attn_parallel_mode::DP4_ALLGATHER;
    ops.device_side_comm = false;
    ops.attn = [this, slot, local_rows, local_bytes, in_graph_comm](
                   int rank, int layer, int /*wave*/, uint16_t * host_local_out) {
        rt_.bind_thread(rank);
        auto & b = bufs_[slot][rank];
        const auto & res = resolved_[rank];
        const mc_kernel_handle * k = nullptr;
        if (layer >= DSV41_LAYERS) {
            k = res.dspark_mtp_attn ? res.dspark_mtp_attn : res.dspark_draft;
        } else if (const mc_kernel_handle * bk = resolve_bucket_attn(rank, local_rows, layer)) {
            k = bk;
        } else {
            k = res.attn_ver_dp4[layer];
        }
        const uint32_t group = (layer >= DSV41_LAYERS) ? (uint32_t) (layer - DSV41_LAYERS) : (uint32_t) layer;
        if (k) {
            const mc_io_tensor in[1]  = { { b.residual.ptr, local_bytes } };
            const mc_io_tensor out[1] = { { b.attn_local.ptr, local_bytes } };
            rt_.execute_raw(*k, group, in, 1, out, 1, cfg_.async_stream);
        }
        if (!in_graph_comm && host_local_out) rt_.memcpy_d2h(rank, host_local_out, b.attn_local.ptr, local_bytes);
    };
    ops.moe = make_moe_op(slot, merged_rows, full_bytes, /*is_prefill=*/false, in_graph_comm, /*with_valid_mask=*/true, /*tap_dspark=*/false);
    if (cfg_.async_stream) ops.sync_rank = [this](int rank) { rt_.sync(rank); };
    return ops;
}

dsv41_step_ops dsv41_rank_engine::make_tp4_step_ops(bool is_prefill, int rows, bool in_graph_comm) {
    ensure_buffers(rows);
    const int    slot       = active_slot_;
    const size_t full_bytes = (size_t) rows * (size_t) cfg_.hidden * sizeof(uint16_t);

    dsv41_step_ops ops;
    ops.attn_mode        = dsv41_attn_parallel_mode::TP4_ALLREDUCE;
    ops.device_side_comm = in_graph_comm;
    ops.engram_apply = [this, slot, full_bytes](int rank, int layer, int /*wave*/) {
        rt_.bind_thread(rank);
        rt_.wait_dma_event_on_compute(rank);
        auto & b = bufs_[slot][rank];
        if (const mc_kernel_handle * k = resolved_[rank].engram_fused) {
            const mc_io_tensor in[2]  = { { b.residual.ptr, full_bytes }, { b.engram_feat.ptr, b.engram_feat.bytes } };
            const mc_io_tensor out[1] = { { b.residual.ptr, full_bytes } };
            rt_.execute_raw(*k, (uint32_t) layer, in, 2, out, 1, cfg_.async_stream);
        }
    };
    ops.attn = [this, slot, is_prefill, rows, full_bytes, in_graph_comm](
                   int rank, int layer, int /*wave*/, uint16_t * host_full_out) {
        rt_.bind_thread(rank);
        auto & b = bufs_[slot][rank];
        const auto & res = resolved_[rank];
        const mc_kernel_handle * k = nullptr;
        if (layer >= DSV41_LAYERS) {
            k = res.dspark_mtp_attn ? res.dspark_mtp_attn : res.dspark_draft;
        } else if (const mc_kernel_handle * bk = resolve_bucket_attn(rank, rows, layer)) {
            k = bk;
        } else {
            k = is_prefill ? res.attn_pre_tp4[layer] : res.attn_ver_tp4[layer];
        }
        const uint32_t group = (layer >= DSV41_LAYERS) ? (uint32_t) (layer - DSV41_LAYERS) : (uint32_t) layer;
        if (k) {
            const mc_io_tensor in[1]  = { { b.residual.ptr, full_bytes } };
            const mc_io_tensor out[1] = { { b.attn_full.ptr, full_bytes } };
            rt_.execute_raw(*k, group, in, 1, out, 1, cfg_.async_stream);
        }
        if (!in_graph_comm && host_full_out) rt_.memcpy_d2h(rank, host_full_out, b.attn_full.ptr, full_bytes);
    };
    ops.moe = make_moe_op(slot, rows, full_bytes, is_prefill, in_graph_comm, /*with_valid_mask=*/true, /*tap_dspark=*/false);
    if (cfg_.async_stream) ops.sync_rank = [this](int rank) { rt_.sync(rank); };
    return ops;
}

dsv41_step_ops dsv41_rank_engine::make_replicated_decode_ops(int rows, bool in_graph_comm) {
    ensure_buffers(rows);
    const int    slot       = active_slot_;
    const size_t full_bytes = (size_t) rows * (size_t) cfg_.hidden * sizeof(uint16_t);

    dsv41_step_ops ops;
    ops.attn_mode        = dsv41_attn_parallel_mode::REPLICATED_NO_COMM;
    ops.device_side_comm = in_graph_comm;
    ops.attn = [this, slot, rows, full_bytes](int rank, int layer, int /*wave*/, uint16_t * /*unused*/) {
        rt_.bind_thread(rank);
        auto & b = bufs_[slot][rank];
        const auto & res = resolved_[rank];
        const mc_kernel_handle * k = nullptr;
        if (layer >= DSV41_LAYERS) {
            k = res.dspark_mtp_attn ? res.dspark_mtp_attn : res.dspark_draft;
        } else if (const mc_kernel_handle * bk = resolve_bucket_attn(rank, rows, layer)) {
            k = bk;
        } else {
            k = res.attn_ver_dp4[layer];
        }
        const uint32_t group = (layer >= DSV41_LAYERS) ? (uint32_t) (layer - DSV41_LAYERS) : (uint32_t) layer;
        if (k) {
            const mc_io_tensor in[1]  = { { b.residual.ptr, full_bytes } };
            const mc_io_tensor out[1] = { { b.attn_full.ptr, full_bytes } };
            rt_.execute_raw(*k, group, in, 1, out, 1, cfg_.async_stream);
        }
    };
    ops.moe = make_moe_op(slot, rows, full_bytes, /*is_prefill=*/false, in_graph_comm, /*with_valid_mask=*/false, /*tap_dspark=*/true);
    if (cfg_.async_stream) ops.sync_rank = [this](int rank) { rt_.sync(rank); };
    return ops;
}

bool dsv41_rank_engine::prefetch_engram_async(int rank, const uint16_t * feat_bf16, int rows) {
    ensure_buffers(rows);
    auto & b = buf(rank);
    const size_t bytes = (size_t) rows * 6144u * sizeof(uint16_t);
    const void * src = feat_bf16;
    if (b.pinned_engram && b.pinned_bytes >= bytes) {
        std::memcpy(b.pinned_engram, feat_bf16, bytes);
        src = b.pinned_engram;
    }
    if (!rt_.memcpy_h2d_dma(rank, b.engram_feat.ptr, src, bytes)) {
        return false;
    }
    return rt_.record_dma_event(rank);
}

bool dsv41_rank_engine::run_dspark_seed(int rank, int rows) {
    const mc_kernel_handle * k = resolve_bucket_dspark_main_proj(rank, rows);
    if (!k) k = resolved_[rank].dspark_seed;
    if (!k) return true;
    auto & b = buf(rank);
    const mc_io_tensor in[1]  = { { b.dspark_taps.ptr, b.dspark_taps.bytes } };
    const mc_io_tensor out[1] = { { b.dspark_seed.ptr, b.dspark_seed.bytes } };
    return rt_.execute_raw(*k, 0, in, 1, out, 1, false);
}

vocab_shard_top1 dsv41_rank_engine::read_lm_head_top1(int rank, int rows, int row) {
    return read_lm_head_top1_bank(rank, active_slot_, rows, row);
}

vocab_shard_top1 dsv41_rank_engine::read_lm_head_top1_bank(int rank, int bank, int rows, int row) {
    const int bidx = std::clamp(bank, 0, DSV41_SHARED_BANK);
    ensure_buffers_for_bank(bidx, rows);
    const mc_kernel_handle * lm_fused = resolve_bucket_lm_head(rank, rows);
    if (!lm_fused) lm_fused = resolved_[(size_t) rank].lm_head_fused;
    if (!lm_fused) {
        return run_lm_head_top1(rank, rows, row);
    }
    auto &  b        = bufs_[(size_t) bidx][(size_t) rank];
    float   vals[4]  = { -1e30f, -1e30f, -1e30f, -1e30f };
    int32_t ids[4]   = { 0, 0, 0, 0 };
    const size_t r_idx = (size_t) std::clamp(row, 0, std::max(0, rows - 1));
    rt_.memcpy_d2h(rank, vals, static_cast<const float *>(b.lm_max_val.ptr) + r_idx * 4u, 4u * sizeof(float));
    rt_.memcpy_d2h(rank, ids, static_cast<const int32_t *>(b.lm_argmax.ptr) + r_idx * 4u, 4u * sizeof(int32_t));
    vocab_shard_top1 best;
    for (int c = 0; c < 4; ++c) {
        if (vals[c] > best.val) {
            best.val = vals[c];
            best.id  = ids[c];
        }
    }
    return best;
}

bool dsv41_rank_engine::read_lm_head_top1_all_rows(int bank, int rows, multichip_scheduler & sched,
                                                   std::vector<vocab_shard_top1> & out_top1) {
    if (mp_active()) return mp_->read_lm_head_top1_all_rows(bank, rows, out_top1);
    if (!ready_ || rows <= 0) return false;
    const int bidx = std::clamp(bank, 0, DSV41_SHARED_BANK);
    ensure_buffers_for_bank(bidx, rows);
    const mc_kernel_handle * lm_fused = resolve_bucket_lm_head(0, rows);
    if (!lm_fused) lm_fused = resolved_[0].lm_head_fused;
    if (!lm_fused) {
        out_top1.assign((size_t) rows, {});
        std::vector<vocab_shard_top1> rt1((size_t) cfg_.world);
        for (int row = 0; row < rows; ++row) {
            sched.run_ranks([&](int rank) { rt1[(size_t) rank] = run_lm_head_top1(rank, rows, row); });
            out_top1[(size_t) row] = dsv41_reduce_vocab_top1(rt1.data(), cfg_.world);
        }
        return true;
    }
    const size_t n4 = (size_t) rows * 4u;
    std::vector<std::vector<float>>   r_vals((size_t) cfg_.world, std::vector<float>(n4, -1e30f));
    std::vector<std::vector<int32_t>> r_ids((size_t) cfg_.world, std::vector<int32_t>(n4, 0));
    sched.run_ranks([&](int rank) {
        rt_.bind_thread(rank);
        auto & b = bufs_[(size_t) bidx][(size_t) rank];
        rt_.memcpy_d2h(rank, r_vals[(size_t) rank].data(), b.lm_max_val.ptr, n4 * sizeof(float), false);
        rt_.memcpy_d2h(rank, r_ids[(size_t) rank].data(),  b.lm_argmax.ptr,  n4 * sizeof(int32_t), false);
    });
    out_top1.resize((size_t) rows);
    for (int row = 0; row < rows; ++row) {
        vocab_shard_top1 gbest;
        for (int r = 0; r < cfg_.world; ++r) {
            const float *   vp = r_vals[(size_t) r].data() + (size_t) row * 4u;
            const int32_t * ip = r_ids[(size_t) r].data()  + (size_t) row * 4u;
            for (int c = 0; c < 4; ++c) {
                if (vp[c] > gbest.val) {
                    gbest.val = vp[c];
                    gbest.id  = ip[c];
                }
            }
        }
        out_top1[(size_t) row] = gbest;
    }
    return true;
}

vocab_shard_top1 dsv41_rank_engine::run_lm_head_top1(int rank, int rows, int row) {
    ensure_buffers(rows);
    auto & b = buf(rank);
    const size_t full_bytes = (size_t) rows * (size_t) cfg_.hidden * sizeof(uint16_t);

    const mc_kernel_handle * lm_fused = resolve_bucket_lm_head(rank, rows);
    if (!lm_fused) lm_fused = resolved_[rank].lm_head_fused;
    if (lm_fused) {
        const size_t res_bytes  = (size_t) rows * DSV41_HC_STREAMS * (size_t) cfg_.hidden * sizeof(uint16_t);
        const size_t pre_bytes  = (size_t) rows * DSV41_HC_STREAMS * sizeof(float);
        const size_t comb_bytes = (size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
        std::map<std::string, mc_io_tensor> in_lm = {
            { "residual",     { b.residual.ptr, res_bytes } },
            { "incoming_pre", { b.mhc_pre_a.ptr, pre_bytes } },
            { "prev_branch",  { b.ar_recv.ptr, full_bytes } },
            { "prev_post",    { b.mhc_post_a.ptr, pre_bytes } },
            { "prev_comb",    { b.mhc_comb_a.ptr, comb_bytes } },
        };
        if (rank < (int) weights_.size() && weights_[(size_t) rank].loaded) {
            for (const auto & [wn, wb] : weights_[(size_t) rank].lm_head) {
                if (wb.ptr) in_lm[wn] = { wb.ptr, wb.bytes };
            }
        }
        const std::map<std::string, mc_io_tensor> out_lm = {
            { "local_argmax",  { b.lm_argmax.ptr, (size_t) rows * 4u * sizeof(int32_t) } },
            { "local_max_val", { b.lm_max_val.ptr, (size_t) rows * 4u * sizeof(float) } },
        };
        dsv41_kernel_call lm_call;
        if (!lm_fused->output_names.empty() && dsv41_bind_named_io(*lm_fused, in_lm, out_lm, lm_call, 0)) {
            rt_.execute_raw(*lm_fused, 0, lm_call.inputs.data(), lm_call.inputs.size(),
                            lm_call.outputs.data(), lm_call.outputs.size(), false);
        } else {
            const mc_io_tensor in[1]  = { { b.residual.ptr, res_bytes } };
            const mc_io_tensor out[2] = {
                { b.lm_max_val.ptr, (size_t) rows * 4u * sizeof(float) },
                { b.lm_argmax.ptr, (size_t) rows * 4u * sizeof(int32_t) },
            };
            rt_.execute_raw(*lm_fused, 0, in, 1, out, 2, false);
        }
        float   vals[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
        int32_t ids[4]  = { 0, 0, 0, 0 };
        const size_t r_idx = (size_t) std::min(row, rows - 1);
        rt_.memcpy_d2h(rank, vals, static_cast<const float *>(b.lm_max_val.ptr) + r_idx * 4u, 4u * sizeof(float));
        rt_.memcpy_d2h(rank, ids, static_cast<const int32_t *>(b.lm_argmax.ptr) + r_idx * 4u, 4u * sizeof(int32_t));
        vocab_shard_top1 best;
        for (int c = 0; c < 4; ++c) {
            if (vals[c] > best.val) {
                best.val = vals[c];
                best.id  = ids[c];
            }
        }
        return best;
    }

    if (const mc_kernel_handle * fin = resolved_[rank].finish_res) {
        const mc_io_tensor in[2]  = { { b.moe_partial.ptr, full_bytes }, { b.residual.ptr, full_bytes } };
        const mc_io_tensor out[1] = { { b.residual.ptr, full_bytes } };
        rt_.execute_raw(*fin, 0, in, 2, out, 1, false);
    }

    const int    vocab_shard = (cfg_.vocab_size + cfg_.world - 1) / cfg_.world;
    const size_t shard_bytes = (size_t) rows * (size_t) vocab_shard * sizeof(float);
    if (const mc_kernel_handle * lm = resolved_[rank].lm_head) {
        const mc_io_tensor in[1]  = { { b.residual.ptr, full_bytes } };
        const mc_io_tensor out[1] = { { b.logits_shard.ptr, shard_bytes } };
        rt_.execute_raw(*lm, 0, in, 1, out, 1, false);
    }

    std::vector<float> host_row(vocab_shard, -1e30f);
    const size_t       row_off = (size_t) std::min(row, rows - 1) * (size_t) vocab_shard * sizeof(float);
    rt_.memcpy_d2h(rank, host_row.data(), static_cast<const uint8_t *>(b.logits_shard.ptr) + row_off,
                   (size_t) vocab_shard * sizeof(float));

    vocab_shard_top1 best;
    best.id = rank * vocab_shard;
    for (int i = 0; i < vocab_shard; ++i) {
        if (host_row[i] > best.val) {
            best.val = host_row[i];
            best.id  = rank * vocab_shard + i;
        }
    }
    return best;
}

bool dsv41_pread_file_slice(const std::string & path, uint64_t offset, void * dst, size_t bytes) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint8_t * out = static_cast<uint8_t *>(dst);
    size_t    done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, out + done, bytes - done, (off_t) (offset + done));
        if (n <= 0) {
            ::close(fd);
            return false;
        }
        done += (size_t) n;
    }
    ::close(fd);
    return true;
}


bool dsv41_bind_named_io(const mc_kernel_handle &                    k,
                         const std::map<std::string, mc_io_tensor> & in_by_name,
                         const std::map<std::string, mc_io_tensor> & out_by_name,
                         dsv41_kernel_call &                         out,
                         uint32_t                                    group) {
    out        = {};
    out.handle = &k;
    out.group  = group;

    if (!k.input_names.empty() || !k.output_names.empty()) {
        out.inputs.resize(k.input_names.size());
        for (size_t i = 0; i < k.input_names.size(); ++i) {
            const mc_io_tensor * found = nullptr;
            if (auto it = in_by_name.find(k.input_names[i]); it != in_by_name.end() && it->second.ptr) {
                found = &it->second;
            } else if (auto oit = out_by_name.find(k.input_names[i]); oit != out_by_name.end() && oit->second.ptr) {
                found = &oit->second;
            }
            if (!found) {
                std::fprintf(stderr, "[dsv41] ERROR: bind_named_io rank=%d kernel='%s' missing input[%zu]='%s'\n",
                             k.rank, k.role.c_str(), i, k.input_names[i].c_str());
                std::fflush(stderr);
                return false;
            }
            const size_t need = (i < k.input_bytes.size()) ? k.input_bytes[i] : 0;
            if (need > 0 && found->bytes < need) {
                std::fprintf(stderr,
                             "[dsv41] ERROR: bind_named_io rank=%d kernel='%s' input[%zu]='%s' too small (got=%zu < need=%zu)\n",
                             k.rank, k.role.c_str(), i, k.input_names[i].c_str(), found->bytes, need);
                std::fflush(stderr);
                return false;
            }
            out.inputs[i] = { found->ptr, (need > 0) ? need : found->bytes };
        }
        out.outputs.resize(k.output_names.size());
        for (size_t i = 0; i < k.output_names.size(); ++i) {
            auto it = out_by_name.find(k.output_names[i]);
            if (it == out_by_name.end() || !it->second.ptr) {
                std::fprintf(stderr, "[dsv41] ERROR: bind_named_io rank=%d kernel='%s' missing output[%zu]='%s'\n",
                             k.rank, k.role.c_str(), i, k.output_names[i].c_str());
                std::fflush(stderr);
                return false;
            }
            const size_t need = (i < k.output_bytes.size()) ? k.output_bytes[i] : 0;
            if (need > 0 && it->second.bytes < need) {
                std::fprintf(stderr,
                             "[dsv41] ERROR: bind_named_io rank=%d kernel='%s' output[%zu]='%s' too small (got=%zu < need=%zu)\n",
                             k.rank, k.role.c_str(), i, k.output_names[i].c_str(), it->second.bytes, need);
                std::fflush(stderr);
                return false;
            }
            out.outputs[i] = { it->second.ptr, (need > 0) ? need : it->second.bytes };
        }
        return true;
    }

    // HOST_SIM / nameless metadata fallback: bind deterministically in map key order.
    out.inputs.reserve(in_by_name.size());
    for (const auto & [name, t] : in_by_name) {
        (void) name;
        out.inputs.push_back(t);
    }
    out.outputs.reserve(out_by_name.size());
    for (const auto & [name, t] : out_by_name) {
        (void) name;
        out.outputs.push_back(t);
    }
    return true;
}

bool dsv41_rank_engine::load_checkpoint_weights(const dsv41_safetensors_index & idx, bool force_in_sim) {
    if (mp_active()) return mp_->load_checkpoint_weights();
    if (!ready_) return false;
    if (rt_.kind() == mc_backend_kind::HOST_SIM && !force_in_sim) {
        return true;
    }
    if (!idx.loaded()) {
        return false;
    }

    const auto t_start        = std::chrono::steady_clock::now();
    auto       elapsed_sec    = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };
    const bool use_mxfp4      = (cfg_.precision == dsv41_weight_precision::MXFP4);
    const bool use_hybrid4    = (cfg_.precision == dsv41_weight_precision::HYBRID4);
    const bool q4_dense       = use_mxfp4 || use_hybrid4;
    const bool use_mxfp8_head = using_mxfp8_lm_head(0);
    const int  world          = cfg_.world;
    const int  sh_w           = shard_world();
    const int  n_experts_tot  = 384;
    const int  n_local_exp    = n_experts_tot / std::max(1, sh_w);
    const int  vocab_shard    = (cfg_.vocab_size + std::max(1, sh_w) - 1) / std::max(1, sh_w);
    const int  n_threads      = dsv41_load_threads();
    const bool verbose        = (rt_.kind() == mc_backend_kind::AXCL);
    const char * prec_name    = use_mxfp4 ? "mxfp4" : (use_hybrid4 ? "hybrid4" : "native");

    if (verbose) {
        std::fprintf(stderr,
                     "[dsv41] loading weights (world=%d, precision=%s, lm_head=%s, threads=%d, fast_pack=%d)...\n",
                     world, prec_name, use_mxfp8_head ? "mxfp8" : "bf16",
                     n_threads, dsv41_fast_pack_enabled() ? 1 : 0);
        std::fflush(stderr);
    }

    for (int r = 0; r < world; ++r) {
        weights_[(size_t) r].free_all(rt_);
    }

    auto upload_raw = [&](int r, std::map<std::string, mc_buffer> & dst_map,
                          const std::string & io_name, const void * host_ptr, size_t nbytes) -> bool {
        if (!host_ptr || nbytes == 0) return false;
        mc_buffer mb = rt_.alloc(r, nbytes);
        if (!mb.ptr) return false;
        if (!rt_.memcpy_h2d(r, mb.ptr, host_ptr, nbytes, false)) {
            rt_.free(mb);
            return false;
        }
        dst_map[io_name] = mb;
        return true;
    };

    // Host-packed tensor batch for broadcast to all `world` ranks in parallel (replicated Attn + MoE shared/common).
    struct host_blob {
        std::string          io_name;
        std::vector<uint8_t> data;
    };

    auto stage_direct = [&](std::vector<host_blob> & out, const std::string & io_name, const std::string & st_name) -> bool {
        const auto * loc = idx.find(st_name);
        if (!loc || loc->nbytes == 0) return false;
        std::vector<uint8_t> tmp(loc->nbytes);
        if (!idx.pread_tensor(st_name, tmp.data(), tmp.size())) return false;
        out.push_back({ io_name, std::move(tmp) });
        return true;
    };

    auto f32_to_bf16_vec = [](const float * src, size_t n) -> std::vector<uint16_t> {
        std::vector<uint16_t> out(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &src[i], sizeof(u));
            const uint32_t lsb = (u >> 16) & 1u;
            out[i]             = static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
        }
        return out;
    };

    auto stage_bf16_cast = [&](std::vector<host_blob> & out, const std::string & io_name, const std::string & st_name) -> bool {
        const auto * loc = idx.find(st_name);
        if (!loc || loc->nbytes == 0) return false;
        if (loc->dtype == "F32") {
            const size_t       n = loc->nbytes / sizeof(float);
            std::vector<float> f32(n);
            if (!idx.pread_tensor(st_name, f32.data(), f32.size() * sizeof(float))) return false;
            std::vector<uint16_t> bf16 = f32_to_bf16_vec(f32.data(), n);
            std::vector<uint8_t>  raw(n * sizeof(uint16_t));
            std::memcpy(raw.data(), bf16.data(), raw.size());
            out.push_back({ io_name, std::move(raw) });
            return true;
        }
        return stage_direct(out, io_name, st_name);
    };

    auto expand_e8m0_block32 = [](const uint8_t * src, int64_t rows, int64_t g32, int64_t srows) -> std::vector<uint8_t> {
        std::vector<uint8_t> sc((size_t) rows * (size_t) g32, 127u);
        if (srows == rows) {
            std::memcpy(sc.data(), src, sc.size());
        } else {
            const int64_t rb = std::max<int64_t>(1, rows / std::max<int64_t>(1, srows));
            for (int64_t r = 0; r < rows; ++r) {
                const int64_t sr = std::min<int64_t>(srows - 1, r / rb);
                std::memcpy(sc.data() + (size_t) r * (size_t) g32, src + (size_t) sr * (size_t) g32, (size_t) g32);
            }
        }
        return sc;
    };

    auto k_tile_size = [](int64_t width, int64_t max_tile) -> int64_t {
        const int64_t lim = (std::min(width, max_tile) / 32) * 32;
        for (int64_t t = lim; t >= 32; t -= 32) {
            if ((width % t) == 0) return t;
        }
        return std::min(width, (int64_t) 32);
    };

    // Exact match to weights_native.tile_decode_weight_fp8: [N, K_blocks, inner] -> [K_blocks, N, inner]
    auto tile_decode_pair = [&](std::vector<host_blob> & blobs,
                                const std::string & w_io, const std::string & s_io,
                                int64_t rows, int64_t cols, int64_t max_tile, bool is_mxfp4) {
        if (blobs.size() < 2) return;
        auto & wb = blobs[blobs.size() - 2];
        auto & sb = blobs[blobs.size() - 1];
        if (wb.io_name != w_io || sb.io_name != s_io) return;
        const int64_t tile   = k_tile_size(cols, max_tile);
        const int64_t blocks = cols / tile;
        if (blocks <= 1) return;
        const int64_t w_inner = is_mxfp4 ? (tile / 2) : tile;
        const int64_t w_row   = is_mxfp4 ? (cols / 2) : cols;
        const int64_t s_inner = tile / 32;
        const int64_t s_row   = cols / 32;
        std::vector<uint8_t> wt(wb.data.size());
        std::vector<uint8_t> st(sb.data.size());
        for (int64_t b = 0; b < blocks; ++b) {
            for (int64_t r = 0; r < rows; ++r) {
                std::memcpy(wt.data() + ((size_t) b * (size_t) rows + (size_t) r) * (size_t) w_inner,
                            wb.data.data() + (size_t) r * (size_t) w_row + (size_t) b * (size_t) w_inner,
                            (size_t) w_inner);
                std::memcpy(st.data() + ((size_t) b * (size_t) rows + (size_t) r) * (size_t) s_inner,
                            sb.data.data() + (size_t) r * (size_t) s_row + (size_t) b * (size_t) s_inner,
                            (size_t) s_inner);
            }
        }
        wb.data = std::move(wt);
        sb.data = std::move(st);
    };

    auto stage_quant_pair = [&](std::vector<host_blob> & out,
                                const std::string & w_io, const std::string & s_io,
                                const std::string & w_st, const std::string & s_st,
                                bool pack_mxfp4, int64_t decode_tile = 0) -> bool {
        const auto * wloc = idx.find(w_st);
        if (!wloc || wloc->shape.size() < 2) return false;
        const int64_t rows = wloc->shape[0];
        const int64_t cols = wloc->shape[1];
        if (rows <= 0 || cols <= 0 || (cols % 32) != 0) return false;
        const int64_t g32  = cols / 32;
        const auto *  sloc = !s_st.empty() ? idx.find(s_st) : nullptr;
        if (wloc->dtype == "BF16" || wloc->dtype == "F32") {
            std::vector<uint16_t> bf16((size_t) rows * (size_t) cols);
            if (wloc->dtype == "F32") {
                std::vector<float> f32((size_t) rows * (size_t) cols);
                if (!idx.pread_tensor(w_st, f32.data(), f32.size() * sizeof(float))) return false;
                bf16 = f32_to_bf16_vec(f32.data(), f32.size());
            } else {
                if (!idx.pread_tensor(w_st, bf16.data(), bf16.size() * sizeof(uint16_t))) return false;
            }
            std::vector<uint8_t> sc((size_t) rows * (size_t) g32);
            if (pack_mxfp4) {
                std::vector<uint8_t> q((size_t) rows * (size_t) (cols / 2));
                dsv41_pack_bf16_to_mxfp4_g32(bf16.data(), q.data(), sc.data(), rows, cols);
                out.push_back({ w_io, std::move(q) });
                out.push_back({ s_io, std::move(sc) });
                return true;
            }
            std::vector<uint8_t> q((size_t) rows * (size_t) cols);
            dsv41_pack_bf16_to_mxfp8_g32(bf16.data(), q.data(), sc.data(), rows, cols);
            out.push_back({ w_io, std::move(q) });
            out.push_back({ s_io, std::move(sc) });
            return true;
        }
        if (wloc->dtype == "F8_E4M3" && sloc && sloc->nbytes > 0) {
            std::vector<uint8_t> fp8((size_t) rows * (size_t) cols);
            if (!idx.pread_tensor(w_st, fp8.data(), fp8.size())) return false;
            if (sloc->dtype == "F8_E8M0" || sloc->dtype == "U8") {
                std::vector<uint8_t> raw_sc(sloc->nbytes);
                if (!idx.pread_tensor(s_st, raw_sc.data(), raw_sc.size())) return false;
                const int64_t        srows = (sloc->shape.size() >= 2) ? sloc->shape[0] : std::max<int64_t>(1, rows / 32);
                std::vector<uint8_t> sc    = expand_e8m0_block32(raw_sc.data(), rows, g32, srows);
                if (!pack_mxfp4) {
                    out.push_back({ w_io, std::move(fp8) });
                    out.push_back({ s_io, std::move(sc) });
                    if (decode_tile > 0) tile_decode_pair(out, w_io, s_io, rows, cols, decode_tile, false);
                    return true;
                }
                // Convert F8_E4M3 + per-32 E8M0 [rows, g32] -> MXFP4 [rows, cols/2] + E8M0 [rows, g32] (12-thread exact).
                std::vector<uint8_t> q((size_t) rows * (size_t) (cols / 2));
                std::vector<uint8_t> sc4((size_t) rows * (size_t) g32);
                dsv41_mxfp8_g32_to_mxfp4_g32(fp8.data(), sc.data(), q.data(), sc4.data(), rows, cols);
                out.push_back({ w_io, std::move(q) });
                out.push_back({ s_io, std::move(sc4) });
                if (decode_tile > 0) tile_decode_pair(out, w_io, s_io, rows, cols, decode_tile, true);
                return true;
            }
            if (sloc->nbytes >= sizeof(float)) {
                std::vector<float> bs(sloc->nbytes / sizeof(float));
                if (!idx.pread_tensor(s_st, bs.data(), bs.size() * sizeof(float))) return false;
                const int64_t        scols = (sloc->shape.size() >= 2) ? sloc->shape[1] : std::max<int64_t>(1, cols / 128);
                std::vector<uint8_t> sc((size_t) rows * (size_t) g32);
                if (pack_mxfp4) {
                    std::vector<uint8_t> q((size_t) rows * (size_t) (cols / 2));
                    dsv41_fp8_block128_to_mxfp4_g32(fp8.data(), bs.data(), q.data(), sc.data(), rows, cols, scols);
                    out.push_back({ w_io, std::move(q) });
                    out.push_back({ s_io, std::move(sc) });
                    return true;
                }
                std::vector<uint8_t> q((size_t) rows * (size_t) cols);
                dsv41_fp8_block128_to_mxfp8_g32(fp8.data(), bs.data(), q.data(), sc.data(), rows, cols, scols);
                out.push_back({ w_io, std::move(q) });
                out.push_back({ s_io, std::move(sc) });
                return true;
            }
        }
        return false;
    };

    auto broadcast_blobs = [&](const std::vector<host_blob> & blobs,
                               auto && get_dst_map) {
        if (blobs.empty()) return;
        if (world == 1) {
            rt_.bind_thread(0);
            auto & dm = get_dst_map(0);
            for (const auto & b : blobs) upload_raw(0, dm, b.io_name, b.data.data(), b.data.size());
            return;
        }
        std::vector<std::thread> ths;
        ths.reserve((size_t) world);
        for (int r = 0; r < world; ++r) {
            ths.emplace_back([&, r]() {
                rt_.bind_thread(r);
                auto & dm = get_dst_map(r);
                for (const auto & b : blobs) upload_raw(r, dm, b.io_name, b.data.data(), b.data.size());
            });
        }
        for (auto & th : ths) th.join();
    };

    // Reusable double-buffered host staging for EP4 experts (bounds peak host RAM to ~2 ranks/layer).
    struct exp_stage_buf {
        std::vector<uint8_t> gu_q;
        std::vector<uint8_t> gu_s;
        std::vector<uint8_t> dn_q;
        std::vector<uint8_t> dn_s;
    };
    exp_stage_buf exp_bufs[2];

    // 1. 40-Layer Attention (replicated: pack ONCE, broadcast to all 4 cards) + EP4 MoE (parallel pack + overlapped H2D)
    for (int l = 0; l < DSV41_LAYERS; ++l) {
        const std::string p    = "layers." + std::to_string(l) + ".";
        const auto        spec = dsv41_describe_layer(l);

        // 1a. Pack replicated Attention weights ONCE on host (multi-threaded inside each packer)
        std::vector<host_blob> attn_blobs;
        attn_blobs.reserve(28);
        stage_direct(attn_blobs, "norm", p + "attn_norm.weight");
        stage_direct(attn_blobs, "nq",   p + "attn.q_norm.weight");
        stage_direct(attn_blobs, "nkv",  p + "attn.kv_norm.weight");
        const bool need_tp4 = (attn_need_tp4_ && sh_w > 1);
        const bool need_rep = (attn_need_rep_ || !need_tp4);
        if (need_rep) {
            if (use_mxfp4) {
                stage_bf16_cast(attn_blobs, "sink", p + "attn.attn_sink");
            } else {
                stage_direct(attn_blobs, "sink", p + "attn.attn_sink");
            }
        }
        stage_direct(attn_blobs, "base", p + "hc_attn_base");
        stage_direct(attn_blobs, "gain", p + "hc_attn_scale");
        if (use_mxfp4) {
            stage_quant_pair(attn_blobs, "hc", "hc_scale", p + "hc_attn_fn", "", true);
        } else {
            stage_bf16_cast(attn_blobs, "hc", p + "hc_attn_fn");
        }
        const int64_t non_swa_tile       = (spec.mode != dsv41_layer_mode::SWA) ? (use_mxfp4 ? 1024 : 512) : 0;
        const int64_t dense_non_swa_tile = (spec.mode != dsv41_layer_mode::SWA) ? (q4_dense ? 1024 : 512) : 0;
        stage_quant_pair(attn_blobs, "wqa", "sqa", p + "attn.wq_a.weight", p + "attn.wq_a.scale", use_mxfp4);
        stage_quant_pair(attn_blobs, "wkv", "skv", p + "attn.wkv.weight",  p + "attn.wkv.scale",  use_mxfp4);
        if (need_rep) {
            stage_quant_pair(attn_blobs, "wqb", "sqb", p + "attn.wq_b.weight", p + "attn.wq_b.scale", q4_dense, dense_non_swa_tile);
            stage_quant_pair(attn_blobs, "woa", "soa", p + "attn.wo_a.weight", p + "attn.wo_a.scale", q4_dense);
            stage_quant_pair(attn_blobs, "wob", "sob", p + "attn.wo_b.weight", p + "attn.wo_b.scale", q4_dense, dense_non_swa_tile);
        }
        if (need_tp4) {
            // TP=4 Attention sharding (16 heads / 2 o_groups per chip):
            //   sink [64] -> row-shard [16]
            //   wqb  [32768, 1280] -> row-shard [8192, 1280] (+ optional 3D decode tile [4, 8192, 320])
            //   woa  [8192, 4096]  -> row-shard [2048, 4096]
            //   wob  [5120, 8192]  -> col-shard [5120, 2048] (+ optional 3D decode tile [4, 5120, 512])
            std::vector<host_blob> full_sink, full_wqb, full_woa, full_wob;
            if (use_mxfp4) stage_bf16_cast(full_sink, "sink", p + "attn.attn_sink");
            else           stage_direct(full_sink,    "sink", p + "attn.attn_sink");
            stage_quant_pair(full_wqb, "wqb", "sqb", p + "attn.wq_b.weight", p + "attn.wq_b.scale", q4_dense, /*decode_tile=*/0);
            stage_quant_pair(full_woa, "woa", "soa", p + "attn.wo_a.weight", p + "attn.wo_a.scale", q4_dense, /*decode_tile=*/0);
            stage_quant_pair(full_wob, "wob", "sob", p + "attn.wo_b.weight", p + "attn.wo_b.scale", q4_dense, /*decode_tile=*/0);

            const auto * l_wqb = idx.find(p + "attn.wq_b.weight");
            const auto * l_woa = idx.find(p + "attn.wo_a.weight");
            const auto * l_wob = idx.find(p + "attn.wo_b.weight");
            std::vector<std::thread> ths;
            ths.reserve((size_t) world);
            for (int r = 0; r < world; ++r) {
                ths.emplace_back([&, r]() {
                    rt_.bind_thread(r);
                    const int gr = shard_rank(r);
                    auto & dm = weights_[(size_t) r].attn_tp4[l];
                    if (!full_sink.empty()) {
                        const size_t sb = full_sink[0].data.size() / (size_t) sh_w;
                        upload_raw(r, dm, "sink", full_sink[0].data.data() + (size_t) gr * sb, sb);
                    }
                    if (full_wqb.size() == 2 && l_wqb && l_wqb->shape.size() >= 2) {
                        const int64_t r_full = l_wqb->shape[0], c_full = l_wqb->shape[1];
                        const int64_t r_sh   = r_full / sh_w;
                        const size_t  wb_sh  = full_wqb[0].data.size() / (size_t) sh_w;
                        const size_t  sb_sh  = full_wqb[1].data.size() / (size_t) sh_w;
                        std::vector<host_blob> sh(2);
                        sh[0].io_name = "wqb";
                        sh[0].data.assign(full_wqb[0].data.begin() + (ptrdiff_t) ((size_t) gr * wb_sh),
                                          full_wqb[0].data.begin() + (ptrdiff_t) ((size_t) (gr + 1) * wb_sh));
                        sh[1].io_name = "sqb";
                        sh[1].data.assign(full_wqb[1].data.begin() + (ptrdiff_t) ((size_t) gr * sb_sh),
                                          full_wqb[1].data.begin() + (ptrdiff_t) ((size_t) (gr + 1) * sb_sh));
                        if (dense_non_swa_tile > 0) tile_decode_pair(sh, "wqb", "sqb", r_sh, c_full, dense_non_swa_tile, q4_dense);
                        upload_raw(r, dm, "wqb", sh[0].data.data(), sh[0].data.size());
                        upload_raw(r, dm, "sqb", sh[1].data.data(), sh[1].data.size());
                    }
                    if (full_woa.size() == 2 && l_woa && l_woa->shape.size() >= 2) {
                        const size_t wb_sh = full_woa[0].data.size() / (size_t) sh_w;
                        const size_t sb_sh = full_woa[1].data.size() / (size_t) sh_w;
                        upload_raw(r, dm, "woa", full_woa[0].data.data() + (size_t) gr * wb_sh, wb_sh);
                        upload_raw(r, dm, "soa", full_woa[1].data.data() + (size_t) gr * sb_sh, sb_sh);
                    }
                    if (full_wob.size() == 2 && l_wob && l_wob->shape.size() >= 2) {
                        const int64_t r_full   = l_wob->shape[0], c_full = l_wob->shape[1];
                        const int64_t c_sh     = c_full / sh_w;
                        const size_t  w_row_b  = (size_t) (q4_dense ? (c_full / 2) : c_full);
                        const size_t  w_sh_b   = (size_t) (q4_dense ? (c_sh / 2)   : c_sh);
                        const size_t  s_row_b  = (size_t) (c_full / 32);
                        const size_t  s_sh_b   = (size_t) (c_sh / 32);
                        std::vector<host_blob> sh(2);
                        sh[0].io_name = "wob";
                        sh[0].data.resize((size_t) r_full * w_sh_b);
                        sh[1].io_name = "sob";
                        sh[1].data.resize((size_t) r_full * s_sh_b);
                        for (int64_t row = 0; row < r_full; ++row) {
                            std::memcpy(sh[0].data.data() + (size_t) row * w_sh_b,
                                        full_wob[0].data.data() + (size_t) row * w_row_b + (size_t) gr * w_sh_b,
                                        w_sh_b);
                            std::memcpy(sh[1].data.data() + (size_t) row * s_sh_b,
                                        full_wob[1].data.data() + (size_t) row * s_row_b + (size_t) gr * s_sh_b,
                                        s_sh_b);
                        }
                        if (dense_non_swa_tile > 0) tile_decode_pair(sh, "wob", "sob", r_full, c_sh, dense_non_swa_tile, q4_dense);
                        upload_raw(r, dm, "wob", sh[0].data.data(), sh[0].data.size());
                        upload_raw(r, dm, "sob", sh[1].data.data(), sh[1].data.size());
                    }
                });
            }
            for (auto & th : ths) th.join();
        }

        if (spec.mode == dsv41_layer_mode::FULL || spec.mode == dsv41_layer_mode::PUBLISH) {
            stage_quant_pair(attn_blobs, "wc", "sc", p + "attn.compressor.wkv.weight", "", use_mxfp4);
            stage_direct(attn_blobs, "nc", p + "attn.compressor.norm.weight");
            if (spec.mode == dsv41_layer_mode::FULL) {
                stage_quant_pair(attn_blobs, "wg", "sg", p + "attn.compressor.wgate.weight", "", use_mxfp4);
            }
            stage_quant_pair(attn_blobs, "wk", "sk", p + "attn.indexer.wk.weight", "", use_mxfp4);
            stage_direct(attn_blobs, "nk", p + "attn.indexer.k_norm.weight");
            const int64_t wi_tile = (!use_mxfp4 || spec.mode == dsv41_layer_mode::FULL) ? non_swa_tile : 0;
            stage_quant_pair(attn_blobs, "wi", "si", p + "attn.indexer.wq_b.weight", p + "attn.indexer.wq_b.scale", use_mxfp4, wi_tile);
            stage_quant_pair(attn_blobs, "wh", "sh", p + "attn.indexer.weights_proj.weight", "", use_mxfp4);
        } else if (spec.mode == dsv41_layer_mode::REINDEX) {
            stage_quant_pair(attn_blobs, "wi", "si", p + "attn.indexer.wq_b.weight", p + "attn.indexer.wq_b.scale", use_mxfp4, non_swa_tile);
            stage_quant_pair(attn_blobs, "wh", "sh", p + "attn.indexer.weights_proj.weight", "", use_mxfp4);
        }

        // 1b. Pack replicated MoE common + shared_experts ONCE on host
        std::vector<host_blob> moe_common_blobs;
        moe_common_blobs.reserve(12);
        stage_direct(moe_common_blobs, "norm",        p + "ffn_norm.weight");
        stage_direct(moe_common_blobs, "base",        p + "hc_ffn_base");
        stage_direct(moe_common_blobs, "gain",        p + "hc_ffn_scale");
        if (!use_mxfp4) {
            stage_direct(moe_common_blobs, "router_bf16", p + "ffn.gate.weight");
        }
        stage_direct(moe_common_blobs, "bias",        p + "ffn.gate.bias");
        if (use_mxfp4) {
            stage_quant_pair(moe_common_blobs, "hc", "hc_scale", p + "hc_ffn_fn", "", true);
        } else {
            stage_bf16_cast(moe_common_blobs, "hc", p + "hc_ffn_fn");
        }
        // Parallel H2D broadcast of replicated Attn + MoE common weights across all `world` cards!
        broadcast_blobs(attn_blobs,       [&](int r) -> auto & { return weights_[(size_t) r].attn[l]; });
        broadcast_blobs(moe_common_blobs, [&](int r) -> auto & { return weights_[(size_t) r].moe[l]; });

        // 1b-ii. TP4-sharded shared_experts (`shared_down` split=1, `router_shared_gate_up` split=0 + core/K-block pack)
        {
            const auto * sw2 = idx.find(p + "ffn.shared_experts.w2.weight");
            const auto * ss2 = idx.find(p + "ffn.shared_experts.w2.scale");
            if (sw2 && sw2->shape.size() >= 2 && sw2->dtype == "F8_E4M3" && ss2 && (ss2->dtype == "F8_E8M0" || ss2->dtype == "U8")) {
                const int64_t r2 = sw2->shape[0], c2 = sw2->shape[1], g2 = c2 / 32;
                const int64_t sc2 = c2 / std::max(1, sh_w), sg2 = sc2 / 32;
                std::vector<uint8_t> w2_all((size_t) r2 * (size_t) c2);
                std::vector<uint8_t> s2_raw(ss2->nbytes);
                idx.pread_tensor(p + "ffn.shared_experts.w2.weight", w2_all.data(), w2_all.size());
                idx.pread_tensor(p + "ffn.shared_experts.w2.scale",  s2_raw.data(), s2_raw.size());
                const int64_t sr2 = (ss2->shape.size() >= 2) ? ss2->shape[0] : std::max<int64_t>(1, r2 / 32);
                auto s2_all = expand_e8m0_block32(s2_raw.data(), r2, g2, sr2);
                for (int r = 0; r < world; ++r) {
                    const int gr = shard_rank(r);
                    std::vector<uint8_t> w2_sh((size_t) r2 * (size_t) sc2);
                    std::vector<uint8_t> s2_sh((size_t) r2 * (size_t) sg2);
                    for (int64_t row = 0; row < r2; ++row) {
                        std::memcpy(w2_sh.data() + (size_t) row * (size_t) sc2,
                                    w2_all.data() + (size_t) row * (size_t) c2 + (size_t) gr * (size_t) sc2, (size_t) sc2);
                        std::memcpy(s2_sh.data() + (size_t) row * (size_t) sg2,
                                    s2_all.data() + (size_t) row * (size_t) g2 + (size_t) gr * (size_t) sg2, (size_t) sg2);
                    }
                    rt_.bind_thread(r);
                    if (q4_dense) {
                        std::vector<uint8_t> w2_q4((size_t) r2 * (size_t) (sc2 / 2));
                        std::vector<uint8_t> s2_q4((size_t) r2 * (size_t) sg2);
                        dsv41_mxfp8_g32_to_mxfp4_g32(w2_sh.data(), s2_sh.data(), w2_q4.data(), s2_q4.data(), r2, sc2);
                        upload_raw(r, weights_[(size_t) r].moe[l], "shared_down",       w2_q4.data(), w2_q4.size());
                        upload_raw(r, weights_[(size_t) r].moe[l], "shared_down_scale", s2_q4.data(), s2_q4.size());
                    } else {
                        upload_raw(r, weights_[(size_t) r].moe[l], "shared_down",       w2_sh.data(), w2_sh.size());
                        upload_raw(r, weights_[(size_t) r].moe[l], "shared_down_scale", s2_sh.data(), s2_sh.size());
                    }
                }
            } else if (sw2) {
                std::vector<host_blob> fb;
                stage_quant_pair(fb, "shared_down", "shared_down_scale",
                                 p + "ffn.shared_experts.w2.weight", p + "ffn.shared_experts.w2.scale", use_mxfp4);
                broadcast_blobs(fb, [&](int r) -> auto & { return weights_[(size_t) r].moe[l]; });
            }

            const auto * sw1 = idx.find(p + "ffn.shared_experts.w1.weight");
            const auto * sw3 = idx.find(p + "ffn.shared_experts.w3.weight");
            const auto * ss1 = idx.find(p + "ffn.shared_experts.w1.scale");
            const auto * ss3 = idx.find(p + "ffn.shared_experts.w3.scale");
            if (sw1 && sw3 && sw1->shape.size() >= 2 && sw3->shape.size() >= 2 &&
                sw1->dtype == "F8_E4M3" && ss1 && ss3 && (ss1->dtype == "F8_E8M0" || ss1->dtype == "U8")) {
                const int64_t r1 = sw1->shape[0], c = sw1->shape[1], g32 = c / 32;
                const int64_t r_sh = r1 / std::max(1, sh_w);
                const int64_t tile = k_tile_size(c, 1024), blocks = c / tile, s_tile = tile / 32;
                std::vector<uint8_t> w1_all((size_t) r1 * (size_t) c), w3_all((size_t) r1 * (size_t) c);
                std::vector<uint8_t> s1_raw(ss1->nbytes), s3_raw(ss3->nbytes);
                idx.pread_tensor(p + "ffn.shared_experts.w1.weight", w1_all.data(), w1_all.size());
                idx.pread_tensor(p + "ffn.shared_experts.w3.weight", w3_all.data(), w3_all.size());
                idx.pread_tensor(p + "ffn.shared_experts.w1.scale",  s1_raw.data(), s1_raw.size());
                idx.pread_tensor(p + "ffn.shared_experts.w3.scale",  s3_raw.data(), s3_raw.size());
                const int64_t sr1 = (ss1->shape.size() >= 2) ? ss1->shape[0] : std::max<int64_t>(1, r1 / 32);
                const int64_t sr3 = (ss3->shape.size() >= 2) ? ss3->shape[0] : std::max<int64_t>(1, r1 / 32);
                auto s1_all = expand_e8m0_block32(s1_raw.data(), r1, g32, sr1);
                auto s3_all = expand_e8m0_block32(s3_raw.data(), r1, g32, sr3);
                const int64_t c_rows = r_sh / 4;
                const auto *  gloc   = use_mxfp4 ? idx.find(p + "ffn.gate.weight") : nullptr;
                if (use_mxfp4 && gloc && gloc->shape.size() >= 2 && gloc->shape[1] == c && (gloc->shape[0] % 4) == 0) {
                    // Exact match to ax_kernels/weights.py::pack_router_shared(router, sw1_r, sw3_r):
                    // [core=4, K_block=5, row=(r_gate/4 + c_rows + c_rows)=384, inner_q=512 / inner_s=32]
                    const int64_t r_gate = gloc->shape[0];
                    const int64_t g_rows = r_gate / 4;
                    const int64_t tot_cr = g_rows + 2 * c_rows;
                    const int64_t q_tile = tile / 2;
                    const int64_t c_half = c / 2;

                    std::vector<uint16_t> g_bf16((size_t) r_gate * (size_t) c);
                    if (gloc->dtype == "F32") {
                        std::vector<float> gf32((size_t) r_gate * (size_t) c);
                        idx.pread_tensor(p + "ffn.gate.weight", gf32.data(), gf32.size() * sizeof(float));
                        g_bf16 = f32_to_bf16_vec(gf32.data(), gf32.size());
                    } else {
                        idx.pread_tensor(p + "ffn.gate.weight", g_bf16.data(), g_bf16.size() * sizeof(uint16_t));
                    }
                    std::vector<uint8_t> g_q4((size_t) r_gate * (size_t) c_half);
                    std::vector<uint8_t> g_s4((size_t) r_gate * (size_t) g32);
                    dsv41_pack_bf16_to_mxfp4_g32(g_bf16.data(), g_q4.data(), g_s4.data(), r_gate, c);

                    std::vector<uint8_t> w1_q4((size_t) r1 * (size_t) c_half), s1_q4((size_t) r1 * (size_t) g32);
                    std::vector<uint8_t> w3_q4((size_t) r1 * (size_t) c_half), s3_q4((size_t) r1 * (size_t) g32);
                    dsv41_mxfp8_g32_to_mxfp4_g32(w1_all.data(), s1_all.data(), w1_q4.data(), s1_q4.data(), r1, c);
                    dsv41_mxfp8_g32_to_mxfp4_g32(w3_all.data(), s3_all.data(), w3_q4.data(), s3_q4.data(), r1, c);

                    for (int r = 0; r < world; ++r) {
                        const int64_t r0 = (int64_t) shard_rank(r) * r_sh;
                        std::vector<uint8_t> pq((size_t) 4 * (size_t) blocks * (size_t) tot_cr * (size_t) q_tile);
                        std::vector<uint8_t> ps((size_t) 4 * (size_t) blocks * (size_t) tot_cr * (size_t) s_tile);
                        for (int64_t core = 0; core < 4; ++core) {
                            for (int64_t b = 0; b < blocks; ++b) {
                                const size_t blk_base = ((size_t) core * (size_t) blocks + (size_t) b) * (size_t) tot_cr;
                                for (int64_t ch = 0; ch < g_rows; ++ch) {
                                    const int64_t src_row = core * g_rows + ch;
                                    const size_t  dst_row = blk_base + (size_t) ch;
                                    std::memcpy(pq.data() + dst_row * (size_t) q_tile, g_q4.data() + (size_t) src_row * (size_t) c_half + (size_t) b * (size_t) q_tile, (size_t) q_tile);
                                    std::memcpy(ps.data() + dst_row * (size_t) s_tile, g_s4.data() + (size_t) src_row * (size_t) g32    + (size_t) b * (size_t) s_tile, (size_t) s_tile);
                                }
                                for (int64_t ch = 0; ch < c_rows; ++ch) {
                                    const int64_t src_row = r0 + core * c_rows + ch;
                                    const size_t  dst_g   = blk_base + (size_t) g_rows + (size_t) ch;
                                    const size_t  dst_u   = blk_base + (size_t) g_rows + (size_t) c_rows + (size_t) ch;
                                    std::memcpy(pq.data() + dst_g * (size_t) q_tile, w1_q4.data() + (size_t) src_row * (size_t) c_half + (size_t) b * (size_t) q_tile, (size_t) q_tile);
                                    std::memcpy(pq.data() + dst_u * (size_t) q_tile, w3_q4.data() + (size_t) src_row * (size_t) c_half + (size_t) b * (size_t) q_tile, (size_t) q_tile);
                                    std::memcpy(ps.data() + dst_g * (size_t) s_tile, s1_q4.data() + (size_t) src_row * (size_t) g32    + (size_t) b * (size_t) s_tile, (size_t) s_tile);
                                    std::memcpy(ps.data() + dst_u * (size_t) s_tile, s3_q4.data() + (size_t) src_row * (size_t) g32    + (size_t) b * (size_t) s_tile, (size_t) s_tile);
                                }
                            }
                        }
                        rt_.bind_thread(r);
                        upload_raw(r, weights_[(size_t) r].moe[l], "router_shared_gate_up", pq.data(), pq.size());
                        upload_raw(r, weights_[(size_t) r].moe[l], "router_shared_scale",   ps.data(), ps.size());
                    }
                } else if (use_hybrid4) {
                    // Hybrid4: BF16 router_bf16 separate + pure MXFP4 shared_gate_up [core=4, K_block=5, part=2, c_rows, tile/2]
                    const int64_t c_half = c / 2, q_tile = tile / 2;
                    std::vector<uint8_t> w1_q4((size_t) r1 * (size_t) c_half), s1_q4((size_t) r1 * (size_t) g32);
                    std::vector<uint8_t> w3_q4((size_t) r1 * (size_t) c_half), s3_q4((size_t) r1 * (size_t) g32);
                    dsv41_mxfp8_g32_to_mxfp4_g32(w1_all.data(), s1_all.data(), w1_q4.data(), s1_q4.data(), r1, c);
                    dsv41_mxfp8_g32_to_mxfp4_g32(w3_all.data(), s3_all.data(), w3_q4.data(), s3_q4.data(), r1, c);
                    for (int r = 0; r < world; ++r) {
                        const int64_t r0 = (int64_t) shard_rank(r) * r_sh;
                        std::vector<uint8_t> pq((size_t) 4 * (size_t) blocks * 2u * (size_t) c_rows * (size_t) q_tile);
                        std::vector<uint8_t> ps((size_t) 4 * (size_t) blocks * 2u * (size_t) c_rows * (size_t) s_tile);
                        for (int64_t core = 0; core < 4; ++core) {
                            for (int64_t b = 0; b < blocks; ++b) {
                                for (int64_t ch = 0; ch < c_rows; ++ch) {
                                    const int64_t src_row = r0 + core * c_rows + ch;
                                    const size_t  dst_g   = (((size_t) core * (size_t) blocks + (size_t) b) * 2u + 0u) * (size_t) c_rows + (size_t) ch;
                                    const size_t  dst_u   = (((size_t) core * (size_t) blocks + (size_t) b) * 2u + 1u) * (size_t) c_rows + (size_t) ch;
                                    std::memcpy(pq.data() + dst_g * (size_t) q_tile, w1_q4.data() + (size_t) src_row * (size_t) c_half + (size_t) b * (size_t) q_tile, (size_t) q_tile);
                                    std::memcpy(pq.data() + dst_u * (size_t) q_tile, w3_q4.data() + (size_t) src_row * (size_t) c_half + (size_t) b * (size_t) q_tile, (size_t) q_tile);
                                    std::memcpy(ps.data() + dst_g * (size_t) s_tile, s1_q4.data() + (size_t) src_row * (size_t) g32    + (size_t) b * (size_t) s_tile, (size_t) s_tile);
                                    std::memcpy(ps.data() + dst_u * (size_t) s_tile, s3_q4.data() + (size_t) src_row * (size_t) g32    + (size_t) b * (size_t) s_tile, (size_t) s_tile);
                                }
                            }
                        }
                        rt_.bind_thread(r);
                        upload_raw(r, weights_[(size_t) r].moe[l], "router_shared_gate_up", pq.data(), pq.size());
                        upload_raw(r, weights_[(size_t) r].moe[l], "router_shared_scale",   ps.data(), ps.size());
                    }
                } else {
                    // Native MXFP8: exact match to pack_shared_gate_up_fp8: [core=4, K_block=5, part=2 (gate,up), c_rows=r_sh/4, inner]
                    for (int r = 0; r < world; ++r) {
                        const int64_t r0 = (int64_t) shard_rank(r) * r_sh;
                        std::vector<uint8_t> pq((size_t) 4 * (size_t) blocks * 2u * (size_t) c_rows * (size_t) tile);
                        std::vector<uint8_t> ps((size_t) 4 * (size_t) blocks * 2u * (size_t) c_rows * (size_t) s_tile);
                        for (int64_t core = 0; core < 4; ++core) {
                            for (int64_t b = 0; b < blocks; ++b) {
                                for (int64_t ch = 0; ch < c_rows; ++ch) {
                                    const int64_t src_row = r0 + core * c_rows + ch;
                                    const size_t  dst_g   = (((size_t) core * (size_t) blocks + (size_t) b) * 2u + 0u) * (size_t) c_rows + (size_t) ch;
                                    const size_t  dst_u   = (((size_t) core * (size_t) blocks + (size_t) b) * 2u + 1u) * (size_t) c_rows + (size_t) ch;
                                    std::memcpy(pq.data() + dst_g * (size_t) tile, w1_all.data() + (size_t) src_row * (size_t) c + (size_t) b * (size_t) tile, (size_t) tile);
                                    std::memcpy(pq.data() + dst_u * (size_t) tile, w3_all.data() + (size_t) src_row * (size_t) c + (size_t) b * (size_t) tile, (size_t) tile);
                                    std::memcpy(ps.data() + dst_g * (size_t) s_tile, s1_all.data() + (size_t) src_row * (size_t) g32 + (size_t) b * (size_t) s_tile, (size_t) s_tile);
                                    std::memcpy(ps.data() + dst_u * (size_t) s_tile, s3_all.data() + (size_t) src_row * (size_t) g32 + (size_t) b * (size_t) s_tile, (size_t) s_tile);
                                }
                            }
                        }
                        rt_.bind_thread(r);
                        upload_raw(r, weights_[(size_t) r].moe[l], "router_shared_gate_up", pq.data(), pq.size());
                        upload_raw(r, weights_[(size_t) r].moe[l], "router_shared_scale",   ps.data(), ps.size());
                    }
                }
            } else if (sw1 && sw3 && sw1->shape.size() >= 2 && sw3->shape.size() >= 2 && sw1->shape[1] == sw3->shape[1]) {
                // Synthetic unit-test fallback (BF16 / F32 block128)
                const int64_t r1 = sw1->shape[0], r3 = sw3->shape[0], c = sw1->shape[1];
                std::vector<host_blob> fb;
                if ((c % 32) == 0 && sw1->dtype == "BF16") {
                    std::vector<uint16_t> bf16((size_t) (r1 + r3) * (size_t) c);
                    idx.pread_tensor(p + "ffn.shared_experts.w1.weight", bf16.data(), (size_t) r1 * (size_t) c * sizeof(uint16_t));
                    idx.pread_tensor(p + "ffn.shared_experts.w3.weight", bf16.data() + (size_t) r1 * (size_t) c, (size_t) r3 * (size_t) c * sizeof(uint16_t));
                    std::vector<uint8_t> sc((size_t) (r1 + r3) * (size_t) (c / 32));
                    std::vector<uint8_t> q((size_t) (r1 + r3) * (size_t) (use_mxfp4 ? (c / 2) : c));
                    if (use_mxfp4) dsv41_pack_bf16_to_mxfp4_g32(bf16.data(), q.data(), sc.data(), r1 + r3, c);
                    else dsv41_pack_bf16_to_mxfp8_g32(bf16.data(), q.data(), sc.data(), r1 + r3, c);
                    fb.push_back({ "router_shared_gate_up", std::move(q) });
                    fb.push_back({ "router_shared_scale",   std::move(sc) });
                }
                broadcast_blobs(fb, [&](int r) -> auto & { return weights_[(size_t) r].moe[l]; });
            }
        }

        // 1c. EP4-sharded NVFP4->MXFP4 experts: multi-threaded CPU pack overlapped with async H2D of previous rank!
        const auto * probe1 = idx.find(p + "ffn.experts.0.w1.weight");
        const auto * probe2 = idx.find(p + "ffn.experts.0.w2.weight");
        if (probe1 && probe2 && probe1->shape.size() >= 2 && probe2->shape.size() >= 2) {
            const int64_t e1_rows = probe1->shape[0];
            const int64_t e1_half = probe1->shape[1];
            const int64_t e1_g32  = (e1_half * 2) / 32;
            const int64_t e2_rows = probe2->shape[0];
            const int64_t e2_half = probe2->shape[1];
            const int64_t e2_g32  = (e2_half * 2) / 32;

            const size_t gu_q_bytes = (size_t) n_local_exp * 2u * (size_t) e1_rows * (size_t) e1_half;
            const size_t gu_s_bytes = (size_t) n_local_exp * 2u * (size_t) e1_rows * (size_t) e1_g32;
            const size_t dn_q_bytes = (size_t) n_local_exp * (size_t) e2_rows * (size_t) e2_half;
            const size_t dn_s_bytes = (size_t) n_local_exp * (size_t) e2_rows * (size_t) e2_g32;

            std::thread h2d_thread;
            for (int r = 0; r < world; ++r) {
                const int    e_base = shard_rank(r) * n_local_exp;
                auto &       eb     = exp_bufs[r & 1];
                const int    p_nt   = std::min(n_threads, std::max(1, n_local_exp));
                // Wait for previous occupant of this double-buffer slot if world > 2
                if (h2d_thread.joinable() && r >= 2) {
                    h2d_thread.join();
                }
                eb.gu_q.resize(gu_q_bytes);
                eb.gu_s.resize(gu_s_bytes);
                eb.dn_q.resize(dn_q_bytes);
                eb.dn_s.resize(dn_s_bytes);

                std::atomic<int> next_e{ 0 };
                // Exact match to ax_kernels.deepseek_v4_1_flash_c4.weights.store_expert_projection():
                // dest[local, block, core=4, part, ch=rows/4, inner] <- src[core=4, ch=rows/4, block, inner]
                const int64_t gu_k      = e1_half * 2;
                const int64_t gu_tile   = k_tile_size(gu_k, 1024);
                const int64_t gu_blocks = gu_k / gu_tile;
                const int64_t gu_w_q    = gu_tile / 2;
                const int64_t gu_w_s    = gu_tile / 32;
                const int64_t gu_crows  = e1_rows / 4;

                const int64_t dn_k      = e2_half * 2;
                const int64_t dn_tile   = k_tile_size(dn_k, 576);
                const int64_t dn_blocks = dn_k / dn_tile;
                const int64_t dn_w_q    = dn_tile / 2;
                const int64_t dn_w_s    = dn_tile / 32;
                const int64_t dn_crows  = e2_rows / 4;

                auto pack_worker = [&]() {
                    std::vector<uint8_t> pin;
                    std::vector<uint8_t> sfp8;
                    std::vector<uint8_t> tmp_q;
                    std::vector<uint8_t> tmp_s;
                    auto convert_and_store = [&](const std::string & ep, const char * proj,
                                                 int64_t erows, int64_t ehalf,
                                                 int64_t blocks, int64_t parts, int64_t part_idx,
                                                 int64_t crows, int64_t w_q, int64_t w_s,
                                                 uint8_t * bank_q, uint8_t * bank_s) {
                        const int64_t     eg32 = (ehalf * 2) / 32;
                        const std::string wn    = ep + proj + ".weight";
                        const std::string sn    = ep + proj + ".weight_scale";
                        const std::string sn_mx = ep + proj + ".scale";
                        const std::string s2    = ep + proj + ".weight_scale_2";
                        const auto *      wl    = idx.find(wn);
                        const auto *      sl    = idx.find(sn);
                        const auto *      sl_mx = idx.find(sn_mx);
                        tmp_q.resize((size_t) erows * (size_t) ehalf);
                        tmp_s.resize((size_t) erows * (size_t) eg32);
                        if (wl && sl && wl->nbytes > 0 && sl->nbytes > 0) {
                            pin.resize(wl->nbytes);
                            sfp8.resize(sl->nbytes);
                            float scale2 = 1.0f;
                            idx.pread_tensor(wn, pin.data(), pin.size());
                            idx.pread_tensor(sn, sfp8.data(), sfp8.size());
                            if (idx.find(s2)) idx.pread_tensor(s2, &scale2, sizeof(scale2));
                            const int64_t scols = (sl->shape.size() >= 2) ? sl->shape[1] : std::max<int64_t>(1, (ehalf * 2) / 16);
                            dsv41_nvfp4_g16_to_mxfp4_g32(pin.data(), sfp8.data(), scale2, tmp_q.data(), tmp_s.data(), erows, ehalf, scols);
                        } else if (wl && sl_mx && wl->nbytes == tmp_q.size() && sl_mx->nbytes == tmp_s.size()) {
                            idx.pread_tensor(wn,    tmp_q.data(), tmp_q.size());
                            idx.pread_tensor(sn_mx, tmp_s.data(), tmp_s.size());
                        } else {
                            std::memset(tmp_q.data(), 0, tmp_q.size());
                            std::memset(tmp_s.data(), 127u, tmp_s.size());
                        }
                        if (crows > 0 && (erows % 4) == 0 && blocks >= 1) {
                            for (int64_t b = 0; b < blocks; ++b) {
                                for (int64_t core = 0; core < 4; ++core) {
                                    const size_t dst_row0 = ((((size_t) b * 4u + (size_t) core) * (size_t) parts + (size_t) part_idx) * (size_t) crows);
                                    for (int64_t ch = 0; ch < crows; ++ch) {
                                        const int64_t src_row = core * crows + ch;
                                        std::memcpy(bank_q + (dst_row0 + (size_t) ch) * (size_t) w_q,
                                                    tmp_q.data() + (size_t) src_row * (size_t) ehalf + (size_t) b * (size_t) w_q,
                                                    (size_t) w_q);
                                        std::memcpy(bank_s + (dst_row0 + (size_t) ch) * (size_t) w_s,
                                                    tmp_s.data() + (size_t) src_row * (size_t) eg32 + (size_t) b * (size_t) w_s,
                                                    (size_t) w_s);
                                    }
                                }
                            }
                        } else {
                            std::memcpy(bank_q + (size_t) part_idx * tmp_q.size(), tmp_q.data(), tmp_q.size());
                            std::memcpy(bank_s + (size_t) part_idx * tmp_s.size(), tmp_s.data(), tmp_s.size());
                        }
                    };
                    while (true) {
                        const int le = next_e.fetch_add(1, std::memory_order_relaxed);
                        if (le >= n_local_exp) break;
                        const std::string ep     = p + "ffn.experts." + std::to_string(e_base + le) + ".";
                        const size_t      gu_e_q = (size_t) le * 2u * (size_t) e1_rows * (size_t) e1_half;
                        const size_t      gu_e_s = (size_t) le * 2u * (size_t) e1_rows * (size_t) e1_g32;
                        const size_t      dn_e_q = (size_t) le * (size_t) e2_rows * (size_t) e2_half;
                        const size_t      dn_e_s = (size_t) le * (size_t) e2_rows * (size_t) e2_g32;
                        convert_and_store(ep, "w1", e1_rows, e1_half, gu_blocks, 2, 0, gu_crows, gu_w_q, gu_w_s,
                                          eb.gu_q.data() + gu_e_q, eb.gu_s.data() + gu_e_s);
                        convert_and_store(ep, "w3", e1_rows, e1_half, gu_blocks, 2, 1, gu_crows, gu_w_q, gu_w_s,
                                          eb.gu_q.data() + gu_e_q, eb.gu_s.data() + gu_e_s);
                        convert_and_store(ep, "w2", e2_rows, e2_half, dn_blocks, 1, 0, dn_crows, dn_w_q, dn_w_s,
                                          eb.dn_q.data() + dn_e_q, eb.dn_s.data() + dn_e_s);
                    }
                };

                if (p_nt <= 1) {
                    pack_worker();
                } else {
                    std::vector<std::thread> workers;
                    workers.reserve((size_t) (p_nt - 1));
                    for (int t = 1; t < p_nt; ++t) workers.emplace_back(pack_worker);
                    pack_worker();
                    for (auto & w : workers) w.join();
                }

                // Join previous rank's upload before launching this rank's upload (overlaps H2D(r) with pack(r+1)!)
                if (h2d_thread.joinable()) {
                    h2d_thread.join();
                }
                const int slot_idx = r & 1;
                h2d_thread = std::thread([&, r, l, slot_idx]() {
                    rt_.bind_thread(r);
                    auto &       mm = weights_[(size_t) r].moe[l];
                    const auto & b  = exp_bufs[slot_idx];
                    upload_raw(r, mm, "expert_gate_up",       b.gu_q.data(), b.gu_q.size());
                    upload_raw(r, mm, "expert_gate_up_scale", b.gu_s.data(), b.gu_s.size());
                    upload_raw(r, mm, "expert_down",          b.dn_q.data(), b.dn_q.size());
                    upload_raw(r, mm, "expert_down_scale",    b.dn_s.data(), b.dn_s.size());
                });
            }
            if (h2d_thread.joinable()) {
                h2d_thread.join();
            }
        }

        if (verbose && (l == 0 || ((l + 1) % 5) == 0 || l == DSV41_LAYERS - 1)) {
            const double el = elapsed_sec();
            std::fprintf(stderr, "[dsv41] weights loaded layer %d/%d across %d ranks (%.1fs elapsed, %.2fs/layer)\n",
                         l + 1, DSV41_LAYERS, world, el, el / static_cast<double>(l + 1));
            std::fflush(stderr);
        }
    }

    // Free temporary expert host staging before LM-Head
    for (int i = 0; i < 2; ++i) {
        exp_bufs[i].gu_q.clear(); exp_bufs[i].gu_q.shrink_to_fit();
        exp_bufs[i].gu_s.clear(); exp_bufs[i].gu_s.shrink_to_fit();
        exp_bufs[i].dn_q.clear(); exp_bufs[i].dn_q.shrink_to_fit();
        exp_bufs[i].dn_s.clear(); exp_bufs[i].dn_s.shrink_to_fit();
    }

    // 2. Vocab-sharded LM-Head weights (`norm_weight`, `head_weight`, optional `head_scale` for MXFP8)
    {
        std::vector<host_blob> lm_norm_blobs;
        stage_direct(lm_norm_blobs, "norm_weight", "norm.weight");
        broadcast_blobs(lm_norm_blobs, [&](int r) -> auto & { return weights_[(size_t) r].lm_head; });

        if (const auto * hloc = idx.find("head.weight")) {
            if (hloc->shape.size() >= 2 && hloc->dtype == "BF16") {
                const int64_t tot_v = hloc->shape[0];
                const int64_t hdim  = hloc->shape[1];
                int64_t       eff_shard = vocab_shard;
                // Auto-adapt to compiled LM-Head .axmodel vocab shard size (e.g. 32320 or 32768)
                const mc_kernel_handle * lmk = resolve_bucket_lm_head(0, 8);
                if (!lmk) lmk = resolve_bucket_lm_head(0, 32);
                if (lmk && hdim > 0) {
                    const size_t elem_b = use_mxfp8_head ? 1u : sizeof(uint16_t);
                    for (size_t i = 0; i < lmk->input_names.size() && i < lmk->input_bytes.size(); ++i) {
                        if (lmk->input_names[i] == "head_weight" && lmk->input_bytes[i] > 0) {
                            const int64_t need_rows = static_cast<int64_t>(lmk->input_bytes[i] / ((size_t) hdim * elem_b));
                            if (need_rows >= vocab_shard) eff_shard = need_rows;
                            break;
                        }
                    }
                }
                for (int r = 0; r < world; ++r) {
                    const int64_t v_off  = std::min<int64_t>(tot_v, (int64_t) shard_rank(r) * eff_shard);
                    const int64_t v_take = std::min<int64_t>(eff_shard, tot_v - v_off);
                    if (v_take > 0 && hdim > 0) {
                        const size_t          row_bytes = (size_t) hdim * sizeof(uint16_t);
                        std::vector<uint16_t> shard_bf16((size_t) eff_shard * (size_t) hdim, 0);
                        idx.pread_tensor("head.weight", shard_bf16.data(), (size_t) v_take * row_bytes,
                                         (uint64_t) v_off * (uint64_t) row_bytes);
                        rt_.bind_thread(r);
                        if (use_mxfp8_head && (hdim % 32) == 0) {
                            std::vector<uint8_t> hq((size_t) eff_shard * (size_t) hdim);
                            std::vector<uint8_t> hs((size_t) eff_shard * (size_t) (hdim / 32));
                            dsv41_pack_bf16_to_mxfp8_g32(shard_bf16.data(), hq.data(), hs.data(), eff_shard, hdim);
                            upload_raw(r, weights_[(size_t) r].lm_head, "head_weight", hq.data(), hq.size());
                            upload_raw(r, weights_[(size_t) r].lm_head, "head_scale",  hs.data(), hs.size());
                        } else {
                            upload_raw(r, weights_[(size_t) r].lm_head, "head_weight",
                                       shard_bf16.data(), shard_bf16.size() * sizeof(uint16_t));
                        }
                    }
                }
            }
        }
    }

    // 3. DSpark main_proj weights (`norm_w`, `w_proj`, `s_proj`) packed ONCE & broadcast to all ranks
    {
        std::vector<host_blob> dp_blobs;
        if (!stage_direct(dp_blobs, "norm_w", "mtp.0.main_norm.weight") &&
            !stage_direct(dp_blobs, "norm_w", "mtp.0.hnorm.weight")) {
            stage_direct(dp_blobs, "norm_w", "norm.weight");
        }
        if (!stage_quant_pair(dp_blobs, "w_proj", "s_proj", "mtp.0.main_proj.weight", "mtp.0.main_proj.scale", false) &&
            !stage_quant_pair(dp_blobs, "w_proj", "s_proj", "mtp.0.eh_proj.weight", "mtp.0.eh_proj.scale", false)) {
            stage_quant_pair(dp_blobs, "w_proj", "s_proj", "mtp.0.eh_proj.weight", "", false);
        }
        broadcast_blobs(dp_blobs, [&](int r) -> auto & { return weights_[(size_t) r].dspark_proj; });
    }

    // 4. Optional DSpark 3-Layer MTP + Markov Head weights (loaded when GGML_AXERA_DSPARK_DRAFT=1 & MTP .axmodels present)
    const bool want_mtp = dsv41_dspark_draft_enabled() &&
                          resolve_dspark_mtp_attn(0) != nullptr &&
                          resolve_dspark_mtp_moe(0) != nullptr &&
                          resolve_dspark_mtp_head(0) != nullptr &&
                          idx.find("mtp.0.attn.wq_a.weight") != nullptr;
    if (want_mtp) {
        const auto t_mtp0 = std::chrono::steady_clock::now();
        bool       mtp_ok = true;

        auto dequant_fp8_block32_to_f32 = [&](const std::string & w_key, const std::string & s_key,
                                              std::vector<float> & out_f32) -> bool {
            const auto * wl = idx.find(w_key);
            const auto * sl = idx.find(s_key);
            if (!wl || wl->shape.size() < 2) return false;
            const int64_t rows = wl->shape[0], cols = wl->shape[1];
            out_f32.resize((size_t) rows * (size_t) cols);
            if (wl->dtype == "BF16") {
                std::vector<uint16_t> raw((size_t) rows * (size_t) cols);
                if (!idx.pread_tensor(w_key, raw.data(), raw.size() * sizeof(uint16_t))) return false;
                for (size_t i = 0; i < raw.size(); ++i) out_f32[i] = bf16_to_f32(raw[i]);
                return true;
            }
            if (wl->dtype == "F8_E4M3" && sl && (sl->dtype == "F8_E8M0" || sl->dtype == "U8")) {
                std::vector<uint8_t> w_raw((size_t) rows * (size_t) cols);
                std::vector<uint8_t> s_raw(sl->nbytes);
                if (!idx.pread_tensor(w_key, w_raw.data(), w_raw.size()) ||
                    !idx.pread_tensor(s_key, s_raw.data(), s_raw.size())) return false;
                const int64_t g32   = cols / 32;
                const int64_t srows = (sl->shape.size() >= 2) ? sl->shape[0] : std::max<int64_t>(1, rows / 32);
                auto          s_exp = expand_e8m0_block32(s_raw.data(), rows, g32, srows);
                // Decode E4M3fn + E8M0 LUT
                float f8_lut[256];
                for (int b = 0; b < 256; ++b) {
                    const uint32_t sgn = ((uint32_t) b >> 7) & 1u;
                    const uint32_t exp = ((uint32_t) b >> 3) & 0xFu;
                    const uint32_t man = (uint32_t) b & 0x7u;
                    float          v   = 0.0f;
                    if (exp == 0) v = std::ldexp((float) man, -9);
                    else if (!(exp == 15 && man == 7)) v = std::ldexp(1.0f + (float) man / 8.0f, (int) exp - 7);
                    f8_lut[b] = sgn ? -v : v;
                }
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t g = 0; g < g32; ++g) {
                        const uint8_t  se  = s_exp[(size_t) r * (size_t) g32 + (size_t) g];
                        const uint32_t sb  = (uint32_t) se << 23;
                        float          sc  = 0.0f;
                        std::memcpy(&sc, &sb, sizeof(sc));
                        const uint8_t * wp = w_raw.data() + (size_t) r * (size_t) cols + (size_t) g * 32u;
                        float *         op = out_f32.data() + (size_t) r * (size_t) cols + (size_t) g * 32u;
                        for (int k = 0; k < 32; ++k) op[k] = f8_lut[wp[k]] * sc;
                    }
                }
                return true;
            }
            return false;
        };

        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            const std::string p = "mtp." + std::to_string(st) + ".";
            // 4a. MTP Attention (replicated, untiled MXFP8/BF16 matching bind_mtp_attn_native)
            std::vector<host_blob> ma_blobs;
            ma_blobs.reserve(20);
            stage_direct(ma_blobs, "norm", p + "attn_norm.weight");
            stage_direct(ma_blobs, "nq",   p + "attn.q_norm.weight");
            stage_direct(ma_blobs, "nkv",  p + "attn.kv_norm.weight");
            const bool tp4_mtp = (mtp_attn_tp4_ && sh_w > 1);
            if (!tp4_mtp) {
                stage_direct(ma_blobs, "sink", p + "attn.attn_sink");
            }
            stage_direct(ma_blobs, "base", p + "hc_attn_base");
            stage_direct(ma_blobs, "gain", p + "hc_attn_scale");
            stage_bf16_cast(ma_blobs, "hc", p + "hc_attn_fn");
            stage_quant_pair(ma_blobs, "wqa", "sqa", p + "attn.wq_a.weight", p + "attn.wq_a.scale", false);
            stage_quant_pair(ma_blobs, "wkv", "skv", p + "attn.wkv.weight",  p + "attn.wkv.scale",  false);
            if (!tp4_mtp) {
                stage_quant_pair(ma_blobs, "wqb", "sqb", p + "attn.wq_b.weight", p + "attn.wq_b.scale", false);
                stage_quant_pair(ma_blobs, "woa", "soa", p + "attn.wo_a.weight", p + "attn.wo_a.scale", false);
                stage_quant_pair(ma_blobs, "wob", "sob", p + "attn.wo_b.weight", p + "attn.wo_b.scale", false);
            } else {
                std::vector<host_blob> full_sink, full_wqb, full_woa, full_wob;
                stage_direct(full_sink, "sink", p + "attn.attn_sink");
                stage_quant_pair(full_wqb, "wqb", "sqb", p + "attn.wq_b.weight", p + "attn.wq_b.scale", false);
                stage_quant_pair(full_woa, "woa", "soa", p + "attn.wo_a.weight", p + "attn.wo_a.scale", false);
                stage_quant_pair(full_wob, "wob", "sob", p + "attn.wo_b.weight", p + "attn.wo_b.scale", false);
                const auto * l_wob = idx.find(p + "attn.wo_b.weight");
                std::vector<std::thread> ths;
                ths.reserve((size_t) world);
                for (int r = 0; r < world; ++r) {
                    ths.emplace_back([&, r]() {
                        rt_.bind_thread(r);
                        const int gr = shard_rank(r);
                        auto & dm = weights_[(size_t) r].mtp_attn[(size_t) st];
                        if (!full_sink.empty()) {
                            const size_t sb = full_sink[0].data.size() / (size_t) sh_w;
                            upload_raw(r, dm, "sink", full_sink[0].data.data() + (size_t) gr * sb, sb);
                        }
                        if (full_wqb.size() == 2) {
                            const size_t wb = full_wqb[0].data.size() / (size_t) sh_w;
                            const size_t sb = full_wqb[1].data.size() / (size_t) sh_w;
                            upload_raw(r, dm, "wqb", full_wqb[0].data.data() + (size_t) gr * wb, wb);
                            upload_raw(r, dm, "sqb", full_wqb[1].data.data() + (size_t) gr * sb, sb);
                        }
                        if (full_woa.size() == 2) {
                            const size_t wb = full_woa[0].data.size() / (size_t) sh_w;
                            const size_t sb = full_woa[1].data.size() / (size_t) sh_w;
                            upload_raw(r, dm, "woa", full_woa[0].data.data() + (size_t) gr * wb, wb);
                            upload_raw(r, dm, "soa", full_woa[1].data.data() + (size_t) gr * sb, sb);
                        }
                        if (full_wob.size() == 2 && l_wob && l_wob->shape.size() >= 2) {
                            const int64_t r_full  = l_wob->shape[0], c_full = l_wob->shape[1];
                            const int64_t c_sh    = c_full / sh_w;
                            const size_t  w_row_b = (size_t) c_full;
                            const size_t  w_sh_b  = (size_t) c_sh;
                            const size_t  s_row_b = (size_t) (c_full / 32);
                            const size_t  s_sh_b  = (size_t) (c_sh / 32);
                            std::vector<uint8_t> w_sh((size_t) r_full * w_sh_b);
                            std::vector<uint8_t> s_sh((size_t) r_full * s_sh_b);
                            for (int64_t row = 0; row < r_full; ++row) {
                                std::memcpy(w_sh.data() + (size_t) row * w_sh_b,
                                            full_wob[0].data.data() + (size_t) row * w_row_b + (size_t) gr * w_sh_b,
                                            w_sh_b);
                                std::memcpy(s_sh.data() + (size_t) row * s_sh_b,
                                            full_wob[1].data.data() + (size_t) row * s_row_b + (size_t) gr * s_sh_b,
                                            s_sh_b);
                            }
                            upload_raw(r, dm, "wob", w_sh.data(), w_sh.size());
                            upload_raw(r, dm, "sob", s_sh.data(), s_sh.size());
                        }
                    });
                }
                for (auto & th : ths) th.join();
            }

            // 4b. MTP MoE common + TP4 shared experts
            std::vector<host_blob> mm_blobs;
            mm_blobs.reserve(10);
            stage_direct(mm_blobs, "norm",        p + "ffn_norm.weight");
            stage_direct(mm_blobs, "base",        p + "hc_ffn_base");
            stage_direct(mm_blobs, "gain",        p + "hc_ffn_scale");
            stage_direct(mm_blobs, "router_bf16", p + "ffn.gate.weight");
            stage_direct(mm_blobs, "bias",        p + "ffn.gate.bias");
            stage_bf16_cast(mm_blobs, "hc",       p + "hc_ffn_fn");

            broadcast_blobs(ma_blobs, [&](int r) -> auto & { return weights_[(size_t) r].mtp_attn[(size_t) st]; });
            broadcast_blobs(mm_blobs, [&](int r) -> auto & { return weights_[(size_t) r].mtp_moe[(size_t) st]; });

            // TP4 shared experts for MTP stage
            {
                const auto * sw2 = idx.find(p + "ffn.shared_experts.w2.weight");
                const auto * ss2 = idx.find(p + "ffn.shared_experts.w2.scale");
                if (sw2 && sw2->shape.size() >= 2 && sw2->dtype == "F8_E4M3" && ss2) {
                    const int64_t r2 = sw2->shape[0], c2 = sw2->shape[1], g2 = c2 / 32;
                    const int64_t sc2 = c2 / std::max(1, sh_w), sg2 = sc2 / 32;
                    std::vector<uint8_t> w2_all((size_t) r2 * (size_t) c2);
                    std::vector<uint8_t> s2_raw(ss2->nbytes);
                    idx.pread_tensor(p + "ffn.shared_experts.w2.weight", w2_all.data(), w2_all.size());
                    idx.pread_tensor(p + "ffn.shared_experts.w2.scale",  s2_raw.data(), s2_raw.size());
                    const int64_t sr2 = (ss2->shape.size() >= 2) ? ss2->shape[0] : std::max<int64_t>(1, r2 / 32);
                    auto s2_all = expand_e8m0_block32(s2_raw.data(), r2, g2, sr2);
                    for (int r = 0; r < world; ++r) {
                        const int gr = shard_rank(r);
                        std::vector<uint8_t> w2_sh((size_t) r2 * (size_t) sc2);
                        std::vector<uint8_t> s2_sh((size_t) r2 * (size_t) sg2);
                        for (int64_t row = 0; row < r2; ++row) {
                            std::memcpy(w2_sh.data() + (size_t) row * (size_t) sc2,
                                        w2_all.data() + (size_t) row * (size_t) c2 + (size_t) gr * (size_t) sc2, (size_t) sc2);
                            std::memcpy(s2_sh.data() + (size_t) row * (size_t) sg2,
                                        s2_all.data() + (size_t) row * (size_t) g2 + (size_t) gr * (size_t) sg2, (size_t) sg2);
                        }
                        rt_.bind_thread(r);
                        upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "shared_down",       w2_sh.data(), w2_sh.size());
                        upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "shared_down_scale", s2_sh.data(), s2_sh.size());
                    }
                }
                const auto * sw1 = idx.find(p + "ffn.shared_experts.w1.weight");
                const auto * sw3 = idx.find(p + "ffn.shared_experts.w3.weight");
                const auto * ss1 = idx.find(p + "ffn.shared_experts.w1.scale");
                const auto * ss3 = idx.find(p + "ffn.shared_experts.w3.scale");
                if (sw1 && sw3 && sw1->shape.size() >= 2 && sw3->shape.size() >= 2 && sw1->dtype == "F8_E4M3" && ss1 && ss3) {
                    const int64_t r1 = sw1->shape[0], c = sw1->shape[1], g32 = c / 32;
                    const int64_t r_sh = r1 / std::max(1, sh_w);
                    const int64_t tile = k_tile_size(c, 1024), blocks = c / tile, s_tile = tile / 32;
                    const int64_t c_rows = r_sh / 4;
                    std::vector<uint8_t> w1_all((size_t) r1 * (size_t) c), w3_all((size_t) r1 * (size_t) c);
                    std::vector<uint8_t> s1_raw(ss1->nbytes), s3_raw(ss3->nbytes);
                    idx.pread_tensor(p + "ffn.shared_experts.w1.weight", w1_all.data(), w1_all.size());
                    idx.pread_tensor(p + "ffn.shared_experts.w3.weight", w3_all.data(), w3_all.size());
                    idx.pread_tensor(p + "ffn.shared_experts.w1.scale",  s1_raw.data(), s1_raw.size());
                    idx.pread_tensor(p + "ffn.shared_experts.w3.scale",  s3_raw.data(), s3_raw.size());
                    const int64_t sr1 = (ss1->shape.size() >= 2) ? ss1->shape[0] : std::max<int64_t>(1, r1 / 32);
                    const int64_t sr3 = (ss3->shape.size() >= 2) ? ss3->shape[0] : std::max<int64_t>(1, r1 / 32);
                    auto s1_all = expand_e8m0_block32(s1_raw.data(), r1, g32, sr1);
                    auto s3_all = expand_e8m0_block32(s3_raw.data(), r1, g32, sr3);
                    for (int r = 0; r < world; ++r) {
                        std::vector<uint8_t> pw((size_t) 4u * (size_t) blocks * 2u * (size_t) c_rows * (size_t) tile);
                        std::vector<uint8_t> ps((size_t) 4u * (size_t) blocks * 2u * (size_t) c_rows * (size_t) s_tile);
                        const int64_t row_base = (int64_t) shard_rank(r) * r_sh;
                        for (int64_t core = 0; core < 4; ++core) {
                            for (int64_t b = 0; b < blocks; ++b) {
                                for (int64_t part = 0; part < 2; ++part) {
                                    const uint8_t * sw = (part == 0) ? w1_all.data() : w3_all.data();
                                    const uint8_t * ss = (part == 0) ? s1_all.data() : s3_all.data();
                                    for (int64_t cr = 0; cr < c_rows; ++cr) {
                                        const int64_t src_row = row_base + core * c_rows + cr;
                                        const size_t  dst_i   = (((size_t) core * (size_t) blocks + (size_t) b) * 2u + (size_t) part) * (size_t) c_rows + (size_t) cr;
                                        std::memcpy(pw.data() + dst_i * (size_t) tile,
                                                    sw + (size_t) src_row * (size_t) c + (size_t) b * (size_t) tile, (size_t) tile);
                                        std::memcpy(ps.data() + dst_i * (size_t) s_tile,
                                                    ss + (size_t) src_row * (size_t) g32 + (size_t) b * (size_t) s_tile, (size_t) s_tile);
                                    }
                                }
                            }
                        }
                        rt_.bind_thread(r);
                        upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "router_shared_gate_up", pw.data(), pw.size());
                        upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "router_shared_scale",   ps.data(), ps.size());
                    }
                }
            }

            // 4c. MTP EP4 routed experts (128 total -> 32/rank; native MXFP4 I8+F8_E8M0 or NVFP4 fallback!)
            const auto * mp1 = idx.find(p + "ffn.experts.0.w1.weight");
            const auto * mp2 = idx.find(p + "ffn.experts.0.w2.weight");
            if (mp1 && mp2 && mp1->shape.size() >= 2 && mp2->shape.size() >= 2) {
                const int     n_mtp_exp = 128 / std::max(1, sh_w);
                const int64_t e1_rows = mp1->shape[0], e1_half = mp1->shape[1], e1_g32 = (e1_half * 2) / 32;
                const int64_t e2_rows = mp2->shape[0], e2_half = mp2->shape[1], e2_g32 = (e2_half * 2) / 32;
                const int64_t gu_tile = k_tile_size(e1_half * 2, 1024), gu_blocks = (e1_half * 2) / gu_tile;
                const int64_t gu_w_q = gu_tile / 2, gu_w_s = gu_tile / 32, gu_crows = e1_rows / 4;
                const int64_t dn_tile = k_tile_size(e2_half * 2, 576), dn_blocks = (e2_half * 2) / dn_tile;
                const int64_t dn_w_q = dn_tile / 2, dn_w_s = dn_tile / 32, dn_crows = e2_rows / 4;

                for (int r = 0; r < world; ++r) {
                    std::vector<uint8_t> gu_q((size_t) n_mtp_exp * 2u * (size_t) e1_rows * (size_t) e1_half);
                    std::vector<uint8_t> gu_s((size_t) n_mtp_exp * 2u * (size_t) e1_rows * (size_t) e1_g32);
                    std::vector<uint8_t> dn_q((size_t) n_mtp_exp * (size_t) e2_rows * (size_t) e2_half);
                    std::vector<uint8_t> dn_s((size_t) n_mtp_exp * (size_t) e2_rows * (size_t) e2_g32);
                    const int e_base = shard_rank(r) * n_mtp_exp;

                    std::atomic<int> next_e{ 0 };
                    auto worker = [&]() {
                        std::vector<uint8_t> pin, sfp8, qtmp, stmp;
                        for (;;) {
                            const int e = next_e.fetch_add(1, std::memory_order_relaxed);
                            if (e >= n_mtp_exp) break;
                            const std::string ep = p + "ffn.experts." + std::to_string(e_base + e) + ".";
                            auto load_exp_mxfp4 = [&](const std::string & proj, int64_t rows, int64_t half, int64_t g32) {
                                qtmp.resize((size_t) rows * (size_t) half);
                                stmp.resize((size_t) rows * (size_t) g32);
                                const auto * ws_nv = idx.find(ep + proj + ".weight_scale");
                                const auto * ws_mx = idx.find(ep + proj + ".scale");
                                if (ws_nv) {
                                    pin.resize((size_t) rows * (size_t) half);
                                    sfp8.resize(ws_nv->nbytes);
                                    float s2 = 1.0f;
                                    idx.pread_tensor(ep + proj + ".weight", pin.data(), pin.size());
                                    idx.pread_tensor(ep + proj + ".weight_scale", sfp8.data(), sfp8.size());
                                    idx.pread_tensor(ep + proj + ".weight_scale_2", &s2, sizeof(s2));
                                    const int64_t scols = (ws_nv->shape.size() >= 2) ? ws_nv->shape[1] : (half * 2 / 16);
                                    dsv41_nvfp4_g16_to_mxfp4_g32(pin.data(), sfp8.data(), s2,
                                                                 qtmp.data(), stmp.data(), rows, half, scols);
                                } else if (ws_mx) {
                                    idx.pread_tensor(ep + proj + ".weight", qtmp.data(), qtmp.size());
                                    idx.pread_tensor(ep + proj + ".scale",  stmp.data(), stmp.size());
                                }
                            };
                            for (int part = 0; part < 2; ++part) {
                                load_exp_mxfp4(part == 0 ? "w1" : "w3", e1_rows, e1_half, e1_g32);
                                const size_t exp_q_base = (size_t) e * 2u * (size_t) e1_rows * (size_t) e1_half;
                                const size_t exp_s_base = (size_t) e * 2u * (size_t) e1_rows * (size_t) e1_g32;
                                for (int64_t blk = 0; blk < gu_blocks; ++blk) {
                                    for (int64_t core = 0; core < 4; ++core) {
                                        for (int64_t ch = 0; ch < gu_crows; ++ch) {
                                            const int64_t src_row = core * gu_crows + ch;
                                            const size_t  dst_row = (((size_t) blk * 4u + (size_t) core) * 2u + (size_t) part) * (size_t) gu_crows + (size_t) ch;
                                            std::memcpy(gu_q.data() + exp_q_base + dst_row * (size_t) gu_w_q,
                                                        qtmp.data() + (size_t) src_row * (size_t) e1_half + (size_t) blk * (size_t) gu_w_q, (size_t) gu_w_q);
                                            std::memcpy(gu_s.data() + exp_s_base + dst_row * (size_t) gu_w_s,
                                                        stmp.data() + (size_t) src_row * (size_t) e1_g32 + (size_t) blk * (size_t) gu_w_s, (size_t) gu_w_s);
                                        }
                                    }
                                }
                            }
                            load_exp_mxfp4("w2", e2_rows, e2_half, e2_g32);
                            const size_t exp_q_base = (size_t) e * (size_t) e2_rows * (size_t) e2_half;
                            const size_t exp_s_base = (size_t) e * (size_t) e2_rows * (size_t) e2_g32;
                            for (int64_t blk = 0; blk < dn_blocks; ++blk) {
                                for (int64_t core = 0; core < 4; ++core) {
                                    for (int64_t ch = 0; ch < dn_crows; ++ch) {
                                        const int64_t src_row = core * dn_crows + ch;
                                        const size_t  dst_row = ((size_t) blk * 4u + (size_t) core) * (size_t) dn_crows + (size_t) ch;
                                        std::memcpy(dn_q.data() + exp_q_base + dst_row * (size_t) dn_w_q,
                                                    qtmp.data() + (size_t) src_row * (size_t) e2_half + (size_t) blk * (size_t) dn_w_q, (size_t) dn_w_q);
                                        std::memcpy(dn_s.data() + exp_s_base + dst_row * (size_t) dn_w_s,
                                                    stmp.data() + (size_t) src_row * (size_t) e2_g32 + (size_t) blk * (size_t) dn_w_s, (size_t) dn_w_s);
                                    }
                                }
                            }
                        }
                    };
                    const int p_nt = std::min(n_threads, std::max(1, n_mtp_exp));
                    std::vector<std::thread> pths;
                    pths.reserve((size_t) p_nt);
                    for (int t = 0; t < p_nt; ++t) pths.emplace_back(worker);
                    for (auto & th : pths) th.join();

                    rt_.bind_thread(r);
                    upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "expert_gate_up",       gu_q.data(), gu_q.size());
                    upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "expert_gate_up_scale", gu_s.data(), gu_s.size());
                    upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "expert_down",          dn_q.data(), dn_q.size());
                    upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "expert_down_scale",    dn_s.data(), dn_s.size());
                }
            }

            // 4d. CPU host wkv & kv_norm for update_dspark_window_kv_cpu
            if (!dequant_fp8_block32_to_f32(p + "attn.wkv.weight", p + "attn.wkv.scale", mtp_aux_.stage_wkv_f32[(size_t) st])) {
                mtp_ok = false;
            }
            const auto * kvn_l = idx.find(p + "attn.kv_norm.weight");
            if (kvn_l && kvn_l->nbytes == 512u * sizeof(uint16_t)) {
                std::vector<uint16_t> raw(512);
                idx.pread_tensor(p + "attn.kv_norm.weight", raw.data(), raw.size() * sizeof(uint16_t));
                mtp_aux_.stage_kvn_f32[(size_t) st].resize(512);
                for (int i = 0; i < 512; ++i) mtp_aux_.stage_kvn_f32[(size_t) st][(size_t) i] = bf16_to_f32(raw[(size_t) i]);
            } else {
                mtp_ok = false;
            }
        }

        // 4e. mtp.2.norm.weight (device) + Markov head embed & head shards (host FP32)
        const auto * mnorm_l = idx.find("mtp.2.norm.weight");
        if (mnorm_l && mnorm_l->nbytes > 0) {
            std::vector<uint8_t> buf_n(mnorm_l->nbytes);
            idx.pread_tensor("mtp.2.norm.weight", buf_n.data(), buf_n.size());
            for (int r = 0; r < world; ++r) {
                rt_.bind_thread(r);
                rt_.free(weights_[(size_t) r].mtp_norm);
                weights_[(size_t) r].mtp_norm = rt_.alloc(r, buf_n.size());
                if (weights_[(size_t) r].mtp_norm.ptr) {
                    rt_.memcpy_h2d(r, weights_[(size_t) r].mtp_norm.ptr, buf_n.data(), buf_n.size(), false);
                }
            }
        } else {
            mtp_ok = false;
        }

        const auto * memb_l  = idx.find("mtp.2.markov_head.embed.weight");
        const auto * mhead_l = idx.find("mtp.2.markov_head.head.weight");
        if (memb_l && mhead_l && memb_l->shape.size() >= 2 && mhead_l->shape.size() >= 2 &&
            memb_l->dtype == "BF16" && mhead_l->dtype == "BF16") {
            const int64_t v_tot = memb_l->shape[0];
            const int64_t mrank = memb_l->shape[1];
            const int64_t v_sh  = v_tot / std::max(1, sh_w);
            mtp_aux_.vocab_size  = (int) v_tot;
            mtp_aux_.markov_rank = (int) mrank;
            mtp_aux_.vocab_shard = (int) v_sh;
            {
                std::vector<uint16_t> raw((size_t) v_tot * (size_t) mrank);
                idx.pread_tensor("mtp.2.markov_head.embed.weight", raw.data(), raw.size() * sizeof(uint16_t));
                mtp_aux_.markov_embed_f32.resize(raw.size());
                for (size_t i = 0; i < raw.size(); ++i) mtp_aux_.markov_embed_f32[i] = bf16_to_f32(raw[i]);
            }
            {
                std::vector<uint16_t> raw((size_t) v_tot * (size_t) mrank);
                idx.pread_tensor("mtp.2.markov_head.head.weight", raw.data(), raw.size() * sizeof(uint16_t));
                mtp_aux_.markov_head_shard_f32.resize((size_t) world);
                mtp_aux_.markov_head_row_norm_f32.resize((size_t) world);
                for (int r = 0; r < world; ++r) {
                    const size_t elems = (size_t) v_sh * (size_t) mrank;
                    mtp_aux_.markov_head_shard_f32[(size_t) r].resize(elems);
                    mtp_aux_.markov_head_row_norm_f32[(size_t) r].resize((size_t) v_sh);
                    const uint16_t * src = raw.data() + (size_t) shard_rank(r) * elems;
                    float *          dst = mtp_aux_.markov_head_shard_f32[(size_t) r].data();
                    float *          nrm = mtp_aux_.markov_head_row_norm_f32[(size_t) r].data();
                    for (int64_t j = 0; j < v_sh; ++j) {
                        const uint16_t * sr = src + (size_t) j * (size_t) mrank;
                        float *          dr = dst + (size_t) j * (size_t) mrank;
                        double           s2 = 0.0;
                        for (int64_t k = 0; k < mrank; ++k) {
                            const float v = bf16_to_f32(sr[k]);
                            dr[k]         = v;
                            s2           += (double) v * (double) v;
                        }
                        nrm[j] = static_cast<float>(std::sqrt(s2));
                    }
                }
            }
            // Optional DSparkConfidenceHead projection [1, 5376] BF16 -> F32 for GGML_AXERA_CONF_PRUNE=1
            if (const auto * cp = idx.find("mtp.2.confidence_head.proj.weight")) {
                const int64_t n_cp = (int64_t) (cp->nbytes / sizeof(uint16_t));
                if (cp->dtype == "BF16" && n_cp == (int64_t) (DSV41_HIDDEN + mtp_aux_.markov_rank)) {
                    std::vector<uint16_t> raw_cp((size_t) n_cp);
                    if (idx.pread_tensor("mtp.2.confidence_head.proj.weight", raw_cp.data(), cp->nbytes)) {
                        mtp_aux_.conf_proj_f32.resize((size_t) n_cp);
                        for (int64_t ci = 0; ci < n_cp; ++ci) {
                            mtp_aux_.conf_proj_f32[(size_t) ci] = bf16_to_f32(raw_cp[(size_t) ci]);
                        }
                    }
                }
            }
            mtp_aux_.loaded = mtp_ok;
        } else {
            mtp_ok = false;
        }

        if (mtp_ok) {
            for (int r = 0; r < world; ++r) weights_[(size_t) r].mtp_loaded = true;
            build_mtp_exec_plan();
            const bool bat_mtp_ok  = build_mtp_batched_exec_plan();
            const bool bat_mtp8_ok = build_mtp_batched8_exec_plan();
            const double mtp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_mtp0).count();
            if (verbose) {
                std::fprintf(stderr, "[dsv41] DSpark 3L MTP + Markov (rank=%d, batched_t32=%d, batched_t64=%d) ready in %.1fs\n",
                             mtp_aux_.markov_rank, bat_mtp_ok ? 1 : 0, bat_mtp8_ok ? 1 : 0, mtp_s);
                std::fflush(stderr);
            }
        }
    }

    for (int r = 0; r < world; ++r) {
        weights_[(size_t) r].loaded = true;
    }

    if (verbose) {
        std::fprintf(stderr, "[dsv41] all %d ranks weights ready in %.1fs\n", world, elapsed_sec());
        std::fflush(stderr);
    }

    // Invalidate cached bucket plans across all slots so next build_bucket_exec_plan() binds newly loaded CMM weights.
    for (int sl = 0; sl <= DSV41_SHARED_BANK; ++sl) {
        for (int r = 0; r < world; ++r) {
            if (r < (int) slot_bucket_plans_[(size_t) sl].size()) {
                for (auto & bp : slot_bucket_plans_[(size_t) sl][(size_t) r]) bp.ready = false;
            }
        }
    }
    for (int r = 0; r < world; ++r) {
        if (r < (int) batched_plans_.size()) {
            for (auto & bp : batched_plans_[(size_t) r]) bp.ready = false;
        }
    }
    return true;
}

bool dsv41_rank_engine::init_persistent_kv_pool(int context_len, int max_bucket, int max_slots) {
    if (mp_active()) return mp_->init_persistent_kv_pool(context_len, max_bucket, max_slots);
    if (!ready_ || context_len <= 0 || max_bucket <= 0) {
        return false;
    }
    const int n_slots = std::clamp(max_slots, 1, DSV41_MAX_SLOTS);
    max_kv_slots_     = n_slots;
    kv_slots_cap_     = std::max(kv_slots_cap_, dsv41_kv_pool_capacity(context_len, max_bucket, 1));

    bool has_batched_attn = false;
    if (!resolved_.empty()) {
        for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
            if (resolved_[0].attn_batched_bucket[bi][0] != nullptr ||
                resolved_[0].attn_batched_carry_full[bi] != nullptr) {
                has_batched_attn = true;
                break;
            }
        }
    }
    const bool   use_trash  = (n_slots >= 2) || has_batched_attn;
    const int    pool_slots = use_trash ? DSV41_MAX_SLOTS : 1;
    const size_t swa_rows_1 = (size_t) DSV41_SWA_RING_SLOTS;
    const size_t swa_rows_a = (size_t) pool_slots * swa_rows_1 + (use_trash ? 1u : 0u);
    const size_t swa_b1     = swa_rows_1 * 512u;
    const size_t swa_sb1    = swa_rows_1 * 16u;
    const size_t carry_b    = 2u * 512u * sizeof(float);

    if ((int) kv_all_.size() < cfg_.world) {
        kv_all_.resize((size_t) cfg_.world);
    }
    if ((int) slot_verify_carry_.size() < cfg_.world) {
        slot_verify_carry_.resize((size_t) cfg_.world);
    }

    for (int r = 0; r < cfg_.world; ++r) {
        auto & ka = kv_all_[(size_t) r];
        if (!ka.allocated) {
            ka.context_len   = context_len;
            ka.max_bucket    = max_bucket;
            ka.total_slots   = pool_slots;
            ka.has_trash_row = use_trash;
            const std::vector<uint8_t> init_swa_scale(swa_rows_a * 16u, 127u);

            for (int l = 0; l < DSV41_LAYERS; ++l) {
                const dsv41_layer_spec spec = dsv41_describe_layer(l);
                auto &                 e    = ka.layers[l];
                e.owns_swa                  = true;
                e.swa                       = rt_.alloc(r, swa_rows_a * 512u);
                e.swa_scale                 = rt_.alloc(r, swa_rows_a * 16u);
                if (!e.swa.ptr || !e.swa_scale.ptr) return false;
                if (rt_.kind() == mc_backend_kind::HOST_SIM) {
                    std::memset(e.swa.ptr, 0, swa_rows_a * 512u);
                    std::memset(e.swa_scale.ptr, 127, swa_rows_a * 16u);
                } else {
                    const std::vector<uint8_t> init_swa_zero(swa_rows_a * 512u, 0u);
                    rt_.memcpy_h2d(r, e.swa.ptr, init_swa_zero.data(), init_swa_zero.size());
                    rt_.memcpy_h2d(r, e.swa_scale.ptr, init_swa_scale.data(), init_swa_scale.size());
                }
                if (spec.mode == dsv41_layer_mode::FULL || spec.mode == dsv41_layer_mode::PUBLISH) {
                    const size_t cap       = (size_t) dsv41_kv_pool_capacity(context_len, max_bucket, spec.ratio);
                    const size_t main_rows = (size_t) pool_slots * cap + (use_trash ? 1u : 0u);
                    e.owns_main            = true;
                    e.main                 = rt_.alloc(r, main_rows * 256u);
                    e.main_scale           = rt_.alloc(r, main_rows * 32u);
                    e.index                = rt_.alloc(r, main_rows * 64u);
                    e.index_scale          = rt_.alloc(r, main_rows * 4u);
                    if (!e.main.ptr || !e.main_scale.ptr || !e.index.ptr || !e.index_scale.ptr) return false;
                    if (rt_.kind() == mc_backend_kind::HOST_SIM) {
                        std::memset(e.main.ptr, 0, main_rows * 256u);
                        std::memset(e.main_scale.ptr, 127, main_rows * 32u);
                        std::memset(e.index.ptr, 0, main_rows * 64u);
                        std::memset(e.index_scale.ptr, 127, main_rows * 4u);
                    } else {
                        std::vector<uint8_t> init_main_scale(main_rows * 32u, 127u);
                        std::vector<uint8_t> init_idx_scale(main_rows * 4u, 127u);
                        rt_.memcpy_h2d(r, e.main_scale.ptr, init_main_scale.data(), init_main_scale.size());
                        rt_.memcpy_h2d(r, e.index_scale.ptr, init_idx_scale.data(), init_idx_scale.size());
                        // Zero small 4K main/index pools (<= 64 MiB/layer); skip giant 256K main bulk zero to preserve fast startup.
                        if (main_rows <= 32768u) {
                            std::vector<uint8_t> init_main_zero(main_rows * 256u, 0u);
                            std::vector<uint8_t> init_idx_zero(main_rows * 64u, 0u);
                            rt_.memcpy_h2d(r, e.main.ptr, init_main_zero.data(), init_main_zero.size());
                            rt_.memcpy_h2d(r, e.index.ptr, init_idx_zero.data(), init_idx_zero.size());
                        }
                    }
                    if (spec.mode == dsv41_layer_mode::FULL && use_trash) {
                        const size_t cp_bytes = (size_t) DSV41_MAX_SLOTS * DSV41_CARRY_ROW_BYTES;
                        e.carry_pool          = rt_.alloc(r, cp_bytes);
                        if (!e.carry_pool.ptr) return false;
                        if (rt_.kind() == mc_backend_kind::HOST_SIM) {
                            std::memset(e.carry_pool.ptr, 0, cp_bytes);
                        } else {
                            std::vector<uint8_t> z(cp_bytes, 0u);
                            rt_.memcpy_h2d(r, e.carry_pool.ptr, z.data(), z.size());
                        }
                    }
                } else if (spec.mode == dsv41_layer_mode::REINDEX && spec.kv_source >= 0) {
                    const auto & src = ka.layers[spec.kv_source];
                    e.owns_main      = false;
                    e.main           = src.main;
                    e.main_scale     = src.main_scale;
                    e.index          = src.index;
                    e.index_scale    = src.index_scale;
                } else if ((spec.mode == dsv41_layer_mode::REUSE_R2 || spec.mode == dsv41_layer_mode::REUSE_R1) && spec.kv_source >= 0) {
                    const auto & src = ka.layers[spec.kv_source];
                    e.owns_main      = false;
                    e.main           = src.main;
                    e.main_scale     = src.main_scale;
                    e.index          = src.index;
                    e.index_scale    = src.index_scale;
                }
            }
            if (use_trash) {
                for (int sl = 0; sl < DSV41_MAX_SLOTS; ++sl) {
                    for (int fi = 0; fi < 3; ++fi) {
                        if (!slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi].ptr) {
                            const size_t svc_bytes = (size_t) DSV41_SLOT_CARRY_CAP * DSV41_CARRY_ROW_BYTES;
                            slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi] = rt_.alloc(r, svc_bytes);
                            if (!slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi].ptr) return false;
                            if (rt_.kind() == mc_backend_kind::HOST_SIM) {
                                std::memset(slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi].ptr, 0, svc_bytes);
                            } else {
                                std::vector<uint8_t> z(svc_bytes, 0u);
                                rt_.memcpy_h2d(r, slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi].ptr, z.data(), z.size());
                            }
                        }
                    }
                }
            }
            ka.allocated = true;
        }

        if ((int) kv_pools_[(size_t) r].size() < n_slots) {
            kv_pools_[(size_t) r].resize((size_t) n_slots);
        }
        for (int sl = 0; sl < n_slots; ++sl) {
            auto & kp = kv_pools_[(size_t) r][(size_t) sl];
            if (kp.allocated) {
                continue;
            }
            kp.context_len   = context_len;
            kp.max_bucket    = max_bucket;
            kp.total_slots   = 1;
            kp.has_trash_row = false;
            for (int l = 0; l < DSV41_LAYERS; ++l) {
                const dsv41_layer_spec spec = dsv41_describe_layer(l);
                const auto &           all  = ka.layers[l];
                auto &                 e    = kp.layers[l];
                e.owns_swa                  = false;
                e.owns_main                 = false;
                e.swa       = { r, static_cast<uint8_t *>(all.swa.ptr) + (size_t) sl * swa_b1, swa_b1 };
                e.swa_scale = { r, static_cast<uint8_t *>(all.swa_scale.ptr) + (size_t) sl * swa_sb1, swa_sb1 };
                if (spec.ratio == 2 && spec.mode == dsv41_layer_mode::FULL) {
                    e.carry = rt_.alloc(r, carry_b);
                    if (!e.carry.ptr) return false;
                }
                if (all.main.ptr) {
                    const size_t cap = (size_t) dsv41_kv_pool_capacity(context_len, max_bucket, spec.ratio);
                    e.main       = { r, static_cast<uint8_t *>(all.main.ptr) + (size_t) sl * cap * 256u, cap * 256u };
                    e.main_scale = { r, static_cast<uint8_t *>(all.main_scale.ptr) + (size_t) sl * cap * 32u, cap * 32u };
                }
                if (all.index.ptr) {
                    const size_t cap = (size_t) dsv41_kv_pool_capacity(context_len, max_bucket, spec.ratio);
                    e.index       = { r, static_cast<uint8_t *>(all.index.ptr) + (size_t) sl * cap * 64u, cap * 64u };
                    e.index_scale = { r, static_cast<uint8_t *>(all.index_scale.ptr) + (size_t) sl * cap * 4u, cap * 4u };
                }
            }
            kp.allocated = true;
        }
    }
    return true;
}

bool dsv41_rank_engine::batched_attn_ready(int bucket_idx) const {
    if (mp_active()) return bucket_idx >= 0 && bucket_idx < DSV41_NUM_BUCKETS && mp_->caps().batched_attn_ready[bucket_idx] != 0;
    if (!ready_ || bucket_idx < 0 || bucket_idx >= DSV41_NUM_BUCKETS || resolved_.empty()) return false;
    if (kv_all_.empty() || !kv_all_[0].allocated || !kv_all_[0].has_trash_row ||
        kv_all_[0].total_slots != DSV41_MAX_SLOTS) {
        return false;
    }
    const int rows = DSV41_BUCKET_ROWS[bucket_idx];
    const bool exact_lmh_ok = (rows >= 8) ||
        (cfg_.lm_head_fmt != dsv41_lm_head_fmt::BF16 && resolved_[0].lm_head_bucket_mxfp8[bucket_idx] != nullptr) ||
        (resolved_[0].lm_head_bucket[bucket_idx] != nullptr);
    if (rt_.shmem_active() && shard_world() > 1) {
        bool fused_ok = exact_lmh_ok;
        for (int l = 0; fused_ok && l < DSV41_LAYERS; ++l) {
            if (!resolved_[0].layer_fused_bucket[bucket_idx][l]) fused_ok = false;
        }
        if (fused_ok) return true;
    }
    if (!resolved_[0].moe_bucket[bucket_idx]) return false;
    for (int l = 0; l < DSV41_LAYERS; ++l) {
        if (!resolved_[0].attn_batched_bucket[bucket_idx][l]) return false;
    }
    return true;
}

bool dsv41_rank_engine::batched_attn_carry_ready(int bucket_idx) const {
    if (mp_active()) return bucket_idx >= 0 && bucket_idx < DSV41_NUM_BUCKETS && mp_->caps().batched_attn_carry_ready[bucket_idx] != 0;
    if (!ready_ || bucket_idx < 0 || bucket_idx >= DSV41_NUM_BUCKETS || resolved_.empty()) return false;
    if (kv_all_.empty() || !kv_all_[0].allocated || !kv_all_[0].has_trash_row ||
        kv_all_[0].total_slots != DSV41_MAX_SLOTS || !kv_all_[0].layers[2].carry_pool.ptr) {
        return false;
    }
    const int rows = DSV41_BUCKET_ROWS[bucket_idx];
    const bool exact_lmh_ok = (rows >= 8) ||
        (cfg_.lm_head_fmt != dsv41_lm_head_fmt::BF16 && resolved_[0].lm_head_bucket_mxfp8[bucket_idx] != nullptr) ||
        (resolved_[0].lm_head_bucket[bucket_idx] != nullptr);
    if (rt_.shmem_active() && shard_world() > 1 && resolved_[0].layer_fused_carry_full[bucket_idx]) {
        bool fused_ok = exact_lmh_ok;
        for (int l = 0; fused_ok && l < DSV41_LAYERS; ++l) {
            if (dsv41_describe_layer(l).mode == dsv41_layer_mode::FULL) continue;
            if (!resolved_[0].layer_fused_bucket[bucket_idx][l]) fused_ok = false;
        }
        if (fused_ok) return true;
    }
    if (!resolved_[0].moe_bucket[bucket_idx]) return false;
    if (!resolved_[0].attn_batched_carry_full[bucket_idx]) return false;
    for (int l = 0; l < DSV41_LAYERS; ++l) {
        if (dsv41_describe_layer(l).mode == dsv41_layer_mode::FULL) continue;
        if (!resolved_[0].attn_batched_bucket[bucket_idx][l]) return false;
    }
    return true;
}

int dsv41_rank_engine::max_batched_bucket_rows(bool need_tails, bool require_carry) const {
    if (mp_active()) return mp_->caps().max_batched_bucket_rows[need_tails ? 1 : 0][require_carry ? 1 : 0];
    int best = 0;
    for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
        const bool ok = require_carry ? batched_attn_carry_ready(bi) : (batched_attn_ready(bi) || batched_attn_carry_ready(bi));
        if (!ok) continue;
        const int rows = DSV41_BUCKET_ROWS[bi];
        if (need_tails && !resolve_bucket_lm_head(0, rows)) continue;
        best = std::max(best, rows);
    }
    return best > 0 ? best : 32;
}

bool dsv41_rank_engine::build_batched_exec_plan(int bucket_idx, bool enable_dspark, bool use_carry_pool) {
    if (mp_active()) return mp_->build_batched_exec_plan(bucket_idx, enable_dspark, use_carry_pool);
    if (use_carry_pool ? !batched_attn_carry_ready(bucket_idx) : !batched_attn_ready(bucket_idx)) return false;
    const int    rows       = DSV41_BUCKET_ROWS[bucket_idx];
    const size_t full_elems = (size_t) rows * (size_t) cfg_.hidden;
    const size_t full_bytes = full_elems * sizeof(uint16_t);
    const size_t res_bytes  = (size_t) DSV41_HC_STREAMS * full_bytes;
    const size_t pre_bytes  = (size_t) rows * DSV41_HC_STREAMS * sizeof(float);
    const size_t comb_bytes = (size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t i32_bytes  = (size_t) rows * sizeof(int32_t);
    const size_t rot_bytes  = (size_t) rows * 64u * sizeof(float);

    ensure_buffers_for_bank(DSV41_SHARED_BANK, std::max(rows, max_loaded_bucket_rows(0)));

    for (int r = 0; r < cfg_.world; ++r) {
        ensure_ar_host_ptr(r, full_elems);
        auto &       plan     = batched_plans_[(size_t) r][(size_t) bucket_idx];
        plan.bucket_rows      = rows;
        plan.uses_carry_pool  = use_carry_pool;
        plan.layers.assign(DSV41_LAYERS, {});
        plan.tails.clear();
        auto &       b    = bufs_[DSV41_SHARED_BANK][(size_t) r];
        auto &       ka_p = kv_all_[(size_t) r];
        const auto * rw   = (r < (int) weights_.size() && weights_[(size_t) r].loaded) ? &weights_[(size_t) r] : nullptr;

        const bool can_use_fused = rt_.shmem_active() && shard_world() > 1 &&
                                   b.attn_full.ptr != nullptr && b.attn_full.ptr == rt_.shmem_attn_partial() &&
                                   b.ar_recv.ptr != nullptr && b.ar_recv.ptr == rt_.shmem_moe_partial() &&
                                   full_bytes <= rt_.shmem_partial_bytes();
        auto map_fused_wname = [](const std::string & wn, const char * pfx) -> std::string {
            if (wn == "hc" || wn == "hc_scale" || wn == "base" || wn == "gain" || wn == "norm") {
                return std::string(pfx) + wn;
            }
            return wn;
        };

        const auto ml      = dsv41_meta_slab_layout::make(rows);
        const bool use_ms  = (b.meta_slab.ptr != nullptr && b.meta_slab.bytes >= ml.total_bytes);
        const bool use_l0i = (b.init_branch.ptr != nullptr && b.init_pre.ptr != nullptr &&
                              b.init_post.ptr != nullptr && b.init_comb.ptr != nullptr);

        for (int l = 0; l < DSV41_LAYERS; ++l) {
            auto &                   slot  = plan.layers[l];
            const dsv41_layer_spec   lspec = dsv41_describe_layer(l);
            const bool               is_cf = use_carry_pool && (lspec.mode == dsv41_layer_mode::FULL);
            const mc_kernel_handle * kf    = can_use_fused
                ? (is_cf ? resolve_bucket_layer_fused_carry(r, rows)
                         : resolve_bucket_layer_fused(r, rows, l))
                : nullptr;
            const int                r_idx = std::clamp(lspec.ratio, 0, 2);
            const int                rk_m  = (r_idx == 2) ? 1 : 0;
            const auto &             mr    = b.meta_r[(size_t) r_idx];
            void * p_valid  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.valid_mask) : b.valid_mask.ptr;
            void * p_pos    = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.positions) : mr.positions.ptr;
            void * p_swab   = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.swa_base) : mr.swa_base.ptr;
            void * p_swaw   = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.swa_write_dest) : mr.swa_write_dest.ptr;
            void * p_cos    = use_ms ? slab_ptr_off(b.meta_slab.ptr, (r_idx == 0) ? ml.cos0 : ml.cos12) : mr.cos.ptr;
            void * p_sin    = use_ms ? slab_ptr_off(b.meta_slab.ptr, (r_idx == 0) ? ml.sin0 : ml.sin12) : mr.sin.ptr;
            void * p_mainb  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.main_base[rk_m]) : mr.main_base.ptr;
            void * p_vlen   = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.valid_lengths[rk_m]) : mr.valid_lengths.ptr;
            void * p_bcnt   = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.block_counts[rk_m]) : mr.block_counts.ptr;
            void * p_paira  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.pair_a_idx[rk_m]) : mr.pair_a_idx.ptr;
            void * p_pairb  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.pair_b_idx[rk_m]) : mr.pair_b_idx.ptr;
            void * p_mainw  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.main_write_dest[rk_m]) : mr.main_write_dest.ptr;
            void * p_ccos   = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.ccos[rk_m]) : mr.ccos.ptr;
            void * p_csin   = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.csin[rk_m]) : mr.csin.ptr;
            void * l_in_pre  = (l == 0 && use_l0i) ? b.init_pre.ptr    : b.mhc_pre_a.ptr;
            void * l_in_br   = (l == 0 && use_l0i) ? b.init_branch.ptr : b.ar_recv.ptr;
            void * l_in_post = (l == 0 && use_l0i) ? b.init_post.ptr   : b.mhc_post_a.ptr;
            void * l_in_comb = (l == 0 && use_l0i) ? b.init_comb.ptr   : b.mhc_comb_a.ptr;
            if (kf) {
                const bool is_tp4_f = bucket_attn_tp4_[(size_t) bucket_idx] && shard_world() > 1;
                const bool direct_tap_f = enable_dspark && l >= 37 && l <= 39 &&
                                          b.dspark_taps.ptr != nullptr && 3u * res_bytes <= b.dspark_taps.bytes;
                void * mid_res_p = direct_tap_f
                    ? static_cast<uint8_t *>(b.dspark_taps.ptr) + (size_t) (l - 37) * res_bytes
                    : b.residual_alt.ptr;
                std::map<std::string, mc_io_tensor> in_f = {
                    { "residual",       { b.residual.ptr, res_bytes } },
                    { "incoming_pre",   { l_in_pre, pre_bytes } },
                    { "prev_branch",    { l_in_br, full_bytes } },
                    { "prev_post",      { l_in_post, pre_bytes } },
                    { "prev_comb",      { l_in_comb, comb_bytes } },
                    { "mid_residual",   { mid_res_p, res_bytes } },
                    { "mid_pre",        { b.mhc_pre_b.ptr, pre_bytes } },
                    { "mid_post",       { b.mhc_post_b.ptr, pre_bytes } },
                    { "mid_comb",       { b.mhc_comb_b.ptr, comb_bytes } },
                    { "partial_attn",   { b.attn_full.ptr, full_bytes } },
                    { "positions",      { p_pos, i32_bytes } },
                    { "cos",            { p_cos, rot_bytes } },
                    { "sin",            { p_sin, rot_bytes } },
                    { "swa_base",       { p_swab, i32_bytes } },
                    { "swa_write_dest", { p_swaw, i32_bytes } },
                    { "swa",            { ka_p.layers[l].swa.ptr, ka_p.layers[l].swa.bytes } },
                    { "swa_scale",      { ka_p.layers[l].swa_scale.ptr, ka_p.layers[l].swa_scale.bytes } },
                    { "main_base",      { p_mainb, i32_bytes } },
                    { "pair_a_idx",     { p_paira, i32_bytes } },
                    { "pair_b_idx",     { p_pairb, i32_bytes } },
                    { "main_write_dest",{ p_mainw, i32_bytes } },
                    { "ccos",           { p_ccos, rot_bytes } },
                    { "csin",           { p_csin, rot_bytes } },
                    { "valid",          { p_valid, (size_t) rows } },
                    { "tmp_x",          { b.tmp_x.ptr, full_bytes } },
                };
                if (ka_p.layers[l].main.ptr) {
                    in_f["main"]          = { ka_p.layers[l].main.ptr, ka_p.layers[l].main.bytes };
                    in_f["main_scale"]    = { ka_p.layers[l].main_scale.ptr, ka_p.layers[l].main_scale.bytes };
                    in_f["valid_lengths"] = { p_vlen, i32_bytes };
                    in_f["selected"]      = { b.selected.ptr, (size_t) rows * 512u * sizeof(int32_t) };
                    in_f["blocks"]        = { b.blocks.ptr, (size_t) rows * 2048u * sizeof(int32_t) };
                    in_f["block_counts"]  = { p_bcnt, i32_bytes };
                }
                if (ka_p.layers[l].index.ptr) {
                    in_f["index"]       = { ka_p.layers[l].index.ptr, ka_p.layers[l].index.bytes };
                    in_f["index_scale"] = { ka_p.layers[l].index_scale.ptr, ka_p.layers[l].index_scale.bytes };
                }
                const int fi = (l == 2) ? 0 : (l == 8 ? 1 : (l == 14 ? 2 : -1));
                if (is_cf && fi >= 0 && ka_p.layers[l].carry_pool.ptr && b.verify_carry[(size_t) fi].ptr) {
                    in_f["carry_pool"]   = { ka_p.layers[l].carry_pool.ptr, ka_p.layers[l].carry_pool.bytes };
                    in_f["verify_carry"] = { b.verify_carry[(size_t) fi].ptr, (size_t) rows * DSV41_CARRY_ROW_BYTES };
                }
                if (rw) {
                    for (const auto & [wn, wb] : rw->attn[l]) {
                        if (wb.ptr) in_f[map_fused_wname(wn, "a_")] = { wb.ptr, wb.bytes };
                    }
                    if (is_tp4_f) {
                        for (const auto & [wn, wb] : rw->attn_tp4[l]) {
                            if (wb.ptr) in_f[map_fused_wname(wn, "a_")] = { wb.ptr, wb.bytes };
                        }
                    }
                    for (const auto & [wn, wb] : rw->moe[l]) {
                        if (wb.ptr) in_f[map_fused_wname(wn, "m_")] = { wb.ptr, wb.bytes };
                    }
                }
                std::map<std::string, mc_io_tensor> out_f = {
                    { "partial_moe",  { b.ar_recv.ptr, full_bytes } },
                    { "next_pre",     { b.mhc_pre_a.ptr, pre_bytes } },
                    { "post",         { b.mhc_post_a.ptr, pre_bytes } },
                    { "comb",         { b.mhc_comb_a.ptr, comb_bytes } },
                    { "residual_out", { b.residual.ptr, res_bytes } },
                };
                if (!dsv41_bind_named_io(*kf, in_f, out_f, slot.fused_layer, 0)) {
                    if (rt_.kind() == mc_backend_kind::AXCL) {
                        std::fprintf(stderr, "[dsv41] ERROR: build_batched_exec_plan layer_fused bind failed rank=%d layer=%d T=%d carry=%d\n",
                                     r, l, rows, is_cf ? 1 : 0);
                        std::fflush(stderr);
                        return false;
                    }
                    slot.fused_layer.handle  = kf;
                    slot.fused_layer.group   = 0;
                    slot.fused_layer.inputs  = { { b.residual.ptr, res_bytes } };
                    slot.fused_layer.outputs = { { b.ar_recv.ptr, full_bytes } };
                }
                if (!direct_tap_f && enable_dspark && l >= 37 && l <= 39) {
                    slot.tap_src   = b.residual_alt.ptr;
                    slot.tap_dst   = static_cast<uint8_t *>(b.dspark_taps.ptr) + (size_t) (l - 37) * res_bytes;
                    slot.tap_bytes = res_bytes;
                }
                continue;
            }
            const mc_kernel_handle * ka    = is_cf ? resolve_bucket_attn_batched_carry(r, rows)
                                                   : resolve_bucket_attn_batched(r, rows, l);
            const mc_kernel_handle * km    = resolve_bucket_moe(r, rows);
            if (!ka || !km) return false;

            std::map<std::string, mc_io_tensor> in_a = {
                { "residual",       { b.residual.ptr, res_bytes } },
                { "incoming_pre",   { l_in_pre, pre_bytes } },
                { "prev_branch",    { l_in_br, full_bytes } },
                { "prev_post",      { l_in_post, pre_bytes } },
                { "prev_comb",      { l_in_comb, comb_bytes } },
                { "positions",      { p_pos, i32_bytes } },
                { "cos",            { p_cos, rot_bytes } },
                { "sin",            { p_sin, rot_bytes } },
                { "swa_base",       { p_swab, i32_bytes } },
                { "swa_write_dest", { p_swaw, i32_bytes } },
                { "swa",            { ka_p.layers[l].swa.ptr, ka_p.layers[l].swa.bytes } },
                { "swa_scale",      { ka_p.layers[l].swa_scale.ptr, ka_p.layers[l].swa_scale.bytes } },
                { "main_base",      { p_mainb, i32_bytes } },
                { "pair_a_idx",     { p_paira, i32_bytes } },
                { "pair_b_idx",     { p_pairb, i32_bytes } },
                { "main_write_dest",{ p_mainw, i32_bytes } },
                { "ccos",           { p_ccos, rot_bytes } },
                { "csin",           { p_csin, rot_bytes } },
            };
            const bool is_tp4_b = bucket_attn_tp4_[(size_t) bucket_idx] && shard_world() > 1;
            const size_t q_cols_b = is_tp4_b ? 8192u : 32768u;
            if (b.tmp_q.ptr) {
                in_a["tmp_q"] = { b.tmp_q.ptr, (size_t) rows * q_cols_b * sizeof(uint16_t) };
            }
            if (ka_p.layers[l].main.ptr) {
                in_a["main"]            = { ka_p.layers[l].main.ptr, ka_p.layers[l].main.bytes };
                in_a["main_scale"]      = { ka_p.layers[l].main_scale.ptr, ka_p.layers[l].main_scale.bytes };
                in_a["valid_lengths"]   = { p_vlen, i32_bytes };
                in_a["selected"]        = { b.selected.ptr, (size_t) rows * 512u * sizeof(int32_t) };
                in_a["blocks"]          = { b.blocks.ptr, (size_t) rows * 2048u * sizeof(int32_t) };
                in_a["block_counts"]    = { p_bcnt, i32_bytes };
            }
            if (ka_p.layers[l].index.ptr) {
                in_a["index"]       = { ka_p.layers[l].index.ptr, ka_p.layers[l].index.bytes };
                in_a["index_scale"] = { ka_p.layers[l].index_scale.ptr, ka_p.layers[l].index_scale.bytes };
            }
            const int fi = (l == 2) ? 0 : (l == 8 ? 1 : (l == 14 ? 2 : -1));
            if (is_cf && fi >= 0 && ka_p.layers[l].carry_pool.ptr && b.verify_carry[(size_t) fi].ptr) {
                in_a["carry_pool"]   = { ka_p.layers[l].carry_pool.ptr, ka_p.layers[l].carry_pool.bytes };
                in_a["verify_carry"] = { b.verify_carry[(size_t) fi].ptr, (size_t) rows * DSV41_CARRY_ROW_BYTES };
            }
            if (rw) {
                for (const auto & [wn, wb] : rw->attn[l]) {
                    if (wb.ptr) in_a[wn] = { wb.ptr, wb.bytes };
                }
                if (is_tp4_b) {
                    for (const auto & [wn, wb] : rw->attn_tp4[l]) {
                        if (wb.ptr) in_a[wn] = { wb.ptr, wb.bytes };
                    }
                }
            }
            const bool direct_tap = enable_dspark && l >= 37 && l <= 39 &&
                                    b.dspark_taps.ptr != nullptr && 3u * res_bytes <= b.dspark_taps.bytes;
            void *     attn_res_p = direct_tap
                ? static_cast<uint8_t *>(b.dspark_taps.ptr) + (size_t) (l - 37) * res_bytes
                : b.residual_alt.ptr;
            std::map<std::string, mc_io_tensor> out_a = {
                { "residual_out", { attn_res_p, res_bytes } },
                { "next_pre",     { b.mhc_pre_b.ptr, pre_bytes } },
                { "partial",      { b.attn_full.ptr, full_bytes } },
                { "post",         { b.mhc_post_b.ptr, pre_bytes } },
                { "comb",         { b.mhc_comb_b.ptr, comb_bytes } },
                { "swa",          { ka_p.layers[l].swa.ptr, ka_p.layers[l].swa.bytes } },
                { "swa_scale",    { ka_p.layers[l].swa_scale.ptr, ka_p.layers[l].swa_scale.bytes } },
            };
            if (ka_p.layers[l].main.ptr) {
                out_a["main"]       = { ka_p.layers[l].main.ptr, ka_p.layers[l].main.bytes };
                out_a["main_scale"] = { ka_p.layers[l].main_scale.ptr, ka_p.layers[l].main_scale.bytes };
                out_a["selected"]   = { b.selected.ptr, (size_t) rows * 512u * sizeof(int32_t) };
                out_a["blocks"]     = { b.blocks.ptr, (size_t) rows * 2048u * sizeof(int32_t) };
            }
            if (ka_p.layers[l].index.ptr) {
                out_a["index"]       = { ka_p.layers[l].index.ptr, ka_p.layers[l].index.bytes };
                out_a["index_scale"] = { ka_p.layers[l].index_scale.ptr, ka_p.layers[l].index_scale.bytes };
            }
            if (is_cf && fi >= 0 && b.verify_carry[(size_t) fi].ptr) {
                out_a["verify_carry"] = { b.verify_carry[(size_t) fi].ptr, (size_t) rows * DSV41_CARRY_ROW_BYTES };
            }
            if (b.tmp_q.ptr) {
                out_a["tmp_q"] = { b.tmp_q.ptr, (size_t) rows * q_cols_b * sizeof(uint16_t) };
            }
            if (!dsv41_bind_named_io(*ka, in_a, out_a, slot.attn, 0)) {
                if (rt_.kind() == mc_backend_kind::AXCL) {
                    std::fprintf(stderr, "[dsv41] ERROR: build_batched_exec_plan attn bind failed rank=%d layer=%d T=%d\n",
                                 r, l, rows);
                    std::fflush(stderr);
                    return false;
                }
                slot.attn.handle  = ka;
                slot.attn.group   = 0;
                slot.attn.inputs  = { { b.residual.ptr, res_bytes } };
                slot.attn.outputs = { { b.attn_full.ptr, full_bytes } };
            }

            std::map<std::string, mc_io_tensor> in_m = {
                { "residual",     { attn_res_p, res_bytes } },
                { "incoming_pre", { b.mhc_pre_b.ptr, pre_bytes } },
                { "prev_branch",  { b.attn_full.ptr, full_bytes } },
                { "prev_post",    { b.mhc_post_b.ptr, pre_bytes } },
                { "prev_comb",    { b.mhc_comb_b.ptr, comb_bytes } },
                { "valid",        { p_valid, (size_t) rows } },
                { "tmp_x",        { b.tmp_x.ptr, full_bytes } },
            };
            if (rw) {
                for (const auto & [wn, wb] : rw->moe[l]) {
                    if (wb.ptr) in_m[wn] = { wb.ptr, wb.bytes };
                }
            }
            const std::map<std::string, mc_io_tensor> out_m = {
                { "residual_out", { b.residual.ptr, res_bytes } },
                { "next_pre",     { b.mhc_pre_a.ptr, pre_bytes } },
                { "partial",      { b.ar_recv.ptr, full_bytes } },
                { "post",         { b.mhc_post_a.ptr, pre_bytes } },
                { "comb",         { b.mhc_comb_a.ptr, comb_bytes } },
                { "tmp_x",        { b.tmp_x.ptr, full_bytes } },
            };
            if (!dsv41_bind_named_io(*km, in_m, out_m, slot.moe, 0)) {
                if (rt_.kind() == mc_backend_kind::AXCL) {
                    std::fprintf(stderr, "[dsv41] ERROR: build_batched_exec_plan moe bind failed rank=%d layer=%d T=%d\n",
                                 r, l, rows);
                    std::fflush(stderr);
                    return false;
                }
                slot.moe.handle  = km;
                slot.moe.group   = 0;
                slot.moe.inputs  = { { b.attn_full.ptr, full_bytes }, { b.residual_alt.ptr, res_bytes } };
                slot.moe.outputs = { { b.ar_recv.ptr, full_bytes } };
            }
            if (bucket_attn_tp4_[(size_t) bucket_idx] && shard_world() > 1) {
                slot.attn_ar_send  = b.attn_full.ptr;
                slot.attn_ar_recv  = b.attn_full.ptr;
                slot.attn_ar_count = full_elems;
            }
            slot.ar_send  = b.ar_recv.ptr;
            slot.ar_recv  = b.ar_recv.ptr;
            slot.ar_count = full_elems;
            if (rt_.shmem_active() && shard_world() > 1) {
                const bool attn_fused = ka->neulink_fused;
                const bool moe_fused  = km->neulink_fused;
                const bool attn_needs = !attn_fused && (slot.attn_ar_count > 0);
                const bool moe_needs  = !moe_fused;
                if ((attn_fused || attn_needs) && (moe_fused || moe_needs)) {
                    const mc_kernel_handle * k_even = attn_needs ? resolve_neulink_add(r, rows, false) : nullptr;
                    const mc_kernel_handle * k_odd  = moe_needs  ? resolve_neulink_add(r, rows, true)  : nullptr;
                    if ((!attn_needs || k_even) && (!moe_needs || k_odd)) {
                        if (k_even && !bind_neulink_add_call(r, k_even, b.attn_full.ptr, full_bytes, slot.neulink_attn_ar)) {
                            std::fprintf(stderr, "[dsv41] ERROR: bind neulink_add_even failed rank=%d T=%d\n", r, rows);
                            return false;
                        }
                        if (k_odd && !bind_neulink_add_call(r, k_odd, b.ar_recv.ptr, full_bytes, slot.neulink_moe_ar)) {
                            std::fprintf(stderr, "[dsv41] ERROR: bind neulink_add_odd failed rank=%d T=%d\n", r, rows);
                            return false;
                        }
                    } else if (attn_fused != moe_fused) {
                        std::fprintf(stderr, "[dsv41] ERROR: mismatched fused parity (attn_fused=%d moe_fused=%d) without standalone neulink_add T=%d\n",
                                     attn_fused ? 1 : 0, moe_fused ? 1 : 0, rows);
                        return false;
                    }
                }
            }
            if (!direct_tap && enable_dspark && l >= 37 && l <= 39) {
                slot.tap_src   = b.residual_alt.ptr;
                slot.tap_dst   = static_cast<uint8_t *>(b.dspark_taps.ptr) + (size_t) (l - 37) * res_bytes;
                slot.tap_bytes = res_bytes;
            }
        }

        const mc_kernel_handle * lm = resolve_bucket_lm_head(r, rows);
        if (!lm) lm = resolved_[r].lm_head_fused;
        if (lm) {
            std::map<std::string, mc_io_tensor> in_lm = {
                { "residual",     { b.residual.ptr, res_bytes } },
                { "incoming_pre", { b.mhc_pre_a.ptr, pre_bytes } },
                { "prev_branch",  { b.ar_recv.ptr, full_bytes } },
                { "prev_post",    { b.mhc_post_a.ptr, pre_bytes } },
                { "prev_comb",    { b.mhc_comb_a.ptr, comb_bytes } },
            };
            if (rw) {
                for (const auto & [wn, wb] : rw->lm_head) {
                    if (wb.ptr) in_lm[wn] = { wb.ptr, wb.bytes };
                }
            }
            const std::map<std::string, mc_io_tensor> out_lm = {
                { "local_argmax",  { b.lm_argmax.ptr, (size_t) rows * 4u * sizeof(int32_t) } },
                { "local_max_val", { b.lm_max_val.ptr, (size_t) rows * 4u * sizeof(float) } },
            };
            dsv41_kernel_call tc_lm;
            if (!dsv41_bind_named_io(*lm, in_lm, out_lm, tc_lm, 0)) {
                if (rt_.kind() == mc_backend_kind::AXCL) return false;
                tc_lm.handle  = lm;
                tc_lm.group   = 0;
                tc_lm.inputs  = { { b.residual.ptr, res_bytes } };
                tc_lm.outputs = {
                    { b.lm_max_val.ptr, (size_t) rows * 4u * sizeof(float) },
                    { b.lm_argmax.ptr,  (size_t) rows * 4u * sizeof(int32_t) },
                };
            }
            plan.tails.push_back(std::move(tc_lm));
        }
        if (enable_dspark) {
            const mc_kernel_handle * mp = resolve_bucket_dspark_main_proj(r, rows);
            if (!mp) mp = resolved_[r].dspark_seed;
            if (mp) {
                uint8_t * taps_base = static_cast<uint8_t *>(b.dspark_taps.ptr);
                std::map<std::string, mc_io_tensor> in_mp = {
                    { "tap0", { taps_base,                 res_bytes } },
                    { "tap1", { taps_base + res_bytes,     res_bytes } },
                    { "tap2", { taps_base + 2 * res_bytes, res_bytes } },
                };
                if (rw) {
                    for (const auto & [wn, wb] : rw->dspark_proj) {
                        if (wb.ptr) in_mp[wn] = { wb.ptr, wb.bytes };
                    }
                }
                const std::map<std::string, mc_io_tensor> out_mp = {
                    { "out_main_x", { b.dspark_seed.ptr, full_bytes } },
                };
                dsv41_kernel_call tc_mp;
                if (!dsv41_bind_named_io(*mp, in_mp, out_mp, tc_mp, 0)) {
                    if (rt_.kind() == mc_backend_kind::AXCL) return false;
                    tc_mp.handle  = mp;
                    tc_mp.group   = 0;
                    tc_mp.inputs  = {
                        { taps_base,                 res_bytes },
                        { taps_base + res_bytes,     res_bytes },
                        { taps_base + 2 * res_bytes, res_bytes },
                    };
                    tc_mp.outputs = { { b.dspark_seed.ptr, full_bytes } };
                }
                plan.tails.push_back(std::move(tc_mp));
            }
        }
        plan.ready = true;
    }
    return true;
}

bool dsv41_rank_engine::prepare_batched_step_state(const std::vector<dsv41_batched_seq_item> & items,
                                                   int                                         bucket_rows,
                                                   int                                         context_len,
                                                   multichip_scheduler *                       sched,
                                                   bool                                        use_carry_pool) {
    if (mp_active()) return mp_->prepare_batched_step_state(items, bucket_rows, context_len, use_carry_pool);
    if (!ready_ || bucket_rows <= 0) return false;
    ensure_buffers_for_bank(DSV41_SHARED_BANK, std::max(bucket_rows, max_loaded_bucket_rows(0)));

    const int kv_max_b = (!kv_all_.empty() && kv_all_[0].max_bucket > 0) ? kv_all_[0].max_bucket : 32;
    const dsv41_batched_attn_meta meta =
        dsv41_build_batched_attn_meta(items, bucket_rows, context_len, kv_max_b, use_carry_pool);

    int max_p = context_len + bucket_rows + 64;
    for (int32_t p : meta.positions) {
        if (p + 16 > max_p) max_p = p + 16;
    }
    ensure_rope_tables(max_p);

    const auto ml = dsv41_meta_slab_layout::make(bucket_rows);
    auto &     b0 = bufs_[DSV41_SHARED_BANK][0];
    std::vector<uint8_t> fallback_slab;
    uint8_t * slab_host = nullptr;
    bool      use_async_slab = false;
    if (b0.pinned_meta && b0.pinned_meta_bytes >= ml.total_bytes) {
        slab_host      = static_cast<uint8_t *>(b0.pinned_meta);
        use_async_slab = false;  // Fence single-slab DMA H2D before NPU Layer 0 reads metadata
    } else {
        fallback_slab.resize(ml.total_bytes, 0);
        slab_host      = fallback_slab.data();
        use_async_slab = false;
    }

    std::memcpy(slab_host + ml.valid_mask,     meta.valid_mask.data(),     meta.valid_mask.size());
    std::memcpy(slab_host + ml.positions,      meta.positions.data(),      meta.positions.size() * sizeof(int32_t));
    std::memcpy(slab_host + ml.swa_base,       meta.swa_base.data(),       meta.swa_base.size() * sizeof(int32_t));
    std::memcpy(slab_host + ml.swa_write_dest, meta.swa_write_dest.data(), meta.swa_write_dest.size() * sizeof(int32_t));

    float * cos0_p  = reinterpret_cast<float *>(slab_host + ml.cos0);
    float * sin0_p  = reinterpret_cast<float *>(slab_host + ml.sin0);
    float * cos12_p = reinterpret_cast<float *>(slab_host + ml.cos12);
    float * sin12_p = reinterpret_cast<float *>(slab_host + ml.sin12);
    for (int t = 0; t < bucket_rows; ++t) {
        const int p = std::clamp(meta.positions[(size_t) t], 0, rope_max_pos_ - 1);
        std::memcpy(cos0_p  + (size_t) t * 32u, rope_cos_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
        std::memcpy(sin0_p  + (size_t) t * 32u, rope_sin_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
        std::memcpy(cos12_p + (size_t) t * 32u, rope_cos_tbl_[1].data() + (size_t) p * 32u, 32u * sizeof(float));
        std::memcpy(sin12_p + (size_t) t * 32u, rope_sin_tbl_[1].data() + (size_t) p * 32u, 32u * sizeof(float));
    }
    for (int ratio = 1; ratio <= 2; ++ratio) {
        const int    k  = ratio - 1;
        const auto & rm = meta.ratio_meta[(size_t) ratio];
        std::memcpy(slab_host + ml.main_base[k],       rm.main_base.data(),       rm.main_base.size() * sizeof(int32_t));
        std::memcpy(slab_host + ml.valid_lengths[k],   rm.valid_lengths.data(),   rm.valid_lengths.size() * sizeof(int32_t));
        std::memcpy(slab_host + ml.block_counts[k],    rm.block_counts.data(),    rm.block_counts.size() * sizeof(int32_t));
        std::memcpy(slab_host + ml.pair_a_idx[k],      rm.pair_a_idx.data(),      rm.pair_a_idx.size() * sizeof(int32_t));
        std::memcpy(slab_host + ml.pair_b_idx[k],      rm.pair_b_idx.data(),      rm.pair_b_idx.size() * sizeof(int32_t));
        std::memcpy(slab_host + ml.main_write_dest[k], rm.main_write_dest.data(), rm.main_write_dest.size() * sizeof(int32_t));
        float * ccos_p = reinterpret_cast<float *>(slab_host + ml.ccos[k]);
        float * csin_p = reinterpret_cast<float *>(slab_host + ml.csin[k]);
        for (int m = 0; m < rm.n_pairs; ++m) {
            const int cp = std::clamp(rm.pair_rope_pos[(size_t) m], 0, rope_max_pos_ - 1);
            std::memcpy(ccos_p + (size_t) m * 32u, rope_cos_tbl_[(size_t) ratio].data() + (size_t) cp * 32u, 32u * sizeof(float));
            std::memcpy(csin_p + (size_t) m * 32u, rope_sin_tbl_[(size_t) ratio].data() + (size_t) cp * 32u, 32u * sizeof(float));
        }
    }

    std::atomic<bool> ok{ true };
    auto upload_rank = [&](int r) {
        rt_.bind_thread(r);
        auto & b = bufs_[DSV41_SHARED_BANK][(size_t) r];
        if (!rt_.memcpy_h2d(r, b.meta_slab.ptr, slab_host, ml.total_bytes, use_async_slab)) {
            ok.store(false, std::memory_order_relaxed);
            return;
        }
    };
    if (sched && cfg_.world > 1) {
        sched->run_ranks(upload_rank);
    } else {
        for (int r = 0; r < cfg_.world; ++r) upload_rank(r);
    }
    return ok.load(std::memory_order_acquire);
}

void dsv41_rank_engine::reset_slot_carry(int slot_id) {
    if (mp_active()) { mp_->reset_slot(slot_id, 0, true); return; }
    const int sl = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    slot_carry_state_[(size_t) sl] = {};
}

bool dsv41_rank_engine::commit_carry_for_slot(int slot_id, int next_pos, multichip_scheduler * sched) {
    if (!ready_ || kv_all_.empty() || !kv_all_[0].layers[2].carry_pool.ptr || slot_verify_carry_.empty()) {
        return false;
    }
    const int sl = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    if ((next_pos & 1) == 0) {
        return true;  // even start_pos needs no carry row
    }
    auto &    st  = slot_carry_state_[(size_t) sl];
    const int pos = next_pos - 1;
    if (!st.valid || st.committed_pos == pos) {
        return st.valid;
    }
    const int off = pos - st.base_pos;
    if (off < 0 || off >= st.n_rows) {
        return false;
    }
    std::atomic<bool> ok{ true };
    auto copy_rank = [&](int r) {
        rt_.bind_thread(r);
        for (int fi = 0; fi < 3; ++fi) {
            const int l   = DSV41_FULL_LAYERS[fi];
            uint8_t * dst = static_cast<uint8_t *>(kv_all_[(size_t) r].layers[l].carry_pool.ptr) + (size_t) sl * DSV41_CARRY_ROW_BYTES;
            const uint8_t * src = static_cast<const uint8_t *>(slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi].ptr) +
                                  (size_t) off * DSV41_CARRY_ROW_BYTES;
            if (!rt_.memcpy_d2d(r, dst, src, DSV41_CARRY_ROW_BYTES, false)) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
        }
    };
    if (sched && cfg_.world > 1) {
        sched->run_ranks(copy_rank);
    } else {
        for (int r = 0; r < cfg_.world; ++r) copy_rank(r);
    }
    if (ok.load(std::memory_order_acquire)) {
        st.committed_pos = pos;
        return true;
    }
    return false;
}

bool dsv41_rank_engine::stage_verify_carry_for_items(const std::vector<dsv41_batched_seq_item> & items,
                                                     multichip_scheduler &                       sched) {
    if (!ready_ || items.empty() || slot_verify_carry_.empty()) return false;
    std::atomic<bool> ok{ true };
    sched.run_ranks([&](int r) {
        rt_.bind_thread(r);
        auto & b = bufs_[DSV41_SHARED_BANK][(size_t) r];
        for (const auto & it : items) {
            const int sl = std::clamp(it.slot_id, 0, DSV41_MAX_SLOTS - 1);
            if (it.active_rows <= 0) continue;
            const bool last_only = (it.active_rows > DSV41_SLOT_CARRY_CAP);
            const int  src_row   = last_only ? (it.dst_row_off + it.active_rows - 1) : it.dst_row_off;
            const int  n_copy    = last_only ? 1 : it.active_rows;
            for (int fi = 0; fi < 3; ++fi) {
                const uint8_t * src = static_cast<const uint8_t *>(b.verify_carry[(size_t) fi].ptr) +
                                      (size_t) src_row * DSV41_CARRY_ROW_BYTES;
                uint8_t * dst = static_cast<uint8_t *>(slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi].ptr);
                if (!rt_.memcpy_d2d(r, dst, src, (size_t) n_copy * DSV41_CARRY_ROW_BYTES, false)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        }
    });
    if (!ok.load(std::memory_order_acquire)) return false;
    for (const auto & it : items) {
        const int sl = std::clamp(it.slot_id, 0, DSV41_MAX_SLOTS - 1);
        if (it.active_rows <= 0) continue;
        const bool last_only             = (it.active_rows > DSV41_SLOT_CARRY_CAP);
        slot_carry_state_[(size_t) sl]   = {
            last_only ? (it.start_pos + it.active_rows - 1) : it.start_pos,
            last_only ? 1 : it.active_rows,
            -1,
            true,
        };
    }
    return true;
}

bool dsv41_rank_engine::run_batched_40l_all_ranks(const std::vector<dsv41_batched_seq_item> & items,
                                                  int                                         bucket_idx,
                                                  comm_group &                                comm,
                                                  multichip_scheduler &                       sched,
                                                  bool                                        in_graph_comm,
                                                  bool                                        run_tails,
                                                  bool                                        use_carry_pool) {
    if (mp_active()) return mp_->run_batched_40l_all_ranks(items, bucket_idx, in_graph_comm, run_tails, use_carry_pool);
    const bool ready_ok = use_carry_pool ? batched_attn_carry_ready(bucket_idx) : batched_attn_ready(bucket_idx);
    if (!ready_ok || items.empty()) return false;
    if (!batched_plans_[0][(size_t) bucket_idx].ready ||
        batched_plans_[0][(size_t) bucket_idx].uses_carry_pool != use_carry_pool) {
        if (!build_batched_exec_plan(bucket_idx, /*enable_dspark=*/true, use_carry_pool)) {
            return false;
        }
    }

    // Precompute any transactional odd-start carry commits (0 extra host syncs: queued inline on the step stream!).
    struct carry_commit_op {
        int slot_id = 0;
        int src_off = 0;
        int pos     = 0;
    };
    std::vector<carry_commit_op> pre_commits;
    if (use_carry_pool && !slot_verify_carry_.empty()) {
        for (const auto & it : items) {
            if ((it.start_pos & 1) == 0) continue;
            const int sl  = std::clamp(it.slot_id, 0, DSV41_MAX_SLOTS - 1);
            const auto & st = slot_carry_state_[(size_t) sl];
            const int pos = it.start_pos - 1;
            if (st.valid && st.committed_pos != pos) {
                const int off = pos - st.base_pos;
                if (off >= 0 && off < st.n_rows) {
                    pre_commits.push_back({ sl, off, pos });
                }
            }
        }
    }

    std::atomic<bool> all_ok{ true };
    sched.run_ranks([&](int rank) {
        rt_.bind_thread(rank);
        comm.reset_step_counters(rank);
        const auto & plan = batched_plans_[(size_t) rank][(size_t) bucket_idx];
        uint16_t *   ar_h = ar_host_ptr(rank);

        // 1. Batched async D2D transactional carry_pool commits for odd-start slots + single fence before L00.
        if (!pre_commits.empty()) {
            for (const auto & cc : pre_commits) {
                for (int fi = 0; fi < 3; ++fi) {
                    const int l = DSV41_FULL_LAYERS[fi];
                    uint8_t * dst = static_cast<uint8_t *>(kv_all_[(size_t) rank].layers[l].carry_pool.ptr) +
                                    (size_t) cc.slot_id * DSV41_CARRY_ROW_BYTES;
                    const uint8_t * src = static_cast<const uint8_t *>(slot_verify_carry_[(size_t) rank][(size_t) cc.slot_id][(size_t) fi].ptr) +
                                          (size_t) cc.src_off * DSV41_CARRY_ROW_BYTES;
                    if (!rt_.memcpy_d2d(rank, dst, src, DSV41_CARRY_ROW_BYTES, cfg_.async_stream)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            }
            if (cfg_.async_stream && !rt_.sync(rank)) {
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
        }

        int max_active_rows = 0;
        for (const auto & it : items) {
            max_active_rows = std::max(max_active_rows, it.dst_row_off + it.active_rows);
        }
        max_active_rows = std::clamp(max_active_rows, 1, plan.bucket_rows);
        const size_t active_elems = (size_t) max_active_rows * (size_t) cfg_.hidden;

        for (size_t l = 0; l < plan.layers.size(); ++l) {
            const auto & slot = plan.layers[l];
            if (slot.fused_layer.handle) {
                if (!rt_.execute_raw(*slot.fused_layer.handle, slot.fused_layer.group,
                                     slot.fused_layer.inputs.data(), slot.fused_layer.inputs.size(),
                                     slot.fused_layer.outputs.data(), slot.fused_layer.outputs.size(),
                                     cfg_.async_stream)) {
                    std::fprintf(stderr, "[dsv41] ERROR: batched layer_fused execute_raw failed rank=%d layer=%zu T=%d carry=%d\n",
                                 rank, l, plan.bucket_rows, use_carry_pool ? 1 : 0);
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                if (run_tails && slot.tap_bytes > 0 && slot.tap_src && slot.tap_dst) {
                    if (cfg_.async_stream) rt_.sync(rank);
                    if (!rt_.memcpy_d2d(rank, slot.tap_dst, slot.tap_src, slot.tap_bytes, false)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
                continue;
            }
            if (!rt_.execute_raw(*slot.attn.handle, slot.attn.group,
                                 slot.attn.inputs.data(), slot.attn.inputs.size(),
                                 slot.attn.outputs.data(), slot.attn.outputs.size(), cfg_.async_stream)) {
                std::fprintf(stderr, "[dsv41] ERROR: batched attn execute_raw failed rank=%d layer=%zu T=%d carry=%d\n",
                             rank, l, plan.bucket_rows, use_carry_pool ? 1 : 0);
                std::fflush(stderr);
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            const bool attn_in_graph = in_graph_comm || (slot.attn.handle && slot.attn.handle->neulink_fused);
            if (!attn_in_graph && (comm.world() > 1 || shard_world() > 1) && slot.attn_ar_count > 0 && slot.attn_ar_send && slot.attn_ar_recv) {
                if (slot.neulink_attn_ar.handle) {
                    if (!rt_.execute_raw(*slot.neulink_attn_ar.handle, slot.neulink_attn_ar.group,
                                         slot.neulink_attn_ar.inputs.data(), slot.neulink_attn_ar.inputs.size(),
                                         slot.neulink_attn_ar.outputs.data(), slot.neulink_attn_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        std::fprintf(stderr, "[dsv41] ERROR: batched neulink_add_even failed rank=%d layer=%zu T=%d\n",
                                     rank, l, plan.bucket_rows);
                        std::fflush(stderr);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else {
                    const size_t attn_elems = std::min(slot.attn_ar_count, active_elems);
                    if (rt_.kind() == mc_backend_kind::AXCL &&
                        rt_.ccl_allreduce_bf16(rank, slot.attn_ar_send, slot.attn_ar_recv, attn_elems, /*on_comm_stream=*/false)) {
                    } else {
                        const size_t nbytes = attn_elems * sizeof(uint16_t);
                        rt_.sync(rank);
                        rt_.memcpy_d2h(rank, ar_h, slot.attn_ar_send, nbytes, false);
                        comm.all_reduce_sum_bf16(rank, ar_h, attn_elems);
                        rt_.memcpy_h2d(rank, slot.attn_ar_recv, ar_h, nbytes, false);
                    }
                }
            }
            if (run_tails && slot.tap_bytes > 0 && slot.tap_src && slot.tap_dst) {
                if (cfg_.async_stream) rt_.sync(rank);
                if (!rt_.memcpy_d2d(rank, slot.tap_dst, slot.tap_src, slot.tap_bytes, false)) {
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            if (!rt_.execute_raw(*slot.moe.handle, slot.moe.group,
                                 slot.moe.inputs.data(), slot.moe.inputs.size(),
                                 slot.moe.outputs.data(), slot.moe.outputs.size(), cfg_.async_stream)) {
                std::fprintf(stderr, "[dsv41] ERROR: batched moe execute_raw failed rank=%d layer=%zu T=%d\n",
                             rank, l, plan.bucket_rows);
                std::fflush(stderr);
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            const bool moe_in_graph = in_graph_comm || (slot.moe.handle && slot.moe.handle->neulink_fused);
            if (!moe_in_graph && (comm.world() > 1 || shard_world() > 1) && slot.ar_count > 0 && slot.ar_send && slot.ar_recv) {
                if (slot.neulink_moe_ar.handle) {
                    if (!rt_.execute_raw(*slot.neulink_moe_ar.handle, slot.neulink_moe_ar.group,
                                         slot.neulink_moe_ar.inputs.data(), slot.neulink_moe_ar.inputs.size(),
                                         slot.neulink_moe_ar.outputs.data(), slot.neulink_moe_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        std::fprintf(stderr, "[dsv41] ERROR: batched neulink_add_odd failed rank=%d layer=%zu T=%d\n",
                                     rank, l, plan.bucket_rows);
                        std::fflush(stderr);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else {
                    const size_t moe_elems = std::min(slot.ar_count, active_elems);
                    if (rt_.kind() == mc_backend_kind::AXCL &&
                        rt_.ccl_allreduce_bf16(rank, slot.ar_send, slot.ar_recv, moe_elems, /*on_comm_stream=*/false)) {
                    } else {
                        const size_t nbytes = moe_elems * sizeof(uint16_t);
                        rt_.sync(rank);
                        rt_.memcpy_d2h(rank, ar_h, slot.ar_send, nbytes, false);
                        comm.all_reduce_sum_bf16(rank, ar_h, moe_elems);
                        rt_.memcpy_h2d(rank, slot.ar_recv, ar_h, nbytes, false);
                    }
                }
            }
        }
        if (run_tails) {
            for (const auto & tk : plan.tails) {
                if (tk.handle) {
                    if (!rt_.execute_raw(*tk.handle, tk.group,
                                         tk.inputs.data(), tk.inputs.size(),
                                         tk.outputs.data(), tk.outputs.size(), cfg_.async_stream)) {
                        std::fprintf(stderr, "[dsv41] ERROR: batched tail execute_raw failed rank=%d role='%s' T=%d\n",
                                     rank, tk.handle->role.c_str(), plan.bucket_rows);
                        std::fflush(stderr);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }

        // 2. Fence NPU compute before DMA D2D staging of verify_carry -> per-slot staging buffers.
        if (!rt_.sync(rank)) {
            all_ok.store(false, std::memory_order_relaxed);
            return;
        }
        if (use_carry_pool && !slot_verify_carry_.empty()) {
            const auto & b = bufs_[DSV41_SHARED_BANK][(size_t) rank];
            for (const auto & it : items) {
                if (it.active_rows <= 0) continue;
                const int  sl        = std::clamp(it.slot_id, 0, DSV41_MAX_SLOTS - 1);
                const bool last_only = (it.active_rows > DSV41_SLOT_CARRY_CAP);
                const int  src_row   = last_only ? (it.dst_row_off + it.active_rows - 1) : it.dst_row_off;
                const int  n_copy    = last_only ? 1 : it.active_rows;
                for (int fi = 0; fi < 3; ++fi) {
                    const uint8_t * src = static_cast<const uint8_t *>(b.verify_carry[(size_t) fi].ptr) +
                                          (size_t) src_row * DSV41_CARRY_ROW_BYTES;
                    uint8_t * dst = static_cast<uint8_t *>(slot_verify_carry_[(size_t) rank][(size_t) sl][(size_t) fi].ptr);
                    if (!rt_.memcpy_d2d(rank, dst, src, (size_t) n_copy * DSV41_CARRY_ROW_BYTES, cfg_.async_stream)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
        if (!rt_.sync(rank)) {
            all_ok.store(false, std::memory_order_relaxed);
            return;
        }
    });
    if (!all_ok.load(std::memory_order_acquire)) return false;

    if (use_carry_pool) {
        for (const auto & it : items) {
            if (it.active_rows <= 0) continue;
            const int  sl                  = std::clamp(it.slot_id, 0, DSV41_MAX_SLOTS - 1);
            const bool last_only           = (it.active_rows > DSV41_SLOT_CARRY_CAP);
            slot_carry_state_[(size_t) sl] = {
                last_only ? (it.start_pos + it.active_rows - 1) : it.start_pos,
                last_only ? 1 : it.active_rows,
                -1,
                true,
            };
        }
    }
    return true;
}

bool dsv41_rank_engine::build_bucket_exec_plan(int bucket_idx, bool enable_dspark, int slot_id) {
    if (mp_active()) return mp_->build_bucket_exec_plan(bucket_idx, enable_dspark, slot_id);
    if (!ready_ || bucket_idx < 0 || bucket_idx >= DSV41_NUM_BUCKETS) {
        return false;
    }
    const int    rows       = DSV41_BUCKET_ROWS[bucket_idx];
    const size_t full_elems = (size_t) rows * (size_t) cfg_.hidden;
    const size_t full_bytes = full_elems * sizeof(uint16_t);
    const size_t res_bytes  = (size_t) DSV41_HC_STREAMS * full_bytes;
    const size_t pre_bytes  = (size_t) rows * DSV41_HC_STREAMS * sizeof(float);
    const size_t comb_bytes = (size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t i32_bytes  = (size_t) rows * sizeof(int32_t);
    const size_t rot_bytes  = (size_t) rows * 64u * sizeof(float);
    const bool   is_shared  = (slot_id == DSV41_SHARED_BANK);
    const int    plan_bank  = is_shared ? DSV41_SHARED_BANK : std::clamp(slot_id, 0, std::max(0, max_kv_slots_ - 1));
    ensure_buffers_for_bank(plan_bank, std::max(rows, max_loaded_bucket_rows(0)));
    if (kv_pools_.empty() || kv_pools_[0].empty() || !kv_pools_[0][0].allocated) {
        if (!init_persistent_kv_pool(4096, 32, max_kv_slots_)) return false;
    }
    const int eff_kv_slot = is_shared ? 0 : std::clamp(slot_id, 0, max_kv_slots_ - 1);

    for (int r = 0; r < cfg_.world; ++r) {
        ensure_ar_host_ptr(r, full_elems);
        auto & plan      = slot_bucket_plans_[(size_t) plan_bank][(size_t) r][(size_t) bucket_idx];
        plan.bucket_rows = rows;
        plan.layers.assign(DSV41_LAYERS, {});
        plan.tails.clear();
        auto &       b   = bufs_[(size_t) plan_bank][(size_t) r];
        auto &       kp  = kv_pools_[(size_t) r][(size_t) eff_kv_slot];
        const auto * rw  = (r < (int) weights_.size() && weights_[(size_t) r].loaded) ? &weights_[(size_t) r] : nullptr;

        for (int l = 0; l < DSV41_LAYERS; ++l) {
            auto & slot = plan.layers[l];
            const mc_kernel_handle * ka = resolve_bucket_attn(r, rows, l);
            if (!ka) ka = resolved_[r].attn_ver_dp4[l];
            const mc_kernel_handle * km = resolve_bucket_moe(r, rows);
            if (!km) km = find_kernel(r, dsv41_moe_role_for_rows(rows, false));
            if (!km) km = find_kernel(r, "moe_ver4");

            const dsv41_layer_spec lspec = dsv41_describe_layer(l);
            const auto &           mr    = b.meta_r[(size_t) std::clamp(lspec.ratio, 0, 2)];
            if (ka) {
                std::map<std::string, mc_io_tensor> in_a = {
                    { "residual",      { b.residual.ptr, res_bytes } },
                    { "incoming_pre",  { b.mhc_pre_a.ptr, pre_bytes } },
                    { "prev_branch",   { b.ar_recv.ptr, full_bytes } },
                    { "prev_post",     { b.mhc_post_a.ptr, pre_bytes } },
                    { "prev_comb",     { b.mhc_comb_a.ptr, comb_bytes } },
                    { "positions",     { mr.positions.ptr, i32_bytes } },
                    { "cos",           { mr.cos.ptr, rot_bytes } },
                    { "sin",           { mr.sin.ptr, rot_bytes } },
                    { "swa",           { kp.layers[l].swa.ptr, kp.layers[l].swa.bytes } },
                    { "swa_scale",     { kp.layers[l].swa_scale.ptr, kp.layers[l].swa_scale.bytes } },
                };
                if (kp.layers[l].main.ptr) {
                    in_a["main"]          = { kp.layers[l].main.ptr, kp.layers[l].main.bytes };
                    in_a["main_scale"]    = { kp.layers[l].main_scale.ptr, kp.layers[l].main_scale.bytes };
                    in_a["ccos"]          = { mr.ccos.ptr, rot_bytes };
                    in_a["csin"]          = { mr.csin.ptr, rot_bytes };
                    in_a["slots"]         = { mr.slots.ptr, mr.slots.bytes };
                    in_a["ends"]          = { mr.ends.ptr, i32_bytes };
                    in_a["valid_lengths"] = { mr.valid_lengths.ptr, i32_bytes };
                    in_a["selected"]      = { b.selected.ptr, (size_t) rows * 512u * sizeof(int32_t) };
                    in_a["blocks"]        = { b.blocks.ptr, (size_t) rows * 2048u * sizeof(int32_t) };
                    in_a["block_counts"]  = { mr.block_counts.ptr, i32_bytes };
                }
                if (kp.layers[l].carry.ptr) {
                    in_a["carry"] = { kp.layers[l].carry.ptr, kp.layers[l].carry.bytes };
                }
                if (kp.layers[l].index.ptr) {
                    in_a["index"]       = { kp.layers[l].index.ptr, kp.layers[l].index.bytes };
                    in_a["index_scale"] = { kp.layers[l].index_scale.ptr, kp.layers[l].index_scale.bytes };
                }
                if (rw) {
                    for (const auto & [wn, wb] : rw->attn[l]) {
                        if (wb.ptr) in_a[wn] = { wb.ptr, wb.bytes };
                    }
                    if (bucket_attn_tp4_[(size_t) bucket_idx] && shard_world() > 1) {
                        for (const auto & [wn, wb] : rw->attn_tp4[l]) {
                            if (wb.ptr) in_a[wn] = { wb.ptr, wb.bytes };
                        }
                    }
                }
                const bool direct_tap = enable_dspark && l >= 37 && l <= 39 &&
                                        b.dspark_taps.ptr != nullptr && 3u * res_bytes <= b.dspark_taps.bytes;
                void *     attn_res_p = direct_tap
                    ? static_cast<uint8_t *>(b.dspark_taps.ptr) + (size_t) (l - 37) * res_bytes
                    : b.residual_alt.ptr;
                std::map<std::string, mc_io_tensor> out_a = {
                    { "residual_out", { attn_res_p, res_bytes } },
                    { "next_pre",     { b.mhc_pre_b.ptr, pre_bytes } },
                    { "partial",      { b.attn_full.ptr, full_bytes } },
                    { "post",         { b.mhc_post_b.ptr, pre_bytes } },
                    { "comb",         { b.mhc_comb_b.ptr, comb_bytes } },
                    { "swa",          { kp.layers[l].swa.ptr, kp.layers[l].swa.bytes } },
                    { "swa_scale",    { kp.layers[l].swa_scale.ptr, kp.layers[l].swa_scale.bytes } },
                };
                if (kp.layers[l].main.ptr) {
                    out_a["main"]       = { kp.layers[l].main.ptr, kp.layers[l].main.bytes };
                    out_a["main_scale"] = { kp.layers[l].main_scale.ptr, kp.layers[l].main_scale.bytes };
                    out_a["selected"]   = { b.selected.ptr, (size_t) rows * 512u * sizeof(int32_t) };
                    out_a["blocks"]     = { b.blocks.ptr, (size_t) rows * 2048u * sizeof(int32_t) };
                }
                if (kp.layers[l].carry.ptr) {
                    out_a["carry"] = { kp.layers[l].carry.ptr, kp.layers[l].carry.bytes };
                }
                if (kp.layers[l].index.ptr) {
                    out_a["index"]       = { kp.layers[l].index.ptr, kp.layers[l].index.bytes };
                    out_a["index_scale"] = { kp.layers[l].index_scale.ptr, kp.layers[l].index_scale.bytes };
                }
                if (!dsv41_bind_named_io(*ka, in_a, out_a, slot.attn, /*group=*/0)) {
                    if (rt_.kind() == mc_backend_kind::AXCL) {
                        std::fprintf(stderr, "[dsv41] ERROR: build_bucket_exec_plan attn bind failed rank=%d layer=%d T=%d\n",
                                     r, l, rows);
                        std::fflush(stderr);
                        return false;
                    }
                    slot.attn.handle  = ka;
                    slot.attn.group   = 0;
                    slot.attn.inputs  = { { b.residual.ptr, res_bytes } };
                    slot.attn.outputs = { { b.attn_full.ptr, full_bytes } };
                }
            }
            if (km) {
                const bool direct_tap_m = enable_dspark && l >= 37 && l <= 39 &&
                                          b.dspark_taps.ptr != nullptr && 3u * res_bytes <= b.dspark_taps.bytes;
                void *     moe_res_p    = direct_tap_m
                    ? static_cast<uint8_t *>(b.dspark_taps.ptr) + (size_t) (l - 37) * res_bytes
                    : b.residual_alt.ptr;
                std::map<std::string, mc_io_tensor> in_m = {
                    { "residual",     { moe_res_p, res_bytes } },
                    { "incoming_pre", { b.mhc_pre_b.ptr, pre_bytes } },
                    { "prev_branch",  { b.attn_full.ptr, full_bytes } },
                    { "prev_post",    { b.mhc_post_b.ptr, pre_bytes } },
                    { "prev_comb",    { b.mhc_comb_b.ptr, comb_bytes } },
                    { "valid",        { b.valid_mask.ptr, (size_t) rows } },
                    { "tmp_x",        { b.tmp_x.ptr, full_bytes } },
                };
                if (rw) {
                    for (const auto & [wn, wb] : rw->moe[l]) {
                        if (wb.ptr) in_m[wn] = { wb.ptr, wb.bytes };
                    }
                }
                const std::map<std::string, mc_io_tensor> out_m = {
                    { "residual_out", { b.residual.ptr, res_bytes } },
                    { "next_pre",     { b.mhc_pre_a.ptr, pre_bytes } },
                    { "partial",      { b.ar_recv.ptr, full_bytes } },
                    { "post",         { b.mhc_post_a.ptr, pre_bytes } },
                    { "comb",         { b.mhc_comb_a.ptr, comb_bytes } },
                    { "tmp_x",        { b.tmp_x.ptr, full_bytes } },
                };
                if (!dsv41_bind_named_io(*km, in_m, out_m, slot.moe, /*group=*/0)) {
                    if (rt_.kind() == mc_backend_kind::AXCL) {
                        std::fprintf(stderr, "[dsv41] ERROR: build_bucket_exec_plan moe bind failed rank=%d layer=%d T=%d\n",
                                     r, l, rows);
                        std::fflush(stderr);
                        return false;
                    }
                    slot.moe.handle  = km;
                    slot.moe.group   = 0;
                    slot.moe.inputs  = { { b.attn_full.ptr, full_bytes }, { b.residual_alt.ptr, res_bytes } };
                    slot.moe.outputs = { { b.ar_recv.ptr, full_bytes } };
                }
            }
            if (bucket_attn_tp4_[(size_t) bucket_idx] && shard_world() > 1) {
                slot.attn_ar_send  = b.attn_full.ptr;
                slot.attn_ar_recv  = b.attn_full.ptr;
                slot.attn_ar_count = full_elems;
            }
            slot.ar_send  = b.ar_recv.ptr;
            slot.ar_recv  = b.ar_recv.ptr;
            slot.ar_count = full_elems;
            if (rt_.shmem_active() && shard_world() > 1 && ka && km) {
                const bool attn_fused = ka->neulink_fused;
                const bool moe_fused  = km->neulink_fused;
                const bool attn_needs = !attn_fused && (slot.attn_ar_count > 0);
                const bool moe_needs  = !moe_fused;
                if ((attn_fused || attn_needs) && (moe_fused || moe_needs)) {
                    const mc_kernel_handle * k_even = attn_needs ? resolve_neulink_add(r, rows, false) : nullptr;
                    const mc_kernel_handle * k_odd  = moe_needs  ? resolve_neulink_add(r, rows, true)  : nullptr;
                    if ((!attn_needs || k_even) && (!moe_needs || k_odd)) {
                        if (k_even && !bind_neulink_add_call(r, k_even, b.attn_full.ptr, full_bytes, slot.neulink_attn_ar)) {
                            return false;
                        }
                        if (k_odd && !bind_neulink_add_call(r, k_odd, b.ar_recv.ptr, full_bytes, slot.neulink_moe_ar)) {
                            return false;
                        }
                    } else if (attn_fused != moe_fused) {
                        return false;
                    }
                }
            }

            // Wave-2 DSpark taps capture post-attention 4-stream mHC residual (rows, 4, hidden) on layers 37..39.
            if (enable_dspark && l >= 37 && l <= 39 &&
                !(b.dspark_taps.ptr != nullptr && 3u * res_bytes <= b.dspark_taps.bytes)) {
                slot.tap_src   = b.residual_alt.ptr;
                slot.tap_dst   = static_cast<uint8_t *>(b.dspark_taps.ptr) + (size_t) (l - 37) * res_bytes;
                slot.tap_bytes = res_bytes;
            }
        }

        // Tail 0: Fused mHC LM-Head (on-chip per-core Top-1: local_argmax + local_max_val)
        const mc_kernel_handle * lm = resolve_bucket_lm_head(r, rows);
        if (!lm) lm = resolved_[r].lm_head_fused;
        if (lm) {
            std::map<std::string, mc_io_tensor> in_lm = {
                { "residual",     { b.residual.ptr, res_bytes } },
                { "incoming_pre", { b.mhc_pre_a.ptr, pre_bytes } },
                { "prev_branch",  { b.ar_recv.ptr, full_bytes } },
                { "prev_post",    { b.mhc_post_a.ptr, pre_bytes } },
                { "prev_comb",    { b.mhc_comb_a.ptr, comb_bytes } },
            };
            if (rw) {
                for (const auto & [wn, wb] : rw->lm_head) {
                    if (wb.ptr) in_lm[wn] = { wb.ptr, wb.bytes };
                }
            }
            const std::map<std::string, mc_io_tensor> out_lm = {
                { "local_argmax",  { b.lm_argmax.ptr, (size_t) rows * 4u * sizeof(int32_t) } },
                { "local_max_val", { b.lm_max_val.ptr, (size_t) rows * 4u * sizeof(float) } },
            };
            dsv41_kernel_call tc_lm;
            if (!dsv41_bind_named_io(*lm, in_lm, out_lm, tc_lm, 0)) {
                if (rt_.kind() == mc_backend_kind::AXCL) {
                    std::fprintf(stderr, "[dsv41] ERROR: build_bucket_exec_plan lm_head bind failed rank=%d T=%d\n", r, rows);
                    std::fflush(stderr);
                    return false;
                }
                tc_lm.handle  = lm;
                tc_lm.group   = 0;
                tc_lm.inputs  = { { b.residual.ptr, res_bytes } };
                tc_lm.outputs = {
                    { b.lm_max_val.ptr, (size_t) rows * 4u * sizeof(float) },
                    { b.lm_argmax.ptr,  (size_t) rows * 4u * sizeof(int32_t) },
                };
            }
            plan.tails.push_back(std::move(tc_lm));
        }

        // Tail 1: NPU DSpark main_proj (consuming layers 37..39 D2D mHC taps: tap0/tap1/tap2 -> out_main_x)
        if (enable_dspark) {
            const mc_kernel_handle * mp = resolve_bucket_dspark_main_proj(r, rows);
            if (!mp) mp = resolved_[r].dspark_seed;
            if (mp) {
                uint8_t * taps_base = static_cast<uint8_t *>(b.dspark_taps.ptr);
                std::map<std::string, mc_io_tensor> in_mp = {
                    { "tap0", { taps_base,                 res_bytes } },
                    { "tap1", { taps_base + res_bytes,     res_bytes } },
                    { "tap2", { taps_base + 2 * res_bytes, res_bytes } },
                };
                if (rw) {
                    for (const auto & [wn, wb] : rw->dspark_proj) {
                        if (wb.ptr) in_mp[wn] = { wb.ptr, wb.bytes };
                    }
                }
                const std::map<std::string, mc_io_tensor> out_mp = {
                    { "out_main_x", { b.dspark_seed.ptr, full_bytes } },
                };
                dsv41_kernel_call tc_mp;
                if (!dsv41_bind_named_io(*mp, in_mp, out_mp, tc_mp, 0)) {
                    if (rt_.kind() == mc_backend_kind::AXCL) {
                        std::fprintf(stderr, "[dsv41] ERROR: build_bucket_exec_plan dspark_main_proj bind failed rank=%d T=%d\n", r, rows);
                        std::fflush(stderr);
                        return false;
                    }
                    tc_mp.handle  = mp;
                    tc_mp.group   = 0;
                    tc_mp.inputs  = {
                        { taps_base,                 res_bytes },
                        { taps_base + res_bytes,     res_bytes },
                        { taps_base + 2 * res_bytes, res_bytes },
                    };
                    tc_mp.outputs = { { b.dspark_seed.ptr, full_bytes } };
                }
                plan.tails.push_back(std::move(tc_mp));
            }
        }
        plan.ready = true;
    }
    return true;
}

bool dsv41_rank_engine::run_bucket_40l_all_ranks(int                   bucket_idx,
                                                 comm_group &          comm,
                                                 multichip_scheduler & sched,
                                                 bool                  in_graph_comm,
                                                 bool                  run_tails) {
    return run_bucket_40l_all_ranks_slot(0, bucket_idx, comm, sched, in_graph_comm, run_tails);
}

bool dsv41_rank_engine::run_bucket_40l_all_ranks_slot(int                   slot_id,
                                                      int                   bucket_idx,
                                                      comm_group &          comm,
                                                      multichip_scheduler & sched,
                                                      bool                  in_graph_comm,
                                                      bool                  run_tails) {
    if (mp_active()) return mp_->run_bucket_40l_all_ranks_slot(slot_id, bucket_idx, in_graph_comm, run_tails);
    if (!ready_ || bucket_idx < 0 || bucket_idx >= DSV41_NUM_BUCKETS) {
        std::fprintf(stderr, "[dsv41] ERROR: run_bucket_40l invalid state ready=%d bucket_idx=%d\n",
                     ready_ ? 1 : 0, bucket_idx);
        std::fflush(stderr);
        return false;
    }
    const int eff_slot = std::clamp(slot_id, 0, std::max(0, max_kv_slots_ - 1));
    if (!slot_bucket_plans_[(size_t) eff_slot][0][(size_t) bucket_idx].ready) {
        if (!build_bucket_exec_plan(bucket_idx, /*enable_dspark=*/true, eff_slot)) {
            std::fprintf(stderr, "[dsv41] ERROR: run_bucket_40l build_bucket_exec_plan failed slot=%d bucket_idx=%d (T=%d)\n",
                         eff_slot, bucket_idx, DSV41_BUCKET_ROWS[bucket_idx]);
            std::fflush(stderr);
            return false;
        }
    }
    std::atomic<bool> all_ok{ true };
    sched.run_ranks([&](int rank) {
        rt_.bind_thread(rank);
        comm.reset_step_counters(rank);
        const auto & plan = slot_bucket_plans_[(size_t) eff_slot][(size_t) rank][(size_t) bucket_idx];
        uint16_t *   ar_h = ar_host_ptr(rank);

        for (size_t l = 0; l < plan.layers.size(); ++l) {
            const auto & slot = plan.layers[l];
            if (slot.has_pre && slot.pre.handle) {
                if (!rt_.execute_raw(*slot.pre.handle, slot.pre.group,
                                     slot.pre.inputs.data(), slot.pre.inputs.size(),
                                     slot.pre.outputs.data(), slot.pre.outputs.size(), cfg_.async_stream)) {
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            if (slot.attn.handle) {
                if (!rt_.execute_raw(*slot.attn.handle, slot.attn.group,
                                     slot.attn.inputs.data(), slot.attn.inputs.size(),
                                     slot.attn.outputs.data(), slot.attn.outputs.size(), cfg_.async_stream)) {
                    std::fprintf(stderr, "[dsv41] ERROR: attn execute_raw failed rank=%d layer=%zu T=%d\n",
                                 rank, l, plan.bucket_rows);
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            const bool attn_in_graph = in_graph_comm || (slot.attn.handle && slot.attn.handle->neulink_fused);
            if (!attn_in_graph && (comm.world() > 1 || shard_world() > 1) && slot.attn_ar_count > 0 && slot.attn_ar_send && slot.attn_ar_recv) {
                if (slot.neulink_attn_ar.handle) {
                    if (!rt_.execute_raw(*slot.neulink_attn_ar.handle, slot.neulink_attn_ar.group,
                                         slot.neulink_attn_ar.inputs.data(), slot.neulink_attn_ar.inputs.size(),
                                         slot.neulink_attn_ar.outputs.data(), slot.neulink_attn_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else if (rt_.kind() == mc_backend_kind::AXCL &&
                           rt_.ccl_allreduce_bf16(rank, slot.attn_ar_send, slot.attn_ar_recv, slot.attn_ar_count, /*on_comm_stream=*/false)) {
                } else {
                    const size_t nbytes = slot.attn_ar_count * sizeof(uint16_t);
                    rt_.sync(rank);
                    rt_.memcpy_d2h(rank, ar_h, slot.attn_ar_send, nbytes, false);
                    comm.all_reduce_sum_bf16(rank, ar_h, slot.attn_ar_count);
                    rt_.memcpy_h2d(rank, slot.attn_ar_recv, ar_h, nbytes, false);
                }
            }
            if (run_tails && slot.tap_bytes > 0 && slot.tap_src && slot.tap_dst) {
                if (cfg_.async_stream) rt_.sync(rank);
                if (!rt_.memcpy_d2d(rank, slot.tap_dst, slot.tap_src, slot.tap_bytes, false)) {
                    std::fprintf(stderr, "[dsv41] ERROR: dspark tap memcpy_d2d failed rank=%d layer=%zu bytes=%zu\n",
                                 rank, l, slot.tap_bytes);
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            if (slot.moe.handle) {
                if (!rt_.execute_raw(*slot.moe.handle, slot.moe.group,
                                     slot.moe.inputs.data(), slot.moe.inputs.size(),
                                     slot.moe.outputs.data(), slot.moe.outputs.size(), cfg_.async_stream)) {
                    std::fprintf(stderr, "[dsv41] ERROR: moe execute_raw failed rank=%d layer=%zu T=%d\n",
                                 rank, l, plan.bucket_rows);
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            const bool moe_in_graph = in_graph_comm || (slot.moe.handle && slot.moe.handle->neulink_fused);
            if (!moe_in_graph && (comm.world() > 1 || shard_world() > 1) && slot.ar_count > 0 && slot.ar_send && slot.ar_recv) {
                if (slot.neulink_moe_ar.handle) {
                    if (!rt_.execute_raw(*slot.neulink_moe_ar.handle, slot.neulink_moe_ar.group,
                                         slot.neulink_moe_ar.inputs.data(), slot.neulink_moe_ar.inputs.size(),
                                         slot.neulink_moe_ar.outputs.data(), slot.neulink_moe_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else if (rt_.kind() == mc_backend_kind::AXCL &&
                           rt_.ccl_allreduce_bf16(rank, slot.ar_send, slot.ar_recv, slot.ar_count, /*on_comm_stream=*/false)) {
                    // Handled on device via in-place C2C AXCCL (or auto SHM fallback).
                } else {
                    const size_t nbytes = slot.ar_count * sizeof(uint16_t);
                    rt_.sync(rank);
                    rt_.memcpy_d2h(rank, ar_h, slot.ar_send, nbytes, false);
                    comm.all_reduce_sum_bf16(rank, ar_h, slot.ar_count);
                    rt_.memcpy_h2d(rank, slot.ar_recv, ar_h, nbytes, false);
                }
            }
        }
        if (run_tails) {
            for (const auto & tk : plan.tails) {
                if (tk.handle) {
                    if (!rt_.execute_raw(*tk.handle, tk.group,
                                         tk.inputs.data(), tk.inputs.size(),
                                         tk.outputs.data(), tk.outputs.size(), cfg_.async_stream)) {
                        std::fprintf(stderr, "[dsv41] ERROR: tail execute_raw failed rank=%d role='%s' T=%d\n",
                                     rank, tk.handle->role.c_str(), plan.bucket_rows);
                        std::fflush(stderr);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
        rt_.sync(rank);
    });
    return all_ok.load(std::memory_order_acquire);
}

bool dsv41_rank_engine::run_multiseq_packed_40l_all_ranks(const dsv41_multiseq_pack_plan & pack,
                                                          comm_group &                     comm,
                                                          multichip_scheduler &            sched,
                                                          bool                             in_graph_comm) {
    if (!ready_ || !pack.ok || pack.microbatches.empty()) {
        return false;
    }

    // Single microbatch: all concurrent sequences (e.g. C=1/2/4) share ONE 40-layer weight read.
    if (pack.microbatches.size() == 1) {
        const bool run_tails = pack.microbatches[0].run_tails || !dsv41_prefill_skip_tail_enabled();
        return run_bucket_40l_all_ranks(pack.microbatches[0].bucket_idx, comm, sched, in_graph_comm, run_tails);
    }

    // PP2 2-microbatch ping-pong overlap (C=8 or total_rows > 32) on comp_stream + comm_stream:
    // overlaps MB0's C2C AllReduce with MB1's Attention+MoE compute layer-by-layer.
    if (pack.use_pp2 && pack.microbatches.size() == 2) {
        const int  b0        = pack.microbatches[0].bucket_idx;
        const int  b1        = pack.microbatches[1].bucket_idx;
        const bool skip_tail = dsv41_prefill_skip_tail_enabled();
        const bool run_t0    = pack.microbatches[0].run_tails || !skip_tail;
        const bool run_t1    = pack.microbatches[1].run_tails || !skip_tail;
        if (!slot_bucket_plans_[0][0][(size_t) b0].ready && !build_bucket_exec_plan(b0, /*enable_dspark=*/true)) return false;
        if (!slot_bucket_plans_[0][0][(size_t) b1].ready && !build_bucket_exec_plan(b1, /*enable_dspark=*/true)) return false;

        std::atomic<bool> all_ok{ true };
        sched.run_ranks([&](int rank) {
            rt_.bind_thread(rank);
            comm.reset_step_counters(rank);
            const auto & p0   = slot_bucket_plans_[0][(size_t) rank][(size_t) b0];
            const auto & p1   = slot_bucket_plans_[0][(size_t) rank][(size_t) b1];
            uint16_t *   ar_h = ar_host_ptr(rank);

            auto run_layer_compute = [&](const dsv41_layer_slot & sl, bool do_tap) -> bool {
                if (sl.attn.handle &&
                    !rt_.execute_raw(*sl.attn.handle, sl.attn.group,
                                     sl.attn.inputs.data(), sl.attn.inputs.size(),
                                     sl.attn.outputs.data(), sl.attn.outputs.size(), cfg_.async_stream)) {
                    return false;
                }
                if (do_tap && sl.tap_bytes > 0 && sl.tap_src && sl.tap_dst &&
                    !rt_.memcpy_d2d(rank, sl.tap_dst, sl.tap_src, sl.tap_bytes, cfg_.async_stream)) {
                    return false;
                }
                if (sl.moe.handle &&
                    !rt_.execute_raw(*sl.moe.handle, sl.moe.group,
                                     sl.moe.inputs.data(), sl.moe.inputs.size(),
                                     sl.moe.outputs.data(), sl.moe.outputs.size(), cfg_.async_stream)) {
                    return false;
                }
                return true;
            };

            auto run_layer_ar = [&](const dsv41_layer_slot & sl, bool on_comm_stream) -> bool {
                if (in_graph_comm || comm.world() <= 1 || sl.ar_count == 0 || !sl.ar_send || !sl.ar_recv) {
                    return true;
                }
                if (rt_.kind() == mc_backend_kind::AXCL) {
                    if (on_comm_stream) {
                        rt_.record_compute_event(rank);
                        rt_.wait_compute_on_comm(rank);
                    }
                    if (rt_.ccl_allreduce_bf16(rank, sl.ar_send, sl.ar_recv, sl.ar_count, on_comm_stream)) {
                        if (on_comm_stream) {
                            rt_.record_comm_event(rank);
                            rt_.wait_comm_on_compute(rank);
                        }
                        return true;
                    }
                }
                const size_t nbytes = sl.ar_count * sizeof(uint16_t);
                rt_.sync(rank);
                rt_.memcpy_d2h(rank, ar_h, sl.ar_send, nbytes, false);
                comm.all_reduce_sum_bf16(rank, ar_h, sl.ar_count);
                rt_.memcpy_h2d(rank, sl.ar_recv, ar_h, nbytes, false);
                return true;
            };

            for (size_t l = 0; l < DSV41_LAYERS; ++l) {
                if (!run_layer_compute(p0.layers[l], run_t0) || !run_layer_ar(p0.layers[l], true) ||
                    !run_layer_compute(p1.layers[l], run_t1) || !run_layer_ar(p1.layers[l], true)) {
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            if (run_t0) {
                for (const auto & tk : p0.tails) {
                    if (tk.handle && !rt_.execute_raw(*tk.handle, tk.group, tk.inputs.data(), tk.inputs.size(),
                                                      tk.outputs.data(), tk.outputs.size(), cfg_.async_stream)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            }
            if (run_t1) {
                for (const auto & tk : p1.tails) {
                    if (tk.handle && !rt_.execute_raw(*tk.handle, tk.group, tk.inputs.data(), tk.inputs.size(),
                                                      tk.outputs.data(), tk.outputs.size(), cfg_.async_stream)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            }
            rt_.sync_comm(rank);
            rt_.sync(rank);
        });
        return all_ok.load(std::memory_order_acquire);
    }

    // Sequential multi-chunk fallback for oversized prefill batches (skipping LM-Head on intermediate chunks).
    const bool skip_tail = dsv41_prefill_skip_tail_enabled();
    for (const auto & mb : pack.microbatches) {
        if (!run_bucket_40l_all_ranks(mb.bucket_idx, comm, sched, in_graph_comm, mb.run_tails || !skip_tail)) {
            return false;
        }
    }
    return true;
}

namespace {

bool st_parse_uint64_after(const std::string & s, size_t start, size_t limit, uint64_t & out, size_t & next_pos) {
    size_t p = start;
    while (p < limit && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r' || s[p] == ':' || s[p] == ',' || s[p] == '[')) {
        ++p;
    }
    if (p >= limit || s[p] < '0' || s[p] > '9') return false;
    uint64_t v = 0;
    while (p < limit && s[p] >= '0' && s[p] <= '9') {
        v = v * 10u + (uint64_t) (s[p] - '0');
        ++p;
    }
    out      = v;
    next_pos = p;
    return true;
}

}  // namespace

void dsv41_safetensors_index::clear() {
    tensors_.clear();
#if !defined(_WIN32)
    for (int fd : open_fds_) {
        if (fd >= 0) ::close(fd);
    }
#endif
    open_fds_.clear();
}

namespace {

bool pread_fd_exact(int fd, uint64_t offset, void * dst, size_t bytes) {
#if !defined(_WIN32)
    if (fd < 0 || !dst) return false;
    uint8_t * out  = static_cast<uint8_t *>(dst);
    size_t    done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, out + done, bytes - done, static_cast<off_t>(offset + done));
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
#else
    (void) fd;
    (void) offset;
    (void) dst;
    (void) bytes;
    return false;
#endif
}

}  // namespace

bool dsv41_safetensors_index::parse_safetensors_header(const std::string & file_path) {
    int cached_fd = -1;
#if !defined(_WIN32)
    cached_fd = ::open(file_path.c_str(), O_RDONLY);
    if (cached_fd >= 0) {
        open_fds_.push_back(cached_fd);
    }
#endif
    uint64_t hdr_len = 0;
    const bool ok_len = (cached_fd >= 0)
        ? pread_fd_exact(cached_fd, 0, &hdr_len, sizeof(hdr_len))
        : dsv41_pread_file_slice(file_path, 0, &hdr_len, sizeof(hdr_len));
    if (!ok_len) {
        return false;
    }
    // Guard against corrupt headers (> 64 MiB).
    if (hdr_len == 0 || hdr_len > (64ULL << 20)) {
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    const bool ok_hdr = (cached_fd >= 0)
        ? pread_fd_exact(cached_fd, sizeof(hdr_len), hdr.data(), (size_t) hdr_len)
        : dsv41_pread_file_slice(file_path, sizeof(hdr_len), hdr.data(), (size_t) hdr_len);
    if (!ok_hdr) {
        return false;
    }

    const uint64_t data_base = sizeof(hdr_len) + hdr_len;
    size_t         pos       = 0;
    while (pos < hdr.size()) {
        const size_t q0 = hdr.find('"', pos);
        if (q0 == std::string::npos) break;
        const size_t q1 = hdr.find('"', q0 + 1);
        if (q1 == std::string::npos) break;
        const std::string key = hdr.substr(q0 + 1, q1 - q0 - 1);

        const size_t colon = hdr.find(':', q1 + 1);
        if (colon == std::string::npos) break;
        size_t p = colon + 1;
        while (p < hdr.size() && (hdr[p] == ' ' || hdr[p] == '\t' || hdr[p] == '\n' || hdr[p] == '\r')) ++p;
        if (p >= hdr.size() || hdr[p] != '{') {
            pos = q1 + 1;
            continue;
        }
        int    depth     = 0;
        size_t obj_close = std::string::npos;
        for (size_t i = p; i < hdr.size(); ++i) {
            if (hdr[i] == '{') ++depth;
            else if (hdr[i] == '}') {
                if (--depth == 0) {
                    obj_close = i;
                    break;
                }
            }
        }
        if (obj_close == std::string::npos) break;

        if (key != "__metadata__") {
            const size_t doff = hdr.find("\"data_offsets\"", p);
            if (doff != std::string::npos && doff < obj_close) {
                const size_t lb = hdr.find('[', doff);
                if (lb != std::string::npos && lb < obj_close) {
                    uint64_t b0 = 0, b1 = 0;
                    size_t   np1 = 0, np2 = 0;
                    if (st_parse_uint64_after(hdr, lb + 1, obj_close, b0, np1) &&
                        st_parse_uint64_after(hdr, np1, obj_close, b1, np2) && b1 >= b0) {
                        dsv41_st_tensor_loc loc;
                        loc.file_path   = file_path;
                        loc.data_offset = data_base + b0;
                        loc.nbytes      = b1 - b0;
                        loc.fd          = cached_fd;
                        const size_t dt = hdr.find("\"dtype\"", p);
                        if (dt != std::string::npos && dt < obj_close) {
                            const size_t dq0 = hdr.find('"', hdr.find(':', dt) + 1);
                            const size_t dq1 = (dq0 != std::string::npos) ? hdr.find('"', dq0 + 1) : std::string::npos;
                            if (dq0 != std::string::npos && dq1 != std::string::npos && dq1 < obj_close) {
                                loc.dtype = hdr.substr(dq0 + 1, dq1 - dq0 - 1);
                            }
                        }
                        const size_t sh = hdr.find("\"shape\"", p);
                        if (sh != std::string::npos && sh < obj_close) {
                            const size_t slb = hdr.find('[', sh);
                            const size_t srb = (slb != std::string::npos) ? hdr.find(']', slb + 1) : std::string::npos;
                            if (slb != std::string::npos && srb != std::string::npos && srb < obj_close) {
                                size_t   sp  = slb + 1;
                                uint64_t dim = 0;
                                while (sp < srb && st_parse_uint64_after(hdr, sp, srb, dim, sp)) {
                                    loc.shape.push_back(static_cast<int64_t>(dim));
                                }
                            }
                        }
                        tensors_[key] = std::move(loc);
                    }
                }
            }
        }
        pos = obj_close + 1;
    }
    return !tensors_.empty();
}

bool dsv41_safetensors_index::load_single_file(const std::string & safetensors_path) {
    clear();
    return parse_safetensors_header(safetensors_path);
}

bool dsv41_safetensors_index::load_dir(const std::string & checkpoint_dir) {
    clear();
    const std::string idx_path = join_path(checkpoint_dir, "model.safetensors.index.json");
    std::ifstream     ifs(idx_path);
    if (!ifs.good()) {
        return load_single_file(join_path(checkpoint_dir, "model.safetensors"));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string text = oss.str();

    const size_t wm = text.find("\"weight_map\"");
    if (wm == std::string::npos) return false;
    const size_t lb = text.find('{', wm);
    if (lb == std::string::npos) return false;
    const size_t rb = text.find('}', lb + 1);
    if (rb == std::string::npos) return false;

    std::set<std::string> unique_shards;
    size_t pos = lb + 1;
    while (pos < rb) {
        const size_t k0 = text.find('"', pos);
        if (k0 == std::string::npos || k0 >= rb) break;
        const size_t k1 = text.find('"', k0 + 1);
        if (k1 == std::string::npos || k1 >= rb) break;
        const size_t col = text.find(':', k1 + 1);
        if (col == std::string::npos || col >= rb) break;
        const size_t v0 = text.find('"', col + 1);
        if (v0 == std::string::npos || v0 >= rb) break;
        const size_t v1 = text.find('"', v0 + 1);
        if (v1 == std::string::npos || v1 >= rb) break;
        unique_shards.insert(text.substr(v0 + 1, v1 - v0 - 1));
        pos = v1 + 1;
    }

    for (const auto & shard : unique_shards) {
        parse_safetensors_header(join_path(checkpoint_dir, shard));
    }
    return !tensors_.empty();
}

const dsv41_st_tensor_loc * dsv41_safetensors_index::find(const std::string & name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

bool dsv41_safetensors_index::pread_tensor(const std::string & name, void * dst, size_t bytes, uint64_t rel_offset) const {
    const auto * loc = find(name);
    if (!loc || !dst || rel_offset + bytes > loc->nbytes) {
        return false;
    }
    if (loc->fd >= 0) {
        return pread_fd_exact(loc->fd, loc->data_offset + rel_offset, dst, bytes);
    }
    return dsv41_pread_file_slice(loc->file_path, loc->data_offset + rel_offset, dst, bytes);
}

bool dsv41_safetensors_index::pread_embedding_rows_bf16(const std::string & embed_name,
                                                        const int32_t *     token_ids,
                                                        int                 n_tokens,
                                                        int                 hidden,
                                                        uint16_t *          out_bf16) const {
    if (!token_ids || !out_bf16 || n_tokens <= 0 || hidden <= 0) {
        return false;
    }
    const auto * loc = find(embed_name);
    if (!loc) {
        return false;
    }
    const size_t row_bytes = (size_t) hidden * sizeof(uint16_t);
    for (int i = 0; i < n_tokens; ++i) {
        if (token_ids[i] < 0) return false;
        const uint64_t off = (uint64_t) token_ids[i] * (uint64_t) row_bytes;
        if (off + row_bytes > loc->nbytes) return false;
        void * dst = out_bf16 + (size_t) i * (size_t) hidden;
        const bool ok = (loc->fd >= 0)
            ? pread_fd_exact(loc->fd, loc->data_offset + off, dst, row_bytes)
            : dsv41_pread_file_slice(loc->file_path, loc->data_offset + off, dst, row_bytes);
        if (!ok) return false;
    }
    return true;
}


// ============================================================================
// P0: Zero-Corruption Multi-Concurrency (Layer-by-Layer Isolated-Attn + Batched-MoE)
// ============================================================================

bool dsv41_rank_engine::build_iso_lane_attn_plan(int slot_id, int bucket_idx, int lane) {
    if (!ready_ || bucket_idx < 0 || bucket_idx >= DSV41_NUM_BUCKETS || lane < 0 || lane >= 4) {
        return false;
    }
    const int sl       = std::clamp(slot_id, 0, std::max(0, max_kv_slots_ - 1));
    const int rows     = DSV41_BUCKET_ROWS[bucket_idx];
    const int row_off  = lane * 8;
    const size_t h     = (size_t) cfg_.hidden;
    const size_t full_bytes     = (size_t) rows * h * sizeof(uint16_t);
    const size_t res_bytes      = (size_t) DSV41_HC_STREAMS * full_bytes;
    const size_t pre_bytes      = (size_t) rows * DSV41_HC_STREAMS * sizeof(float);
    const size_t comb_bytes     = (size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t i32_bytes      = (size_t) rows * sizeof(int32_t);
    const size_t rot_bytes      = (size_t) rows * 64u * sizeof(float);
    const size_t off_res_bytes  = (size_t) row_off * DSV41_HC_STREAMS * h * sizeof(uint16_t);
    const size_t off_full_bytes = (size_t) row_off * h * sizeof(uint16_t);
    const size_t off_pre_bytes  = (size_t) row_off * DSV41_HC_STREAMS * sizeof(float);
    const size_t off_comb_bytes = (size_t) row_off * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);

    ensure_buffers_for_bank(sl, std::max(rows, max_loaded_bucket_rows(0)));
    ensure_buffers_for_bank(DSV41_SHARED_BANK, std::max(row_off + rows, max_loaded_bucket_rows(0)));
    if (kv_pools_.empty() || kv_pools_[0].empty() || !kv_pools_[0][0].allocated) {
        if (!init_persistent_kv_pool(4096, 32, max_kv_slots_)) return false;
    }

    for (int r = 0; r < cfg_.world; ++r) {
        auto &       lp = iso_lane_attn_plans_[(size_t) sl][(size_t) lane][(size_t) r][(size_t) bucket_idx];
        auto &       lb = bufs_[(size_t) sl][(size_t) r];
        auto &       sb = bufs_[(size_t) DSV41_SHARED_BANK][(size_t) r];
        auto &       kp = kv_pools_[(size_t) r][(size_t) sl];
        const auto * rw = (r < (int) weights_.size() && weights_[(size_t) r].loaded) ? &weights_[(size_t) r] : nullptr;

        auto ptr_off = [](void * base, size_t off) -> void * {
            return static_cast<uint8_t *>(base) + off;
        };

        for (int l = 0; l < DSV41_LAYERS; ++l) {
            const mc_kernel_handle * ka = resolve_bucket_attn(r, rows, l);
            if (!ka) ka = resolved_[r].attn_ver_dp4[l];
            lp.attn[(size_t) l] = {};
            if (!ka) continue;
            const dsv41_layer_spec lspec = dsv41_describe_layer(l);
            const auto &           mr    = lb.meta_r[(size_t) std::clamp(lspec.ratio, 0, 2)];
            std::map<std::string, mc_io_tensor> in_a = {
                { "residual",      { ptr_off(sb.residual.ptr,   off_res_bytes),  res_bytes } },
                { "incoming_pre",  { ptr_off(sb.mhc_pre_a.ptr,  off_pre_bytes),  pre_bytes } },
                { "prev_branch",   { ptr_off(sb.ar_recv.ptr,    off_full_bytes), full_bytes } },
                { "prev_post",     { ptr_off(sb.mhc_post_a.ptr, off_pre_bytes),  pre_bytes } },
                { "prev_comb",     { ptr_off(sb.mhc_comb_a.ptr, off_comb_bytes), comb_bytes } },
                { "positions",     { mr.positions.ptr, i32_bytes } },
                { "cos",           { mr.cos.ptr, rot_bytes } },
                { "sin",           { mr.sin.ptr, rot_bytes } },
                { "swa",           { kp.layers[l].swa.ptr, kp.layers[l].swa.bytes } },
                { "swa_scale",     { kp.layers[l].swa_scale.ptr, kp.layers[l].swa_scale.bytes } },
            };
            if (kp.layers[l].main.ptr) {
                in_a["main"]          = { kp.layers[l].main.ptr, kp.layers[l].main.bytes };
                in_a["main_scale"]    = { kp.layers[l].main_scale.ptr, kp.layers[l].main_scale.bytes };
                in_a["ccos"]          = { mr.ccos.ptr, rot_bytes };
                in_a["csin"]          = { mr.csin.ptr, rot_bytes };
                in_a["slots"]         = { mr.slots.ptr, mr.slots.bytes };
                in_a["ends"]          = { mr.ends.ptr, i32_bytes };
                in_a["valid_lengths"] = { mr.valid_lengths.ptr, i32_bytes };
                in_a["selected"]      = { lb.selected.ptr, (size_t) rows * 512u * sizeof(int32_t) };
                in_a["blocks"]        = { lb.blocks.ptr, (size_t) rows * 2048u * sizeof(int32_t) };
                in_a["block_counts"]  = { mr.block_counts.ptr, i32_bytes };
            }
            if (kp.layers[l].carry.ptr) {
                in_a["carry"] = { kp.layers[l].carry.ptr, kp.layers[l].carry.bytes };
            }
            if (kp.layers[l].index.ptr) {
                in_a["index"]       = { kp.layers[l].index.ptr, kp.layers[l].index.bytes };
                in_a["index_scale"] = { kp.layers[l].index_scale.ptr, kp.layers[l].index_scale.bytes };
            }
            if (rw) {
                for (const auto & [wn, wb] : rw->attn[l]) {
                    if (wb.ptr) in_a[wn] = { wb.ptr, wb.bytes };
                }
            }
            std::map<std::string, mc_io_tensor> out_a = {
                { "residual_out", { ptr_off(sb.residual_alt.ptr, off_res_bytes),  res_bytes } },
                { "next_pre",     { ptr_off(sb.mhc_pre_b.ptr,    off_pre_bytes),  pre_bytes } },
                { "partial",      { ptr_off(sb.attn_full.ptr,    off_full_bytes), full_bytes } },
                { "post",         { ptr_off(sb.mhc_post_b.ptr,   off_pre_bytes),  pre_bytes } },
                { "comb",         { ptr_off(sb.mhc_comb_b.ptr,   off_comb_bytes), comb_bytes } },
                { "swa",          { kp.layers[l].swa.ptr, kp.layers[l].swa.bytes } },
                { "swa_scale",    { kp.layers[l].swa_scale.ptr, kp.layers[l].swa_scale.bytes } },
            };
            if (kp.layers[l].main.ptr) {
                out_a["main"]       = { kp.layers[l].main.ptr, kp.layers[l].main.bytes };
                out_a["main_scale"] = { kp.layers[l].main_scale.ptr, kp.layers[l].main_scale.bytes };
                out_a["selected"]   = { lb.selected.ptr, (size_t) rows * 512u * sizeof(int32_t) };
                out_a["blocks"]     = { lb.blocks.ptr, (size_t) rows * 2048u * sizeof(int32_t) };
            }
            if (kp.layers[l].carry.ptr) {
                out_a["carry"] = { kp.layers[l].carry.ptr, kp.layers[l].carry.bytes };
            }
            if (kp.layers[l].index.ptr) {
                out_a["index"]       = { kp.layers[l].index.ptr, kp.layers[l].index.bytes };
                out_a["index_scale"] = { kp.layers[l].index_scale.ptr, kp.layers[l].index_scale.bytes };
            }
            if (!dsv41_bind_named_io(*ka, in_a, out_a, lp.attn[(size_t) l], /*group=*/0)) {
                if (rt_.kind() == mc_backend_kind::AXCL) {
                    return false;
                }
                lp.attn[(size_t) l].handle  = ka;
                lp.attn[(size_t) l].group   = 0;
                lp.attn[(size_t) l].inputs  = { { ptr_off(sb.residual.ptr, off_res_bytes), res_bytes } };
                lp.attn[(size_t) l].outputs = { { ptr_off(sb.attn_full.ptr, off_full_bytes), full_bytes } };
            }
        }
        lp.ready = true;
    }
    return true;
}

bool dsv41_rank_engine::run_isolated_attn_batched_moe_40l(const std::vector<dsv41_iso_seq_item> & items,
                                                          int                                     moe_bucket_idx,
                                                          comm_group &                            comm,
                                                          multichip_scheduler &                   sched,
                                                          bool                                    in_graph_comm,
                                                          bool                                    run_tails) {
    if (!ready_ || items.empty() || moe_bucket_idx < 0 || moe_bucket_idx >= DSV41_NUM_BUCKETS) {
        return false;
    }
    const int moe_rows = DSV41_BUCKET_ROWS[moe_bucket_idx];
    if (!slot_bucket_plans_[(size_t) DSV41_SHARED_BANK][0][(size_t) moe_bucket_idx].ready) {
        if (!build_bucket_exec_plan(moe_bucket_idx, /*enable_dspark=*/true, DSV41_SHARED_BANK)) return false;
    }

    bool use_zerocopy = dsv41_iso_zerocopy_enabled();
    for (const auto & it : items) {
        if (it.attn_bucket_idx < 0 || it.attn_bucket_idx >= DSV41_NUM_BUCKETS || it.active_rows <= 0) {
            return false;
        }
        if ((it.dst_row_off % 8) != 0 || (it.dst_row_off / 8) >= 4 || (it.dst_row_off + DSV41_BUCKET_ROWS[it.attn_bucket_idx]) > moe_rows) {
            use_zerocopy = false;
        }
    }
    if (use_zerocopy) {
        for (const auto & it : items) {
            const int sl   = std::clamp(it.slot_id, 0, std::max(0, max_kv_slots_ - 1));
            const int lane = it.dst_row_off / 8;
            if (!iso_lane_attn_plans_[(size_t) sl][(size_t) lane][0][(size_t) it.attn_bucket_idx].ready) {
                if (!build_iso_lane_attn_plan(sl, it.attn_bucket_idx, lane)) {
                    use_zerocopy = false;
                    break;
                }
            }
        }
    }
    if (!use_zerocopy) {
        for (const auto & it : items) {
            const int sl = std::clamp(it.slot_id, 0, std::max(0, max_kv_slots_ - 1));
            if (!slot_bucket_plans_[(size_t) sl][0][(size_t) it.attn_bucket_idx].ready) {
                if (!build_bucket_exec_plan(it.attn_bucket_idx, /*enable_dspark=*/false, sl)) return false;
            }
        }
    }

    // Upload valid_mask for shared batched MoE rows (in parallel across ranks)
    std::vector<uint8_t> vmask((size_t) moe_rows, 0u);
    for (const auto & it : items) {
        for (int k = 0; k < it.active_rows && (it.dst_row_off + k) < moe_rows; ++k) {
            vmask[(size_t) (it.dst_row_off + k)] = 1u;
        }
    }

    const size_t row_res_bytes  = (size_t) DSV41_HC_STREAMS * (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t row_full_bytes = (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t row_pre_bytes  = (size_t) DSV41_HC_STREAMS * sizeof(float);
    const size_t row_comb_bytes = (size_t) DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);

    std::atomic<bool> all_ok{ true };
    sched.run_ranks([&](int rank) {
        rt_.bind_thread(rank);
        comm.reset_step_counters(rank);
        const auto & moe_plan = slot_bucket_plans_[(size_t) DSV41_SHARED_BANK][(size_t) rank][(size_t) moe_bucket_idx];
        auto &       sb       = bufs_[(size_t) DSV41_SHARED_BANK][(size_t) rank];
        uint16_t *   ar_h     = ar_host_ptr(rank);

        if (!rt_.memcpy_h2d(rank, sb.valid_mask.ptr, vmask.data(), vmask.size(), cfg_.async_stream)) {
            all_ok.store(false, std::memory_order_relaxed);
            return;
        }

        if (use_zerocopy) {
            // Stage L00 initial embeddings + mHC identity ONCE into each lane of shared bank (0 D2Ds inside 40L loop!).
            for (const auto & it : items) {
                const int    sl  = std::clamp(it.slot_id, 0, std::max(0, max_kv_slots_ - 1));
                auto &       lb  = bufs_[(size_t) sl][(size_t) rank];
                const size_t nr  = (size_t) DSV41_BUCKET_ROWS[it.attn_bucket_idx];
                const size_t off = (size_t) it.dst_row_off;
                if (!rt_.memcpy_d2d(rank, static_cast<uint8_t *>(sb.residual.ptr)   + off * row_res_bytes,  lb.residual.ptr,   nr * row_res_bytes,  cfg_.async_stream) ||
                    !rt_.memcpy_d2d(rank, static_cast<uint8_t *>(sb.ar_recv.ptr)    + off * row_full_bytes, lb.ar_recv.ptr,    nr * row_full_bytes, cfg_.async_stream) ||
                    !rt_.memcpy_d2d(rank, static_cast<uint8_t *>(sb.mhc_pre_a.ptr)  + off * row_pre_bytes,  lb.mhc_pre_a.ptr,  nr * row_pre_bytes,  cfg_.async_stream) ||
                    !rt_.memcpy_d2d(rank, static_cast<uint8_t *>(sb.mhc_post_a.ptr) + off * row_pre_bytes,  lb.mhc_post_a.ptr, nr * row_pre_bytes,  cfg_.async_stream) ||
                    !rt_.memcpy_d2d(rank, static_cast<uint8_t *>(sb.mhc_comb_a.ptr) + off * row_comb_bytes, lb.mhc_comb_a.ptr, nr * row_comb_bytes, cfg_.async_stream)) {
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        }

        for (int l = 0; l < DSV41_LAYERS; ++l) {
            // 1. Isolated per-sequence Attention on each slot's own KV pool
            for (const auto & it : items) {
                const int sl = std::clamp(it.slot_id, 0, std::max(0, max_kv_slots_ - 1));
                if (use_zerocopy) {
                    const int    lane = it.dst_row_off / 8;
                    const auto & ac   = iso_lane_attn_plans_[(size_t) sl][(size_t) lane][(size_t) rank][(size_t) it.attn_bucket_idx].attn[(size_t) l];
                    if (ac.handle &&
                        !rt_.execute_raw(*ac.handle, ac.group,
                                         ac.inputs.data(), ac.inputs.size(),
                                         ac.outputs.data(), ac.outputs.size(), cfg_.async_stream)) {
                        std::fprintf(stderr, "[dsv41] ERROR: iso-attn-zc execute_raw failed rank=%d slot=%d lane=%d layer=%d\n", rank, sl, lane, l);
                        std::fflush(stderr);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else {
                    const auto & a_slot = slot_bucket_plans_[(size_t) sl][(size_t) rank][(size_t) it.attn_bucket_idx].layers[(size_t) l];
                    auto &       lb     = bufs_[(size_t) sl][(size_t) rank];
                    if (a_slot.attn.handle &&
                        !rt_.execute_raw(*a_slot.attn.handle, a_slot.attn.group,
                                         a_slot.attn.inputs.data(), a_slot.attn.inputs.size(),
                                         a_slot.attn.outputs.data(), a_slot.attn.outputs.size(), cfg_.async_stream)) {
                        std::fprintf(stderr, "[dsv41] ERROR: iso-attn execute_raw failed rank=%d slot=%d layer=%d\n", rank, sl, l);
                        std::fflush(stderr);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                    const size_t nr  = (size_t) it.active_rows;
                    const size_t off = (size_t) it.dst_row_off;
                    if (!rt_.memcpy_d2d(rank, static_cast<uint8_t *>(sb.residual_alt.ptr) + off * row_res_bytes,  lb.residual_alt.ptr, nr * row_res_bytes,  cfg_.async_stream) ||
                        !rt_.memcpy_d2d(rank, static_cast<uint8_t *>(sb.attn_full.ptr)    + off * row_full_bytes, lb.attn_full.ptr,    nr * row_full_bytes, cfg_.async_stream) ||
                        !rt_.memcpy_d2d(rank, static_cast<uint8_t *>(sb.mhc_pre_b.ptr)    + off * row_pre_bytes,  lb.mhc_pre_b.ptr,    nr * row_pre_bytes,  cfg_.async_stream) ||
                        !rt_.memcpy_d2d(rank, static_cast<uint8_t *>(sb.mhc_post_b.ptr)   + off * row_pre_bytes,  lb.mhc_post_b.ptr,   nr * row_pre_bytes,  cfg_.async_stream) ||
                        !rt_.memcpy_d2d(rank, static_cast<uint8_t *>(sb.mhc_comb_b.ptr)   + off * row_comb_bytes, lb.mhc_comb_b.ptr,   nr * row_comb_bytes, cfg_.async_stream)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            }

            // 2. Optional TP=4 Attention In-Place AR + Shared DSpark tap + ONE shared Batched MoE + ONE shared In-Place C2C AR!
            const auto & m_slot = moe_plan.layers[(size_t) l];
            if (!in_graph_comm && (comm.world() > 1 || shard_world() > 1) && m_slot.attn_ar_count > 0 && m_slot.attn_ar_send && m_slot.attn_ar_recv) {
                if (rt_.kind() == mc_backend_kind::AXCL &&
                    rt_.ccl_allreduce_bf16(rank, m_slot.attn_ar_send, m_slot.attn_ar_recv, m_slot.attn_ar_count, /*on_comm_stream=*/false)) {
                } else {
                    const size_t nbytes = m_slot.attn_ar_count * sizeof(uint16_t);
                    rt_.sync(rank);
                    rt_.memcpy_d2h(rank, ar_h, m_slot.attn_ar_send, nbytes, false);
                    comm.all_reduce_sum_bf16(rank, ar_h, m_slot.attn_ar_count);
                    rt_.memcpy_h2d(rank, m_slot.attn_ar_recv, ar_h, nbytes, false);
                }
            }
            if (run_tails && m_slot.tap_bytes > 0 && m_slot.tap_src && m_slot.tap_dst) {
                if (!rt_.memcpy_d2d(rank, m_slot.tap_dst, m_slot.tap_src, m_slot.tap_bytes, cfg_.async_stream)) {
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            if (m_slot.moe.handle &&
                !rt_.execute_raw(*m_slot.moe.handle, m_slot.moe.group,
                                 m_slot.moe.inputs.data(), m_slot.moe.inputs.size(),
                                 m_slot.moe.outputs.data(), m_slot.moe.outputs.size(), cfg_.async_stream)) {
                std::fprintf(stderr, "[dsv41] ERROR: batched-moe execute_raw failed rank=%d layer=%d T=%d\n", rank, l, moe_rows);
                std::fflush(stderr);
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            if (!in_graph_comm && (comm.world() > 1 || shard_world() > 1) && m_slot.ar_count > 0 && m_slot.ar_send && m_slot.ar_recv) {
                if (rt_.kind() == mc_backend_kind::AXCL &&
                    rt_.ccl_allreduce_bf16(rank, m_slot.ar_send, m_slot.ar_recv, m_slot.ar_count, /*on_comm_stream=*/false)) {
                } else {
                    const size_t nbytes = m_slot.ar_count * sizeof(uint16_t);
                    rt_.sync(rank);
                    rt_.memcpy_d2h(rank, ar_h, m_slot.ar_send, nbytes, false);
                    comm.all_reduce_sum_bf16(rank, ar_h, m_slot.ar_count);
                    rt_.memcpy_h2d(rank, m_slot.ar_recv, ar_h, nbytes, false);
                }
            }

            // 3. Fallback-only D2D gather back to each slot (skipped in zero-copy mode!)
            if (!use_zerocopy && l + 1 < DSV41_LAYERS) {
                for (const auto & it : items) {
                    const int    sl  = std::clamp(it.slot_id, 0, std::max(0, max_kv_slots_ - 1));
                    auto &       lb  = bufs_[(size_t) sl][(size_t) rank];
                    const size_t nr  = (size_t) it.active_rows;
                    const size_t off = (size_t) it.dst_row_off;
                    if (!rt_.memcpy_d2d(rank, lb.residual.ptr,   static_cast<uint8_t *>(sb.residual.ptr)   + off * row_res_bytes,  nr * row_res_bytes,  cfg_.async_stream) ||
                        !rt_.memcpy_d2d(rank, lb.ar_recv.ptr,    static_cast<uint8_t *>(sb.ar_recv.ptr)    + off * row_full_bytes, nr * row_full_bytes, cfg_.async_stream) ||
                        !rt_.memcpy_d2d(rank, lb.mhc_pre_a.ptr,  static_cast<uint8_t *>(sb.mhc_pre_a.ptr)  + off * row_pre_bytes,  nr * row_pre_bytes,  cfg_.async_stream) ||
                        !rt_.memcpy_d2d(rank, lb.mhc_post_a.ptr, static_cast<uint8_t *>(sb.mhc_post_a.ptr) + off * row_pre_bytes,  nr * row_pre_bytes,  cfg_.async_stream) ||
                        !rt_.memcpy_d2d(rank, lb.mhc_comb_a.ptr, static_cast<uint8_t *>(sb.mhc_comb_a.ptr) + off * row_comb_bytes, nr * row_comb_bytes, cfg_.async_stream)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }

        // 4. Shared Batched Tails (ONE LM-Head + ONE dspark_main_proj across all active sequences!)
        if (run_tails) {
            for (const auto & tk : moe_plan.tails) {
                if (tk.handle &&
                    !rt_.execute_raw(*tk.handle, tk.group,
                                     tk.inputs.data(), tk.inputs.size(),
                                     tk.outputs.data(), tk.outputs.size(), cfg_.async_stream)) {
                    std::fprintf(stderr, "[dsv41] ERROR: batched-tail execute_raw failed rank=%d role='%s'\n",
                                 rank, tk.handle->role.c_str());
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        }
        rt_.sync(rank);
    });
    return all_ok.load(std::memory_order_acquire);
}

// ============================================================================
// P1: Native In-Process DSpark 3-Layer MTP + AVX2 Markov Speculative Drafter
// ============================================================================

namespace {

inline float dsv41_dot_f32_scalar(const float * a, const float * b, int n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int   i  = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static float dsv41_dot_f32_avx2(const float * a, const float * b, int n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int    i    = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc0);
    float s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
#endif

inline float dsv41_dot_f32(const float * a, const float * b, int n) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (has_avx2) return dsv41_dot_f32_avx2(a, b, n);
#endif
    return dsv41_dot_f32_scalar(a, b, n);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static void dsv41_dot4_f32_avx2(const float * x0, const float * x1, const float * x2, const float * x3,
                                const float * w, int n, float out[4]) {
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 w0 = _mm256_loadu_ps(w + i);
        const __m256 w1 = _mm256_loadu_ps(w + i + 8);
        a00 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + i), w0, a00);
        a01 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + i + 8), w1, a01);
        a10 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i), w0, a10);
        a11 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i + 8), w1, a11);
        a20 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + i), w0, a20);
        a21 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + i + 8), w1, a21);
        a30 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + i), w0, a30);
        a31 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + i + 8), w1, a31);
    }
    a00 = _mm256_add_ps(a00, a01);
    a10 = _mm256_add_ps(a10, a11);
    a20 = _mm256_add_ps(a20, a21);
    a30 = _mm256_add_ps(a30, a31);
    for (; i + 8 <= n; i += 8) {
        const __m256 w0 = _mm256_loadu_ps(w + i);
        a00 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + i), w0, a00);
        a10 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i), w0, a10);
        a20 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + i), w0, a20);
        a30 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + i), w0, a30);
    }
    alignas(32) float t0[8], t1[8], t2[8], t3[8];
    _mm256_store_ps(t0, a00);
    _mm256_store_ps(t1, a10);
    _mm256_store_ps(t2, a20);
    _mm256_store_ps(t3, a30);
    float s0 = (t0[0] + t0[1]) + (t0[2] + t0[3]) + (t0[4] + t0[5]) + (t0[6] + t0[7]);
    float s1 = (t1[0] + t1[1]) + (t1[2] + t1[3]) + (t1[4] + t1[5]) + (t1[6] + t1[7]);
    float s2 = (t2[0] + t2[1]) + (t2[2] + t2[3]) + (t2[4] + t2[5]) + (t2[6] + t2[7]);
    float s3 = (t3[0] + t3[1]) + (t3[2] + t3[3]) + (t3[4] + t3[5]) + (t3[6] + t3[7]);
    for (; i < n; ++i) {
        const float wi = w[i];
        s0 += x0[i] * wi;
        s1 += x1[i] * wi;
        s2 += x2[i] * wi;
        s3 += x3[i] * wi;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}
#endif

inline void dsv41_dot4_f32(const float * x0, const float * x1, const float * x2, const float * x3,
                           const float * w, int n, float out[4]) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (has_avx2) { dsv41_dot4_f32_avx2(x0, x1, x2, x3, w, n, out); return; }
#endif
    out[0] = dsv41_dot_f32_scalar(x0, w, n);
    out[1] = dsv41_dot_f32_scalar(x1, w, n);
    out[2] = dsv41_dot_f32_scalar(x2, w, n);
    out[3] = dsv41_dot_f32_scalar(x3, w, n);
}

}  // namespace

bool dsv41_rank_engine::build_mtp_exec_plan() {
    if (!ready_ || !mtp_aux_.loaded) return false;
    const bool use_fused_t5 = rt_.shmem_active() && shard_world() > 1 &&
                              rt_.shmem_attn_partial() != nullptr && rt_.shmem_moe_partial() != nullptr &&
                              resolve_dspark_mtp_layer_fused_t5(0) != nullptr &&
                              resolve_dspark_mtp_head_t5(0) != nullptr &&
                              (size_t) DSV41_DSPARK_BLOCK_SIZE * (size_t) cfg_.hidden * sizeof(uint16_t) <= rt_.shmem_partial_bytes();
    const int    rows       = use_fused_t5 ? DSV41_DSPARK_BLOCK_SIZE : DSV41_DSPARK_MTP_ROWS;
    const size_t h_bytes    = (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t res_bytes  = (size_t) rows * DSV41_HC_STREAMS * h_bytes;
    const size_t full_elems = (size_t) rows * (size_t) cfg_.hidden;
    const size_t full_bytes = full_elems * sizeof(uint16_t);
    const size_t pre_bytes  = (size_t) rows * DSV41_HC_STREAMS * sizeof(float);
    const size_t comb_bytes = (size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t rot_bytes  = (size_t) rows * 32u * sizeof(float);
    const size_t wkv_bytes  = (size_t) DSV41_DSPARK_WIN_SIZE * 512u * sizeof(uint16_t);
    const size_t wval_bytes = (size_t) DSV41_DSPARK_WIN_SIZE;
    const size_t log_bytes  = (size_t) rows * (size_t) mtp_aux_.vocab_shard * sizeof(uint16_t);

    auto map_fused_wname = [](const std::string & wn, const char * pfx) -> std::string {
        if (wn == "hc" || wn == "hc_scale" || wn == "base" || wn == "gain" || wn == "norm") {
            return std::string(pfx) + wn;
        }
        return wn;
    };

    for (int r = 0; r < cfg_.world; ++r) {
        const mc_kernel_handle * kf = use_fused_t5 ? resolve_dspark_mtp_layer_fused_t5(r) : nullptr;
        const mc_kernel_handle * ka = use_fused_t5 ? nullptr : resolve_dspark_mtp_attn(r);
        const mc_kernel_handle * km = use_fused_t5 ? nullptr : resolve_dspark_mtp_moe(r);
        const mc_kernel_handle * kh = use_fused_t5 ? resolve_dspark_mtp_head_t5(r) : resolve_dspark_mtp_head(r);
        if ((use_fused_t5 ? !kf : (!ka || !km)) || !kh || !weights_[(size_t) r].mtp_loaded) return false;

        auto & mb = mtp_bufs_[(size_t) r];
        const mc_kernel_handle * nl_even = (!use_fused_t5 && rt_.shmem_active()) ? resolve_neulink_add(r, rows, false) : nullptr;
        const mc_kernel_handle * nl_odd  = (!use_fused_t5 && rt_.shmem_active()) ? resolve_neulink_add(r, rows, true)  : nullptr;
        const bool               use_nl_mtp = !use_fused_t5 && rt_.shmem_active() && shard_world() > 1 && nl_even && nl_odd &&
                                              rt_.shmem_attn_partial() && rt_.shmem_moe_partial() &&
                                              full_bytes <= rt_.shmem_partial_bytes();
        if (!mb.allocated) {
            mb.residual     = rt_.alloc(r, res_bytes);
            mb.residual_alt = rt_.alloc(r, res_bytes);
            if (use_fused_t5 || (use_nl_mtp && mtp_attn_tp4_)) {
                mb.attn_full = { r, rt_.shmem_attn_partial(), rt_.shmem_partial_bytes() };
                mb.ar_recv   = { r, rt_.shmem_moe_partial(),  rt_.shmem_partial_bytes() };
            } else {
                mb.attn_full = rt_.alloc(r, full_bytes);
                mb.ar_recv   = rt_.alloc(r, full_bytes);
            }
            mb.moe_partial  = rt_.alloc(r, full_bytes);
            mb.mhc_pre_a    = rt_.alloc(r, pre_bytes);
            mb.mhc_pre_b    = rt_.alloc(r, pre_bytes);
            mb.mhc_post_a   = rt_.alloc(r, pre_bytes);
            mb.mhc_post_b   = rt_.alloc(r, pre_bytes);
            mb.mhc_comb_a   = rt_.alloc(r, comb_bytes);
            mb.mhc_comb_b   = rt_.alloc(r, comb_bytes);
            mb.valid_mask   = rt_.alloc(r, (size_t) rows);
            if (use_fused_t5) {
                mb.init_branch = rt_.alloc(r, full_bytes);
                mb.init_pre    = rt_.alloc(r, pre_bytes);
                mb.init_post   = rt_.alloc(r, pre_bytes);
                mb.init_comb   = rt_.alloc(r, comb_bytes);
                std::vector<uint16_t> z_br((size_t) rows * (size_t) cfg_.hidden, 0);
                std::vector<float>    z_post((size_t) rows * DSV41_HC_STREAMS, 0.0f);
                std::vector<float>    i_pre((size_t) rows * DSV41_HC_STREAMS, 0.0f);
                std::vector<float>    i_comb((size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
                std::vector<uint8_t>  v_ones((size_t) rows, 1u);
                for (int t = 0; t < rows; ++t) {
                    i_pre[(size_t) t * DSV41_HC_STREAMS] = 1.0f;
                    for (int d = 0; d < DSV41_HC_STREAMS; ++d) {
                        i_comb[((size_t) t * DSV41_HC_STREAMS + (size_t) d) * DSV41_HC_STREAMS + (size_t) d] = 1.0f;
                    }
                }
                if (rt_.kind() == mc_backend_kind::AXCL) {
                    rt_.memcpy_h2d(r, mb.init_branch.ptr, z_br.data(),   z_br.size() * sizeof(uint16_t), false);
                    rt_.memcpy_h2d(r, mb.init_pre.ptr,    i_pre.data(),  i_pre.size() * sizeof(float), false);
                    rt_.memcpy_h2d(r, mb.init_post.ptr,   z_post.data(), z_post.size() * sizeof(float), false);
                    rt_.memcpy_h2d(r, mb.init_comb.ptr,   i_comb.data(), i_comb.size() * sizeof(float), false);
                    rt_.memcpy_h2d(r, mb.valid_mask.ptr,  v_ones.data(), v_ones.size(), false);
                } else {
                    if (mb.init_branch.ptr) std::memcpy(mb.init_branch.ptr, z_br.data(),   z_br.size() * sizeof(uint16_t));
                    if (mb.init_pre.ptr)    std::memcpy(mb.init_pre.ptr,    i_pre.data(),  i_pre.size() * sizeof(float));
                    if (mb.init_post.ptr)   std::memcpy(mb.init_post.ptr,   z_post.data(), z_post.size() * sizeof(float));
                    if (mb.init_comb.ptr)   std::memcpy(mb.init_comb.ptr,   i_comb.data(), i_comb.size() * sizeof(float));
                    if (mb.valid_mask.ptr)  std::memcpy(mb.valid_mask.ptr,  v_ones.data(), v_ones.size());
                }
            }
            mb.cos          = rt_.alloc(r, rot_bytes);
            mb.sin          = rt_.alloc(r, rot_bytes);
            for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
                mb.window_kv[(size_t) st]    = rt_.alloc(r, wkv_bytes);
                mb.window_valid[(size_t) st] = rt_.alloc(r, wval_bytes);
            }
            const auto il_solo    = dsv41_mtp_input_slab_layout::make(rows, 1, cfg_.hidden);
            mb.input_slab         = rt_.alloc(r, il_solo.total_bytes);
            mb.pinned_input       = rt_.alloc_pinned_host(il_solo.total_bytes);
            mb.pinned_input_bytes = il_solo.total_bytes;
            mb.logits_out = rt_.alloc(r, log_bytes);
            mb.allocated  = (mb.logits_out.ptr != nullptr);
            if (!mb.allocated) return false;
            mtp_logits_host_[(size_t) r].resize((size_t) rows * (size_t) mtp_aux_.vocab_shard, 0);
        }

        const auto il_solo = dsv41_mtp_input_slab_layout::make(rows, 1, cfg_.hidden);
        const bool use_is  = (mb.input_slab.ptr != nullptr && mb.input_slab.bytes >= il_solo.total_bytes);
        void * p_res  = use_is ? slab_ptr_off(mb.input_slab.ptr, il_solo.residual) : mb.residual.ptr;
        void * p_cos  = use_is ? slab_ptr_off(mb.input_slab.ptr, il_solo.cos)      : mb.cos.ptr;
        void * p_sin  = use_is ? slab_ptr_off(mb.input_slab.ptr, il_solo.sin)      : mb.sin.ptr;
        void * p_vm   = (use_is && !use_fused_t5) ? slab_ptr_off(mb.input_slab.ptr, il_solo.valid_mask) : mb.valid_mask.ptr;

        auto & plan           = mtp_plans_[(size_t) r];
        plan                  = {};
        plan.mtp_rows         = rows;
        plan.uses_fused_layer = use_fused_t5;
        plan.stages.resize(DSV41_DSPARK_MTP_STAGES);
        const auto & rw = weights_[(size_t) r];

        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            void * p_wkv  = use_is ? slab_ptr_off(mb.input_slab.ptr, il_solo.window_kv[st])    : mb.window_kv[(size_t) st].ptr;
            void * p_wval = use_is ? slab_ptr_off(mb.input_slab.ptr, il_solo.window_valid[st]) : mb.window_valid[(size_t) st].ptr;
            if (use_fused_t5) {
                auto & sl = plan.stages[(size_t) st];
                void * in_br   = (st == 0) ? mb.init_branch.ptr : mb.ar_recv.ptr;
                void * in_pre  = (st == 0) ? mb.init_pre.ptr    : mb.mhc_pre_a.ptr;
                void * in_post = (st == 0) ? mb.init_post.ptr   : mb.mhc_post_a.ptr;
                void * in_comb = (st == 0) ? mb.init_comb.ptr   : mb.mhc_comb_a.ptr;
                std::map<std::string, mc_io_tensor> in_f = {
                    { "residual",     { p_res, res_bytes } },
                    { "incoming_pre", { in_pre, pre_bytes } },
                    { "prev_branch",  { in_br, full_bytes } },
                    { "prev_post",    { in_post, pre_bytes } },
                    { "prev_comb",    { in_comb, comb_bytes } },
                    { "mid_residual", { mb.residual_alt.ptr, res_bytes } },
                    { "mid_pre",      { mb.mhc_pre_b.ptr, pre_bytes } },
                    { "mid_post",     { mb.mhc_post_b.ptr, pre_bytes } },
                    { "mid_comb",     { mb.mhc_comb_b.ptr, comb_bytes } },
                    { "partial_attn", { mb.attn_full.ptr, full_bytes } },
                    { "cos",          { p_cos, rot_bytes } },
                    { "sin",          { p_sin, rot_bytes } },
                    { "window_kv",    { p_wkv, wkv_bytes } },
                    { "window_valid", { p_wval, wval_bytes } },
                    { "valid",        { p_vm, (size_t) rows } },
                };
                for (const auto & [wn, wb] : rw.mtp_attn[(size_t) st]) {
                    if (wb.ptr) in_f[map_fused_wname(wn, "a_")] = { wb.ptr, wb.bytes };
                }
                for (const auto & [wn, wb] : rw.mtp_moe[(size_t) st]) {
                    if (wb.ptr) in_f[map_fused_wname(wn, "m_")] = { wb.ptr, wb.bytes };
                }
                const std::map<std::string, mc_io_tensor> out_f = {
                    { "partial_moe",  { mb.ar_recv.ptr, full_bytes } },
                    { "next_pre",     { mb.mhc_pre_a.ptr, pre_bytes } },
                    { "post",         { mb.mhc_post_a.ptr, pre_bytes } },
                    { "comb",         { mb.mhc_comb_a.ptr, comb_bytes } },
                    { "residual_out", { p_res, res_bytes } },
                };
                if (!dsv41_bind_named_io(*kf, in_f, out_f, sl.fused_layer, 0)) {
                    std::fprintf(stderr, "[dsv41] ERROR: mtp_layer_fused_t5 bind failed rank=%d stage=%d\n", r, st);
                    std::fflush(stderr);
                    return false;
                }
                continue;
            }
            auto & sl = plan.stages[(size_t) st];
            void * prev_br_ptr = mb.ar_recv.ptr;
            void * moe_out_ptr = mb.ar_recv.ptr;
            if (use_nl_mtp && !mtp_attn_tp4_) {
                if (st == 1) prev_br_ptr = rt_.shmem_attn_partial();
                else if (st == 2) prev_br_ptr = rt_.shmem_moe_partial();
                if (st == 0) moe_out_ptr = rt_.shmem_attn_partial();
                else if (st == 1) moe_out_ptr = rt_.shmem_moe_partial();
            }
            std::map<std::string, mc_io_tensor> in_a = {
                { "residual",     { p_res, res_bytes } },
                { "incoming_pre", { mb.mhc_pre_a.ptr, pre_bytes } },
                { "prev_branch",  { prev_br_ptr, full_bytes } },
                { "prev_post",    { mb.mhc_post_a.ptr, pre_bytes } },
                { "prev_comb",    { mb.mhc_comb_a.ptr, comb_bytes } },
                { "cos",          { p_cos, rot_bytes } },
                { "sin",          { p_sin, rot_bytes } },
                { "window_kv",    { p_wkv, wkv_bytes } },
                { "window_valid", { p_wval, wval_bytes } },
            };
            for (const auto & [wn, wb] : rw.mtp_attn[(size_t) st]) {
                if (wb.ptr) in_a[wn] = { wb.ptr, wb.bytes };
            }
            const std::map<std::string, mc_io_tensor> out_a = {
                { "residual_out", { mb.residual_alt.ptr, res_bytes } },
                { "next_pre",     { mb.mhc_pre_b.ptr, pre_bytes } },
                { "partial",      { mb.attn_full.ptr, full_bytes } },
                { "post",         { mb.mhc_post_b.ptr, pre_bytes } },
                { "comb",         { mb.mhc_comb_b.ptr, comb_bytes } },
            };
            if (!dsv41_bind_named_io(*ka, in_a, out_a, sl.attn, 0)) {
                std::fprintf(stderr, "[dsv41] ERROR: mtp_attn bind failed rank=%d stage=%d\n", r, st);
                std::fflush(stderr);
                return false;
            }

            std::map<std::string, mc_io_tensor> in_m = {
                { "residual",     { mb.residual_alt.ptr, res_bytes } },
                { "incoming_pre", { mb.mhc_pre_b.ptr, pre_bytes } },
                { "prev_branch",  { mb.attn_full.ptr, full_bytes } },
                { "prev_post",    { mb.mhc_post_b.ptr, pre_bytes } },
                { "prev_comb",    { mb.mhc_comb_b.ptr, comb_bytes } },
                { "valid",        { p_vm, (size_t) rows } },
            };
            for (const auto & [wn, wb] : rw.mtp_moe[(size_t) st]) {
                if (wb.ptr) in_m[wn] = { wb.ptr, wb.bytes };
            }
            const std::map<std::string, mc_io_tensor> out_m = {
                { "residual_out", { p_res, res_bytes } },
                { "next_pre",     { mb.mhc_pre_a.ptr, pre_bytes } },
                { "partial",      { moe_out_ptr, full_bytes } },
                { "post",         { mb.mhc_post_a.ptr, pre_bytes } },
                { "comb",         { mb.mhc_comb_a.ptr, comb_bytes } },
            };
            if (!dsv41_bind_named_io(*km, in_m, out_m, sl.moe, 0)) {
                std::fprintf(stderr, "[dsv41] ERROR: mtp_moe bind failed rank=%d stage=%d\n", r, st);
                std::fflush(stderr);
                return false;
            }
            if (mtp_attn_tp4_ && shard_world() > 1) {
                sl.attn_ar_send  = mb.attn_full.ptr;
                sl.attn_ar_recv  = mb.attn_full.ptr;
                sl.attn_ar_count = full_elems;
            }
            sl.ar_send  = moe_out_ptr;
            sl.ar_recv  = moe_out_ptr;
            sl.ar_count = full_elems;
            if (use_nl_mtp) {
                if (mtp_attn_tp4_) {
                    if (!bind_neulink_add_call(r, nl_even, mb.attn_full.ptr, full_bytes, sl.neulink_attn_ar) ||
                        !bind_neulink_add_call(r, nl_odd,  moe_out_ptr,      full_bytes, sl.neulink_moe_ar)) {
                        return false;
                    }
                } else if (st == 0) {
                    if (!bind_neulink_add_call(r, nl_even, moe_out_ptr, full_bytes, sl.neulink_moe_ar)) return false;
                } else if (st == 1) {
                    if (!bind_neulink_add_call(r, nl_odd, moe_out_ptr, full_bytes, sl.neulink_moe_ar)) return false;
                }
            }
        }

        std::map<std::string, mc_io_tensor> in_h = {
            { "residual",     { p_res, res_bytes } },
            { "incoming_pre", { mb.mhc_pre_a.ptr, pre_bytes } },
            { "prev_branch",  { mb.ar_recv.ptr, full_bytes } },
            { "prev_post",    { mb.mhc_post_a.ptr, pre_bytes } },
            { "prev_comb",    { mb.mhc_comb_a.ptr, comb_bytes } },
            { "norm_weight",  { rw.mtp_norm.ptr, rw.mtp_norm.bytes } },
        };
        if (auto it = rw.lm_head.find("head_weight"); it != rw.lm_head.end() && it->second.ptr) {
            in_h["head_weight"] = { it->second.ptr, it->second.bytes };
        }
        if (auto it = rw.lm_head.find("head_scale"); it != rw.lm_head.end() && it->second.ptr) {
            in_h["head_scale"] = { it->second.ptr, it->second.bytes };
        }
        const std::map<std::string, mc_io_tensor> out_h = {
            { "out_logits", { mb.logits_out.ptr, log_bytes } },
        };
        if (!dsv41_bind_named_io(*kh, in_h, out_h, plan.head, 0)) {
            std::fprintf(stderr, "[dsv41] ERROR: mtp_head bind failed rank=%d\n", r);
            std::fflush(stderr);
            return false;
        }
        plan.ready = true;
    }
    return true;
}

bool dsv41_rank_engine::build_mtp_batched_plan_impl(int                                   max_seqs,
                                                    std::vector<dsv41_mtp_rank_buffers> & bufs_vec,
                                                    std::vector<dsv41_mtp_exec_plan> &    plans_vec,
                                                    std::vector<std::vector<uint16_t>> &  logits_host_vec) {
    if (!ready_ || !mtp_aux_.loaded || (max_seqs != DSV41_DSPARK_MTP_BATCH_SEQS && max_seqs != DSV41_DSPARK_MTP_BATCH8_SEQS)) {
        return false;
    }
    const bool is8 = (max_seqs == DSV41_DSPARK_MTP_BATCH8_SEQS);
    const mc_kernel_handle * kf0 = is8 ? resolve_dspark_mtp_batched8_layer_fused_t40(0)
                                       : resolve_dspark_mtp_batched_layer_fused_t20(0);
    const mc_kernel_handle * kh0 = is8 ? resolve_dspark_mtp_head_t40(0)
                                       : resolve_dspark_mtp_head_t20(0);
    const size_t fused_full_bytes = (size_t) (max_seqs * DSV41_DSPARK_BLOCK_SIZE) * (size_t) cfg_.hidden * sizeof(uint16_t);
    const bool use_fused_m5 = rt_.shmem_active() && shard_world() > 1 &&
                              rt_.shmem_attn_partial() != nullptr && rt_.shmem_moe_partial() != nullptr &&
                              kf0 != nullptr && kh0 != nullptr &&
                              fused_full_bytes <= rt_.shmem_partial_bytes();
    const int    rows_per_seq = use_fused_m5 ? DSV41_DSPARK_BLOCK_SIZE : DSV41_DSPARK_MTP_ROWS;
    const int    rows         = max_seqs * rows_per_seq;
    const size_t h_bytes      = (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t res_bytes    = (size_t) rows * DSV41_HC_STREAMS * h_bytes;
    const size_t full_elems   = (size_t) rows * (size_t) cfg_.hidden;
    const size_t full_bytes   = full_elems * sizeof(uint16_t);
    const size_t pre_bytes    = (size_t) rows * DSV41_HC_STREAMS * sizeof(float);
    const size_t comb_bytes   = (size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t rot_bytes    = (size_t) rows * 32u * sizeof(float);
    const size_t wkv_bytes    = (size_t) max_seqs * (size_t) DSV41_DSPARK_WIN_SIZE * 512u * sizeof(uint16_t);
    const size_t wval_bytes   = (size_t) max_seqs * (size_t) DSV41_DSPARK_WIN_SIZE;
    const size_t log_bytes    = (size_t) rows * (size_t) mtp_aux_.vocab_shard * sizeof(uint16_t);

    auto map_fused_wname = [](const std::string & wn, const char * pfx) -> std::string {
        if (wn == "hc" || wn == "hc_scale" || wn == "base" || wn == "gain" || wn == "norm") {
            return std::string(pfx) + wn;
        }
        return wn;
    };

    auto get_k = [&](int r, const mc_kernel_handle *& ka, const mc_kernel_handle *& km,
                     const mc_kernel_handle *& kf, const mc_kernel_handle *& kh) {
        if (use_fused_m5) {
            ka = nullptr;
            km = nullptr;
            kf = is8 ? resolve_dspark_mtp_batched8_layer_fused_t40(r)
                     : resolve_dspark_mtp_batched_layer_fused_t20(r);
            kh = is8 ? resolve_dspark_mtp_head_t40(r)
                     : resolve_dspark_mtp_head_t20(r);
        } else if (is8) {
            ka = resolve_dspark_mtp_attn_batched8(r);
            km = resolve_dspark_mtp_moe_t64(r);
            kf = nullptr;
            kh = resolve_dspark_mtp_head_t64(r);
        } else {
            ka = resolve_dspark_mtp_attn_batched(r);
            km = resolve_dspark_mtp_moe_t32(r);
            kf = nullptr;
            kh = resolve_dspark_mtp_head_t32(r);
        }
    };

    for (int r = 0; r < cfg_.world; ++r) {
        const mc_kernel_handle * ka = nullptr;
        const mc_kernel_handle * km = nullptr;
        const mc_kernel_handle * kf = nullptr;
        const mc_kernel_handle * kh = nullptr;
        get_k(r, ka, km, kf, kh);
        if (!kh || !weights_[(size_t) r].mtp_loaded) return false;
        if (use_fused_m5 ? !kf : (!ka || !km)) return false;
    }

    for (int r = 0; r < cfg_.world; ++r) {
        ensure_ar_host_ptr(r, full_elems);
        const mc_kernel_handle * ka = nullptr;
        const mc_kernel_handle * km = nullptr;
        const mc_kernel_handle * kf = nullptr;
        const mc_kernel_handle * kh = nullptr;
        get_k(r, ka, km, kf, kh);
        auto & mb = bufs_vec[(size_t) r];
        const mc_kernel_handle * nl_even = rt_.shmem_active() ? resolve_neulink_add(r, rows, false) : nullptr;
        const mc_kernel_handle * nl_odd  = rt_.shmem_active() ? resolve_neulink_add(r, rows, true)  : nullptr;
        const bool               use_nl_mtp = rt_.shmem_active() && shard_world() > 1 && nl_even && nl_odd &&
                                              rt_.shmem_attn_partial() && rt_.shmem_moe_partial() &&
                                              full_bytes <= rt_.shmem_partial_bytes();
        if (!mb.allocated) {
            mb.residual     = rt_.alloc(r, res_bytes);
            mb.residual_alt = rt_.alloc(r, res_bytes);
            if (use_fused_m5 || (use_nl_mtp && mtp_attn_tp4_)) {
                mb.attn_full = { r, rt_.shmem_attn_partial(), rt_.shmem_partial_bytes() };
                mb.ar_recv   = { r, rt_.shmem_moe_partial(),  rt_.shmem_partial_bytes() };
            } else {
                mb.attn_full = rt_.alloc(r, full_bytes);
                mb.ar_recv   = rt_.alloc(r, full_bytes);
            }
            mb.moe_partial  = rt_.alloc(r, full_bytes);
            mb.mhc_pre_a    = rt_.alloc(r, pre_bytes);
            mb.mhc_pre_b    = rt_.alloc(r, pre_bytes);
            mb.mhc_post_a   = rt_.alloc(r, pre_bytes);
            mb.mhc_post_b   = rt_.alloc(r, pre_bytes);
            mb.mhc_comb_a   = rt_.alloc(r, comb_bytes);
            mb.mhc_comb_b   = rt_.alloc(r, comb_bytes);
            mb.valid_mask   = rt_.alloc(r, (size_t) rows);
            mb.init_branch  = rt_.alloc(r, full_bytes);
            mb.init_pre     = rt_.alloc(r, pre_bytes);
            mb.init_post    = rt_.alloc(r, pre_bytes);
            mb.init_comb    = rt_.alloc(r, comb_bytes);
            {
                std::vector<uint16_t> z_br((size_t) rows * (size_t) cfg_.hidden, 0);
                std::vector<float>    z_post((size_t) rows * DSV41_HC_STREAMS, 0.0f);
                std::vector<float>    i_pre((size_t) rows * DSV41_HC_STREAMS, 0.0f);
                std::vector<float>    i_comb((size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
                for (int t = 0; t < rows; ++t) {
                    i_pre[(size_t) t * DSV41_HC_STREAMS] = 1.0f;
                    for (int d = 0; d < DSV41_HC_STREAMS; ++d) {
                        i_comb[((size_t) t * DSV41_HC_STREAMS + (size_t) d) * DSV41_HC_STREAMS + (size_t) d] = 1.0f;
                    }
                }
                if (rt_.kind() == mc_backend_kind::AXCL) {
                    rt_.memcpy_h2d(r, mb.init_branch.ptr, z_br.data(),   z_br.size() * sizeof(uint16_t), false);
                    rt_.memcpy_h2d(r, mb.init_pre.ptr,    i_pre.data(),  i_pre.size() * sizeof(float), false);
                    rt_.memcpy_h2d(r, mb.init_post.ptr,   z_post.data(), z_post.size() * sizeof(float), false);
                    rt_.memcpy_h2d(r, mb.init_comb.ptr,   i_comb.data(), i_comb.size() * sizeof(float), false);
                } else {
                    if (mb.init_branch.ptr) std::memcpy(mb.init_branch.ptr, z_br.data(),   z_br.size() * sizeof(uint16_t));
                    if (mb.init_pre.ptr)    std::memcpy(mb.init_pre.ptr,    i_pre.data(),  i_pre.size() * sizeof(float));
                    if (mb.init_post.ptr)   std::memcpy(mb.init_post.ptr,   z_post.data(), z_post.size() * sizeof(float));
                    if (mb.init_comb.ptr)   std::memcpy(mb.init_comb.ptr,   i_comb.data(), i_comb.size() * sizeof(float));
                }
            }
            mb.cos          = rt_.alloc(r, rot_bytes);
            mb.sin          = rt_.alloc(r, rot_bytes);
            for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
                mb.window_kv[(size_t) st]    = rt_.alloc(r, wkv_bytes);
                mb.window_valid[(size_t) st] = rt_.alloc(r, wval_bytes);
            }
            const auto il_bat     = dsv41_mtp_input_slab_layout::make(rows, max_seqs, cfg_.hidden);
            mb.input_slab         = rt_.alloc(r, il_bat.total_bytes);
            mb.pinned_input       = rt_.alloc_pinned_host(il_bat.total_bytes);
            mb.pinned_input_bytes = il_bat.total_bytes;
            mb.logits_out = rt_.alloc(r, log_bytes);
            mb.allocated  = (mb.logits_out.ptr != nullptr);
            if (!mb.allocated) return false;
            logits_host_vec[(size_t) r].resize((size_t) rows * (size_t) mtp_aux_.vocab_shard, 0);
        }

        const auto il_bat = dsv41_mtp_input_slab_layout::make(rows, max_seqs, cfg_.hidden);
        const bool use_is = (mb.input_slab.ptr != nullptr && mb.input_slab.bytes >= il_bat.total_bytes);
        void * p_res = use_is ? slab_ptr_off(mb.input_slab.ptr, il_bat.residual)   : mb.residual.ptr;
        void * p_vm  = use_is ? slab_ptr_off(mb.input_slab.ptr, il_bat.valid_mask) : mb.valid_mask.ptr;
        void * p_cos = use_is ? slab_ptr_off(mb.input_slab.ptr, il_bat.cos)        : mb.cos.ptr;
        void * p_sin = use_is ? slab_ptr_off(mb.input_slab.ptr, il_bat.sin)        : mb.sin.ptr;

        auto & plan           = plans_vec[(size_t) r];
        plan                  = {};
        plan.mtp_rows         = rows_per_seq;
        plan.uses_fused_layer = use_fused_m5;
        plan.stages.resize(DSV41_DSPARK_MTP_STAGES);
        const auto & rw = weights_[(size_t) r];

        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            auto & sl = plan.stages[(size_t) st];
            void * p_wkv  = use_is ? slab_ptr_off(mb.input_slab.ptr, il_bat.window_kv[st])    : mb.window_kv[(size_t) st].ptr;
            void * p_wval = use_is ? slab_ptr_off(mb.input_slab.ptr, il_bat.window_valid[st]) : mb.window_valid[(size_t) st].ptr;
            if (use_fused_m5) {
                void * in_br   = (st == 0) ? mb.init_branch.ptr : mb.ar_recv.ptr;
                void * in_pre  = (st == 0) ? mb.init_pre.ptr    : mb.mhc_pre_a.ptr;
                void * in_post = (st == 0) ? mb.init_post.ptr   : mb.mhc_post_a.ptr;
                void * in_comb = (st == 0) ? mb.init_comb.ptr   : mb.mhc_comb_a.ptr;
                std::map<std::string, mc_io_tensor> in_f = {
                    { "residual",     { p_res, res_bytes } },
                    { "incoming_pre", { in_pre, pre_bytes } },
                    { "prev_branch",  { in_br, full_bytes } },
                    { "prev_post",    { in_post, pre_bytes } },
                    { "prev_comb",    { in_comb, comb_bytes } },
                    { "mid_residual", { mb.residual_alt.ptr, res_bytes } },
                    { "mid_pre",      { mb.mhc_pre_b.ptr, pre_bytes } },
                    { "mid_post",     { mb.mhc_post_b.ptr, pre_bytes } },
                    { "mid_comb",     { mb.mhc_comb_b.ptr, comb_bytes } },
                    { "partial_attn", { mb.attn_full.ptr, full_bytes } },
                    { "cos",          { p_cos, rot_bytes } },
                    { "sin",          { p_sin, rot_bytes } },
                    { "window_kv",    { p_wkv, wkv_bytes } },
                    { "window_valid", { p_wval, wval_bytes } },
                    { "valid",        { p_vm, (size_t) rows } },
                };
                for (const auto & [wn, wb] : rw.mtp_attn[(size_t) st]) {
                    if (wb.ptr) in_f[map_fused_wname(wn, "a_")] = { wb.ptr, wb.bytes };
                }
                for (const auto & [wn, wb] : rw.mtp_moe[(size_t) st]) {
                    if (wb.ptr) in_f[map_fused_wname(wn, "m_")] = { wb.ptr, wb.bytes };
                }
                const std::map<std::string, mc_io_tensor> out_f = {
                    { "partial_moe",  { mb.ar_recv.ptr, full_bytes } },
                    { "next_pre",     { mb.mhc_pre_a.ptr, pre_bytes } },
                    { "post",         { mb.mhc_post_a.ptr, pre_bytes } },
                    { "comb",         { mb.mhc_comb_a.ptr, comb_bytes } },
                    { "residual_out", { p_res, res_bytes } },
                };
                if (!dsv41_bind_named_io(*kf, in_f, out_f, sl.fused_layer, 0)) {
                    std::fprintf(stderr, "[dsv41] ERROR: mtp_batched_layer_fused(B=%d,T=%d) bind failed rank=%d stage=%d\n",
                                 max_seqs, rows, r, st);
                    std::fflush(stderr);
                    return false;
                }
                continue;
            }
            void * prev_br_ptr = (st == 0 && mb.init_branch.ptr) ? mb.init_branch.ptr : mb.ar_recv.ptr;
            void * prev_pre_p  = (st == 0 && mb.init_pre.ptr)    ? mb.init_pre.ptr    : mb.mhc_pre_a.ptr;
            void * prev_post_p = (st == 0 && mb.init_post.ptr)   ? mb.init_post.ptr   : mb.mhc_post_a.ptr;
            void * prev_comb_p = (st == 0 && mb.init_comb.ptr)   ? mb.init_comb.ptr   : mb.mhc_comb_a.ptr;
            void * moe_out_ptr = mb.ar_recv.ptr;
            if (use_nl_mtp && !mtp_attn_tp4_) {
                if (st == 1) prev_br_ptr = rt_.shmem_attn_partial();
                else if (st == 2) prev_br_ptr = rt_.shmem_moe_partial();
                if (st == 0) moe_out_ptr = rt_.shmem_attn_partial();
                else if (st == 1) moe_out_ptr = rt_.shmem_moe_partial();
            }
            std::map<std::string, mc_io_tensor> in_a = {
                { "residual",     { p_res, res_bytes } },
                { "incoming_pre", { prev_pre_p, pre_bytes } },
                { "prev_branch",  { prev_br_ptr, full_bytes } },
                { "prev_post",    { prev_post_p, pre_bytes } },
                { "prev_comb",    { prev_comb_p, comb_bytes } },
                { "cos",          { p_cos, rot_bytes } },
                { "sin",          { p_sin, rot_bytes } },
                { "window_kv",    { p_wkv, wkv_bytes } },
                { "window_valid", { p_wval, wval_bytes } },
            };
            for (const auto & [wn, wb] : rw.mtp_attn[(size_t) st]) {
                if (wb.ptr) in_a[wn] = { wb.ptr, wb.bytes };
            }
            const std::map<std::string, mc_io_tensor> out_a = {
                { "residual_out", { mb.residual_alt.ptr, res_bytes } },
                { "next_pre",     { mb.mhc_pre_b.ptr, pre_bytes } },
                { "partial",      { mb.attn_full.ptr, full_bytes } },
                { "post",         { mb.mhc_post_b.ptr, pre_bytes } },
                { "comb",         { mb.mhc_comb_b.ptr, comb_bytes } },
            };
            if (!dsv41_bind_named_io(*ka, in_a, out_a, sl.attn, 0)) {
                if (rt_.kind() == mc_backend_kind::AXCL) {
                    std::fprintf(stderr, "[dsv41] ERROR: mtp_attn_batched(B=%d) bind failed rank=%d stage=%d\n", max_seqs, r, st);
                    std::fflush(stderr);
                    return false;
                }
                sl.attn.handle  = ka;
                sl.attn.group   = 0;
                sl.attn.inputs  = { { mb.residual.ptr, res_bytes } };
                sl.attn.outputs = { { mb.attn_full.ptr, full_bytes } };
            }

            std::map<std::string, mc_io_tensor> in_m = {
                { "residual",     { mb.residual_alt.ptr, res_bytes } },
                { "incoming_pre", { mb.mhc_pre_b.ptr, pre_bytes } },
                { "prev_branch",  { mb.attn_full.ptr, full_bytes } },
                { "prev_post",    { mb.mhc_post_b.ptr, pre_bytes } },
                { "prev_comb",    { mb.mhc_comb_b.ptr, comb_bytes } },
                { "valid",        { p_vm, (size_t) rows } },
            };
            for (const auto & [wn, wb] : rw.mtp_moe[(size_t) st]) {
                if (wb.ptr) in_m[wn] = { wb.ptr, wb.bytes };
            }
            const std::map<std::string, mc_io_tensor> out_m = {
                { "residual_out", { p_res, res_bytes } },
                { "next_pre",     { mb.mhc_pre_a.ptr, pre_bytes } },
                { "partial",      { moe_out_ptr, full_bytes } },
                { "post",         { mb.mhc_post_a.ptr, pre_bytes } },
                { "comb",         { mb.mhc_comb_a.ptr, comb_bytes } },
            };
            if (!dsv41_bind_named_io(*km, in_m, out_m, sl.moe, 0)) {
                if (rt_.kind() == mc_backend_kind::AXCL) {
                    std::fprintf(stderr, "[dsv41] ERROR: mtp_moe(T=%d) bind failed rank=%d stage=%d\n", rows, r, st);
                    std::fflush(stderr);
                    return false;
                }
                sl.moe.handle  = km;
                sl.moe.group   = 0;
                sl.moe.inputs  = { { mb.attn_full.ptr, full_bytes } };
                sl.moe.outputs = { { moe_out_ptr, full_bytes } };
            }
            if (mtp_attn_tp4_ && shard_world() > 1) {
                sl.attn_ar_send  = mb.attn_full.ptr;
                sl.attn_ar_recv  = mb.attn_full.ptr;
                sl.attn_ar_count = full_elems;
            }
            sl.ar_send  = moe_out_ptr;
            sl.ar_recv  = moe_out_ptr;
            sl.ar_count = full_elems;
            if (use_nl_mtp) {
                if (mtp_attn_tp4_) {
                    if (!bind_neulink_add_call(r, nl_even, mb.attn_full.ptr, full_bytes, sl.neulink_attn_ar) ||
                        !bind_neulink_add_call(r, nl_odd,  moe_out_ptr,      full_bytes, sl.neulink_moe_ar)) {
                        return false;
                    }
                } else if (st == 0) {
                    if (!bind_neulink_add_call(r, nl_even, moe_out_ptr, full_bytes, sl.neulink_moe_ar)) return false;
                } else if (st == 1) {
                    if (!bind_neulink_add_call(r, nl_odd, moe_out_ptr, full_bytes, sl.neulink_moe_ar)) return false;
                }
            }
        }

        std::map<std::string, mc_io_tensor> in_h = {
            { "residual",     { p_res, res_bytes } },
            { "incoming_pre", { mb.mhc_pre_a.ptr, pre_bytes } },
            { "prev_branch",  { mb.ar_recv.ptr, full_bytes } },
            { "prev_post",    { mb.mhc_post_a.ptr, pre_bytes } },
            { "prev_comb",    { mb.mhc_comb_a.ptr, comb_bytes } },
            { "norm_weight",  { rw.mtp_norm.ptr, rw.mtp_norm.bytes } },
        };
        if (auto it = rw.lm_head.find("head_weight"); it != rw.lm_head.end() && it->second.ptr) {
            in_h["head_weight"] = { it->second.ptr, it->second.bytes };
        }
        if (auto it = rw.lm_head.find("head_scale"); it != rw.lm_head.end() && it->second.ptr) {
            in_h["head_scale"] = { it->second.ptr, it->second.bytes };
        }
        const std::map<std::string, mc_io_tensor> out_h = {
            { "out_logits", { mb.logits_out.ptr, log_bytes } },
        };
        if (!dsv41_bind_named_io(*kh, in_h, out_h, plan.head, 0)) {
            if (rt_.kind() == mc_backend_kind::AXCL) {
                std::fprintf(stderr, "[dsv41] ERROR: mtp_head(T=%d) bind failed rank=%d\n", rows, r);
                std::fflush(stderr);
                return false;
            }
            plan.head.handle  = kh;
            plan.head.group   = 0;
            plan.head.inputs  = { { mb.residual.ptr, res_bytes } };
            plan.head.outputs = { { mb.logits_out.ptr, log_bytes } };
        }
        plan.ready = true;
    }
    return true;
}

bool dsv41_rank_engine::build_mtp_batched_exec_plan() {
    return build_mtp_batched_plan_impl(DSV41_DSPARK_MTP_BATCH_SEQS, mtp_bat_bufs_, mtp_bat_plans_, mtp_bat_logits_host_);
}

bool dsv41_rank_engine::build_mtp_batched8_exec_plan() {
    return build_mtp_batched_plan_impl(DSV41_DSPARK_MTP_BATCH8_SEQS, mtp_bat8_bufs_, mtp_bat8_plans_, mtp_bat8_logits_host_);
}

bool dsv41_rank_engine::dspark_mtp_ready() const {
    if (mp_active()) return mp_->caps().dspark_mtp_ready != 0;
    return ready_ && mtp_aux_.loaded && !mtp_plans_.empty() && mtp_plans_[0].ready;
}

bool dsv41_rank_engine::dspark_mtp_batched_ready() const {
    if (mp_active()) return mp_->caps().dspark_mtp_batched_ready != 0;
    return ready_ && mtp_aux_.loaded && !mtp_bat_plans_.empty() && mtp_bat_plans_[0].ready;
}

bool dsv41_rank_engine::dspark_mtp_batched8_ready() const {
    if (mp_active()) return mp_->caps().dspark_mtp_batched8_ready != 0;
    return ready_ && mtp_aux_.loaded && !mtp_bat8_plans_.empty() && mtp_bat8_plans_[0].ready;
}

void dsv41_rank_engine::reset_dspark_window_kv(int slot_id, int pos_from) {
    if (mp_active()) { mp_->reset_slot(slot_id, pos_from, false); return; }
    const int sl = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    if (pos_from <= 0) {
        mtp_win_pos_host_[(size_t) sl].fill(-1);
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            std::fill(mtp_win_kv_host_[(size_t) sl][(size_t) st].begin(),
                      mtp_win_kv_host_[(size_t) sl][(size_t) st].end(), 0);
            std::fill(mtp_win_val_host_[(size_t) sl][(size_t) st].begin(),
                      mtp_win_val_host_[(size_t) sl][(size_t) st].end(), 0);
        }
        return;
    }
    auto & wpos = mtp_win_pos_host_[(size_t) sl];
    for (int w = 0; w < DSV41_DSPARK_WIN_SIZE; ++w) {
        if (wpos[(size_t) w] >= pos_from) {
            wpos[(size_t) w] = -1;
            for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
                mtp_win_val_host_[(size_t) sl][(size_t) st][(size_t) w] = 0u;
            }
        }
    }
}

int dsv41_rank_engine::dspark_window_valid_count(int slot_id) const {
    const int sl = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    int cnt = 0;
    for (uint8_t v : mtp_win_val_host_[(size_t) sl][0]) {
        if (v) ++cnt;
    }
    return cnt;
}

vocab_shard_top1 dsv41_markov_shard_argmax_exact(const uint16_t * base_bf16,
                                                 const float *    head_f32,
                                                 const float *    head_row_norm_f32,
                                                 const float *    prev_emb_f32,
                                                 float            emb_norm,
                                                 int              v_shard,
                                                 int              mrank,
                                                 int              vocab_offset,
                                                 float            initial_lb) {
    vocab_shard_top1 res;
    if (!base_bf16 || !head_f32 || !head_row_norm_f32 || !prev_emb_f32 || v_shard <= 0 || mrank <= 0) {
        return res;
    }
    // Seed with the highest base-logit token so Cauchy-Schwarz prunes >99% of rows immediately.
    int   seed_j = 0;
    float seed_b = bf16_to_f32(base_bf16[0]);
    for (int j = 1; j < v_shard; ++j) {
        const float b = bf16_to_f32(base_bf16[j]);
        if (b > seed_b) {
            seed_b = b;
            seed_j = j;
        }
    }
    float bv = seed_b + dsv41_dot_f32(head_f32 + (size_t) seed_j * (size_t) mrank, prev_emb_f32, mrank);
    int   bj = seed_j;
    float lb = std::max(bv, initial_lb);

    // Exact Cauchy-Schwarz branch-and-bound: dot(u, v) <= ||u||_2 * ||v||_2 (+ 1e-4 fp32 margin).
    for (int j = 0; j < v_shard; ++j) {
        const float b = bf16_to_f32(base_bf16[j]);
        if (b + head_row_norm_f32[j] * emb_norm + 1e-4f <= lb) {
            continue;
        }
        const float sc = b + dsv41_dot_f32(head_f32 + (size_t) j * (size_t) mrank, prev_emb_f32, mrank);
        if (sc > bv) {
            bv = sc;
            bj = j;
            if (bv > lb) lb = bv;
        }
    }
    res.val = bv;
    res.id  = vocab_offset + bj;
    return res;
}

vocab_shard_top1 dsv41_markov_shard_argmax_topk(const uint16_t * base_bf16,
                                                const float *    head_f32,
                                                const float *    prev_emb_f32,
                                                int              v_shard,
                                                int              mrank,
                                                int              vocab_offset,
                                                int              k_cand) {
    vocab_shard_top1 res;
    if (!base_bf16 || !head_f32 || !prev_emb_f32 || v_shard <= 0 || mrank <= 0) {
        return res;
    }
    const int K = std::clamp(k_cand, 1, v_shard);
    // Maintain a tiny min-heap of the Top-K base logits (O(v_shard) scan with >98% fast reject).
    struct cand_t {
        float b;
        int   j;
    };
    std::vector<cand_t> heap;
    heap.reserve((size_t) K);
    auto sift_down = [&](int idx) {
        const int n = (int) heap.size();
        while (true) {
            int l = idx * 2 + 1;
            int r = l + 1;
            int m = idx;
            if (l < n && heap[(size_t) l].b < heap[(size_t) m].b) m = l;
            if (r < n && heap[(size_t) r].b < heap[(size_t) m].b) m = r;
            if (m == idx) break;
            std::swap(heap[(size_t) idx], heap[(size_t) m]);
            idx = m;
        }
    };
    for (int j = 0; j < K; ++j) {
        heap.push_back({ bf16_to_f32(base_bf16[j]), j });
    }
    for (int i = K / 2 - 1; i >= 0; --i) sift_down(i);
    float min_b = heap[0].b;
    for (int j = K; j < v_shard; ++j) {
        const float b = bf16_to_f32(base_bf16[j]);
        if (b > min_b) {
            heap[0] = { b, j };
            sift_down(0);
            min_b = heap[0].b;
        }
    }
    float bv = -1e38f;
    int   bj = heap[0].j;
    for (const auto & c : heap) {
        const float sc = c.b + dsv41_dot_f32(head_f32 + (size_t) c.j * (size_t) mrank, prev_emb_f32, mrank);
        if (sc > bv) {
            bv = sc;
            bj = c.j;
        }
    }
    res.val = bv;
    res.id  = vocab_offset + bj;
    return res;
}

bool dsv41_rank_engine::snapshot_dspark_main_x(int src_bank, int rows, std::vector<uint16_t> & out_bf16) {
    if (mp_active()) return mp_->snapshot_dspark_main_x(src_bank, rows, out_bf16);
    if (!ready_ || rows <= 0) return false;
    const int bank = std::clamp(src_bank, 0, DSV41_SHARED_BANK);
    if (bufs_[(size_t) bank].empty()) return false;
    auto & b0 = bufs_[(size_t) bank][0];
    if (!b0.dspark_seed.ptr || rows > b0.cap_rows) return false;
    const size_t elems  = (size_t) rows * (size_t) cfg_.hidden;
    const size_t nbytes = elems * sizeof(uint16_t);
    out_bf16.resize(elems);
    if (rt_.kind() == mc_backend_kind::HOST_SIM) {
        std::memcpy(out_bf16.data(), b0.dspark_seed.ptr, nbytes);
        return true;
    }
    return rt_.memcpy_d2h(0, out_bf16.data(), b0.dspark_seed.ptr, nbytes, false);
}

bool dsv41_rank_engine::commit_dspark_main_x_host(int slot_id, const uint16_t * main_x_bf16, int n_acc,
                                                  int accept_start_pos, multichip_scheduler * sched) {
    if (mp_active()) return mp_->commit_dspark_main_x_host(slot_id, main_x_bf16, n_acc, accept_start_pos);
    if (!ready_ || !mtp_aux_.loaded || !main_x_bf16 || n_acc <= 0) return false;
    const int    sl    = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    const size_t h     = (size_t) cfg_.hidden;

    mtp_commit_f32_.resize((size_t) n_acc * h);
    for (size_t i = 0; i < mtp_commit_f32_.size(); ++i) mtp_commit_f32_[i] = bf16_to_f32(main_x_bf16[i]);

    ensure_rope_tables(std::max(4096, accept_start_pos + n_acc + 64));

    // Exact match to dspark_mtp_opt.py::update_dspark_window_kv_cpu (parallelized across worker threads).
    mtp_commit_raw_kv_.resize((size_t) DSV41_DSPARK_MTP_STAGES * (size_t) n_acc * 512u);
    auto project_stage_range = [&](int st, int c_beg, int c_end) {
        const float * wkv = mtp_aux_.stage_wkv_f32[(size_t) st].data();
        for (int i = 0; i < n_acc; ++i) {
            const float * xrow = mtp_commit_f32_.data() + (size_t) i * h;
            float *       kv   = mtp_commit_raw_kv_.data() + ((size_t) st * (size_t) n_acc + (size_t) i) * 512u;
            for (int c = c_beg; c < c_end; ++c) {
                kv[c] = dsv41_dot_f32(xrow, wkv + (size_t) c * h, (int) h);
            }
        }
    };
    if (sched && cfg_.world > 1) {
        const int chunk = 512 / cfg_.world;
        sched->run_ranks([&](int r) {
            const int cb = r * chunk;
            const int ce = (r + 1 == cfg_.world) ? 512 : cb + chunk;
            for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
                project_stage_range(st, cb, ce);
            }
        });
    } else {
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            project_stage_range(st, 0, 512);
        }
    }

    auto & wpos = mtp_win_pos_host_[(size_t) sl];
    for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
        const float * kvn = mtp_aux_.stage_kvn_f32[(size_t) st].data();
        auto &        wk  = mtp_win_kv_host_[(size_t) sl][(size_t) st];
        auto &        wv  = mtp_win_val_host_[(size_t) sl][(size_t) st];
        for (int i = 0; i < n_acc; ++i) {
            const float * kv  = mtp_commit_raw_kv_.data() + ((size_t) st * (size_t) n_acc + (size_t) i) * 512u;
            double        ssq = 0.0;
            for (int c = 0; c < 512; ++c) ssq += (double) kv[c] * (double) kv[c];
            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ssq / 512.0) + 1e-20f);
            const int   pos_i   = std::clamp(accept_start_pos + i, 0, rope_max_pos_ - 1);
            const int   wslot   = (accept_start_pos + i) % DSV41_DSPARK_WIN_SIZE;
            uint16_t *  dst     = wk.data() + (size_t) wslot * 512u;
            for (int c = 0; c < 448; ++c) {
                dst[c] = f32_to_bf16(kv[c] * inv_rms * kvn[c]);
            }
            const float * cos_r = rope_cos_tbl_[0].data() + (size_t) pos_i * 32u;
            const float * sin_r = rope_sin_tbl_[0].data() + (size_t) pos_i * 32u;
            for (int d = 0; d < 32; ++d) {
                const float x0       = bf16_to_f32(f32_to_bf16(kv[448 + 2 * d]     * inv_rms * kvn[448 + 2 * d]));
                const float x1       = bf16_to_f32(f32_to_bf16(kv[448 + 2 * d + 1] * inv_rms * kvn[448 + 2 * d + 1]));
                dst[448 + 2 * d]     = f32_to_bf16(x0 * cos_r[d] - x1 * sin_r[d]);
                dst[448 + 2 * d + 1] = f32_to_bf16(x0 * sin_r[d] + x1 * cos_r[d]);
            }
            wv[(size_t) wslot] = 1u;
            if (st == 0) wpos[(size_t) wslot] = accept_start_pos + i;
        }
    }
    return true;
}

bool dsv41_rank_engine::commit_dspark_main_x(int slot_id, int src_bank, int row_start, int n_acc, int accept_start_pos,
                                             multichip_scheduler * sched) {
    if (mp_active()) return mp_->commit_dspark_main_x(slot_id, src_bank, row_start, n_acc, accept_start_pos);
    if (!dspark_mtp_ready() || n_acc <= 0) return false;
    const int bank = std::clamp(src_bank, 0, DSV41_SHARED_BANK);
    auto &    b0   = bufs_[(size_t) bank][0];
    if (!b0.dspark_seed.ptr || row_start < 0 || row_start + n_acc > b0.cap_rows) return false;

    const size_t h      = (size_t) cfg_.hidden;
    const size_t nbytes = (size_t) n_acc * h * sizeof(uint16_t);
    mtp_commit_bf16_.resize((size_t) n_acc * h);
    if (rt_.kind() == mc_backend_kind::HOST_SIM) {
        std::memcpy(mtp_commit_bf16_.data(),
                    static_cast<const uint8_t *>(b0.dspark_seed.ptr) + (size_t) row_start * h * sizeof(uint16_t),
                    nbytes);
    } else if (!rt_.memcpy_d2h(0, mtp_commit_bf16_.data(),
                               static_cast<const uint8_t *>(b0.dspark_seed.ptr) + (size_t) row_start * h * sizeof(uint16_t),
                               nbytes, false)) {
        return false;
    }
    return commit_dspark_main_x_host(slot_id, mtp_commit_bf16_.data(), n_acc, accept_start_pos, sched);
}

int dsv41_rank_engine::propose_dspark_draft(int                             slot_id,
                                            const dsv41_safetensors_index & idx,
                                            int32_t                         anchor_token,
                                            int32_t                         anchor_pos,
                                            int                             n_max,
                                            comm_group &                    comm,
                                            multichip_scheduler &           sched,
                                            int32_t *                       out_drafts) {
    if (mp_active()) return mp_->propose_dspark_draft(slot_id, anchor_token, anchor_pos, n_max, out_drafts);
    if (!dspark_mtp_ready() || !out_drafts || n_max <= 0 || !idx.loaded()) return 0;
    const int  sl         = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    const int  block_size = std::clamp(n_max, 1, DSV41_DSPARK_BLOCK_SIZE);
    const int  rows       = mtp_plans_[0].mtp_rows;
    const bool fused_mtp  = mtp_plans_[0].uses_fused_layer;

    // 1. Prepare [anchor_token, NOISE, NOISE, ...] 4-stream BF16 embeddings + L00 identity + ratio-0 RoPE
    const int32_t noise_id = (cfg_.vocab_size > DSV41_DSPARK_NOISE_ID)
        ? DSV41_DSPARK_NOISE_ID : std::max(0, cfg_.vocab_size - 1);
    int32_t draft_ids[DSV41_DSPARK_MTP_ROWS];
    draft_ids[0] = anchor_token;
    for (int i = 1; i < rows; ++i) draft_ids[i] = noise_id;

    std::vector<uint16_t> emb((size_t) rows * (size_t) cfg_.hidden, 0);
    if (!idx.pread_embedding_rows_bf16("embed.weight", draft_ids, rows, cfg_.hidden, emb.data()) &&
        !idx.pread_embedding_rows_bf16("model.embed_tokens.weight", draft_ids, rows, cfg_.hidden, emb.data())) {
        return 0;
    }
    const size_t row_bytes = (size_t) cfg_.hidden * sizeof(uint16_t);
    std::vector<uint16_t> res4((size_t) rows * DSV41_HC_STREAMS * (size_t) cfg_.hidden);
    for (int t = 0; t < rows; ++t) {
        const uint16_t * src = emb.data() + (size_t) t * (size_t) cfg_.hidden;
        for (int st = 0; st < DSV41_HC_STREAMS; ++st) {
            std::memcpy(res4.data() + ((size_t) t * DSV41_HC_STREAMS + (size_t) st) * (size_t) cfg_.hidden, src, row_bytes);
        }
    }

    std::vector<uint16_t> l00_branch((size_t) rows * (size_t) cfg_.hidden, 0);
    std::vector<float>    l00_post((size_t) rows * DSV41_HC_STREAMS, 0.0f);
    std::vector<float>    l00_pre((size_t) rows * DSV41_HC_STREAMS, 0.0f);
    std::vector<float>    l00_comb((size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
    std::vector<uint8_t>  vmask((size_t) rows, 0u);
    for (int t = 0; t < rows; ++t) {
        l00_pre[(size_t) t * DSV41_HC_STREAMS] = 1.0f;
        for (int d = 0; d < DSV41_HC_STREAMS; ++d) {
            l00_comb[((size_t) t * DSV41_HC_STREAMS + (size_t) d) * DSV41_HC_STREAMS + (size_t) d] = 1.0f;
        }
        if (t < block_size) vmask[(size_t) t] = 1u;
    }

    ensure_rope_tables(std::max(4096, anchor_pos + rows + 64));
    std::vector<float> hcos((size_t) rows * 32u), hsin((size_t) rows * 32u);
    for (int t = 0; t < rows; ++t) {
        const int p = std::clamp(anchor_pos + t, 0, rope_max_pos_ - 1);
        std::memcpy(hcos.data() + (size_t) t * 32u, rope_cos_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
        std::memcpy(hsin.data() + (size_t) t * 32u, rope_sin_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
    }

    // 2. Upload + execute 3 MTP stages + MTP head + D2H copy base logits across all 4 cards in parallel!
    // Async H2D is safe because rt_.sync(rank) completes inside sched.run_ranks before host vectors go out of scope.
    const size_t copy_elems = (size_t) block_size * (size_t) mtp_aux_.vocab_shard;
    std::atomic<bool> all_ok{ true };
    const auto il_solo = dsv41_mtp_input_slab_layout::make(rows, 1, cfg_.hidden);
    auto &     mb0     = mtp_bufs_[0];
    std::vector<uint8_t> solo_slab_fb;
    uint8_t * solo_slab_h = nullptr;
    if (mb0.input_slab.ptr && mb0.input_slab.bytes >= il_solo.total_bytes) {
        if (mb0.pinned_input && mb0.pinned_input_bytes >= il_solo.total_bytes) {
            solo_slab_h = static_cast<uint8_t *>(mb0.pinned_input);
        } else {
            solo_slab_fb.resize(il_solo.total_bytes, 0);
            solo_slab_h = solo_slab_fb.data();
        }
        std::memcpy(solo_slab_h + il_solo.residual,   res4.data(),  res4.size() * sizeof(uint16_t));
        std::memcpy(solo_slab_h + il_solo.valid_mask, vmask.data(), vmask.size());
        std::memcpy(solo_slab_h + il_solo.cos,        hcos.data(),  hcos.size() * sizeof(float));
        std::memcpy(solo_slab_h + il_solo.sin,        hsin.data(),  hsin.size() * sizeof(float));
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            const auto & wk = mtp_win_kv_host_[(size_t) sl][(size_t) st];
            const auto & wv = mtp_win_val_host_[(size_t) sl][(size_t) st];
            std::memcpy(solo_slab_h + il_solo.window_kv[st],    wk.data(), wk.size() * sizeof(uint16_t));
            std::memcpy(solo_slab_h + il_solo.window_valid[st], wv.data(), wv.size());
        }
    }
    sched.run_ranks([&](int rank) {
        rt_.bind_thread(rank);
        auto &       mb   = mtp_bufs_[(size_t) rank];
        const auto & plan = mtp_plans_[(size_t) rank];
        uint16_t *   ar_h = ar_host_ptr(rank);

        bool h2d_ok = true;
        if (solo_slab_h && mb.input_slab.ptr) {
            h2d_ok = rt_.memcpy_h2d(rank, mb.input_slab.ptr, solo_slab_h, il_solo.total_bytes, cfg_.async_stream);
            if (h2d_ok && !fused_mtp) {
                h2d_ok = rt_.memcpy_h2d(rank, mb.ar_recv.ptr,    l00_branch.data(), l00_branch.size() * sizeof(uint16_t), cfg_.async_stream) &&
                         rt_.memcpy_h2d(rank, mb.mhc_post_a.ptr, l00_post.data(),   l00_post.size() * sizeof(float), cfg_.async_stream) &&
                         rt_.memcpy_h2d(rank, mb.mhc_pre_a.ptr,  l00_pre.data(),    l00_pre.size() * sizeof(float), cfg_.async_stream) &&
                         rt_.memcpy_h2d(rank, mb.mhc_comb_a.ptr, l00_comb.data(),   l00_comb.size() * sizeof(float), cfg_.async_stream);
            }
        } else {
            h2d_ok = rt_.memcpy_h2d(rank, mb.residual.ptr, res4.data(), res4.size() * sizeof(uint16_t), cfg_.async_stream) &&
                     rt_.memcpy_h2d(rank, mb.cos.ptr,      hcos.data(), hcos.size() * sizeof(float), cfg_.async_stream) &&
                     rt_.memcpy_h2d(rank, mb.sin.ptr,      hsin.data(), hsin.size() * sizeof(float), cfg_.async_stream);
            if (h2d_ok && !fused_mtp) {
                h2d_ok = rt_.memcpy_h2d(rank, mb.ar_recv.ptr,    l00_branch.data(), l00_branch.size() * sizeof(uint16_t), cfg_.async_stream) &&
                         rt_.memcpy_h2d(rank, mb.mhc_post_a.ptr, l00_post.data(),   l00_post.size() * sizeof(float), cfg_.async_stream) &&
                         rt_.memcpy_h2d(rank, mb.mhc_pre_a.ptr,  l00_pre.data(),    l00_pre.size() * sizeof(float), cfg_.async_stream) &&
                         rt_.memcpy_h2d(rank, mb.mhc_comb_a.ptr, l00_comb.data(),   l00_comb.size() * sizeof(float), cfg_.async_stream) &&
                         rt_.memcpy_h2d(rank, mb.valid_mask.ptr, vmask.data(),      vmask.size(), cfg_.async_stream);
            }
            for (int st = 0; h2d_ok && st < DSV41_DSPARK_MTP_STAGES; ++st) {
                const auto & wk = mtp_win_kv_host_[(size_t) sl][(size_t) st];
                const auto & wv = mtp_win_val_host_[(size_t) sl][(size_t) st];
                h2d_ok = rt_.memcpy_h2d(rank, mb.window_kv[(size_t) st].ptr, wk.data(), wk.size() * sizeof(uint16_t), cfg_.async_stream) &&
                         rt_.memcpy_h2d(rank, mb.window_valid[(size_t) st].ptr, wv.data(), wv.size(), cfg_.async_stream);
            }
        }
        if (!h2d_ok) {
            all_ok.store(false, std::memory_order_relaxed);
            return;
        }
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            const auto & layer = plan.stages[(size_t) st];
            if (layer.fused_layer.handle) {
                if (!rt_.execute_raw(*layer.fused_layer.handle, layer.fused_layer.group,
                                     layer.fused_layer.inputs.data(), layer.fused_layer.inputs.size(),
                                     layer.fused_layer.outputs.data(), layer.fused_layer.outputs.size(), cfg_.async_stream)) {
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                continue;
            }
            if (!rt_.execute_raw(*layer.attn.handle, layer.attn.group,
                                 layer.attn.inputs.data(), layer.attn.inputs.size(),
                                 layer.attn.outputs.data(), layer.attn.outputs.size(), cfg_.async_stream)) {
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            if ((comm.world() > 1 || shard_world() > 1) && layer.attn_ar_count > 0 && layer.attn_ar_send && layer.attn_ar_recv) {
                if (layer.neulink_attn_ar.handle) {
                    if (!rt_.execute_raw(*layer.neulink_attn_ar.handle, layer.neulink_attn_ar.group,
                                         layer.neulink_attn_ar.inputs.data(), layer.neulink_attn_ar.inputs.size(),
                                         layer.neulink_attn_ar.outputs.data(), layer.neulink_attn_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else if (rt_.kind() == mc_backend_kind::AXCL &&
                           rt_.ccl_allreduce_bf16(rank, layer.attn_ar_send, layer.attn_ar_recv, layer.attn_ar_count, /*on_comm_stream=*/false)) {
                } else {
                    const size_t nbytes = layer.attn_ar_count * sizeof(uint16_t);
                    rt_.sync(rank);
                    rt_.memcpy_d2h(rank, ar_h, layer.attn_ar_send, nbytes, false);
                    comm.all_reduce_sum_bf16(rank, ar_h, layer.attn_ar_count);
                    rt_.memcpy_h2d(rank, layer.attn_ar_recv, ar_h, nbytes, false);
                }
            }
            if (!rt_.execute_raw(*layer.moe.handle, layer.moe.group,
                                 layer.moe.inputs.data(), layer.moe.inputs.size(),
                                 layer.moe.outputs.data(), layer.moe.outputs.size(), cfg_.async_stream)) {
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            if ((comm.world() > 1 || shard_world() > 1) && layer.ar_count > 0 && layer.ar_send && layer.ar_recv) {
                if (layer.neulink_moe_ar.handle) {
                    if (!rt_.execute_raw(*layer.neulink_moe_ar.handle, layer.neulink_moe_ar.group,
                                         layer.neulink_moe_ar.inputs.data(), layer.neulink_moe_ar.inputs.size(),
                                         layer.neulink_moe_ar.outputs.data(), layer.neulink_moe_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else if (rt_.kind() == mc_backend_kind::AXCL &&
                           rt_.ccl_allreduce_bf16(rank, layer.ar_send, layer.ar_recv, layer.ar_count, /*on_comm_stream=*/false)) {
                } else {
                    const size_t nbytes = layer.ar_count * sizeof(uint16_t);
                    rt_.sync(rank);
                    rt_.memcpy_d2h(rank, ar_h, layer.ar_send, nbytes, false);
                    comm.all_reduce_sum_bf16(rank, ar_h, layer.ar_count);
                    rt_.memcpy_h2d(rank, layer.ar_recv, ar_h, nbytes, false);
                }
            }
        }
        if (!rt_.execute_raw(*plan.head.handle, plan.head.group,
                             plan.head.inputs.data(), plan.head.inputs.size(),
                             plan.head.outputs.data(), plan.head.outputs.size(), cfg_.async_stream)) {
            all_ok.store(false, std::memory_order_relaxed);
            return;
        }
        rt_.sync(rank);
        if (!rt_.memcpy_d2h(rank, mtp_logits_host_[(size_t) rank].data(), mb.logits_out.ptr,
                            copy_elems * sizeof(uint16_t), false)) {
            all_ok.store(false, std::memory_order_relaxed);
            return;
        }
    });
    if (!all_ok.load(std::memory_order_acquire)) return 0;

    // 3. 4-rank parallel Exact Cauchy-Schwarz Pruned AVX2 Markov 5-step decode (100% bit-exact, <1 ms!)
    const int     v_sh   = mtp_aux_.vocab_shard;
    const int     mrank  = mtp_aux_.markov_rank;
    const float * emb_tb = mtp_aux_.markov_embed_f32.data();
    int32_t       prev_t = std::clamp(anchor_token, 0, std::max(0, mtp_aux_.vocab_size - 1));

    const int topk_tot  = 1024;
    const int topk_rank = topk_tot > 0 ? std::max(32, (topk_tot + cfg_.world - 1) / std::max(1, cfg_.world)) : 0;
    std::vector<vocab_shard_top1> rank_best((size_t) cfg_.world);
    for (int di = 0; di < block_size; ++di) {
        const float * prev_emb = emb_tb + (size_t) prev_t * (size_t) mrank;
        if (topk_rank > 0) {
            sched.run_ranks([&](int rank) {
                const uint16_t * base_row = mtp_logits_host_[(size_t) rank].data() + (size_t) di * (size_t) v_sh;
                const float *    head_w   = mtp_aux_.markov_head_shard_f32[(size_t) rank].data();
                rank_best[(size_t) rank]  = dsv41_markov_shard_argmax_topk(
                    base_row, head_w, prev_emb, v_sh, mrank, rank * v_sh, topk_rank);
            });
        } else {
            const float emb_norm = std::sqrt(std::max(0.0f, dsv41_dot_f32(prev_emb, prev_emb, mrank)));
            float global_lb = -1e38f;
            for (int r = 0; r < cfg_.world; ++r) {
                const uint16_t * br = mtp_logits_host_[(size_t) r].data() + (size_t) di * (size_t) v_sh;
                int   j0 = 0;
                float b0 = bf16_to_f32(br[0]);
                for (int j = 1; j < v_sh; ++j) {
                    const float b = bf16_to_f32(br[j]);
                    if (b > b0) { b0 = b; j0 = j; }
                }
                const float * hw = mtp_aux_.markov_head_shard_f32[(size_t) r].data();
                const float   sc = b0 + dsv41_dot_f32(hw + (size_t) j0 * (size_t) mrank, prev_emb, mrank);
                if (sc > global_lb) global_lb = sc;
            }
            sched.run_ranks([&](int rank) {
                const uint16_t * base_row = mtp_logits_host_[(size_t) rank].data() + (size_t) di * (size_t) v_sh;
                const float *    head_w   = mtp_aux_.markov_head_shard_f32[(size_t) rank].data();
                const float *    head_nrm = mtp_aux_.markov_head_row_norm_f32[(size_t) rank].data();
                rank_best[(size_t) rank]  = dsv41_markov_shard_argmax_exact(
                    base_row, head_w, head_nrm, prev_emb, emb_norm, v_sh, mrank, rank * v_sh, global_lb);
            });
        }
        const vocab_shard_top1 best = dsv41_reduce_vocab_top1(rank_best.data(), cfg_.world);
        out_drafts[di]              = best.id;
        prev_t                      = std::clamp(best.id, 0, std::max(0, mtp_aux_.vocab_size - 1));
    }
    return block_size;
}

bool dsv41_rank_engine::propose_dspark_draft_batch_impl(int                                   max_seqs,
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
                                                        std::vector<std::vector<uint16_t>> &  logits_host_vec) {
    if (n_batch <= 0 || n_batch > max_seqs || !slot_ids || !anchor_tokens || !anchor_pos ||
        !n_max_per_seq || !out_drafts || !out_n_drafts || !idx.loaded()) {
        return false;
    }

    const int     rps      = (!plans_vec.empty() && plans_vec[0].mtp_rows > 0) ? plans_vec[0].mtp_rows : DSV41_DSPARK_MTP_ROWS;
    const int     rows     = max_seqs * rps;
    const int32_t noise_id = (cfg_.vocab_size > DSV41_DSPARK_NOISE_ID)
        ? DSV41_DSPARK_NOISE_ID : std::max(0, cfg_.vocab_size - 1);
    std::vector<int>     eff_slots((size_t) n_batch, 0);
    std::vector<int>     block_sizes((size_t) n_batch, 1);
    std::vector<int32_t> draft_ids((size_t) rows, noise_id);

    int max_pos = 4096;
    for (int bi = 0; bi < n_batch; ++bi) {
        eff_slots[(size_t) bi]   = std::clamp(slot_ids[bi], 0, DSV41_MAX_SLOTS - 1);
        block_sizes[(size_t) bi] = std::clamp(n_max_per_seq[bi], 1, DSV41_DSPARK_BLOCK_SIZE);
        draft_ids[(size_t) (bi * rps)] = anchor_tokens[bi];
        if (anchor_pos[bi] + rps + 64 > max_pos) {
            max_pos = anchor_pos[bi] + rps + 64;
        }
    }

    // 1. Pack embeddings (anchor + NOISE), valid_mask, ratio-0 RoPE, and B-lane window KV.
    std::vector<uint16_t> emb((size_t) rows * (size_t) cfg_.hidden, 0);
    if (!idx.pread_embedding_rows_bf16("embed.weight", draft_ids.data(), n_batch * rps,
                                       cfg_.hidden, emb.data()) &&
        !idx.pread_embedding_rows_bf16("model.embed_tokens.weight", draft_ids.data(), n_batch * rps,
                                       cfg_.hidden, emb.data())) {
        return false;
    }
    const size_t row_bytes = (size_t) cfg_.hidden * sizeof(uint16_t);
    std::vector<uint16_t> res4((size_t) rows * DSV41_HC_STREAMS * (size_t) cfg_.hidden, 0);
    for (int t = 0; t < n_batch * rps; ++t) {
        const uint16_t * src = emb.data() + (size_t) t * (size_t) cfg_.hidden;
        for (int st = 0; st < DSV41_HC_STREAMS; ++st) {
            std::memcpy(res4.data() + ((size_t) t * DSV41_HC_STREAMS + (size_t) st) * (size_t) cfg_.hidden, src, row_bytes);
        }
    }

    std::vector<uint8_t>  vmask((size_t) rows, 0u);
    ensure_rope_tables(max_pos);
    std::vector<float> hcos((size_t) rows * 32u, 0.0f);
    std::vector<float> hsin((size_t) rows * 32u, 0.0f);
    for (int bi = 0; bi < n_batch; ++bi) {
        const int row0 = bi * rps;
        for (int t = 0; t < rps; ++t) {
            const int r = row0 + t;
            const int p = std::clamp(anchor_pos[bi] + t, 0, rope_max_pos_ - 1);
            std::memcpy(hcos.data() + (size_t) r * 32u, rope_cos_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
            std::memcpy(hsin.data() + (size_t) r * 32u, rope_sin_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
            if (t < block_sizes[(size_t) bi]) vmask[(size_t) r] = 1u;
        }
    }

    const size_t win_kv_1  = (size_t) DSV41_DSPARK_WIN_SIZE * 512u;
    const size_t win_val_1 = (size_t) DSV41_DSPARK_WIN_SIZE;
    std::array<std::vector<uint16_t>, DSV41_DSPARK_MTP_STAGES> win_kv_pack;
    std::array<std::vector<uint8_t>,  DSV41_DSPARK_MTP_STAGES> win_val_pack;
    for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
        win_kv_pack[(size_t) st].assign((size_t) max_seqs * win_kv_1, 0);
        win_val_pack[(size_t) st].assign((size_t) max_seqs * win_val_1, 0);
        for (int bi = 0; bi < n_batch; ++bi) {
            const int    sl = eff_slots[(size_t) bi];
            const auto & wk = mtp_win_kv_host_[(size_t) sl][(size_t) st];
            const auto & wv = mtp_win_val_host_[(size_t) sl][(size_t) st];
            std::memcpy(win_kv_pack[(size_t) st].data() + (size_t) bi * win_kv_1, wk.data(), win_kv_1 * sizeof(uint16_t));
            std::memcpy(win_val_pack[(size_t) st].data() + (size_t) bi * win_val_1, wv.data(), win_val_1);
        }
    }

    // 2. ONE batched 3L MTP NPU pass across all 4 cards + ONE bulk D2H per card.
    const size_t      copy_elems = (size_t) n_batch * (size_t) rps * (size_t) mtp_aux_.vocab_shard;
    std::atomic<bool> all_ok{ true };
    const auto il_bat = dsv41_mtp_input_slab_layout::make(rows, max_seqs, cfg_.hidden);
    auto &     mb0    = bufs_vec[0];
    std::vector<uint8_t> bat_slab_fb;
    uint8_t * bat_slab_h = nullptr;
    if (mb0.input_slab.ptr && mb0.input_slab.bytes >= il_bat.total_bytes) {
        if (mb0.pinned_input && mb0.pinned_input_bytes >= il_bat.total_bytes) {
            bat_slab_h = static_cast<uint8_t *>(mb0.pinned_input);
        } else {
            bat_slab_fb.resize(il_bat.total_bytes, 0);
            bat_slab_h = bat_slab_fb.data();
        }
        std::memcpy(bat_slab_h + il_bat.residual,   res4.data(),  res4.size() * sizeof(uint16_t));
        std::memcpy(bat_slab_h + il_bat.valid_mask, vmask.data(), vmask.size());
        std::memcpy(bat_slab_h + il_bat.cos,        hcos.data(),  hcos.size() * sizeof(float));
        std::memcpy(bat_slab_h + il_bat.sin,        hsin.data(),  hsin.size() * sizeof(float));
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            std::memcpy(bat_slab_h + il_bat.window_kv[st],    win_kv_pack[(size_t) st].data(), win_kv_pack[(size_t) st].size() * sizeof(uint16_t));
            std::memcpy(bat_slab_h + il_bat.window_valid[st], win_val_pack[(size_t) st].data(), win_val_pack[(size_t) st].size());
        }
    }
    sched.run_ranks([&](int rank) {
        rt_.bind_thread(rank);
        auto &       mb   = bufs_vec[(size_t) rank];
        const auto & plan = plans_vec[(size_t) rank];
        uint16_t *   ar_h = ar_host_ptr(rank);

        if (bat_slab_h && mb.input_slab.ptr) {
            if (!rt_.memcpy_h2d(rank, mb.input_slab.ptr, bat_slab_h, il_bat.total_bytes, cfg_.async_stream)) {
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
        } else {
            if (!rt_.memcpy_h2d(rank, mb.residual.ptr,   res4.data(),       res4.size() * sizeof(uint16_t), cfg_.async_stream) ||
                !rt_.memcpy_h2d(rank, mb.valid_mask.ptr, vmask.data(),      vmask.size(), cfg_.async_stream) ||
                !rt_.memcpy_h2d(rank, mb.cos.ptr,        hcos.data(),       hcos.size() * sizeof(float), cfg_.async_stream) ||
                !rt_.memcpy_h2d(rank, mb.sin.ptr,        hsin.data(),       hsin.size() * sizeof(float), cfg_.async_stream)) {
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
                if (!rt_.memcpy_h2d(rank, mb.window_kv[(size_t) st].ptr, win_kv_pack[(size_t) st].data(),
                                    win_kv_pack[(size_t) st].size() * sizeof(uint16_t), cfg_.async_stream) ||
                    !rt_.memcpy_h2d(rank, mb.window_valid[(size_t) st].ptr, win_val_pack[(size_t) st].data(),
                                    win_val_pack[(size_t) st].size(), cfg_.async_stream)) {
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        }
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            const auto & layer = plan.stages[(size_t) st];
            if (layer.fused_layer.handle) {
                if (!rt_.execute_raw(*layer.fused_layer.handle, layer.fused_layer.group,
                                     layer.fused_layer.inputs.data(), layer.fused_layer.inputs.size(),
                                     layer.fused_layer.outputs.data(), layer.fused_layer.outputs.size(),
                                     cfg_.async_stream)) {
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                continue;
            }
            if (!rt_.execute_raw(*layer.attn.handle, layer.attn.group,
                                 layer.attn.inputs.data(), layer.attn.inputs.size(),
                                 layer.attn.outputs.data(), layer.attn.outputs.size(), cfg_.async_stream)) {
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            if ((comm.world() > 1 || shard_world() > 1) && layer.attn_ar_count > 0 && layer.attn_ar_send && layer.attn_ar_recv) {
                if (layer.neulink_attn_ar.handle) {
                    if (!rt_.execute_raw(*layer.neulink_attn_ar.handle, layer.neulink_attn_ar.group,
                                         layer.neulink_attn_ar.inputs.data(), layer.neulink_attn_ar.inputs.size(),
                                         layer.neulink_attn_ar.outputs.data(), layer.neulink_attn_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else if (rt_.kind() == mc_backend_kind::AXCL &&
                           rt_.ccl_allreduce_bf16(rank, layer.attn_ar_send, layer.attn_ar_recv, layer.attn_ar_count, /*on_comm_stream=*/false)) {
                } else {
                    const size_t nbytes = layer.attn_ar_count * sizeof(uint16_t);
                    rt_.sync(rank);
                    rt_.memcpy_d2h(rank, ar_h, layer.attn_ar_send, nbytes, false);
                    comm.all_reduce_sum_bf16(rank, ar_h, layer.attn_ar_count);
                    rt_.memcpy_h2d(rank, layer.attn_ar_recv, ar_h, nbytes, false);
                }
            }
            if (!rt_.execute_raw(*layer.moe.handle, layer.moe.group,
                                 layer.moe.inputs.data(), layer.moe.inputs.size(),
                                 layer.moe.outputs.data(), layer.moe.outputs.size(), cfg_.async_stream)) {
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            if ((comm.world() > 1 || shard_world() > 1) && layer.ar_count > 0 && layer.ar_send && layer.ar_recv) {
                if (layer.neulink_moe_ar.handle) {
                    if (!rt_.execute_raw(*layer.neulink_moe_ar.handle, layer.neulink_moe_ar.group,
                                         layer.neulink_moe_ar.inputs.data(), layer.neulink_moe_ar.inputs.size(),
                                         layer.neulink_moe_ar.outputs.data(), layer.neulink_moe_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else if (rt_.kind() == mc_backend_kind::AXCL &&
                           rt_.ccl_allreduce_bf16(rank, layer.ar_send, layer.ar_recv, layer.ar_count, /*on_comm_stream=*/false)) {
                } else {
                    const size_t nbytes = layer.ar_count * sizeof(uint16_t);
                    rt_.sync(rank);
                    rt_.memcpy_d2h(rank, ar_h, layer.ar_send, nbytes, false);
                    comm.all_reduce_sum_bf16(rank, ar_h, layer.ar_count);
                    rt_.memcpy_h2d(rank, layer.ar_recv, ar_h, nbytes, false);
                }
            }
        }
        if (!rt_.execute_raw(*plan.head.handle, plan.head.group,
                             plan.head.inputs.data(), plan.head.inputs.size(),
                             plan.head.outputs.data(), plan.head.outputs.size(), cfg_.async_stream)) {
            all_ok.store(false, std::memory_order_relaxed);
            return;
        }
        rt_.sync(rank);
        if (!rt_.memcpy_d2h(rank, logits_host_vec[(size_t) rank].data(), mb.logits_out.ptr,
                            copy_elems * sizeof(uint16_t), false)) {
            all_ok.store(false, std::memory_order_relaxed);
            return;
        }
    });
    if (!all_ok.load(std::memory_order_acquire)) return false;

    // 3. Parallel multi-slot AVX2 Markov decode across host worker threads!
    const int     v_sh      = mtp_aux_.vocab_shard;
    const int     mrank     = mtp_aux_.markov_rank;
    const float * emb_tb    = mtp_aux_.markov_embed_f32.data();
    const int     topk_tot  = 1024;
    const int     topk_rank = topk_tot > 0 ? std::max(32, (topk_tot + cfg_.world - 1) / std::max(1, cfg_.world)) : 0;

    sched.run_ranks([&](int tid) {
        std::vector<vocab_shard_top1> rank_best((size_t) cfg_.world);
        for (int bi = tid; bi < n_batch; bi += cfg_.world) {
            const int bsz   = block_sizes[(size_t) bi];
            const int row0  = bi * rps;
            int32_t   prev  = std::clamp(anchor_tokens[bi], 0, std::max(0, mtp_aux_.vocab_size - 1));
            int32_t * dst_d = out_drafts[bi];
            for (int di = 0; di < bsz; ++di) {
                const float * prev_emb = emb_tb + (size_t) prev * (size_t) mrank;
                if (topk_rank > 0) {
                    for (int r = 0; r < cfg_.world; ++r) {
                        const uint16_t * base_row = logits_host_vec[(size_t) r].data() + (size_t) (row0 + di) * (size_t) v_sh;
                        const float *    head_w   = mtp_aux_.markov_head_shard_f32[(size_t) r].data();
                        rank_best[(size_t) r]     = dsv41_markov_shard_argmax_topk(
                            base_row, head_w, prev_emb, v_sh, mrank, r * v_sh, topk_rank);
                    }
                } else {
                    const float emb_norm = std::sqrt(std::max(0.0f, dsv41_dot_f32(prev_emb, prev_emb, mrank)));
                    float global_lb = -1e38f;
                    for (int r = 0; r < cfg_.world; ++r) {
                        const uint16_t * br = logits_host_vec[(size_t) r].data() + (size_t) (row0 + di) * (size_t) v_sh;
                        int   j0 = 0;
                        float b0 = bf16_to_f32(br[0]);
                        for (int j = 1; j < v_sh; ++j) {
                            const float b = bf16_to_f32(br[j]);
                            if (b > b0) { b0 = b; j0 = j; }
                        }
                        const float * hw = mtp_aux_.markov_head_shard_f32[(size_t) r].data();
                        const float   sc = b0 + dsv41_dot_f32(hw + (size_t) j0 * (size_t) mrank, prev_emb, mrank);
                        if (sc > global_lb) global_lb = sc;
                    }
                    for (int r = 0; r < cfg_.world; ++r) {
                        const uint16_t * base_row = logits_host_vec[(size_t) r].data() + (size_t) (row0 + di) * (size_t) v_sh;
                        const float *    head_w   = mtp_aux_.markov_head_shard_f32[(size_t) r].data();
                        const float *    head_nrm = mtp_aux_.markov_head_row_norm_f32[(size_t) r].data();
                        rank_best[(size_t) r]     = dsv41_markov_shard_argmax_exact(
                            base_row, head_w, head_nrm, prev_emb, emb_norm, v_sh, mrank, r * v_sh, global_lb);
                    }
                }
                const vocab_shard_top1 best = dsv41_reduce_vocab_top1(rank_best.data(), cfg_.world);
                dst_d[di]                   = best.id;
                prev                        = std::clamp(best.id, 0, std::max(0, mtp_aux_.vocab_size - 1));
            }
            int kept_k = bsz;
            out_n_drafts[bi] = kept_k;
        }
    });

    return true;
}

bool dsv41_rank_engine::propose_dspark_draft_batch(int                             n_batch,
                                                   const int *                     slot_ids,
                                                   const dsv41_safetensors_index & idx,
                                                   const int32_t *                 anchor_tokens,
                                                   const int32_t *                 anchor_pos,
                                                   const int *                     n_max_per_seq,
                                                   comm_group &                    comm,
                                                   multichip_scheduler &           sched,
                                                   int32_t * const *               out_drafts,
                                                   int32_t *                       out_n_drafts) {
    if (mp_active()) return mp_->propose_dspark_draft_batch(n_batch, slot_ids, anchor_tokens, anchor_pos, n_max_per_seq, out_drafts, out_n_drafts);
    if (n_batch >= 5 && n_batch <= DSV41_DSPARK_MTP_BATCH8_SEQS && dspark_mtp_batched8_ready()) {
        return propose_dspark_draft_batch_impl(DSV41_DSPARK_MTP_BATCH8_SEQS, n_batch, slot_ids, idx,
                                               anchor_tokens, anchor_pos, n_max_per_seq, comm, sched,
                                               out_drafts, out_n_drafts,
                                               mtp_bat8_bufs_, mtp_bat8_plans_, mtp_bat8_logits_host_);
    }
    if (n_batch >= 1 && n_batch <= DSV41_DSPARK_MTP_BATCH_SEQS && dspark_mtp_batched_ready()) {
        return propose_dspark_draft_batch_impl(DSV41_DSPARK_MTP_BATCH_SEQS, n_batch, slot_ids, idx,
                                               anchor_tokens, anchor_pos, n_max_per_seq, comm, sched,
                                               out_drafts, out_n_drafts,
                                               mtp_bat_bufs_, mtp_bat_plans_, mtp_bat_logits_host_);
    }
    if (n_batch >= 1 && n_batch <= DSV41_DSPARK_MTP_BATCH8_SEQS && dspark_mtp_batched8_ready()) {
        return propose_dspark_draft_batch_impl(DSV41_DSPARK_MTP_BATCH8_SEQS, n_batch, slot_ids, idx,
                                               anchor_tokens, anchor_pos, n_max_per_seq, comm, sched,
                                               out_drafts, out_n_drafts,
                                               mtp_bat8_bufs_, mtp_bat8_plans_, mtp_bat8_logits_host_);
    }
    return false;
}


// --- Macro-Prefill T=2048 (8x256 Attention + 1x2048 MoE + 1x C2C AllReduce) ---
bool dsv41_rank_engine::macro_prefill_2048_ready() const {
    if (mp_active()) return mp_->caps().macro_prefill_2048_ready != 0;
    if (!ready_ || (int) resolved_.size() < cfg_.world) return false;
    if (!batched_attn_carry_ready(5)) return false;  // T=256 attention_prefill_v2_opt must be ready
    for (int r = 0; r < cfg_.world; ++r) {
        if (!resolved_[(size_t) r].moe_macro_2048) return false;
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
            ls.ar_send  = mb.ar_recv.ptr;
            ls.ar_recv  = mb.ar_recv.ptr;
            ls.ar_count = (size_t) kMacroRows * (size_t) cfg_.hidden;
            if (rt_.shmem_active() && shard_world() > 1 && macro_attn_tp4_) {
                const mc_kernel_handle * k_even = resolve_neulink_add(r, kMacroRows, false);
                const mc_kernel_handle * k_odd  = resolve_neulink_add(r, kMacroRows, true);
                if (k_even && k_odd) {
                    if (!bind_neulink_add_call(r, k_even, mb.attn_full.ptr, m_full_b, ls.neulink_attn_ar) ||
                        !bind_neulink_add_call(r, k_odd,  mb.ar_recv.ptr,   m_full_b, ls.neulink_moe_ar)) {
                        std::fprintf(stderr, "[dsv41] ERROR: macro2048 neulink_add bind failed rank=%d layer=%d\n", r, l);
                        return false;
                    }
                }
            }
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
                                                              bool                  in_graph_comm) {
    if (mp_active()) return mp_->run_macro_prefill_2048_all_ranks_slot(slot_id, start_pos, emb_2048_bf16, context_len, in_graph_comm);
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
        cmeta[(size_t) c].meta = dsv41_build_batched_attn_meta(it, kChunkRows, context_len, kv_max_b, true);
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
        uint16_t * const ar_tile = mb.ar_pinned ? static_cast<uint16_t *>(mb.ar_pinned) : ar_h;
        for (int l = 0; l < DSV41_LAYERS; ++l) {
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



bool dsv41_rank_engine::run_batched_mega_mp(int                                           bank,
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
                                            std::vector<vocab_shard_top1> &               out_top1) {
    if (!mp_active()) return false;
    return mp_->run_batched_mega(bank, emb_bf16, bucket_rows, items, bucket_idx, context_len,
                                 in_graph_comm, run_tails, use_carry_pool, want_top1, seed_stages, out_top1);
}

bool dsv41_rank_engine::commit_and_propose_dspark_mp(const std::vector<dsv41_mp_commit_desc> & commits,
                                                     int                                       n_propose,
                                                     const int *                               slot_ids,
                                                     const int32_t *                           anchor_tokens,
                                                     const int32_t *                           anchor_pos,
                                                     const int *                               n_max_per_seq,
                                                     int32_t * const *                         out_drafts,
                                                     int32_t *                                 out_n_drafts) {
    if (!mp_active()) return false;
    return mp_->commit_and_propose_dspark(commits, n_propose, slot_ids, anchor_tokens, anchor_pos,
                                          n_max_per_seq, out_drafts, out_n_drafts);
}

bool dsv41_rank_engine::commit_dspark_main_x_batch_mp_worker(int                          n_commits,
                                                             const dsv41_mp_commit_desc * commits,
                                                             const uint16_t               staged_seed[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS][DSV41_HIDDEN],
                                                             float *                      shm_commit_kv,
                                                             const std::function<void()> & barrier) {
    if (!ready_ || !mtp_aux_.loaded || !commits || n_commits <= 0 || !shm_commit_kv) return false;
    const size_t h     = (size_t) cfg_.hidden;
    const int    gr    = shard_rank(0);
    const int    sh_w  = shard_world();

    int total_rows = 0;
    int max_pos    = 4096;
    std::array<int, DSV41_MAX_SLOTS> row_base{};
    const int nc = std::min<int>(n_commits, DSV41_MAX_SLOTS);
    for (int ci = 0; ci < nc; ++ci) {
        row_base[(size_t) ci] = total_rows;
        const int nr = std::clamp(commits[ci].n_acc, 0, DSV41_DSPARK_MTP_ROWS);
        total_rows += nr;
        max_pos = std::max(max_pos, commits[ci].accept_start_pos + nr + 64);
    }
    if (total_rows <= 0) return true;
    if (total_rows > DSV41_MP_MAX_SEED_ROWS) {
        // Fallback per-commit if total exceeds SHM staging rows
        for (int ci = 0; ci < nc; ++ci) {
            const int sl = std::clamp(commits[ci].slot_id, 0, DSV41_MAX_SLOTS - 1);
            const int nr = std::clamp(commits[ci].n_acc, 0, DSV41_DSPARK_MTP_ROWS);
            if (nr > 0 && !commit_dspark_main_x_host_mp_worker(sl, staged_seed[sl][0], nr,
                                                               commits[ci].accept_start_pos, shm_commit_kv, barrier)) {
                return false;
            }
        }
        return true;
    }

    ensure_rope_tables(max_pos);
    mtp_commit_f32_.resize((size_t) total_rows * h);
    for (int ci = 0; ci < nc; ++ci) {
        const int sl = std::clamp(commits[ci].slot_id, 0, DSV41_MAX_SLOTS - 1);
        const int nr = std::clamp(commits[ci].n_acc, 0, DSV41_DSPARK_MTP_ROWS);
        const uint16_t * src = staged_seed[sl][0];
        float *          dst = mtp_commit_f32_.data() + (size_t) row_base[(size_t) ci] * h;
        const size_t     n   = (size_t) nr * h;
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
    }

    const int chunk = 512 / std::max(1, sh_w);
    const int c_beg = gr * chunk;
    const int c_end = (gr + 1 == sh_w) ? 512 : c_beg + chunk;
    for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
        const float * wkv    = mtp_aux_.stage_wkv_f32[(size_t) st].data();
        float *       kv_st  = shm_commit_kv + (size_t) st * (size_t) total_rows * 512u;
        for (int c = c_beg; c < c_end; ++c) {
            const float * w_c = wkv + (size_t) c * h;
            int r = 0;
            for (; r + 4 <= total_rows; r += 4) {
                float out4[4];
                dsv41_dot4_f32(mtp_commit_f32_.data() + (size_t) (r + 0) * h,
                               mtp_commit_f32_.data() + (size_t) (r + 1) * h,
                               mtp_commit_f32_.data() + (size_t) (r + 2) * h,
                               mtp_commit_f32_.data() + (size_t) (r + 3) * h,
                               w_c, (int) h, out4);
                kv_st[(size_t) (r + 0) * 512u + (size_t) c] = out4[0];
                kv_st[(size_t) (r + 1) * 512u + (size_t) c] = out4[1];
                kv_st[(size_t) (r + 2) * 512u + (size_t) c] = out4[2];
                kv_st[(size_t) (r + 3) * 512u + (size_t) c] = out4[3];
            }
            for (; r < total_rows; ++r) {
                kv_st[(size_t) r * 512u + (size_t) c] = dsv41_dot_f32(mtp_commit_f32_.data() + (size_t) r * h, w_c, (int) h);
            }
        }
    }
    if (barrier) barrier();

    for (int ci = 0; ci < nc; ++ci) {
        const int sl   = std::clamp(commits[ci].slot_id, 0, DSV41_MAX_SLOTS - 1);
        const int nr   = std::clamp(commits[ci].n_acc, 0, DSV41_DSPARK_MTP_ROWS);
        const int apos = commits[ci].accept_start_pos;
        const int r0   = row_base[(size_t) ci];
        auto &    wpos = mtp_win_pos_host_[(size_t) sl];
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            const float * kvn = mtp_aux_.stage_kvn_f32[(size_t) st].data();
            auto &        wk  = mtp_win_kv_host_[(size_t) sl][(size_t) st];
            auto &        wv  = mtp_win_val_host_[(size_t) sl][(size_t) st];
            for (int i = 0; i < nr; ++i) {
                const float * kv  = shm_commit_kv + ((size_t) st * (size_t) total_rows + (size_t) (r0 + i)) * 512u;
                double        ssq = 0.0;
                for (int c = 0; c < 512; ++c) ssq += (double) kv[c] * (double) kv[c];
                const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ssq / 512.0) + 1e-20f);
                const int   pos_i   = std::clamp(apos + i, 0, rope_max_pos_ - 1);
                const int   wslot   = (apos + i) % DSV41_DSPARK_WIN_SIZE;
                uint16_t *  dst     = wk.data() + (size_t) wslot * 512u;
                for (int c = 0; c < 448; ++c) {
                    dst[c] = f32_to_bf16(kv[c] * inv_rms * kvn[c]);
                }
                const float * cos_r = rope_cos_tbl_[0].data() + (size_t) pos_i * 32u;
                const float * sin_r = rope_sin_tbl_[0].data() + (size_t) pos_i * 32u;
                for (int d = 0; d < 32; ++d) {
                    const float x0       = bf16_to_f32(f32_to_bf16(kv[448 + 2 * d]     * inv_rms * kvn[448 + 2 * d]));
                    const float x1       = bf16_to_f32(f32_to_bf16(kv[448 + 2 * d + 1] * inv_rms * kvn[448 + 2 * d + 1]));
                    dst[448 + 2 * d]     = f32_to_bf16(x0 * cos_r[d] - x1 * sin_r[d]);
                    dst[448 + 2 * d + 1] = f32_to_bf16(x0 * sin_r[d] + x1 * cos_r[d]);
                }
                wv[(size_t) wslot] = 1u;
                if (st == 0) wpos[(size_t) wslot] = apos + i;
            }
        }
    }
    return true;
}

bool dsv41_rank_engine::commit_dspark_main_x_host_mp_worker(int                           slot_id,
                                                            const uint16_t *              main_x_bf16,
                                                            int                           n_acc,
                                                            int                           accept_start_pos,
                                                            float *                       shm_commit_kv,
                                                            const std::function<void()> & barrier) {
    if (!ready_ || !mtp_aux_.loaded || !main_x_bf16 || n_acc <= 0 || !shm_commit_kv) return false;
    if (n_acc > DSV41_MP_MAX_SEED_ROWS) {
        return commit_dspark_main_x_host(slot_id, main_x_bf16, n_acc, accept_start_pos, nullptr);
    }
    const int    sl    = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    const size_t h     = (size_t) cfg_.hidden;
    const int    gr    = shard_rank(0);
    const int    sh_w  = shard_world();

    mtp_commit_f32_.resize((size_t) n_acc * h);
    for (size_t i = 0; i < mtp_commit_f32_.size(); ++i) mtp_commit_f32_[i] = bf16_to_f32(main_x_bf16[i]);

    ensure_rope_tables(std::max(4096, accept_start_pos + n_acc + 64));

    const int chunk = 512 / std::max(1, sh_w);
    const int c_beg = gr * chunk;
    const int c_end = (gr + 1 == sh_w) ? 512 : c_beg + chunk;
    for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
        const float * wkv = mtp_aux_.stage_wkv_f32[(size_t) st].data();
        for (int i = 0; i < n_acc; ++i) {
            const float * xrow = mtp_commit_f32_.data() + (size_t) i * h;
            float *       kv   = shm_commit_kv + ((size_t) st * (size_t) n_acc + (size_t) i) * 512u;
            for (int c = c_beg; c < c_end; ++c) {
                kv[c] = dsv41_dot_f32(xrow, wkv + (size_t) c * h, (int) h);
            }
        }
    }
    if (barrier) barrier();

    auto & wpos = mtp_win_pos_host_[(size_t) sl];
    for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
        const float * kvn = mtp_aux_.stage_kvn_f32[(size_t) st].data();
        auto &        wk  = mtp_win_kv_host_[(size_t) sl][(size_t) st];
        auto &        wv  = mtp_win_val_host_[(size_t) sl][(size_t) st];
        for (int i = 0; i < n_acc; ++i) {
            const float * kv  = shm_commit_kv + ((size_t) st * (size_t) n_acc + (size_t) i) * 512u;
            double        ssq = 0.0;
            for (int c = 0; c < 512; ++c) ssq += (double) kv[c] * (double) kv[c];
            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ssq / 512.0) + 1e-20f);
            const int   pos_i   = std::clamp(accept_start_pos + i, 0, rope_max_pos_ - 1);
            const int   wslot   = (accept_start_pos + i) % DSV41_DSPARK_WIN_SIZE;
            uint16_t *  dst     = wk.data() + (size_t) wslot * 512u;
            for (int c = 0; c < 448; ++c) {
                dst[c] = f32_to_bf16(kv[c] * inv_rms * kvn[c]);
            }
            const float * cos_r = rope_cos_tbl_[0].data() + (size_t) pos_i * 32u;
            const float * sin_r = rope_sin_tbl_[0].data() + (size_t) pos_i * 32u;
            for (int d = 0; d < 32; ++d) {
                const float x0       = bf16_to_f32(f32_to_bf16(kv[448 + 2 * d]     * inv_rms * kvn[448 + 2 * d]));
                const float x1       = bf16_to_f32(f32_to_bf16(kv[448 + 2 * d + 1] * inv_rms * kvn[448 + 2 * d + 1]));
                dst[448 + 2 * d]     = f32_to_bf16(x0 * cos_r[d] - x1 * sin_r[d]);
                dst[448 + 2 * d + 1] = f32_to_bf16(x0 * sin_r[d] + x1 * cos_r[d]);
            }
            wv[(size_t) wslot] = 1u;
            if (st == 0) wpos[(size_t) wslot] = accept_start_pos + i;
        }
    }
    return true;
}

bool dsv41_rank_engine::commit_dspark_main_x_mp_worker(int                           slot_id,
                                                       int                           src_bank,
                                                       int                           row_start,
                                                       int                           n_acc,
                                                       int                           accept_start_pos,
                                                       float *                       shm_commit_kv,
                                                       const std::function<void()> & barrier) {
    if (!dspark_mtp_ready() || n_acc <= 0) return false;
    const int bank = std::clamp(src_bank, 0, DSV41_SHARED_BANK);
    auto &    b0   = bufs_[(size_t) bank][0];
    if (!b0.dspark_seed.ptr || row_start < 0 || row_start + n_acc > b0.cap_rows) return false;
    const size_t h      = (size_t) cfg_.hidden;
    const size_t nbytes = (size_t) n_acc * h * sizeof(uint16_t);
    mtp_commit_bf16_.resize((size_t) n_acc * h);
    if (rt_.kind() == mc_backend_kind::HOST_SIM) {
        std::memcpy(mtp_commit_bf16_.data(),
                    static_cast<const uint8_t *>(b0.dspark_seed.ptr) + (size_t) row_start * h * sizeof(uint16_t),
                    nbytes);
    } else if (!rt_.memcpy_d2h(0, mtp_commit_bf16_.data(),
                               static_cast<const uint8_t *>(b0.dspark_seed.ptr) + (size_t) row_start * h * sizeof(uint16_t),
                               nbytes, false)) {
        return false;
    }
    return commit_dspark_main_x_host_mp_worker(slot_id, mtp_commit_bf16_.data(), n_acc, accept_start_pos, shm_commit_kv, barrier);
}

int dsv41_rank_engine::propose_dspark_draft_mp_worker(int                             slot_id,
                                                      const dsv41_safetensors_index & idx,
                                                      int32_t                         anchor_token,
                                                      int32_t                         anchor_pos,
                                                      int                             n_max,
                                                      comm_group &                    comm,
                                                      multichip_scheduler &           sched,
                                                      float *                         shm_lb_row,
                                                      vocab_shard_top1 *              shm_best_row,
                                                      const std::function<void()> &   barrier,
                                                      int32_t *                       out_drafts) {
    (void) comm;
    (void) sched;
    if (!dspark_mtp_ready() || !out_drafts || n_max <= 0 || !idx.loaded()) return 0;
    const int  sl         = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    const int  block_size = std::clamp(n_max, 1, DSV41_DSPARK_BLOCK_SIZE);
    const int  rows       = mtp_plans_[0].mtp_rows;
    const bool fused_mtp  = mtp_plans_[0].uses_fused_layer;
    const int  gr         = shard_rank(0);
    const int  sh_w       = shard_world();

    if (mtp_noise_emb_bf16_.size() != (size_t) DSV41_HIDDEN) {
        int32_t nid = DSV41_DSPARK_NOISE_ID;
        mtp_noise_emb_bf16_.assign((size_t) DSV41_HIDDEN, 0);
        if (!idx.pread_embedding_rows_bf16("embed.weight", &nid, 1, cfg_.hidden, mtp_noise_emb_bf16_.data()) &&
            !idx.pread_embedding_rows_bf16("model.embed_tokens.weight", &nid, 1, cfg_.hidden, mtp_noise_emb_bf16_.data())) {
            mtp_noise_emb_bf16_.clear();
            return 0;
        }
    }
    int32_t anchor_clamped = std::max(0, anchor_token);
    uint16_t anchor_emb_row[DSV41_HIDDEN];
    if (!idx.pread_embedding_rows_bf16("embed.weight", &anchor_clamped, 1, cfg_.hidden, anchor_emb_row) &&
        !idx.pread_embedding_rows_bf16("model.embed_tokens.weight", &anchor_clamped, 1, cfg_.hidden, anchor_emb_row)) {
        return 0;
    }

    auto & res4       = mtp_res4_scratch_;
    auto & l00_branch = mtp_l00_branch_scratch_;
    auto & l00_post   = mtp_l00_post_scratch_;
    auto & l00_pre    = mtp_l00_pre_scratch_;
    auto & l00_comb   = mtp_l00_comb_scratch_;
    auto & vmask      = mtp_vmask_scratch_;
    auto & hcos       = mtp_hcos_scratch_;
    auto & hsin       = mtp_hsin_scratch_;

    res4.resize((size_t) rows * DSV41_HC_STREAMS * DSV41_HIDDEN);
    for (int t = 0; t < rows; ++t) {
        const uint16_t * src = (t == 0) ? anchor_emb_row : mtp_noise_emb_bf16_.data();
        for (int s = 0; s < DSV41_HC_STREAMS; ++s) {
            std::memcpy(res4.data() + ((size_t) t * DSV41_HC_STREAMS + (size_t) s) * DSV41_HIDDEN,
                        src, (size_t) DSV41_HIDDEN * sizeof(uint16_t));
        }
    }
    const bool need_l00_init = (l00_branch.size() != (size_t) rows * DSV41_HIDDEN);
    if (need_l00_init) {
        l00_branch.assign((size_t) rows * DSV41_HIDDEN, 0);
        l00_post.assign((size_t) rows * DSV41_HC_STREAMS, 0.0f);
        l00_pre.assign((size_t) rows * DSV41_HC_STREAMS, 0.0f);
        l00_comb.assign((size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
        for (int t = 0; t < rows; ++t) {
            l00_pre[(size_t) t * DSV41_HC_STREAMS] = 1.0f;
            for (int d = 0; d < DSV41_HC_STREAMS; ++d) {
                l00_comb[((size_t) t * DSV41_HC_STREAMS + (size_t) d) * DSV41_HC_STREAMS + (size_t) d] = 1.0f;
            }
        }
    }
    vmask.resize((size_t) rows);
    for (int t = 0; t < rows; ++t) vmask[(size_t) t] = (t < block_size) ? 1u : 0u;
    const int max_p = std::max(0, anchor_pos) + rows + 16;
    ensure_rope_tables(max_p);
    hcos.resize((size_t) rows * 32u);
    hsin.resize((size_t) rows * 32u);
    for (int t = 0; t < rows; ++t) {
        const int p = std::clamp(std::max(0, anchor_pos) + t, 0, rope_max_pos_ - 1);
        std::memcpy(hcos.data() + (size_t) t * 32u, rope_cos_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
        std::memcpy(hsin.data() + (size_t) t * 32u, rope_sin_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
    }

    rt_.bind_thread(0);
    auto &       mb   = mtp_bufs_[0];
    const auto & plan = mtp_plans_[0];
    const size_t copy_elems = (size_t) block_size * (size_t) mtp_aux_.vocab_shard;
    const auto il_solo = dsv41_mtp_input_slab_layout::make(rows, 1, cfg_.hidden);
    bool h2d_ok = true;
    if (mb.input_slab.ptr && mb.input_slab.bytes >= il_solo.total_bytes &&
        mb.pinned_input && mb.pinned_input_bytes >= il_solo.total_bytes) {
        uint8_t * sh = static_cast<uint8_t *>(mb.pinned_input);
        std::memcpy(sh + il_solo.residual,   res4.data(),  res4.size() * sizeof(uint16_t));
        std::memcpy(sh + il_solo.valid_mask, vmask.data(), vmask.size());
        std::memcpy(sh + il_solo.cos,        hcos.data(),  hcos.size() * sizeof(float));
        std::memcpy(sh + il_solo.sin,        hsin.data(),  hsin.size() * sizeof(float));
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            const auto & wk = mtp_win_kv_host_[(size_t) sl][(size_t) st];
            const auto & wv = mtp_win_val_host_[(size_t) sl][(size_t) st];
            std::memcpy(sh + il_solo.window_kv[st],    wk.data(), wk.size() * sizeof(uint16_t));
            std::memcpy(sh + il_solo.window_valid[st], wv.data(), wv.size());
        }
        h2d_ok = rt_.memcpy_h2d(0, mb.input_slab.ptr, sh, il_solo.total_bytes, false);
        if (h2d_ok && !fused_mtp) {
            h2d_ok = rt_.memcpy_h2d(0, mb.ar_recv.ptr,    l00_branch.data(), l00_branch.size() * sizeof(uint16_t), cfg_.async_stream) &&
                     rt_.memcpy_h2d(0, mb.mhc_post_a.ptr, l00_post.data(),   l00_post.size() * sizeof(float), cfg_.async_stream) &&
                     rt_.memcpy_h2d(0, mb.mhc_pre_a.ptr,  l00_pre.data(),    l00_pre.size() * sizeof(float), cfg_.async_stream) &&
                     rt_.memcpy_h2d(0, mb.mhc_comb_a.ptr, l00_comb.data(),   l00_comb.size() * sizeof(float), cfg_.async_stream);
        }
    } else {
        h2d_ok = rt_.memcpy_h2d(0, mb.residual.ptr, res4.data(), res4.size() * sizeof(uint16_t), cfg_.async_stream) &&
                 rt_.memcpy_h2d(0, mb.cos.ptr,      hcos.data(), hcos.size() * sizeof(float), cfg_.async_stream) &&
                 rt_.memcpy_h2d(0, mb.sin.ptr,      hsin.data(), hsin.size() * sizeof(float), cfg_.async_stream);
        if (h2d_ok && !fused_mtp) {
            h2d_ok = rt_.memcpy_h2d(0, mb.ar_recv.ptr,    l00_branch.data(), l00_branch.size() * sizeof(uint16_t), cfg_.async_stream) &&
                     rt_.memcpy_h2d(0, mb.mhc_post_a.ptr, l00_post.data(),   l00_post.size() * sizeof(float), cfg_.async_stream) &&
                     rt_.memcpy_h2d(0, mb.mhc_pre_a.ptr,  l00_pre.data(),    l00_pre.size() * sizeof(float), cfg_.async_stream) &&
                     rt_.memcpy_h2d(0, mb.mhc_comb_a.ptr, l00_comb.data(),   l00_comb.size() * sizeof(float), cfg_.async_stream) &&
                     rt_.memcpy_h2d(0, mb.valid_mask.ptr, vmask.data(),      vmask.size(), cfg_.async_stream);
        }
        for (int st = 0; h2d_ok && st < DSV41_DSPARK_MTP_STAGES; ++st) {
            const auto & wk = mtp_win_kv_host_[(size_t) sl][(size_t) st];
            const auto & wv = mtp_win_val_host_[(size_t) sl][(size_t) st];
            h2d_ok = rt_.memcpy_h2d(0, mb.window_kv[(size_t) st].ptr, wk.data(), wk.size() * sizeof(uint16_t), cfg_.async_stream) &&
                     rt_.memcpy_h2d(0, mb.window_valid[(size_t) st].ptr, wv.data(), wv.size(), cfg_.async_stream);
        }
    }
    if (!h2d_ok) return 0;

    for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
        const auto & layer = plan.stages[(size_t) st];
        if (layer.fused_layer.handle) {
            if (!rt_.execute_raw(*layer.fused_layer.handle, layer.fused_layer.group,
                                 layer.fused_layer.inputs.data(), layer.fused_layer.inputs.size(),
                                 layer.fused_layer.outputs.data(), layer.fused_layer.outputs.size(), cfg_.async_stream)) {
                return 0;
            }
            continue;
        }
        if (!rt_.execute_raw(*layer.attn.handle, layer.attn.group,
                             layer.attn.inputs.data(), layer.attn.inputs.size(),
                             layer.attn.outputs.data(), layer.attn.outputs.size(), cfg_.async_stream)) {
            return 0;
        }
        if (sh_w > 1 && layer.attn_ar_count > 0 && layer.attn_ar_send && layer.attn_ar_recv) {
            if (layer.neulink_attn_ar.handle) {
                if (!rt_.execute_raw(*layer.neulink_attn_ar.handle, layer.neulink_attn_ar.group,
                                     layer.neulink_attn_ar.inputs.data(), layer.neulink_attn_ar.inputs.size(),
                                     layer.neulink_attn_ar.outputs.data(), layer.neulink_attn_ar.outputs.size(),
                                     cfg_.async_stream)) {
                    return 0;
                }
            } else if (!rt_.ccl_allreduce_bf16(0, layer.attn_ar_send, layer.attn_ar_recv, layer.attn_ar_count, false)) {
                return 0;
            }
        }
        if (!rt_.execute_raw(*layer.moe.handle, layer.moe.group,
                             layer.moe.inputs.data(), layer.moe.inputs.size(),
                             layer.moe.outputs.data(), layer.moe.outputs.size(), cfg_.async_stream)) {
            return 0;
        }
        if (sh_w > 1 && layer.ar_count > 0 && layer.ar_send && layer.ar_recv) {
            if (layer.neulink_moe_ar.handle) {
                if (!rt_.execute_raw(*layer.neulink_moe_ar.handle, layer.neulink_moe_ar.group,
                                     layer.neulink_moe_ar.inputs.data(), layer.neulink_moe_ar.inputs.size(),
                                     layer.neulink_moe_ar.outputs.data(), layer.neulink_moe_ar.outputs.size(),
                                     cfg_.async_stream)) {
                    return 0;
                }
            } else if (!rt_.ccl_allreduce_bf16(0, layer.ar_send, layer.ar_recv, layer.ar_count, false)) {
                return 0;
            }
        }
    }
    if (!rt_.execute_raw(*plan.head.handle, plan.head.group,
                         plan.head.inputs.data(), plan.head.inputs.size(),
                         plan.head.outputs.data(), plan.head.outputs.size(), cfg_.async_stream)) {
        return 0;
    }
    rt_.sync(0);
    if (!rt_.memcpy_d2h(0, mtp_logits_host_[0].data(), mb.logits_out.ptr,
                        copy_elems * sizeof(uint16_t), false)) {
        return 0;
    }

    const int     v_sh    = mtp_aux_.vocab_shard;
    const int     mrank   = mtp_aux_.markov_rank;
    const float * emb_tb  = mtp_aux_.markov_embed_f32.data();
    const float * head_w  = mtp_aux_.markov_head_shard_f32[0].data();
    const float * head_nm = mtp_aux_.markov_head_row_norm_f32[0].data();
    int32_t       prev_t  = std::clamp(anchor_token, 0, std::max(0, mtp_aux_.vocab_size - 1));

    const int  topk_tot  = 1024;
    const int  topk_rank = topk_tot > 0 ? std::max(32, (topk_tot + sh_w - 1) / std::max(1, sh_w)) : 0;
    for (int di = 0; di < block_size; ++di) {
        const float *    prev_emb = emb_tb + (size_t) prev_t * (size_t) mrank;
        const uint16_t * br       = mtp_logits_host_[0].data() + (size_t) di * (size_t) v_sh;
        if (topk_rank > 0) {
            shm_best_row[gr] = dsv41_markov_shard_argmax_topk(
                br, head_w, prev_emb, v_sh, mrank, gr * v_sh, topk_rank);
            barrier();
        } else {
            const float emb_norm = std::sqrt(std::max(0.0f, dsv41_dot_f32(prev_emb, prev_emb, mrank)));
            int   j0 = 0;
            float b0 = bf16_to_f32(br[0]);
            for (int j = 1; j < v_sh; ++j) {
                const float b = bf16_to_f32(br[j]);
                if (b > b0) { b0 = b; j0 = j; }
            }
            shm_lb_row[gr] = b0 + dsv41_dot_f32(head_w + (size_t) j0 * (size_t) mrank, prev_emb, mrank);
            barrier();
            float global_lb = -1e38f;
            for (int r = 0; r < sh_w; ++r) {
                if (shm_lb_row[r] > global_lb) global_lb = shm_lb_row[r];
            }
            shm_best_row[gr] = dsv41_markov_shard_argmax_exact(
                br, head_w, head_nm, prev_emb, emb_norm, v_sh, mrank, gr * v_sh, global_lb);
            barrier();
        }
        const vocab_shard_top1 best = dsv41_reduce_vocab_top1(shm_best_row, sh_w);
        if (gr == 0) out_drafts[di] = best.id;
        prev_t = std::clamp(best.id, 0, std::max(0, mtp_aux_.vocab_size - 1));
        if (di + 1 < block_size) barrier();
    }
    return block_size;
}

bool dsv41_rank_engine::propose_dspark_draft_batch_mp_worker(int                             n_batch,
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
                                                             int32_t *                       out_n_drafts) {
    (void) comm;
    (void) sched;
    const bool use8 = (n_batch > DSV41_DSPARK_MTP_BATCH_SEQS && dspark_mtp_batched8_ready());
    const int  max_seqs = use8 ? DSV41_DSPARK_MTP_BATCH8_SEQS : DSV41_DSPARK_MTP_BATCH_SEQS;
    auto &     bufs_vec = use8 ? mtp_bat8_bufs_ : mtp_bat_bufs_;
    auto &     plans_vec = use8 ? mtp_bat8_plans_ : mtp_bat_plans_;
    auto &     logits_host_vec = use8 ? mtp_bat8_logits_host_ : mtp_bat_logits_host_;
    if (n_batch <= 0 || n_batch > max_seqs || plans_vec.empty() || !plans_vec[0].ready || !idx.loaded()) {
        // Fallback to sequential solo MP worker calls
        for (int bi = 0; bi < n_batch; ++bi) {
            const int got = propose_dspark_draft_mp_worker(
                slot_ids[bi], idx, anchor_tokens[bi], anchor_pos[bi], n_max_per_seq[bi],
                comm, sched, shm_lb[bi], shm_best[bi], barrier, out_drafts[bi]);
            if (shard_rank(0) == 0) out_n_drafts[bi] = got;
        }
        return true;
    }

    const int rps      = (plans_vec[0].mtp_rows > 0) ? plans_vec[0].mtp_rows : DSV41_DSPARK_MTP_ROWS;
    const int rows_tot = max_seqs * rps;
    const int gr       = shard_rank(0);
    const int sh_w     = shard_world();

    if (mtp_noise_emb_bf16_.size() != (size_t) DSV41_HIDDEN) {
        int32_t nid = DSV41_DSPARK_NOISE_ID;
        mtp_noise_emb_bf16_.assign((size_t) DSV41_HIDDEN, 0);
        if (!idx.pread_embedding_rows_bf16("embed.weight", &nid, 1, cfg_.hidden, mtp_noise_emb_bf16_.data()) &&
            !idx.pread_embedding_rows_bf16("model.embed_tokens.weight", &nid, 1, cfg_.hidden, mtp_noise_emb_bf16_.data())) {
            mtp_noise_emb_bf16_.clear();
            return false;
        }
    }
    std::array<int, DSV41_MAX_SLOTS>     slots{};
    std::array<int, DSV41_MAX_SLOTS>     block_sizes{};
    std::array<int32_t, DSV41_MAX_SLOTS> anch_ids{};
    int max_p = 16;
    for (int bi = 0; bi < n_batch; ++bi) {
        slots[(size_t) bi]       = std::clamp(slot_ids[bi], 0, DSV41_MAX_SLOTS - 1);
        block_sizes[(size_t) bi] = std::clamp(n_max_per_seq[bi], 1, DSV41_DSPARK_BLOCK_SIZE);
        anch_ids[(size_t) bi]    = std::max(0, anchor_tokens[bi]);
        max_p = std::max(max_p, std::max(0, anchor_pos[bi]) + rps + 16);
    }

    std::vector<uint16_t> anch_embs((size_t) n_batch * DSV41_HIDDEN, 0);
    if (!idx.pread_embedding_rows_bf16("embed.weight", anch_ids.data(), n_batch, cfg_.hidden, anch_embs.data()) &&
        !idx.pread_embedding_rows_bf16("model.embed_tokens.weight", anch_ids.data(), n_batch, cfg_.hidden, anch_embs.data())) {
        return false;
    }

    auto & res4         = mtp_res4_scratch_;
    auto & l00_branch   = mtp_l00_branch_scratch_;
    auto & l00_post     = mtp_l00_post_scratch_;
    auto & l00_pre      = mtp_l00_pre_scratch_;
    auto & l00_comb     = mtp_l00_comb_scratch_;
    auto & vmask        = mtp_vmask_scratch_;
    auto & hcos         = mtp_hcos_scratch_;
    auto & hsin         = mtp_hsin_scratch_;
    auto & win_kv_pack  = mtp_win_kv_pack_scratch_;
    auto & win_val_pack = mtp_win_val_pack_scratch_;

    res4.resize((size_t) rows_tot * DSV41_HC_STREAMS * DSV41_HIDDEN);
    for (int bi = 0; bi < max_seqs; ++bi) {
        for (int t = 0; t < rps; ++t) {
            const int row = bi * rps + t;
            const uint16_t * src = (bi < n_batch && t == 0)
                ? (anch_embs.data() + (size_t) bi * DSV41_HIDDEN)
                : mtp_noise_emb_bf16_.data();
            for (int s = 0; s < DSV41_HC_STREAMS; ++s) {
                std::memcpy(res4.data() + ((size_t) row * DSV41_HC_STREAMS + (size_t) s) * DSV41_HIDDEN,
                            src, (size_t) DSV41_HIDDEN * sizeof(uint16_t));
            }
        }
    }
    (void) l00_branch; (void) l00_post; (void) l00_pre; (void) l00_comb;
    vmask.assign((size_t) rows_tot, 0u);
    for (int bi = 0; bi < n_batch; ++bi) {
        for (int t = 0; t < block_sizes[(size_t) bi]; ++t) {
            vmask[(size_t) (bi * rps + t)] = 1u;
        }
    }
    ensure_rope_tables(max_p);
    hcos.assign((size_t) rows_tot * 32u, 0.0f);
    hsin.assign((size_t) rows_tot * 32u, 0.0f);
    for (int bi = 0; bi < n_batch; ++bi) {
        for (int t = 0; t < rps; ++t) {
            const int row = bi * rps + t;
            const int p   = std::clamp(std::max(0, anchor_pos[bi]) + t, 0, rope_max_pos_ - 1);
            std::memcpy(hcos.data() + (size_t) row * 32u, rope_cos_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
            std::memcpy(hsin.data() + (size_t) row * 32u, rope_sin_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
        }
    }
    for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
        win_kv_pack[(size_t) st].assign((size_t) max_seqs * DSV41_DSPARK_WIN_SIZE * 512u, 0);
        win_val_pack[(size_t) st].assign((size_t) max_seqs * DSV41_DSPARK_WIN_SIZE, 0u);
        for (int bi = 0; bi < n_batch; ++bi) {
            const int    sl = slots[(size_t) bi];
            const auto & wk = mtp_win_kv_host_[(size_t) sl][(size_t) st];
            const auto & wv = mtp_win_val_host_[(size_t) sl][(size_t) st];
            std::memcpy(win_kv_pack[(size_t) st].data() + (size_t) bi * DSV41_DSPARK_WIN_SIZE * 512u,
                        wk.data(), wk.size() * sizeof(uint16_t));
            std::memcpy(win_val_pack[(size_t) st].data() + (size_t) bi * DSV41_DSPARK_WIN_SIZE,
                        wv.data(), wv.size());
        }
    }

    rt_.bind_thread(0);
    auto &       mb   = bufs_vec[0];
    const auto & plan = plans_vec[0];
    const size_t copy_elems = (size_t) n_batch * (size_t) rps * (size_t) mtp_aux_.vocab_shard;
    const auto il_bat = dsv41_mtp_input_slab_layout::make(rows_tot, max_seqs, cfg_.hidden);
    if (mb.input_slab.ptr && mb.input_slab.bytes >= il_bat.total_bytes &&
        mb.pinned_input && mb.pinned_input_bytes >= il_bat.total_bytes) {
        uint8_t * sh = static_cast<uint8_t *>(mb.pinned_input);
        std::memcpy(sh + il_bat.residual,   res4.data(),  res4.size() * sizeof(uint16_t));
        std::memcpy(sh + il_bat.valid_mask, vmask.data(), vmask.size());
        std::memcpy(sh + il_bat.cos,        hcos.data(),  hcos.size() * sizeof(float));
        std::memcpy(sh + il_bat.sin,        hsin.data(),  hsin.size() * sizeof(float));
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            std::memcpy(sh + il_bat.window_kv[st],    win_kv_pack[(size_t) st].data(), win_kv_pack[(size_t) st].size() * sizeof(uint16_t));
            std::memcpy(sh + il_bat.window_valid[st], win_val_pack[(size_t) st].data(), win_val_pack[(size_t) st].size());
        }
        if (!rt_.memcpy_h2d(0, mb.input_slab.ptr, sh, il_bat.total_bytes, false)) {
            return false;
        }
    } else {
        if (!rt_.memcpy_h2d(0, mb.residual.ptr,   res4.data(),  res4.size() * sizeof(uint16_t), cfg_.async_stream) ||
            !rt_.memcpy_h2d(0, mb.valid_mask.ptr, vmask.data(), vmask.size(), cfg_.async_stream) ||
            !rt_.memcpy_h2d(0, mb.cos.ptr,        hcos.data(),  hcos.size() * sizeof(float), cfg_.async_stream) ||
            !rt_.memcpy_h2d(0, mb.sin.ptr,        hsin.data(),  hsin.size() * sizeof(float), cfg_.async_stream)) {
            return false;
        }
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            if (!rt_.memcpy_h2d(0, mb.window_kv[(size_t) st].ptr, win_kv_pack[(size_t) st].data(),
                                win_kv_pack[(size_t) st].size() * sizeof(uint16_t), cfg_.async_stream) ||
                !rt_.memcpy_h2d(0, mb.window_valid[(size_t) st].ptr, win_val_pack[(size_t) st].data(),
                                win_val_pack[(size_t) st].size(), cfg_.async_stream)) {
                return false;
            }
        }
    }

    for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
        const auto & layer = plan.stages[(size_t) st];
        if (layer.fused_layer.handle) {
            if (!rt_.execute_raw(*layer.fused_layer.handle, layer.fused_layer.group,
                                 layer.fused_layer.inputs.data(), layer.fused_layer.inputs.size(),
                                 layer.fused_layer.outputs.data(), layer.fused_layer.outputs.size(),
                                 cfg_.async_stream)) {
                return false;
            }
            continue;
        }
        if (!rt_.execute_raw(*layer.attn.handle, layer.attn.group,
                             layer.attn.inputs.data(), layer.attn.inputs.size(),
                             layer.attn.outputs.data(), layer.attn.outputs.size(), cfg_.async_stream)) {
            return false;
        }
        if (sh_w > 1 && layer.attn_ar_count > 0 && layer.attn_ar_send && layer.attn_ar_recv) {
            if (layer.neulink_attn_ar.handle) {
                if (!rt_.execute_raw(*layer.neulink_attn_ar.handle, layer.neulink_attn_ar.group,
                                     layer.neulink_attn_ar.inputs.data(), layer.neulink_attn_ar.inputs.size(),
                                     layer.neulink_attn_ar.outputs.data(), layer.neulink_attn_ar.outputs.size(),
                                     cfg_.async_stream)) {
                    return false;
                }
            } else if (!rt_.ccl_allreduce_bf16(0, layer.attn_ar_send, layer.attn_ar_recv, layer.attn_ar_count, false)) {
                return false;
            }
        }
        if (!rt_.execute_raw(*layer.moe.handle, layer.moe.group,
                             layer.moe.inputs.data(), layer.moe.inputs.size(),
                             layer.moe.outputs.data(), layer.moe.outputs.size(), cfg_.async_stream)) {
            return false;
        }
        if (sh_w > 1 && layer.ar_count > 0 && layer.ar_send && layer.ar_recv) {
            if (layer.neulink_moe_ar.handle) {
                if (!rt_.execute_raw(*layer.neulink_moe_ar.handle, layer.neulink_moe_ar.group,
                                     layer.neulink_moe_ar.inputs.data(), layer.neulink_moe_ar.inputs.size(),
                                     layer.neulink_moe_ar.outputs.data(), layer.neulink_moe_ar.outputs.size(),
                                     cfg_.async_stream)) {
                    return false;
                }
            } else if (!rt_.ccl_allreduce_bf16(0, layer.ar_send, layer.ar_recv, layer.ar_count, false)) {
                return false;
            }
        }
    }
    if (!rt_.execute_raw(*plan.head.handle, plan.head.group,
                         plan.head.inputs.data(), plan.head.inputs.size(),
                         plan.head.outputs.data(), plan.head.outputs.size(), cfg_.async_stream)) {
        return false;
    }
    rt_.sync(0);
    if (!rt_.memcpy_d2h(0, logits_host_vec[0].data(), mb.logits_out.ptr,
                        copy_elems * sizeof(uint16_t), false)) {
        return false;
    }

    const int     v_sh    = mtp_aux_.vocab_shard;
    const int     mrank   = mtp_aux_.markov_rank;
    const float * emb_tb  = mtp_aux_.markov_embed_f32.data();
    const float * head_w  = mtp_aux_.markov_head_shard_f32[0].data();
    const float * head_nm = mtp_aux_.markov_head_row_norm_f32[0].data();

    int max_bsz = 0;
    std::array<int32_t, DSV41_MAX_SLOTS> prev_t{};
    for (int bi = 0; bi < n_batch; ++bi) {
        max_bsz = std::max(max_bsz, block_sizes[(size_t) bi]);
        prev_t[(size_t) bi] = std::clamp(anchor_tokens[bi], 0, std::max(0, mtp_aux_.vocab_size - 1));
    }
    const int  topk_tot  = 1024;
    const int  topk_rank = topk_tot > 0 ? std::max(32, (topk_tot + sh_w - 1) / std::max(1, sh_w)) : 0;
    for (int di = 0; di < max_bsz; ++di) {
        if (topk_rank > 0) {
            for (int bi = 0; bi < n_batch; ++bi) {
                if (di >= block_sizes[(size_t) bi]) continue;
                const float *    prev_emb = emb_tb + (size_t) prev_t[(size_t) bi] * (size_t) mrank;
                const uint16_t * br       = logits_host_vec[0].data() + (size_t) (bi * rps + di) * (size_t) v_sh;
                shm_best[bi][gr] = dsv41_markov_shard_argmax_topk(
                    br, head_w, prev_emb, v_sh, mrank, gr * v_sh, topk_rank);
            }
            barrier();
        } else {
            for (int bi = 0; bi < n_batch; ++bi) {
                if (di >= block_sizes[(size_t) bi]) continue;
                const float *    prev_emb = emb_tb + (size_t) prev_t[(size_t) bi] * (size_t) mrank;
                const uint16_t * br       = logits_host_vec[0].data() + (size_t) (bi * rps + di) * (size_t) v_sh;
                int   j0 = 0;
                float b0 = bf16_to_f32(br[0]);
                for (int j = 1; j < v_sh; ++j) {
                    const float b = bf16_to_f32(br[j]);
                    if (b > b0) { b0 = b; j0 = j; }
                }
                shm_lb[bi][gr] = b0 + dsv41_dot_f32(head_w + (size_t) j0 * (size_t) mrank, prev_emb, mrank);
            }
            barrier();
            for (int bi = 0; bi < n_batch; ++bi) {
                if (di >= block_sizes[(size_t) bi]) continue;
                float global_lb = -1e38f;
                for (int r = 0; r < sh_w; ++r) {
                    if (shm_lb[bi][r] > global_lb) global_lb = shm_lb[bi][r];
                }
                const float *    prev_emb = emb_tb + (size_t) prev_t[(size_t) bi] * (size_t) mrank;
                const float      emb_norm = std::sqrt(std::max(0.0f, dsv41_dot_f32(prev_emb, prev_emb, mrank)));
                const uint16_t * br       = logits_host_vec[0].data() + (size_t) (bi * rps + di) * (size_t) v_sh;
                shm_best[bi][gr] = dsv41_markov_shard_argmax_exact(
                    br, head_w, head_nm, prev_emb, emb_norm, v_sh, mrank, gr * v_sh, global_lb);
            }
            barrier();
        }
        for (int bi = 0; bi < n_batch; ++bi) {
            if (di >= block_sizes[(size_t) bi]) continue;
            const vocab_shard_top1 best = dsv41_reduce_vocab_top1(shm_best[bi], sh_w);
            if (gr == 0) out_drafts[bi][di] = best.id;
            prev_t[(size_t) bi] = std::clamp(best.id, 0, std::max(0, mtp_aux_.vocab_size - 1));
        }
        if (di + 1 < max_bsz) barrier();
    }
    if (gr == 0) {
        for (int bi = 0; bi < n_batch; ++bi) out_n_drafts[bi] = block_sizes[(size_t) bi];
    }
    return true;
}

}  // namespace axera
