#include "dflash_bridge.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace axera {

namespace {

struct bridge_state {
    std::mutex mu;

    bool draft_registered  = false;
    bool draft_fc_ready    = false;
    bool target_registered = false;

    dflash_commit_fn        commit_cb;
    dflash_project_chunk_fn project_chunk_cb;
    dflash_seq_rm_fn        seq_rm_cb;

    std::vector<int32_t> target_layer_ids;
    int32_t              block_size = 0;

    bool                  has_vtaps = false;
    dflash_tap_cmm        vtaps{};

    bool                  has_staged_ctx = false;
    int32_t               staged_rows    = 0;
    int32_t               staged_hidden  = 0;
    std::vector<uint16_t> staged_ctx_raw;

    bool                 greedy_draft = false;
    std::vector<int32_t> draft_ids;
};

bridge_state & state() {
    static bridge_state s;
    return s;
}

bool env_zero_copy_disabled() {
    const char * v = std::getenv("GGML_AXERA_DFLASH_NO_ZEROCOPY");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

}  // namespace

void dflash_bridge_register_draft(dflash_commit_fn        commit_cb,
                                  dflash_project_chunk_fn project_chunk_cb,
                                  dflash_seq_rm_fn        seq_rm_cb) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.commit_cb        = std::move(commit_cb);
    s.project_chunk_cb = std::move(project_chunk_cb);
    s.seq_rm_cb        = std::move(seq_rm_cb);
    s.draft_registered = true;
}

void dflash_bridge_unregister_draft() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.draft_registered = false;
    s.draft_fc_ready   = false;
    s.commit_cb        = nullptr;
    s.project_chunk_cb = nullptr;
    s.seq_rm_cb        = nullptr;
    s.greedy_draft     = false;
    s.draft_ids.clear();
}

bool dflash_bridge_draft_registered() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.draft_registered;
}

void dflash_bridge_set_fc_ready(bool ready) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.draft_fc_ready = ready;
}

bool dflash_bridge_fc_ready() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.draft_fc_ready;
}

void dflash_bridge_register_target(bool on) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.target_registered = on;
    if (!on) {
        s.has_vtaps      = false;
        s.has_staged_ctx = false;
        s.staged_rows    = 0;
        s.staged_ctx_raw.clear();
    }
}

bool dflash_bridge_target_registered() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.target_registered;
}

void dflash_bridge_configure(const int32_t * target_layer_ids, uint32_t n_layers, int32_t block_size) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.target_layer_ids.clear();
    if (target_layer_ids && n_layers > 0) {
        s.target_layer_ids.assign(target_layer_ids, target_layer_ids + n_layers);
    }
    s.block_size = block_size;
}

std::vector<int32_t> dflash_bridge_target_layer_ids() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.target_layer_ids;
}

int32_t dflash_bridge_block_size() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.block_size;
}

bool dflash_bridge_zero_copy_taps() {
    if (env_zero_copy_disabled()) {
        return false;
    }
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.draft_registered && s.draft_fc_ready && s.target_registered && !s.target_layer_ids.empty();
}

void dflash_bridge_begin_target_batch() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.has_vtaps      = false;
    s.vtaps          = {};
    s.has_staged_ctx = false;
    s.staged_rows    = 0;
    s.staged_hidden  = 0;
    s.staged_ctx_raw.clear();
}

void dflash_bridge_publish_vtaps(const dflash_tap_cmm & vtaps) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.vtaps          = vtaps;
    s.has_vtaps      = (vtaps.vir != nullptr && vtaps.valid_rows > 0 && vtaps.hidden > 0);
    s.has_staged_ctx = false;
    s.staged_rows    = 0;
    s.staged_ctx_raw.clear();
}

bool dflash_bridge_stage_prefill_chunk(const dflash_tap_cmm & chunk_taps, int32_t live_rows) {
    if (live_rows <= 0 || !chunk_taps.vir || chunk_taps.hidden <= 0) {
        return false;
    }
    dflash_project_chunk_fn fn;
    {
        auto & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.draft_registered || !s.draft_fc_ready || !s.project_chunk_cb) {
            return false;
        }
        fn = s.project_chunk_cb;
    }
    std::vector<uint16_t> chunk_out;
    if (!fn(chunk_taps, live_rows, chunk_out)) {
        return false;
    }
    if ((int64_t) chunk_out.size() < (int64_t) live_rows * chunk_taps.hidden) {
        return false;
    }
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.has_staged_ctx) {
        s.staged_hidden  = chunk_taps.hidden;
        s.staged_rows    = 0;
        s.staged_ctx_raw.clear();
        s.has_staged_ctx = true;
    }
    if (s.staged_hidden != chunk_taps.hidden) {
        return false;
    }
    const size_t n_elems = (size_t) live_rows * (size_t) chunk_taps.hidden;
    s.staged_ctx_raw.insert(s.staged_ctx_raw.end(), chunk_out.begin(), chunk_out.begin() + n_elems);
    s.staged_rows += live_rows;
    return true;
}

bool dflash_bridge_commit_context(int32_t row_beg, int32_t n_rows, const int32_t * pos) {
    if (n_rows <= 0 || !pos) {
        return false;
    }
    dflash_commit_fn      fn;
    bool                  use_vtaps = false;
    dflash_tap_cmm        vtaps_copy{};
    int32_t               st_rows   = 0;
    int32_t               st_hidden = 0;
    std::vector<uint16_t> st_copy;
    {
        auto & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.draft_registered || !s.draft_fc_ready || !s.commit_cb) {
            return false;
        }
        fn = s.commit_cb;
        if (s.has_vtaps) {
            use_vtaps  = true;
            vtaps_copy = s.vtaps;
        } else if (s.has_staged_ctx && s.staged_rows > 0) {
            st_rows   = s.staged_rows;
            st_hidden = s.staged_hidden;
            st_copy   = s.staged_ctx_raw;
        } else {
            return false;
        }
    }
    if (use_vtaps) {
        return fn(&vtaps_copy, nullptr, 0, vtaps_copy.hidden, row_beg, n_rows, pos);
    }
    return fn(nullptr, st_copy.data(), st_rows, st_hidden, row_beg, n_rows, pos);
}

void dflash_bridge_seq_rm(int32_t pos_from) {
    dflash_seq_rm_fn fn;
    {
        auto & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        fn = s.seq_rm_cb;
        if (pos_from <= 0) {
            s.has_vtaps      = false;
            s.has_staged_ctx = false;
            s.staged_rows    = 0;
            s.staged_ctx_raw.clear();
            s.draft_ids.clear();
        }
    }
    if (fn) {
        fn(pos_from);
    }
}

void dflash_bridge_set_greedy_draft(bool enabled) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.greedy_draft = enabled;
    if (enabled) {
        s.draft_ids.clear();
    }
}

bool dflash_bridge_greedy_draft() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.greedy_draft;
}

void dflash_bridge_publish_draft_ids(const int32_t * ids, int32_t n) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.draft_ids.clear();
    if (ids && n > 0) {
        s.draft_ids.assign(ids, ids + n);
    }
}

int32_t dflash_bridge_take_draft_ids(int32_t * ids, int32_t max_n) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!ids || max_n <= 0 || s.draft_ids.empty()) {
        return 0;
    }
    const int32_t take = std::min<int32_t>(max_n, (int32_t) s.draft_ids.size());
    std::memcpy(ids, s.draft_ids.data(), (size_t) take * sizeof(int32_t));
    s.draft_ids.clear();
    return take;
}

void dflash_bridge_reset_for_test() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.draft_registered  = false;
    s.draft_fc_ready    = false;
    s.target_registered = false;
    s.commit_cb         = nullptr;
    s.project_chunk_cb  = nullptr;
    s.seq_rm_cb         = nullptr;
    s.target_layer_ids.clear();
    s.block_size     = 0;
    s.has_vtaps      = false;
    s.vtaps          = {};
    s.has_staged_ctx = false;
    s.staged_rows    = 0;
    s.staged_hidden  = 0;
    s.staged_ctx_raw.clear();
    s.greedy_draft = false;
    s.draft_ids.clear();
}

}  // namespace axera
