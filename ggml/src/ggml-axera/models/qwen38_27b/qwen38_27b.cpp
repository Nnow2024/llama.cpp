// Axera NPU backend: Qwen3.8-27B (64 layers: 16 blocks of 3 gated delta net layers and one gated attention layer,
// dense MLP)
//
// One path, the manifest's kernels (ax-dsl-kernels models/qwen38_27b):
//   prefill  role prefill: the whole model in one call per page of 256 cells (a runtime loop over the 16 blocks, the
//            layers' weights in banks [16, ...] indexed by the block), the last page of a batch padded (valid_tokens).
//            Its history is whole pages: a batch that starts inside a page restarts at the page's first cell from the
//            recurrent state saved there, with the page's earlier inputs (kept) before its own
//   decode   role decode.group: 16 consecutive layers per call (weights in packs), 4 calls per token, then lm_head
//   verify   role decode.verify (speculative decoding: a batch of 2 - 4 tokens after the last cell): the decode
//            groups' layers for 4 rows per call, on the decode groups' packs, with the recurrent state after each row
//            (snapshots); a next batch that starts inside it (drafts rejected) continues from the snapshot there
//   mtp      roles mtp.t1 / mtp.prompt: the MTP block (blk.<L>.*, a draft context's graphs) on its own paged KV cache
// With -np > 1 (compute_multi): the multi-concurrency path of the manifest's optional roles
//   decode.batch    8 requests' one token each through one 4-layer body, the host looping block_index 0..15
//   mixed.step.t128 / mixed.step   a ragged 128 / 256-row page of prefill chunks and 1-token decodes, 1-block calls
//   lm_head.verify8 the 8-row fused head
// The per-slot GDN state lives in slot-major pools [MAX_SLOTS x 48, ...] (SLOT_ST); a slot owns
// kv_pages / n_seq_max consecutive pages of every per-block KV pool. At -np 1 nothing of this is loaded or run.
// The state is this adapter's (CMM pools in the prefill kernel's layouts, the decode group bound to each layer's part):
// the KV cache paged [16][64 pages][K, V][256][4 x 256] bf16, the delta-net states [48][48][128][128] f32 and conv
// states q / k [48][3][2048], v [48][3][6144] bf16 (value heads in HF order); after a verification the current state of
// a delta-net layer is a snapshot's row (where[]). Weights only from the GGUF.

#include "../model.h"
#include "../../core/seqstate.h"
#include "../../core/params.h"
#include "../../ops/ops.h"
#include "../../ops/llm.h"
#include "../../ops/gdn_bank.h"
#include "../../ops/gdn_mtp.h"
#include "../../ops/gdn_state.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <set>

namespace axera {
namespace {

constexpr int PG = 256;           // cells per page = prefill rows per call = the decode kernels' KV block
constexpr int KH = 16, VH = 48;   // key / value heads of a delta-net layer
constexpr int REP = VH / KH;

using call = npu_call;

class qwen38_27b final : public model, public seq_model, gdn_state {
  public:
    explicit qwen38_27b(const manifest & m) : man(m), prm(m) {}
    ggml_status compute(ggml_cgraph * g) override;
    size_t       state_size(uint32_t flags) const override;
    size_t       state_write(void * dst, size_t size, uint32_t flags) override;
    size_t       state_read(const void * src, size_t size, uint32_t flags) override;
    kv_state_format state_format() const;
    cmm_kv_pools    state_pools() const;
    int          last_state_status() const override { return last_seq_status; }

    seq_caps seq_get_caps() const override;
    void     seq_state_save(uint8_t * dst) override { state_save(dst); }
    void     seq_state_load(const uint8_t * src) override {
        if (state_load(src)) {
            mtp.clear();
        }
    }
    bool     seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0, seq_snap * snap) override;
    bool     seq_run_decode(int64_t c, const uint16_t * x, const int32_t * p4, int batch_row) override;
    void     seq_rows(int batch_row0, int n, uint16_t * dst) override;
    bool     seq_run_verify(int64_t c, int n, const uint16_t * x, const int32_t * p4, int batch_row0) override;
    void     seq_verify_keep(int k) override { verify_keep(k); }
    void     seq_verify_peek(int k, uint8_t * dst) override { verify_peek(k, dst); }

  private:
    const manifest & man;
    params           prm;
    graph_names      names;
    const void *     bound = nullptr;

    gdn_mtp     mtp;  // the MTP block (draft context graphs)
    output_head head;

    void init(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node, int L_, int H_);
    gdn_mtp_env mtp_env();
    void      prefill(int64_t c0, int n, const ggml_bf16_t * x, const int32_t * p4, std::vector<float> & h, int out0,
                      seq_snap * snap);

    // ---- -np > 1: the multi-concurrency path (roles decode.batch, mixed.step.t128 / mixed.step, lm_head.verify8) ----
    // one mixed-step page variant (128 or 256 rows) and its bound IO
    struct mstep_t {
        npu_call             c;      // the kernel and its bound IO
        int                  rows = 0, cap = 0;
        bool                 is_1blk = false;
        axera_cmm            X, OUT, PIDS, QO, REQ, SLOTS, INDPTR, VLEN, LOC, BLK;
        const axera_cmm *    out_buf = nullptr;  // OUT (the page's output rows)
    };
    // one request of a mixed-step page: its slot, its first cell, its first batch row, its row count
    struct mstep_req {
        int     slot;
        int64_t c0;
        int     r0;
        int     len;
    };
    // a batch's run of consecutive rows of one sequence
    struct slot_run {
        int     slot, r0, len;
        int64_t c0;
    };
    npu_call                bdec;           // role decode.batch
    axera_cmm               BX, BOUT, BPOS, BREQ, BSLOTS, BINDPTR, BINDICES, BVLEN, BCLOC, BBLK;
    std::vector<mstep_t>    msteps;         // mixed.step.t128, then mixed.step
    axera_cmm               SLOT_ST[4];     // slot-major state / q / k / v pools (zeroed at init)
    std::vector<int64_t>    slot_cell;      // each slot's next cell (-1: the slot holds no sequence)
    std::vector<int32_t>    slot_last_t;    // --kv-unified: last temporal M-RoPE position seen per slot (-1: none)
    int                     bdec_rows = 0, bdec_max_slots = 0, bdec_is_1blk = 0;
    int                     ng = 0, na = 0;  // delta-net layers / attention layers (of all L)

    void         init_multislot();
    ggml_status  compute_multi(ggml_cgraph * g, const ggml_tensor * x0, const ggml_tensor * inp_pos,
                               ggml_tensor * logits, int T);
    void         slot_zero(const std::vector<int> & slots);
    void         slot_copy_state(int slot, bool to_single);
    void         batch_decode_chunk(int n, const int * slots, const int64_t * cells, int64_t pages_per_slot,
                                    const float * xf, size_t xf_nb1, const int32_t * p4, float * h_out, bool write_h);
    void         mixed_step_chunk(mstep_t & ms, const std::vector<mstep_req> & reqs, int64_t pages_per_slot,
                                  const float * xf, size_t xf_nb1, const int32_t * p4, const std::vector<int> & out_rows,
                                  float * h_out);

    AX_ENGINE_IO_BUFFER_T kv_io(int block, size_t bytes) const;
};

void qwen38_27b::init(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node, int L_, int H_) {
    L = L_;
    H = H_;
    GGML_ASSERT(L % 4 == 0);
    ord.assign(L, 0);
    ng = 0;
    na = 0;
    for (int il = 0; il < L; ++il) {
        const bool g = t.count("blk." + std::to_string(il) + ".ssm_a") > 0;
        if (g != (il % 4 != 3)) {
            GGML_ABORT("axera qwen38_27b: layer %d is not the 3 delta-net + 1 attention pattern\n", il);
        }
        ord[il] = g ? ng++ : na++;
    }
    const kernel & dk = man.get("decode.group");
    const kernel & pk = man.get("prefill");
    G                 = 0;
    for (const auto & d : dk.desc->out) {
        if (d.name.rfind("st", 0) == 0 || d.name.rfind("kv", 0) == 0) {
            G = std::max(G, atoi(d.name.c_str() + 2) + 1);
        }
    }
    GGML_ASSERT(G % 4 == 0 && L % G == 0);
    // the pools: sizes from the prefill kernel's (all layers), checked against the decode group's (one layer)
    auto in_of = [&](const kernel & k, const std::string & n) -> const io_desc & { return gdn_io(k, n, "qwen38_27b"); };
    // A split prefill kernel binds one KV pool per block (b3_kv<block>): every
    // block's K+V is then one IO, below the runtime's 2 GiB IO limit, and a
    // single call can run the whole model.
    auto split_kv_index = [](const std::string & n) -> int {
        if (n.rfind("b3_kv", 0) != 0 || n.size() <= 5) {
            return -1;
        }
        for (size_t i = 5; i < n.size(); ++i) {
            if (!isdigit((unsigned char) n[i])) {
                return -1;
            }
        }
        return atoi(n.c_str() + 5);
    };
    bool split_kv = false;
    for (const auto & d : pk.desc->in) {
        split_kv = split_kv || split_kv_index(d.name) >= 0;
    }
    const io_desc & pkv = in_of(pk, split_kv ? "b3_kv0" : "b3_kv"), &pst = in_of(pk, "b0_attn_state_in");
    const io_desc & pcq = in_of(pk, "b0_attn_q_conv_state_in"), &pcv = in_of(pk, "b0_attn_v_conv_state_in");
    const io_desc * pkvs = nullptr;  // an int8 cache: its scales
    for (const auto & d : pk.desc->in) {
        if (d.name == "b3_attn_kv_scale") {
            pkvs = &d;
        }
    }
    const int png = (int) pst.shape[0];  // GDN layers the prefill banks cover (3 per block)
    const int pna = split_kv ? png / 3 : (int) pkv.shape[0];  // the prefill kernel's blocks per call
    GGML_ASSERT(pna > 0 && na % pna == 0 && png == 3 * pna && pcq.shape[0] == png && pcv.shape[0] == png);
    ncall = na / pna;
    const int kv_layers = split_kv ? 1 : pna;  // each b3_kv<block> IO is one layer, a b3_kv bank is pna layers
    kv_b  = pkv.bytes / kv_layers;
    kvs_b = pkvs ? pkvs->bytes / kv_layers : 0;
    st_b  = pst.bytes / png;
    cq_b  = pcq.bytes / png;
    cv_b  = pcv.bytes / png;
    GGML_ASSERT(in_of(dk, "kv3").bytes == kv_b && in_of(dk, "st0").bytes == st_b && in_of(dk, "cq0").bytes == cq_b &&
                in_of(dk, "ck0").bytes == cq_b && in_of(dk, "cv0").bytes == cv_b);
    NBLK = (int) pkv.shape[split_kv ? 0 : 1];
    GGML_ASSERT(pkv.shape[split_kv ? 2 : 3] == PG && (int64_t) NBLK * PG == man.context);
    // llama.cpp's -c sizes the pools unless a multi-layer prefill call needs every page
    kv_pages = llm_kv_pages(NBLK, PG, split_kv || pna == 1);
    GGML_ASSERT(kv_pages == NBLK || pna == 1 || split_kv);  // (a multi-layer bank needs fixed layer strides in its IO)
    kv_cells  = (int64_t) kv_pages * PG;
    kv_alloc  = kv_b / NBLK * kv_pages;
    kvs_alloc = kvs_b / NBLK * kv_pages;
    if (kv_pages < NBLK) {
        GGML_LOG_INFO("axera qwen38_27b: the KV pools hold %d of the kernels' %d pages (%lld cells)\n", kv_pages, NBLK, (long long) kv_cells);
    }
    const int npool = split_kv || pna == 1 ? na : ncall;  // one pool per attention layer, or one per prefill call
    alloc_pools(npool, split_kv ? 1 : pna, ng);  // (a split pool is one block's)
    for (const auto & d : dk.desc->out) {  // the decode kernels' cache IO matches the prefill's (kv<j>, kvs<j>)
        if (d.name.rfind("kvs", 0) == 0) {
            GGML_ASSERT(kvs_b && d.bytes == kvs_b);
        } else if (d.name.rfind("kv", 0) == 0) {
            GGML_ASSERT(d.bytes == kv_b);
        }
    }

    alloc_decode_io(dk, man.context);
    auto pool_io = [&](const std::string & n, int il) { return gdn_state::pool_io(n, il); };
    // the prefill kernel's weight banks [blocks, ..] from the GGUF (first: decode and verification calls may read
    // their row-split weights from them, inputs k_<bank>: the 4 blocks of the call's 16 layers)
    const rope rp(rope_node, names.find("inp_pos"), 1);
    banks.clear();
    {
        axera_timer tb("init: prefill banks");
        static const std::set<std::string> pools = { "x", "position_ids", "indptr", "indices", "last_page_len", "cache_location",
                                                     "valid_tokens", "b3_kv", "b3_attn_kv_scale", "b0_attn_state_in", "b0_attn_q_conv_state_in",
                                                     "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in" };
        for (const auto & d : pk.desc->in) {
            if (!pools.count(d.name) && split_kv_index(d.name) < 0) {
                // the weights of all L / 4 blocks (a call's slice of them bound below); the cos / sin tables are the
                // same for every block: the kernel's blocks of them, bound whole to every call
                const bool cs = d.name.size() > 4 && (d.name.compare(d.name.size() - 4, 4, "_cos") == 0 ||
                                                      d.name.compare(d.name.size() - 4, 4, "_sin") == 0);
                io_desc dd = d;
                if (!cs && ncall > 1) {
                    dd.shape[0] *= ncall;
                    dd.bytes *= ncall;
                }
                banks[d.name] = gdn_prefill_bank({ "qwen38_27b", L, ROT, KH, VH, false }, t, dd, rp);
            }
        }
        axera_bank_sum("qwen38_27b", banks);
    }
    bind_decode("qwen38_27b", man, prm, t, L, H, ng, ord, pool_io);

    // prefill: the weight banks (above), the pools, one page's inputs; three row variants share the banks and pools
    alloc_page_inputs(pk);
    auto bind_prefill = [&](int idx, const char * role) {
        if (!man.has(role)) {
            return;
        }
        gdn_page_set &     p = pfs[idx];
        const kernel &    k = man.get(role);
        const int         rows = (int) (k.in_bytes("x") / (H * sizeof(ggml_bf16_t)));
        GGML_ASSERT(rows >= 2 && rows <= PG);
        p.k                 = &k;
        p.rows              = rows;
        p.X                 = axera_cmm_alloc((size_t) rows * H * sizeof(ggml_bf16_t));
        p.OUT[0]            = axera_cmm_alloc((size_t) rows * H * sizeof(ggml_bf16_t));
        p.OUT[1]            = axera_cmm_alloc((size_t) rows * H * sizeof(ggml_bf16_t));
        p.POS               = axera_cmm_alloc(k.in_bytes("position_ids"));
        GGML_ASSERT(k.in_bytes("x") == p.X->size && k.in_bytes("position_ids") == 3 * (size_t) rows * sizeof(int32_t));
        GGML_ASSERT(k.desc->out.size() == 1 && k.desc->out[0].name == "output" && k.desc->out[0].bytes == p.OUT[0]->size);
        const io_desc & kv = in_of(k, split_kv ? "b3_kv0" : "b3_kv");
        const io_desc & st = in_of(k, "b0_attn_state_in");
        const int       pna_k = split_kv ? (int) st.shape[0] / 3 : (int) kv.shape[0];
        GGML_ASSERT(pna_k == pna && na % pna_k == 0);
        const int nc = na / pna_k;
        GGML_ASSERT(kv.bytes == kv_b && st.bytes == pst.bytes);
        p.calls.assign(nc, {});
        for (int c_i = 0; c_i < nc; ++c_i) {  // call c_i: blocks c_i * pna .. of the banks, its layers of the pools
            call & c = p.calls[c_i];
            c.k      = &k;
            for (const auto & d : k.desc->in) {
                const std::string & n = d.name;
                const int           ki = split_kv_index(n);
                const axera_cmm *   b = n == "x" ? (c_i == 0 ? &p.X : &p.OUT[(c_i - 1) & 1]) : n == "position_ids" ? &p.POS :
                                        n == "indptr" ? &INDPTR : n == "indices" ? &INDICES : n == "last_page_len" ? &LASTLEN :
                                        n == "cache_location" ? &CLOC : n == "valid_tokens" ? &VALID : nullptr;
                size_t off = 0;
                if (!b && (n == "b3_kv" || ki >= 0)) {
                    b = &KVC[ki >= 0 ? c_i * pna + ki : c_i];
                } else if (!b && n == "b3_attn_kv_scale") {
                    b = &KVSC[c_i];
                } else if (!b) {
                    b = n == "b0_attn_state_in" ? &ST : n == "b0_attn_q_conv_state_in" ? &CQ :
                        n == "b0_attn_k_conv_state_in" ? &CK : n == "b0_attn_v_conv_state_in" ? &CV : nullptr;
                    if (b) {
                        off = (size_t) c_i * d.bytes;  // (the pools: the prefill order of the layers, kind by kind)
                    } else {
                        b   = &banks.at(n);
                        off = (*b)->size >= (size_t) nc * d.bytes ? (size_t) c_i * d.bytes : 0;  // (cos / sin: whole)
                    }
                }
                const bool kvio = n == "b3_kv" || ki >= 0;
                GGML_ASSERT((*b)->size >= off + (kvio ? kv_alloc : n == "b3_attn_kv_scale" ? kvs_alloc : d.bytes));
                c.in.push_back(axera_io(b->get(), (char *) (*b)->vir + off, d.bytes));
            }
            c.out.push_back(axera_io(p.OUT[c_i & 1], k.desc->out[0].bytes));
        }
    };
    // the manifests carry the 256-row prefill and any tail variants (128 / 96 / 80 / 64 rows); the rows are the
    // kernel's x input, not a naming convention, and a missing role is simply not a candidate
    bind_prefill(0, "prefill");
    bind_prefill(1, "prefill128");
    bind_prefill(2, "prefill96");
    bind_prefill(3, "prefill80");
    bind_prefill(4, "prefill64");

    std::vector<const std::vector<AX_ENGINE_IO_BUFFER_T> *> live;
    for (auto & c : dec) {
        live.push_back(&c.in);
    }
    prm.release(live);
    ver_rows = man.has("decode.verify")
                   ? (int) (man.get("decode.verify").in_bytes("x") / (H * sizeof(ggml_bf16_t)))
                   : 0;
    // The 27B verify kernel materializes one 4-row snapshot per call; chaining several calls for a 5..32-row tail
    // changes the numerics (and the kernel count) of a path that used to be one prefill page, which flips greedy
    // continuations in long degraded chats. Keep the pre-migration path selection by default; the environment
    // variable still opts into a longer chain.
    seq_config cfg = seq_config_env(1, env_int("GGML_AXERA_VERIFY_CHAIN", ver_rows));
    seq = std::make_unique<seqstate>(*this, cfg);
    if (man.has("decode.batch") && axera_n_seq_max() > 1) {
        init_multislot();
    }
    size_t bb = 0;
    for (const auto & [n, b] : banks) {
        bb += b->size;
    }
    GGML_LOG_INFO("axera qwen38_27b: %d layers (%d per decode call), prefill banks %.1f GiB, state %.2f GiB, %lld cells\n",
                  L, G, bb / 1073741824.0, ((kv_b + kvs_b) * na + ST->size + CQ->size + CK->size + CV->size) / 1073741824.0,
                  (long long) man.context);
}


seq_caps qwen38_27b::seq_get_caps() const {
    seq_caps c;
    c.page            = PG;
    c.width           = H;
    c.image_bytes     = state_image_b;
    c.cells           = kv_cells;
    c.verify_rows     = ver_rows;
    // The verify kernel updates its entry state in place, so a fully rejected batch has no saved entry image to keep
    // zero rows from. Rewind to the page's restart point instead (one image load, correctness over the rare case).
    c.verify_min_keep = ver_rows > 0 ? 1 : 0;
    c.decode_at_zero  = true;  // the decode group runs cell 0 (the old path did, after a zeroed state)
    return c;
}

// src == nullptr: the zero state of a new sequence (and of the dummy warm-up batch's cleanup).
bool qwen38_27b::seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0, seq_snap * snap) {
    state_home();  // the prefill kernels read the pools
    const ggml_bf16_t * xb = (const ggml_bf16_t *) x;
    if (!xb) {
        GGML_ASSERT(batch0 == 0);
        src_rows.resize((size_t) n * H);
        seq_rows(0, n, (uint16_t *) src_rows.data());
        xb = src_rows.data();
    }
    prefill(c0, n, xb, p4, h_buf, batch0, snap);
    return true;
}

bool qwen38_27b::seq_run_decode(int64_t c, const uint16_t * x, const int32_t * p4, int batch_row) {
    GGML_ASSERT(batch_row == 0);
    (void) p4;  // the row's M-RoPE positions come from the graph's rope view (batch_rope)
    decode(c, x, out_h);
    return true;
}

void qwen38_27b::seq_rows(int batch_row0, int n, uint16_t * dst) {
    rows(batch_row0, n, dst);
}

bool qwen38_27b::seq_run_verify(int64_t c, int n, const uint16_t * x, const int32_t * p4, int batch_row0) {
    (void) p4;  // the rows' M-RoPE positions come from the graph's rope view (batch_rope)
    return verify_rows(c, n, x, batch_row0, man.context);
}

// llama.cpp's sequence state (prompt cache / context checkpoint): core/kv_state's blob of the KV pages before the
// current cell, core/seqstate's restart points (the recurrent state) and, its tail, the MTP cache (gdn_mtp)
kv_state_format qwen38_27b::state_format() const {
    kv_state_format f;
    f.magic   = "AXW27S2";
    f.version = 4;
    f.pages   = kv_pages;
    f.pg      = PG;
    f.cells   = kv_cells;
    return f;
}

cmm_kv_pools qwen38_27b::state_pools() const {
    cmm_kv_pools p;
    const int pna = kv_alloc ? (int) (KVC[0]->size / kv_alloc) : 0;
    p.add(KVC, pna, kv_alloc, kv_b / NBLK);
    p.add(KVSC, pna, kvs_alloc, kvs_b / NBLK);  // the int8 caches' scales
    return p;
}

size_t qwen38_27b::state_size(uint32_t flags) const {
    mtp.wait();  // an asynchronous MTP catch-up extends the MTP cache: size and bytes must agree
    if (KVC.empty() || !ST || !seq) {
        return 0;
    }
    return kv_state_size(state_format(), state_pools(), *seq, flags & state_flags_partial_only, &mtp);
}

size_t qwen38_27b::state_write(void * dst, size_t size, uint32_t flags) {
    axera_timer tw("state write");
    mtp.wait();  // an asynchronous MTP catch-up extends the MTP cache
    if (KVC.empty() || !ST || !seq) {
        return 0;
    }
    cmm_kv_pools p = state_pools();
    return kv_state_write(state_format(), p, *seq, dst, size, flags & state_flags_partial_only, &mtp);
}

size_t qwen38_27b::state_read(const void * src, size_t size, uint32_t flags) {
    axera_timer tr("state read");
    mtp.wait();
    if (KVC.empty() || !ST || !seq) {
        return 0;
    }
    cmm_kv_pools p = state_pools();
    const size_t n = kv_state_read(state_format(), p, *seq, src, size, flags & state_flags_partial_only, &mtp);
    if (n) {
        state_zero = false;
    }
    return n;
}

// prefill pages from cell c0 (a page's first): n rows x [n][H] bf16 and their M-RoPE positions p4 [n][4]; the hidden
// states of the rows from out0 on into h
void qwen38_27b::prefill(int64_t c0, int n, const ggml_bf16_t * x, const int32_t * p4, std::vector<float> & h, int out0,
                         seq_snap * snap) {
    gdn_prefill_opts o;
    o.pos_pad   = 1;     // the padding rows repeat the page's first row's positions
    o.seed_out0 = true;  // the three-kernel rotation starts with OUT[0] as the block input
    prefill_pages(c0, n, x, p4, h, out0, snap, o);
}

ggml_status qwen38_27b::compute(ggml_cgraph * g) {
    mtp.wait();
    const auto &  t       = names.of(g);
    if (names.find("mtp_h_input")) {  // a speculative draft context's MTP block
        return mtp.compute(mtp_env(), g);
    }
    ggml_tensor * norm0   = names.find("attn_norm-0");
    ggml_tensor * logits  = names.find("result_output");
    ggml_tensor * inp_pos = names.find("inp_pos");
    if (!norm0 || !logits || !inp_pos) {
        GGML_LOG_ERROR("axera qwen38_27b: a graph of %d nodes that is not the whole model (-ngl 99)\n", g->n_nodes);
        return GGML_STATUS_FAILED;
    }
    ggml_tensor * x0 = llm_input(g, norm0);
    const int H_ = (int) x0->ne[0], T = (int) x0->ne[1];
    int       L_ = llm_layers(t);
    const ggml_tensor * rope_node = llm_rope_node(g);
    GGML_ASSERT(rope_node && "axera qwen38_27b: no ROPE node in the graph");
    const ggml_tensor * w0 = t.at("blk.0.attn_norm.weight");
    if (bound != w0->data || L_ != L) {
        init(t, rope_node, L_, H_);
        bound = w0->data;
    }
    if (axera_n_seq_max() > 1 && bdec.k) {  // -np > 1 and the manifest has decode.batch (init_multislot ran)
        return compute_multi(g, x0, inp_pos, logits, T);
    }
    axera_timer tm_all(T > 1 ? "graph (prompt)" : "graph (decode)");
    int64_t     c0 = 0;
    if (feed(names, man.context, x0, inp_pos, rope_node, T, "qwen38_27b", c0) != GGML_STATUS_SUCCESS) {
        return GGML_STATUS_FAILED;
    }
    std::vector<float> & h = h_buf;
    // common.cpp marks its warm-up batch with llama_set_dummy_batch(): its state is not needed. Drop it here, while
    // the batch is still being timed as warm-up, so the prompt's own zero state can skip the memset.
    const bool warmup = c0 == 0 && names.find("inp_mixed_slots_dummy");
    axera_timer th("output head");
    head.bind(man.get("lm_head"), logits->src[0]);
    if (man.has("lm_head.topk")) {
        head.bind_topk(man.get("lm_head.topk"));
    }
    const bool combined = head.bind_combined(man.get("lm_head"), logits->src[0]) && head.combined_ready(g, names);
    if (man.has("lm_head.verify")) {
        head.bind_combined4(man.get("lm_head.verify"), logits->src[0]);
    }
    if (combined) {
        head.run_combined(g, names, h, T, nullptr, nullptr);
    } else {
        head.run(g, names, h, T);
    }
    if (warmup) {  // the warm-up sequence must not make the first real prompt clear the state
        seq->forget();
        seq_state_load(nullptr);
    }
    return GGML_STATUS_SUCCESS;
}

}  // namespace

std::shared_ptr<model> make_qwen38_27b(const manifest & m) {
    return std::make_shared<qwen38_27b>(m);
}

//
// -np > 1: the multi-concurrency path
//

// a per-block KV pool as the kernels' one paged_kv_cache IO: the declared size is the kernel's (the whole context's
// pages, as the shipped prefill binds its b3_kv<block>), the pool holds llama.cpp's -c pages (kv_alloc) and the
// kernels touch only the pages their index tables name
AX_ENGINE_IO_BUFFER_T qwen38_27b::kv_io(int block, size_t bytes) const {
    const axera_cmm & c = KVC[(size_t) block];
    GGML_ASSERT(c && c->size >= kv_alloc);
    return axera_io(c.get(), c->vir, (uint32_t) bytes);
}

// the optional roles' pools and calls (decode.batch, mixed.step.t128 / mixed.step): the slot-major state pools
// [MAX_SLOTS x 48] (the state pool is 1.2 GiB: MAX_SLOTS = 8, one IO of the runtime is at most 2 GiB), the batch
// decode's IO, and the two mixed-step variants. The weights bind to the prefill kernel's banks (no extra memory).
void qwen38_27b::init_multislot() {
    const kernel & bk = man.get("decode.batch");
    GGML_LOG_INFO("axera qwen38_27b: init_multislot (%u banks)\n", (unsigned) banks.size());
    bdec_rows      = (int) (bk.out_bytes("x") / ((size_t) H * sizeof(ggml_bf16_t)));
    bdec_max_slots = (int) (bk.in_bytes("b0_attn_state_in") / ((size_t) ng * st_b));
    bdec_is_1blk   = bk.find_input("block_index") >= 0;
    GGML_ASSERT(bdec_rows == 8 && bdec_max_slots > 0);
    for (int k = 0; k < 4; ++k) {  // slot-major state / q / k / v pools, zeroed
        const size_t bytes = (size_t) bdec_max_slots * (size_t) ng * part(k);
        SLOT_ST[k] = axera_cmm_alloc(bytes);
        memset(SLOT_ST[k]->vir, 0, SLOT_ST[k]->size);
        SLOT_ST[k]->flush();
    }
    BX       = axera_cmm_alloc(bk.out_bytes("x"));
    BOUT     = axera_cmm_alloc((size_t) bdec_rows * H * sizeof(ggml_bf16_t));
    BPOS     = axera_cmm_alloc(bk.in_bytes("position_ids"));
    BREQ     = axera_cmm_alloc(bk.in_bytes("request_count"));
    BSLOTS   = axera_cmm_alloc(bk.in_bytes("mamba_slots"));
    BINDPTR  = axera_cmm_alloc(bk.in_bytes("indptr"));
    BINDICES = axera_cmm_alloc(bk.in_bytes("indices"));
    BVLEN    = axera_cmm_alloc(bk.in_bytes("valid_kv_len"));
    BCLOC    = axera_cmm_alloc(bk.in_bytes("cache_location"));
    BBLK     = axera_cmm_alloc(bk.in_bytes("block_index"));
    bdec.k   = &bk;
    // b0_attn_*_state_in -> SLOT_ST[k]; paged_kv_cache (rebound per block) -> KVC[0]; the rest -> the prefill's banks
    auto state_kind = [](const std::string & n) -> int {
        const size_t p = n.find("_attn_");
        if (p == std::string::npos || n.compare(n.size() - 3, 3, "_in") != 0) {
            return -1;
        }
        const std::string f = n.substr(p + 6, n.size() - p - 6 - 3);
        return f == "state" ? 0 : f == "q_conv_state" ? 1 : f == "k_conv_state" ? 2 : f == "v_conv_state" ? 3 : -1;
    };
    for (const auto & d : bk.desc->in) {
        const std::string & n = d.name;
        const int           st = state_kind(n);
        if (st >= 0) {
            bdec.in.push_back(axera_io(SLOT_ST[st], d.bytes));
        } else if (n == "paged_kv_cache") {
            bdec.in.push_back(kv_io(0, d.bytes));  // rebound per block below
        } else {
            // x holds the input rows and is overwritten (an output too); output is the layer bodies' ping-pong
            // workspace [B, H], declared as an input of the kernel
            const axera_cmm * b = n == "x" ? &BX : n == "output" ? &BOUT : n == "position_ids" ? &BPOS :
                                  n == "request_count" ? &BREQ : n == "mamba_slots" ? &BSLOTS : n == "indptr" ? &BINDPTR :
                                  n == "indices" ? &BINDICES : n == "valid_kv_len" ? &BVLEN : n == "cache_location" ? &BCLOC :
                                  n == "block_index" ? &BBLK : nullptr;
            if (!b) {
                auto it = banks.find(n);  // a weight bank of the prefill kernel
                if (it == banks.end()) {
                    GGML_ABORT("axera qwen38_27b: decode.batch: no prefill bank named %s\n", n.c_str());
                }
                b = &it->second;
            }
            bdec.in.push_back(axera_io(*b, d.bytes));
        }
    }
    for (const auto & d : bk.desc->out) {  // the kernel's one output is x (the batch's output rows)
        bdec.out.push_back(axera_io(d.name == "output" ? BOUT : BX, d.bytes));
    }
    slot_cell.assign((size_t) bdec_max_slots, -1);  // no slot holds a sequence yet
    slot_last_t.assign((size_t) bdec_max_slots, -1);
    // Default to 128-row mixed.step.t128: the 256-row mixed.step kernel currently corrupts outputs on >128-token
    // prompts (both text and image), whereas t128 chunks arbitrarily long prompts cleanly.
    const int max_mstep_rows = env_int("GGML_AXERA_MIXED_MAX_ROWS", 128);
    for (const char * role : { "mixed.step.t128", "mixed.step" }) {
        if (!man.has(role)) {
            continue;
        }
        const kernel & mk = man.get(role);
        const int      mrows = (int) (mk.in_bytes("x") / ((size_t) H * sizeof(ggml_bf16_t)));
        if (max_mstep_rows > 0 && mrows > max_mstep_rows) {
            continue;
        }
        msteps.emplace_back();
        mstep_t & ms = msteps.back();
        ms.c.k      = &mk;
        ms.rows     = mrows;
        ms.cap      = (int) (mk.in_bytes("mamba_slots") / sizeof(int32_t));
        ms.is_1blk  = mk.find_input("block_index") >= 0;
        ms.X        = axera_cmm_alloc(mk.in_bytes("x"));
        ms.OUT      = axera_cmm_alloc(mk.out_bytes("output"));
        ms.PIDS     = axera_cmm_alloc(mk.in_bytes("position_ids"));
        ms.QO       = axera_cmm_alloc(mk.in_bytes("qo_indptr"));
        ms.REQ      = axera_cmm_alloc(mk.in_bytes("request_count"));
        ms.SLOTS    = axera_cmm_alloc(mk.in_bytes("mamba_slots"));
        ms.INDPTR   = axera_cmm_alloc(mk.in_bytes("indptr"));
        ms.VLEN     = axera_cmm_alloc(mk.in_bytes("valid_kv_len"));
        ms.LOC      = axera_cmm_alloc(mk.in_bytes("cache_location"));
        ms.BLK      = axera_cmm_alloc(mk.in_bytes("block_index"));
        ms.out_buf  = &ms.OUT;
        GGML_ASSERT(ms.is_1blk && ms.cap <= 16);
        for (const auto & d : mk.desc->in) {
            const std::string & n = d.name;
            const int           st = state_kind(n);
            if (st >= 0) {
                ms.c.in.push_back(axera_io(SLOT_ST[st], d.bytes));
            } else if (n == "paged_kv_cache") {
                ms.c.in.push_back(kv_io(0, d.bytes));  // rebound per block
            } else {
                // x is the page's input, output the layer bodies' workspace (read by the MLP after each sublayer
                // wrote it): both are inputs of the kernel; output is its output too
                const axera_cmm * b = n == "x" ? &ms.X : n == "output" ? &ms.OUT : n == "position_ids" ? &ms.PIDS :
                                      n == "qo_indptr" ? &ms.QO : n == "request_count" ? &ms.REQ :
                                      n == "mamba_slots" ? &ms.SLOTS : n == "indptr" ? &ms.INDPTR :
                                      n == "indices" ? &BINDICES : n == "valid_kv_len" ? &ms.VLEN :
                                      n == "cache_location" ? &ms.LOC : n == "block_index" ? &ms.BLK : nullptr;
                if (!b) {
                    auto it = banks.find(n);
                    if (it == banks.end()) {
                        GGML_ABORT("axera qwen38_27b: %s: no prefill bank named %s\n", role, n.c_str());
                    }
                    b = &it->second;
                }
                ms.c.in.push_back(axera_io(*b, d.bytes));
            }
        }
        for (const auto & d : mk.desc->out) {
            ms.c.out.push_back(axera_io(d.name == "output" ? ms.OUT : ms.X, d.bytes));
        }
    }
    GGML_LOG_INFO("axera qwen38_27b: multi-slot batch decode rows=%d max_slots=%d, %d mixed-step variants (slot state %.2f GiB)\n",
                  bdec_rows, bdec_max_slots, (int) msteps.size(),
                  (double) (SLOT_ST[0]->size + SLOT_ST[1]->size + SLOT_ST[2]->size + SLOT_ST[3]->size) / 1073741824.0);
}

// a new sequence (a batch starting at cell 0) gets its slot's state / conv rows zeroed
void qwen38_27b::slot_zero(const std::vector<int> & slots) {
    axera_timer tz("slot zero");
    const int  nc = 8;  // the 151 MB state pool in 4 KiB-aligned chunks
    for (const int slot : slots) {
        const size_t st_bytes = (size_t) ng * st_b;
        const size_t ch       = ((st_bytes + nc - 1) / nc + 4095) & ~size_t(4095);
        axera_host_pool().run((int64_t) nc, [&](int64_t sub) {
            const size_t off = (size_t) sub * ch;
            if (off < st_bytes) {
                memset((char *) SLOT_ST[0]->vir + (size_t) slot * st_bytes + off, 0, std::min(ch, st_bytes - off));
            }
        });
        for (int k = 1; k < 4; ++k) {
            const size_t bytes = (size_t) ng * part(k);
            memset((char *) SLOT_ST[k]->vir + (size_t) slot * bytes, 0, bytes);
        }
        for (int k = 0; k < 4; ++k) {
            const size_t bytes = (size_t) ng * part(k);
            SLOT_ST[k]->flush((char *) SLOT_ST[k]->vir + (size_t) slot * bytes, bytes);
        }
    }
}

// a slot's 48 layers of all four pools to / from the adapter's original single-sequence pools (ST, CQ, CK, CV of the
// gdn_state base): it brackets the one path that still runs a shipped whole-model kernel for a multi-slot sequence
// (a single long prompt, see compute_multi)
void qwen38_27b::slot_copy_state(int slot, bool to_single) {
    axera_timer tm(to_single ? "slot state (to single)" : "slot state (from single)");
    for (int k = 0; k < 4; ++k) {
        const axera_cmm & src = to_single ? SLOT_ST[k] : pool(k);   // the single-sequence pools: the whole pool
        const axera_cmm & dst = to_single ? pool(k) : SLOT_ST[k];   // the slot pools: this slot's part
        const size_t     bytes = (size_t) ng * part(k);
        char *           s = (char *) src->vir + (to_single ? (size_t) slot * bytes : 0);
        char *           d = (char *) dst->vir + (to_single ? 0 : (size_t) slot * bytes);
        src->invalidate(s, bytes);
        memcpy(d, s, bytes);
        dst->flush(d, bytes);
    }
    state_zero = false;
    cur_set    = -1;
    bind_state();
}

// one decode step for n <= 8 requests: their rows xb [n][H] bf16 through the 16 block calls of decode.batch
// one decode step for n <= 8 requests: their rows through the 16 block calls of decode.batch
void qwen38_27b::batch_decode_chunk(int n, const int * slots, const int64_t * cells, int64_t pages_per_slot,
                                    const float * xf, size_t xf_nb1, const int32_t * p4, float * h_out, bool write_h) {
    std::vector<ggml_bf16_t> xb((size_t) std::max(n, 1) * H);
    axera_host_pool().run(std::max(n, 1), [&](int64_t r) {
        ggml_fp32_to_bf16_row((const float *) ((const char *) xf + (size_t) r * xf_nb1), xb.data() + (size_t) r * H, H);
    });
    auto * bx = (ggml_bf16_t *) BX->vir;  // the rows, padding rows zero
    if (n > 0) {
        memcpy(bx, xb.data(), (size_t) n * H * sizeof(ggml_bf16_t));
    }
    if (n < bdec_rows) {
        memset(bx + (size_t) n * H, 0, (size_t) (bdec_rows - n) * H * sizeof(ggml_bf16_t));
    }
    BX->flush(BX->vir, (size_t) bdec_rows * H * sizeof(ggml_bf16_t));
    auto * bp = (int32_t *) BPOS->vir;  // position_ids [3][8]
    memset(bp, 0, (size_t) 3 * bdec_rows * sizeof(int32_t));
    for (int r = 0; r < n; ++r) {
        for (int a = 0; a < 3; ++a) {
            bp[(size_t) a * bdec_rows + r] = p4[(size_t) r * 4 + a];
        }
    }
    BPOS->flush(BPOS->vir, (size_t) 3 * bdec_rows * sizeof(int32_t));
    *(int32_t *) BREQ->vir = n;
    BREQ->flush(BREQ->vir, sizeof(int32_t));
    auto * bsl = (int32_t *) BSLOTS->vir;
    auto * bip = (int32_t *) BINDPTR->vir;
    auto * bid = (int32_t *) BINDICES->vir;
    auto * bvl = (int32_t *) BVLEN->vir;
    auto * bcl = (int32_t *) BCLOC->vir;
    int32_t cur = 0;
    bip[0]      = 0;
    for (int r = 0; r < bdec_rows; ++r) {
        if (r < n) {
            const int64_t pbase = (int64_t) slots[r] * pages_per_slot;
            const int64_t c     = cells[r];
            const int64_t pages = (c + PG - 1) / PG;
            bsl[r]              = slots[r];
            for (int64_t p = 0; p < pages; ++p) {  // the request's history pages
                bid[cur++] = (int32_t) (pbase + p);
            }
            bip[r + 1]     = cur;
            bvl[r]         = (int32_t) c;  // valid_kv_len: the cells of history before this batch's row
            bcl[r * 2 + 0] = (int32_t) (pbase + c / PG);
            bcl[r * 2 + 1] = (int32_t) (c % PG);
        } else {  // padding rows: untouched slots
            bsl[r]         = 0;
            bip[r + 1]     = cur;
            bvl[r]         = 0;
            bcl[r * 2 + 0] = 0;
            bcl[r * 2 + 1] = 0;
        }
    }
    BSLOTS->flush(BSLOTS->vir, (size_t) bdec_rows * sizeof(int32_t));
    BINDPTR->flush(BINDPTR->vir, (size_t) (bdec_rows + 1) * sizeof(int32_t));
    if (cur > 0) {
        BINDICES->flush(BINDICES->vir, (size_t) cur * sizeof(int32_t));
    }
    BVLEN->flush(BVLEN->vir, (size_t) bdec_rows * sizeof(int32_t));
    BCLOC->flush(BCLOC->vir, (size_t) bdec_rows * 2 * sizeof(int32_t));
    if (bdec_is_1blk) {
        const int    kv_i = bdec.k->find_input("paged_kv_cache");
        const size_t kv_b = bdec.k->in_bytes("paged_kv_cache");
        for (int b = 0; b < na; ++b) {  // one attention layer per block: 16 calls, one per block
            *(int32_t *) BBLK->vir = b;
            BBLK->flush();
            bdec.in[kv_i] = kv_io(b, kv_b);
            bdec.k->run(bdec.in, bdec.out, "batch decode (1blk)");
        }
    } else {
        bdec.k->run(bdec.in, bdec.out, "batch decode");
    }
    for (int r = 0; r < n; ++r) {
        slot_cell[(size_t) slots[r]] = cells[r] + 1;  // the slot's next cell
    }
    if (write_h) {
        BX->invalidate(BX->vir, (size_t) n * H * sizeof(ggml_bf16_t));
        const auto * ob = (const ggml_bf16_t *) BX->vir;
        for (int r = 0; r < n; ++r) {
            ggml_bf16_to_fp32_row(ob + (size_t) r * H, h_out + (size_t) r * H, H);
        }
    }
}

// one ragged page: each request's rows packed consecutively, its history pages and per-row cache locations
void qwen38_27b::mixed_step_chunk(mstep_t & ms, const std::vector<mstep_req> & reqs, int64_t pages_per_slot,
                                  const float * xf, size_t xf_nb1, const int32_t * p4, const std::vector<int> & out_rows,
                                  float * h_out) {
    const int n_req = (int) reqs.size();
    const int rows  = ms.rows;
    const int axes  = (int) (ms.c.k->in_bytes("position_ids") / ((size_t) rows * sizeof(int32_t)));
    auto *    mx    = (ggml_bf16_t *) ms.X->vir;
    auto *    pid   = (int32_t *) ms.PIDS->vir;
    auto *    qo    = (int32_t *) ms.QO->vir;
    auto *    msl   = (int32_t *) ms.SLOTS->vir;
    auto *    ip    = (int32_t *) ms.INDPTR->vir;
    auto *    idx   = (int32_t *) BINDICES->vir;
    auto *    vlen  = (int32_t *) ms.VLEN->vir;
    auto *    loc   = (int32_t *) ms.LOC->vir;
    {
        std::vector<int> zs;  // a request starting at cell 0 begins a new sequence
        for (const auto & rq : reqs) {
            if (rq.c0 == 0) {
                zs.push_back(rq.slot);
            }
        }
        if (!zs.empty()) {
            slot_zero(zs);
        }
    }
    int row_cursor = 0, page_cursor = 0;
    qo[0]          = 0;
    ip[0]          = 0;
    int32_t row_begs[16];
    for (int i = 0; i < n_req; ++i) {
        const auto & rq = reqs[(size_t) i];
        msl[i]          = rq.slot;
        vlen[i]         = (int32_t) rq.c0;  // history = everything before c0
        row_begs[i]     = row_cursor;
        const int64_t pbase = (int64_t) rq.slot * pages_per_slot;
        const int     np    = (int) ((rq.c0 + PG - 1) / PG);
        for (int p = 0; p < np; ++p) {
            idx[page_cursor++] = (int32_t) (pbase + p);
        }
        ip[i + 1] = page_cursor;
        for (int r = 0; r < rq.len; ++r) {  // the request's rows, packed consecutively
            const int     gr = rq.r0 + r;
            const int     lr = row_cursor + r;
            const int64_t c  = rq.c0 + r;
            ggml_fp32_to_bf16_row((const float *) ((const char *) xf + (size_t) gr * xf_nb1), mx + (size_t) lr * H, H);
            for (int a = 0; a < axes; ++a) {
                pid[(size_t) a * rows + lr] = p4[(size_t) gr * 4 + std::min(a, 3)];
            }
            loc[2 * lr]     = (int32_t) (pbase + c / PG);
            loc[2 * lr + 1] = (int32_t) (c % PG);
        }
        row_cursor += rq.len;
        qo[i + 1]  = row_cursor;
    }
    for (int i = n_req; i < ms.cap; ++i) {  // padding requests: no rows, no pages
        msl[i]     = 0;
        vlen[i]    = 0;
        qo[i + 1]  = row_cursor;
        ip[i + 1]  = page_cursor;
    }
    if (row_cursor < rows) {  // the padding rows' x / positions / cache_location zeroed
        memset(mx + (size_t) row_cursor * H, 0, (size_t) (rows - row_cursor) * H * sizeof(ggml_bf16_t));
        for (int a = 0; a < axes; ++a) {
            memset(pid + (size_t) a * rows + row_cursor, 0, (size_t) (rows - row_cursor) * sizeof(int32_t));
        }
        memset(loc + 2 * row_cursor, 0, (size_t) (rows - row_cursor) * 2 * sizeof(int32_t));
    }
    *(int32_t *) ms.REQ->vir = n_req;
    for (const axera_cmm * b : { &ms.X, &ms.PIDS, &ms.QO, &ms.REQ, &ms.SLOTS, &ms.INDPTR, &ms.VLEN, &ms.LOC }) {
        (*b)->flush();
    }
    if (page_cursor > 0) {
        BINDICES->flush(BINDICES->vir, (size_t) page_cursor * sizeof(int32_t));
    }
    {
        const char * tag = rows == 128 ? "layers (mixed step t128)" : "layers (mixed step)";
        axera_timer tm(tag);
        if (ms.is_1blk) {
            const int    kv_i = ms.c.k->find_input("paged_kv_cache");
            const size_t kv_b = ms.c.k->in_bytes("paged_kv_cache");
            for (int b = 0; b < na; ++b) {  // one call per block
                *(int32_t *) ms.BLK->vir = b;
                ms.BLK->flush();
                ms.c.in[kv_i] = kv_io(b, kv_b);
                ms.c.k->run(ms.c.in, ms.c.out, tag);
            }
        } else {
            ms.c.k->run(ms.c.in, ms.c.out, tag);
        }
    }
    ms.OUT->invalidate(ms.OUT->vir, (size_t) row_cursor * H * sizeof(ggml_bf16_t));
    const auto * ob = (const ggml_bf16_t *) ms.OUT->vir;
    for (int i = 0; i < n_req; ++i) {
        const auto & rq = reqs[(size_t) i];
        for (size_t oi = 0; oi < out_rows.size(); ++oi) {
            if (out_rows[oi] >= rq.r0 && out_rows[oi] < rq.r0 + rq.len) {
                const int lr = row_begs[i] + (out_rows[oi] - rq.r0);
                ggml_bf16_to_fp32_row(ob + (size_t) lr * H, h_out + oi * H, H);
            }
        }
        slot_cell[(size_t) rq.slot] = rq.c0 + rq.len;
    }
}

// a graph batch of -np > 1: its rows (one sequence each) through the batch decode, the mixed step or the shipped
// prefill (a single long prompt), then the head
ggml_status qwen38_27b::compute_multi(ggml_cgraph * g, const ggml_tensor * x0, const ggml_tensor * inp_pos,
                                      ggml_tensor * logits, int T) {
    GGML_LOG_INFO("axera qwen38_27b: compute_multi T=%d np=%u\n", T, (unsigned) axera_n_seq_max());
    const ggml_tensor * k_idxs = names.find("attn_inp_k_idxs");
    const ggml_tensor * kqm    = names.find("attn_inp_kq_mask");
    if (!k_idxs || !kqm) {
        GGML_LOG_ERROR("axera qwen38_27b: a multi-sequence graph without its KV view (k_idxs %d, kq_mask %d)\n",
                       !!k_idxs, !!kqm);
        return GGML_STATUS_FAILED;
    }
    // --kv-unified: one shared llama.cpp KV cache, so a slot's llama.cpp cells (k_idxs) are not guaranteed to be
    // contiguous across ubatches or even within a single ubatch when other slots allocate cells in between. The
    // adapter owns its own per-slot KV pages and tracks each slot's sequence length in slot_cell[]. A new sequence
    // starts when its first token's M-RoPE position is (0, 0, 0); continuations advance from slot_cell[sl] as long
    // as the temporal M-RoPE axis does not rewind.
    const int64_t   ctx_seq = (int64_t) axera_n_ctx_seq();
    const kv_view   kv(k_idxs, kqm, ctx_seq > 0 ? ctx_seq : man.context, PG);
    const int64_t   pages_per_slot = kv_pages / (int64_t) axera_n_seq_max();  // a slot's page range
    const int32_t * sids           = axera_ubatch_seq_ids(T);
    auto            slot_of = [&](int t) -> int { return sids ? (int) sids[t] : (int) kv.stream_of(t); };
    std::vector<int32_t> p4((size_t) T * 4);  // the rows' M-RoPE positions (the kernels' rope)
    llm_positions(inp_pos, T, p4);
    auto is_seq_start = [&](int t) -> bool {
        return p4[(size_t) t * 4] == 0 && p4[(size_t) t * 4 + 1] == 0 && p4[(size_t) t * 4 + 2] == 0;
    };
    // 1. the rows -> runs: a run is one sequence's contiguous rows
    std::vector<slot_run> runs;
    std::vector<int64_t>  cur_cell = slot_cell;
    std::vector<int32_t>  cur_pos  = slot_last_t;
    for (int i = 0; i < T;) {
        const int sl = slot_of(i);
        int       j  = i + 1;
        if (ctx_seq > 0) {
            while (j < T && slot_of(j) == sl && !is_seq_start(j)) {
                ++j;
            }
            int64_t ci;
            if (is_seq_start(i)) {
                ci = 0;
            } else if (cur_cell[(size_t) sl] < 0 || p4[(size_t) i * 4] < cur_pos[(size_t) sl]) {
                last_seq_status = (int) SEQ_MISS;
                return GGML_STATUS_FAILED;
            } else {
                ci = cur_cell[(size_t) sl];
            }
            runs.push_back({ sl, i, j - i, ci });
            cur_cell[(size_t) sl] = ci + (j - i);
            cur_pos[(size_t) sl]  = p4[(size_t) (j - 1) * 4];
        } else {
            const int64_t ci = kv.cell_of(i);
            while (j < T && slot_of(j) == sl && kv.cell_of(j) == ci + (j - i)) {
                ++j;
            }
            runs.push_back({ sl, i, j - i, ci });
        }
        i = j;
    }
    // 2. every run must continue where its slot left off (else the caller rewinds from a saved state)
    {
        std::vector<int64_t> exp_cell = slot_cell;
        for (const auto & run : runs) {
            if (run.c0 > 0) {
                if (exp_cell[(size_t) run.slot] != run.c0) {
                    last_seq_status = (int) SEQ_MISS;
                    return GGML_STATUS_FAILED;
                }
            }
            exp_cell[(size_t) run.slot] = run.c0 + run.len;
        }
    }
    last_seq_status = 0;
    // the batch's rows as bf16 (mixed_step_chunk and batch_decode_chunk read them f32 -> bf16 themselves)
    const float *   xf     = (const float *) x0->data;
    const size_t    xf_nb1 = (size_t) x0->nb[1];
    // the output rows the graph wants the logits of
    const int       n_out  = (int) std::min<int64_t>(T, logits->ne[1]);
    std::vector<int> out_rows;
    llm_out_rows(g, names, n_out, T, out_rows);
    std::vector<float> h((size_t) n_out * H);
    const std::vector<slot_run> & rest = runs;
    bool all_single_tok = true;
    for (const auto & run : rest) {
        if (run.len != 1) {
            all_single_tok = false;
        }
    }
    GGML_LOG_INFO("axera qwen38_27b: multi: %zu runs (first: slot %d c0 %lld len %d), n_out %d, all_single %d\n",
                  runs.size(), runs[0].slot, (long long) runs[0].c0, runs[0].len, n_out, (int) all_single_tok);
    const axera_cmm * direct = nullptr;  // a bf16 output buffer the head can read directly
    if (all_single_tok) {  // 4. 1-token runs: decode.batch in groups of 8
        std::vector<int> zs;
        for (const auto & run : rest) {
            if (run.c0 == 0) {
                zs.push_back(run.slot);
            }
        }
        if (!zs.empty()) {
            slot_zero(zs);
        }
        const bool direct_bdec = n_out == T && (T == 1 || (T <= 4 && head.combined4_has(4)) ||
                                                               (T == bdec_rows && head.combined4_has(bdec_rows)));
        std::vector<float> hall(direct_bdec ? 0 : (size_t) T * H);
        for (int r0 = 0; r0 < T; r0 += bdec_rows) {
            const int n = std::min(bdec_rows, T - r0);
            int       sl[16];
            int64_t   cl[16];
            for (int r = 0; r < n; ++r) {
                sl[r] = rest[(size_t) (r0 + r)].slot;
                cl[r] = rest[(size_t) (r0 + r)].c0;
            }
            GGML_LOG_INFO("axera qwen38_27b: multi: batch_decode_chunk n=%d (direct %d)\n", n, (int) direct_bdec);
            batch_decode_chunk(n, sl, cl, pages_per_slot,
                               (const float *) ((const char *) xf + (size_t) r0 * xf_nb1), xf_nb1,
                               p4.data() + (size_t) r0 * 4, direct_bdec ? nullptr : hall.data() + (size_t) r0 * H, !direct_bdec);
        }
        if (direct_bdec) {
            direct = &BX;
        } else {
            for (int i = 0; i < n_out; ++i) {
                memcpy(h.data() + (size_t) i * H, hall.data() + (size_t) out_rows[i] * H, H * sizeof(float));
            }
        }
    } else {  // 5. mixed: prefill chunks and 1-token decodes packed into mixed.step pages
        const int max_ms = msteps.empty() ? 0 : msteps.back().rows;
        if (max_ms > 0) {
            std::vector<int> done(rest.size(), 0);
            while (true) {
                int rem_tot = 0;
                for (size_t i = 0; i < rest.size(); ++i) {
                    rem_tot += rest[i].len - done[i];
                }
                if (rem_tot <= 0) {
                    break;
                }
                mstep_t * ms = &msteps.back();
                for (auto & cand : msteps) {
                    if (cand.rows >= rem_tot) {
                        ms = &cand;
                        break;
                    }
                }
                std::vector<mstep_req> chunk;
                int                    tot = 0;
                for (size_t i = 0; i < rest.size() && (int) chunk.size() < ms->cap && tot < ms->rows; ++i) {
                    const int rem = rest[i].len - done[i];
                    if (rem <= 0) {
                        continue;
                    }
                    const int take = std::min(rem, ms->rows - tot);
                    chunk.push_back({ rest[i].slot, rest[i].c0 + done[i], rest[i].r0 + done[i], take });
                    done[i] += take;
                    tot     += take;
                }
                mixed_step_chunk(*ms, chunk, pages_per_slot, xf, xf_nb1, p4.data(), out_rows, h.data());
            }
        } else {  // no mixed.step kernel: one long prompt through the shipped prefill, the slot's page range
            for (const auto & run : rest) {
                int     off = 0;
                int64_t c   = run.c0;
                if (c % PG != 0) {  // step to the page start token by token
                    const int step = std::min(run.len, PG - (int) (c % PG));
                    for (int k = 0; k < step; ++k) {
                        const int gr = run.r0 + k;
                        std::vector<float> tmp(H);
                        batch_decode_chunk(1, &run.slot, &c, pages_per_slot,
                                           (const float *) ((const char *) xf + (size_t) gr * xf_nb1), xf_nb1,
                                           p4.data() + (size_t) gr * 4, tmp.data(), true);
                        for (int i = 0; i < n_out; ++i) {
                            if (out_rows[i] == gr) {
                                memcpy(h.data() + (size_t) i * H, tmp.data(), H * sizeof(float));
                            }
                        }
                        ++c;
                    }
                    off += step;
                }
                if (off < run.len) {
                    const int rem = run.len - off;
                    const int gr0 = run.r0 + off;
                    if (c == 0) {
                        state_load(nullptr);  // the single-sequence pools start from zero
                    } else {
                        slot_copy_state(run.slot, true);
                    }
                    std::vector<int> out_idx;
                    for (int i = 0; i < n_out; ++i) {
                        if (out_rows[i] >= gr0 && out_rows[i] < gr0 + rem) {
                            out_idx.push_back(i);
                        }
                    }
                    // the prefill kernel reads bf16 rows: this batch's, converted once
                    std::vector<ggml_bf16_t> rows((size_t) rem * H);
                    axera_host_pool().run(rem, [&](int64_t r) {
                        ggml_fp32_to_bf16_row((const float *) ((const char *) xf + (size_t) (gr0 + r) * xf_nb1),
                                               rows.data() + (size_t) r * H, H);
                    });
                    // prefill_pages writes every one of the run's rows into h (from out0 on): room for all of them
                    std::vector<float> run_h((size_t) rem * H);
                    {
                        gdn_prefill_opts o;
                        o.pos_pad   = 1;
                        o.seed_out0 = true;
                        o.page_base = (int64_t) run.slot * pages_per_slot;  // the slot's page range
                        prefill_pages(c, rem, rows.data(), p4.data() + (size_t) gr0 * 4, run_h, 0, nullptr, o);
                    }
                    for (const int i : out_idx) {  // the output rows this graph wants
                        memcpy(h.data() + (size_t) i * H, run_h.data() + (size_t) (out_rows[i] - gr0) * H, H * sizeof(float));
                    }
                    // the prefill kernel leaves the recurrent state in the single-sequence pools: back into the slot's
                    slot_copy_state(run.slot, false);
                    slot_cell[(size_t) run.slot] = c + rem;
                }
            }
        }
    }
    // 6. the head: the 8-row combined kernel on the batch decode's bf16 buffer, or the F32 path
    {
        GGML_LOG_INFO("axera qwen38_27b: multi: output head (direct %d)\n", direct != nullptr);
        axera_timer th("output head (multi)");
        head.bind(man.get("lm_head"), logits->src[0]);
        if (man.has("lm_head.topk")) {
            head.bind_topk(man.get("lm_head.topk"));
        }
        const bool combined = head.bind_combined(man.get("lm_head"), logits->src[0]);
        if (man.has("lm_head.verify")) {
            head.bind_combined4(man.get("lm_head.verify"), logits->src[0]);
        }
        if (man.has("lm_head.verify8")) {
            head.bind_combined4(man.get("lm_head.verify8"), logits->src[0]);
        }
        if (combined) {
            head.run_combined(g, names, h, T, &out_rows, direct);
        } else {
            head.run(g, names, h, T, nullptr, nullptr, &out_rows);
        }
    }
    if (ctx_seq > 0) {
        slot_last_t = cur_pos;
    }
    const bool warmup = names.find("inp_mixed_slots_dummy");
    if (warmup) {  // the warm-up sequence must not make the first real prompt clear the state
        seq->forget();
        seq_state_load(nullptr);
        slot_cell.assign((size_t) bdec_max_slots, -1);
        slot_last_t.assign((size_t) bdec_max_slots, -1);
    }
    return GGML_STATUS_SUCCESS;
}


gdn_mtp_env qwen38_27b::mtp_env() {
    gdn_mtp_env e;
    e.who          = "qwen38_27b";
    e.man          = &man;
    e.prm          = &prm;
    e.names        = &names;
    e.head         = &head;
    e.COS          = &COS;
    e.SIN          = &SIN;
    e.H            = H;
    e.ROT          = ROT;
    e.NBLK         = NBLK;
    e.kv_pages     = kv_pages;
    e.kv_cells     = kv_cells;
    e.target_bound = bound != nullptr;
    e.paged        = true;
    e.async        = true;
    for (auto & c : dec) {
        e.live.push_back(&c.in);
    }
    return e;
}

}  // namespace axera
