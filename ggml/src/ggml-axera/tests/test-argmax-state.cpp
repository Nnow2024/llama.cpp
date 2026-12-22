// Host unit tests for argmax_state multi-slot all-greedy hint, idempotent configure, and T > 16 publish/take.
#include "../core/argmax_state.h"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

// Minimal runtime stubs for host-only testing without private NPU SDK headers.
static uint32_t g_test_n_seq_max = 1;

uint32_t axera_n_seq_max() {
    return g_test_n_seq_max;
}

std::atomic<uint64_t> axera_graph_epoch{ 1 };

using namespace axera;

int main() {
    // 1. Per-batch all-greedy hint defaults false and toggles cleanly.
    assert(!argmax_batch_all_greedy());
    argmax_set_batch_all_greedy(true);
    assert(argmax_batch_all_greedy());
    argmax_set_batch_all_greedy(false);
    assert(!argmax_batch_all_greedy());

    // 2. Multi-slot configure supports up to 128 rows and preserves state when another slot configures non-greedy.
    g_test_n_seq_max = 8;
    argmax_reset();
    assert(argmax_configure(true, nullptr, 0) == 128);
    assert(argmax_wanted());
    // A non-greedy slot calling configure(false) must not disable the shared multi-slot argmax flag.
    assert(argmax_configure(false, nullptr, 0) == 0);
    assert(argmax_wanted());

    // 3. Publish & take T = 24 rows (e.g. 3 slots x 8 verify rows, exceeding old 16-row cap).
    constexpr int VOCAB = 16;
    constexpr int T24   = 24;
    std::vector<float>   logits((size_t) T24 * VOCAB, -1.0f);
    std::vector<int32_t> ids(T24);
    std::vector<float>   vals(T24);
    for (int r = 0; r < T24; ++r) {
        const int32_t id = r % VOCAB;
        const float   v  = 10.0f + (float) r * 0.25f;
        ids[(size_t) r]  = id;
        vals[(size_t) r] = v;
        logits[(size_t) r * VOCAB + (size_t) id] = v;
    }
    const size_t stride_bytes = (size_t) VOCAB * sizeof(float);
    assert(argmax_publish(ids.data(), vals.data(), T24, logits.data(), stride_bytes));
    assert(argmax_published() == T24);

    // Idempotent configure with identical suppress list must not clear published rows.
    assert(argmax_configure(true, nullptr, 0) == 128);
    assert(argmax_published() == T24);

    for (int r = 0; r < T24; ++r) {
        int32_t out_id    = -1;
        float   out_logit = 0.0f;
        assert(argmax_take(r, logits.data() + (size_t) r * VOCAB, &out_id, &out_logit) == 1);
        assert(out_id == ids[(size_t) r]);
        assert(out_logit == vals[(size_t) r]);
    }

    // 4. Publish boundary: T = 128 succeeds, T = 129 rejected cleanly.
    std::vector<float>   logits128((size_t) 128 * 4, 0.0f);
    std::vector<int32_t> ids128(128, 1);
    std::vector<float>   vals128(128, 3.5f);
    assert(argmax_publish(ids128.data(), vals128.data(), 128, logits128.data(), 4 * sizeof(float)));
    std::vector<int32_t> ids129(129, 1);
    std::vector<float>   vals129(129, 3.5f);
    assert(!argmax_publish(ids129.data(), vals129.data(), 129, logits128.data(), 4 * sizeof(float)));

    // 5. Single-slot configure(false) resets enabled state and clears publications.
    g_test_n_seq_max = 1;
    assert(argmax_configure(false, nullptr, 0) == 0);
    assert(!argmax_wanted());
    assert(argmax_published() == 0);

    printf("test-argmax-state: PASS\n");
    return 0;
}
