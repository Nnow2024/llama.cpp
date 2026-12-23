// Exercise the same profile contracts and selection code as the AXERA adapter, without a board.
#include "../models/moe_gqa/omni-prefill.h"
#include <cassert>
#include <cstdio>
#include <vector>

int main() {
    using namespace axera::omni;
    struct profile { int width, heads; };
    std::vector<profile> all = {{256,1}, {1024,1}, {1536,1}, {4096,1}};
    const int32_t early = 0, final = 1423;
    assert(last_position(0, 1424, nullptr));
    assert(last_position(1, 1, nullptr));
    assert(last_position(1, 1424, &final));
    assert(!last_position(1, 1424, &early));
    assert(!last_position(2, 1424, &final));
    assert(!last_position(1424, 1424, nullptr));
    for (int n = 1; n <= 4096; ++n) {
        auto it = select_prefill(all, n, true, 256);
        assert(it != all.end());
        assert(it->width == (n <= 256 ? 256 : n <= 1024 ? 1024 : n <= 1536 ? 1536 : 4096));
        assert(it->heads == 1);
        assert(select_prefill(all, n, false, 256) == all.end());
    }
    for (int prefix = 0; prefix < 256; ++prefix) {
        const int n = 1424 + prefix;
        assert(select_prefill(all, n, true, 256)->width == (prefix <= 112 ? 1536 : 4096));
    }
    assert(select_prefill(all, 4097, true, 256) == all.end());
    all.resize(2);
    assert(select_prefill(all, 1025, true, 256) == all.end());
    all[1].heads = 256;
    assert(select_prefill(all, 256, false, 256)->width == 1024);
    assert(select_prefill(all, 257, false, 256)->width == 1024);
    all.clear();
    assert(select_prefill(all, 1, true, 256) == all.end());
    std::puts("Omni profile selection PASS: 4096 lengths, 256 replay tails, output masks, legacy manifests");
}
