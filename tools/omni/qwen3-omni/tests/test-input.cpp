// Exercise the input shortcut against the GGML CPU implementation, including all DeepStack planes.
#include "ggml-cpu.h"
#include "omni-input.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

struct serial_pool {
    template<class F>
    void run(int n, F f) {
        for (int i = 0; i < n; ++i) {
            f(i);
        }
    }
};

int main() {
    constexpr int h = 2048, rows = 17, width = 4 * h;
    auto * ctx = ggml_init({16u << 20, nullptr, false});
    auto * table = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, h, 32);
    std::vector<float> data(h * 32);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(i * 0.03125);
    }
    ggml_quantize_chunk(GGML_TYPE_Q8_0, data.data(), table->data, 0, 32, h, nullptr);
    serial_pool pool;
    for (int n : {rows, 1, 7, 16}) {
        auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        auto * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n);
        auto * slots = static_cast<int64_t *>(idx->data);
        for (int i = 0; i < n; ++i) {
            static_cast<int32_t *>(ids->data)[i] = (i * 7) % 32;
            slots[i] = (i * 5 + 3) % rows;
        }
        auto * media = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
        for (int i = 0; i < rows * width; ++i) {
            static_cast<float *>(media->data)[i] = data[i % data.size()];
        }
        auto * pad = ggml_pad(ctx, ggml_get_rows(ctx, table, ids), width - h, 0, 0, 0);
        auto * full = n == rows ? pad : ggml_set_rows(ctx, ggml_dup(ctx, media), pad, idx);
        auto * view = ggml_view_2d(ctx, full, h, rows, full->nb[1], 0);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, view);
        assert(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS);
        std::vector<ggml_bf16_t> got(rows * width), ref(rows * width);
        ggml_fp32_to_bf16_row(static_cast<float *>(full->data), ref.data(), ref.size());
        auto gather = [&] { return axera::omni::gather_input<h, 3>(view, rows, got.data(), pool); };
        assert(gather() && !std::memcmp(ref.data(), got.data(), got.size() * sizeof(got[0])));
        pad->op_params[0] = 1;
        assert(!gather());
        pad->op_params[0] = 0;
        if (n < rows) {
            const auto first = slots[0];
            slots[0] = rows;
            assert(!gather());
            if (n > 1) {
                slots[0] = slots[1];
                assert(!gather());
            }
            slots[0] = first;
        }
        static_cast<int32_t *>(ids->data)[0] = 32;
        assert(!gather());
    }
    ggml_free(ctx);
    puts("PASS Q8_0 input packing, BF16 planes, rejected slots, token IDs and padding");
}
