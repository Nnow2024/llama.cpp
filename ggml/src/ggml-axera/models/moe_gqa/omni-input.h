#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <cstring>
#include <vector>

namespace axera::omni {

// Match only the unscaled Q8_0 embedding path. Adapters, different padding,
// transformed weights and unsupported layouts must run through llm_input.
template<int Hidden, int Planes, class Pool>
bool gather_input(const ggml_tensor * view, int rows, ggml_bf16_t * dst, Pool & pool) {
    constexpr int stride = Hidden * (Planes + 1);
    if (!view || view->op != GGML_OP_VIEW || view->view_offs || view->type != GGML_TYPE_F32 ||
        view->ne[0] != Hidden || view->ne[1] != rows || view->nb[1] != stride*sizeof(float)) {
        return false;
    }
    auto * full = view->src[0];
    if (!full || full->ne[0] != stride || full->ne[1] != rows || !ggml_is_matrix(full)) {
        return false;
    }
    const bool mixed = full->op == GGML_OP_SET_ROWS;
    auto * pad = mixed ? full->src[0] : full;
    if (!pad || pad->op != GGML_OP_PAD || pad->op_params[0] != 0 || pad->op_params[1] != stride-Hidden ||
        pad->op_params[8] || pad->ne[0] != stride || !ggml_is_matrix(pad)) {
        return false;
    }
    auto * get = pad->src[0];
    if (!get || get->op != GGML_OP_GET_ROWS || get->ne[0] != Hidden || get->ne[1] != pad->ne[1]) {
        return false;
    }
    auto * table = get->src[0];
    auto * ids = get->src[1];
    auto input = [](const ggml_tensor * t, ggml_type type) {
        return t && t->op == GGML_OP_NONE && t->data && t->type == type && ggml_is_contiguous(t);
    };
    if (!input(table, GGML_TYPE_Q8_0) || !ggml_is_matrix(table) || table->ne[0] != Hidden ||
        !input(ids, GGML_TYPE_I32) || !ggml_is_vector(ids) || ids->ne[0] != get->ne[1] || ids->ne[0] > rows) {
        return false;
    }
    const float * media = nullptr;
    std::vector<int32_t> tokens(rows, -1);
    const int64_t * slots = nullptr;
    if (mixed) {
        auto * dup = full->src[2];
        auto * idx = full->src[1];
        if (!dup || dup->op != GGML_OP_DUP || !input(dup->src[0], GGML_TYPE_F32) ||
            !ggml_are_same_shape(dup->src[0], full) || !input(idx, GGML_TYPE_I64) ||
            !ggml_is_vector(idx) || idx->ne[0] != ids->ne[0]) {
            return false;
        }
        media = static_cast<const float *>(dup->src[0]->data);
        slots = static_cast<const int64_t *>(idx->data);
    }
    for (int i = 0; i < ids->ne[0]; ++i) {
        const int64_t r = mixed ? slots[i] : i;
        const int32_t id = static_cast<const int32_t *>(ids->data)[i];
        if (r < 0 || r >= rows || tokens[r] >= 0 || id < 0 || id >= table->ne[1]) {
            return false;
        }
        tokens[r] = id;
    }
    // Use the same row dequantizer and BF16 conversion as the generic CPU path.
    // Only the temporary F32 padding, duplicate and scatter are eliminated.
    const auto unpack = ggml_get_type_traits(table->type)->to_float;
    pool.run(rows, [&](int64_t r) {
        auto * out = dst + r*stride;
        if (tokens[r] < 0) {
            ggml_fp32_to_bf16_row(media + r*stride, out, stride);
        } else {
            float row[Hidden];
            unpack(static_cast<const char *>(table->data) + tokens[r]*table->nb[1], row, Hidden);
            ggml_fp32_to_bf16_row(row, out, Hidden);
            std::memset(out + Hidden, 0, (stride-Hidden)*sizeof(*out));
        }
    });
    return true;
}

} // namespace axera::omni
