#pragma once

#include <algorithm>
#include <cstdint>

namespace axera::omni {

inline bool last_position(int outputs, int tokens, const int32_t * rows) {
    // A single-token batch and an all-output batch have no row-index tensor.
    return outputs == 0 || (outputs == 1 && (tokens == 1 || rows[0] == tokens - 1));
}

template<class Profiles>
auto select_prefill(Profiles & profiles, int rows, bool last_only, int full_heads) {
    // seqstate includes the replayed prefix in rows. Only an ordinary last-token
    // request can use a single-head graph. end() selects the original wide graph.
    return std::find_if(profiles.begin(), profiles.end(), [&](const auto & p) {
        return rows <= p.width && (last_only || p.heads == full_heads);
    });
}

} // namespace axera::omni
