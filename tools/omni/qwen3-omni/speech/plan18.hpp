#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace batch18 {
constexpr int cap=2048, tile=64, top=6, experts=128, group=32, max_slots=512;
constexpr std::array<int,4> widths={128,512,1024,2048};
// Include up to 31 unused lanes per expert and up to three whole unused slots.
static_assert((cap-1)*top+experts*(group-1)+3*group <= max_slots*group);

inline int padded(int n) {
    if (n<=0 || n>=cap) throw std::invalid_argument("Talker prefix must leave a decode slot");
    return (n+tile-1)/tile*tile;
}

inline int width_index(int lo) {
    if (lo<0 || lo>=cap || lo%tile) throw std::invalid_argument("Talker tile offset");
    return int(std::lower_bound(widths.begin(),widths.end(),lo+tile)-widths.begin());
}

inline std::vector<float> causal(int lo,int n) {
    const int w=widths[width_index(lo)];
    if (lo>=padded(n)) throw std::invalid_argument("Talker tile outside prefix");
    std::vector<float> mask(tile*w,-1e9f);
    for (int j=0;j<tile;++j) std::fill_n(mask.data()+j*w,std::min(n,lo+j+1),0.f);
    return mask;
}

// Distribute exactly N opportunities for the Thinker to advance over 20 batched layers.
inline int tick_target(int layer,int lo,int n) {
    const int rows=padded(n);
    return (layer*rows+lo+tile)*n/(20*rows);
}

struct Schedule {
    int slots=0;
    std::vector<int32_t> expert, tok, loc;

    Schedule(int n,const int32_t *ids):loc(padded(n)*top,0) {
        std::array<int,experts> count{},next{};
        for (int t=0;t<n;++t) {
            auto first=ids+t*top;
            for (int rank=0;rank<top;++rank) {
                const int e=first[rank];
                if (e<0 || e>=experts || std::find(first,first+rank,e)!=first+rank)
                    throw std::runtime_error("invalid or duplicate Talker expert");
                ++count[e];
            }
        }
        for (int e=0;e<experts;++e) {
            next[e]=slots*group;
            const int num=(count[e]+group-1)/group;
            expert.insert(expert.end(),num,e);
            slots+=num;
        }
        slots=(slots+3)/4*4;
        if (slots>max_slots) throw std::runtime_error("Talker expert slot overflow");
        expert.resize(slots,0);
        tok.resize(slots*group,0);
        // Each real (token,rank) has exactly one physical expert row. The inverse
        // table is tile-major so every combine launch binds one contiguous [6,64].
        for (int t=0;t<n;++t) for (int rank=0;rank<top;++rank) {
            const int index=next[ids[t*top+rank]]++;
            tok[index]=t;
            loc[(t/tile*top+rank)*tile+t%tile]=index;
        }
    }
};
} // namespace batch18
