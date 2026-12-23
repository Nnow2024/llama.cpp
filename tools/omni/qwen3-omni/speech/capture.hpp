#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

inline float expand_bf16(uint16_t x) {
    uint32_t word = uint32_t(x) << 16;
    float f;
    std::memcpy(&f,&word,4);
    return f;
}

// The prefill kernel can split a single logical request across multiple pages.
// Slots are indexed by rows, independently of the three compressed image positions.
struct Capture {
    std::vector<std::pair<int,int>> spans;
    std::vector<float> hidden;
    std::vector<int> slot;
    int rows = 0, copied = 0;
    bool valid = true;
    void add(int start, int count) { spans.emplace_back(start,count); }
    void begin(int n) {
        if (n<1 || n>4096) throw std::invalid_argument("invalid capture size");
        rows=n;
        slot.assign(rows,-1);
        int next=0, end=0;
        for (auto [start,count] : spans) {
            if (start<end || count<1 || start>n-count) throw std::invalid_argument("invalid media span");
            for (int i=0;i<count;++i) slot[start+i]=next++;
            end=start+count;
        }
        hidden.resize(size_t(next)*2048);
    }
    void page(int64_t first, int n, const uint16_t *data) noexcept {
        if (!data || n<1 || first<0 || first>rows-n) { valid=false; return; }
        for (int r=0;r<n;++r) {
            auto &idx=slot[first+r];
            if (idx==-1) continue;
            if (idx<0) { valid=false; return; }
            float *dst=hidden.data()+size_t(idx)*2048;
            for (int j=0;j<2048;++j) dst[j]=expand_bf16(data[r*2048+j]);
            idx=-2;
            ++copied;
        }
    }
    bool complete() const {
        return valid && size_t(copied)*2048==hidden.size() &&
            std::all_of(hidden.begin(),hidden.end(),[](float x){return std::isfinite(x);});
    }
};
