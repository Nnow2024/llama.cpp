#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <future>
#include <system_error>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

static inline bool omni_resize_simd() {
#if defined(__aarch64__)
    return true;
#elif defined(__x86_64__) && defined(__GNUC__)
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

// The 1080p horizontal bicubic pass typically spans 9 or 10 RGB pixels.
// Sum the first eight in parallel, then finish the remaining taps in scalar code.
// Keep the original signed 22-bit weights without quantizing to int16.
#if defined(__aarch64__)
static inline void omni_sum8(const uint8_t * p, const int32_t * k, int & r, int & g, int & b) {
    const uint8x8x3_t rgb = vld3_u8(p);
    const auto lo = vld1q_s32(k);
    const auto hi = vld1q_s32(k + 4);
    auto dot = [&](uint8x8_t channel) {
        const auto v = vmovl_u8(channel);
        const auto a = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v)));
        const auto z = vreinterpretq_s32_u32(vmovl_high_u16(v));
        return vaddvq_s32(vmlaq_s32(vmulq_s32(a, lo), z, hi));
    };
    r += dot(rgb.val[0]);
    g += dot(rgb.val[1]);
    b += dot(rgb.val[2]);
}
#elif defined(__x86_64__) && defined(__GNUC__)
// Load exactly 24 bytes, even when the kernel ends at the right edge.
__attribute__((target("avx2")))
static inline void omni_sum8(const uint8_t * p, const int32_t * k, int & r, int & g, int & b) {
    const auto first = _mm_loadu_si128((const __m128i *)p);
    const auto last = _mm_loadu_si128((const __m128i *)(p + 8));
    const auto weights = _mm256_loadu_si256((const __m256i *)k);
    // Each shuffle selects four bytes from each half. The second load starts
    // four bytes before pixel 4. Combine RGB pairwise sums before reducing lanes.
    const auto m = _mm_setr_epi8(0, 3, 6, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    __m256i prod[3];
    for (int c = 0; c < 3; ++c) {
        const auto a = _mm_shuffle_epi8(first, _mm_add_epi8(m, _mm_set1_epi8(c)));
        const auto z = _mm_shuffle_epi8(last, _mm_add_epi8(m, _mm_set1_epi8(c + 4)));
        prod[c] = _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_unpacklo_epi32(a, z)), weights);
    }
    const auto rg = _mm256_hadd_epi32(prod[0], prod[1]);
    const auto bb = _mm256_hadd_epi32(prod[2], prod[2]);
    const auto rgb = _mm256_hadd_epi32(rg, bb);
    const auto sum = _mm_add_epi32(_mm256_castsi256_si128(rgb), _mm256_extracti128_si256(rgb, 1));
    r += _mm_cvtsi128_si32(sum);
    g += _mm_extract_epi32(sum, 1);
    b += _mm_extract_epi32(sum, 2);
}
#else
static inline void omni_sum8(const uint8_t *, const int32_t *, int &, int &, int &) {}
#endif

// std::launch::async futures join on destruction, including when the caller or a
// worker throws. A failed thread launch leaves the remaining rows to the caller.
template<class F>
static void omni_rows(int rows, bool parallel, const F & run) {
    if (!parallel) {
        run(0, rows);
        return;
    }
    // Contiguous strips let the caller take more work when background cores
    // are busy or slower. Keep strips tall enough to amortize the filter overlap.
    const int height = std::max(16, (rows + 15) / 16);
    std::atomic<int> next{height};
    auto drain = [&] {
        while (true) {
            const int first = next.fetch_add(height, std::memory_order_relaxed);
            if (first >= rows) {
                return;
            }
            run(first, std::min(rows, first + height));
        }
    };
    std::future<void> workers[3];
    for (int i = 0; i < 3 && (i + 1) * height < rows; ++i) {
        try {
            workers[i] = std::async(std::launch::async, drain);
        } catch (const std::system_error &) {
            break;
        }
    }
    run(0, std::min(height, rows));
    drain();
    for (auto & worker : workers) {
        if (worker.valid()) {
            worker.get();
        }
    }
}
