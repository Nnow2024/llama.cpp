// Axera NPU backend core: multi-chip collective communication implementation.
#include "comm.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace axera {

namespace {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

#if defined(__AVX2__)
bool ar_simd_enabled() {
    const char * env = std::getenv("GGML_AXERA_AR_SIMD");
    return !(env && env[0] == '0' && env[1] == '\0');
}
#endif

}  // namespace

comm_mode parse_comm_mode(const std::string & s) {
    if (s.empty() || s == "none" || s == "single") return comm_mode::NONE;
    if (s == "inproc" || s == "shm") return comm_mode::INPROC_SHM;
    if (s == "axccl") return comm_mode::AXCCL_RING;
    if (s == "neulink_host" || s == "neulink_ring") return comm_mode::NEULINK_HOST_RING;
    if (s == "neulink_in_graph" || s == "route_k") return comm_mode::NEULINK_IN_GRAPH;
    return comm_mode::INPROC_SHM;
}

const char * comm_mode_name(comm_mode m) {
    switch (m) {
        case comm_mode::NONE:              return "none";
        case comm_mode::INPROC_SHM:        return "inproc_shm";
        case comm_mode::AXCCL_RING:        return "axccl_ring";
        case comm_mode::NEULINK_HOST_RING: return "neulink_host_ring";
        case comm_mode::NEULINK_IN_GRAPH:  return "neulink_in_graph";
    }
    return "unknown";
}

ar_mode parse_ar_mode(const std::string & s) {
    if (s == "axccl") return ar_mode::AXCCL;
    if (s == "shm" || s == "inproc") return ar_mode::SHM;
    return ar_mode::AUTO;
}

const char * ar_mode_name(ar_mode m) {
    switch (m) {
        case ar_mode::AUTO:  return "auto";
        case ar_mode::AXCCL: return "axccl";
        case ar_mode::SHM:   return "shm";
    }
    return "auto";
}

ar_mode resolve_ar_mode_from_env() {
    const char * env = std::getenv("GGML_AXERA_AR_MODE");
    if (!env || !env[0]) {
        return ar_mode::AUTO;
    }
    return parse_ar_mode(env);
}

void reduce_sum_bf16_4_scalar(const uint16_t * p0,
                              const uint16_t * p1,
                              const uint16_t * p2,
                              const uint16_t * p3,
                              uint16_t *       out,
                              size_t           n_elems) {
    for (size_t i = 0; i < n_elems; ++i) {
        // Exact deterministic chip order: (((p0 + p1) + p2) + p3) in FP32 -> single RNE BF16 round.
        const float acc = ((bf16_to_f32(p0[i]) + bf16_to_f32(p1[i])) + bf16_to_f32(p2[i])) + bf16_to_f32(p3[i]);
        out[i]          = f32_to_bf16(acc);
    }
}

void reduce_sum_bf16_4_exact(const uint16_t * p0,
                             const uint16_t * p1,
                             const uint16_t * p2,
                             const uint16_t * p3,
                             uint16_t *       out,
                             size_t           n_elems) {
    size_t i = 0;
#if defined(__AVX2__)
    if (ar_simd_enabled() && n_elems >= 8) {
        const __m256i mask_abs  = _mm256_set1_epi32(0x7FFFFFFF);
        const __m256i exp_inf   = _mm256_set1_epi32(0x7F800000);
        const __m256i rne_bias  = _mm256_set1_epi32(0x00007FFF);
        const __m256i one_i32   = _mm256_set1_epi32(1);
        const __m256i qnan_bit  = _mm256_set1_epi32(0x0040);

        auto load8_bf16_to_f32 = [](const uint16_t * ptr) -> __m256 {
            const __m128i h16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ptr));
            const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h16), 16);
            return _mm256_castsi256_ps(u32);
        };

        for (; i + 8 <= n_elems; i += 8) {
            const __m256 v0  = load8_bf16_to_f32(p0 + i);
            const __m256 v1  = load8_bf16_to_f32(p1 + i);
            const __m256 v2  = load8_bf16_to_f32(p2 + i);
            const __m256 v3  = load8_bf16_to_f32(p3 + i);
            const __m256 sum = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(v0, v1), v2), v3);

            const __m256i u         = _mm256_castps_si256(sum);
            const __m256i abs_u     = _mm256_and_si256(u, mask_abs);
            const __m256i is_nan    = _mm256_cmpgt_epi32(abs_u, exp_inf);
            const __m256i lsb       = _mm256_and_si256(_mm256_srli_epi32(u, 16), one_i32);
            const __m256i round     = _mm256_add_epi32(rne_bias, lsb);
            const __m256i norm_bf16 = _mm256_srli_epi32(_mm256_add_epi32(u, round), 16);
            const __m256i nan_bf16  = _mm256_or_si256(_mm256_srli_epi32(u, 16), qnan_bit);
            const __m256i res_u32   = _mm256_blendv_epi8(norm_bf16, nan_bf16, is_nan);

            const __m128i lo  = _mm256_castsi256_si128(res_u32);
            const __m128i hi  = _mm256_extracti128_si256(res_u32, 1);
            const __m128i p16 = _mm_packus_epi32(lo, hi);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), p16);
        }
    }
#endif
    if (i < n_elems) {
        reduce_sum_bf16_4_scalar(p0 + i, p1 + i, p2 + i, p3 + i, out + i, n_elems - i);
    }
}

struct posix_shm_allreduce::shm_header {
    static constexpr uint32_t READY_MAGIC = 0xD541A802U;
    std::atomic<uint32_t> ready_magic;
    uint32_t              world;
    uint64_t              max_elems;
    std::atomic<uint32_t> write_done[posix_shm_allreduce::MAX_RANKS];
    std::atomic<uint32_t> read_done[posix_shm_allreduce::MAX_RANKS];
    // Followed by 64-byte aligned uint16_t payload[MAX_RANKS][max_elems].
};

posix_shm_allreduce::~posix_shm_allreduce() {
    release();
}

bool posix_shm_allreduce::init(int rank, int world, const std::string & shm_name, size_t max_elems, int spin_iters) {
    release();
#if defined(__linux__)
    if (rank < 0 || world <= 0 || world > MAX_RANKS || rank >= world || shm_name.empty() || max_elems == 0) {
        return false;
    }
    const size_t hdr_bytes     = (sizeof(shm_header) + 63u) & ~size_t(63u);
    const size_t payload_bytes = (size_t) world * max_elems * sizeof(uint16_t);
    const size_t total_bytes   = hdr_bytes + payload_bytes;

    std::string norm_name = shm_name;
    if (norm_name[0] != '/') {
        norm_name = "/" + norm_name;
    }

    int fd = -1;
    if (rank == 0) {
        ::shm_unlink(norm_name.c_str());
        fd = ::shm_open(norm_name.c_str(), O_CREAT | O_RDWR, 0666);
        if (fd < 0) return false;
        if (::ftruncate(fd, (off_t) total_bytes) != 0) {
            ::close(fd);
            ::shm_unlink(norm_name.c_str());
            return false;
        }
    } else {
        for (int attempt = 0; attempt < 4000; ++attempt) {
            fd = ::shm_open(norm_name.c_str(), O_RDWR, 0666);
            if (fd >= 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (fd < 0) return false;
    }

    void * mp = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mp == MAP_FAILED) {
        ::close(fd);
        if (rank == 0) ::shm_unlink(norm_name.c_str());
        return false;
    }

    auto * hdr = static_cast<shm_header *>(mp);
    if (rank == 0) {
        std::memset(mp, 0, hdr_bytes);
        hdr->world     = (uint32_t) world;
        hdr->max_elems = (uint64_t) max_elems;
        hdr->ready_magic.store(shm_header::READY_MAGIC, std::memory_order_release);
    } else {
        int spins = 0;
        while (hdr->ready_magic.load(std::memory_order_acquire) != shm_header::READY_MAGIC) {
            if (spins < spin_iters) {
                ++spins;
                cpu_relax();
            } else {
                std::this_thread::yield();
            }
        }
        if ((int) hdr->world != world || (size_t) hdr->max_elems < max_elems) {
            ::munmap(mp, total_bytes);
            ::close(fd);
            return false;
        }
    }

    rank_       = rank;
    world_      = world;
    max_elems_  = max_elems;
    map_bytes_  = total_bytes;
    spin_iters_ = spin_iters;
    fd_         = fd;
    region_     = mp;
    epoch_      = 0;
    shm_name_   = norm_name;
    scratch_.assign(max_elems_, 0);
    return true;
#else
    (void) rank;
    (void) world;
    (void) shm_name;
    (void) max_elems;
    (void) spin_iters;
    return false;
#endif
}

void posix_shm_allreduce::release() {
#if defined(__linux__)
    // Exact reverse order of creation: munmap -> close -> shm_unlink (rank 0).
    if (region_) {
        ::munmap(region_, map_bytes_);
        region_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (rank_ == 0 && !shm_name_.empty()) {
        ::shm_unlink(shm_name_.c_str());
    }
#endif
    scratch_.clear();
    shm_name_.clear();
    rank_      = -1;
    world_     = 0;
    max_elems_ = 0;
    map_bytes_ = 0;
    epoch_     = 0;
}

bool posix_shm_allreduce::all_reduce_sum_bf16(const uint16_t * send_bf16, uint16_t * recv_bf16, size_t n_elems) {
    if (!region_ || n_elems > max_elems_) {
        return false;
    }
    if (n_elems == 0) {
        return true;
    }
    if (world_ == 1) {
        if (recv_bf16 != send_bf16) {
            std::memcpy(recv_bf16, send_bf16, n_elems * sizeof(uint16_t));
        }
        return true;
    }

    auto *       hdr       = static_cast<shm_header *>(region_);
    const size_t hdr_bytes = (sizeof(shm_header) + 63u) & ~size_t(63u);
    uint16_t *   payload   = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(region_) + hdr_bytes);

    auto wait_ge = [&](const std::atomic<uint32_t> & flag, uint32_t target) {
        int spins = 0;
        while (flag.load(std::memory_order_acquire) < target) {
            if (spins < spin_iters_) {
                ++spins;
                cpu_relax();
            } else {
                std::this_thread::yield();
            }
        }
    };

    const uint32_t ep = ++epoch_;
    if (ep > 1) {
        const uint32_t prev = ep - 1;
        for (int r = 0; r < world_; ++r) {
            wait_ge(hdr->read_done[r], prev);
        }
    }

    uint16_t * my_slot = payload + (size_t) rank_ * max_elems_;
    std::memcpy(my_slot, send_bf16, n_elems * sizeof(uint16_t));
    hdr->write_done[rank_].store(ep, std::memory_order_release);

    for (int r = 0; r < world_; ++r) {
        wait_ge(hdr->write_done[r], ep);
    }

    uint16_t * dst = (recv_bf16 != send_bf16) ? recv_bf16 : scratch_.data();
    if (world_ == 4) {
        const uint16_t * p0 = payload + 0u * max_elems_;
        const uint16_t * p1 = payload + 1u * max_elems_;
        const uint16_t * p2 = payload + 2u * max_elems_;
        const uint16_t * p3 = payload + 3u * max_elems_;
        reduce_sum_bf16_4_exact(p0, p1, p2, p3, dst, n_elems);
    } else {
        for (size_t i = 0; i < n_elems; ++i) {
            float acc = 0.0f;
            for (int r = 0; r < world_; ++r) {
                acc += bf16_to_f32(payload[(size_t) r * max_elems_ + i]);
            }
            dst[i] = f32_to_bf16(acc);
        }
    }

    hdr->read_done[rank_].store(ep, std::memory_order_release);
    if (dst != recv_bf16) {
        std::memcpy(recv_bf16, dst, n_elems * sizeof(uint16_t));
    }
    return true;
}

rank_barrier::rank_barrier(int n, int spin_iters) : n_(std::max(1, n)), spin_iters_(spin_iters) {}

void rank_barrier::wait() {
    if (n_ <= 1) return;
    const int gen = generation_.load(std::memory_order_acquire);
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) == n_ - 1) {
        arrived_.store(0, std::memory_order_relaxed);
        generation_.store(gen + 1, std::memory_order_release);
        return;
    }
    int spins = 0;
    while (generation_.load(std::memory_order_acquire) == gen) {
        if (spins < spin_iters_) {
            ++spins;
            cpu_relax();
        } else {
            std::this_thread::yield();
        }
    }
}

comm_group::comm_group(const comm_options & opts)
    : opts_(opts),
      active_ar_mode_(opts.ar_policy == ar_mode::SHM ? ar_mode::SHM : opts.ar_policy),
      barrier_(opts.world, opts.spin_iters),
      in_ptrs_(std::max(1, opts.world), nullptr),
      ar_seq_(std::max(1, opts.world), 0),
      rank_calls_(std::max(1, opts.world)),
      rank_bytes_(std::max(1, opts.world)) {
    if (opts_.world <= 1) {
        opts_.world = 1;
        opts_.mode  = comm_mode::NONE;
    }
    out_ptrs_[0].assign((size_t) opts_.world, nullptr);
    out_ptrs_[1].assign((size_t) opts_.world, nullptr);
    for (int r = 0; r < opts_.world; ++r) {
        rank_calls_[r].store(0, std::memory_order_relaxed);
        rank_bytes_[r].store(0, std::memory_order_relaxed);
    }
}

comm_group::~comm_group() = default;

bool comm_group::notify_axccl_status(uint32_t status_code) {
    if (status_code == 0) {
        return true;
    }
    if (status_code == AXERA_AXCCL_UNSUPPORTED_OP && opts_.ar_policy == ar_mode::AUTO) {
        active_ar_mode_.store(ar_mode::SHM, std::memory_order_release);
        return true;
    }
    return false;
}

void comm_group::all_gather(int rank, const void * src, void * dst, size_t shard_bytes) {
    rank_calls_[rank].fetch_add(1, std::memory_order_relaxed);
    rank_bytes_[rank].fetch_add(shard_bytes * (size_t) opts_.world, std::memory_order_relaxed);
    if (opts_.world == 1) {
        if (dst != src && shard_bytes > 0) std::memcpy(dst, src, shard_bytes);
        return;
    }
    if (opts_.mode == comm_mode::NEULINK_IN_GRAPH) {
        return;
    }
    in_ptrs_[rank] = src;
    barrier_.wait();
    uint8_t * out = static_cast<uint8_t *>(dst);
    for (int r = 0; r < opts_.world; ++r) {
        if (shard_bytes > 0) {
            std::memcpy(out + (size_t) r * shard_bytes, in_ptrs_[r], shard_bytes);
        }
    }
    barrier_.wait();
}

void comm_group::all_reduce_sum_bf16(int rank, uint16_t * data, size_t n_elems) {
    rank_calls_[rank].fetch_add(1, std::memory_order_relaxed);
    rank_bytes_[rank].fetch_add(n_elems * sizeof(uint16_t), std::memory_order_relaxed);
    if (opts_.world == 1 || opts_.mode == comm_mode::NEULINK_IN_GRAPH || n_elems == 0) {
        return;
    }
    // 2-slot ping-pong staging: only 2 barriers per AllReduce (slot^1 protects trailing memcpy).
    const int slot = (int) (ar_seq_[rank]++ & 1ULL);
    out_ptrs_[slot][rank] = data;
    if (rank == 0) {
        const size_t need = n_elems * sizeof(uint16_t);
        if (scratch_[slot].size() < need) scratch_[slot].resize(need);
    }
    barrier_.wait();

    uint16_t *   reduced = reinterpret_cast<uint16_t *>(scratch_[slot].data());
    const size_t chunk   = (n_elems + (size_t) opts_.world - 1) / (size_t) opts_.world;
    const size_t beg     = std::min((size_t) rank * chunk, n_elems);
    const size_t end     = std::min(beg + chunk, n_elems);

    if (opts_.world == 4) {
        const uint16_t * p0 = static_cast<const uint16_t *>(out_ptrs_[slot][0]) + beg;
        const uint16_t * p1 = static_cast<const uint16_t *>(out_ptrs_[slot][1]) + beg;
        const uint16_t * p2 = static_cast<const uint16_t *>(out_ptrs_[slot][2]) + beg;
        const uint16_t * p3 = static_cast<const uint16_t *>(out_ptrs_[slot][3]) + beg;
        reduce_sum_bf16_4_exact(p0, p1, p2, p3, reduced + beg, end - beg);
    } else {
        for (size_t i = beg; i < end; ++i) {
            float acc = 0.0f;
            for (int r = 0; r < opts_.world; ++r) {
                acc += bf16_to_f32(static_cast<const uint16_t *>(out_ptrs_[slot][r])[i]);
            }
            reduced[i] = f32_to_bf16(acc);
        }
    }
    barrier_.wait();
    std::memcpy(data, reduced, n_elems * sizeof(uint16_t));
}

void comm_group::all_reduce_sum_f32(int rank, float * data, size_t n_elems) {
    rank_calls_[rank].fetch_add(1, std::memory_order_relaxed);
    rank_bytes_[rank].fetch_add(n_elems * sizeof(float), std::memory_order_relaxed);
    if (opts_.world == 1 || opts_.mode == comm_mode::NEULINK_IN_GRAPH || n_elems == 0) {
        return;
    }
    const int slot = (int) (ar_seq_[rank]++ & 1ULL);
    out_ptrs_[slot][rank] = data;
    if (rank == 0) {
        const size_t need = n_elems * sizeof(float);
        if (scratch_[slot].size() < need) scratch_[slot].resize(need);
    }
    barrier_.wait();

    float *      reduced = reinterpret_cast<float *>(scratch_[slot].data());
    const size_t chunk   = (n_elems + (size_t) opts_.world - 1) / (size_t) opts_.world;
    const size_t beg     = std::min((size_t) rank * chunk, n_elems);
    const size_t end     = std::min(beg + chunk, n_elems);

    if (opts_.world == 4) {
        const float * p0 = static_cast<const float *>(out_ptrs_[slot][0]);
        const float * p1 = static_cast<const float *>(out_ptrs_[slot][1]);
        const float * p2 = static_cast<const float *>(out_ptrs_[slot][2]);
        const float * p3 = static_cast<const float *>(out_ptrs_[slot][3]);
        for (size_t i = beg; i < end; ++i) {
            reduced[i] = ((p0[i] + p1[i]) + p2[i]) + p3[i];
        }
    } else {
        for (size_t i = beg; i < end; ++i) {
            float acc = 0.0f;
            for (int r = 0; r < opts_.world; ++r) {
                acc += static_cast<const float *>(out_ptrs_[slot][r])[i];
            }
            reduced[i] = acc;
        }
    }
    barrier_.wait();
    std::memcpy(data, reduced, n_elems * sizeof(float));
}

void comm_group::reduce_scatter_sum_bf16(int rank, const uint16_t * src_full, uint16_t * dst_local, size_t local_elems) {
    rank_calls_[rank].fetch_add(1, std::memory_order_relaxed);
    rank_bytes_[rank].fetch_add(local_elems * sizeof(uint16_t), std::memory_order_relaxed);
    if (local_elems == 0) {
        return;
    }
    if (opts_.world == 1) {
        if (dst_local != src_full) {
            std::memcpy(dst_local, src_full, local_elems * sizeof(uint16_t));
        }
        return;
    }
    if (opts_.mode == comm_mode::NEULINK_IN_GRAPH) {
        return;
    }
    const int slot = (int) (ar_seq_[rank]++ & 1ULL);
    out_ptrs_[slot][rank] = const_cast<uint16_t *>(src_full);
    barrier_.wait();

    const size_t off = (size_t) rank * local_elems;
    if (opts_.world == 4) {
        const uint16_t * p0 = static_cast<const uint16_t *>(out_ptrs_[slot][0]) + off;
        const uint16_t * p1 = static_cast<const uint16_t *>(out_ptrs_[slot][1]) + off;
        const uint16_t * p2 = static_cast<const uint16_t *>(out_ptrs_[slot][2]) + off;
        const uint16_t * p3 = static_cast<const uint16_t *>(out_ptrs_[slot][3]) + off;
        reduce_sum_bf16_4_exact(p0, p1, p2, p3, dst_local, local_elems);
    } else {
        for (size_t i = 0; i < local_elems; ++i) {
            float acc = 0.0f;
            for (int r = 0; r < opts_.world; ++r) {
                const uint16_t * pr = static_cast<const uint16_t *>(out_ptrs_[slot][r]) + off;
                acc += bf16_to_f32(pr[i]);
            }
            dst_local[i] = f32_to_bf16(acc);
        }
    }
    barrier_.wait();
}

void comm_group::broadcast(int rank, void * data, size_t bytes, int root) {
    rank_calls_[rank].fetch_add(1, std::memory_order_relaxed);
    rank_bytes_[rank].fetch_add(bytes, std::memory_order_relaxed);
    if (opts_.world == 1 || bytes == 0) return;
    if (rank == root) in_ptrs_[root] = data;
    barrier_.wait();
    if (rank != root) std::memcpy(data, in_ptrs_[root], bytes);
    barrier_.wait();
}

bool comm_group::commit(int rank, uint64_t expected_calls, bool abort_on_mismatch) {
    const uint64_t actual = rank_calls_[rank].load(std::memory_order_relaxed);
    const bool     ok     = (actual == expected_calls);
    if (!ok && abort_on_mismatch) {
        std::fprintf(stderr, "axera comm: rank %d collective count mismatch (got %llu, expected %llu)\n",
                     rank, (unsigned long long) actual, (unsigned long long) expected_calls);
        std::abort();
    }
    barrier_.wait();
    return ok;
}

void comm_group::reset_step_counters(int rank) {
    rank_calls_[rank].store(0, std::memory_order_relaxed);
    rank_bytes_[rank].store(0, std::memory_order_relaxed);
}

}  // namespace axera
