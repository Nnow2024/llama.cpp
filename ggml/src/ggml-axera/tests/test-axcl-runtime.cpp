// Host unit tests for mc_device_runtime AXCL 3.1.0 In-Place AllReduce D2D staging & SHM fallback.
#include "../core/axcl_runtime.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace axera;

namespace {

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float    f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct trace_event {
    int          rank           = 0;
    std::string  op;
    const void * src            = nullptr;
    void *       dst            = nullptr;
    size_t       count          = 0;
    bool         on_comm_stream = false;
};

void test_ccl_inplace_d2d_staging_call_order() {
    mc_device_runtime rt;
    assert(rt.init(/*world=*/1, /*prefer_axcl=*/false));
    assert(rt.ccl_inplace());  // default ON for AXCL 3.1.0 2-hop C2C ring

    constexpr size_t kCount = 5120;
    mc_buffer send_buf = rt.alloc(0, kCount * sizeof(uint16_t));
    mc_buffer recv_buf = rt.alloc(0, kCount * sizeof(uint16_t));
    assert(send_buf.ptr && recv_buf.ptr && send_buf.ptr != recv_buf.ptr);

    std::vector<uint16_t> h_in(kCount), h_out(kCount, 0);
    for (size_t i = 0; i < kCount; ++i) {
        h_in[i] = f32_to_bf16(static_cast<float>((i % 17) + 1) * 0.25f);
    }
    assert(rt.memcpy_h2d(0, send_buf.ptr, h_in.data(), kCount * sizeof(uint16_t)));

    std::vector<trace_event> trace;
    rt.set_ccl_trace([&](int r, const char * op, const void * s, void * d, size_t n, bool comm_st) {
        trace.push_back({ r, op, s, d, n, comm_st });
    });

    // 1. Out-of-place buffers (send != recv) on compute stream -> D2D stage THEN in-place ccl_allreduce(recv, recv).
    assert(rt.ccl_allreduce_bf16(0, send_buf.ptr, recv_buf.ptr, kCount, /*on_comm_stream=*/false));
    assert(trace.size() == 2);
    assert(trace[0].op == "memcpy_d2d");
    assert(trace[0].src == send_buf.ptr && trace[0].dst == recv_buf.ptr && trace[0].count == kCount && !trace[0].on_comm_stream);
    assert(trace[1].op == "ccl_allreduce_inplace");
    assert(trace[1].src == recv_buf.ptr && trace[1].dst == recv_buf.ptr && trace[1].count == kCount && !trace[1].on_comm_stream);

    auto st = rt.stats(0);
    assert(st.ccl_d2d_stages == 1);
    assert(st.ccl_axccl_calls == 1);
    assert(st.bytes_d2d == kCount * sizeof(uint16_t));

    assert(rt.memcpy_d2h(0, h_out.data(), recv_buf.ptr, kCount * sizeof(uint16_t)));
    for (size_t i = 0; i < kCount; ++i) {
        assert(h_out[i] == h_in[i]);
    }

    // 2. Out-of-place buffers on comm stream -> both D2D and in-place AllReduce use comm_stream.
    trace.clear();
    assert(rt.ccl_allreduce_bf16(0, send_buf.ptr, recv_buf.ptr, kCount, /*on_comm_stream=*/true));
    assert(trace.size() == 2);
    assert(trace[0].op == "memcpy_d2d" && trace[0].on_comm_stream);
    assert(trace[1].op == "ccl_allreduce_inplace" && trace[1].on_comm_stream);
    assert(rt.stats(0).ccl_d2d_stages == 2);

    // 3. Already in-place (send == recv) -> zero redundant D2D copy, direct in-place AllReduce.
    trace.clear();
    assert(rt.ccl_allreduce_bf16(0, recv_buf.ptr, recv_buf.ptr, kCount, /*on_comm_stream=*/false));
    assert(trace.size() == 1);
    assert(trace[0].op == "ccl_allreduce_inplace");
    assert(trace[0].src == recv_buf.ptr && trace[0].dst == recv_buf.ptr);
    assert(rt.stats(0).ccl_d2d_stages == 2);

    // 4. Verified OFF fallback (GGML_AXERA_CCL_INPLACE=0 / set_ccl_inplace(false)) -> out-of-place direct call.
    rt.set_ccl_inplace(false);
    trace.clear();
    assert(rt.ccl_allreduce_bf16(0, send_buf.ptr, recv_buf.ptr, kCount, /*on_comm_stream=*/false));
    assert(trace.size() == 1);
    assert(trace[0].op == "ccl_allreduce_outofplace");
    assert(trace[0].src == send_buf.ptr && trace[0].dst == recv_buf.ptr);
    assert(rt.stats(0).ccl_d2d_stages == 2);

    rt.free(recv_buf);
    rt.free(send_buf);
    rt.finalize();
    std::printf("[PASS] test_ccl_inplace_d2d_staging_call_order\n");
}

void test_ccl_inplace_auto_fallback_to_shm_on_0x80305b04() {
    constexpr int    kWorld = 4;
    constexpr size_t kCount = 256;
    const std::string tag   = "/tmp/dsv41_rt_test_" + std::to_string(static_cast<long>(::getpid()));

    mc_device_runtime rt;
    assert(rt.init(kWorld, /*prefer_axcl=*/false));
    rt.set_ar_mode(ar_mode::AUTO);
    rt.set_ccl_inplace(true);
    rt.set_sim_ccl_status(AXERA_AXCCL_UNSUPPORTED_OP);

    std::vector<mc_buffer> send_b(kWorld), recv_b(kWorld);
    for (int r = 0; r < kWorld; ++r) {
        assert(rt.init_ccl_mp(r, kWorld, tag));
        send_b[r] = rt.alloc(r, kCount * sizeof(uint16_t));
        recv_b[r] = rt.alloc(r, kCount * sizeof(uint16_t));
        std::vector<uint16_t> vals(kCount, f32_to_bf16(static_cast<float>(r + 1)));
        assert(rt.memcpy_h2d(r, send_b[r].ptr, vals.data(), kCount * sizeof(uint16_t)));
    }

    // Call 1: D2D stages -> axCclAllReduce returns 0x80305b04 -> transparent SHM AVX2 fallback (sum = 1+2+3+4 = 10).
    std::vector<std::thread> ths;
    for (int r = 0; r < kWorld; ++r) {
        ths.emplace_back([&, r]() {
            assert(rt.ccl_allreduce_bf16(r, send_b[r].ptr, recv_b[r].ptr, kCount, false));
            assert(rt.using_shm_ar(r));
            // Call 2: latched SHM directly (no extra D2D stage or AXCCL retry).
            assert(rt.ccl_allreduce_bf16(r, send_b[r].ptr, recv_b[r].ptr, kCount, false));
        });
    }
    for (auto & t : ths) t.join();

    for (int r = 0; r < kWorld; ++r) {
        auto st = rt.stats(r);
        assert(st.ccl_d2d_stages == 1);
        assert(st.ccl_axccl_calls == 1);
        assert(st.ccl_shm_calls == 2);
        std::vector<uint16_t> out(kCount, 0);
        assert(rt.memcpy_d2h(r, out.data(), recv_b[r].ptr, kCount * sizeof(uint16_t)));
        for (size_t i = 0; i < kCount; ++i) {
            assert(std::fabs(bf16_to_f32(out[i]) - 10.0f) < 1e-3f);
        }
        rt.free(recv_b[r]);
        rt.free(send_b[r]);
    }
    rt.finalize();
    std::printf("[PASS] test_ccl_inplace_auto_fallback_to_shm_on_0x80305b04\n");
}

}  // namespace

int main() {
    test_ccl_inplace_d2d_staging_call_order();
    test_ccl_inplace_auto_fallback_to_shm_on_0x80305b04();
    std::printf("test-axcl-runtime: ALL PASS\n");
    return 0;
}
