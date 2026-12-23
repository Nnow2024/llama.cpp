#pragma once
#include "math17.hpp"

#if defined(AX_TARGET) || defined(WAVE_SIM)
#include "wave_device.hpp"
#else
// Reference for desktop profiling. Never selected by a device binary.
struct WaveBackend {
    explicit WaveBackend(const Weights &) {}
    double dense=0;
    json shapes;
    void reset_stats() { dense=0; shapes=json::array(); }
    Matrix run(const Matrix &x,const Tensor &w,const std::string &key) {
        auto t=Clock::now();
        auto y=matmul(x,w);
        double elapsed=ms(t);
        dense+=elapsed;
        shapes.push_back({key,x.rows,w.cols,w.rows,elapsed});
        return y;
    }
    void report(json &stats) const { stats["dense_ms"]=dense; stats["matrices"]=shapes; }
};
#endif
