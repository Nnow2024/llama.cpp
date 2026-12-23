#pragma once
#include "capture.hpp"
#include <nlohmann/json.hpp>
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Hidden = std::array<float,1024>;
using Codes = std::array<int32_t,16>;
using Scores = std::array<float,3072>;
struct Feed { Hidden x; std::array<float,128> cs; };
static_assert(sizeof(Feed)==4608 && sizeof(Codes)==64);

inline double ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
inline void require(bool ok, const std::string &reason) {
    if (!ok) throw std::runtime_error(reason);
}
template<class T> std::vector<T> read_exact(const std::string &path,size_t n) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    require(f && f.tellg()==std::streamoff(n*sizeof(T)),"invalid length: "+path);
    f.seekg(0);
    std::vector<T> v(n);
    if (n) require(bool(f.read(reinterpret_cast<char *>(v.data()),n*sizeof(T))),"read: "+path);
    return v;
}
inline float fp16(uint16_t h) {
    // GGML Q8_0 stores one IEEE half scale per 32 signed bytes.
    unsigned e=(h>>10)&31, m=h&1023;
    if (e==31) throw std::runtime_error("nonfinite embedding scale");
    float v=e ? std::ldexp(float(1024+m),int(e)-25) : std::ldexp(float(m),-24);
    return (h&0x8000) ? -v : v;
}
struct Matrix {
    int rows=0, cols=0;
    std::vector<float> v;
    Matrix()=default;
    Matrix(int r,int c):rows(r),cols(c),v(size_t(r)*c) {}
    float *operator[](int i){ return v.data()+size_t(i)*cols; }
    const float *operator[](int i) const { return v.data()+size_t(i)*cols; }
};
struct Tensor {
    int rows,cols;
    bool blocked;
    std::vector<float> v;
};
struct Weights {
    json spec=json::parse(std::ifstream("speech.json"));
    std::map<std::string,Tensor> tensors;
    Weights() {
        require(spec.at("version")==1 && spec.at("bytes")==463515010 && spec.at("weights").size()==240,"speech manifest");
        std::ifstream file("speech.bf16",std::ios::binary|std::ios::ate);
        size_t bytes=spec.at("bytes");
        require(file && file.tellg()==std::streamoff(bytes),"speech archive size");
        std::vector<uint16_t> raw;
        for (auto &item:spec.at("weights").items()) {
            auto &t=item.value();
            auto dims=t.at("shape").get<std::vector<int>>();
            require(dims.size()==1 || dims.size()==2,"tensor rank");
            int rows=dims.size()==1?1:dims[0],cols=dims.back();
            size_t start=t.at("offset"),n=size_t(rows)*cols;
            bool blocked=t.at("blocked");
            require(rows>0 && cols>0 && (!blocked || rows%16==0) && start<=bytes && n<=(bytes-start)/2,"tensor layout");
            raw.resize(n);
            file.seekg(start);
            require(bool(file.read(reinterpret_cast<char *>(raw.data()),n*2)),"weight read");
            Tensor param{rows,cols,blocked,std::vector<float>(n)};
            std::transform(raw.begin(),raw.end(),param.v.begin(),expand_bf16);
            tensors.emplace(item.key(),std::move(param));
        }
    }
    const Tensor &at(const std::string &key) const {
        auto it=tensors.find(key);
        if (it==tensors.end()) throw std::runtime_error("missing tensor "+key);
        return it->second;
    }
    const float *flat(const std::string &key,size_t n) const {
        const auto &t=at(key);
        require(!t.blocked && t.v.size()==n,"shape "+key);
        return t.v.data();
    }
};

// One weight tile serves six time positions. Accumulate in FP32 in input order.
// Blocking K keeps the current 16 output channels in L1 across adjacent rows.
template<int M>
inline void tile17(const float * __restrict x, int stride, const float * __restrict w, int count,
                   float * __restrict y, int width, bool accumulate) {
#ifdef __aarch64__
    float32x4_t s[M][4];
    for (int i=0;i<M;++i) for (int j=0;j<4;++j)
        s[i][j]=accumulate?vld1q_f32(y+i*width+j*4):vdupq_n_f32(0);
    for (int k=0;k<count;++k) {
        auto a=vld1q_f32(w),b=vld1q_f32(w+4),c=vld1q_f32(w+8),d=vld1q_f32(w+12);
        for (int i=0;i<M;++i) {
            float f=x[i*stride+k];
            s[i][0]=vfmaq_n_f32(s[i][0],a,f);
            s[i][1]=vfmaq_n_f32(s[i][1],b,f);
            s[i][2]=vfmaq_n_f32(s[i][2],c,f);
            s[i][3]=vfmaq_n_f32(s[i][3],d,f);
        }
        w+=16;
    }
    for (int i=0;i<M;++i) for (int j=0;j<4;++j) vst1q_f32(y+i*width+j*4,s[i][j]);
#else
    float s[M][16]{};
    if (accumulate) for (int i=0;i<M;++i) std::copy_n(y+i*width,16,s[i]);
    for (int k=0;k<count;++k) {
        for (int i=0;i<M;++i) {
            float f=x[i*stride+k];
            #pragma omp simd
            for (int j=0;j<16;++j) s[i][j]+=w[j]*f;
        }
        w+=16;
    }
    for (int i=0;i<M;++i) std::copy_n(s[i],16,y+i*width);
#endif
}

inline Matrix matmul(const Matrix &x,const Tensor &w) {
    require(w.blocked && w.cols==x.cols && w.rows%16==0,"blocked matmul shape");
    const int m=x.rows,n=w.rows,k=x.cols;
    Matrix y(m,n);
    const int mr=96, kr=256;
    #pragma omp parallel for collapse(2) schedule(static) if(int64_t(m)*n*k>150000)
    for (int rb=0;rb<m;rb+=mr) for (int j=0;j<n;j+=16) {
        const int limit=std::min(m,rb+mr);
        for (int kk=0;kk<k;kk+=kr) {
            const int count=std::min(kr,k-kk);
            const float *weights=w.v.data()+size_t(j)*k+kk*16;
            int i=rb;
            for (;i+6<=limit;i+=6) tile17<6>(x[i]+kk,k,weights,count,y[i]+j,n,kk>0);
            for (;i+2<=limit;i+=2) tile17<2>(x[i]+kk,k,weights,count,y[i]+j,n,kk>0);
            if (i<limit) tile17<1>(x[i]+kk,k,weights,count,y[i]+j,n,kk>0);
        }
    }
    return y;
}
inline Matrix linear(const Matrix &x,const Weights &w,const std::string &name,bool bias=true) {
    Matrix y=matmul(x,w.at(name+".weight"));
    if (bias) {
        const float *b=w.flat(name+".bias",y.cols);
        for (int i=0;i<y.rows;++i) for (int j=0;j<y.cols;++j) y[i][j]+=b[j];
    }
    return y;
}
inline float silu(float x) { return x/(1.f+std::exp(-x)); }
