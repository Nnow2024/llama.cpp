#pragma once
// Live five-layer M15 predictor.
#include <ax_engine_api.h>
#include <ax_sys_api.h>

namespace cp {
// The llama.cpp runtime owns AX_ENGINE.
struct PredictorDevice {
    using Buffer = AX_ENGINE_IO_BUFFER_T;
    AX_ENGINE_HANDLE handle = nullptr;
    Bytes model;
    std::array<Buffer,18> in{};
    std::array<Buffer,3> out{};
    std::vector<Buffer> allocations;
    Buffer head_bank{};
    AX_ENGINE_IO_T io{};
    const float *cs = nullptr, *attention = nullptr;

    ~PredictorDevice() {
        if (handle) AX_ENGINE_DestroyHandle(handle);
        for (const auto &b : allocations) AX_SYS_MemFree(b.phyAddr,b.pVirAddr);
    }

    static void check(AX_S32 rc,const std::string &op) {
        if (rc) throw std::runtime_error(op+" failed, SDK status "+std::to_string(rc));
    }

    static void copy_in(const Buffer &b,const void *src,size_t bytes) {
        require(b.nSize == bytes,"inconsistent input bytes");
        std::memcpy(b.pVirAddr,src,bytes);
        check(AX_SYS_MflushCache(b.phyAddr,b.pVirAddr,b.nSize),"input flush");
    }

    static void copy_out(const Buffer &b,void *dest,size_t bytes) {
        require(b.nSize == bytes,"inconsistent output bytes");
        check(AX_SYS_MinvalidateCache(b.phyAddr,b.pVirAddr,b.nSize),"output invalidate");
        std::memcpy(dest,b.pVirAddr,bytes);
    }

    Buffer allocate(AX_U32 bytes, bool cached = true) {
        Buffer b{};
        b.nSize = bytes;
        const auto alloc = cached ? AX_SYS_MemAllocCached : AX_SYS_MemAlloc;
        check(alloc(&b.phyAddr,&b.pVirAddr,bytes,128,
                                    reinterpret_cast<const AX_S8 *>("omni_cp")),"CMM allocation");
        allocations.push_back(b);
        return b;
    }

    static void validate(const AX_ENGINE_IOMETA_T &meta,const json &entry) {
        const std::string name = entry.at("name");
        const auto type = entry.at("dtype")=="FLOAT" ? AX_ENGINE_DT_FLOAT32 : AX_ENGINE_DT_BFLOAT16;
        const auto shape = entry.at("shape").get<std::vector<int>>();
        require(meta.pName && meta.pShape && name==meta.pName && meta.nSize==entry.at("bytes") &&
                meta.eDataType==type && meta.nShapeSize==shape.size() &&
                std::equal(shape.begin(),shape.end(),meta.pShape),"SDK ABI mismatch at "+name);
        if (meta.pStride) {
            int stride=1;
            for (int i=int(shape.size())-1; i>=0; --i) {
                require(meta.pStride[i]==stride,"noncontiguous SDK tensor "+name);
                stride *= shape[i];
            }
        }
    }

    void update_cache(int pos,const State &k,const State &v) {
        if (pos>=heads) return;
        for(int i=0;i<kv_size/width;++i) {
            const size_t offset=(i*heads+pos)*width;
            std::memcpy(static_cast<float *>(in[1].pVirAddr)+offset,k.data()+i*width,width*sizeof(float));
            std::memcpy(static_cast<float *>(in[2].pVirAddr)+offset,v.data()+i*width,width*sizeof(float));
        }
    }
    void open(Assets &a) {
        model=read_file(a.spec.at("model").get<std::string>());
        cs=a.floats("cs",steps*width);
        attention=a.floats("attention",steps*steps);
        allocations.reserve(21);
        check(AX_ENGINE_CreateHandle(&handle,model.data(),model.size()),"AX_ENGINE_CreateHandle");
        AX_ENGINE_NPU_SET_T active=0;
        check(AX_ENGINE_SetAffinity(handle,0xf),"AX_ENGINE_SetAffinity");
        check(AX_ENGINE_GetAffinity(handle,&active),"AX_ENGINE_GetAffinity");
        require(active==0xf,"four-core affinity required");
        check(AX_ENGINE_CreateContext(handle),"AX_ENGINE_CreateContext");
        AX_ENGINE_IO_INFO_T *info=nullptr;
        check(AX_ENGINE_GetIOInfo(handle,&info),"AX_ENGINE_GetIOInfo");
        require(info && info->nInputSize==in.size() && info->nOutputSize==out.size(),"unexpected IO count");
        const auto &abi=a.spec.at("io");
        for (size_t i=0; i<in.size(); ++i) {
            auto &meta=info->pInputs[i];
            validate(meta,abi.at("inputs").at(i));
            if (i==17) {
                require(meta.nSize==2*H*V,"head size");
                head_bank=allocate(heads*meta.nSize);
                copy_in(head_bank,a.part("heads",heads*H*V,2),head_bank.nSize);
                continue;
            }
            // Keep the two KV buffers uncached and resident for all sixteen steps.
            in[i]=allocate(meta.nSize, i != 1 && i != 2);
            if (i>=5) {
                const int element=meta.eDataType==AX_ENGINE_DT_FLOAT32 ? 4 : 2;
                copy_in(in[i],a.part(meta.pName,meta.nSize/element,element),meta.nSize);
            }
        }
        for (size_t i=0; i<out.size(); ++i) {
            auto &meta=info->pOutputs[i];
            validate(meta,abi.at("outputs").at(i));
            out[i]=allocate(meta.nSize);
            check(AX_SYS_MflushCache(out[i].phyAddr,out[i].pVirAddr,out[i].nSize),"initial output flush");
        }
        io.pInputs=in.data(); io.nInputSize=in.size();
        io.pOutputs=out.data(); io.nOutputSize=out.size();
        io.nBatchSize=1;
        require(in[1].nSize==sizeof(Past) && in[2].nSize==sizeof(Past),"KV size");
    }

    void run(int pos, const Row &x, State &k, State &v, Scores &result, double &sync_ms) {
        copy_in(in[0],x.data(),sizeof(x));
        if (!pos) {
            std::memset(in[1].pVirAddr,0,sizeof(Past));
            std::memset(in[2].pVirAddr,0,sizeof(Past));
        }
        // Publish uncached host writes before the next device dispatch.
        asm volatile("dsb sy" ::: "memory");
        copy_in(in[3],cs+pos*width,width*sizeof(float));
        copy_in(in[4],attention+pos*steps,steps*sizeof(float));
        // The seed step populates KV only. Position 1 begins with the same first output head.
        const size_t offset = std::max(0,pos-1)*2*V*H;
        in[17]=head_bank;
        in[17].phyAddr += offset;
        in[17].pVirAddr = static_cast<uint8_t *>(head_bank.pVirAddr)+offset;
        in[17].nSize = 2*H*V;
        const auto start=std::chrono::steady_clock::now();
        int rc = AX_ENGINE_RunSync(handle,&io);
        const auto end=std::chrono::steady_clock::now();
        check(rc,"AX_ENGINE_RunSync position "+std::to_string(pos));
        sync_ms=std::chrono::duration<double,std::milli>(end-start).count();
        copy_out(out[0],k.data(),sizeof(k));
        copy_out(out[1],v.data(),sizeof(v));
        copy_out(out[2],result.data(),sizeof(result));
        update_cache(pos,k,v);
    }
};
}  // namespace cp
