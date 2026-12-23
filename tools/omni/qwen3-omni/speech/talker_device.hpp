#pragma once
#include <ax_engine_api.h>
#include <ax_sys_api.h>

// llama.cpp owns AX_SYS and AX_ENGINE for the entire process.
struct TalkerDevice {
    using Buffer = AX_ENGINE_IO_BUFFER_T;
    struct Invocation {
        std::vector<Buffer> inputs, outputs;
        AX_ENGINE_IO_T io{};
    };
    struct Graph {
        AX_ENGINE_HANDLE handle = nullptr;
        std::vector<uint8_t> bytes;
        AX_ENGINE_IO_INFO_T *info = nullptr;
    };
    Graph block, head;
    static constexpr int cap=2048;
    std::array<Invocation, layers+1> calls;
    std::vector<Buffer> allocations;

    ~TalkerDevice() {
        for (auto *g : {&head, &block}) if (g->handle) AX_ENGINE_DestroyHandle(g->handle);
        for (const auto &b : allocations) AX_SYS_MemFree(b.phyAddr, b.pVirAddr);

    }

    static void check(AX_S32 rc, const std::string &name) {
        if (rc) throw std::runtime_error(name + " SDK status " + std::to_string(rc));
    }

    static void abi(const AX_ENGINE_IOMETA_T &m, const json &e) {
        const std::string name = e.at("name");
        const auto dtype = e.at("dtype");
        require(dtype == "FLOAT" || dtype == "BFLOAT16" || dtype == "INT32", "unknown dtype");
        const auto type = dtype == "FLOAT" ? AX_ENGINE_DT_FLOAT32 :
                          dtype == "INT32" ? AX_ENGINE_DT_SINT32 : AX_ENGINE_DT_BFLOAT16;
        const auto shape = e.at("shape").get<std::vector<int>>();
        require(m.pName && m.pShape && name == m.pName && e.at("bytes") == m.nSize &&
                type == m.eDataType && m.nShapeSize == shape.size() &&
                std::equal(shape.begin(), shape.end(), m.pShape), "bad SDK tensor " + name);
        if (m.pStride) {
            int stride = 1;
            for (int i = int(shape.size())-1; i >= 0; --i) {
                require(m.pStride[i] == stride, "noncontiguous tensor " + name);
                stride *= shape[i];
            }
        }
    }

    void load(Graph &g, const json &layout, const std::string &key, unsigned ni, unsigned no,
              const std::string &directory="m14") {
        const std::string path = directory+"/"+key+".axmodel";
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        require(f && f.tellg() > 0 && f.tellg() < 1024*1024, "bad model " + key);
        g.bytes = read_exact<uint8_t>(path, f.tellg());
        check(AX_ENGINE_CreateHandle(&g.handle, g.bytes.data(), g.bytes.size()), "CreateHandle " + key);
        AX_ENGINE_NPU_SET_T affinity = 0;
        check(AX_ENGINE_SetAffinity(g.handle, 0xf), "SetAffinity");
        check(AX_ENGINE_GetAffinity(g.handle, &affinity), "GetAffinity");
        require(affinity == 15, "four cores required");
        check(AX_ENGINE_CreateContext(g.handle), "CreateContext");
        check(AX_ENGINE_GetIOInfo(g.handle, &g.info), "GetIOInfo");
        const auto &spec = layout.at("graphs").at(key);
        require(g.info && g.info->pInputs && g.info->pOutputs && g.info->nInputSize == ni &&
                g.info->nOutputSize == no && spec.at("inputs").size() == ni && spec.at("outputs").size() == no,
                "wrong I/O count " + key);
        for (unsigned i = 0; i < ni; ++i) abi(g.info->pInputs[i], spec.at("inputs").at(i));
        for (unsigned i = 0; i < no; ++i) abi(g.info->pOutputs[i], spec.at("outputs").at(i));
    }

    Buffer allocate(AX_U32 size, bool cached) {
        Buffer b{};
        b.nSize = size;
        const auto allocate_fn = cached ? AX_SYS_MemAllocCached : AX_SYS_MemAlloc;
        check(allocate_fn(&b.phyAddr, &b.pVirAddr, size, 128, reinterpret_cast<const AX_S8 *>("omni_m18")),
              "CMM " + std::to_string(size));
        allocations.push_back(b);
        return b;
    }

    void open(const json &layout) {
        allocations.reserve(540);
        load(block, layout, std::to_string(cap), 20, 7);
        load(head, layout, "head", 3, 2);
        uint64_t total = 0;
        for (int i = 0; i <= layers; ++i) {
            const bool last = i == layers;
            auto &call = calls[i];
            const auto *meta = (last ? head : block).info;
            std::string name = last ? "head" : std::to_string(i+100).substr(1);
            std::ifstream weights("m14/weights/"+name+".bin", std::ios::binary);
            require(bool(weights), "cannot open weights " + name);
            for (unsigned j = 0; j < meta->nInputSize; ++j) {
                const unsigned size = meta->pInputs[j].nSize;
                Buffer b{};
                if (j == 0 && i > 0) {
                    // Each block consumes the previous device result without a round trip.
                    b = calls[i-1].outputs[0];
                } else if (!last && (j == 3 || j == 4) && i > 0) {
                    b = calls[0].inputs[j];
                } else if (j < (last ? 1U : 5U)) {
                    b = allocate(size, false);
                } else {
                    b = allocate(size, true);
                    require(bool(weights.read(static_cast<char *>(b.pVirAddr), size)), "short weights " + name);
                    check(AX_SYS_MflushCache(b.phyAddr, b.pVirAddr, size), "weight flush");
                    total += size;
                }
                require(b.nSize == size, "chained tensor size mismatch");
                call.inputs.push_back(b);
            }
            require(weights.peek() == EOF, "trailing weights " + name);
            for (unsigned j = 0; j < meta->nOutputSize; ++j)
                call.outputs.push_back(allocate(meta->pOutputs[j].nSize, false));
            call.io.nBatchSize = 1;
            call.io.nInputSize = call.inputs.size(); call.io.pInputs = call.inputs.data();
            call.io.nOutputSize = call.outputs.size(); call.io.pOutputs = call.outputs.data();
        }
        require(total == layout.at("weight_bytes"), "weight byte mismatch");
        std::cerr << "verified four-core ABI, resident weight bytes " << total << '\n';
    }

    void reset() {
        for (int i=0;i<layers;++i) for (int j : {1,2}) {
            auto &b=calls[i].inputs[j];
            require(b.nSize==2*(cap-1)*128*sizeof(float),"incorrect KV capacity");
            std::memset(b.pVirAddr,0,b.nSize);
        }
        asm volatile("dsb sy" ::: "memory");
    }

    void run(int pos,const Feed &feed,const Cursor &cursor,Frame &output,bool head_needed) {
        const auto &mask=cursor.mask;
        auto &in = calls.front().inputs;
        std::memcpy(in[0].pVirAddr, feed.x.data(), sizeof(feed.x));
        std::memcpy(in[3].pVirAddr, feed.cs.data(), sizeof(feed.cs));
        if (pos==0) std::memcpy(in[4].pVirAddr,mask.data(),mask.size()*sizeof(float));
        else static_cast<float *>(in[4].pVirAddr)[pos-1]=0.f;
        asm volatile("dsb sy" ::: "memory");
        for (int i = 0; i < layers+int(head_needed); ++i) {
            auto &call = calls[i];
            const int status = AX_ENGINE_RunSync(i == layers ? head.handle : block.handle, &call.io);
            if (status) check(status, "RunSync position " + std::to_string(pos) + " stage " + std::to_string(i));
            if (i == layers || pos == cap-1) continue;
            for (int j : {1, 2}) {
                const float *src = static_cast<const float *>(call.outputs[j].pVirAddr);
                auto *dst = static_cast<float *>(call.inputs[j].pVirAddr);
                for (int g = 0; g < 2; ++g)
                    std::memcpy(dst+(g*(cap-1)+pos)*128, src+g*128, 128*sizeof(float));
            }
        }
        asm volatile("dsb sy" ::: "memory");
        if (!head_needed) return;
        std::memcpy(output.hidden.data(), calls.back().outputs[0].pVirAddr, sizeof(output.hidden));
        std::memcpy(output.scores.data(), calls.back().outputs[1].pVirAddr, sizeof(output.scores));
    }
};
