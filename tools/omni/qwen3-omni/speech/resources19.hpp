#pragma once
#include <ax_engine_api.h>
#include <ax_sys_api.h>

struct WaveResources {
    using Buffer=AX_ENGINE_IO_BUFFER_T;
    struct Graph {
        AX_ENGINE_HANDLE handle = nullptr;
        std::vector<uint8_t> bytes;
        AX_ENGINE_IO_INFO_T *info = nullptr;
    };
    std::map<std::string,Graph> graphs;
    std::vector<Buffer> allocations;
    WaveResources()=default;
    WaveResources(const WaveResources &)=delete;
    WaveResources &operator=(const WaveResources &)=delete;
    ~WaveResources() {
        for (auto &it:graphs) if (it.second.handle) AX_ENGINE_DestroyHandle(it.second.handle);
        for (const auto &b:allocations) AX_SYS_MemFree(b.phyAddr,b.pVirAddr);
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
              const std::string &directory="wave") {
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
        check(allocate_fn(&b.phyAddr, &b.pVirAddr, size, 128, reinterpret_cast<const AX_S8 *>("omni_m19")),
              "CMM " + std::to_string(size));
        allocations.push_back(b);
        return b;
    }

};
