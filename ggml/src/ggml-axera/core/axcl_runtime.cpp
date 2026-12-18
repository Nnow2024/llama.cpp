#include "axcl_runtime.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <thread>

namespace axera {

namespace {

constexpr int32_t kAxclSucc            = 0;
constexpr int32_t kAxclVnpuDisable     = 0;
constexpr int32_t kAxclMallocHugeFirst = 0;
constexpr int32_t kAxclMemcpyH2D       = 1;
constexpr int32_t kAxclMemcpyD2H       = 2;
constexpr int32_t kAxclMemcpyD2D       = 3;
constexpr size_t   kAlignBytes          = 128;
constexpr uint32_t kAxclTaskBusy        = 0x80060089U;

// ABI-matched mirrors of AX_ENGINE_IO_BUFFER_T / AX_ENGINE_IO_T (SDK-header-free).
// Exact ABI match to AXCL 3.1.0 AX_ENGINE_IO_BUFFER_T (128 bytes on 64-bit) and AX_ENGINE_IO_T (128 bytes on 64-bit).
struct axcl_v2_io_buf {
    uint64_t phy_addr      = 0;
    void *   vir_addr      = nullptr;
    uint64_t n_size        = 0;
    int32_t * p_stride     = nullptr;
    uint8_t  n_stride_size = 0;
    uint64_t reserved[11]  = {};
};

struct axcl_v2_io_t {
    axcl_v2_io_buf * p_inputs      = nullptr;
    uint32_t         n_input_size  = 0;
    axcl_v2_io_buf * p_outputs     = nullptr;
    uint32_t         n_output_size = 0;
    uint32_t         n_batch_size  = 0;
    void *           p_io_setting  = nullptr;
    uint64_t         reserved[11]  = {};
};
#if defined(__LP64__) || defined(_WIN64)
static_assert(sizeof(axcl_v2_io_buf) == 128, "AX_ENGINE_IO_BUFFER_T ABI size mismatch");
static_assert(sizeof(axcl_v2_io_t) == 128, "AX_ENGINE_IO_T ABI size mismatch");
#endif

bool axcl_exec_v2_enabled() {
    const char * env = std::getenv("GGML_AXERA_EXEC_V2");
    return !(env && env[0] == '0' && env[1] == '\0');
}

std::string derive_shm_name(const std::string & key) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : key) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "/ggml_axera_ar_%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

}  // namespace

const char * mc_backend_name(mc_backend_kind kind) {
    return kind == mc_backend_kind::AXCL ? "axcl" : "host_sim";
}

struct mc_device_runtime::axcl_api {
    int32_t (*init)(const char *)                                                      = nullptr;
    int32_t (*finalize)(void)                                                          = nullptr;
    int32_t (*get_device_count)(uint32_t *)                                            = nullptr;
    int32_t (*set_device)(int32_t)                                                     = nullptr;
    int32_t (*reset_device)(int32_t)                                                   = nullptr;
    int32_t (*enable_peer_access)(int32_t, uint32_t)                                   = nullptr;
    int32_t (*create_context)(void **, int32_t)                                        = nullptr;
    int32_t (*destroy_context)(void *)                                                 = nullptr;
    int32_t (*set_current_context)(void *)                                             = nullptr;
    int32_t (*create_stream)(void **)                                                  = nullptr;
    int32_t (*destroy_stream)(void *)                                                  = nullptr;
    int32_t (*sync_stream)(void *)                                                     = nullptr;
    int32_t (*create_event)(void **)                                                   = nullptr;
    int32_t (*destroy_event)(void *)                                                   = nullptr;
    int32_t (*record_event)(void *, void *)                                            = nullptr;
    int32_t (*stream_wait_event)(void *, void *, uint32_t)                             = nullptr;
    int32_t (*malloc_host)(void **, size_t)                                            = nullptr;
    int32_t (*free_host)(void *)                                                       = nullptr;
    int32_t (*malloc_dev)(void **, size_t, int32_t)                                    = nullptr;
    int32_t (*free_dev)(void *)                                                        = nullptr;
    int32_t (*memcpy_sync)(void *, const void *, size_t, int32_t)                      = nullptr;
    int32_t (*memcpy_async)(void *, const void *, size_t, int32_t, void *)             = nullptr;
    int32_t (*engine_init)(int32_t)                                                    = nullptr;
    int32_t (*engine_finalize)(void)                                                   = nullptr;
    int32_t (*engine_load_file)(const char *, uint64_t *)                              = nullptr;
    int32_t (*engine_unload)(uint64_t)                                                 = nullptr;
    int32_t (*engine_create_ctx)(uint64_t, uint64_t *)                                 = nullptr;
    int32_t (*engine_get_io_info)(uint64_t, void **)                                   = nullptr;
    int32_t (*engine_destroy_io_info)(void *)                                          = nullptr;
    uint32_t (*engine_num_inputs)(void *)                                              = nullptr;
    uint32_t (*engine_num_outputs)(void *)                                             = nullptr;
    const char * (*engine_input_name)(void *, uint32_t)                                = nullptr;
    const char * (*engine_output_name)(void *, uint32_t)                               = nullptr;
    uint64_t (*engine_input_size)(void *, uint32_t, uint32_t)                          = nullptr;
    uint64_t (*engine_output_size)(void *, uint32_t, uint32_t)                         = nullptr;
    int32_t (*engine_create_io)(void *, void **)                                       = nullptr;
    int32_t (*engine_destroy_io)(void *)                                               = nullptr;
    int32_t (*engine_set_in)(void *, uint32_t, const void *, uint64_t)                 = nullptr;
    int32_t (*engine_set_out)(void *, uint32_t, const void *, uint64_t)                = nullptr;
    int32_t (*engine_exec)(uint64_t, uint64_t, uint32_t, void *)                       = nullptr;
    int32_t (*engine_exec_async)(uint64_t, uint64_t, uint32_t, void *, void *)         = nullptr;
    int32_t (*engine_exec_async_v2)(uint64_t, uint64_t, uint32_t, const void *, void *) = nullptr;

    // Optional libaxccl.so dynamic C2C entry points (resolved lazily in init_ccl_mp).
    void * ccl_so = nullptr;
    bool   ccl_inited = false;
    int (*ccl_init)() = nullptr;
    int (*ccl_finalize)() = nullptr;
    int (*ccl_get_root_info)(void *) = nullptr;
    int (*ccl_comm_init_root)(void **, int, const void *, int, int) = nullptr;
    int (*ccl_comm_register)(void *, void *, size_t, void **) = nullptr;
    int (*ccl_comm_deregister)(void *, void *) = nullptr;
    int (*ccl_allreduce)(const void *, void *, size_t, int, int, void *, void *) = nullptr;
    int (*ccl_allgather)(const void *, void *, size_t, int, void *, void *) = nullptr;
    int (*ccl_comm_finalize)(void *) = nullptr;
    int (*ccl_comm_destroy)(void *) = nullptr;
};

mc_device_runtime::mc_device_runtime() = default;

mc_device_runtime::~mc_device_runtime() {
    finalize();
}

bool mc_device_runtime::load_axcl_symbols() {
    const char * env_lib  = std::getenv("GGML_AXERA_AXCL_LIB");
    const char * lib_name = (env_lib && env_lib[0]) ? env_lib : "libaxcl_rt.so";
    dl_handle_            = dlopen(lib_name, RTLD_LAZY | RTLD_LOCAL);
    if (!dl_handle_) {
        return false;
    }

    auto sym = [&](auto & fn, const char * name) -> bool {
        fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(dl_handle_, name));
        return fn != nullptr;
    };

    api_ = std::make_unique<axcl_api>();
    const bool ok =
        sym(api_->init,                   "axclInit") &&
        sym(api_->finalize,               "axclFinalize") &&
        sym(api_->get_device_count,       "axclrtGetDeviceCount") &&
        sym(api_->set_device,             "axclrtSetDevice") &&
        sym(api_->reset_device,           "axclrtResetDevice") &&
        sym(api_->create_context,         "axclrtCreateContext") &&
        sym(api_->destroy_context,        "axclrtDestroyContext") &&
        sym(api_->set_current_context,    "axclrtSetCurrentContext") &&
        sym(api_->create_stream,          "axclrtCreateStream") &&
        sym(api_->destroy_stream,         "axclrtDestroyStream") &&
        sym(api_->sync_stream,            "axclrtSynchronizeStream") &&
        sym(api_->malloc_dev,             "axclrtMalloc") &&
        sym(api_->free_dev,               "axclrtFree") &&
        sym(api_->memcpy_sync,            "axclrtMemcpy") &&
        sym(api_->memcpy_async,           "axclrtMemcpyAsync") &&
        sym(api_->engine_init,            "axclrtEngineInit") &&
        sym(api_->engine_finalize,        "axclrtEngineFinalize") &&
        sym(api_->engine_load_file,       "axclrtEngineLoadFromFile") &&
        sym(api_->engine_unload,          "axclrtEngineUnload") &&
        sym(api_->engine_create_ctx,      "axclrtEngineCreateContext") &&
        sym(api_->engine_get_io_info,     "axclrtEngineGetIOInfo") &&
        sym(api_->engine_destroy_io_info, "axclrtEngineDestroyIOInfo") &&
        sym(api_->engine_num_inputs,      "axclrtEngineGetNumInputs") &&
        sym(api_->engine_num_outputs,     "axclrtEngineGetNumOutputs") &&
        sym(api_->engine_input_name,      "axclrtEngineGetInputNameByIndex") &&
        sym(api_->engine_output_name,     "axclrtEngineGetOutputNameByIndex") &&
        sym(api_->engine_input_size,      "axclrtEngineGetInputSizeByIndex") &&
        sym(api_->engine_output_size,     "axclrtEngineGetOutputSizeByIndex") &&
        sym(api_->engine_create_io,       "axclrtEngineCreateIO") &&
        sym(api_->engine_destroy_io,      "axclrtEngineDestroyIO") &&
        sym(api_->engine_set_in,          "axclrtEngineSetInputBufferByIndex") &&
        sym(api_->engine_set_out,         "axclrtEngineSetOutputBufferByIndex") &&
        sym(api_->engine_exec,            "axclrtEngineExecute") &&
        sym(api_->engine_exec_async,      "axclrtEngineExecuteAsync");

    // Optional symbols for events, pinned host memory, and ring P2P.
    (void) sym(api_->create_event,       "axclrtCreateEvent");
    (void) sym(api_->destroy_event,      "axclrtDestroyEvent");
    (void) sym(api_->record_event,       "axclrtRecordEvent");
    (void) sym(api_->stream_wait_event,  "axclrtStreamWaitEvent");
    (void) sym(api_->malloc_host,        "axclrtMallocHost");
    (void) sym(api_->free_host,          "axclrtFreeHost");
    (void) sym(api_->enable_peer_access, "axclrtDeviceEnablePeerAccess");
    (void) sym(api_->engine_exec_async_v2, "axclrtEngineExecuteAsyncV2");

    if (!ok) {
        api_.reset();
        dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }
    return ok;
}

bool mc_device_runtime::init(int world, bool prefer_axcl, const std::vector<int32_t> & device_ids) {
    finalize();
    world_          = world > 0 ? world : 1;
    ar_mode_        = resolve_ar_mode_from_env();
    ccl_inplace_    = true;
    if (const char * env_inp = std::getenv("GGML_AXERA_CCL_INPLACE")) {
        ccl_inplace_ = (std::atoi(env_inp) != 0);
    }
    sim_ccl_status_ = 0;
    ranks_.clear();
    ranks_.reserve(world_);
    for (int r = 0; r < world_; ++r) {
        auto ctx       = std::make_unique<rank_ctx>();
        ctx->device_id = (r < (int) device_ids.size()) ? device_ids[r] : r;
        ranks_.push_back(std::move(ctx));
    }

    if (const char * env_wm = std::getenv("AXERA_STREAM_SYNC_WATERMARK")) {
        const long v = std::strtol(env_wm, nullptr, 10);
        if (v >= 0 && v <= 4096) {
            stream_watermark_ = (uint32_t) v;
        }
    }
    const char * env_backend = std::getenv("GGML_AXERA_MC_BACKEND");
    const bool   force_sim   = env_backend && std::strcmp(env_backend, "sim") == 0;

    if (prefer_axcl && !force_sim && load_axcl_symbols()) {
        uint32_t dev_count = 0;
        if (api_->init(nullptr) == kAxclSucc &&
            api_->get_device_count(&dev_count) == kAxclSucc &&
            (int) dev_count >= world_) {
            bool ok = true;
            for (int r = 0; r < world_ && ok; ++r) {
                const int32_t dev = ranks_[r]->device_id;
                ok = (api_->set_device(dev) == kAxclSucc) &&
                     (api_->create_context(&ranks_[r]->context, dev) == kAxclSucc) &&
                     (api_->set_current_context(ranks_[r]->context) == kAxclSucc) &&
                     (api_->engine_init(kAxclVnpuDisable) == kAxclSucc) &&
                     (api_->create_stream(&ranks_[r]->stream) == kAxclSucc) &&
                     (api_->create_stream(&ranks_[r]->dma_stream) == kAxclSucc) &&
                     (api_->create_stream(&ranks_[r]->comm_stream) == kAxclSucc);
                if (ok && api_->create_event) {
                    api_->create_event(&ranks_[r]->dma_done_event);
                    api_->create_event(&ranks_[r]->compute_done_event);
                    api_->create_event(&ranks_[r]->comm_done_event);
                }
            }
            if (ok && world_ > 1 && api_->enable_peer_access) {
                for (int r = 0; r < world_; ++r) {
                    api_->set_current_context(ranks_[r]->context);
                    api_->enable_peer_access(ranks_[(r + 1) % world_]->device_id, 0);
                    if (world_ > 2) {
                        api_->enable_peer_access(ranks_[(r + world_ - 1) % world_]->device_id, 0);
                    }
                }
            }
            if (ok) {
                kind_        = mc_backend_kind::AXCL;
                initialized_ = true;
                return true;
            }
            for (auto & r : ranks_) {
                destroy_rank(*r, /*reset_dev=*/false);
            }
            api_->finalize();
        }
        api_.reset();
        dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }

    kind_        = mc_backend_kind::HOST_SIM;
    initialized_ = true;
    return true;
}

void mc_device_runtime::destroy_rank(rank_ctx & r, bool reset_dev) {
    // Exact reverse order: Sync -> SHM release -> CommFinalize/Destroy -> Events -> Streams -> Engine -> Context -> Reset.
    r.shm_ar.release();
    r.shm_host_in.clear();
    r.shm_host_out.clear();
    r.ccl_use_shm = false;

    if (r.context && api_) {
        api_->set_current_context(r.context);
        for (void * st : { r.stream, r.dma_stream, r.comm_stream }) {
            if (st && api_->sync_stream) {
                api_->sync_stream(st);
            }
        }
        if (r.ccl_comm && api_->ccl_comm_finalize) {
            for (void * h : r.ccl_regs) {
                if (h && api_->ccl_comm_deregister) api_->ccl_comm_deregister(r.ccl_comm, h);
            }
            r.ccl_regs.clear();
            api_->ccl_comm_finalize(r.ccl_comm);
            if (api_->ccl_comm_destroy) api_->ccl_comm_destroy(r.ccl_comm);
            r.ccl_comm = nullptr;
        }
        for (void ** ev : { &r.comm_done_event, &r.compute_done_event, &r.dma_done_event }) {
            if (*ev && api_->destroy_event) {
                api_->destroy_event(*ev);
                *ev = nullptr;
            }
        }
        for (void ** st : { &r.comm_stream, &r.dma_stream, &r.stream }) {
            if (*st) {
                api_->destroy_stream(*st);
                *st = nullptr;
            }
        }
        api_->engine_finalize();
        api_->destroy_context(r.context);
        r.context = nullptr;
    }
    if (reset_dev && api_ && api_->reset_device) {
        api_->reset_device(r.device_id);
    }
}

void mc_device_runtime::finalize() {
    if (!initialized_) return;
    if (kind_ == mc_backend_kind::AXCL && api_) {
        for (auto & r : ranks_) {
            destroy_rank(*r, /*reset_dev=*/true);
        }
        if (api_->ccl_inited && api_->ccl_finalize) {
            api_->ccl_finalize();
            api_->ccl_inited = false;
        }
        if (api_->ccl_so) {
            dlclose(api_->ccl_so);
            api_->ccl_so = nullptr;
        }
        api_->finalize();
    } else {
        for (auto & r : ranks_) {
            r->shm_ar.release();
            r->shm_host_in.clear();
            r->shm_host_out.clear();
            r->ccl_use_shm = false;
        }
    }
    api_.reset();
    if (dl_handle_) {
        dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }
    ranks_.clear();
    initialized_ = false;
}

bool mc_device_runtime::bind_thread(int rank) const {
    if (kind_ != mc_backend_kind::AXCL) {
        return true;
    }
    return api_->set_current_context(ranks_[rank]->context) == kAxclSucc;
}

mc_buffer mc_device_runtime::alloc(int rank, size_t bytes) {
    mc_buffer b;
    b.rank  = rank;
    b.bytes = bytes;
    if (bytes == 0) {
        return b;
    }
    if (kind_ == mc_backend_kind::AXCL) {
        bind_thread(rank);
        void * p = nullptr;
        if (api_->malloc_dev(&p, bytes, kAxclMallocHugeFirst) == kAxclSucc) {
            b.ptr = p;
        }
        return b;
    }
    void *       p      = nullptr;
    const size_t padded = (bytes + kAlignBytes - 1) & ~(kAlignBytes - 1);
    if (posix_memalign(&p, kAlignBytes, padded) == 0) {
        std::memset(p, 0, padded);
        b.ptr = p;
    }
    return b;
}

void mc_device_runtime::free(mc_buffer & buf) {
    if (!buf.ptr) {
        return;
    }
    if (kind_ == mc_backend_kind::AXCL) {
        bind_thread(buf.rank);
        api_->free_dev(buf.ptr);
    } else {
        std::free(buf.ptr);
    }
    buf.ptr   = nullptr;
    buf.bytes = 0;
}

bool mc_device_runtime::memcpy_impl(int rank, void * dst, const void * src, size_t bytes, bool async, int dir,
                                    std::atomic<uint64_t> rank_ctx::* counter) {
    if (bytes == 0) return true;
    (ranks_[rank].get()->*counter).fetch_add(bytes, std::memory_order_relaxed);
    if (kind_ == mc_backend_kind::AXCL) {
        bind_thread(rank);
        return (async ? api_->memcpy_async(dst, src, bytes, dir, ranks_[rank]->stream)
                      : api_->memcpy_sync(dst, src, bytes, dir)) == kAxclSucc;
    }
    std::memcpy(dst, src, bytes);
    return true;
}

bool mc_device_runtime::memcpy_h2d(int rank, void * dst_dev, const void * src_host, size_t bytes, bool async) {
    return memcpy_impl(rank, dst_dev, src_host, bytes, async, kAxclMemcpyH2D, &rank_ctx::bytes_h2d);
}

bool mc_device_runtime::memcpy_d2h(int rank, void * dst_host, const void * src_dev, size_t bytes, bool async) {
    return memcpy_impl(rank, dst_host, src_dev, bytes, async, kAxclMemcpyD2H, &rank_ctx::bytes_d2h);
}

bool mc_device_runtime::memcpy_d2d(int rank, void * dst_dev, const void * src_dev, size_t bytes, bool async) {
    return memcpy_impl(rank, dst_dev, src_dev, bytes, async, kAxclMemcpyD2D, &rank_ctx::bytes_d2d);
}

bool mc_device_runtime::memcpy_h2d_dma(int rank, void * dst_dev, const void * src_host, size_t bytes) {
    if (bytes == 0) return true;
    ranks_[rank]->bytes_dma_h2d.fetch_add(bytes, std::memory_order_relaxed);
    if (kind_ == mc_backend_kind::AXCL) {
        bind_thread(rank);
        return api_->memcpy_async(dst_dev, src_host, bytes, kAxclMemcpyH2D, ranks_[rank]->dma_stream) == kAxclSucc;
    }
    std::memcpy(dst_dev, src_host, bytes);
    return true;
}

bool mc_device_runtime::sync_dma(int rank) {
    if (kind_ != mc_backend_kind::AXCL) return true;
    bind_thread(rank);
    return api_->sync_stream(ranks_[rank]->dma_stream) == kAxclSucc;
}

bool mc_device_runtime::record_ev(int rank, void * ev, void * stream) {
    if (kind_ != mc_backend_kind::AXCL || !ev || !api_->record_event) return true;
    bind_thread(rank);
    return api_->record_event(ev, stream) == kAxclSucc;
}

bool mc_device_runtime::wait_ev(int rank, void * wait_stream, void * ev, void * fallback_stream) {
    ranks_[rank]->event_waits.fetch_add(1, std::memory_order_relaxed);
    if (kind_ != mc_backend_kind::AXCL) return true;
    bind_thread(rank);
    if (ev && api_->stream_wait_event) {
        return api_->stream_wait_event(wait_stream, ev, 0) == kAxclSucc;
    }
    return api_->sync_stream(fallback_stream) == kAxclSucc;
}

bool mc_device_runtime::record_dma_event(int rank) {
    return record_ev(rank, ranks_[rank]->dma_done_event, ranks_[rank]->dma_stream);
}

bool mc_device_runtime::wait_dma_event_on_compute(int rank) {
    auto & rk = *ranks_[rank];
    return wait_ev(rank, rk.stream, rk.dma_done_event, rk.dma_stream);
}

bool mc_device_runtime::record_compute_event(int rank) {
    return record_ev(rank, ranks_[rank]->compute_done_event, ranks_[rank]->stream);
}

bool mc_device_runtime::wait_compute_on_comm(int rank) {
    auto & rk = *ranks_[rank];
    return wait_ev(rank, rk.comm_stream, rk.compute_done_event, rk.stream);
}

bool mc_device_runtime::record_comm_event(int rank) {
    return record_ev(rank, ranks_[rank]->comm_done_event, ranks_[rank]->comm_stream);
}

bool mc_device_runtime::wait_comm_on_compute(int rank) {
    auto & rk = *ranks_[rank];
    return wait_ev(rank, rk.stream, rk.comm_done_event, rk.comm_stream);
}

bool mc_device_runtime::sync_comm(int rank) {
    if (kind_ != mc_backend_kind::AXCL) return true;
    bind_thread(rank);
    return api_->sync_stream(ranks_[rank]->comm_stream) == kAxclSucc;
}

bool mc_device_runtime::using_shm_ar(int rank) const {
    if (rank < 0 || rank >= (int) ranks_.size()) return false;
    return ranks_[rank]->ccl_use_shm;
}

bool mc_device_runtime::init_ccl_mp(int rank, int world, const std::string & root_file) {
    if (world <= 1) return true;
    if (rank < 0 || rank >= (int) ranks_.size()) return false;
    auto & rk = *ranks_[rank];

    const bool need_shm = (ar_mode_ == ar_mode::AUTO || ar_mode_ == ar_mode::SHM);
    if (need_shm) {
        const std::string shm_name = derive_shm_name(root_file.empty() ? "default_root" : root_file);
        if (!rk.shm_ar.init(rank, world, shm_name)) {
            if (ar_mode_ == ar_mode::SHM) {
                return false;
            }
        } else {
            rk.shm_host_in.resize(posix_shm_allreduce::DEFAULT_MAX_ELEMS);
            rk.shm_host_out.resize(posix_shm_allreduce::DEFAULT_MAX_ELEMS);
        }
    }

    if (ar_mode_ == ar_mode::SHM) {
        rk.ccl_use_shm = true;
        return rk.shm_ar.initialized();
    }

    if (kind_ != mc_backend_kind::AXCL) {
        // HOST_SIM: keep ccl_use_shm false in AUTO/AXCCL until simulated status triggers fallback.
        rk.ccl_use_shm = false;
        return true;
    }

#if defined(__linux__)
    bind_thread(rank);
    if (!api_->ccl_so) {
        api_->ccl_so = dlopen("libaxccl.so", RTLD_LAZY | RTLD_LOCAL);
        if (!api_->ccl_so) {
            if (ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
                rk.ccl_use_shm = true;
                return true;
            }
            return false;
        }
        api_->ccl_init           = reinterpret_cast<int (*)()>(dlsym(api_->ccl_so, "axCclInit"));
        api_->ccl_finalize       = reinterpret_cast<int (*)()>(dlsym(api_->ccl_so, "axCclFinalize"));
        api_->ccl_get_root_info  = reinterpret_cast<int (*)(void *)>(dlsym(api_->ccl_so, "axCclGetRootInfo"));
        api_->ccl_comm_init_root = reinterpret_cast<int (*)(void **, int, const void *, int, int)>(
            dlsym(api_->ccl_so, "axCclCommInitRootInfo"));
        if (!api_->ccl_comm_init_root) {
            api_->ccl_comm_init_root = reinterpret_cast<int (*)(void **, int, const void *, int, int)>(
                dlsym(api_->ccl_so, "axCclCommInitRank"));
        }
        api_->ccl_comm_register   = reinterpret_cast<int (*)(void *, void *, size_t, void **)>(dlsym(api_->ccl_so, "axCclCommRegister"));
        api_->ccl_comm_deregister = reinterpret_cast<int (*)(void *, void *)>(dlsym(api_->ccl_so, "axCclCommDeregister"));
        api_->ccl_allreduce       = reinterpret_cast<int (*)(const void *, void *, size_t, int, int, void *, void *)>(dlsym(api_->ccl_so, "axCclAllReduce"));
        api_->ccl_allgather       = reinterpret_cast<int (*)(const void *, void *, size_t, int, void *, void *)>(dlsym(api_->ccl_so, "axCclAllGather"));
        api_->ccl_comm_finalize   = reinterpret_cast<int (*)(void *)>(dlsym(api_->ccl_so, "axCclCommFinalize"));
        api_->ccl_comm_destroy    = reinterpret_cast<int (*)(void *)>(dlsym(api_->ccl_so, "axCclCommDestroy"));
        if (!api_->ccl_init || !api_->ccl_comm_init_root || !api_->ccl_allreduce || api_->ccl_init() != kAxclSucc) {
            if (ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
                rk.ccl_use_shm = true;
                return true;
            }
            return false;
        }
        api_->ccl_inited = true;
    }
    uint8_t root_buf[128] = {};
    if (rank == 0) {
        if (!api_->ccl_get_root_info || api_->ccl_get_root_info(root_buf) != kAxclSucc) {
            if (ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
                rk.ccl_use_shm = true;
                return true;
            }
            return false;
        }
        const std::string tmp = root_file + ".tmp";
        if (FILE * fp = std::fopen(tmp.c_str(), "wb")) {
            const size_t nw = std::fwrite(root_buf, 1, sizeof(root_buf), fp);
            std::fclose(fp);
            if (nw != sizeof(root_buf) || std::rename(tmp.c_str(), root_file.c_str()) != 0) {
                return false;
            }
        } else {
            return false;
        }
    } else {
        for (int i = 0; i < 6000; ++i) {
            if (FILE * fp = std::fopen(root_file.c_str(), "rb")) {
                const size_t n = std::fread(root_buf, 1, sizeof(root_buf), fp);
                std::fclose(fp);
                if (n == sizeof(root_buf)) break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    if (api_->ccl_comm_init_root(&rk.ccl_comm, rk.device_id, root_buf, world, rank) != kAxclSucc) {
        if (ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
            rk.ccl_use_shm = true;
            return true;
        }
        return false;
    }
    rk.ccl_use_shm = false;
    return true;
#else
    (void) root_file;
    return false;
#endif
}

bool mc_device_runtime::register_ccl_buffer(int rank, void * ptr, size_t bytes) {
    if (kind_ != mc_backend_kind::AXCL || !ranks_[rank]->ccl_comm || !api_->ccl_comm_register || !ptr || bytes == 0) return true;
    bind_thread(rank);
    void * handle = nullptr;
    if (api_->ccl_comm_register(ranks_[rank]->ccl_comm, ptr, bytes, &handle) != kAxclSucc) return false;
    ranks_[rank]->ccl_regs.push_back(handle);
    return true;
}

bool mc_device_runtime::run_shm_allreduce_bf16(int rank, const void * send_ptr, void * recv_ptr, size_t count, bool on_comm_stream) {
    auto & rk = *ranks_[rank];
    if (!rk.shm_ar.initialized() || count > rk.shm_ar.max_elems()) {
        return false;
    }
    rk.ccl_shm_calls.fetch_add(1, std::memory_order_relaxed);
    if (ccl_trace_) {
        ccl_trace_(rank, "shm_allreduce", send_ptr, recv_ptr, count, on_comm_stream);
    }
    if (count == 0) {
        return true;
    }
    if (kind_ == mc_backend_kind::AXCL) {
        if (on_comm_stream) {
            if (!sync_comm(rank)) return false;
        } else {
            if (!sync(rank)) return false;
        }
    }
    const size_t bytes = count * sizeof(uint16_t);
    if (!memcpy_d2h(rank, rk.shm_host_in.data(), send_ptr, bytes, /*async=*/false)) {
        return false;
    }
    if (!rk.shm_ar.all_reduce_sum_bf16(rk.shm_host_in.data(), rk.shm_host_out.data(), count)) {
        return false;
    }
    return memcpy_h2d(rank, recv_ptr, rk.shm_host_out.data(), bytes, /*async=*/false);
}

bool mc_device_runtime::ccl_allreduce_bf16(int rank, const void * send_ptr, void * recv_ptr, size_t count, bool on_comm_stream) {
    if (rank < 0 || rank >= (int) ranks_.size()) return false;
    auto & rk = *ranks_[rank];

    if (ar_mode_ == ar_mode::SHM || rk.ccl_use_shm) {
        return run_shm_allreduce_bf16(rank, send_ptr, recv_ptr, count, on_comm_stream);
    }

    if (kind_ != mc_backend_kind::AXCL) {
        const void * ar_send = send_ptr;
        if (ccl_inplace_ && send_ptr && recv_ptr && send_ptr != recv_ptr && count > 0) {
            const size_t bytes = count * sizeof(uint16_t);
            rk.bytes_d2d.fetch_add(bytes, std::memory_order_relaxed);
            rk.ccl_d2d_stages.fetch_add(1, std::memory_order_relaxed);
            if (ccl_trace_) {
                ccl_trace_(rank, "memcpy_d2d", send_ptr, recv_ptr, count, on_comm_stream);
            }
            std::memcpy(recv_ptr, send_ptr, bytes);
            ar_send = recv_ptr;
        }
        rk.ccl_axccl_calls.fetch_add(1, std::memory_order_relaxed);
        if (ccl_trace_) {
            ccl_trace_(rank, (ar_send == recv_ptr) ? "ccl_allreduce_inplace" : "ccl_allreduce_outofplace",
                       ar_send, recv_ptr, count, on_comm_stream);
        }
        if (sim_ccl_status_ == 0) {
            if (!ccl_inplace_ && send_ptr && recv_ptr && send_ptr != recv_ptr && count > 0) {
                std::memcpy(recv_ptr, send_ptr, count * sizeof(uint16_t));
            }
            return true;
        }
        if (sim_ccl_status_ == AXERA_AXCCL_UNSUPPORTED_OP && ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
            rk.ccl_use_shm = true;
            return run_shm_allreduce_bf16(rank, send_ptr, recv_ptr, count, on_comm_stream);
        }
        return false;
    }

    if (!rk.ccl_comm || !api_->ccl_allreduce) {
        if (ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
            rk.ccl_use_shm = true;
            return run_shm_allreduce_bf16(rank, send_ptr, recv_ptr, count, on_comm_stream);
        }
        return false;
    }

    bind_thread(rank);
    void *       st      = on_comm_stream ? rk.comm_stream : rk.stream;
    const void * ar_send = send_ptr;
    // AXCL 3.1.0 2-hop C2C ring rejects out-of-place axCclAllReduce (0x80305b24 / 0x80315b20);
    // stage send->recv via async D2D on the same stream, then issue in-place axCclAllReduce(recv, recv).
    if (ccl_inplace_ && send_ptr && recv_ptr && send_ptr != recv_ptr && count > 0) {
        const size_t bytes = count * sizeof(uint16_t);
        rk.bytes_d2d.fetch_add(bytes, std::memory_order_relaxed);
        rk.ccl_d2d_stages.fetch_add(1, std::memory_order_relaxed);
        if (ccl_trace_) {
            ccl_trace_(rank, "memcpy_d2d", send_ptr, recv_ptr, count, on_comm_stream);
        }
        if (api_->memcpy_async(recv_ptr, send_ptr, bytes, kAxclMemcpyD2D, st) != kAxclSucc) {
            return false;
        }
        ar_send = recv_ptr;
    }
    // AX_CCL_DT_BF16 = 11, AX_CCL_OP_SUM = 0 in AXCL 3.x axccl.h
    rk.ccl_axccl_calls.fetch_add(1, std::memory_order_relaxed);
    if (ccl_trace_) {
        ccl_trace_(rank, (ar_send == recv_ptr) ? "ccl_allreduce_inplace" : "ccl_allreduce_outofplace",
                   ar_send, recv_ptr, count, on_comm_stream);
    }
    const int rc = api_->ccl_allreduce(ar_send, recv_ptr, count, 11, 0, rk.ccl_comm, st);
    if (rc == kAxclSucc) {
        return true;
    }
    if (static_cast<uint32_t>(rc) == AXERA_AXCCL_UNSUPPORTED_OP && ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
        rk.ccl_use_shm = true;
        if (rank == 0) {
            std::fprintf(stderr, "axera axcl: axCclAllReduce(BF16) unsupported (0x%08x); switching to POSIX SHM AVX2 fallback\n",
                         static_cast<unsigned>(AXERA_AXCCL_UNSUPPORTED_OP));
        }
        return run_shm_allreduce_bf16(rank, send_ptr, recv_ptr, count, on_comm_stream);
    }
    return false;
}

bool mc_device_runtime::ccl_allgather_bf16(int rank, const void * send_ptr, void * recv_ptr, size_t sendcount, bool on_comm_stream) {
    if (kind_ != mc_backend_kind::AXCL || !ranks_[rank]->ccl_comm || !api_->ccl_allgather) return true;
    bind_thread(rank);
    void * st = on_comm_stream ? ranks_[rank]->comm_stream : ranks_[rank]->stream;
    return api_->ccl_allgather(send_ptr, recv_ptr, sendcount, 11, ranks_[rank]->ccl_comm, st) == kAxclSucc;
}

void * mc_device_runtime::alloc_pinned_host(size_t bytes) {
    const size_t aligned = ((bytes == 0 ? kAlignBytes : bytes) + kAlignBytes - 1) & ~(kAlignBytes - 1);
    if (!ranks_.empty()) {
        ranks_[0]->pinned_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    if (kind_ == mc_backend_kind::AXCL && api_ && api_->malloc_host) {
        void * ptr = nullptr;
        if (api_->malloc_host(&ptr, aligned) == kAxclSucc && ptr) {
            return ptr;
        }
    }
    return std::aligned_alloc(kAlignBytes, aligned);
}

void mc_device_runtime::free_pinned_host(void * ptr) {
    if (!ptr) return;
    if (kind_ == mc_backend_kind::AXCL && api_ && api_->free_host) {
        api_->free_host(ptr);
        return;
    }
    std::free(ptr);
}

bool mc_device_runtime::load_kernel(int rank, const std::string & role, const std::string & axmodel_path, mc_kernel_handle & out) {
    out      = {};
    out.rank = rank;
    out.role = role;
    out.path = axmodel_path;

    if (kind_ == mc_backend_kind::HOST_SIM) {
        out.model_id   = (uint64_t(rank + 1) << 32) | uint64_t(std::hash<std::string>{}(role) & 0xffffffffu);
        out.context_id = 1;
        out.loaded     = true;
        return true;
    }

    bind_thread(rank);
    const int32_t rc_ld = api_->engine_load_file(axmodel_path.c_str(), &out.model_id);
    if (rc_ld != kAxclSucc) {
        std::fprintf(stderr, "[axcl] ERROR: engine_load_file failed rank=%d role='%s' path='%s' rc=0x%08x\n",
                     rank, role.c_str(), axmodel_path.c_str(), static_cast<uint32_t>(rc_ld));
        std::fflush(stderr);
        return false;
    }
    const int32_t rc_ctx = api_->engine_create_ctx(out.model_id, &out.context_id);
    const int32_t rc_inf = (rc_ctx == kAxclSucc) ? api_->engine_get_io_info(out.model_id, &out.io_info) : rc_ctx;
    const int32_t rc_io  = (rc_inf == kAxclSucc) ? api_->engine_create_io(out.io_info, &out.io) : rc_inf;
    if (rc_io != kAxclSucc) {
        std::fprintf(stderr, "[axcl] ERROR: engine ctx/io setup failed rank=%d role='%s' rc=0x%08x\n",
                     rank, role.c_str(), static_cast<uint32_t>(rc_io));
        std::fflush(stderr);
        unload_kernel(out);
        return false;
    }
    const uint32_t nin  = api_->engine_num_inputs(out.io_info);
    const uint32_t nout = api_->engine_num_outputs(out.io_info);
    out.input_names.reserve(nin);
    out.input_bytes.reserve(nin);
    for (uint32_t i = 0; i < nin; ++i) {
        out.input_names.emplace_back(api_->engine_input_name(out.io_info, i));
        out.input_bytes.push_back(api_->engine_input_size(out.io_info, 0, i));
    }
    out.output_names.reserve(nout);
    out.output_bytes.reserve(nout);
    for (uint32_t i = 0; i < nout; ++i) {
        out.output_names.emplace_back(api_->engine_output_name(out.io_info, i));
        out.output_bytes.push_back(api_->engine_output_size(out.io_info, 0, i));
    }
    out.loaded = true;
    return true;
}

void mc_device_runtime::unload_kernel(mc_kernel_handle & h) {
    if (!h.loaded && h.model_id == 0) {
        return;
    }
    if (kind_ == mc_backend_kind::AXCL && api_) {
        bind_thread(h.rank);
        if (h.io) {
            api_->engine_destroy_io(h.io);
        }
        if (h.io_info) {
            api_->engine_destroy_io_info(h.io_info);
        }
        if (h.model_id) {
            api_->engine_unload(h.model_id);
        }
    }
    h = {};
}

bool mc_device_runtime::execute(const mc_kernel_handle &          h,
                                uint32_t                          group,
                                const std::vector<mc_io_tensor> & inputs,
                                const std::vector<mc_io_tensor> & outputs,
                                bool                              async) {
    return execute_raw(h, group, inputs.data(), inputs.size(), outputs.data(), outputs.size(), async);
}

bool mc_device_runtime::execute_raw(const mc_kernel_handle & h,
                                    uint32_t                 group,
                                    const mc_io_tensor *     inputs,
                                    size_t                   n_inputs,
                                    const mc_io_tensor *     outputs,
                                    size_t                   n_outputs,
                                    bool                     async) {
    auto & rk = *ranks_[h.rank];
    rk.exec_calls.fetch_add(1, std::memory_order_relaxed);
    if (async) rk.async_exec_calls.fetch_add(1, std::memory_order_relaxed);

    bool ok = true;
    if (kind_ == mc_backend_kind::HOST_SIM) {
        if (sim_exec_) {
            std::vector<mc_io_tensor> iv(inputs, inputs + n_inputs);
            std::vector<mc_io_tensor> ov(outputs, outputs + n_outputs);
            ok = sim_exec_(h, group, iv, ov);
        } else if (n_inputs > 0 && n_outputs > 0 && inputs[0].ptr && outputs[0].ptr && outputs[0].ptr != inputs[0].ptr) {
            std::memcpy(outputs[0].ptr, inputs[0].ptr, std::min(inputs[0].bytes, outputs[0].bytes));
        }
    } else {
        bind_thread(h.rank);
        if (async && axcl_exec_v2_enabled() && api_->engine_exec_async_v2) {
            thread_local std::vector<axcl_v2_io_buf> v2_in;
            thread_local std::vector<axcl_v2_io_buf> v2_out;
            v2_in.assign(n_inputs, axcl_v2_io_buf{});
            for (size_t i = 0; i < n_inputs; ++i) {
                v2_in[i].phy_addr = 0;
                v2_in[i].vir_addr = inputs[i].ptr;
                v2_in[i].n_size   = inputs[i].bytes;
            }
            v2_out.assign(n_outputs, axcl_v2_io_buf{});
            for (size_t i = 0; i < n_outputs; ++i) {
                v2_out[i].phy_addr = 0;
                v2_out[i].vir_addr = outputs[i].ptr;
                v2_out[i].n_size   = outputs[i].bytes;
            }
            axcl_v2_io_t io_v2{};
            io_v2.p_inputs      = v2_in.data();
            io_v2.n_input_size  = (uint32_t) n_inputs;
            io_v2.p_outputs     = v2_out.data();
            io_v2.n_output_size = (uint32_t) n_outputs;
            io_v2.n_batch_size  = 0;
            int32_t rc = kAxclSucc;
            for (int tries = 0; tries < 200000; ++tries) {
                rc = api_->engine_exec_async_v2(h.model_id, h.context_id, group, &io_v2, rk.stream);
                if (static_cast<uint32_t>(rc) != kAxclTaskBusy) break;
                if (tries < 200) std::this_thread::yield();
                else std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            ok = (rc == kAxclSucc);
            if (!ok) {
                std::fprintf(stderr,
                             "[axcl] ERROR: engine_exec_async_v2 failed rank=%d role='%s' group=%u n_in=%zu n_out=%zu rc=0x%08x\n",
                             h.rank, h.role.c_str(), group, n_inputs, n_outputs, static_cast<uint32_t>(rc));
                std::fflush(stderr);
            }
        } else {
            for (uint32_t i = 0; i < (uint32_t) n_inputs; ++i) {
                const int32_t rc_in = api_->engine_set_in(h.io, i, inputs[i].ptr, inputs[i].bytes);
                if (rc_in != kAxclSucc) {
                    std::fprintf(stderr, "[axcl] ERROR: engine_set_in[%u] failed rank=%d role='%s' bytes=%zu rc=0x%08x\n",
                                 i, h.rank, h.role.c_str(), inputs[i].bytes, static_cast<uint32_t>(rc_in));
                    std::fflush(stderr);
                    return false;
                }
            }
            for (uint32_t i = 0; i < (uint32_t) n_outputs; ++i) {
                const int32_t rc_out = api_->engine_set_out(h.io, i, outputs[i].ptr, outputs[i].bytes);
                if (rc_out != kAxclSucc) {
                    std::fprintf(stderr, "[axcl] ERROR: engine_set_out[%u] failed rank=%d role='%s' bytes=%zu rc=0x%08x\n",
                                 i, h.rank, h.role.c_str(), outputs[i].bytes, static_cast<uint32_t>(rc_out));
                    std::fflush(stderr);
                    return false;
                }
            }
            int32_t rc = kAxclSucc;
            for (int tries = 0; tries < 200000; ++tries) {
                rc = async
                    ? api_->engine_exec_async(h.model_id, h.context_id, group, h.io, rk.stream)
                    : api_->engine_exec(h.model_id, h.context_id, group, h.io);
                if (static_cast<uint32_t>(rc) != kAxclTaskBusy) break;
                if (tries < 200) std::this_thread::yield();
                else std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            ok = (rc == kAxclSucc);
            if (!ok) {
                std::fprintf(stderr,
                             "[axcl] ERROR: engine_exec(%s) failed rank=%d role='%s' group=%u n_in=%zu n_out=%zu rc=0x%08x\n",
                             async ? "async" : "sync", h.rank, h.role.c_str(), group, n_inputs, n_outputs,
                             static_cast<uint32_t>(rc));
                std::fflush(stderr);
            }
        }
    }

    if (ok && async && stream_watermark_ > 0 &&
        rk.pending_ops.fetch_add(1, std::memory_order_relaxed) + 1 >= stream_watermark_) {
        rk.watermark_syncs.fetch_add(1, std::memory_order_relaxed);
        ok = sync(h.rank);
    }
    return ok;
}

bool mc_device_runtime::sync(int rank) {
    auto & rk = *ranks_[rank];
    rk.pending_ops.store(0, std::memory_order_relaxed);
    rk.sync_calls.fetch_add(1, std::memory_order_relaxed);
    if (kind_ != mc_backend_kind::AXCL) {
        return true;
    }
    bind_thread(rank);
    return api_->sync_stream(rk.stream) == kAxclSucc;
}

bool mc_device_runtime::sync_all() {
    bool ok = true;
    for (int r = 0; r < world_; ++r) {
        ok = sync(r) && ok;
    }
    return ok;
}

mc_rank_stats mc_device_runtime::stats(int rank) const {
    mc_rank_stats s;
    s.exec_calls       = ranks_[rank]->exec_calls.load(std::memory_order_relaxed);
    s.async_exec_calls = ranks_[rank]->async_exec_calls.load(std::memory_order_relaxed);
    s.sync_calls       = ranks_[rank]->sync_calls.load(std::memory_order_relaxed);
    s.watermark_syncs  = ranks_[rank]->watermark_syncs.load(std::memory_order_relaxed);
    s.bytes_h2d        = ranks_[rank]->bytes_h2d.load(std::memory_order_relaxed);
    s.bytes_dma_h2d    = ranks_[rank]->bytes_dma_h2d.load(std::memory_order_relaxed);
    s.bytes_d2h        = ranks_[rank]->bytes_d2h.load(std::memory_order_relaxed);
    s.bytes_d2d        = ranks_[rank]->bytes_d2d.load(std::memory_order_relaxed);
    s.event_waits      = ranks_[rank]->event_waits.load(std::memory_order_relaxed);
    s.pinned_allocs    = ranks_[rank]->pinned_allocs.load(std::memory_order_relaxed);
    s.ccl_axccl_calls  = ranks_[rank]->ccl_axccl_calls.load(std::memory_order_relaxed);
    s.ccl_shm_calls    = ranks_[rank]->ccl_shm_calls.load(std::memory_order_relaxed);
    s.ccl_d2d_stages   = ranks_[rank]->ccl_d2d_stages.load(std::memory_order_relaxed);
    return s;
}

}  // namespace axera
