#include "dsv41_mp.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(__linux__)
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace axera {

namespace {

inline void cpu_pause_hint() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

void copy_str_trunc(char * dst, size_t dst_cap, const std::string & src) {
    if (!dst || dst_cap == 0) return;
    const size_t n = std::min(dst_cap - 1, src.size());
    if (n > 0) std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

void refresh_caps_from_engine(const dsv41_rank_engine & eng, dsv41_mp_caps & c) {
    c.ready                     = 1u;
    c.tribucket_active          = eng.tribucket_active(0) ? 1u : 0u;
    c.using_mxfp8_lm_head       = eng.using_mxfp8_lm_head(0) ? 1u : 0u;
    c.macro_prefill_2048_ready  = eng.macro_prefill_2048_ready() ? 1u : 0u;
    c.dspark_mtp_ready          = eng.dspark_mtp_ready() ? 1u : 0u;
    c.dspark_mtp_batched_ready  = eng.dspark_mtp_batched_ready() ? 1u : 0u;
    c.dspark_mtp_batched8_ready = eng.dspark_mtp_batched8_ready() ? 1u : 0u;
    c.neulink_fused_active      = eng.neulink_fused_active() ? 1u : 0u;
    c.loaded_kernel_count       = (int32_t) eng.loaded_kernel_count(0);
    c.kv_pool_slots             = eng.kv_pool_slots();
    c.max_loaded_bucket_rows    = eng.max_loaded_bucket_rows(0);
    c.max_tail_bucket_rows      = eng.max_tail_bucket_rows(0);
    for (int nt = 0; nt <= 1; ++nt) {
        for (int rc = 0; rc <= 1; ++rc) {
            c.max_batched_bucket_rows[nt][rc] = eng.max_batched_bucket_rows(nt != 0, rc != 0);
        }
    }
    for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
        const int rows = DSV41_BUCKET_ROWS[bi];
        c.bucket_loaded[bi]            = eng.bucket_loaded(0, bi) ? 1u : 0u;
        c.has_bucket_attn[bi]          = (eng.resolve_bucket_attn(0, rows, 0) != nullptr) ? 1u : 0u;
        c.batched_attn_ready[bi]       = eng.batched_attn_ready(bi) ? 1u : 0u;
        c.batched_attn_carry_ready[bi] = eng.batched_attn_carry_ready(bi) ? 1u : 0u;
    }
}

}  // namespace

void dsv41_mp_worker_barrier(dsv41_mp_shm * shm, int world) {
    if (!shm || world <= 1) return;
    const uint32_t g = shm->bar_gen.load(std::memory_order_acquire);
    if (shm->bar_cnt.fetch_add(1u, std::memory_order_acq_rel) + 1u == (uint32_t) world) {
        shm->bar_cnt.store(0u, std::memory_order_relaxed);
        shm->bar_gen.fetch_add(1u, std::memory_order_release);
    } else {
        int spins = 0;
        while (shm->bar_gen.load(std::memory_order_acquire) == g) {
            if (++spins < 4096) cpu_pause_hint();
            else std::this_thread::yield();
        }
    }
}

dsv41_mp_coordinator::~dsv41_mp_coordinator() {
    shutdown();
}

bool dsv41_mp_coordinator::spawn_and_init(const dsv41_engine_config & cfg,
                                          const std::string &         aot_path,
                                          const std::string &         ckpt_dir) {
#if !defined(__linux__)
    (void) cfg;
    (void) aot_path;
    (void) ckpt_dir;
    return false;
#else
    shutdown();
    if (cfg.world <= 1 || cfg.world > DSV41_MP_MAX_RANKS) return false;
    world_ = cfg.world;

    char name_buf[96];
    std::snprintf(name_buf, sizeof(name_buf), "/dsv41_mp_%d_%llu",
                  (int) getpid(),
                  static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count() & 0xfffffffULL));
    shm_name_ = name_buf;

    const int fd = shm_open(shm_name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        std::fprintf(stderr, "[dsv41-mp] ERROR: shm_open(%s) failed\n", shm_name_.c_str());
        return false;
    }
    if (ftruncate(fd, (off_t) sizeof(dsv41_mp_shm)) != 0) {
        close(fd);
        shm_unlink(shm_name_.c_str());
        return false;
    }
    void * mem = mmap(nullptr, sizeof(dsv41_mp_shm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (mem == MAP_FAILED) {
        shm_unlink(shm_name_.c_str());
        return false;
    }
    shm_ = new (mem) dsv41_mp_shm();
    bool use_neulink = cfg.has_neulink_fused;
    if (!use_neulink && !aot_path.empty()) {
        dsv41_aot_manifest probe_aot;
        if (dsv41_load_aot_manifest_file(aot_path, world_, probe_aot)) {
            use_neulink = probe_aot.has_neulink_fused;
        }
    }
    shm_->world         = world_;
    shm_->double_buf    = cfg.double_buf ? 1u : 0u;
    shm_->prefer_axcl   = cfg.prefer_axcl ? 1u : 0u;
    shm_->neulink_fused = use_neulink ? 1u : 0u;
    shm_->probe_mode    = 0u;
    for (int r = 0; r < DSV41_MP_MAX_RANKS; ++r) {
        shm_->ring_dev[r] = r;
    }
    copy_str_trunc(shm_->shm_ar_name, sizeof(shm_->shm_ar_name), shm_name_ + "_ar");
    copy_str_trunc(shm_->aot_path, sizeof(shm_->aot_path), aot_path);
    copy_str_trunc(shm_->kernel_dir, sizeof(shm_->kernel_dir), cfg.dir);
    copy_str_trunc(shm_->ckpt_dir, sizeof(shm_->ckpt_dir), ckpt_dir);

    char exe_path[512] = {};
    const ssize_t nexe = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (nexe <= 0) {
        std::fprintf(stderr, "[dsv41-mp] ERROR: readlink(/proc/self/exe) failed\n");
        shutdown();
        return false;
    }
    exe_path[nexe] = '\0';

    // Physical 1-hop C2C ring auto-discovery in AXSHMEM NeuLink fused mode:
    // Spawn 4 clean short-lived probe processes on dev 0..world-1 to read the real 1-hop adjacency matrix
    // before launching the real rank workers so each logical rank r binds to dev = ring_dev[r].
    if (use_neulink && cfg.prefer_axcl) {
        shm_->probe_mode = 1u;
        std::vector<pid_t> probe_pids;
        probe_pids.reserve((size_t) world_);
        bool spawn_ok = true;
        for (int dev = 0; dev < world_; ++dev) {
            char d_str[16], w_str[16];
            std::snprintf(d_str, sizeof(d_str), "%d", dev);
            std::snprintf(w_str, sizeof(w_str), "%d", world_);
            const pid_t pid = fork();
            if (pid < 0) {
                spawn_ok = false;
                break;
            }
            if (pid == 0) {
                char * argv_p[] = {
                    exe_path,
                    const_cast<char *>("--axera-mp-worker"),
                    const_cast<char *>(shm_name_.c_str()),
                    d_str,
                    w_str,
                    nullptr,
                };
                execv(exe_path, argv_p);
                _exit(127);
            }
            probe_pids.push_back(pid);
        }
        bool probe_ok = spawn_ok;
        const auto tp0 = std::chrono::steady_clock::now();
        std::vector<uint8_t> reaped(probe_pids.size(), 0u);
        size_t n_reaped = 0;
        while (n_reaped < probe_pids.size()) {
            for (size_t i = 0; i < probe_pids.size(); ++i) {
                if (reaped[i]) continue;
                int status = 0;
                const pid_t wr = waitpid(probe_pids[i], &status, WNOHANG);
                if (wr > 0) {
                    reaped[i] = 1u;
                    ++n_reaped;
                    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
                        probe_ok = false;
                    }
                }
            }
            if (n_reaped < probe_pids.size()) {
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count() > 60.0) {
                    probe_ok = false;
                    for (size_t i = 0; i < probe_pids.size(); ++i) {
                        if (!reaped[i]) {
                            kill(probe_pids[i], SIGKILL);
                            int st = 0;
                            waitpid(probe_pids[i], &st, 0);
                        }
                    }
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        if (!probe_ok || shm_->init_failed.load(std::memory_order_acquire) != 0u) {
            std::fprintf(stderr, "[dsv41-mp] ERROR: 1-hop AXSHMEM topology probe failed\n");
            shm_unlink(shm_name_.c_str());
            shutdown();
            return false;
        }
        std::vector<uint8_t> adj((size_t) world_ * (size_t) world_, 0u);
        for (int u = 0; u < world_; ++u) {
            for (int v = 0; v < world_; ++v) {
                adj[(size_t) u * (size_t) world_ + (size_t) v] = shm_->topo_1hop[u][v];
            }
        }
        std::vector<int32_t> ring;
        if (!discover_1hop_c2c_ring(adj.data(), world_, ring)) {
            std::fprintf(stderr, "[dsv41-mp] ERROR: no physical 1-hop C2C Hamiltonian ring found across %d devices\n", world_);
            shm_unlink(shm_name_.c_str());
            shutdown();
            return false;
        }
        for (int r = 0; r < world_; ++r) {
            shm_->ring_dev[r] = ring[(size_t) r];
        }
        std::fprintf(stderr, "[dsv41-mp] Auto-discovered physical 1-hop C2C ring:");
        for (int r = 0; r < world_; ++r) {
            std::fprintf(stderr, " r%d=dev%d", r, shm_->ring_dev[r]);
        }
        std::fprintf(stderr, "\n");
        std::fflush(stderr);

        // Reset bootstrap state cleanly before spawning real rank workers.
        shm_->probe_mode = 0u;
        shm_->ready_mask.store(0u, std::memory_order_relaxed);
        shm_->init_failed.store(0u, std::memory_order_relaxed);
        shm_->bar_cnt.store(0u, std::memory_order_relaxed);
        shm_->bar_gen.store(0u, std::memory_order_relaxed);
        std::memset(shm_->shmem_uid, 0, sizeof(shm_->shmem_uid));
    }

    pids_.reserve((size_t) world_);
    for (int r = 0; r < world_; ++r) {
        char r_str[16], w_str[16];
        std::snprintf(r_str, sizeof(r_str), "%d", r);
        std::snprintf(w_str, sizeof(w_str), "%d", world_);
        const pid_t pid = fork();
        if (pid < 0) {
            std::fprintf(stderr, "[dsv41-mp] ERROR: fork() failed for rank %d\n", r);
            shutdown();
            return false;
        }
        if (pid == 0) {
            char * argv_w[] = {
                exe_path,
                const_cast<char *>("--axera-mp-worker"),
                const_cast<char *>(shm_name_.c_str()),
                r_str,
                w_str,
                nullptr,
            };
            execv(exe_path, argv_w);
            std::fprintf(stderr, "[dsv41-mp] ERROR: execv(%s) failed for rank %d\n", exe_path, r);
            _exit(127);
        }
        pids_.push_back((int) pid);
    }

    const uint32_t want_mask = (1u << (uint32_t) world_) - 1u;
    const auto t0 = std::chrono::steady_clock::now();
    while (shm_->ready_mask.load(std::memory_order_acquire) != want_mask) {
        if (shm_->init_failed.load(std::memory_order_acquire) != 0u) {
            std::fprintf(stderr, "[dsv41-mp] ERROR: worker initialization failed\n");
            shm_unlink(shm_name_.c_str());
            shutdown();
            return false;
        }
        for (int pid : pids_) {
            int status = 0;
            if (waitpid((pid_t) pid, &status, WNOHANG) > 0) {
                std::fprintf(stderr, "[dsv41-mp] ERROR: worker pid=%d exited prematurely (status=%d)\n", pid, status);
                shm_unlink(shm_name_.c_str());
                shutdown();
                return false;
            }
        }
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 180.0) {
            std::fprintf(stderr, "[dsv41-mp] ERROR: timed out waiting for %d workers\n", world_);
            shm_unlink(shm_name_.c_str());
            shutdown();
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    // All 4 workers have mmap'd the SHM; unlink immediately so zero /dev/shm files can ever leak.
    shm_unlink(shm_name_.c_str());
    shm_name_.clear();
    std::fprintf(stderr,
                 "[dsv41-mp] 4-process %s worker pool ready (world=%d, ring=[%d,%d,%d,%d], kernels=%d, tribucket=%d)\n",
                 shm_->neulink_fused ? "AXSHMEM-NeuLink" : "AXCCL",
                 world_, shm_->ring_dev[0], shm_->ring_dev[1], shm_->ring_dev[2], shm_->ring_dev[3],
                 shm_->caps.loaded_kernel_count, (int) shm_->caps.tribucket_active);
    std::fflush(stderr);
    return true;
#endif
}

void dsv41_mp_coordinator::shutdown() {
#if defined(__linux__)
    if (shm_ && !pids_.empty()) {
        shm_->cmd = dsv41_mp_cmd::SHUTDOWN;
        shm_->done_mask.store(0u, std::memory_order_relaxed);
        shm_->cmd_ok_mask.store(0u, std::memory_order_relaxed);
        shm_->cmd_seq.fetch_add(1u, std::memory_order_release);
        for (int pid : pids_) {
            int status = 0;
            bool reaped = false;
            for (int i = 0; i < 100; ++i) {
                if (waitpid((pid_t) pid, &status, WNOHANG) > 0) {
                    reaped = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (!reaped) {
                kill((pid_t) pid, SIGTERM);
                for (int i = 0; i < 40; ++i) {
                    if (waitpid((pid_t) pid, &status, WNOHANG) > 0) {
                        reaped = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            }
            if (!reaped) {
                kill((pid_t) pid, SIGKILL);
                waitpid((pid_t) pid, &status, 0);
            }
        }
    }
    pids_.clear();
    if (shm_) {
        munmap(shm_, sizeof(dsv41_mp_shm));
        shm_ = nullptr;
    }
    if (!shm_name_.empty()) {
        shm_unlink(shm_name_.c_str());
        shm_name_.clear();
    }
    world_ = 0;
#endif
}

bool dsv41_mp_coordinator::dispatch_cmd(dsv41_mp_cmd cmd) {
    if (!shm_ || world_ <= 0) return false;
    const uint32_t want_mask = (1u << (uint32_t) world_) - 1u;
    shm_->cmd = cmd;
    shm_->done_mask.store(0u, std::memory_order_relaxed);
    shm_->cmd_ok_mask.store(0u, std::memory_order_relaxed);
    shm_->cmd_seq.fetch_add(1u, std::memory_order_release);

    const bool long_cmd = (cmd == dsv41_mp_cmd::LOAD_WEIGHTS || cmd == dsv41_mp_cmd::INIT_KV_POOL ||
                           cmd == dsv41_mp_cmd::MACRO_PREFILL_2048);
    int spins = 0;
    while (shm_->done_mask.load(std::memory_order_acquire) != want_mask) {
        if (!long_cmd && ++spins < 8192) {
            cpu_pause_hint();
        } else if (!long_cmd && spins < 32768) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(long_cmd ? 1000 : 50));
#if defined(__linux__)
            for (int pid : pids_) {
                int status = 0;
                if (waitpid((pid_t) pid, &status, WNOHANG) > 0) {
                    std::fprintf(stderr, "[dsv41-mp] ERROR: worker pid=%d died during cmd=%u (status=%d)\n",
                                 pid, (unsigned) cmd, status);
                    return false;
                }
            }
#endif
        }
    }
    return shm_->cmd_ok_mask.load(std::memory_order_acquire) == want_mask;
}

bool dsv41_mp_coordinator::init_persistent_kv_pool(int context_len, int max_bucket, int max_slots) {
    if (!shm_) return false;
    shm_->arg_i0 = context_len;
    shm_->arg_i1 = max_bucket;
    shm_->arg_i2 = max_slots;
    return dispatch_cmd(dsv41_mp_cmd::INIT_KV_POOL);
}

bool dsv41_mp_coordinator::load_checkpoint_weights() {
    return dispatch_cmd(dsv41_mp_cmd::LOAD_WEIGHTS);
}

bool dsv41_mp_coordinator::build_bucket_exec_plan(int bucket_idx, bool enable_dspark, int slot_id) {
    if (!shm_) return false;
    shm_->arg_i0 = bucket_idx;
    shm_->arg_i1 = slot_id;
    shm_->arg_b0 = enable_dspark ? 1u : 0u;
    return dispatch_cmd(dsv41_mp_cmd::BUILD_BUCKET_PLAN);
}

bool dsv41_mp_coordinator::build_batched_exec_plan(int bucket_idx, bool enable_dspark, bool use_carry_pool) {
    if (!shm_) return false;
    shm_->arg_i0 = bucket_idx;
    shm_->arg_b0 = enable_dspark ? 1u : 0u;
    shm_->arg_b1 = use_carry_pool ? 1u : 0u;
    return dispatch_cmd(dsv41_mp_cmd::BUILD_BATCHED_PLAN);
}

bool dsv41_mp_coordinator::upload_input_bf16_slot(int bank, const uint16_t * data, int rows) {
    if (!shm_ || !data || rows <= 0 || rows > DSV41_MP_MAX_EMB_ROWS) return false;
    std::memcpy(shm_->emb_bf16, data, (size_t) rows * (size_t) DSV41_HIDDEN * sizeof(uint16_t));
    shm_->arg_i0 = bank;
    shm_->arg_i1 = rows;
    return dispatch_cmd(dsv41_mp_cmd::UPLOAD_INPUT);
}

bool dsv41_mp_coordinator::prepare_batched_step_state(const std::vector<dsv41_batched_seq_item> & items,
                                                      int                                         bucket_rows,
                                                      int                                         context_len,
                                                      bool                                        use_carry_pool) {
    if (!shm_ || items.empty() || (int) items.size() > DSV41_MAX_SLOTS) return false;
    shm_->n_items = (int32_t) items.size();
    for (size_t i = 0; i < items.size(); ++i) shm_->items[i] = items[i];
    shm_->arg_i0 = bucket_rows;
    shm_->arg_i1 = context_len;
    shm_->arg_b0 = use_carry_pool ? 1u : 0u;
    return dispatch_cmd(dsv41_mp_cmd::PREPARE_BATCHED);
}

bool dsv41_mp_coordinator::run_batched_40l_all_ranks(const std::vector<dsv41_batched_seq_item> & items,
                                                     int                                         bucket_idx,
                                                     bool                                        in_graph_comm,
                                                     bool                                        run_tails,
                                                     bool                                        use_carry_pool) {
    if (!shm_ || items.empty() || (int) items.size() > DSV41_MAX_SLOTS) return false;
    shm_->n_items = (int32_t) items.size();
    for (size_t i = 0; i < items.size(); ++i) shm_->items[i] = items[i];
    shm_->arg_i0 = bucket_idx;
    shm_->arg_b0 = in_graph_comm ? 1u : 0u;
    shm_->arg_b1 = run_tails ? 1u : 0u;
    shm_->arg_b2 = use_carry_pool ? 1u : 0u;
    return dispatch_cmd(dsv41_mp_cmd::RUN_BATCHED);
}

bool dsv41_mp_coordinator::prepare_step_state_slot(int slot_id, int start_pos, int bucket_rows, int valid_tokens, int context_len) {
    if (!shm_) return false;
    shm_->arg_i0 = slot_id;
    shm_->arg_i1 = start_pos;
    shm_->arg_i2 = bucket_rows;
    shm_->arg_i3 = valid_tokens;
    shm_->arg_i4 = context_len;
    return dispatch_cmd(dsv41_mp_cmd::PREPARE_BUCKET);
}

bool dsv41_mp_coordinator::run_bucket_40l_all_ranks_slot(int slot_id, int bucket_idx, bool in_graph_comm, bool run_tails) {
    if (!shm_) return false;
    shm_->arg_i0 = slot_id;
    shm_->arg_i1 = bucket_idx;
    shm_->arg_b0 = in_graph_comm ? 1u : 0u;
    shm_->arg_b1 = run_tails ? 1u : 0u;
    return dispatch_cmd(dsv41_mp_cmd::RUN_BUCKET);
}

bool dsv41_mp_coordinator::run_macro_prefill_2048_all_ranks_slot(int              slot_id,
                                                                 int              start_pos,
                                                                 const uint16_t * emb_2048_bf16,
                                                                 int              context_len,
                                                                 bool             in_graph_comm) {
    if (!shm_ || !emb_2048_bf16) return false;
    std::memcpy(shm_->emb_bf16, emb_2048_bf16, 2048u * (size_t) DSV41_HIDDEN * sizeof(uint16_t));
    shm_->arg_i0 = slot_id;
    shm_->arg_i1 = start_pos;
    shm_->arg_i2 = context_len;
    shm_->arg_b0 = in_graph_comm ? 1u : 0u;
    return dispatch_cmd(dsv41_mp_cmd::MACRO_PREFILL_2048);
}

bool dsv41_mp_coordinator::read_lm_head_top1_all_rows(int bank, int rows, std::vector<vocab_shard_top1> & out_top1) {
    if (!shm_ || rows <= 0 || rows > DSV41_MP_MAX_TOP1_ROWS) return false;
    shm_->arg_i0 = bank;
    shm_->arg_i1 = rows;
    if (!dispatch_cmd(dsv41_mp_cmd::READ_TOP1)) return false;
    out_top1.resize((size_t) rows);
    for (int row = 0; row < rows; ++row) {
        vocab_shard_top1 best;
        for (int r = 0; r < world_; ++r) {
            const auto & cand = shm_->top1[r][row];
            if (cand.val > best.val) best = cand;
        }
        out_top1[(size_t) row] = best;
    }
    return true;
}

bool dsv41_mp_coordinator::snapshot_dspark_main_x(int bank, int rows, std::vector<uint16_t> & out_bf16) {
    if (!shm_ || rows <= 0 || rows > DSV41_MP_MAX_SEED_ROWS) return false;
    shm_->arg_i0 = bank;
    shm_->arg_i1 = rows;
    if (!dispatch_cmd(dsv41_mp_cmd::SNAPSHOT_SEED)) return false;
    const size_t elems = (size_t) rows * (size_t) DSV41_HIDDEN;
    out_bf16.resize(elems);
    std::memcpy(out_bf16.data(), shm_->seed_bf16, elems * sizeof(uint16_t));
    return true;
}

bool dsv41_mp_coordinator::commit_dspark_main_x(int slot_id, int src_bank, int row_start, int n_acc, int accept_start_pos) {
    if (!shm_) return false;
    shm_->arg_i0 = slot_id;
    shm_->arg_i1 = src_bank;
    shm_->arg_i2 = row_start;
    shm_->arg_i3 = n_acc;
    shm_->arg_i4 = accept_start_pos;
    return dispatch_cmd(dsv41_mp_cmd::COMMIT_DSPARK_DEV);
}

bool dsv41_mp_coordinator::commit_dspark_main_x_host(int slot_id, const uint16_t * main_x_bf16, int n_acc, int accept_start_pos) {
    if (!shm_ || !main_x_bf16 || n_acc <= 0 || n_acc > DSV41_MP_MAX_SEED_ROWS) return false;
    std::memcpy(shm_->seed_bf16, main_x_bf16, (size_t) n_acc * (size_t) DSV41_HIDDEN * sizeof(uint16_t));
    shm_->arg_i0 = slot_id;
    shm_->arg_i1 = n_acc;
    shm_->arg_i2 = accept_start_pos;
    return dispatch_cmd(dsv41_mp_cmd::COMMIT_DSPARK_HOST);
}

int dsv41_mp_coordinator::propose_dspark_draft(int slot_id, int32_t anchor_token, int32_t anchor_pos, int n_max, int32_t * out_drafts) {
    if (!shm_ || !out_drafts || n_max <= 0) return 0;
    shm_->mtp_slots[0]   = slot_id;
    shm_->mtp_anchors[0] = anchor_token;
    shm_->mtp_pos[0]     = anchor_pos;
    shm_->mtp_nmax[0]    = n_max;
    shm_->mtp_got[0]     = 0;
    if (!dispatch_cmd(dsv41_mp_cmd::PROPOSE_DSPARK)) return 0;
    const int got = std::clamp<int>(shm_->mtp_got[0], 0, std::min(n_max, DSV41_DSPARK_MTP_ROWS));
    for (int i = 0; i < got; ++i) out_drafts[i] = shm_->mtp_drafts[0][i];
    return got;
}

bool dsv41_mp_coordinator::propose_dspark_draft_batch(int               n_batch,
                                                      const int *       slot_ids,
                                                      const int32_t *   anchor_tokens,
                                                      const int32_t *   anchor_pos,
                                                      const int *       n_max_per_seq,
                                                      int32_t * const * out_drafts,
                                                      int32_t *         out_n_drafts) {
    if (!shm_ || n_batch <= 0 || n_batch > DSV41_MAX_SLOTS) return false;
    shm_->mtp_n_batch = n_batch;
    for (int i = 0; i < n_batch; ++i) {
        shm_->mtp_slots[i]   = slot_ids[i];
        shm_->mtp_anchors[i] = anchor_tokens[i];
        shm_->mtp_pos[i]     = anchor_pos[i];
        shm_->mtp_nmax[i]    = n_max_per_seq[i];
        shm_->mtp_got[i]     = 0;
    }
    if (!dispatch_cmd(dsv41_mp_cmd::PROPOSE_DSPARK_BATCH)) return false;
    for (int i = 0; i < n_batch; ++i) {
        const int got = std::clamp<int>(shm_->mtp_got[i], 0, std::min(n_max_per_seq[i], DSV41_DSPARK_MTP_ROWS));
        out_n_drafts[i] = got;
        if (out_drafts[i]) {
            for (int k = 0; k < got; ++k) out_drafts[i][k] = shm_->mtp_drafts[i][k];
        }
    }
    return true;
}

bool dsv41_mp_coordinator::run_batched_mega(int                                           bank,
                                            const uint16_t *                              emb_bf16,
                                            int                                           bucket_rows,
                                            const std::vector<dsv41_batched_seq_item> &   items,
                                            int                                           bucket_idx,
                                            int                                           context_len,
                                            bool                                          in_graph_comm,
                                            bool                                          run_tails,
                                            bool                                          use_carry_pool,
                                            bool                                          want_top1,
                                            const std::vector<dsv41_mp_seed_stage_desc> & seed_stages,
                                            std::vector<vocab_shard_top1> &               out_top1) {
    if (!shm_ || items.empty() || (int) items.size() > DSV41_MAX_SLOTS ||
        bucket_rows <= 0 || bucket_rows > DSV41_MP_MAX_EMB_ROWS) {
        return false;
    }
    if (emb_bf16) {
        std::memcpy(shm_->emb_bf16, emb_bf16, (size_t) bucket_rows * (size_t) DSV41_HIDDEN * sizeof(uint16_t));
    }
    shm_->arg_i0 = bank;
    shm_->arg_i1 = bucket_rows;
    shm_->arg_i2 = bucket_idx;
    shm_->arg_i3 = context_len;
    shm_->arg_b0 = in_graph_comm ? 1u : 0u;
    shm_->arg_b1 = run_tails ? 1u : 0u;
    shm_->arg_b2 = use_carry_pool ? 1u : 0u;
    shm_->arg_b3 = (want_top1 && run_tails) ? 1u : 0u;
    shm_->arg_b4 = (!seed_stages.empty() && run_tails) ? 1u : 0u;
    shm_->arg_b5 = emb_bf16 ? 1u : 0u;

    shm_->n_items = (int32_t) items.size();
    for (size_t i = 0; i < items.size(); ++i) shm_->items[i] = items[i];

    const int n_ss = std::min<int>((int) seed_stages.size(), DSV41_MAX_SLOTS);
    shm_->n_seed_stages = (run_tails ? n_ss : 0);
    for (int i = 0; i < shm_->n_seed_stages; ++i) shm_->seed_stages[i] = seed_stages[(size_t) i];

    if (!dispatch_cmd(dsv41_mp_cmd::RUN_BATCHED_MEGA)) return false;

    if (want_top1 && run_tails) {
        const int n_rows = std::min<int>(bucket_rows, DSV41_MP_MAX_TOP1_ROWS);
        out_top1.resize((size_t) n_rows);
        for (int row = 0; row < n_rows; ++row) {
            vocab_shard_top1 best;
            for (int r = 0; r < world_; ++r) {
                const auto & cand = shm_->top1[r][row];
                if (cand.val > best.val) best = cand;
            }
            out_top1[(size_t) row] = best;
        }
    }
    return true;
}

bool dsv41_mp_coordinator::commit_and_propose_dspark(const std::vector<dsv41_mp_commit_desc> & commits,
                                                     int                                       n_propose,
                                                     const int *                               slot_ids,
                                                     const int32_t *                           anchor_tokens,
                                                     const int32_t *                           anchor_pos,
                                                     const int *                               n_max_per_seq,
                                                     int32_t * const *                         out_drafts,
                                                     int32_t *                                 out_n_drafts) {
    if (!shm_) return false;
    if (commits.empty() && n_propose <= 0) return true;
    if (n_propose > DSV41_MAX_SLOTS) return false;

    const int nc = std::min<int>((int) commits.size(), DSV41_MAX_SLOTS);
    shm_->n_commits = nc;
    for (int i = 0; i < nc; ++i) shm_->commits[i] = commits[(size_t) i];

    shm_->mtp_n_batch = std::max(0, n_propose);
    for (int i = 0; i < shm_->mtp_n_batch; ++i) {
        shm_->mtp_slots[i]   = slot_ids[i];
        shm_->mtp_anchors[i] = anchor_tokens[i];
        shm_->mtp_pos[i]     = anchor_pos[i];
        shm_->mtp_nmax[i]    = n_max_per_seq[i];
        shm_->mtp_got[i]     = 0;
    }
    if (!dispatch_cmd(dsv41_mp_cmd::COMMIT_AND_PROPOSE)) return false;

    for (int i = 0; i < shm_->mtp_n_batch; ++i) {
        const int got = std::clamp<int>(shm_->mtp_got[i], 0, std::min(n_max_per_seq[i], DSV41_DSPARK_MTP_ROWS));
        if (out_n_drafts) out_n_drafts[i] = got;
        if (out_drafts && out_drafts[i]) {
            for (int k = 0; k < got; ++k) out_drafts[i][k] = shm_->mtp_drafts[i][k];
        }
    }
    return true;
}

void dsv41_mp_coordinator::reset_slot(int slot_id, int pos_from, bool reset_carry) {
    if (!shm_) return;
    shm_->arg_i0 = slot_id;
    shm_->arg_i1 = pos_from;
    shm_->arg_b0 = reset_carry ? 1u : 0u;
    dispatch_cmd(dsv41_mp_cmd::RESET_SLOT);
}

int dsv41_mp_worker_main(int argc, char ** argv) {
#if !defined(__linux__)
    (void) argc;
    (void) argv;
    return 1;
#else
    if (argc < 5) {
        std::fprintf(stderr, "[dsv41-mp-worker] usage: --axera-mp-worker <shm_name> <rank> <world>\n");
        return 2;
    }
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    const char * shm_name = argv[2];
    const int    rank     = std::atoi(argv[3]);
    const int    world    = std::atoi(argv[4]);
    if (rank < 0 || world <= 1 || rank >= world || world > DSV41_MP_MAX_RANKS) return 2;

    const int fd = shm_open(shm_name, O_RDWR, 0600);
    if (fd < 0) {
        std::fprintf(stderr, "[dsv41-mp-worker r=%d] shm_open(%s) failed\n", rank, shm_name);
        return 3;
    }
    void * mem = mmap(nullptr, sizeof(dsv41_mp_shm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (mem == MAP_FAILED) return 3;
    auto * shm = static_cast<dsv41_mp_shm *>(mem);

    if (shm->probe_mode != 0u) {
        auto probe_barrier = [&]() { dsv41_mp_worker_barrier(shm, world); };
        const bool ok = mc_device_runtime::probe_shmem_1hop_peers(
            rank, world, shm->shmem_uid, probe_barrier, shm->topo_1hop[rank]);
        if (!ok) {
            shm->init_failed.store(1u, std::memory_order_release);
        }
        munmap(shm, sizeof(dsv41_mp_shm));
        return ok ? 0 : 7;
    }

    dsv41_engine_config cfg;
    dsv41_aot_manifest  aot;
    const std::string   aot_path(shm->aot_path);
    const std::string   kdir(shm->kernel_dir);
    const std::string   ckpt_dir(shm->ckpt_dir);
    if (!aot_path.empty() && dsv41_load_aot_manifest_file(aot_path, world, aot)) {
        cfg = dsv41_engine_config_from_aot_manifest(aot, kdir, world, shm->prefer_axcl != 0);
    } else {
        cfg.world       = world;
        cfg.dir         = kdir;
        cfg.prefer_axcl = (shm->prefer_axcl != 0);
    }
    // Slice rank-specific kernel roles strictly to this worker's global rank and run local_world = 1 on device `rank`.
    if (rank < (int) cfg.rank_role_files.size()) {
        auto my_roles = cfg.rank_role_files[(size_t) rank];
        cfg.rank_role_files.clear();
        cfg.rank_role_files.push_back(std::move(my_roles));
    } else {
        cfg.rank_role_files.clear();
    }
    if (rank < (int) cfg.rank_role_neulink_meta.size()) {
        auto my_nl_meta = cfg.rank_role_neulink_meta[(size_t) rank];
        cfg.rank_role_neulink_meta.clear();
        cfg.rank_role_neulink_meta.push_back(std::move(my_nl_meta));
    } else {
        cfg.rank_role_neulink_meta.clear();
    }
    if (rank < (int) cfg.rank_dirs.size()) {
        auto my_dir = cfg.rank_dirs[(size_t) rank];
        cfg.rank_dirs.clear();
        cfg.rank_dirs.push_back(std::move(my_dir));
    } else {
        cfg.rank_dirs.clear();
    }
    cfg.world        = 1;
    cfg.global_world = world;
    cfg.global_rank  = rank;
    cfg.device_ids   = { shm->ring_dev[rank] };
    cfg.double_buf   = (shm->double_buf != 0);

    dsv41_safetensors_index ckpt_idx;
    if (!ckpt_dir.empty()) {
        if (!ckpt_idx.load_dir(ckpt_dir)) {
            std::fprintf(stderr, "[dsv41-mp-worker r=%d] failed to index checkpoint %s\n", rank, ckpt_dir.c_str());
            shm->init_failed.store(1u, std::memory_order_release);
            munmap(shm, sizeof(dsv41_mp_shm));
            return 4;
        }
    }

    dsv41_rank_engine eng;
    auto barrier_fn = [&]() { dsv41_mp_worker_barrier(shm, world); };
    if (shm->neulink_fused != 0u) {
        if (!eng.init_runtime_only(cfg)) {
            std::fprintf(stderr, "[dsv41-mp-worker r=%d dev=%d] engine.init_runtime_only failed\n", rank, shm->ring_dev[rank]);
            shm->init_failed.store(1u, std::memory_order_release);
            munmap(shm, sizeof(dsv41_mp_shm));
            return 5;
        }
        if (!eng.init_mp_shmem(shm->shmem_uid, std::string(shm->shm_ar_name), barrier_fn)) {
            std::fprintf(stderr, "[dsv41-mp-worker r=%d dev=%d] init_mp_shmem failed\n", rank, shm->ring_dev[rank]);
            eng.release();
            shm->init_failed.store(1u, std::memory_order_release);
            munmap(shm, sizeof(dsv41_mp_shm));
            return 6;
        }
        if (!eng.load_all_kernels()) {
            std::fprintf(stderr, "[dsv41-mp-worker r=%d dev=%d] load_all_kernels (SET_IMM patched) failed\n",
                         rank, shm->ring_dev[rank]);
            eng.release();
            shm->init_failed.store(1u, std::memory_order_release);
            munmap(shm, sizeof(dsv41_mp_shm));
            return 8;
        }
    } else {
        if (!eng.init(cfg)) {
            std::fprintf(stderr, "[dsv41-mp-worker r=%d] engine.init failed\n", rank);
            shm->init_failed.store(1u, std::memory_order_release);
            munmap(shm, sizeof(dsv41_mp_shm));
            return 5;
        }
        if (!eng.init_mp_ccl(shm->ccl_root, barrier_fn)) {
            std::fprintf(stderr, "[dsv41-mp-worker r=%d] init_mp_ccl failed\n", rank);
            eng.release();
            shm->init_failed.store(1u, std::memory_order_release);
            munmap(shm, sizeof(dsv41_mp_shm));
            return 6;
        }
    }

    if (rank == 0) {
        refresh_caps_from_engine(eng, shm->caps);
    }
    dsv41_mp_worker_barrier(shm, world);
    shm->ready_mask.fetch_or(1u << (uint32_t) rank, std::memory_order_release);

    comm_options local_comm_opts{};
    local_comm_opts.world = 1;
    comm_group          local_comm(local_comm_opts);
    sched_config local_sched_cfg{};
    local_sched_cfg.world = 1;
    multichip_scheduler local_sched(local_sched_cfg);

    uint32_t last_seq = 0;
    for (;;) {
        int spins = 0;
        while (shm->cmd_seq.load(std::memory_order_acquire) == last_seq) {
            if (++spins < 8192) cpu_pause_hint();
            else if (spins < 32768) std::this_thread::yield();
            else std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        last_seq = shm->cmd_seq.load(std::memory_order_acquire);
        const dsv41_mp_cmd cmd = shm->cmd;
        if (cmd == dsv41_mp_cmd::SHUTDOWN) {
            dsv41_mp_worker_barrier(shm, world);
            eng.release();
            shm->cmd_ok_mask.fetch_or(1u << (uint32_t) rank, std::memory_order_release);
            shm->done_mask.fetch_or(1u << (uint32_t) rank, std::memory_order_release);
            munmap(shm, sizeof(dsv41_mp_shm));
            return 0;
        }

        bool ok = true;
        switch (cmd) {
            case dsv41_mp_cmd::INIT_KV_POOL:
                ok = eng.init_persistent_kv_pool(shm->arg_i0, shm->arg_i1, shm->arg_i2);
                if (rank == 0) refresh_caps_from_engine(eng, shm->caps);
                break;
            case dsv41_mp_cmd::LOAD_WEIGHTS:
                ok = ckpt_idx.loaded() ? eng.load_checkpoint_weights(ckpt_idx, false) : true;
                dsv41_mp_worker_barrier(shm, world);
                if (rank == 0) refresh_caps_from_engine(eng, shm->caps);
                break;
            case dsv41_mp_cmd::BUILD_BUCKET_PLAN:
                ok = eng.build_bucket_exec_plan(shm->arg_i0, shm->arg_b0 != 0, shm->arg_i1);
                if (rank == 0) refresh_caps_from_engine(eng, shm->caps);
                break;
            case dsv41_mp_cmd::BUILD_BATCHED_PLAN:
                ok = eng.build_batched_exec_plan(shm->arg_i0, shm->arg_b0 != 0, shm->arg_b1 != 0);
                if (rank == 0) refresh_caps_from_engine(eng, shm->caps);
                break;
            case dsv41_mp_cmd::UPLOAD_INPUT:
                ok = eng.upload_input_bf16_slot(shm->arg_i0, shm->emb_bf16, shm->arg_i1, &local_sched);
                break;
            case dsv41_mp_cmd::PREPARE_BATCHED: {
                std::vector<dsv41_batched_seq_item> its(shm->items, shm->items + shm->n_items);
                ok = eng.prepare_batched_step_state(its, shm->arg_i0, shm->arg_i1, &local_sched, shm->arg_b0 != 0);
                break;
            }
            case dsv41_mp_cmd::RUN_BATCHED: {
                std::vector<dsv41_batched_seq_item> its(shm->items, shm->items + shm->n_items);
                ok = eng.run_batched_40l_all_ranks(its, shm->arg_i0, local_comm, local_sched,
                                                   shm->arg_b0 != 0, shm->arg_b1 != 0, shm->arg_b2 != 0);
                break;
            }
            case dsv41_mp_cmd::PREPARE_BUCKET:
                ok = eng.prepare_step_state_slot(shm->arg_i0, shm->arg_i1, shm->arg_i2, shm->arg_i3, shm->arg_i4, &local_sched);
                break;
            case dsv41_mp_cmd::RUN_BUCKET:
                ok = eng.run_bucket_40l_all_ranks_slot(shm->arg_i0, shm->arg_i1, local_comm, local_sched,
                                                       shm->arg_b0 != 0, shm->arg_b1 != 0);
                break;
            case dsv41_mp_cmd::MACRO_PREFILL_2048:
                ok = eng.run_macro_prefill_2048_all_ranks_slot(shm->arg_i0, shm->arg_i1, shm->emb_bf16,
                                                               shm->arg_i2, local_comm, local_sched, shm->arg_b0 != 0);
                break;
            case dsv41_mp_cmd::READ_TOP1: {
                std::vector<vocab_shard_top1> t1;
                ok = eng.read_lm_head_top1_all_rows(shm->arg_i0, shm->arg_i1, local_sched, t1);
                if (ok) {
                    const int n = std::min<int>((int) t1.size(), DSV41_MP_MAX_TOP1_ROWS);
                    for (int i = 0; i < n; ++i) shm->top1[rank][i] = t1[(size_t) i];
                }
                break;
            }
            case dsv41_mp_cmd::SNAPSHOT_SEED: {
                if (rank == 0) {
                    std::vector<uint16_t> snap;
                    ok = eng.snapshot_dspark_main_x(shm->arg_i0, shm->arg_i1, snap);
                    if (ok) {
                        const size_t elems = std::min<size_t>(snap.size(), (size_t) DSV41_MP_MAX_SEED_ROWS * DSV41_HIDDEN);
                        std::memcpy(shm->seed_bf16, snap.data(), elems * sizeof(uint16_t));
                    }
                }
                break;
            }
            case dsv41_mp_cmd::COMMIT_DSPARK_DEV:
                ok = eng.commit_dspark_main_x_mp_worker(shm->arg_i0, shm->arg_i1, shm->arg_i2, shm->arg_i3, shm->arg_i4,
                                                        shm->mtp_commit_kv, barrier_fn);
                break;
            case dsv41_mp_cmd::COMMIT_DSPARK_HOST:
                ok = eng.commit_dspark_main_x_host_mp_worker(shm->arg_i0, shm->seed_bf16, shm->arg_i1, shm->arg_i2,
                                                             shm->mtp_commit_kv, barrier_fn);
                break;
            case dsv41_mp_cmd::PROPOSE_DSPARK: {
                const int got = eng.propose_dspark_draft_mp_worker(
                    shm->mtp_slots[0], ckpt_idx, shm->mtp_anchors[0], shm->mtp_pos[0], shm->mtp_nmax[0],
                    local_comm, local_sched, shm->mtp_lb[0], shm->mtp_best[0], barrier_fn, shm->mtp_drafts[0]);
                if (rank == 0) shm->mtp_got[0] = got;
                ok = true;
                break;
            }
            case dsv41_mp_cmd::PROPOSE_DSPARK_BATCH: {
                ok = eng.propose_dspark_draft_batch_mp_worker(
                    shm->mtp_n_batch, shm->mtp_slots, ckpt_idx, shm->mtp_anchors, shm->mtp_pos, shm->mtp_nmax,
                    local_comm, local_sched, shm->mtp_lb, shm->mtp_best, barrier_fn, shm->mtp_drafts, shm->mtp_got);
                break;
            }
            case dsv41_mp_cmd::RUN_BATCHED_MEGA: {
                const int  bank       = shm->arg_i0;
                const int  b_rows     = shm->arg_i1;
                const int  b_idx      = shm->arg_i2;
                const int  ctx_len    = shm->arg_i3;
                const bool in_g_comm  = (shm->arg_b0 != 0);
                const bool run_tails  = (shm->arg_b1 != 0);
                const bool use_carry  = (shm->arg_b2 != 0);
                const bool want_top1  = (shm->arg_b3 != 0);
                const bool want_stage = (shm->arg_b4 != 0);
                const bool has_emb    = (shm->arg_b5 != 0);
                std::vector<dsv41_batched_seq_item> its(shm->items, shm->items + shm->n_items);
                if (has_emb) {
                    ok = eng.upload_input_bf16_slot(bank, shm->emb_bf16, b_rows, &local_sched);
                }
                if (ok) {
                    ok = eng.prepare_batched_step_state(its, b_rows, ctx_len, &local_sched, use_carry);
                }
                if (ok) {
                    ok = eng.run_batched_40l_all_ranks(its, b_idx, local_comm, local_sched,
                                                       in_g_comm, run_tails, use_carry);
                }
                if (ok && want_top1 && run_tails) {
                    std::vector<vocab_shard_top1> t1;
                    ok = eng.read_lm_head_top1_all_rows(bank, b_rows, local_sched, t1);
                    if (ok) {
                        const int n = std::min<int>((int) t1.size(), DSV41_MP_MAX_TOP1_ROWS);
                        for (int i = 0; i < n; ++i) shm->top1[rank][i] = t1[(size_t) i];
                    }
                }
                if (ok && want_stage && run_tails && shm->n_seed_stages > 0 && rank == 0) {
                    std::vector<uint16_t> snap;
                    if (eng.snapshot_dspark_main_x(bank, b_rows, snap)) {
                        const size_t h = (size_t) DSV41_HIDDEN;
                        for (int si = 0; si < shm->n_seed_stages; ++si) {
                            const auto & ss = shm->seed_stages[si];
                            const int    sl = std::clamp(ss.slot_id, 0, DSV41_MAX_SLOTS - 1);
                            const int    nr = std::clamp(ss.n_rows, 0, DSV41_DSPARK_MTP_ROWS);
                            const int    ro = std::max(0, ss.src_row_off);
                            if (nr > 0 && (size_t) (ro + nr) * h <= snap.size()) {
                                std::memcpy(shm->staged_seed_bf16[sl],
                                            snap.data() + (size_t) ro * h,
                                            (size_t) nr * h * sizeof(uint16_t));
                            }
                        }
                    }
                }
                break;
            }
            case dsv41_mp_cmd::COMMIT_AND_PROPOSE: {
                if (shm->n_commits > 0) {
                    ok = eng.commit_dspark_main_x_batch_mp_worker(
                        shm->n_commits, shm->commits, shm->staged_seed_bf16, shm->mtp_commit_kv, barrier_fn);
                }
                if (ok && shm->mtp_n_batch == 1) {
                    const int got = eng.propose_dspark_draft_mp_worker(
                        shm->mtp_slots[0], ckpt_idx, shm->mtp_anchors[0], shm->mtp_pos[0], shm->mtp_nmax[0],
                        local_comm, local_sched, shm->mtp_lb[0], shm->mtp_best[0], barrier_fn, shm->mtp_drafts[0]);
                    if (rank == 0) shm->mtp_got[0] = got;
                } else if (ok && shm->mtp_n_batch >= 2) {
                    ok = eng.propose_dspark_draft_batch_mp_worker(
                        shm->mtp_n_batch, shm->mtp_slots, ckpt_idx, shm->mtp_anchors, shm->mtp_pos, shm->mtp_nmax,
                        local_comm, local_sched, shm->mtp_lb, shm->mtp_best, barrier_fn, shm->mtp_drafts, shm->mtp_got);
                }
                break;
            }
            case dsv41_mp_cmd::RESET_SLOT:
                eng.reset_dspark_window_kv(shm->arg_i0, shm->arg_i1);
                if (shm->arg_b0 != 0) eng.reset_slot_carry(shm->arg_i0);
                break;
            default:
                break;
        }

        if (ok) shm->cmd_ok_mask.fetch_or(1u << (uint32_t) rank, std::memory_order_release);
        shm->done_mask.fetch_or(1u << (uint32_t) rank, std::memory_order_release);
    }
#endif
}

}  // namespace axera
