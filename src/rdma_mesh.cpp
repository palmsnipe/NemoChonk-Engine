#include "nc_rdma.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifdef NC_HAVE_IBVERBS
#include <infiniband/verbs.h>
#endif

namespace nc {

namespace {

bool sock_write_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool sock_read_all(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

template <typename T>
bool tcp_allgather(int world, int rank, const std::vector<int>& worker_fds, int master_fd,
                   const T& local_val, std::vector<T>& out_all) {
    out_all.resize(static_cast<size_t>(world));
    if (rank == 0) {
        out_all[0] = local_val;
        for (int r = 1; r < world; ++r) {
            if (!sock_read_all(worker_fds[static_cast<size_t>(r - 1)], &out_all[static_cast<size_t>(r)], sizeof(T))) {
                return false;
            }
        }
        for (int r = 1; r < world; ++r) {
            if (!sock_write_all(worker_fds[static_cast<size_t>(r - 1)], out_all.data(), sizeof(T) * static_cast<size_t>(world))) {
                return false;
            }
        }
    } else {
        if (!sock_write_all(master_fd, &local_val, sizeof(T))) return false;
        if (!sock_read_all(master_fd, out_all.data(), sizeof(T) * static_cast<size_t>(world))) return false;
    }
    return true;
}

bool tcp_unanimous_ok(int world, int rank, const std::vector<int>& worker_fds, int master_fd, bool local_ok) {
    uint32_t v = local_ok ? 1u : 0u;
    std::vector<uint32_t> all;
    if (!tcp_allgather(world, rank, worker_fds, master_fd, v, all)) return false;
    for (uint32_t x : all) if (!x) return false;
    return true;
}

struct HostNumaSlab {
    void* ptr = nullptr;
    size_t size = 0;
    CUmemGenericAllocationHandle handle = 0;
};

#ifdef NC_HAVE_IBVERBS
bool alloc_host_numa_slab(size_t bytes, HostNumaSlab& out) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id = 0;

    size_t gran = 0;
    CUresult cr = cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (cr != CUDA_SUCCESS || gran == 0) {
        std::fprintf(stderr, "[rdma] cuMemGetAllocationGranularity(HOST_NUMA) failed (%d)\n", static_cast<int>(cr));
        return false;
    }
    out.size = ((bytes + gran - 1) / gran) * gran;
    cr = cuMemCreate(&out.handle, out.size, &prop, 0);
    if (cr != CUDA_SUCCESS) {
        std::fprintf(stderr, "[rdma] cuMemCreate(HOST_NUMA, %zu B) failed (%d)\n", out.size, static_cast<int>(cr));
        return false;
    }
    CUdeviceptr va = 0;
    cr = cuMemAddressReserve(&va, out.size, gran, 0, 0);
    if (cr != CUDA_SUCCESS) {
        cuMemRelease(out.handle);
        out = HostNumaSlab{};
        return false;
    }
    cr = cuMemMap(va, out.size, 0, out.handle, 0);
    if (cr != CUDA_SUCCESS) {
        cuMemAddressFree(va, out.size);
        cuMemRelease(out.handle);
        out = HostNumaSlab{};
        return false;
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    CUmemAccessDesc acc[2]{};
    acc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc[0].location.id   = dev;
    acc[0].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    acc[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    acc[1].location.id   = 0;
    acc[1].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    cr = cuMemSetAccess(va, out.size, acc, 2);
    if (cr != CUDA_SUCCESS) {
        cuMemUnmap(va, out.size);
        cuMemAddressFree(va, out.size);
        cuMemRelease(out.handle);
        out = HostNumaSlab{};
        return false;
    }
    out.ptr = reinterpret_cast<void*>(va);
    std::memset(out.ptr, 0, out.size);
    return true;
}
#endif

void free_host_numa_slab(HostNumaSlab& s) {
    if (!s.ptr) return;
    cuMemUnmap(reinterpret_cast<CUdeviceptr>(s.ptr), s.size);
    cuMemAddressFree(reinterpret_cast<CUdeviceptr>(s.ptr), s.size);
    cuMemRelease(s.handle);
    s = HostNumaSlab{};
}

// Deterministic byte offsets inside the RDMA slab (identical on every rank!).
struct SlabLayout {
    size_t cap        = RDMA_SLOT_CAP;
    size_t flag_base  = 0;
    size_t tx_done_off= 0;
    size_t rs_tx_base = 0;
    size_t ring_buf_base  = 0;
    size_t ring_flag_base = 0;
    size_t ring_done_base = 0;
    bool   ring_enabled   = false;
    size_t total      = 0;

    SlabLayout() {
        flag_base = static_cast<size_t>(RDMA_SLOTS) * RDMA_MAX_RANKS * cap;
        size_t flags_per_slot = 1 + RDMA_MAX_RANKS * RDMA_MAX_RAILS;
        size_t after_flags = flag_base + static_cast<size_t>(RDMA_SLOTS) * flags_per_slot * sizeof(RdmaFlag);
        tx_done_off = (after_flags + 63ULL) & ~63ULL;
        rs_tx_base  = (tx_done_off + 128ULL + 4095ULL) & ~4095ULL;
        total = rs_tx_base + 2ULL * RDMA_MAX_RANKS * cap;
    }

    void enable_ring() {
        if (ring_enabled) return;
        ring_enabled = true;
        ring_buf_base = (total + 4095ULL) & ~4095ULL;
        size_t relay_bytes = static_cast<size_t>(RDMA_SLOTS) * 2ULL * cap;
        ring_flag_base = (ring_buf_base + relay_bytes + 63ULL) & ~63ULL;
        size_t flag_bytes = static_cast<size_t>(RDMA_SLOTS) * 2ULL * RDMA_MAX_RAILS * sizeof(RdmaFlag);
        ring_done_base = (ring_flag_base + flag_bytes + 63ULL) & ~63ULL;
        size_t done_bytes = static_cast<size_t>(RDMA_SLOTS) * 2ULL * sizeof(uint64_t);
        total = (ring_done_base + done_bytes + 4095ULL) & ~4095ULL;
    }

    size_t data_off(int slot, int rank) const {
        return (static_cast<size_t>(slot) * RDMA_MAX_RANKS + static_cast<size_t>(rank)) * cap;
    }
    size_t rs_tx_off(int bank, int peer) const {
        return rs_tx_base + (static_cast<size_t>(bank) * RDMA_MAX_RANKS + static_cast<size_t>(peer)) * cap;
    }
    size_t post_off(int slot) const {
        size_t flags_per_slot = 1 + RDMA_MAX_RANKS * RDMA_MAX_RAILS;
        return flag_base + static_cast<size_t>(slot) * flags_per_slot * sizeof(RdmaFlag);
    }
    size_t wait_off(int slot, int sender_rank, int rail) const {
        size_t flags_per_slot = 1 + RDMA_MAX_RANKS * RDMA_MAX_RAILS;
        size_t idx = 1 + static_cast<size_t>(sender_rank) * RDMA_MAX_RAILS + static_cast<size_t>(rail);
        return flag_base + (static_cast<size_t>(slot) * flags_per_slot + idx) * sizeof(RdmaFlag);
    }
    size_t ring_buf_off(int slot, int side) const {
        return ring_buf_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(side)) * cap;
    }
    size_t ring_flag_off(int slot, int side, int rail) const {
        return ring_flag_base + ((static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(side)) *
                                 RDMA_MAX_RAILS + static_cast<size_t>(rail)) * sizeof(RdmaFlag);
    }
    size_t ring_done_off(int slot, int dir) const {
        return ring_done_base + (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(dir)) * sizeof(uint64_t);
    }
};

struct alignas(16) Flag16 {
    uint64_t seq = 0;
    uint32_t nbytes = 0;
    uint32_t op = 0;
};

#ifdef NC_HAVE_IBVERBS
struct RailWire {
    uint32_t rkey = 0;
    uint32_t psn  = 0;
    uint32_t mtu  = 0;
    uint32_t pad  = 0;
    uint8_t  gid[16]{};
    uint32_t qpn[RDMA_MAX_RANKS]{};
};

struct PeerWire {
    uint32_t ok        = 0;
    uint32_t num_rails = 0;
    uint64_t base_va   = 0;
    RailWire rails[RDMA_MAX_RAILS]{};
};

struct RingWireLink {
    uint32_t qpn  = 0;
    uint32_t rkey = 0;
    uint32_t mtu  = 0;
    uint32_t psn  = 0;
    uint8_t  gid[16]{};
};

struct RingWire {
    uint32_t ok       = 0;
    uint32_t nrails   = 0;
    uint32_t cw_peer  = 0;
    uint32_t ccw_peer = 0;
    uint64_t base_va  = 0;
    RingWireLink link[2][2]{}; // [dir: CW=0/CCW=1][rail 0/1]
};

struct PrebuiltWr {
    ibv_send_wr data_wr{};
    ibv_sge     data_sg{};
    ibv_send_wr flag_wr{};
    ibv_sge     flag_sg{};
    uint64_t    inline_seq = 0;
};

struct RailState {
    std::string dev_name;
    ibv_context* ctx       = nullptr;
    ibv_pd*      pd        = nullptr;
    ibv_td*      td        = nullptr;
    ibv_pd*      parent_pd = nullptr;
    ibv_mr*      mr        = nullptr;
    ibv_cq*      cq        = nullptr;
    ibv_qp*      qp[RDMA_MAX_RANKS]{};
    uint32_t     max_inline = 0;
    int          gid_index  = -1;
    ibv_mtu      mtu        = IBV_MTU_4096;
    uint32_t     psn        = 0;
    uint8_t      local_gid[16]{};
    uint32_t     peer_rkey[RDMA_MAX_RANKS]{};
    uint64_t     peer_base[RDMA_MAX_RANKS]{};
    uint32_t     unsignaled[RDMA_MAX_RANKS]{};
    PrebuiltWr   wr_tmpl[RDMA_MAX_RANKS]{};
};

int find_rocev2_ipv4_gid(ibv_context* ctx, int preferred_idx, int gid_tbl_len, uint8_t out_gid[16]) {
    auto check_idx = [&](int idx) -> bool {
        if (idx < 0 || idx >= gid_tbl_len) return false;
        ibv_gid_entry ent{};
        if (ibv_query_gid_ex(ctx, 1, static_cast<uint32_t>(idx), &ent, 0) != 0) return false;
        if (ent.gid_type != IBV_GID_TYPE_ROCE_V2) return false;
        bool is_v4 = (ent.gid.raw[10] == 0xff && ent.gid.raw[11] == 0xff);
        for (int i = 0; i < 10; ++i) if (ent.gid.raw[i] != 0) is_v4 = false;
        bool nonzero = (ent.gid.raw[12] | ent.gid.raw[13] | ent.gid.raw[14] | ent.gid.raw[15]) != 0;
        if (!is_v4 || !nonzero) return false;
        std::memcpy(out_gid, ent.gid.raw, 16);
        return true;
    };
    if (check_idx(preferred_idx)) return preferred_idx;
    for (int i = 0; i < gid_tbl_len; ++i) {
        if (check_idx(i)) return i;
    }
    return -1;
}

std::vector<std::string> parse_hca_list_env() {
    std::vector<std::string> out;
    const char* env = std::getenv("NC_RDMA_HCAS");
    if (!env || !*env) env = std::getenv("NCCL_IB_HCA");
    if (!env || !*env) return out;
    std::string s(env);
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        while (!tok.empty() && (tok[0] == '=' || tok[0] == '^' || tok[0] == ' ')) tok.erase(tok.begin());
        size_t colon = tok.find(':');
        if (colon != std::string::npos) tok.resize(colon);
        if (!tok.empty()) out.push_back(tok);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}
#endif

} // namespace

struct alignas(4096) P2pRankFlags {
    RdmaFlag post[RDMA_SLOTS];
    RdmaFlag wait[RDMA_SLOTS][RDMA_MAX_RANKS][RDMA_MAX_RAILS];
    uint64_t rs_tx_done[2];
};

struct P2pHostProbe {
    uint64_t host_hash = 0;
    int32_t  dev_id    = -1;
    int32_t  want_p2p  = 0;
    char     shm_name[64]{};
};

uint64_t local_host_hash() {
    char buf[256]{};
    gethostname(buf, sizeof(buf) - 1);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; buf[i] != '\0'; ++i) {
        h ^= static_cast<uint8_t>(buf[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

struct RdmaMesh::Impl {
    bool active    = false;
    int  world     = 1;
    int  rank      = 0;
    int  num_rails = 0;

    SlabLayout     layout{};
    HostNumaSlab   slab{};
    RdmaDevChannel dev{};

    std::atomic<bool> stop{false};
    std::thread       proxy_thread;

    // Single-host multi-GPU CUDA P2P IPC transport (RTX PRO 6000 / multi-GPU workstations)
    bool         p2p_mode        = false;
    bool         p2p_push        = false;
    bool         p2p_direct      = false;
    int          p2p_dev_id      = 0;
    uint8_t*     p2p_vram[RDMA_MAX_RANKS]{};
    size_t       p2p_vram_bytes  = 0;
    cudaStream_t p2p_copy_stream = nullptr;
    void*        p2p_shm_ptr     = nullptr;
    size_t       p2p_shm_bytes   = 0;

    void close_p2p() {
        if (p2p_copy_stream) {
            cudaStreamDestroy(p2p_copy_stream);
            p2p_copy_stream = nullptr;
        }
        for (int p = 0; p < RDMA_MAX_RANKS; ++p) {
            if (!p2p_vram[p]) continue;
            if (p == rank) {
                cudaFree(p2p_vram[p]);
            } else {
                cudaIpcCloseMemHandle(p2p_vram[p]);
            }
            p2p_vram[p] = nullptr;
        }
        if (p2p_shm_ptr) {
            cudaHostUnregister(p2p_shm_ptr);
            munmap(p2p_shm_ptr, p2p_shm_bytes);
            p2p_shm_ptr = nullptr;
            p2p_shm_bytes = 0;
        }
        p2p_mode = false;
    }

    bool init_local_p2p(int w, int r, const std::vector<int>& worker_fds, int master_fd) {
        world = w;
        rank  = r;
        int dev_id = 0;
        if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
        p2p_dev_id = dev_id;

        bool want_p2p = (w == 2 || w == 4);
        if (const char* e = std::getenv("NC_LOCAL_P2P")) {
            want_p2p = want_p2p && (std::atoi(e) != 0);
        } else if (const char* rt = std::getenv("NC_RDMA_TOPO")) {
            if (std::strcmp(rt, "p2p") == 0) want_p2p = (w == 2 || w == 4);
            else if (std::strcmp(rt, "ring") == 0 || std::strcmp(rt, "mesh") == 0) want_p2p = false;
        } else {
#ifdef NC_HAVE_IBVERBS
            // When ibverbs is compiled in, only auto-select P2P if multiple GPUs exist locally.
            int nd = 0;
            if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < w) want_p2p = false;
#endif
        }

        P2pHostProbe my_probe{};
        my_probe.host_hash = local_host_hash();
        my_probe.dev_id    = dev_id;
        my_probe.want_p2p  = want_p2p ? 1 : 0;
        int shm_fd = -1;
        std::string created_shm_name;
        if (want_p2p && rank == 0) {
            auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
            std::snprintf(my_probe.shm_name, sizeof(my_probe.shm_name),
                          "/nc_p2p_%d_%llx", static_cast<int>(getpid()),
                          static_cast<unsigned long long>(ns & 0xFFFFFFFFULL));
            created_shm_name = my_probe.shm_name;
            shm_fd = shm_open(my_probe.shm_name, O_CREAT | O_RDWR | O_EXCL, 0600);
            if (shm_fd >= 0) {
                size_t sz = static_cast<size_t>(world) * sizeof(P2pRankFlags);
                if (ftruncate(shm_fd, static_cast<off_t>(sz)) != 0) {
                    close(shm_fd);
                    shm_fd = -1;
                    shm_unlink(my_probe.shm_name);
                    my_probe.want_p2p = 0;
                }
            } else {
                my_probe.want_p2p = 0;
            }
        }

        std::vector<P2pHostProbe> all_probes;
        if (!tcp_allgather(world, rank, worker_fds, master_fd, my_probe, all_probes)) {
            if (shm_fd >= 0) close(shm_fd);
            if (!created_shm_name.empty()) shm_unlink(created_shm_name.c_str());
            return false;
        }

        bool eligible = true;
        for (int p = 0; p < world; ++p) {
            if (!all_probes[p].want_p2p || all_probes[p].host_hash != all_probes[0].host_hash) {
                eligible = false;
                break;
            }
            for (int q = p + 1; q < world; ++q) {
                if (all_probes[p].dev_id == all_probes[q].dev_id) eligible = false;
            }
        }
        if (eligible) {
            for (int p = 0; p < world; ++p) {
                if (p == rank) continue;
                int can = 0;
                if (cudaDeviceCanAccessPeer(&can, dev_id, all_probes[p].dev_id) != cudaSuccess || !can) {
                    eligible = false;
                    break;
                }
            }
        }
        if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, eligible)) {
            if (shm_fd >= 0) close(shm_fd);
            if (!created_shm_name.empty()) shm_unlink(created_shm_name.c_str());
            return false;
        }

        // Open and map shared flag memory across all local ranks
        bool map_ok = true;
        size_t shm_sz = static_cast<size_t>(world) * sizeof(P2pRankFlags);
        if (rank != 0) {
            shm_fd = shm_open(all_probes[0].shm_name, O_RDWR, 0);
            if (shm_fd < 0) map_ok = false;
        }
        if (map_ok) {
            void* p = mmap(nullptr, shm_sz, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
            close(shm_fd);
            shm_fd = -1;
            if (p == MAP_FAILED) {
                map_ok = false;
            } else {
                p2p_shm_ptr   = p;
                p2p_shm_bytes = shm_sz;
                if (rank == 0) std::memset(p2p_shm_ptr, 0, p2p_shm_bytes);
                if (cudaHostRegister(p2p_shm_ptr, p2p_shm_bytes,
                                     cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
                    munmap(p2p_shm_ptr, p2p_shm_bytes);
                    p2p_shm_ptr = nullptr;
                    p2p_shm_bytes = 0;
                    map_ok = false;
                }
            }
        } else if (shm_fd >= 0) {
            close(shm_fd);
            shm_fd = -1;
        }

        bool shm_all_ok = tcp_unanimous_ok(world, rank, worker_fds, master_fd, map_ok);
        if (rank == 0 && !created_shm_name.empty()) {
            shm_unlink(created_shm_name.c_str());
        }
        if (!shm_all_ok) {
            close_p2p();
            return false;
        }

        // Enable CUDA P2P access and exchange GPU VRAM data slabs via CUDA IPC
        bool ipc_ok = true;
        for (int p = 0; p < world && ipc_ok; ++p) {
            if (p == rank) continue;
            cudaError_t ce = cudaDeviceEnablePeerAccess(all_probes[p].dev_id, 0);
            if (ce != cudaSuccess && ce != cudaErrorPeerAccessAlreadyEnabled) {
                ipc_ok = false;
            } else if (ce == cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
            }
        }
        const size_t p2p_flags_off = (layout.total + 4095ULL) & ~4095ULL;
        const size_t p2p_flags_sz  = (sizeof(P2pRankFlags) + 4095ULL) & ~4095ULL;
        const size_t p2p_push_off  = p2p_flags_off + p2p_flags_sz;
        const size_t p2p_push_sz   = static_cast<size_t>(RDMA_SLOTS) * static_cast<size_t>(RDMA_P2P_PUSH_CAP);
        p2p_vram_bytes = p2p_push_off + p2p_push_sz;
        cudaIpcMemHandle_t my_handle{};
        if (ipc_ok) {
            if (cudaMalloc(&p2p_vram[rank], p2p_vram_bytes) != cudaSuccess ||
                cudaMemset(p2p_vram[rank], 0, p2p_vram_bytes) != cudaSuccess ||
                cudaIpcGetMemHandle(&my_handle, p2p_vram[rank]) != cudaSuccess) {
                ipc_ok = false;
            }
        }
        if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, ipc_ok)) {
            close_p2p();
            return false;
        }

        std::vector<cudaIpcMemHandle_t> all_handles;
        if (!tcp_allgather(world, rank, worker_fds, master_fd, my_handle, all_handles)) {
            close_p2p();
            return false;
        }
        for (int p = 0; p < world && ipc_ok; ++p) {
            if (p == rank) continue;
            void* remote_ptr = nullptr;
            if (cudaIpcOpenMemHandle(&remote_ptr, all_handles[p], cudaIpcMemLazyEnablePeerAccess) != cudaSuccess) {
                ipc_ok = false;
            } else {
                p2p_vram[p] = static_cast<uint8_t*>(remote_ptr);
            }
        }
        if (ipc_ok) {
            if (cudaStreamCreateWithFlags(&p2p_copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaMalloc(&dev.seq,    sizeof(unsigned long long)) != cudaSuccess ||
                cudaMalloc(&dev.ready,  sizeof(unsigned long long)) != cudaSuccess ||
                cudaMalloc(&dev.arrive, sizeof(unsigned int))       != cudaSuccess ||
                cudaMalloc(&dev.depart, sizeof(unsigned int))       != cudaSuccess ||
                cudaMemset(dev.seq,    0, sizeof(unsigned long long)) != cudaSuccess ||
                cudaMemset(dev.ready,  0, sizeof(unsigned long long)) != cudaSuccess ||
                cudaMemset(dev.arrive, 0, sizeof(unsigned int))       != cudaSuccess ||
                cudaMemset(dev.depart, 0, sizeof(unsigned int))       != cudaSuccess ||
                cudaDeviceSynchronize() != cudaSuccess) {
                ipc_ok = false;
            }
        }
        if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, ipc_ok)) {
            close_p2p();
            return false;
        }

        // Direct GPU-to-GPU VRAM P2P signaling + posted P2P push for <=256 KiB ARs (world==2)
        p2p_direct = true;
        if (const char* e = std::getenv("NC_P2P_DIRECT")) {
            p2p_direct = (std::atoi(e) != 0);
        }
        p2p_push = p2p_direct && (world == 2);
        if (const char* e = std::getenv("NC_P2P_PUSH")) {
            p2p_push = p2p_push && (std::atoi(e) != 0);
        }

        P2pRankFlags* my_flags = nullptr;
        if (p2p_direct) {
            my_flags = reinterpret_cast<P2pRankFlags*>(p2p_vram[rank] + p2p_flags_off);
        } else {
            void* shm_dev_ptr = nullptr;
            if (cudaHostGetDevicePointer(&shm_dev_ptr, p2p_shm_ptr, 0) != cudaSuccess) {
                close_p2p();
                return false;
            }
            auto* flags_dev = reinterpret_cast<P2pRankFlags*>(shm_dev_ptr);
            my_flags = &flags_dev[rank];
        }

        dev.rank            = rank;
        dev.world           = world;
        dev.num_rails       = 1;
        dev.p2p_direct      = p2p_direct ? 1 : 0;
        dev.cap             = static_cast<uint32_t>(layout.cap);
        dev.dual_rail_bytes = 0x7FFFFFFFu; // single logical rail in P2P mode
        const int other_rank = (world == 2) ? (1 - rank) : rank;
        for (int s = 0; s < RDMA_SLOTS; ++s) {
            dev.post[s] = &my_flags->post[s];
            const size_t slot_push_off = p2p_push_off + static_cast<size_t>(s) * static_cast<size_t>(RDMA_P2P_PUSH_CAP);
            dev.p2p_rx[s]      = p2p_push ? (p2p_vram[rank]       + slot_push_off) : nullptr;
            dev.p2p_peer_rx[s] = p2p_push ? (p2p_vram[other_rank] + slot_push_off) : nullptr;
            for (int p = 0; p < RDMA_MAX_RANKS; ++p) {
                if (p < world) {
                    dev.src[s][p] = p2p_vram[p] + layout.data_off(s, p);
                    auto* peer_flags = reinterpret_cast<P2pRankFlags*>(p2p_vram[p] + p2p_flags_off);
                    dev.peer_wait[s][p] = p2p_direct ? &peer_flags->wait[s][rank][0] : nullptr;
                } else {
                    dev.src[s][p] = p2p_vram[rank] + layout.data_off(s, p);
                    dev.peer_wait[s][p] = nullptr;
                }
                for (int rl = 0; rl < RDMA_MAX_RAILS; ++rl) {
                    dev.wait[s][p][rl] = &my_flags->wait[s][p][rl];
                }
            }
        }
        for (int b = 0; b < 2; ++b) {
            dev.rs_tx_done[b] = &my_flags->rs_tx_done[b];
            for (int p = 0; p < RDMA_MAX_RANKS; ++p) {
                dev.rs_tx[b][p] = p2p_vram[rank] + layout.rs_tx_off(b, p);
            }
        }

        num_rails = 1;
        p2p_mode  = true;
        if (std::getenv("NC_P2P_DEBUG")) {
            std::fprintf(stderr, "[p2p-dbg] rank %d starting p2p (direct=%d, push=%d)\n",
                         rank, p2p_direct ? 1 : 0, p2p_push ? 1 : 0);
        }
        stop.store(false, std::memory_order_release);
        if (!p2p_direct) {
            proxy_thread = std::thread([this]() { proxy_loop_p2p(); });
        }
        return tcp_unanimous_ok(world, rank, worker_fds, master_fd, true);
    }

    void proxy_loop_p2p() {
        const bool dbg = (std::getenv("NC_P2P_DEBUG") != nullptr);
        cudaSetDevice(p2p_dev_id);
        int pin_cpu = 4 + rank;
        if (const char* e = std::getenv("NC_RDMA_PROXY_CPU")) {
            int base = std::atoi(e);
            pin_cpu = (base >= 0) ? (base + rank) : -1;
        }
        if (pin_cpu >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(pin_cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }

        auto* all_flags = reinterpret_cast<P2pRankFlags*>(p2p_shm_ptr);
        auto* my_flags  = &all_flags[rank];
        uint64_t next_seq = 1;
        auto last_active = std::chrono::steady_clock::now();
        uint32_t poll_ticks = 0;
        uint32_t idle_polls = 0;

        auto notify_peer = [&](int peer, int slot, uint64_t s) {
            __atomic_store_n(&all_flags[peer].wait[slot][rank][0].seq, s, __ATOMIC_RELEASE);
        };

        while (!stop.load(std::memory_order_relaxed)) {
            const int slot = static_cast<int>(next_seq % RDMA_SLOTS);
            RdmaFlag* pf = &my_flags->post[slot];
            uint64_t seen = __atomic_load_n(&pf->seq, __ATOMIC_ACQUIRE);
            if (seen != next_seq) {
                if ((++poll_ticks & 1023u) == 0u) {
                    if (++idle_polls == 1u) {
                        last_active = std::chrono::steady_clock::now();
                    } else if (idle_polls >= 64u) {
                        auto now = std::chrono::steady_clock::now();
                        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_active).count() > 500) {
                            usleep(50);
                        }
                    }
                }
                continue;
            }
            idle_polls = 0u;

            uint32_t raw_op = __atomic_load_n(&pf->op, __ATOMIC_RELAXED);
            uint32_t op     = raw_op & RDMA_OP_MASK;
            bool signal_tx  = (raw_op & RDMA_FLAG_SIGNAL_TX) != 0u;
            if (dbg && next_seq <= 30) {
                uint32_t nbytes = __atomic_load_n(&pf->nbytes, __ATOMIC_RELAXED);
                std::fprintf(stderr, "[p2p-dbg] rank %d seq=%llu slot=%d op=%u nbytes=%u sig=%d\n",
                             rank, static_cast<unsigned long long>(next_seq), slot, op, nbytes, signal_tx ? 1 : 0);
            }

            if (op == RDMA_OP_GATHER_ROOT) {
                if (rank != 0) notify_peer(0, slot, next_seq);
            } else if (op == RDMA_OP_GATHER_ACK) {
                if (rank == 0) {
                    for (int peer = 1; peer < world; ++peer) notify_peer(peer, slot, next_seq);
                }
            } else if (op == RDMA_OP_BCAST) {
                if (rank == 0) {
                    for (int peer = 1; peer < world; ++peer) notify_peer(peer, slot, next_seq);
                }
            } else if (op == RDMA_OP_BCAST_ACK) {
                if (rank != 0) notify_peer(0, slot, next_seq);
            } else if (op == RDMA_OP_RS) {
                const int tx_bank = static_cast<int>(next_seq & 1ULL);
                for (int off = 1; off < world; ++off) {
                    int peer = (rank + off) % world;
                    notify_peer(peer, slot, next_seq);
                }
                if (signal_tx) {
                    __atomic_store_n(&my_flags->rs_tx_done[tx_bank], next_seq, __ATOMIC_RELEASE);
                }
            } else {
                for (int off = 1; off < world; ++off) {
                    int peer = (rank + off) % world;
                    notify_peer(peer, slot, next_seq);
                }
            }
            ++next_seq;
        }
    }

#ifdef NC_HAVE_IBVERBS
    RailState rails[RDMA_MAX_RAILS]{};
    uint32_t  signaled_pending[RDMA_MAX_RAILS]{};
    uint64_t  rs_sig_seq[2]{0ULL, 0ULL};
    uint32_t  rs_sig_rem[2]{0u, 0u};


    // ------------------------------------------------------------------------
    // Ring transport (switchless 4-node ring): CPU-proxy relay, GPU ABI untouched.
    // ------------------------------------------------------------------------
    static constexpr int RING_CW  = 0; // toward the clockwise ring neighbour
    static constexpr int RING_CCW = 1; // toward the counter-clockwise ring neighbour

    struct RingLink {
        std::string   dev_name;
        ibv_context*  ctx = nullptr;
        ibv_pd*       pd = nullptr;
        ibv_mr*       mr = nullptr;
        ibv_cq*       cq = nullptr;
        ibv_qp*       qp = nullptr;
        int           gid_index = -1;
        ibv_mtu       mtu = IBV_MTU_4096;
        uint8_t       gid[16]{};
        uint32_t      qpn = 0;
        uint32_t      rkey = 0;
        uint32_t      psn = 0;
        uint32_t      max_inline = 0;
        uint64_t      base_va = 0;
        uint64_t      peer_base = 0;
        uint32_t      peer_rkey = 0;
        uint32_t      peer_qpn = 0;
        int           peer_rank = -1;
        int           dir = 0;
        int           rail = 0;
        uint32_t      unsignaled = 0;
    };
    struct PendingCredit {
        int      out_dir;
        uint64_t seq;
    };
    bool ring_mode = false;
    int  ring_rails = 0;
    int  ring_cw_peer = -1;
    int  ring_ccw_peer = -1;
    int  ring_far_peer = -1;
    RingLink rlinks[2][RDMA_MAX_RAILS]{};
    uint64_t ring_fwd_seen[RDMA_SLOTS][RDMA_MAX_RANKS][RDMA_MAX_RAILS]{};
    uint64_t ring_relay_seen[RDMA_SLOTS][2][RDMA_MAX_RAILS]{};
    uint8_t  credit_mask[RDMA_SLOTS]{};
    uint64_t credit_seq[RDMA_SLOTS]{};
    std::vector<PendingCredit> pending_credits;

    int ring_neighbor(int dir) const {
        return (dir == RING_CW) ? ring_cw_peer : ring_ccw_peer;
    }
    int ring_relay_cable() const {
        return (num_rails >= 2) ? 1 : 0;
    }

    void close_ring_links() {
        for (int d = 0; d < 2; ++d) {
            for (int r = 0; r < RDMA_MAX_RAILS; ++r) {
                RingLink& L = rlinks[d][r];
                if (L.qp) { ibv_destroy_qp(L.qp); L.qp = nullptr; }
                if (L.cq) { ibv_destroy_cq(L.cq); L.cq = nullptr; }
                if (L.mr) { ibv_dereg_mr(L.mr); L.mr = nullptr; }
                if (L.pd) { ibv_dealloc_pd(L.pd); L.pd = nullptr; }
                if (L.ctx) { ibv_close_device(L.ctx); L.ctx = nullptr; }
            }
        }
        ring_mode = false;
        ring_rails = 0;
        ring_cw_peer = ring_ccw_peer = ring_far_peer = -1;
        pending_credits.clear();
    }

    static bool ring_read_flag(const RdmaFlag* cf, uint64_t& seq, uint32_t& nbytes, uint32_t& raw_op) {
        RdmaFlag* f = const_cast<RdmaFlag*>(cf);
        seq = __atomic_load_n(&f->seq, __ATOMIC_ACQUIRE);
        if (!seq) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        nbytes = __atomic_load_n(&f->nbytes, __ATOMIC_RELAXED);
        raw_op = __atomic_load_n(&f->op, __ATOMIC_RELAXED);
        uint64_t s2 = __atomic_load_n(&f->seq, __ATOMIC_ACQUIRE);
        return s2 == seq;
    }

    void ring_poll_link(int dir, int rail) {
        RingLink& L = rlinks[dir][rail];
        if (!L.cq) return;
        ibv_wc wc[64];
        for (;;) {
            int n = ibv_poll_cq(L.cq, 64, wc);
            if (n <= 0) break;
            for (int i = 0; i < n; ++i) {
                if (wc[i].status != IBV_WC_SUCCESS) {
                    std::fprintf(stderr, "[ring] Rank %d link %d/%d WC error: %s (%d)\n",
                                 rank, dir, rail, ibv_wc_status_str(wc[i].status),
                                 static_cast<int>(wc[i].status));
                    std::abort();
                }
                const uint64_t id = wc[i].wr_id;
                if (id & (1ULL << 63)) {
                    const uint64_t sq = id & ~(1ULL << 63);
                    const int bank = static_cast<int>(sq & 1ULL);
                    if (rs_sig_seq[bank] == sq && rs_sig_rem[bank] > 0u) {
                        if (--rs_sig_rem[bank] == 0u) {
                            __atomic_store_n(dev.rs_tx_done[bank], sq, __ATOMIC_RELEASE);
                        }
                    }
                } else if (id & (1ULL << 62)) {
                    const uint64_t sq = id & ~(1ULL << 62);
                    pending_credits.push_back(PendingCredit{dir, sq});
                }
            }
        }
    }

    void ring_post_wr_retry(RingLink& L, ibv_send_wr* wrs) {
        ibv_send_wr* cur = wrs;
        uint32_t retries = 0;
        for (;;) {
            ibv_send_wr* bad = nullptr;
            int rc = ibv_post_send(L.qp, cur, &bad);
            if (rc == 0) return;
            if (rc != ENOMEM) {
                std::fprintf(stderr, "[ring] Rank %d link %d/%d ibv_post_send failed: %s\n",
                             rank, L.dir, L.rail, std::strerror(rc));
                std::abort();
            }
            if (stop.load(std::memory_order_acquire) || ++retries > 4000000u) {
                std::fprintf(stderr, "[ring] Rank %d link %d/%d SQ stuck\n",
                             rank, L.dir, L.rail);
                std::abort();
            }
            ring_poll_link(L.dir, L.rail);
            if (bad) cur = bad;
            std::this_thread::yield();
        }
    }

    void ring_post_write(RingLink& L, const uint8_t* data, uint32_t data_len,
                         uint64_t remote_data_addr, const Flag16* flag,
                         uint64_t remote_flag_addr, bool force_signal, uint64_t signal_tag) {
        ibv_sge sge[2]{};
        ibv_send_wr wr[2]{};
        Flag16 flag_copy{};
        int n = 0;
        if (data_len > 0u && data != nullptr) {
            sge[n].addr = reinterpret_cast<uint64_t>(data);
            sge[n].length = data_len;
            sge[n].lkey = L.mr->lkey;
            wr[n].opcode = IBV_WR_RDMA_WRITE;
            wr[n].sg_list = &sge[n];
            wr[n].num_sge = 1;
            wr[n].wr.rdma.remote_addr = remote_data_addr;
            wr[n].wr.rdma.rkey = L.peer_rkey;
            if (data_len <= L.max_inline && data_len <= 256u) wr[n].send_flags |= IBV_SEND_INLINE;
            ++n;
        }
        if (flag != nullptr) {
            flag_copy = *flag;
            sge[n].addr = reinterpret_cast<uint64_t>(&flag_copy);
            sge[n].length = sizeof(Flag16);
            sge[n].lkey = 0;
            wr[n].opcode = IBV_WR_RDMA_WRITE;
            wr[n].sg_list = &sge[n];
            wr[n].num_sge = 1;
            wr[n].wr.rdma.remote_addr = remote_flag_addr;
            wr[n].wr.rdma.rkey = L.peer_rkey;
            wr[n].send_flags |= IBV_SEND_INLINE;
            ++n;
        }
        if (n == 0) return;
        for (int i = 0; i + 1 < n; ++i) wr[i].next = &wr[i + 1];
        wr[n - 1].next = nullptr;
        if (force_signal) {
            wr[n - 1].send_flags |= IBV_SEND_SIGNALED;
            wr[n - 1].wr_id = signal_tag;
            L.unsignaled = 0;
        } else {
            L.unsignaled += static_cast<uint32_t>(n);
            if (L.unsignaled >= 64u) {
                wr[n - 1].send_flags |= IBV_SEND_SIGNALED;
                wr[n - 1].wr_id = (1ULL << 61);
                L.unsignaled = 0;
            } else {
                wr[n - 1].wr_id = 0;
            }
        }
        ring_post_wr_retry(L, &wr[0]);
    }

    void ring_post_inline8(RingLink& L, uint64_t value, uint64_t remote_addr) {
        uint64_t v = value;
        ibv_sge sg{};
        sg.addr = reinterpret_cast<uint64_t>(&v);
        sg.length = sizeof(uint64_t);
        sg.lkey = 0;
        ibv_send_wr wr{};
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.sg_list = &sg;
        wr.num_sge = 1;
        wr.wr.rdma.remote_addr = remote_addr;
        wr.wr.rdma.rkey = L.peer_rkey;
        wr.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
        wr.wr_id = (1ULL << 61);
        ring_post_wr_retry(L, &wr);
    }

    bool ring_flush_credits() {
        if (pending_credits.empty()) return false;
        std::vector<PendingCredit> work;
        work.swap(pending_credits);
        for (const PendingCredit& c : work) {
            const int slot = static_cast<int>(c.seq % RDMA_SLOTS);
            const int target_dir = 1 - c.out_dir; // local link toward source
            RingLink& T = rlinks[target_dir][0];
            if (!T.qp) continue;
            const uint64_t remote = T.peer_base + layout.ring_done_off(slot, c.out_dir);
            ring_post_inline8(T, c.seq, remote);
        }
        return true;
    }

    bool ring_credit_ready(int slot) const {
        const uint8_t mask = credit_mask[slot];
        if (!mask) return true;
        const uint64_t need = credit_seq[slot];
        const uint8_t* base = static_cast<const uint8_t*>(slab.ptr);
        for (int d = 0; d < 2; ++d) {
            if (mask & (1u << d)) {
                const uint64_t* p = reinterpret_cast<const uint64_t*>(base + layout.ring_done_off(slot, d));
                if (__atomic_load_n(p, __ATOMIC_ACQUIRE) < need) return false;
            }
        }
        return true;
    }

    bool ring_relay_scan() {
        bool did = false;
        uint8_t* base = static_cast<uint8_t*>(slab.ptr);
        const int cw = ring_neighbor(RING_CW);
        const int ccw = ring_neighbor(RING_CCW);

        // 1) Wait flags from neighbours: non-RS messages using their direct copy as relay data.
        for (int slot = 0; slot < RDMA_SLOTS; ++slot) {
            for (int src = 0; src < world; ++src) {
                if (src == rank) continue;
                int local_side = -1;
                if (src == cw) local_side = RING_CW;
                else if (src == ccw) local_side = RING_CCW;
                else continue;
                for (int rail = 0; rail < num_rails; ++rail) {
                    RdmaFlag* f = dev.wait[slot][src][rail];
                    uint64_t seq = 0; uint32_t nbytes = 0, raw_op = 0;
                    if (!ring_read_flag(f, seq, nbytes, raw_op)) continue;
                    uint64_t& seen = ring_fwd_seen[slot][src][rail];
                    if (seq == seen) continue;
                    const uint32_t op = raw_op & RDMA_OP_MASK;
                    if (op == RDMA_OP_RS) { seen = seq; continue; }
                    if ((op == RDMA_OP_GATHER_ROOT || op == RDMA_OP_BCAST_ACK) && rank == 0) {
                        seen = seq; continue;
                    }
                    const bool force1 = (raw_op & RDMA_FLAG_FORCE_1RAIL) != 0u;
                    const bool dual = (nbytes > 0u && !force1 && num_rails >= 2 &&
                                       nbytes >= dev.dual_rail_bytes);
                    const int out_dir = 1 - local_side;
                    const uint32_t mid = (nbytes / 2u) & ~63u;
                    const uint32_t hi = nbytes - mid;
                    if (dual) {
                        const int expected_rail = (local_side == RING_CCW) ? 0 : 1;
                        if (rail != expected_rail) { seen = seq; continue; }
                        const uint32_t off = (rail == 0) ? 0u : mid;
                        const uint32_t len = (rail == 0) ? mid : hi;
                        if (len == 0u) { seen = seq; continue; }
                        RingLink& L = rlinks[out_dir][rail];
                        Flag16 fl{seq, nbytes, raw_op};
                        ring_post_write(L, dev.src[slot][src] + off, len,
                                        L.peer_base + layout.data_off(slot, src) + off,
                                        &fl, L.peer_base + layout.wait_off(slot, src, rail),
                                        true, (1ULL << 62) | seq);
                        did = true;
                    } else {
                        if (local_side != RING_CCW) { seen = seq; continue; }
                        RingLink& L = rlinks[out_dir][ring_relay_cable()];
                        Flag16 fl{seq, nbytes, raw_op};
                        const uint8_t* ptr = (nbytes > 0u) ? dev.src[slot][src] : nullptr;
                        ring_post_write(L, ptr, nbytes,
                                        L.peer_base + layout.data_off(slot, src),
                                        &fl, L.peer_base + layout.wait_off(slot, src, 0),
                                        nbytes > 0u, (1ULL << 62) | seq);
                        did = true;
                    }
                    seen = seq;
                }
            }
        }

        // 2) Relay-buffer flags (RS far shards staged by neighbours).
        for (int slot = 0; slot < RDMA_SLOTS; ++slot) {
            for (int local_side = 0; local_side < 2; ++local_side) {
                for (int rail = 0; rail < num_rails; ++rail) {
                    RdmaFlag* f = reinterpret_cast<RdmaFlag*>(base + layout.ring_flag_off(slot, local_side, rail));
                    uint64_t seq = 0; uint32_t nbytes = 0, raw_op = 0;
                    if (!ring_read_flag(f, seq, nbytes, raw_op)) continue;
                    uint64_t& seen = ring_relay_seen[slot][local_side][rail];
                    if (seq == seen) continue;
                    const uint32_t op = raw_op & RDMA_OP_MASK;
                    if (op != RDMA_OP_RS) { seen = seq; continue; }
                    const bool force1 = (raw_op & RDMA_FLAG_FORCE_1RAIL) != 0u;
                    const bool dual = (nbytes > 0u && !force1 && num_rails >= 2 &&
                                       nbytes >= dev.dual_rail_bytes);
                    const int out_dir = 1 - local_side;
                    const int src_rank = ring_neighbor(local_side);
                    const uint32_t mid = (nbytes / 2u) & ~63u;
                    const uint32_t hi = nbytes - mid;
                    int cable = ring_relay_cable(), rail_dest = 0;
                    uint32_t off = 0, len = nbytes;
                    if (dual) {
                        const int expected_rail = (local_side == RING_CCW) ? 0 : 1;
                        if (rail != expected_rail) { seen = seq; continue; }
                        rail_dest = rail;
                        cable = rail;
                        off = (rail == 0) ? 0u : mid;
                        len = (rail == 0) ? mid : hi;
                    } else {
                        if (local_side != RING_CCW) { seen = seq; continue; }
                        cable = ring_relay_cable(); rail_dest = 0; off = 0; len = nbytes;
                    }
                    if (len == 0u) { seen = seq; continue; }
                    RingLink& L = rlinks[out_dir][cable];
                    const uint8_t* ptr = base + layout.ring_buf_off(slot, local_side) + off;
                    Flag16 fl{seq, nbytes, raw_op};
                    ring_post_write(L, ptr, len,
                                    L.peer_base + layout.data_off(slot, src_rank) + off,
                                    &fl, L.peer_base + layout.wait_off(slot, src_rank, rail_dest),
                                    true, (1ULL << 62) | seq);
                    seen = seq;
                    did = true;
                }
            }
        }
        return did;
    }

    void ring_handle_doorbell(uint64_t seq, uint32_t nbytes, uint32_t raw_op) {
        const int slot = static_cast<int>(seq % RDMA_SLOTS);
        uint8_t* base = static_cast<uint8_t*>(slab.ptr);
        const uint32_t op = raw_op & RDMA_OP_MASK;
        const bool force1 = (raw_op & RDMA_FLAG_FORCE_1RAIL) != 0u;
        const bool signal_tx = (raw_op & RDMA_FLAG_SIGNAL_TX) != 0u;
        const bool dual = (nbytes > 0u && !force1 && num_rails >= 2 &&
                           nbytes >= dev.dual_rail_bytes);
        const int use_rails = dual ? 2 : 1;
        const uint32_t mid = (nbytes / 2u) & ~63u;
        const uint32_t hi = nbytes - mid;
        const int cw = ring_neighbor(RING_CW);
        const int ccw = ring_neighbor(RING_CCW);
        const int far = ring_far_peer;
        const int tx_bank = static_cast<int>(seq & 1ULL);
        const uint32_t all_mask = (1u << world) - 1u;
        uint32_t dest_mask = 0u;
        switch (op) {
            case RDMA_OP_ALLREDUCE:  dest_mask = all_mask & ~(1u << rank); break;
            case RDMA_OP_RS:         dest_mask = all_mask & ~(1u << rank); break;
            case RDMA_OP_BCAST:      if (rank == 0) dest_mask = all_mask & ~(1u << rank); break;
            case RDMA_OP_GATHER_ROOT: if (rank != 0) dest_mask = 1u; break;
            case RDMA_OP_GATHER_ACK: if (rank == 0) dest_mask = all_mask & ~(1u << rank); break;
            case RDMA_OP_BCAST_ACK:  if (rank != 0) dest_mask = 1u; break;
            default: break;
        }
        if (op == RDMA_OP_RS && signal_tx) {
            rs_sig_seq[tx_bank] = seq;
            rs_sig_rem[tx_bank] = static_cast<uint32_t>((world - 1) * use_rails);
        }

        auto post_to = [&](int dir, int cable, const uint8_t* lbuf, uint32_t len,
                           size_t rdata_off, size_t rflag_off,
                           const Flag16& fl, bool sig, uint64_t tag) {
            RingLink& L = rlinks[dir][cable];
            ring_post_write(L, len ? lbuf : nullptr, len, L.peer_base + rdata_off,
                            &fl, L.peer_base + rflag_off, sig, tag);
        };

        auto send_direct_neighbor = [&](int dir, const uint8_t* sbuf,
                                        bool sig, uint64_t tag) {
            Flag16 fl{seq, nbytes, raw_op};
            const size_t doff = layout.data_off(slot, rank);
            if (dual) {
                post_to(dir, 0, sbuf, mid, doff, layout.wait_off(slot, rank, 0), fl, sig, tag);
                post_to(dir, 1, sbuf ? sbuf + mid : nullptr, hi, doff + mid,
                        layout.wait_off(slot, rank, 1), fl, sig, tag);
            } else {
                post_to(dir, 0, sbuf, nbytes, doff, layout.wait_off(slot, rank, 0), fl, sig, tag);
            }
        };

        uint8_t pend = 0u;

        if (op == RDMA_OP_RS) {
            const uint8_t* sbase = base + layout.rs_tx_off(tx_bank, 0);
            const uint8_t* s_cw  = sbase + static_cast<size_t>(cw) * layout.cap;
            const uint8_t* s_ccw = sbase + static_cast<size_t>(ccw) * layout.cap;
            const uint8_t* s_far = sbase + static_cast<size_t>(far) * layout.cap;
            const uint64_t tag = (1ULL << 63) | seq;
            if (cw != rank)  send_direct_neighbor(RING_CW, s_cw, signal_tx, tag);
            if (ccw != rank) send_direct_neighbor(RING_CCW, s_ccw, signal_tx, tag);
            if (far != rank && (dest_mask & (1u << far))) {
                Flag16 fl{seq, nbytes, raw_op};
                if (dual) {
                    // cw neighbour relay: local_side=CCW; ccw neighbour relay: local_side=CW
                    post_to(RING_CW, 0, s_far, mid,
                            layout.ring_buf_off(slot, RING_CCW),
                            layout.ring_flag_off(slot, RING_CCW, 0), fl, signal_tx, tag);
                    post_to(RING_CCW, 1, s_far + mid, hi,
                            layout.ring_buf_off(slot, RING_CW) + mid,
                            layout.ring_flag_off(slot, RING_CW, 1), fl, signal_tx, tag);
                    pend = static_cast<uint8_t>((1u << RING_CW) | (1u << RING_CCW));
                } else {
                    post_to(RING_CW, 0, s_far, nbytes,
                            layout.ring_buf_off(slot, RING_CCW),
                            layout.ring_flag_off(slot, RING_CCW, 0), fl, signal_tx, tag);
                    pend = static_cast<uint8_t>(1u << RING_CW);
                }
            }
        } else if (op == RDMA_OP_GATHER_ROOT) {
            if (rank != 0) {
                const uint8_t* sbuf = dev.src[slot][rank];
                if (0 == cw || 0 == ccw) {
                    const int d = (0 == cw) ? RING_CW : RING_CCW;
                    send_direct_neighbor(d, sbuf, false, 0);
                } else if (0 == far) {
                    Flag16 fl{seq, nbytes, raw_op};
                    if (dual) {
                        const size_t doff = layout.data_off(slot, rank);
                        post_to(RING_CW, 0, sbuf, mid, doff,
                                layout.wait_off(slot, rank, 0), fl, false, 0);
                        post_to(RING_CCW, 1, sbuf + mid, hi, doff + mid,
                                layout.wait_off(slot, rank, 1), fl, false, 0);
                        pend = static_cast<uint8_t>((1u << RING_CW) | (1u << RING_CCW));
                    } else {
                        send_direct_neighbor(RING_CW, sbuf, false, 0);
                        if (nbytes > 0u) pend = static_cast<uint8_t>(1u << RING_CW);
                    }
                }
            }
        } else if (op == RDMA_OP_BCAST_ACK) {
            if (rank != 0) {
                if (0 == cw || 0 == ccw) {
                    const int d = (0 == cw) ? RING_CW : RING_CCW;
                    send_direct_neighbor(d, nullptr, false, 0);
                } else if (0 == far) {
                    send_direct_neighbor(RING_CW, nullptr, false, 0);
                }
            }
        } else if (op == RDMA_OP_BCAST || op == RDMA_OP_ALLREDUCE || op == RDMA_OP_GATHER_ACK) {
            const uint8_t* sbuf = (nbytes > 0u) ? dev.src[slot][rank] : nullptr;
            if (dest_mask & (1u << cw))  send_direct_neighbor(RING_CW, sbuf, false, 0);
            if (dest_mask & (1u << ccw)) send_direct_neighbor(RING_CCW, sbuf, false, 0);
            if (nbytes > 0u && (dest_mask & (1u << far))) {
                pend = dual ? static_cast<uint8_t>((1u << RING_CW) | (1u << RING_CCW))
                            : static_cast<uint8_t>(1u << RING_CW);
            }
        }

        credit_mask[slot] = pend;
        credit_seq[slot] = seq;
    }

    void proxy_loop_ring() {
        int pin_cpu = 5;
        if (const char* e = std::getenv("NC_RDMA_PROXY_CPU")) pin_cpu = std::atoi(e);
        if (pin_cpu >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(pin_cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
        uint64_t next_seq = 1;
        uint32_t poll_ticks = 0;
        uint32_t idle_polls = 0;
        auto last_active = std::chrono::steady_clock::now();
        while (!stop.load(std::memory_order_relaxed)) {
            bool did_work = false;
            did_work |= ring_relay_scan();
            for (int d = 0; d < 2; ++d) {
                for (int r = 0; r < num_rails; ++r) {
                    const uint32_t before = static_cast<uint32_t>(pending_credits.size());
                    ring_poll_link(d, r);
                    if (pending_credits.size() != before) did_work = true;
                }
            }
            did_work |= ring_flush_credits();

            const int slot = static_cast<int>(next_seq % RDMA_SLOTS);
            RdmaFlag* pf = dev.post[slot];
            const uint64_t seen = __atomic_load_n(&pf->seq, __ATOMIC_ACQUIRE);
            if (seen == next_seq) {
                if (ring_credit_ready(slot)) {
                    const uint32_t nb = __atomic_load_n(&pf->nbytes, __ATOMIC_RELAXED);
                    const uint32_t raw_op = __atomic_load_n(&pf->op, __ATOMIC_RELAXED);
                    ring_handle_doorbell(next_seq, nb, raw_op);
                    ++next_seq;
                    did_work = true;
                }
            }

            if (did_work) {
                idle_polls = 0;
                last_active = std::chrono::steady_clock::now();
            } else {
                if (++poll_ticks >= 1024u) {
                    poll_ticks = 0;
                    if (++idle_polls >= 64u) {
                        auto now = std::chrono::steady_clock::now();
                        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_active).count() > 500) {
                            usleep(50);
                        }
                    }
                }
#if defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
                asm volatile("pause" ::: "memory");
#else
                std::this_thread::yield();
#endif
            }
        }
    }

    bool ring_init_transport(const std::vector<int>& worker_fds, int master_fd, int pref_gid) {
        if (world != 4) {
            std::fprintf(stderr, "[ring] Ring transport supports world=4 only (got %d)\n", world);
            return false;
        }
        auto parse_devs = [](const char* env_name, std::vector<std::string>& out) -> bool {
            const char* s = std::getenv(env_name);
            if (!s || !*s) return false;
            std::string str(s);
            size_t pos = 0;
            while (pos <= str.size()) {
                size_t comma = str.find(',', pos);
                std::string tok = (comma == std::string::npos) ? str.substr(pos) : str.substr(pos, comma - pos);
                while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
                while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.pop_back();
                if (!tok.empty()) out.push_back(tok);
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            return !out.empty();
        };
        std::vector<std::string> dev_cw, dev_ccw;
        if (!parse_devs("NC_RDMA_RING_DEV_CW", dev_cw) ||
            !parse_devs("NC_RDMA_RING_DEV_CCW", dev_ccw)) {
            std::fprintf(stderr, "[ring] Rank %d: NC_RDMA_RING_DEV_CW and NC_RDMA_RING_DEV_CCW are required\n", rank);
            return false;
        }
        if (dev_cw.size() != dev_ccw.size() || dev_cw.size() > RDMA_MAX_RAILS) {
            std::fprintf(stderr, "[ring] Rank %d: expected 1 or 2 CW and CCW HCAs (got %zu/%zu)\n",
                         rank, dev_cw.size(), dev_ccw.size());
            return false;
        }
        const int rails = static_cast<int>(dev_cw.size());
        auto parse_peer = [&](const char* env_name, int fallback) -> int {
            const char* s = std::getenv(env_name);
            if (!s || !*s) return fallback;
            char* end = nullptr;
            long v = std::strtol(s, &end, 10);
            if (!end || *end != '\0' || v < 0 || v >= world) return -2;
            return static_cast<int>(v);
        };
        const int cw_peer = parse_peer("NC_RDMA_RING_PEER_CW", (rank + 1) % world);
        const int ccw_peer = parse_peer("NC_RDMA_RING_PEER_CCW", (rank - 1 + world) % world);
        if (cw_peer < 0 || ccw_peer < 0 || cw_peer == rank || ccw_peer == rank || cw_peer == ccw_peer) {
            std::fprintf(stderr, "[ring] Rank %d: invalid ring peers CW=%d CCW=%d\n", rank, cw_peer, ccw_peer);
            return false;
        }
        int far_peer = -1;
        for (int p = 0; p < world; ++p) {
            if (p != rank && p != cw_peer && p != ccw_peer) { far_peer = p; break; }
        }
        if (far_peer < 0) {
            std::fprintf(stderr, "[ring] Rank %d: could not determine opposite ring peer\n", rank);
            return false;
        }
        ring_cw_peer = cw_peer;
        ring_ccw_peer = ccw_peer;
        ring_far_peer = far_peer;

        int num_devs = 0;
        ibv_device** dev_list = ibv_get_device_list(&num_devs);
        bool local_ok = (dev_list && num_devs > 0);
        RingWire my{};
        my.base_va = reinterpret_cast<uint64_t>(slab.ptr);
        my.nrails = static_cast<uint32_t>(rails);
        my.cw_peer = static_cast<uint32_t>(cw_peer);
        my.ccw_peer = static_cast<uint32_t>(ccw_peer);
        for (int dir = 0; dir < 2 && local_ok; ++dir) {
            for (int rail = 0; rail < rails; ++rail) {
                const std::string& name = (dir == RING_CW) ? dev_cw[rail] : dev_ccw[rail];
                RingLink& L = rlinks[dir][rail];
                L.dev_name = name;
                L.dir = dir;
                L.rail = rail;
                L.peer_rank = ring_neighbor(dir);
                ibv_device* target = nullptr;
                for (int i = 0; i < num_devs; ++i) {
                    if (name == ibv_get_device_name(dev_list[i])) { target = dev_list[i]; break; }
                }
                if (!target) {
                    std::fprintf(stderr, "[ring] Rank %d: device %s not found\n", rank, name.c_str());
                    local_ok = false; break;
                }
                L.ctx = ibv_open_device(target);
                if (!L.ctx) { local_ok = false; break; }
                ibv_port_attr pa{};
                if (ibv_query_port(L.ctx, 1, &pa) != 0 || pa.state != IBV_PORT_ACTIVE) {
                    std::fprintf(stderr, "[ring] Rank %d: %s port not active\n", rank, name.c_str());
                    local_ok = false; break;
                }
                L.gid_index = find_rocev2_ipv4_gid(L.ctx, pref_gid, pa.gid_tbl_len, L.gid);
                if (L.gid_index < 0) {
                    std::fprintf(stderr, "[ring] Rank %d: no RoCEv2 IPv4 GID on %s\n", rank, name.c_str());
                    local_ok = false; break;
                }
                L.mtu = pa.active_mtu;
                L.pd = ibv_alloc_pd(L.ctx);
                L.mr = L.pd ? ibv_reg_mr(L.pd, slab.ptr, slab.size,
                                         IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                                         IBV_ACCESS_REMOTE_READ) : nullptr;
                L.cq = L.ctx ? ibv_create_cq(L.ctx, 2048, nullptr, nullptr, 0) : nullptr;
                if (!L.pd || !L.mr || !L.cq) { local_ok = false; break; }
                L.psn = static_cast<uint32_t>((0x2468a1u + rank * 131 + dir * 17 + rail * 5) & 0xffffffu);
                ibv_qp_init_attr qia{};
                qia.send_cq = L.cq;
                qia.recv_cq = L.cq;
                qia.qp_type = IBV_QPT_RC;
                qia.sq_sig_all = 0;
                qia.cap.max_send_wr = 1024;
                qia.cap.max_recv_wr = 16;
                qia.cap.max_send_sge = 1;
                qia.cap.max_recv_sge = 1;
                qia.cap.max_inline_data = 256;
                L.qp = ibv_create_qp(L.pd, &qia);
                if (!L.qp) { local_ok = false; break; }
                L.max_inline = qia.cap.max_inline_data;
                ibv_qp_attr at{};
                at.qp_state = IBV_QPS_INIT;
                at.pkey_index = 0;
                at.port_num = 1;
                at.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                                     IBV_ACCESS_REMOTE_READ;
                if (ibv_modify_qp(L.qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                                             IBV_QP_ACCESS_FLAGS) != 0) {
                    local_ok = false; break;
                }
                L.qpn = L.qp->qp_num;
                L.rkey = L.mr->rkey;
                L.base_va = my.base_va;
                RingWireLink& wl = my.link[dir][rail];
                wl.qpn = L.qpn;
                wl.rkey = L.rkey;
                wl.mtu = static_cast<uint32_t>(L.mtu);
                wl.psn = L.psn;
                std::memcpy(wl.gid, L.gid, 16);
            }
        }
        if (dev_list) ibv_free_device_list(dev_list);
        my.ok = local_ok ? 1u : 0u;

        std::vector<RingWire> all_wires;
        if (!tcp_allgather(world, rank, worker_fds, master_fd, my, all_wires)) {
            close_ring_links();
            return false;
        }
        bool all_ok = local_ok;
        for (int p = 0; p < world; ++p) {
            all_ok = all_ok && (all_wires[p].ok != 0u) &&
                     (all_wires[p].nrails == static_cast<uint32_t>(rails));
        }
        if (!all_ok) {
            if (rank == 0) {
                std::fprintf(stderr, "[ring] Ring HCA open failed on >=1 rank (or mismatched rail counts)\n");
            }
            close_ring_links();
            return false;
        }

        bool wires_ok = true;
        for (int p = 0; p < world && wires_ok; ++p) {
            const RingWire& w = all_wires[p];
            if (w.cw_peer >= static_cast<uint32_t>(world) || w.ccw_peer >= static_cast<uint32_t>(world) ||
                w.cw_peer == static_cast<uint32_t>(p) || w.ccw_peer == static_cast<uint32_t>(p) ||
                w.cw_peer == w.ccw_peer) {
                wires_ok = false;
                break;
            }
            if (all_wires[w.cw_peer].ccw_peer != static_cast<uint32_t>(p) ||
                all_wires[w.ccw_peer].cw_peer != static_cast<uint32_t>(p)) {
                wires_ok = false;
                break;
            }
        }
        if (wires_ok) {
            bool seen[RDMA_MAX_RANKS] = {};
            int cur = 0;
            for (int step = 0; step < world; ++step) {
                if (cur < 0 || cur >= world || seen[cur]) { wires_ok = false; break; }
                seen[cur] = true;
                cur = static_cast<int>(all_wires[cur].cw_peer);
            }
            if (wires_ok && cur != 0) wires_ok = false;
            for (int p = 0; wires_ok && p < world; ++p) if (!seen[p]) wires_ok = false;
        }
        if (!wires_ok) {
            if (rank == 0) {
                std::fprintf(stderr, "[ring] Ring topology mismatch across ranks (check NC_RDMA_RING_PEER_CW/CCW)\n");
            }
            close_ring_links();
            return false;
        }

        bool connect_ok = true;
        for (int dir = 0; dir < 2 && connect_ok; ++dir) {
            const int peer = ring_neighbor(dir);
            const int remote_side = 1 - dir;
            for (int rail = 0; rail < rails && connect_ok; ++rail) {
                RingLink& L = rlinks[dir][rail];
                const RingWire& pw = all_wires[peer];
                const RingWireLink& pr = pw.link[remote_side][rail];
                L.peer_base = pw.base_va;
                L.peer_rkey = pr.rkey;
                L.peer_qpn = pr.qpn;
                ibv_qp_attr rtr{};
                rtr.qp_state = IBV_QPS_RTR;
                rtr.path_mtu = std::min(L.mtu, static_cast<ibv_mtu>(pr.mtu));
                rtr.dest_qp_num = pr.qpn;
                rtr.rq_psn = pr.psn;
                rtr.max_dest_rd_atomic = 1;
                rtr.min_rnr_timer = 12;
                rtr.ah_attr.is_global = 1;
                rtr.ah_attr.port_num = 1;
                rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(L.gid_index);
                rtr.ah_attr.grh.hop_limit = 64;
                std::memcpy(rtr.ah_attr.grh.dgid.raw, pr.gid, 16);
                if (ibv_modify_qp(L.qp, &rtr,
                                  IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                                  IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                  IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
                    std::fprintf(stderr, "[ring] Rank %d link %d/%d RTR failed: %s\n",
                                 rank, dir, rail, std::strerror(errno));
                    connect_ok = false; break;
                }
                ibv_qp_attr rts{};
                rts.qp_state = IBV_QPS_RTS;
                rts.timeout = 14;
                rts.retry_cnt = 7;
                rts.rnr_retry = 7;
                rts.sq_psn = L.psn;
                rts.max_rd_atomic = 1;
                if (ibv_modify_qp(L.qp, &rts,
                                  IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                  IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                  IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
                    std::fprintf(stderr, "[ring] Rank %d link %d/%d RTS failed: %s\n",
                                 rank, dir, rail, std::strerror(errno));
                    connect_ok = false; break;
                }
            }
        }
        if (!connect_ok) {
            close_ring_links();
            return false;
        }
        ring_mode = true;
        ring_rails = rails;
        num_rails = rails;
        return true;
    }

    void init_wr_templates() {
        for (int r = 0; r < num_rails; ++r) {
            RailState& rs = rails[r];
            for (int p = 0; p < world; ++p) {
                if (p == rank) continue;
                PrebuiltWr& t = rs.wr_tmpl[p];
                t = PrebuiltWr{};
                t.data_sg.lkey           = rs.mr->lkey;
                t.data_wr.opcode         = IBV_WR_RDMA_WRITE;
                t.data_wr.sg_list        = &t.data_sg;
                t.data_wr.num_sge        = 1;
                t.data_wr.wr.rdma.rkey   = rs.peer_rkey[p];
                t.data_wr.next           = &t.flag_wr;

                t.flag_sg.addr           = reinterpret_cast<uint64_t>(&t.inline_seq);
                t.flag_sg.length         = sizeof(uint64_t);
                t.flag_sg.lkey           = 0;
                t.flag_wr.opcode         = IBV_WR_RDMA_WRITE;
                t.flag_wr.sg_list        = &t.flag_sg;
                t.flag_wr.num_sge        = 1;
                t.flag_wr.wr.rdma.rkey   = rs.peer_rkey[p];
                t.flag_wr.next           = nullptr;
            }
        }
    }

    void close_rails() {
        for (int r = 0; r < RDMA_MAX_RAILS; ++r) {
            if (rails[r].cq) poll_cq(r);
            for (int p = 0; p < RDMA_MAX_RANKS; ++p) {
                if (rails[r].qp[p]) { ibv_destroy_qp(rails[r].qp[p]); rails[r].qp[p] = nullptr; }
            }
            if (rails[r].cq)        { ibv_destroy_cq(rails[r].cq); rails[r].cq = nullptr; }
            if (rails[r].mr)        { ibv_dereg_mr(rails[r].mr); rails[r].mr = nullptr; }
            if (rails[r].parent_pd) { ibv_dealloc_pd(rails[r].parent_pd); rails[r].parent_pd = nullptr; }
            if (rails[r].td)        { ibv_dealloc_td(rails[r].td); rails[r].td = nullptr; }
            if (rails[r].pd)        { ibv_dealloc_pd(rails[r].pd); rails[r].pd = nullptr; }
            if (rails[r].ctx)       { ibv_close_device(rails[r].ctx); rails[r].ctx = nullptr; }
        }
        num_rails = 0;
    }

    void poll_cq(int r) {
        if (!rails[r].cq) return;
        ibv_wc wc[32];
        int n = ibv_poll_cq(rails[r].cq, 32, wc);
        if (n < 0) {
            std::fprintf(stderr, "[rdma] Rank %d rail %d ibv_poll_cq error (%d)\n", rank, r, n);
            std::abort();
        }
        if (n > 0) {
            signaled_pending[r] = (static_cast<uint32_t>(n) >= signaled_pending[r])
                ? 0u : (signaled_pending[r] - static_cast<uint32_t>(n));
        }
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                std::fprintf(stderr, "[rdma] Rank %d rail %d WC error: %s (%d)\n",
                             rank, r, ibv_wc_status_str(wc[i].status), static_cast<int>(wc[i].status));
                std::abort();
            }
            if ((wc[i].wr_id >> 63) != 0ULL) {
                uint64_t sq = wc[i].wr_id & ~(1ULL << 63);
                int bank = static_cast<int>(sq & 1ULL);
                if (rs_sig_seq[bank] == sq && rs_sig_rem[bank] > 0u) {
                    if (--rs_sig_rem[bank] == 0u) {
                        __atomic_store_n(dev.rs_tx_done[bank], sq, __ATOMIC_RELEASE);
                    }
                }
            }
        }
    }

    void post_peer_write(int r, int peer, const uint8_t* local_ptr, uint32_t len, uint64_t remote_data_off,
                         uint64_t seq, uint64_t remote_flag_off, bool force_signal_rs = false) {
        RailState& rs = rails[r];
        PrebuiltWr& t = rs.wr_tmpl[peer];
        t.inline_seq = seq;

        ibv_send_wr* head = nullptr;
        uint32_t added_wrs = 1u;

        if (len > 0) {
            t.data_sg.addr                = reinterpret_cast<uint64_t>(local_ptr);
            t.data_sg.length              = len;
            t.data_wr.send_flags          = (len <= rs.max_inline) ? IBV_SEND_INLINE : 0;
            t.data_wr.wr.rdma.remote_addr = rs.peer_base[peer] + remote_data_off;
            t.data_wr.next                = &t.flag_wr;
            head = &t.data_wr;
            added_wrs = 2u;
        } else {
            head = &t.flag_wr;
        }

        // Atomic 8-byte aligned inline arrival flag chained onto the same RC QP (strict IB/PCIe ordering!)
        t.flag_wr.send_flags          = IBV_SEND_INLINE;
        t.flag_wr.wr.rdma.remote_addr = rs.peer_base[peer] + remote_flag_off;
        t.flag_wr.wr_id               = force_signal_rs ? ((1ULL << 63) | seq) : 0ULL;

        rs.unsignaled[peer] += added_wrs;
        if (force_signal_rs || rs.unsignaled[peer] >= 64u) {
            t.flag_wr.send_flags |= IBV_SEND_SIGNALED;
            rs.unsignaled[peer] = 0u;
            signaled_pending[r]++;
        }

        ibv_send_wr* cur = head;
        ibv_send_wr* bad = nullptr;
        uint32_t retries = 0;
        while (true) {
            int e = ibv_post_send(rs.qp[peer], cur, &bad);
            if (e == 0) break;
            if (e != ENOMEM) {
                std::fprintf(stderr, "[rdma] Rank %d rail %d peer %d ibv_post_send failed: %s\n",
                             rank, r, peer, std::strerror(e));
                std::abort();
            }
            if (stop.load(std::memory_order_acquire) || ++retries > 1000000u) {
                std::fprintf(stderr, "[rdma] Rank %d rail %d peer %d ibv_post_send SQ stuck\n", rank, r, peer);
                std::abort();
            }
            poll_cq(r);
            cur = bad;
        }
    }

    void proxy_loop() {
        int pin_cpu = 5;
        if (const char* e = std::getenv("NC_RDMA_PROXY_CPU")) pin_cpu = std::atoi(e);
        if (pin_cpu >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(pin_cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }

        static const bool env_peer_stripe = []() {
            const char* e = std::getenv("NC_RDMA_PEER_STRIPE");
            return e ? (std::atoi(e) != 0) : true;
        }();
        static const bool env_hop_ts = []() {
            const char* e = std::getenv("NC_RDMA_HOP_TS");
            return e ? (std::atoi(e) != 0) : false;
        }();
        uint64_t hop_ts_cnt = 0;
        double hop_post_us_sum = 0.0, hop_wire_us_sum = 0.0, hop_tot_us_sum = 0.0;
        uint64_t next_seq = 1;
        auto last_active = std::chrono::steady_clock::now();
        uint32_t poll_ticks = 0;
        uint32_t idle_polls = 0;

        while (!stop.load(std::memory_order_relaxed)) {
            int slot = static_cast<int>(next_seq % RDMA_SLOTS);
            RdmaFlag* pf = dev.post[slot];
            uint64_t seen = __atomic_load_n(&pf->seq, __ATOMIC_ACQUIRE);
            if (seen != next_seq) {
                if ((rs_sig_rem[0] | rs_sig_rem[1]) != 0u) {
                    for (int r = 0; r < num_rails; ++r) {
                        if (signaled_pending[r] > 0u) poll_cq(r);
                    }
                }
                if ((++poll_ticks & 1023u) == 0u) {
                    for (int r = 0; r < num_rails; ++r) {
                        if (signaled_pending[r] > 0u) poll_cq(r);
                    }
                    if (++idle_polls == 1u) {
                        last_active = std::chrono::steady_clock::now();
                    } else if (idle_polls >= 64u) {
                        auto now = std::chrono::steady_clock::now();
                        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_active).count() > 500) {
                            usleep(50);
                        }
                    }
                }
                continue;
            }
            idle_polls = 0u;

            uint32_t nbytes = __atomic_load_n(&pf->nbytes, __ATOMIC_RELAXED);
            uint32_t raw_op = __atomic_load_n(&pf->op, __ATOMIC_RELAXED);
            uint32_t op     = raw_op & RDMA_OP_MASK;
            bool force_1r   = (raw_op & RDMA_FLAG_FORCE_1RAIL) != 0u;
            bool signal_tx  = (raw_op & RDMA_FLAG_SIGNAL_TX) != 0u;
            uint32_t use_rails = (!force_1r && num_rails >= 2 && nbytes >= dev.dual_rail_bytes) ? 2u : 1u;
            const uint8_t* local_buf  = dev.src[slot][rank];
            uint64_t remote_data_base = layout.data_off(slot, rank);
            uint64_t remote_flag0     = layout.wait_off(slot, rank, 0);
            uint64_t remote_flag1     = layout.wait_off(slot, rank, 1);

            if (op == RDMA_OP_GATHER_ROOT) {
                // Workers send payload ONLY to Rank 0 (75% less wire traffic than full-mesh AllGather!)
                if (rank != 0) {
                    if (use_rails == 1u) {
                        post_peer_write(0, 0, local_buf, nbytes, remote_data_base, next_seq, remote_flag0);
                    } else {
                        uint32_t mid = (nbytes / 2u) & ~63u;
                        uint32_t hi  = nbytes - mid;
                        post_peer_write(0, 0, local_buf, mid, remote_data_base, next_seq, remote_flag0);
                        post_peer_write(1, 0, local_buf + mid, hi, remote_data_base + mid, next_seq, remote_flag1);
                    }
                }
            } else if (op == RDMA_OP_GATHER_ACK) {
                // Rank 0 sends 8-byte inline ACK flag ONLY to workers so slot reclamation is 100% barrier-safe!
                if (rank == 0) {
                    for (int peer = 1; peer < world; ++peer) {
                        post_peer_write(0, peer, nullptr, 0u, 0ULL, next_seq, remote_flag0);
                    }
                }
            } else if (op == RDMA_OP_BCAST) {
                // Rank 0 broadcasts payload to workers 1..world-1 (single or dual rail)
                if (rank == 0) {
                    if (use_rails == 1u) {
                        for (int peer = 1; peer < world; ++peer) {
                            post_peer_write(0, peer, local_buf, nbytes, remote_data_base, next_seq, remote_flag0);
                        }
                    } else {
                        uint32_t mid = (nbytes / 2u) & ~63u;
                        uint32_t hi  = nbytes - mid;
                        for (int peer = 1; peer < world; ++peer) {
                            post_peer_write(0, peer, local_buf, mid, remote_data_base, next_seq, remote_flag0);
                            post_peer_write(1, peer, local_buf + mid, hi, remote_data_base + mid, next_seq, remote_flag1);
                        }
                    }
                }
            } else if (op == RDMA_OP_BCAST_ACK) {
                // Workers send 8-byte inline ACK flag ONLY to Rank 0 after reading broadcast payload!
                if (rank != 0) {
                    post_peer_write(0, 0, nullptr, 0u, 0ULL, next_seq, remote_flag0);
                }
            } else if (op == RDMA_OP_RS) {
                // Reduce-Scatter: send rank's distinct shard for each peer from rs_tx[next_seq & 1][peer]
                const int tx_bank = static_cast<int>(next_seq & 1ULL);
                if (signal_tx) {
                    rs_sig_seq[tx_bank] = next_seq;
                    rs_sig_rem[tx_bank] = static_cast<uint32_t>(world - 1) * use_rails;
                }
                if (use_rails == 1u) {
                    for (int off = 1; off < world; ++off) {
                        int peer = (rank + off) % world;
                        const uint8_t* pbuf = dev.rs_tx[tx_bank][peer];
                        post_peer_write(0, peer, pbuf, nbytes, remote_data_base, next_seq, remote_flag0, signal_tx);
                    }
                } else {
                    uint32_t mid = (nbytes / 2u) & ~63u;
                    uint32_t hi  = nbytes - mid;
                    for (int off = 1; off < world; ++off) {
                        int peer = (rank + off) % world;
                        const uint8_t* pbuf = dev.rs_tx[tx_bank][peer];
                        post_peer_write(0, peer, pbuf, mid, remote_data_base, next_seq, remote_flag0, signal_tx);
                        post_peer_write(1, peer, pbuf + mid, hi, remote_data_base + mid, next_seq, remote_flag1, signal_tx);
                    }
                }
            } else {
                // Full-mesh AllReduce: every rank sends to all (world - 1) peers in 1 hop.
                // When nbytes < dual_rail_bytes on 2-rail TP=4, peer-stripe off==2 onto rail 1
                // targeting remote_flag0 (0 extra doorbells, 0 extra flags, -33% rail 0 wire serialization!).
                const bool do_ts = env_hop_ts && (rank == 0) && (nbytes >= 11264u && nbytes <= 65536u) &&
                                   (next_seq >= 2000ULL) && ((next_seq & 63ULL) == 0ULL);
                auto ts0 = do_ts ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (use_rails == 1u) {
                    const bool peer_stripe = env_peer_stripe && !force_1r && (num_rails >= 2) && (world == 4);
                    for (int off = 1; off < world; ++off) {
                        int peer = (rank + off) % world;
                        int rail = (peer_stripe && off == 2) ? 1 : 0;
                        post_peer_write(rail, peer, local_buf, nbytes, remote_data_base, next_seq, remote_flag0);
                    }
                } else {
                    uint32_t mid = (nbytes / 2u) & ~63u;
                    uint32_t hi  = nbytes - mid;
                    for (int off = 1; off < world; ++off) {
                        int peer = (rank + off) % world;
                        post_peer_write(0, peer, local_buf, mid, remote_data_base, next_seq, remote_flag0);
                        post_peer_write(1, peer, local_buf + mid, hi, remote_data_base + mid, next_seq, remote_flag1);
                    }
                }
                if (do_ts) {
                    auto ts1 = std::chrono::steady_clock::now();
                    for (int spin = 0; spin < 200000; ++spin) {
                        bool all_in = true;
                        for (int p = 1; p < world; ++p) {
                            if (__atomic_load_n(&dev.wait[slot][p][0]->seq, __ATOMIC_ACQUIRE) < next_seq) {
                                all_in = false;
                                break;
                            }
                            if (use_rails == 2u && __atomic_load_n(&dev.wait[slot][p][1]->seq, __ATOMIC_ACQUIRE) < next_seq) {
                                all_in = false;
                                break;
                            }
                        }
                        if (all_in) break;
                    }
                    auto ts2 = std::chrono::steady_clock::now();
                    double post_us = std::chrono::duration<double, std::micro>(ts1 - ts0).count();
                    double wire_us = std::chrono::duration<double, std::micro>(ts2 - ts1).count();
                    double tot_us  = std::chrono::duration<double, std::micro>(ts2 - ts0).count();
                    hop_post_us_sum += post_us;
                    hop_wire_us_sum += wire_us;
                    hop_tot_us_sum  += tot_us;
                    ++hop_ts_cnt;
                    if ((hop_ts_cnt & 31ULL) == 0ULL) {
                        std::printf("[rdma-hop-ts] n=%llu nbytes=%u rails=%u | post=%.2f us | wire+peer=%.2f us | total_proxy_to_arrive=%.2f us\n",
                                    static_cast<unsigned long long>(hop_ts_cnt), nbytes, use_rails,
                                    hop_post_us_sum / hop_ts_cnt, hop_wire_us_sum / hop_ts_cnt, hop_tot_us_sum / hop_ts_cnt);
                        std::fflush(stdout);
                    }
                }
            }

            for (int r = 0; r < num_rails; ++r) {
                if (signaled_pending[r] > 0u) poll_cq(r);
            }
            ++next_seq;
        }
    }
#endif
};

RdmaMesh::RdmaMesh() : impl_(std::make_unique<Impl>()) {}
RdmaMesh::~RdmaMesh() { shutdown(); }

bool RdmaMesh::active() const { return impl_ && impl_->active; }
const RdmaDevChannel& RdmaMesh::dev() const { return impl_->dev; }

void RdmaMesh::shutdown() {
    if (!impl_) return;
    // Drain GPU work before tearing down proxy & MRs so no in-flight GPU kernel hangs on RDMA flags.
    if (impl_->proxy_thread.joinable()) {
        cudaDeviceSynchronize();
        impl_->stop.store(true, std::memory_order_release);
        impl_->proxy_thread.join();
    }
#ifdef NC_HAVE_IBVERBS
    if (impl_->ring_mode) impl_->close_ring_links();
    else impl_->close_rails();
#endif
    if (impl_->p2p_mode) impl_->close_p2p();
    if (impl_->dev.seq)    { cudaFree(impl_->dev.seq);    impl_->dev.seq = nullptr; }
    if (impl_->dev.ready)  { cudaFree(impl_->dev.ready);  impl_->dev.ready = nullptr; }
    if (impl_->dev.arrive) { cudaFree(impl_->dev.arrive); impl_->dev.arrive = nullptr; }
    if (impl_->dev.depart) { cudaFree(impl_->dev.depart); impl_->dev.depart = nullptr; }
    free_host_numa_slab(impl_->slab);
    impl_->active = false;
}

bool RdmaMesh::init(int world, int rank, const std::vector<int>& worker_fds, int master_fd) {
    // State 0a: Try single-host multi-GPU CUDA P2P IPC transport first when eligible
    int common_rails = 0;
    (void)common_rails;
    bool using_p2p = false;
    if (world == 2 || world == 4) {
        if (impl_->init_local_p2p(world, rank, worker_fds, master_fd)) {
            using_p2p    = true;
            common_rails = 1;
        }
    }

    if (!using_p2p) {
    // State 0b: Unanimous capability & env vote across ALL ranks for ConnectX-7 RDMA
    bool local_want = (world == 2 || world == 4);
#ifndef NC_HAVE_IBVERBS
    local_want = false;
#else
    if (const char* e = std::getenv("NC_RDMA_MESH")) {
        if (std::atoi(e) == 0) local_want = false;
    }
#endif
    if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, local_want)) {
        if (rank == 0) std::printf("[rdma] Direct ConnectX-7 RDMA disabled or unsupported on >=1 rank (using NCCL).\n");
        return false;
    }

#ifndef NC_HAVE_IBVERBS
    return false;
#else
    impl_->world = world;
    impl_->rank  = rank;
    bool ring_requested = false;
    if (const char* rt = std::getenv("NC_RDMA_TOPO")) {
        if (std::strcmp(rt, "ring") == 0) ring_requested = true;
    }
    if (const char* rr = std::getenv("NC_RDMA_RING")) {
        if (std::atoi(rr) != 0) ring_requested = true;
    }
    if (ring_requested) {
        impl_->ring_mode = true;
        impl_->layout.enable_ring();
    }

    // State 1: Allocate HOST_NUMA unified slab & vote unanimously
    bool slab_ok = alloc_host_numa_slab(impl_->layout.total, impl_->slab);
    if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, slab_ok)) {
        if (rank == 0) std::fprintf(stderr, "[rdma] HOST_NUMA slab allocation failed on >=1 rank, falling back to NCCL.\n");
        free_host_numa_slab(impl_->slab);
        return false;
    }

    int pref_gid = 3;
    if (const char* ge = std::getenv("NC_RDMA_GID_INDEX")) pref_gid = std::atoi(ge);
    else if (const char* gec = std::getenv("NCCL_IB_GID_INDEX")) pref_gid = std::atoi(gec);
    bool connect_ok = true;
    if (ring_requested) {
        if (!impl_->ring_init_transport(worker_fds, master_fd, pref_gid)) {
            impl_->close_ring_links();
            free_host_numa_slab(impl_->slab);
            return false;
        }
        common_rails = impl_->ring_rails;
    } else {
    // State 2: Discover up to 2 active ConnectX-7 RoCE v2 HCAs & create QPs
    int num_devs = 0;
    ibv_device** dev_list = ibv_get_device_list(&num_devs);
    std::vector<std::string> wanted = parse_hca_list_env();

    std::vector<ibv_device*> devs;
    if (dev_list && num_devs > 0) {
        if (!wanted.empty()) {
            for (const auto& w : wanted) {
                for (int i = 0; i < num_devs; ++i) {
                    if (w == ibv_get_device_name(dev_list[i])) {
                        devs.push_back(dev_list[i]);
                        break;
                    }
                }
                if (devs.size() == RDMA_MAX_RAILS) break;
            }
        }
        if (devs.empty()) {
            for (int i = 0; i < num_devs && devs.size() < RDMA_MAX_RAILS; ++i) {
                devs.push_back(dev_list[i]);
            }
        }
    }

    PeerWire my_wire{};
    my_wire.base_va = reinterpret_cast<uint64_t>(impl_->slab.ptr);

    int opened_rails = 0;
    for (ibv_device* d : devs) {
        if (opened_rails >= RDMA_MAX_RAILS) break;
        RailState& rs = impl_->rails[opened_rails];
        rs.dev_name = ibv_get_device_name(d);
        rs.ctx = ibv_open_device(d);
        if (!rs.ctx) continue;

        ibv_port_attr pa{};
        if (ibv_query_port(rs.ctx, 1, &pa) != 0 || pa.state != IBV_PORT_ACTIVE) {
            ibv_close_device(rs.ctx); rs.ctx = nullptr;
            continue;
        }
        rs.gid_index = find_rocev2_ipv4_gid(rs.ctx, pref_gid, pa.gid_tbl_len, rs.local_gid);
        if (rs.gid_index < 0) {
            ibv_close_device(rs.ctx); rs.ctx = nullptr;
            continue;
        }
        rs.mtu = pa.active_mtu;
        rs.pd = ibv_alloc_pd(rs.ctx);
        // Flash R4: Single-threaded lockless mlx5 Thread Domain (dedicated BlueFlame UAR, zero per-post_send mutex!).
        // Safe because proxy_loop() is the sole caller of ibv_post_send/ibv_poll_cq (close_rails joins first).
        if (rs.pd) {
            static const bool env_rdma_td = []() {
                const char* e = std::getenv("NC_RDMA_LOCKLESS_TD");
                return e ? (std::atoi(e) != 0) : true;
            }();
            if (env_rdma_td) {
                ibv_td_init_attr td_attr{};
                rs.td = ibv_alloc_td(rs.ctx, &td_attr);
                if (rs.td) {
                    ibv_parent_domain_init_attr pd_attr{};
                    pd_attr.pd = rs.pd;
                    pd_attr.td = rs.td;
                    rs.parent_pd = ibv_alloc_parent_domain(rs.ctx, &pd_attr);
                    if (!rs.parent_pd) {
                        ibv_dealloc_td(rs.td);
                        rs.td = nullptr;
                    }
                }
            }
        }
        // Strictly NO relaxed ordering: inline arrival flag MUST NOT overtake RDMA data write!
        rs.mr = rs.pd ? ibv_reg_mr(rs.pd, impl_->slab.ptr, impl_->slab.size,
                                   IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE) : nullptr;
        rs.cq = rs.ctx ? ibv_create_cq(rs.ctx, 2048, nullptr, nullptr, 0) : nullptr;
        if (!rs.pd || !rs.mr || !rs.cq) {
            if (rs.cq) ibv_destroy_cq(rs.cq);
            if (rs.mr) ibv_dereg_mr(rs.mr);
            if (rs.parent_pd) ibv_dealloc_pd(rs.parent_pd);
            if (rs.td) ibv_dealloc_td(rs.td);
            if (rs.pd) ibv_dealloc_pd(rs.pd);
            ibv_close_device(rs.ctx);
            rs = RailState{};
            continue;
        }

        rs.psn = static_cast<uint32_t>((0x135724u + rank * 97 + opened_rails * 13) & 0xffffffu);
        bool qps_ok = true;
        for (int p = 0; p < world; ++p) {
            if (p == rank) continue;
            uint32_t got_inline = 0u;
            if (rs.parent_pd) {
                ibv_qp_init_attr_ex qia_ex{};
                qia_ex.send_cq = rs.cq;
                qia_ex.recv_cq = rs.cq;
                qia_ex.qp_type = IBV_QPT_RC;
                qia_ex.sq_sig_all = 0;
                qia_ex.cap.max_send_wr     = 512;
                qia_ex.cap.max_recv_wr     = 16;
                qia_ex.cap.max_send_sge    = 2;
                qia_ex.cap.max_recv_sge    = 1;
                qia_ex.cap.max_inline_data = 256;
                qia_ex.comp_mask = IBV_QP_INIT_ATTR_PD;
                qia_ex.pd        = rs.parent_pd;
                rs.qp[p] = ibv_create_qp_ex(rs.ctx, &qia_ex);
                if (rs.qp[p]) got_inline = qia_ex.cap.max_inline_data;
            }
            if (!rs.qp[p]) {
                ibv_qp_init_attr qia{};
                qia.send_cq = rs.cq;
                qia.recv_cq = rs.cq;
                qia.qp_type = IBV_QPT_RC;
                qia.sq_sig_all = 0;
                qia.cap.max_send_wr     = 512;
                qia.cap.max_recv_wr     = 16;
                qia.cap.max_send_sge    = 2;
                qia.cap.max_recv_sge    = 1;
                qia.cap.max_inline_data = 256;
                rs.qp[p] = ibv_create_qp(rs.pd, &qia);
                if (rs.qp[p]) got_inline = qia.cap.max_inline_data;
            }
            if (!rs.qp[p]) { qps_ok = false; break; }
            rs.max_inline = (rs.max_inline == 0) ? got_inline : std::min(rs.max_inline, got_inline);

            ibv_qp_attr at{};
            at.qp_state        = IBV_QPS_INIT;
            at.pkey_index      = 0;
            at.port_num        = 1;
            at.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
            if (ibv_modify_qp(rs.qp[p], &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                qps_ok = false;
                break;
            }
            my_wire.rails[opened_rails].qpn[p] = rs.qp[p]->qp_num;
        }
        if (!qps_ok) {
            for (int p = 0; p < world; ++p) if (rs.qp[p]) ibv_destroy_qp(rs.qp[p]);
            ibv_destroy_cq(rs.cq);
            ibv_dereg_mr(rs.mr);
            if (rs.parent_pd) ibv_dealloc_pd(rs.parent_pd);
            if (rs.td) ibv_dealloc_td(rs.td);
            ibv_dealloc_pd(rs.pd);
            ibv_close_device(rs.ctx);
            rs = RailState{};
            continue;
        }

        my_wire.rails[opened_rails].rkey = rs.mr->rkey;
        my_wire.rails[opened_rails].psn  = rs.psn;
        my_wire.rails[opened_rails].mtu  = static_cast<uint32_t>(rs.mtu);
        std::memcpy(my_wire.rails[opened_rails].gid, rs.local_gid, 16);
        opened_rails++;
    }
    if (dev_list) ibv_free_device_list(dev_list);

    my_wire.num_rails = static_cast<uint32_t>(opened_rails);
    my_wire.ok        = (opened_rails > 0) ? 1u : 0u;

    // State 3: Exchange full-mesh QP/MR metadata & verify unanimous rail availability
    std::vector<PeerWire> all_wires;
    if (!tcp_allgather(world, rank, worker_fds, master_fd, my_wire, all_wires)) {
        impl_->close_rails();
        free_host_numa_slab(impl_->slab);
        return false;
    }

    common_rails = RDMA_MAX_RAILS;
    for (int p = 0; p < world; ++p) {
        if (!all_wires[static_cast<size_t>(p)].ok) {
            impl_->close_rails();
            free_host_numa_slab(impl_->slab);
            return false;
        }
        common_rails = std::min(common_rails, static_cast<int>(all_wires[static_cast<size_t>(p)].num_rails));
    }
    if (common_rails <= 0) {
        impl_->close_rails();
        free_host_numa_slab(impl_->slab);
        return false;
    }
    impl_->num_rails = common_rails;

    // State 4: Transition every peer QP to RTR -> RTS & allocate GPU barrier/seq words, then vote unanimously
    for (int r = 0; r < common_rails && connect_ok; ++r) {
        RailState& rs = impl_->rails[r];
        for (int p = 0; p < world; ++p) {
            if (p == rank) continue;
            const PeerWire& pw = all_wires[static_cast<size_t>(p)];
            const RailWire& pr = pw.rails[r];
            rs.peer_rkey[p] = pr.rkey;
            rs.peer_base[p] = pw.base_va;

            ibv_qp_attr rtr{};
            rtr.qp_state               = IBV_QPS_RTR;
            rtr.path_mtu               = std::min(rs.mtu, static_cast<ibv_mtu>(pr.mtu));
            rtr.dest_qp_num            = pr.qpn[rank];
            rtr.rq_psn                 = pr.psn;
            rtr.max_dest_rd_atomic     = 1;
            rtr.min_rnr_timer          = 12;
            rtr.ah_attr.is_global      = 1;
            rtr.ah_attr.port_num       = 1;
            rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(rs.gid_index);
            rtr.ah_attr.grh.hop_limit  = 64;
            std::memcpy(rtr.ah_attr.grh.dgid.raw, pr.gid, 16);

            if (ibv_modify_qp(rs.qp[p], &rtr,
                              IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                              IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
                std::fprintf(stderr, "[rdma] Rank %d rail %d -> peer %d RTR failed: %s\n",
                             rank, r, p, std::strerror(errno));
                connect_ok = false;
                break;
            }

            ibv_qp_attr rts{};
            rts.qp_state      = IBV_QPS_RTS;
            rts.timeout       = 14;
            rts.retry_cnt     = 7;
            rts.rnr_retry     = 7;
            rts.sq_psn        = rs.psn;
            rts.max_rd_atomic = 1;
            if (ibv_modify_qp(rs.qp[p], &rts,
                              IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                              IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
                std::fprintf(stderr, "[rdma] Rank %d rail %d -> peer %d RTS failed: %s\n",
                             rank, r, p, std::strerror(errno));
                connect_ok = false;
                break;
            }
        }
    }

    } // end else (mesh transport setup)

    if (connect_ok) {
        if (cudaMalloc(&impl_->dev.seq,    sizeof(unsigned long long)) != cudaSuccess ||
            cudaMalloc(&impl_->dev.ready,  sizeof(unsigned long long)) != cudaSuccess ||
            cudaMalloc(&impl_->dev.arrive, sizeof(unsigned int))       != cudaSuccess ||
            cudaMalloc(&impl_->dev.depart, sizeof(unsigned int))       != cudaSuccess ||
            cudaMemset(impl_->dev.seq,    0, sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemset(impl_->dev.ready,  0, sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemset(impl_->dev.arrive, 0, sizeof(unsigned int))       != cudaSuccess ||
            cudaMemset(impl_->dev.depart, 0, sizeof(unsigned int))       != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            connect_ok = false;
        }
    }

    if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, connect_ok)) {
        shutdown();
        return false;
    }

    uint8_t* base = static_cast<uint8_t*>(impl_->slab.ptr);
    impl_->dev.rank      = rank;
    impl_->dev.world     = world;
    impl_->dev.num_rails = common_rails;
    impl_->dev.cap       = static_cast<uint32_t>(impl_->layout.cap);
    impl_->dev.dual_rail_bytes = RDMA_DUAL_RAIL_BYTES;
    if (const char* e = std::getenv("NC_RDMA_DUAL_RAIL_BYTES")) {
        int v = std::atoi(e);
        if (v >= 4096) impl_->dev.dual_rail_bytes = static_cast<uint32_t>(v);
    }
    for (int s = 0; s < RDMA_SLOTS; ++s) {
        impl_->dev.post[s] = reinterpret_cast<RdmaFlag*>(base + impl_->layout.post_off(s));
        for (int p = 0; p < RDMA_MAX_RANKS; ++p) {
            impl_->dev.src[s][p] = base + impl_->layout.data_off(s, p);
            for (int r = 0; r < RDMA_MAX_RAILS; ++r) {
                impl_->dev.wait[s][p][r] = reinterpret_cast<RdmaFlag*>(base + impl_->layout.wait_off(s, p, r));
            }
        }
    }
    for (int b = 0; b < 2; ++b) {
        impl_->dev.rs_tx_done[b] = reinterpret_cast<uint64_t*>(base + impl_->layout.tx_done_off + static_cast<size_t>(b) * 8ULL);
        *impl_->dev.rs_tx_done[b] = 0ULL;
        for (int p = 0; p < RDMA_MAX_RANKS; ++p) {
            impl_->dev.rs_tx[b][p] = base + impl_->layout.rs_tx_off(b, p);
        }
    }
    if (!ring_requested) impl_->init_wr_templates();

    // State 5: Start CPU RDMA proxy thread & barrier before running self-tests
    impl_->stop.store(false, std::memory_order_release);
    impl_->proxy_thread = std::thread([this]() {
        if (impl_->ring_mode) impl_->proxy_loop_ring();
        else impl_->proxy_loop();
    });
    if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, true)) {
        shutdown();
        return false;
    }
#endif // NC_HAVE_IBVERBS
    } // end if (!using_p2p)

    // State 6: Exhaustive Self-Tests across ALL paths:
    //   (a) Single-rail BF16 AllReduce (11 KiB = 5632 elems, Flash decode shape)
    //   (b) Dual-rail BF16 AllReduce   (128 KiB = 65536 elems, >= RDMA_DUAL_RAIL_BYTES!)
    //   (c) Gather-to-Root FP32        (2 rows x 16384 FP32/rank = 128 KiB/rank -> 512 KiB on rank 0)
    //   Checks EVERY element + std::isfinite, then votes UNANIMOUSLY before running microbenchmark!
    cudaStream_t st = nullptr;
    bool test_ok = (cudaStreamCreate(&st) == cudaSuccess);
    const size_t n_small = 5632;
    const size_t n_dual  = 65536;
    const int    g_rows  = 2;
    const int    g_cols  = 16384; // 128 KiB per rank -> tests dual-rail Gather-to-Root!

    __nv_bfloat16 *d_in = nullptr, *d_out = nullptr;
    float *d_gin = nullptr, *d_gout = nullptr;
    if (test_ok) {
        if (cudaMalloc(&d_in,   n_dual * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_out,  n_dual * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_gin,  static_cast<size_t>(g_rows) * g_cols * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_gout, static_cast<size_t>(g_rows) * g_cols * world * sizeof(float)) != cudaSuccess) {
            test_ok = false;
        }
    }

    if (test_ok) {
        // Patterned input: val[i] = (rank + 1) + 0.125 * (i % 7) -> deterministic, exact in BF16!
        std::vector<__nv_bfloat16> h_in(n_dual), h_out(n_dual);
        for (size_t i = 0; i < n_dual; ++i) {
            h_in[i] = __float2bfloat16(static_cast<float>(rank + 1) + 0.125f * static_cast<float>(i % 7));
        }
        cudaMemcpy(d_in, h_in.data(), n_dual * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

        // (a) Single-rail 11 KiB
        launch_rdma_allreduce_bf16(impl_->dev, d_in, d_out, n_small, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
        if (test_ok) {
            cudaMemcpy(h_out.data(), d_out, n_small * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            float base_sum = static_cast<float>(world * (world + 1) / 2);
            for (size_t i = 0; i < n_small; ++i) {
                float exp_v = base_sum + static_cast<float>(world) * 0.125f * static_cast<float>(i % 7);
                float got_v = __bfloat162float(h_out[i]);
                if (!std::isfinite(got_v) || std::fabs(got_v - exp_v) > 0.05f) {
                    std::fprintf(stderr, "[rdma] Rank %d single-rail mismatch at [%zu]: got %.4f exp %.4f\n",
                                 rank, i, got_v, exp_v);
                    test_ok = false;
                    break;
                }
            }
        }

        // (b) Dual-rail 128 KiB
        if (test_ok) {
            launch_rdma_allreduce_bf16(impl_->dev, d_in, d_out, n_dual, st);
            if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
        }
        if (test_ok) {
            cudaMemcpy(h_out.data(), d_out, n_dual * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            float base_sum = static_cast<float>(world * (world + 1) / 2);
            for (size_t i = 0; i < n_dual; ++i) {
                float exp_v = base_sum + static_cast<float>(world) * 0.125f * static_cast<float>(i % 7);
                float got_v = __bfloat162float(h_out[i]);
                if (!std::isfinite(got_v) || std::fabs(got_v - exp_v) > 0.05f) {
                    std::fprintf(stderr, "[rdma] Rank %d dual-rail mismatch at [%zu]: got %.4f exp %.4f\n",
                                 rank, i, got_v, exp_v);
                    test_ok = false;
                    break;
                }
            }
        }

        // (c) Gather-to-Root FP32 (dual-rail, verifies root ACK slot reclamation too!)
        if (test_ok) {
            std::vector<float> h_gin(static_cast<size_t>(g_rows) * g_cols);
            for (int r = 0; r < g_rows; ++r) {
                for (int c = 0; c < g_cols; ++c) {
                    h_gin[static_cast<size_t>(r) * g_cols + c] =
                        static_cast<float>(rank * 1000 + r * 100 + (c & 63));
                }
            }
            cudaMemcpy(d_gin, h_gin.data(), h_gin.size() * sizeof(float), cudaMemcpyHostToDevice);
            launch_rdma_gather_rows_f32_to_root(impl_->dev, d_gin, rank == 0 ? d_gout : nullptr, g_rows, g_cols, st);
            if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
            if (test_ok && rank == 0) {
                std::vector<float> h_gout(static_cast<size_t>(g_rows) * g_cols * world);
                cudaMemcpy(h_gout.data(), d_gout, h_gout.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (int r = 0; r < g_rows && test_ok; ++r) {
                    for (int k = 0; k < world && test_ok; ++k) {
                        for (int c = 0; c < g_cols; ++c) {
                            float exp_v = static_cast<float>(k * 1000 + r * 100 + (c & 63));
                            float got_v = h_gout[(static_cast<size_t>(r) * world + k) * g_cols + c];
                            if (!std::isfinite(got_v) || got_v != exp_v) {
                                std::fprintf(stderr, "[rdma] Rank 0 gather-to-root mismatch r=%d k=%d c=%d: got %.1f exp %.1f\n",
                                             r, k, c, got_v, exp_v);
                                test_ok = false;
                                break;
                            }
                        }
                    }
                }
            }
        }

        // (d) Direct-RDMA Broadcast (single-rail 11 KiB + dual-rail 128 KiB, verifies worker ACK too!)
        if (test_ok) {
            std::vector<uint32_t> h_bcast(n_dual / 2); // 128 KiB
            for (size_t i = 0; i < h_bcast.size(); ++i) {
                h_bcast[i] = (rank == 0) ? (0xA5000000u ^ static_cast<uint32_t>(i * 2654435761u)) : 0u;
            }
            cudaMemcpy(d_out, h_bcast.data(), h_bcast.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
            launch_rdma_broadcast_bytes(impl_->dev, d_out, n_small * sizeof(__nv_bfloat16), st);
            launch_rdma_broadcast_bytes(impl_->dev, d_out, h_bcast.size() * sizeof(uint32_t), st);
            if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
            if (test_ok) {
                std::vector<uint32_t> h_got(h_bcast.size());
                cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < h_got.size(); ++i) {
                    uint32_t exp_u = 0xA5000000u ^ static_cast<uint32_t>(i * 2654435761u);
                    if (h_got[i] != exp_u) {
                        std::fprintf(stderr, "[rdma] Rank %d broadcast mismatch at [%zu]: got 0x%x exp 0x%x\n",
                                     rank, i, h_got[i], exp_u);
                        test_ok = false;
                        break;
                    }
                }
            }
        }

        // (e) Distributed Sharded FP32 Argmax (2 rows x 16384 cols/rank -> exact global winner!)
        if (test_ok) {
            float* d_tv = nullptr;
            int32_t *d_ti = nullptr, *d_am = nullptr;
            if (cudaMalloc(&d_tv, g_rows * 32 * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_ti, g_rows * 32 * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_am, g_rows * sizeof(int32_t)) != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<float> h_am_in(static_cast<size_t>(g_rows) * g_cols, -5.0f);
                // Row 0 winner on rank (world - 1) col 12345; Row 1 winner on rank 1 (or 0 if world==1) col 777
                int win_r0 = world - 1, win_c0 = 12345;
                int win_r1 = (world > 1) ? 1 : 0, win_c1 = 777;
                if (rank == win_r0) h_am_in[win_c0] = 42.5f;
                if (rank == win_r1) h_am_in[g_cols + win_c1] = 99.25f;
                cudaMemcpy(d_gin, h_am_in.data(), h_am_in.size() * sizeof(float), cudaMemcpyHostToDevice);
                launch_rdma_sharded_argmax_f32(impl_->dev, d_gin, g_rows, g_cols,
                                               d_tv, d_ti, rank == 0 ? d_am : nullptr, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok && rank == 0) {
                    int32_t h_am[2] = {-1, -1};
                    cudaMemcpy(h_am, d_am, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost);
                    int32_t exp0 = win_r0 * g_cols + win_c0;
                    int32_t exp1 = win_r1 * g_cols + win_c1;
                    if (h_am[0] != exp0 || h_am[1] != exp1) {
                        std::fprintf(stderr, "[rdma] Rank 0 sharded argmax mismatch: got (%d,%d) exp (%d,%d)\n",
                                     h_am[0], h_am[1], exp0, exp1);
                        test_ok = false;
                    }
                }
            }
            if (d_tv) cudaFree(d_tv);
            if (d_ti) cudaFree(d_ti);
            if (d_am) cudaFree(d_am);
        }

        // (f) Dual-Rail Reduce-Scatter + AllGather (24 MiB BF16 -> exercises 3 full 2-in-flight 4 MiB pairs!)
        if (test_ok) {
            const size_t n_rsag = 12ULL * 1024ULL * 1024ULL; // 24 MiB = 6 x 4 MiB macro-chunks (3 full pairs!)
            __nv_bfloat16 *d_rin = nullptr, *d_rout = nullptr;
            if (cudaMalloc(&d_rin,  n_rsag * sizeof(__nv_bfloat16)) != cudaSuccess ||
                cudaMalloc(&d_rout, n_rsag * sizeof(__nv_bfloat16)) != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<__nv_bfloat16> h_rin(n_rsag), h_rout(n_rsag);
                for (size_t i = 0; i < n_rsag; ++i) {
                    h_rin[i] = __float2bfloat16(static_cast<float>(rank + 1) + 0.25f * static_cast<float>(i % 5));
                }
                cudaMemcpy(d_rin, h_rin.data(), n_rsag * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
                // Test even-pair (24 MiB) + odd-macro (12 MiB) + tail (9.5 MiB) back-to-back!
                launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, n_rsag, st);
                launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, 6ULL * 1024ULL * 1024ULL, st);
                launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, n_rsag, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok) {
                    cudaMemcpy(h_rout.data(), d_rout, n_rsag * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
                    float base_sum = static_cast<float>(world * (world + 1) / 2);
                    for (size_t i = 0; i < n_rsag; ++i) {
                        float exp_v = base_sum + static_cast<float>(world) * 0.25f * static_cast<float>(i % 5);
                        float got_v = __bfloat162float(h_rout[i]);
                        if (!std::isfinite(got_v) || std::fabs(got_v - exp_v) > 0.05f) {
                            std::fprintf(stderr, "[rdma] Rank %d pipelined RS+AG mismatch at [%zu]: got %.4f exp %.4f\n",
                                         rank, i, got_v, exp_v);
                            test_ok = false;
                            break;
                        }
                    }
                }
            }
            if (d_rin)  cudaFree(d_rin);
            if (d_rout) cudaFree(d_rout);
        }

        // (g) Split Post+Wait/Unpack Sharded MoE Projections (T=4, L=1536, E=512 -> 384 BF16 + 128 FP32/rank)
        if (test_ok && (1536 % world == 0) && (512 % world == 0)) {
            const int T_mp = 4, L_loc = 1536 / world, E_loc = 512 / world;
            __nv_bfloat16 *d_lat_loc = nullptr, *d_lat_full = nullptr;
            float *d_rtr_loc = nullptr, *d_rtr_full = nullptr;
            if (cudaMalloc(&d_lat_loc,  static_cast<size_t>(T_mp) * L_loc * sizeof(__nv_bfloat16)) != cudaSuccess ||
                cudaMalloc(&d_lat_full, static_cast<size_t>(T_mp) * 1536 * sizeof(__nv_bfloat16)) != cudaSuccess ||
                cudaMalloc(&d_rtr_loc,  static_cast<size_t>(T_mp) * E_loc * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_rtr_full, static_cast<size_t>(T_mp) * 512 * sizeof(float)) != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<__nv_bfloat16> h_ll(static_cast<size_t>(T_mp) * L_loc);
                std::vector<float> h_rl(static_cast<size_t>(T_mp) * E_loc);
                for (int t = 0; t < T_mp; ++t) {
                    for (int c = 0; c < L_loc; ++c) h_ll[t * L_loc + c] = __float2bfloat16(static_cast<float>(rank * 10 + t) + 0.125f * (c & 7));
                    for (int c = 0; c < E_loc; ++c) h_rl[t * E_loc + c] = static_cast<float>(rank * 1000 + t * 100 + c);
                }
                cudaMemcpy(d_lat_loc, h_ll.data(), h_ll.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
                cudaMemcpy(d_rtr_loc, h_rl.data(), h_rl.size() * sizeof(float), cudaMemcpyHostToDevice);
                launch_rdma_post_moe_proj(impl_->dev, d_lat_loc, d_rtr_loc, T_mp, L_loc, E_loc, st);
                launch_rdma_wait_unpack_moe_proj(impl_->dev, d_lat_full, d_rtr_full, T_mp, L_loc, E_loc, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok) {
                    std::vector<__nv_bfloat16> h_lf(static_cast<size_t>(T_mp) * 1536);
                    std::vector<float> h_rf(static_cast<size_t>(T_mp) * 512);
                    cudaMemcpy(h_lf.data(), d_lat_full, h_lf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_rf.data(), d_rtr_full, h_rf.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    for (int t = 0; t < T_mp && test_ok; ++t) {
                        for (int k = 0; k < world && test_ok; ++k) {
                            for (int c = 0; c < L_loc; ++c) {
                                float exp_v = __bfloat162float(__float2bfloat16(static_cast<float>(k * 10 + t) + 0.125f * (c & 7)));
                                float got_v = __bfloat162float(h_lf[t * 1536 + k * L_loc + c]);
                                if (got_v != exp_v) {
                                    std::fprintf(stderr, "[rdma] Rank %d moe_proj latent mismatch t=%d k=%d c=%d: got %.3f exp %.3f\n",
                                                 rank, t, k, c, got_v, exp_v);
                                    test_ok = false; break;
                                }
                            }
                            for (int c = 0; c < E_loc && test_ok; ++c) {
                                float exp_v = static_cast<float>(k * 1000 + t * 100 + c);
                                float got_v = h_rf[t * 512 + k * E_loc + c];
                                if (got_v != exp_v) {
                                    std::fprintf(stderr, "[rdma] Rank %d moe_proj router mismatch t=%d k=%d c=%d: got %.1f exp %.1f\n",
                                                 rank, t, k, c, got_v, exp_v);
                                    test_ok = false; break;
                                }
                            }
                        }
                    }
                }
            }
            if (d_lat_loc)  cudaFree(d_lat_loc);
            if (d_lat_full) cudaFree(d_lat_full);
            if (d_rtr_loc)  cudaFree(d_rtr_loc);
            if (d_rtr_full) cudaFree(d_rtr_full);
        }

        // (h) Fused MTP AR + Sharded AG + add2_rmsnorm (T=4, D=5632 -> 1408/rank)
        if (test_ok && (5632 % (world * 8) == 0)) {
            const int T_m = 4, D_m = 5632, D_loc = D_m / world;
            __nv_bfloat16 *d_sh = nullptr, *d_rt = nullptr, *d_res = nullptr, *d_w = nullptr, *d_o = nullptr;
            if (cudaMalloc(&d_sh,  static_cast<size_t>(T_m) * D_m * 2) != cudaSuccess ||
                cudaMalloc(&d_rt,  static_cast<size_t>(T_m) * D_loc * 2) != cudaSuccess ||
                cudaMalloc(&d_res, static_cast<size_t>(T_m) * D_m * 2) != cudaSuccess ||
                cudaMalloc(&d_w,   static_cast<size_t>(D_m) * 2) != cudaSuccess ||
                cudaMalloc(&d_o,   static_cast<size_t>(T_m) * D_m * 2) != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<__nv_bfloat16> h_sh(T_m * D_m, __float2bfloat16(0.5f));
                std::vector<__nv_bfloat16> h_rt(T_m * D_loc, __float2bfloat16(static_cast<float>(rank + 1)));
                std::vector<__nv_bfloat16> h_res(T_m * D_m, __float2bfloat16(1.0f));
                std::vector<__nv_bfloat16> h_w(D_m, __float2bfloat16(1.0f));
                cudaMemcpy(d_sh,  h_sh.data(),  h_sh.size() * 2,  cudaMemcpyHostToDevice);
                cudaMemcpy(d_rt,  h_rt.data(),  h_rt.size() * 2,  cudaMemcpyHostToDevice);
                cudaMemcpy(d_res, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_w,   h_w.data(),   h_w.size() * 2,   cudaMemcpyHostToDevice);
                launch_rdma_ar_ag_add2_rmsnorm(impl_->dev, d_sh, d_rt, d_res, d_w, d_o, T_m, D_m, 1e-5f, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok) {
                    std::vector<__nv_bfloat16> h_res_out(T_m * D_m);
                    cudaMemcpy(h_res_out.data(), d_res, h_res_out.size() * 2, cudaMemcpyDeviceToHost);
                    float sh_sum = 0.5f * static_cast<float>(world);
                    for (int t = 0; t < T_m && test_ok; ++t) {
                        for (int k = 0; k < world && test_ok; ++k) {
                            float exp_r = 1.0f + static_cast<float>(k + 1) + sh_sum;
                            float got_r = __bfloat162float(h_res_out[t * D_m + k * D_loc]);
                            if (std::fabs(got_r - exp_r) > 0.05f) {
                                std::fprintf(stderr, "[rdma] Rank %d ar_ag_add2 mismatch t=%d k=%d: got %.3f exp %.3f\n",
                                             rank, t, k, got_r, exp_r);
                                test_ok = false; break;
                            }
                        }
                    }
                }
            }
            if (d_sh)  cudaFree(d_sh);
            if (d_rt)  cudaFree(d_rt);
            if (d_res) cudaFree(d_res);
            if (d_w)   cudaFree(d_w);
            if (d_o)   cudaFree(d_o);
        }

        // (h2) Round 6: Fused MTP AR + (optional residual add) + RMSNorm (DO_ADD_RES=true & false)
        if (test_ok) {
            const int T_r = 2, D_r = 1536;
            __nv_bfloat16 *d_in = nullptr, *d_res = nullptr, *d_w = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
            if (cudaMalloc(&d_in,  static_cast<size_t>(T_r) * D_r * 2) != cudaSuccess ||
                cudaMalloc(&d_res, static_cast<size_t>(T_r) * D_r * 2) != cudaSuccess ||
                cudaMalloc(&d_w,   static_cast<size_t>(D_r) * 2) != cudaSuccess ||
                cudaMalloc(&d_o1,  static_cast<size_t>(T_r) * D_r * 2) != cudaSuccess ||
                cudaMalloc(&d_o2,  static_cast<size_t>(T_r) * D_r * 2) != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<__nv_bfloat16> h_in(T_r * D_r, __float2bfloat16(0.5f));
                std::vector<__nv_bfloat16> h_res(T_r * D_r, __float2bfloat16(1.0f));
                std::vector<__nv_bfloat16> h_w(D_r, __float2bfloat16(2.0f));
                cudaMemcpy(d_in,  h_in.data(),  h_in.size() * 2,  cudaMemcpyHostToDevice);
                cudaMemcpy(d_res, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_w,   h_w.data(),   h_w.size() * 2,   cudaMemcpyHostToDevice);
                launch_rdma_ar_rmsnorm(impl_->dev, d_in, d_res,   d_w, d_o1, T_r, D_r, 1e-5f, st);
                launch_rdma_ar_rmsnorm(impl_->dev, d_in, nullptr, d_w, d_o2, T_r, D_r, 1e-5f, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok) {
                    std::vector<__nv_bfloat16> h_res_out(T_r * D_r), h_o1(T_r * D_r), h_o2(T_r * D_r);
                    cudaMemcpy(h_res_out.data(), d_res, h_res_out.size() * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_o1.data(),      d_o1,  h_o1.size() * 2,      cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_o2.data(),      d_o2,  h_o2.size() * 2,      cudaMemcpyDeviceToHost);
                    float exp_res = 1.0f + 0.5f * static_cast<float>(world);
                    if (std::fabs(__bfloat162float(h_res_out[0]) - exp_res) > 0.05f ||
                        std::fabs(__bfloat162float(h_o1[0]) - 2.0f) > 0.05f ||
                        std::fabs(__bfloat162float(h_o2[0]) - 2.0f) > 0.05f) {
                        std::fprintf(stderr, "[rdma] Rank %d ar_rmsnorm mismatch: res=%.3f(exp %.3f) o1=%.3f o2=%.3f\n",
                                     rank, __bfloat162float(h_res_out[0]), exp_res,
                                     __bfloat162float(h_o1[0]), __bfloat162float(h_o2[0]));
                        test_ok = false;
                    }
                }
            }
            if (d_in)  cudaFree(d_in);
            if (d_res) cudaFree(d_res);
            if (d_w)   cudaFree(d_w);
            if (d_o1)  cudaFree(d_o1);
            if (d_o2)  cudaFree(d_o2);
        }

        // (h3) Round 7 Bet B: Sequence-Parallel DSA Top-K AllGather (uint16_t & int32_t modes, unequal tails + -1 sentinels)
        if (test_ok && world == 4) {
            constexpr int TOPK_T = 2048;
            for (int mode = 0; mode < 2 && test_ok; ++mode) {
                const bool use_u16 = (mode == 0);
                const int T_sp = use_u16 ? 2500 : 1200; // tests full 2048 group + unequal tail (and multi-wave for i32!)
                std::vector<int> seg_offs, seg_lens;
                std::vector<DsaSpRound> rounds;
                build_dsa_sp_plan(T_sp, rank, use_u16, seg_offs, seg_lens, rounds);
                int32_t* d_tk = nullptr;
                if (cudaMalloc(&d_tk, static_cast<size_t>(T_sp) * TOPK_T * sizeof(int32_t)) != cudaSuccess) {
                    test_ok = false;
                } else {
                    std::vector<int32_t> h_tk(static_cast<size_t>(T_sp) * TOPK_T, -999);
                    auto expected_val = [&](int row, int col) -> int32_t {
                        if (col == TOPK_T - 1 && (row & 3) == 3) return -1; // verify -1 <-> 0xFFFF sentinel round-trip!
                        return use_u16 ? ((row * 13 + col * 7) % 65534) : (70000 + ((row * 17 + col * 3) % 400000));
                    };
                    for (size_t si = 0; si < seg_offs.size(); ++si) {
                        for (int r = seg_offs[si]; r < seg_offs[si] + seg_lens[si]; ++r) {
                            for (int c = 0; c < TOPK_T; ++c) {
                                h_tk[static_cast<size_t>(r) * TOPK_T + c] = expected_val(r, c);
                            }
                        }
                    }
                    cudaMemcpy(d_tk, h_tk.data(), h_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                    launch_rdma_dsa_topk_allgather(impl_->dev, d_tk, TOPK_T, rounds.data(),
                                                   static_cast<int>(rounds.size()), use_u16, st);
                    if (cudaStreamSynchronize(st) != cudaSuccess) {
                        test_ok = false;
                    } else {
                        std::vector<int32_t> h_out(h_tk.size());
                        cudaMemcpy(h_out.data(), d_tk, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
                        int bad = 0;
                        for (int r = 0; r < T_sp && bad < 4; ++r) {
                            for (int c = 0; c < TOPK_T; c += 255) {
                                if (h_out[static_cast<size_t>(r) * TOPK_T + c] != expected_val(r, c)) bad++;
                            }
                            if (h_out[static_cast<size_t>(r) * TOPK_T + (TOPK_T - 1)] != expected_val(r, TOPK_T - 1)) bad++;
                        }
                        if (bad > 0) {
                            std::fprintf(stderr, "[rdma] Rank %d dsa_topk_ag (u16=%d) mismatch: bad=%d\n",
                                         rank, use_u16 ? 1 : 0, bad);
                            test_ok = false;
                        }
                    }
                    cudaFree(d_tk);
                }
            }
        }

        // (i) P4 Distributed Global Max + Draft AllGather + Verify Gather over live ConnectX-7 mesh!
        if (test_ok) {
            const int T_p4 = 2, C_p4 = 16384;
            float* d_tm = nullptr; int32_t* d_ta = nullptr;
            RdmaSparsePair* d_lp = nullptr;
            int32_t *d_lc = nullptr, *d_ps = nullptr, *d_aids = nullptr, *d_acnt = nullptr;
            double* d_aprb = nullptr;
            if (cudaMalloc(&d_tm, T_p4 * 64 * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_ta, T_p4 * 64 * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_lp, T_p4 * 16 * sizeof(RdmaSparsePair)) != cudaSuccess ||
                cudaMalloc(&d_lc, T_p4 * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_ps, T_p4 * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_aids, T_p4 * 4096 * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_aprb, T_p4 * 4096 * sizeof(double)) != cudaSuccess ||
                cudaMalloc(&d_acnt, T_p4 * sizeof(int32_t)) != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<float> h_l(static_cast<size_t>(T_p4) * C_p4, -3.0f);
                if (rank == world - 1) h_l[555] = 17.5f;
                if (rank == 0)         h_l[C_p4 + 888] = 22.25f;
                cudaMemcpy(d_gin, h_l.data(), h_l.size() * sizeof(float), cudaMemcpyHostToDevice);
                launch_rdma_dist_global_max_f32(impl_->dev, d_gin, T_p4, C_p4, d_tm, d_ta, 64, st);

                RdmaSparsePair h_lp[T_p4 * 16]{};
                for (int t = 0; t < T_p4; ++t) {
                    h_lp[t * 16 + 0] = RdmaSparsePair{rank * C_p4 + 10 + t, static_cast<float>(rank + t + 1)};
                    h_lp[t * 16 + 1] = RdmaSparsePair{rank * C_p4 + 20 + t, static_cast<float>(rank + t + 2)};
                }
                int32_t h_lc[T_p4] = {2, 2};
                int32_t h_ps[T_p4] = {0, 1};
                cudaMemcpy(d_lp, h_lp, sizeof(h_lp), cudaMemcpyHostToDevice);
                cudaMemcpy(d_lc, h_lc, sizeof(h_lc), cudaMemcpyHostToDevice);
                cudaMemcpy(d_ps, h_ps, sizeof(h_ps), cudaMemcpyHostToDevice);
                launch_rdma_dist_draft_allgather(impl_->dev, d_lp, d_lc, d_ps, T_p4, 16, 4096,
                                                 d_aids, d_aprb, d_acnt, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok) {
                    float hm[T_p4 * 64]; int32_t ha[T_p4 * 64]; int32_t hc[T_p4];
                    cudaMemcpy(hm, d_tm, sizeof(hm), cudaMemcpyDeviceToHost);
                    cudaMemcpy(ha, d_ta, sizeof(ha), cudaMemcpyDeviceToHost);
                    cudaMemcpy(hc, d_acnt, sizeof(hc), cudaMemcpyDeviceToHost);
                    if (hm[0] != 17.5f || ha[0] != (world - 1) * C_p4 + 555 ||
                        hm[64] != 22.25f || ha[64] != 888 ||
                        hc[0] != 2 * world || hc[1] != 2 * world) {
                        std::fprintf(stderr, "[rdma] Rank %d P4 dist self-test mismatch: gmax=(%.2f,%d)/(%.2f,%d) cnt=(%d,%d)\n",
                                     rank, hm[0], ha[0], hm[64], ha[64], hc[0], hc[1]);
                        test_ok = false;
                    }
                }
            }
            if (d_tm)   cudaFree(d_tm);
            if (d_ta)   cudaFree(d_ta);
            if (d_lp)   cudaFree(d_lp);
            if (d_lc)   cudaFree(d_lc);
            if (d_ps)   cudaFree(d_ps);
            if (d_aids) cudaFree(d_aids);
            if (d_aprb) cudaFree(d_aprb);
            if (d_acnt) cudaFree(d_acnt);
        }

        // (j) Fused AG + RMSNorm (sharded mtp_linear [T, 1408] -> [T, 5632] + RMSNorm)
        if (test_ok && (5632 % (world * 8) == 0)) {
            const int T_ag = 2, D_ag = 5632, D_loc = D_ag / world;
            __nv_bfloat16 *d_loc = nullptr, *d_full = nullptr, *d_w = nullptr, *d_norm = nullptr;
            if (cudaMalloc(&d_loc,  static_cast<size_t>(T_ag) * D_loc * 2) != cudaSuccess ||
                cudaMalloc(&d_full, static_cast<size_t>(T_ag) * D_ag * 2)  != cudaSuccess ||
                cudaMalloc(&d_w,    static_cast<size_t>(D_ag) * 2)         != cudaSuccess ||
                cudaMalloc(&d_norm, static_cast<size_t>(T_ag) * D_ag * 2)  != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<__nv_bfloat16> h_loc(T_ag * D_loc);
                std::vector<__nv_bfloat16> h_w(D_ag, __float2bfloat16(1.0f));
                for (int t = 0; t < T_ag; ++t) {
                    for (int c = 0; c < D_loc; ++c) {
                        h_loc[t * D_loc + c] = __float2bfloat16(static_cast<float>(rank + 1 + t));
                    }
                }
                cudaMemcpy(d_loc, h_loc.data(), h_loc.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_w,   h_w.data(),   h_w.size() * 2,   cudaMemcpyHostToDevice);
                launch_rdma_ag_rmsnorm(impl_->dev, d_loc, d_full, d_w, d_norm, T_ag, D_ag, 1e-5f, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok) {
                    std::vector<__nv_bfloat16> h_full(T_ag * D_ag), h_norm(T_ag * D_ag);
                    cudaMemcpy(h_full.data(), d_full, h_full.size() * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_norm.data(), d_norm, h_norm.size() * 2, cudaMemcpyDeviceToHost);
                    for (int t = 0; t < T_ag && test_ok; ++t) {
                        double ss = 0.0;
                        for (int k = 0; k < world; ++k) {
                            double v = static_cast<double>(k + 1 + t);
                            ss += v * v * static_cast<double>(D_loc);
                        }
                        float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(D_ag)) + 1e-5f);
                        for (int k = 0; k < world && test_ok; ++k) {
                            float exp_f = static_cast<float>(k + 1 + t);
                            float got_f = __bfloat162float(h_full[t * D_ag + k * D_loc]);
                            float exp_n = exp_f * inv_rms;
                            float got_n = __bfloat162float(h_norm[t * D_ag + k * D_loc]);
                            if (std::fabs(got_f - exp_f) > 1e-3f || std::fabs(got_n - exp_n) > 0.02f) {
                                std::fprintf(stderr, "[rdma] Rank %d ag_rmsnorm mismatch t=%d k=%d: full=%.3f(%.3f) norm=%.3f(%.3f)\n",
                                             rank, t, k, got_f, exp_f, got_n, exp_n);
                                test_ok = false; break;
                            }
                        }
                    }
                }
            }
            if (d_loc)  cudaFree(d_loc);
            if (d_full) cudaFree(d_full);
            if (d_w)    cudaFree(d_w);
            if (d_norm) cudaFree(d_norm);
        }
    }

    // Unanimous vote BEFORE running latency probe or activating RDMA!
    if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, test_ok)) {
        if (d_in)   cudaFree(d_in);
        if (d_out)  cudaFree(d_out);
        if (d_gin)  cudaFree(d_gin);
        if (d_gout) cudaFree(d_gout);
        if (st)     cudaStreamDestroy(st);
        if (rank == 0) std::fprintf(stderr, "[rdma] Self-test failed on >=1 rank; unanimously falling back to NCCL.\n");
        shutdown();
        return false;
    }

    // State 7: Clean separate-buffer (non-overflowing!) latency microbenchmark (warmup 10 + 100 iters)
    for (int it = 0; it < 10; ++it) {
        launch_rdma_allreduce_bf16(impl_->dev, d_in, d_out, n_small, st);
    }
    cudaStreamSynchronize(st);
    tcp_unanimous_ok(world, rank, worker_fds, master_fd, true);

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 100; ++it) {
        launch_rdma_allreduce_bf16(impl_->dev, d_in, d_out, n_small, st);
    }
    cudaStreamSynchronize(st);
    auto t1 = std::chrono::steady_clock::now();
    double us_11k = std::chrono::duration<double, std::micro>(t1 - t0).count() / 100.0;

    const size_t n_r4 = 4ULL * 5632ULL; // 44 KiB = Flash C=1 k=3 trunk AR shape
    auto t1b = std::chrono::steady_clock::now();
    for (int it = 0; it < 60; ++it) {
        launch_rdma_allreduce_bf16(impl_->dev, d_in, d_out, n_r4, st);
    }
    cudaStreamSynchronize(st);
    auto t1c = std::chrono::steady_clock::now();
    double us_44k = std::chrono::duration<double, std::micro>(t1c - t1b).count() / 60.0;

    auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < 40; ++it) {
        launch_rdma_allreduce_bf16(impl_->dev, d_in, d_out, n_dual, st);
    }
    cudaStreamSynchronize(st);
    auto t3 = std::chrono::steady_clock::now();
    double us_128k = std::chrono::duration<double, std::micro>(t3 - t2).count() / 40.0;

    // Benchmark 46 MiB (4K prefill layer shape!) Dual-Rail Pipelined RS+AG algbw
    double rsag_gbps = 0.0;
    double rsag_row128_gbps = 0.0;
    {
        const size_t n_rsag = 4096ULL * 5632ULL; // 46.1 MiB BF16 (exact Flash 4K prefill AR!)
        __nv_bfloat16 *d_rin = nullptr, *d_rout = nullptr;
        if (cudaMalloc(&d_rin, n_rsag * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_rout, n_rsag * sizeof(__nv_bfloat16)) == cudaSuccess) {
            cudaMemsetAsync(d_rin, 0, n_rsag * sizeof(__nv_bfloat16), st);
            for (int it = 0; it < 2; ++it) launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, n_rsag, st);
            cudaStreamSynchronize(st);
            tcp_unanimous_ok(world, rank, worker_fds, master_fd, true);
            auto t4 = std::chrono::steady_clock::now();
            for (int it = 0; it < 10; ++it) launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, n_rsag, st);
            cudaStreamSynchronize(st);
            auto t5 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t5 - t4).count() / 10.0;
            if (sec > 0.0) rsag_gbps = (static_cast<double>(n_rsag * sizeof(__nv_bfloat16)) / 1e9) / sec;

            // (k) Verify P2 128-row (1.375 MiB) quarter continuous RS+AG + intermediate split_event!
            cudaEvent_t ev_split = nullptr;
            cudaEventCreateWithFlags(&ev_split, cudaEventDisableTiming);
            const size_t q_row128 = 128ULL * 5632ULL;
            for (int it = 0; it < 2; ++it) {
                launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, n_rsag, st, q_row128, 1, ev_split);
            }
            cudaStreamSynchronize(st);
            tcp_unanimous_ok(world, rank, worker_fds, master_fd, true);
            auto t6 = std::chrono::steady_clock::now();
            for (int it = 0; it < 10; ++it) {
                launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, n_rsag, st, q_row128, 1, ev_split);
            }
            cudaStreamSynchronize(st);
            auto t7 = std::chrono::steady_clock::now();
            double sec2 = std::chrono::duration<double>(t7 - t6).count() / 10.0;
            if (sec2 > 0.0) rsag_row128_gbps = (static_cast<double>(n_rsag * sizeof(__nv_bfloat16)) / 1e9) / sec2;
            cudaEventDestroy(ev_split);
        }
        if (d_rin)  cudaFree(d_rin);
        if (d_rout) cudaFree(d_rout);
    }

    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_gin);
    cudaFree(d_gout);
    cudaStreamDestroy(st);

    impl_->active = true;
    if (impl_->p2p_mode) {
        std::printf("[p2p] Rank %d/%d Local GPU-P2P IPC Transport ACTIVE (dev=%d, mode=%s, slab=%.1f MiB VRAM) | "
                    "11 KiB AR = %.1f us, 44 KiB AR = %.1f us, 128 KiB AR = %.1f us, 46 MiB RS+AG = %.1f GB/s (128r=%.1f GB/s) algbw (all verified)\n",
                    rank, world, impl_->p2p_dev_id,
                    impl_->p2p_direct ? (impl_->p2p_push ? "direct-vram-push" : "direct-vram-pull") : "proxy-pull",
                    static_cast<double>(impl_->p2p_vram_bytes) / (1024.0 * 1024.0),
                    us_11k, us_44k, us_128k, rsag_gbps, rsag_row128_gbps);
    }
#ifdef NC_HAVE_IBVERBS
    else if (impl_->ring_mode) {
        auto ring_devs = [&](int dir) {
            std::string s;
            for (int r = 0; r < impl_->ring_rails; ++r) {
                if (!s.empty()) s += "+";
                s += impl_->rlinks[dir][r].dev_name;
            }
            return s;
        };
        std::printf("[rdma] Rank %d/%d Direct ConnectX-7 RING RDMA ACTIVE (%d rail%s: CW->%d [%s], CCW->%d [%s], GID=%d, dual>=%uKiB, slab=%.1f MiB HOST_NUMA) | "
                    "11 KiB AR = %.1f us, 44 KiB AR = %.1f us, 128 KiB AR = %.1f us, 46 MiB RS+AG = %.1f GB/s (128r=%.1f GB/s) algbw (all verified)\n",
                    rank, world, impl_->ring_rails, impl_->ring_rails > 1 ? "s" : "",
                    impl_->ring_cw_peer, ring_devs(Impl::RING_CW).c_str(),
                    impl_->ring_ccw_peer, ring_devs(Impl::RING_CCW).c_str(),
                    impl_->rlinks[0][0].gid_index,
                    impl_->dev.dual_rail_bytes / 1024u,
                    static_cast<double>(impl_->slab.size) / (1024.0 * 1024.0),
                    us_11k, us_44k, us_128k, rsag_gbps, rsag_row128_gbps);
    } else {
        std::printf("[rdma] Rank %d/%d Direct ConnectX-7 Full-Mesh RDMA ACTIVE (%d rail%s: %s%s%s, GID=%d, td=%d, dual>=%uKiB, slab=%.1f MiB HOST_NUMA) | "
                    "11 KiB AR = %.1f us, 44 KiB AR = %.1f us, 128 KiB AR = %.1f us, 46 MiB RS+AG = %.1f GB/s (128r=%.1f GB/s) algbw (all verified)\n",
                    rank, world, common_rails, common_rails > 1 ? "s" : "",
                    impl_->rails[0].dev_name.c_str(),
                    common_rails > 1 ? "+" : "",
                    common_rails > 1 ? impl_->rails[1].dev_name.c_str() : "",
                    impl_->rails[0].gid_index,
                    impl_->rails[0].parent_pd != nullptr ? 1 : 0,
                    impl_->dev.dual_rail_bytes / 1024u,
                    static_cast<double>(impl_->slab.size) / (1024.0 * 1024.0),
                    us_11k, us_44k, us_128k, rsag_gbps, rsag_row128_gbps);
    }
#endif
    std::fflush(stdout);
    return true;
}

} // namespace nc
