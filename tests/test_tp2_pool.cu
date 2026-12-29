// Offline only, with inference stopped. Write and verify every KV+index word,
// copying the last logical page to the first across all rank-local layers.
#include "nc_kernels.cuh"
#include <cassert>
#include <fstream>
#include <string>
#include <vector>

__global__ void pattern(unsigned* words, size_t n, size_t stride, size_t pages,
                        unsigned salt, bool readback, unsigned* bad) {
    for (size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x) {
        size_t page=i/stride;
        size_t k=readback && (page%pages==0) ? i+(pages-1)*stride : i;
        unsigned v=unsigned(k)*2654435761u ^ unsigned(k>>32) ^ salt;
        if (!readback) words[i]=v;
        else if (words[i]!=v) atomicExch(bad,1u);
    }
}

int main(int argc,char** argv) {
    if (argc!=3) return 2;
    int pages=std::stoi(argv[1]), rank=std::stoi(argv[2]);
    if ((pages!=12288 && pages!=16384) || (rank!=0 && rank!=1)) return 2;
    std::ifstream f("/proc/meminfo");
    std::string label;
    size_t free_kb=0;
    while (f>>label) if (label=="MemAvailable:") { f>>free_kb;break; }
    if (free_kb<32ull*1024*1024) return 3;
    setenv("NC_TP2_SHARD","1",1);
    NC_CUDA_CHECK(cudaFree(nullptr));
    nc::KvPagePool pool;
    pool.allocate(pages,4,1048576,7-rank);
    assert(pool.attic && pool.table_stride==4096);
    std::vector<uint32_t> host(pool.table_stride);
    for (int i=0;i<pages;i++) {
        auto page=pool.alloc_page();
        assert(page==unsigned(i));
        pool.slot_pages[i%4].push_back(page);
    }
    assert(pool.alloc_page()==UINT32_MAX && pool.verify_invariants());
    for (int slot=0;slot<4;slot++) {
        pool.sync_slot_table(slot,0,nullptr);
        auto& sp=pool.slot_pages[slot];
        NC_CUDA_CHECK(cudaMemcpy(host.data(),pool.slot_table_dev(slot),
                                 sp.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost));
        for (size_t j=0;j<sp.size();j++) assert(host[j]==4*j+slot);
    }
    unsigned *bad,flag=1;
    NC_CUDA_CHECK(cudaMalloc(&bad,sizeof(unsigned)));
    NC_CUDA_CHECK(cudaMemset(bad,0,sizeof(unsigned)));
    for (int pass=0;pass<2;pass++) {
        if (pass) nc::launch_kv_idx_copy_page(pool.kv_base,pool.idx_base,pages,pages-1,0,nullptr,pool.num_layers);
        for (int idx=0;idx<2;idx++) {
            auto ptr=idx ? pool.idx_base : pool.kv_base;
            size_t stride=(idx ? nc::INDEXER_PAGE_BYTES : nc::KV_PAGE_BYTES)/4;
            pattern<<<2048,256>>>(reinterpret_cast<unsigned*>(ptr),stride*pages*pool.num_layers,
                                   stride,pages,0xc0ffeeu+idx,pass!=0,bad);
            NC_CUDA_CHECK(cudaGetLastError());
        }
    }
    // Gather slot 1 (pages 1,5,9,...) into a temporary layer view. Verify
    // every byte, including the indexer's separate scale plane and tail.
    constexpr int count = 383;
    uint8_t* mirror;
    NC_CUDA_CHECK(cudaMalloc(&mirror, count*(nc::KV_PAGE_BYTES+nc::INDEXER_PAGE_BYTES)));
    uint8_t* idx = mirror + count*nc::KV_PAGE_BYTES;
    for (int layer : {0, pool.num_layers-1}) {
        const auto* kv_src = pool.kv_base + size_t(layer)*pages*nc::KV_PAGE_BYTES;
        const auto* ix_src = pool.idx_base + size_t(layer)*pages*nc::INDEXER_PAGE_BYTES;
        nc::gather_tp2_prefix(kv_src, ix_src, pool.slot_table_dev(1), mirror, idx, count, nullptr);
        for (int k=0; k<2; ++k) {
            const size_t bytes = k ? nc::INDEXER_PAGE_BYTES : nc::KV_PAGE_BYTES;
            std::vector<unsigned> words(count*bytes/4);
            NC_CUDA_CHECK(cudaMemcpy(words.data(), k ? idx : mirror, count*bytes, cudaMemcpyDeviceToHost));
            for (size_t j=0; j<words.size(); ++j) {
                const size_t stride = bytes/4;
                const size_t i = (size_t(layer)*pages + 4*(j/stride) + 1)*stride + j%stride;
                assert(words[j] == (unsigned(i)*2654435761u ^ unsigned(i>>32) ^ (0xc0ffeeu+k)));
            }
        }
    }
    NC_CUDA_CHECK(cudaFree(mirror));
    std::printf("PASS rank=%d mirrored scattered prefix and scale planes\n",rank);
    NC_CUDA_CHECK(cudaMemcpy(&flag,bad,sizeof(flag),cudaMemcpyDeviceToHost));
    assert(flag==0);
    pool.inc_ref(0);
    for (int slot=0;slot<4;slot++) pool.release_slot(slot);
    assert(pool.used_page_count()==1 && pool.verify_invariants());
    pool.dec_ref(0);
    assert(pool.free_page_count()==pages && pool.verify_invariants());
    pool.free_all();
    NC_CUDA_CHECK(cudaFree(bad));
    std::printf("PASS rank=%d pages=%d tokens=%d full write/read, copy, tables and release\n",rank,pages,pages*256);
}
