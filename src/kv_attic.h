#pragma once
// One contiguous KV address range. The first 2044 MiB come from the
// authenticated spark-attic service, the rest from CUDA device memory.
// Protocol reference: bertholomus/spark-attic v0.1.9 (src/proto.h).
#include <cuda.h>
#include <cstring>
#include <cstdint>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <fstream>
#include <string>
#include <cstdio>
#include <cstdlib>

namespace nc {
struct AtticKV {
    static constexpr size_t part = 2044ull << 20;
    int lease = -1;
    CUdeviceptr base = 0;
    size_t bytes = 0;
    static void require(bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr,"[attic] required KV allocation failed at %s; refusing RAM fallback\n",what);
            std::exit(EXIT_FAILURE);
        }
    }
    static void check(CUresult r, const char* what) {
        if (r!=CUDA_SUCCESS) {
            const char* err=nullptr;
            cuGetErrorString(r,&err);
            std::fprintf(stderr,"[attic] CUDA %d %s\n",int(r),err ? err : "");
            require(false,what);
        }
    }
    int borrow() {
        sockaddr_un addr{};
        addr.sun_family=AF_UNIX;
        std::snprintf(addr.sun_path,sizeof(addr.sun_path),"/run/spark-attic/attic.sock");
        lease=socket(AF_UNIX,SOCK_SEQPACKET|SOCK_CLOEXEC,0);
        timeval timeout{5,0};
        require(lease>=0 && setsockopt(lease,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout))==0 &&
                connect(lease,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0,"connect");
        std::string key;
        std::ifstream("/etc/spark-attic/key") >> key;
        require(!key.empty() && key.size()<=128 && key.find_first_of("\"\\")==std::string::npos,"key file");
        auto req=std::string("{\"op\":\"alloc\",\"size\":")+std::to_string(part)+",\"key\":\""+key+"\"}";
        require(send(lease,req.data(),req.size(),MSG_NOSIGNAL)==ssize_t(req.size()),"request");
        char reply[2048];
        alignas(cmsghdr) unsigned char ctrl[CMSG_SPACE(sizeof(int))]{};
        iovec io{reply,sizeof(reply)};
        msghdr m{};
        m.msg_iov=&io; m.msg_iovlen=1; m.msg_control=ctrl; m.msg_controllen=sizeof(ctrl);
        require(recvmsg(lease,&m,MSG_CMSG_CLOEXEC)>0 && !(m.msg_flags&(MSG_CTRUNC|MSG_TRUNC)),"reply");
        auto* c=CMSG_FIRSTHDR(&m);
        require(c && c->cmsg_level==SOL_SOCKET && c->cmsg_type==SCM_RIGHTS &&
                c->cmsg_len==CMSG_LEN(sizeof(int)),"allocation descriptor");
        int fd=-1;
        std::memcpy(&fd,CMSG_DATA(c),sizeof(fd));
        return fd;
    }
    uint8_t* allocate(size_t requested) {
        CUdevice dev;
        check(cuCtxGetDevice(&dev),"current device");
        CUmemAllocationProp prop{};
        prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location={CU_MEM_LOCATION_TYPE_DEVICE,dev};
        size_t g=0;
        check(cuMemGetAllocationGranularity(&g,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"granularity");
        require(g && part%g==0 && requested>part,"geometry");
        bytes=(requested+g-1)/g*g;
        int fd=-1;
        if (auto pair=std::getenv("NC_ATTIC_FDS")) {
            require(std::sscanf(pair,"%d:%d",&lease,&fd)==2 && lease>=3 && fd>=3 && fd!=lease,"inherited loan");
            unsetenv("NC_ATTIC_FDS");
        } else {
            fd=borrow();
        }
        CUmemGenericAllocationHandle loan,local;
        auto rc=cuMemImportFromShareableHandle(&loan,reinterpret_cast<void*>(intptr_t(fd)),CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
        close(fd);
        check(rc,"import");
        check(cuMemAddressReserve(&base,bytes,2u<<20,0,0),"reserve");
        check(cuMemMap(base,part,0,loan,0),"map display");
        check(cuMemRelease(loan),"release import handle");
        check(cuMemCreate(&local,bytes-part,&prop,0),"ordinary tail");
        check(cuMemMap(base+part,bytes-part,0,local,0),"map tail");
        check(cuMemRelease(local),"release local handle");
        CUmemAccessDesc access{prop.location,CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        check(cuMemSetAccess(base,bytes,&access,1),"access");
        // Check the address seam and both edges before any KV writes.
        const unsigned pat[]={0x19283746,0x8300e53,0x01234567,0xfedcba98};
        const size_t offsets[]={0,part-4,part,requested-4};
        for(int i=0;i<4;i++) check(cuMemcpyHtoD(base+offsets[i],pat+i,4),"write");
        for(int i=0;i<4;i++) {
            unsigned word;
            check(cuMemcpyDtoH(&word,base+offsets[i],4),"read");
            require(word==pat[i],"boundary check");
        }
        std::printf("[attic] 2044 MiB display KV mapped, boundary checks passed\n");
        return reinterpret_cast<uint8_t*>(base);
    }
    ~AtticKV() {
        cuMemUnmap(base+part,bytes-part);
        cuMemUnmap(base,part);
        cuMemAddressFree(base,bytes);
        close(lease);
    }
};
}
