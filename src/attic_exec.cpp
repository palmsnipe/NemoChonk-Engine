// Head only. Open the required lease inside the container, then permanently
// drop to the launcher's host uid/gid before exec. No key crosses exec.
#include "kv_attic.h"
#include <grp.h>
#include <fcntl.h>
#include <sys/prctl.h>
int main(int argc,char** argv) {
    using nc::AtticKV;
    AtticKV::require(argc>=4 && geteuid()==0,"container bootstrap");
    auto uid=std::stoul(argv[1]),gid=std::stoul(argv[2]);
    AtticKV::require(uid>0 && uid<UINT32_MAX && gid>0 && gid<UINT32_MAX,"UID/GID");
    AtticKV loan;
    const int fd=loan.borrow();
    AtticKV::require(setgroups(0,nullptr)==0 && setgid(gid)==0 && setuid(uid)==0 &&
                     geteuid()==uid && getegid()==gid &&
                     prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0)==0,"drop privileges");
    for(int f:{loan.lease,fd}) AtticKV::require(fcntl(f,F_SETFD,0)==0,"pass descriptors");
    auto pair=std::to_string(loan.lease)+":"+std::to_string(fd);
    AtticKV::require(setenv("NC_ATTIC_FDS",pair.c_str(),1)==0,"pass lease");
    execv(argv[3],argv+3);
    std::perror("attic-exec");
    _exit(1);
}
