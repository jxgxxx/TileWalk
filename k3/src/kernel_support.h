#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <riscv_vector.h>
#include <sched.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <string>
#include <cstdlib>

extern "C" size_t knowhere_ime_read_vlenb();
extern "C" void knowhere_ime_int8_ip_1x32_k(const int8_t*,const int8_t*,size_t,int32_t*);
extern "C" void knowhere_ime_int8_ip_4x32_k(const int8_t*,const int8_t*,size_t,int32_t*);
inline void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
inline void pin(int cpu=8){
 const char* permit = std::getenv("TILEWALK_K3_PERMIT");
 if (!permit) permit = std::getenv("TILEWALK_AI_PERMIT");
 if (!permit) permit = "/opt/tilewalk/provenance/AI_THREAD_AUTHORIZED";
 require(access(permit,F_OK)==0,
   "K3 worker registration requires an operator-provided permission marker");
 int fd=open("/proc/set_ai_thread",O_WRONLY|O_CLOEXEC);
 require(fd>=0,"K3 worker registration requires write access to the kernel interface");
 auto tid=std::to_string(syscall(SYS_gettid));auto written=write(fd,tid.data(),tid.size());close(fd);
 require(written==ssize_t(tid.size()),"K3 worker registration failed");
 cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu,&s);
 require(sched_setaffinity(0,sizeof(s),&s)==0,"affinity failed");
 require(knowhere_ime_read_vlenb()==128,"expected A100 vlenb=128");}
inline double ns(){return std::chrono::duration<double,std::nano>(
 std::chrono::steady_clock::now().time_since_epoch()).count();}

struct Matrices {
 size_t m,n,d,pd; std::vector<int8_t> q,b,qp,bp,bt;
 Matrices(size_t M,size_t N,size_t D,int pattern=0):m(M),n(N),d(D),pd((D+31)/32*32),
 q(m*pd),b(n*pd){
  require(m&&n&&d&&d<=1536,"invalid shape");
  uint32_t rng=1234567;
  auto value=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
   return int8_t(pattern==1?((rng&1)?-128:127):pattern==2?0:int(rng%255)-127);};
  for(size_t i=0;i<m;i++)for(size_t k=0;k<d;k++)q[i*pd+k]=value();
  for(size_t i=0;i<n;i++)for(size_t k=0;k<d;k++)b[i*pd+k]=value();
  pack();
 }
 void pack(){
  bp.assign((n+31)/32*32*pd,0);qp.assign((m/4)*4*pd,0);bt.assign(pd*n,0);
  for(size_t i=0;i<n;i++)for(size_t k=0;k<pd;k++){
   bp[(i/32)*32*pd+(k/32)*1024+(i%32)*32+k%32]=b[i*pd+k];
   bt[k*n+i]=b[i*pd+k];
  }
  for(size_t i=0;i<(m/4)*4;i++)for(size_t k=0;k<pd;k++)
   qp[(i/4)*4*pd+(k/32)*128+(i%4)*32+k%32]=q[i*pd+k];
 }
 std::vector<int32_t> golden() const{
  std::vector<int32_t> out(m*n);
  for(size_t i=0;i<m;i++)for(size_t j=0;j<n;j++){
   int64_t dot=0;for(size_t k=0;k<d;k++)dot+=int64_t(q[i*pd+k])*b[j*pd+k];
   require(dot>=INT32_MIN&&dot<=INT32_MAX,"int32 overflow");out[i*n+j]=int32_t(dot);
  }return out;
 }
 void run(int method,std::vector<int32_t>& out)const{
  if(method==0){ // Explicit RVV row dot; scalar source is never timed as baseline.
   for(size_t i=0;i<m;i++)for(size_t j=0;j<n;j++){
    int32_t sum=0;
    for(size_t k=0;k<d;){size_t vl=__riscv_vsetvl_e8m1(d-k);
     auto a=__riscv_vle8_v_i8m1(q.data()+i*pd+k,vl);
     auto b0=__riscv_vle8_v_i8m1(b.data()+j*pd+k,vl);
     auto prod=__riscv_vwmul_vv_i16m2(a,b0,vl);
     auto zero=__riscv_vmv_v_x_i32m1(0,1);
     auto red=__riscv_vwredsum_vs_i16m2_i32m1(prod,zero,vl);
     sum+=__riscv_vmv_x_s_i32m1_i32(red);k+=vl;
    }out[i*n+j]=sum;
   }return;
  }
  if(method==4){ // RVV vectorization across candidates with offline-transposed base.
   for(size_t i=0;i<m;i++)for(size_t j=0;j<n;){size_t vl=__riscv_vsetvl_e32m2(n-j);
    auto acc=__riscv_vmv_v_x_i32m2(0,vl);
    for(size_t k=0;k<d;k++){
     auto bytes=__riscv_vle8_v_i8mf2(bt.data()+k*n+j,vl);
     auto wide=__riscv_vsext_vf2_i16m1(bytes,vl);
     acc=__riscv_vwmacc_vx_i32m2(acc,int16_t(q[i*pd+k]),wide,vl);
    }__riscv_vse32_v_i32m2(out.data()+i*n+j,acc,vl);j+=vl;
   }return;
  }
  size_t full=(method==3||(method==2&&m>=16))?(m/4)*4:0;
  alignas(128) int32_t tmp[128];
  for(size_t j=0;j<n;j+=32){size_t rows=std::min(size_t(32),n-j);
   for(size_t i=0;i<full;i+=4){
    knowhere_ime_int8_ip_4x32_k(qp.data()+i*pd,bp.data()+(j/32)*32*pd,pd/32,tmp);
    for(size_t t=0;t<4;t++)std::memcpy(out.data()+(i+t)*n+j,tmp+t*32,rows*4);
   }
   for(size_t i=full;i<m;i++){
    knowhere_ime_int8_ip_1x32_k(q.data()+i*pd,bp.data()+(j/32)*32*pd,pd/32,tmp);
    std::memcpy(out.data()+i*n+j,tmp,rows*4);
   }
  }
 }
};
