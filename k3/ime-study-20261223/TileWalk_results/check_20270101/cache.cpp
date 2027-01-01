#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <ctime>
#include <iostream>
#include <numeric>
#include <random>
#include <sched.h>
#include <vector>
using namespace std;
alignas(4096) uint32_t links[131072];
uint64_t ns(){timespec t;clock_gettime(CLOCK_MONOTONIC_RAW,&t);return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;}
int main(){
    size_t bytes;asm volatile("csrr %0, vlenb":"=r"(bytes));assert(sched_getcpu()==8 && bytes==128);
    mt19937 rng(47);cout<<"cpu,vlenb,repeat,kib,ns_per_load,last\n";
    for(int rep=0;rep<5;rep++)for(int span:{16,24,28,30,32,34,36,40,48,56,60,64,68,72,80,96,128,256}){
        vector<unsigned> x(span*16);iota(x.begin(),x.end(),0);shuffle(x.begin(),x.end(),rng);
        for(int i=0;i<x.size();i++)links[x[i]*16]=x[(i+1)%x.size()]*16;
        unsigned v=0;for(int i=0;i<65536;i++)v=links[v];
        auto start=ns();for(int i=0;i<1048576;i++)v=links[v];auto elapsed=ns()-start;
        cout<<sched_getcpu()<<','<<bytes<<','<<rep<<','<<span<<','<<double(elapsed)/1048576<<','<<v<<'\n';
    }
}
