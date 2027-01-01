#include <faiss/IndexHNSW.h>
#include <faiss/IndexFlat.h>
#include <faiss/index_io.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <chrono>
#include <omp.h>
using namespace std;
const int d=960;
vector<float> readrows(string filename,int n){
    ifstream f(filename,ios::binary);vector<float> v(size_t(n)*d);
    for(int i=0;i<n;++i){int dim=0;f.read((char*)&dim,4);assert(dim==d);f.read((char*)(v.data()+i*d),4*d);assert(f);}
    for(float a:v)assert(isfinite(a));return v;
}
template<class T>void save(string file,const vector<T>& v){ofstream out(file,ios::binary);out.write((const char*)v.data(),v.size()*sizeof(T));assert(out.good());}
int main(int argc,char** argv){
    assert(argc==2);const int n=stoi(argv[1]);
    string folder="/opt/tilewalk/data/gist/";
    auto v=readrows(folder+"gist_base.clean.fvecs",n);auto queries=readrows(folder+"gist_query.clean.fvecs",1000);
    faiss::IndexHNSWFlat graph(d,16);graph.hnsw.efConstruction=200;graph.verbose=true;
    auto start=chrono::steady_clock::now();cout<<"build "<<n<<" rows "<<omp_get_max_threads()<<" threads"<<endl;
    graph.add(n,v.data());
    cout<<"build_seconds "<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<endl;
    faiss::write_index(&graph,"fp32.faiss");faiss::write_index(&graph,"graph.faiss",faiss::IO_FLAG_SKIP_STORAGE);
    vector<float> dist(5120);vector<faiss::idx_t> truth(5120);
    graph.storage->search(512,queries.data()+488*d,10,dist.data(),truth.data());save("truth.ids",truth);
    vector<_Float16> half(v.size());vector<int8_t> rows(size_t(n)*(d+16));
    for(int i=0;i<n;++i){double norm=0,mx=0;auto p=rows.data()+i*(d+16);
        for(int k=0;k<d;++k){double value=v[i*d+k];half[i*d+k]=value;norm+=value*value;mx=max(mx,abs(value));}
        double scale=mx>0?mx/127.:1.;for(int k=0;k<d;++k)p[k]=int8_t(clamp(round(v[i*d+k]/scale),-127.,127.));
        memcpy(p+d,&scale,8);memcpy(p+d+8,&norm,8);
    }
    save("rerank.fp16",half);save("rows",rows);cout<<"READY"<<endl;
}
