#include <algorithm>
#include <cassert>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include <cmath>
#include <string>
using namespace std;
using U=uint32_t;
struct Visit {U q,v;uint64_t mask;};
struct Request {U v,weight;};
template<class T> vector<T> readv(string file){
    ifstream in(file,ios::binary|ios::ate);assert(in); size_t n=in.tellg();assert(n%sizeof(T)==0);
    vector<T> x(n/sizeof(T));in.seekg(0);in.read((char*)x.data(),n);assert(in);return x;
}
vector<int> partition(const vector<U>& ids, const vector<vector<float>>& x,mt19937& rng){
    const int d=128,k=16;auto shuffled=ids;shuffle(shuffled.begin(),shuffled.end(),rng);
    vector<vector<float>> centers; for(int i=0;i<k;++i)centers.push_back(x[shuffled[i]]);
    vector<int> labels(10000,-1),num(k);
    for(int it=0;it<30;++it){
        vector<vector<double>> sums(k,vector<double>(d));fill(num.begin(),num.end(),0);int changed=0;
        for(auto q:ids){
            int best=-1;double val=1e300;
            for(int j=0;j<k;++j){double ds=0;for(int m=0;m<d;++m){double a=x[q][m]-centers[j][m];ds+=a*a;}if(ds<val){val=ds;best=j;}}
            changed+=best!=labels[q];labels[q]=best;num[best]++;
            for(int m=0;m<d;++m)sums[best][m]+=x[q][m];
        }
        for(int j=0;j<k;++j)if(num[j])for(int m=0;m<d;++m)centers[j][m]=sums[j][m]/num[j];
        if(!changed)break;
    }
    return labels;
}
int main(){
    ofstream result("shift.csv"),splits("shift_splits.csv");
    result<<"dataset,seed,side,train,budget,policy,layout,Lc,Lw,served,eligible,coverage_pct,served_positive,train_n,test_n,stored_rows\n";
    splits<<"dataset,seed,q,cluster,side,role\n";
    result.precision(12);
    for(string ds:{"sift","turing"}){
        const string prefix="../w2_w1_20261231/W1/inputs/"+ds+"-";
        auto degree=readv<uint8_t>(prefix+"degree.u8");size_t n=degree.size();
        auto random=readv<U>(prefix+"random42.ranking");auto bydegree=readv<U>("../plan/"+ds+"-16-degree.ranking");
        assert(random.size()==n && bydegree.size()==n);
        uint64_t B=ds=="sift"?544258321:1088553873;
        vector<vector<Request>> requests(10000);
        for(string f:{"train","4736","5760","6784","9344"})for(auto [q,v,mask]:readv<Visit>(prefix+f+".bin")){
            assert(q<10000 && v<n && bit_width(mask)<=degree[v]);if(mask)requests[q].push_back({v,U(popcount(mask))});
        }
        vector<U> ids; vector<vector<float>> x(10000,vector<float>(128));
        ifstream input("/opt/tilewalk/replay/inputs/"+ds+"/query.fvecs",ios::binary);
        for(U q=0;q<10000;++q){int d=0;input.read((char*)&d,4);assert(d==128);input.read((char*)x[q].data(),512);assert(input);if(!requests[q].empty())ids.push_back(q);}
        assert(ids.size()==5632);
        for(U seed:{17,29,43}){
            mt19937 rng(seed);auto label=partition(ids,x,rng);vector<vector<U>> clusters(16),sides(2);
            for(auto q:ids)clusters[label[q]].push_back(q);
            sort(clusters.begin(),clusters.end(),[](auto& a,auto& b){return a.size()>b.size();});
            for(auto& c:clusters){auto& side=sides[sides[0].size()>sides[1].size()];side.insert(side.end(),c.begin(),c.end());}
            for(int s=0;s<2;++s){auto& v=sides[s];assert(v.size()>=2432);shuffle(v.begin(),v.end(),rng);
                for(size_t i=0;i<v.size();++i)splits<<ds<<','<<seed<<','<<v[i]<<','<<label[v[i]]<<','<<s<<','<<(i<2048?"train":i<2432?"test":"unused")<<'\n';}
            for(int s=0;s<2;++s){
                vector<U> test(n);uint64_t total=0;
                for(int i=2048;i<2432;++i)for(auto [v,w]:requests[sides[s][i]]){test[v]+=w;total+=w;}
                for(int shifted:{0,1}){
                    vector<U> weight(n),order;uint64_t rc=0,rw=0;
                    for(int i=0;i<2048;++i)for(auto [v,w]:requests[sides[s^shifted][i]])weight[v]+=w;
                    for(auto v:random)if(weight[v]){order.push_back(v);rc+=degree[v];rw+=8*((degree[v]+7)/8);}
                    stable_sort(order.begin(),order.end(),[&](U a,U b){return weight[a]>weight[b];});
                    size_t num=order.size();vector<vector<U>> bins(33);
                    for(U v=0;v<n;++v)if(!weight[v] && degree[v])bins[degree[v]].push_back(v);
                    for(int i=32;i>0;--i)order.insert(order.end(),bins[i].begin(),bins[i].end());
                    uint64_t overhead=4*(n+1)+256,lc=B+overhead+144*rc,lw=B+overhead+144*rw;
                    for(uint64_t b:{2,4,6})for(string policy:{"CAR","Degree","Random"})for(bool padded:{false,true}){
                        if(padded && policy!="CAR")continue;
                        auto& sequence=policy=="CAR"?order:(policy=="Degree"?bydegree:random);
                        size_t left=((b-1)*B-overhead)/144,init=left,pos=0,served=0,positive=0;
                        for(auto v:sequence){size_t cost=padded?8*((degree[v]+7)/8):degree[v];if(!cost||cost>left)continue;
                            left-=cost;served+=test[v];if(weight[v]){pos++;positive+=test[v];}if(left<(padded?8:1))break;}
                        if(policy=="CAR")assert((pos==num)==(b*B>=(padded?lw:lc)));
                        result<<ds<<','<<seed<<','<<s<<','<<(shifted?"shift":"same")<<','<<b<<','<<policy<<','<<(padded?"Whole":"Compact")<<','<<double(lc)/B<<','<<double(lw)/B<<','<<served<<','<<total<<','<<100.*served/total<<','<<positive<<",2048,384,"<<init-left<<'\n';
                    }
                }
            }
            result.flush();splits.flush();cout<<ds<<' '<<seed<<' '<<sides[0].size()<<' '<<sides[1].size()<<endl;
        }
    }
}
