#include <filesystem>
#include <sstream>
#include <cerrno>
#include <cstring>
uint64_t mix(uint64_t hash, uint64_t value);
namespace tw {
struct Stats {uint32_t degree=0,frequency=0,eligible=0,cost=0;};
struct Counts {
    uint64_t served=0, rows=0, local=0, total=0;
    void add(const Expansion& e, bool resident) {
        total+=std::popcount(e.mask);
        if(!e.mask || !resident) return;
        ++local;
        served+=std::popcount(e.mask);
        for(uint64_t m=e.mask;m;m>>=32){
            uint32_t region=m;
            rows+=8*((std::bit_width(region)+7)/8);
        }
    }
};
uint64_t hash_list(const auto& entries){
    uint64_t h=14695981039346656037ULL;
    for(auto v:entries) h=mix(h,v);
    return h;
}
void write_visits(std::ofstream& out, uint32_t q){
    for(auto e:visits){
        out.write(reinterpret_cast<const char*>(&q),4);
        out.write(reinterpret_cast<const char*>(&e.node),4);
        out.write(reinterpret_cast<const char*>(&e.mask),8);
    }
}
void plan(const std::string& g, const std::vector<Stats>& stats, const std::vector<Expansion>& cal, size_t base, size_t stride){
    const size_t n=stats.size();
    const std::string prefix="plan/"+g+"-";

    std::ofstream log(prefix+"admission.csv");
    log<<"graph,budget,variant,policy,seed,members,member_hash,order_hash,layout_hash,base_bytes,cap_bytes,index_bytes,unused_bytes,eligible,served,coverage,fetches,matrix_rows,local_expansions,jaccard_C,added_vs_C,removed_vs_C,saturated,calibration_queries\n";
    std::vector<unsigned> ranking(n);
    std::vector<std::vector<uint8_t>> reference(7);
    const size_t nonempty=std::count_if(stats.begin(),stats.end(),[](auto s){return s.degree>0;});
    std::vector<std::string> policies={"eligible"};
    if(g.ends_with("-16")) policies={"eligible","frequency","density","degree","random42","random43","random44"};
    for(const std::string& policy:policies){
        const int seed=policy.starts_with("random")?std::stoi(policy.substr(6)):42;
        std::iota(ranking.begin(),ranking.end(),0);
        std::shuffle(ranking.begin(),ranking.end(),std::mt19937(seed));
        if(!policy.starts_with("random")) std::stable_sort(ranking.begin(),ranking.end(),[&](unsigned i,unsigned j){
            const auto& a=stats[i]; const auto& b=stats[j];
            if(policy=="degree") return a.degree>b.degree;
            if(policy=="frequency") return a.frequency>b.frequency;
            if(policy=="density") return uint64_t(a.eligible)*std::max(1u,b.cost)>uint64_t(b.eligible)*std::max(1u,a.cost);
            return a.eligible>b.eligible;
        });
        write_array(prefix+policy+".ranking",ranking);
        for(int budget:{4,2,6,3,5,0}){
            const bool principal=policy=="eligible";
            if(!g.ends_with("-16") && budget!=2 && budget!=4) continue;
            if((!principal || g.starts_with("turing")) && budget!=2 && budget!=4 && budget!=6) continue;
            size_t left=budget?((budget-1)*base-4*(n+1)-256)/stride:SIZE_MAX;
            size_t whole_left=left, released=0;
            std::vector<uint8_t> compact(n),whole(n),same(n);
            for(unsigned v:ranking){
                const unsigned d=stats[v].degree;
                if(!d) continue;
                if(d<=left){compact[v]=d;left-=d;}
                const unsigned w=8*((d+7)/8);
                if(principal && w<=whole_left){whole[v]=w;same[v]=d;whole_left-=w;released+=w-d;}
            }
            if(principal) reference[budget]=compact;
            const auto& ref=reference[budget];
            auto emit=[&](std::string tag,const std::vector<uint8_t>& widths){
                size_t count=0,added=0,removed=0,slots=0;
                uint64_t order=14695981039346656037ULL;
                for(unsigned v=0;v<n;++v){
                    if(widths[v]){++count;slots+=widths[v];order=mix(order,v);}
                    added+=widths[v]&&!ref[v];removed+=!widths[v]&&ref[v];
                }
                const size_t bytes=base+4*(n+1)+128*(1+(slots*stride+127)/128);
                require(!budget || bytes<=budget*base,"cap");
                Counts c;
                for(auto e:cal)c.add(e,widths[e.node]);
                const bool vector=tag=="V"||tag=="V32";
                log<<g<<','<<budget<<','<<tag<<','<<policy<<','<<seed<<','<<count<<','<<order<<','<<order<<','<<hash_list(widths)<<','<<base<<',';
                if(budget)log<<budget*base;
                log<<','<<bytes<<',';
                if(budget)log<<budget*base-bytes;
                log<<','<<c.total<<','<<c.served<<','<<std::setprecision(12)<<double(c.served)/c.total<<','<<c.total-c.served<<','<<(vector?0:c.rows)<<','<<c.local<<','<<double(count-added)/(count+removed)<<','<<added<<','<<removed<<','<<(count==nonempty)<<",128\n";
                write_array(prefix+std::to_string(budget)+"-"+tag+".widths",widths);
            };
            emit(principal?"C":policy,compact);
            if(!principal) continue;
            emit("W",whole);emit("V",compact);emit("S",same);
            auto extra=same;
            for(unsigned v:ranking){
                auto d=stats[v].degree;
                if(!same[v] && d<=released){extra[v]=d;released-=d;}
            }
            emit("Cplus",extra);
            if(!budget){
                std::vector<uint8_t> fixed(n,32);
                emit("M32",fixed);emit("V32",fixed);
            }
        }
    }
    require(log.good(),"admission log");
}
}
