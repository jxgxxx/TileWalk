from pathlib import Path
import subprocess,platform,os
root=Path('/opt/tilewalk')
work=Path(__file__).resolve().parent
online=root/'hnsw-online-pack-20261211'
study=online/'input-layout-study'
source=study/'supplement-20261216'
replay=root/'replay'
build=replay/'build2'
faiss=Path('/opt/faiss')
assert platform.machine()=='riscv64' and b'K3' in Path('/proc/device-tree/model').read_bytes()

def sub(text,anchor,value):
    assert text.count(anchor)==1,anchor
    return text.replace(anchor,value)

def compile_trial():
    kernel=(source/'serving_kernels.inc').read_text()
    stub='struct Scorer final : faiss::DistanceComputer, online_pack::Hook {'
    kernel=sub(kernel,stub,'#include "options.h"\n'+stub+'\n    alignas(128) int8_t padded[128]{};')
    kernel=sub(kernel,'-127.0, 127.0));\n        }\n    }\n\n    int32_t oracle_dot', '''-127.0, 127.0));
        }
        if (native_mode || pair_mode || slab_mode) std::memcpy(padded,query.row(0),base.dimension);
    }

    int32_t oracle_dot''')
    anchor='        if (popularity != nullptr) {'
    kernel=sub(kernel,anchor,'''        if (collect_masks && (trace || training)) {
            uint32_t mask=0;
            for(size_t i=0;i<count;++i) mask|=1u<<slots[i];
            std::fwrite(&node,4,1,collect_masks);
            std::fwrite(&mask,4,1,collect_masks);
        }
        if (slab_mode && slabs.offsets[node]!=slabs.offsets[node+1]) {
            slabs.score(node,slots,count,padded,query.scales[0],query.norms[0],distances);
            if(trace) for(size_t i=0;i<count;++i) record_score(ids[i],distances[i]);
            return;
        }
        if (pair_mode) {
            paired.score(node,slots,count,padded,query.scales[0],query.norms[0],distances);
            if(trace) for(size_t i=0;i<count;++i) record_score(ids[i],distances[i]);
            return;
        }
'''+anchor)
    anchor='            if (compact || budget != nullptr) {'
    kernel=sub(kernel,anchor,'''            if(native_mode) {
                native32(padded,tile,base.dimension/32,dot.data());
            } else if (compact || budget != nullptr) {''')
    anchor='        if (neighborhood_rows != nullptr) {'
    kernel=sub(kernel,anchor,"""        const auto* fused=fused_mode?(neighborhood_rows ? neighborhood_rows+size_t(node)*32*(base.dimension+16) : (vector_replica?replica:tile)):nullptr;
        if(fused && !tile){
            auto* coords=fused+(head_mode?512:0);
            for(size_t i=0;i<count;++i) rows[i]=coords+slots[i]*base.dimension;
        } else if (neighborhood_rows != nullptr) {""")
    kernel=sub(kernel,'            if(native_mode) {','            if(head_mode) tile+=512;\n            if(native_mode) {')
    kernel=sub(kernel,'            if (!pack) {','            if (!pack && !fused) {')
    anchor='        if (method == Method::full_tile_inline || (budget != nullptr && tile != nullptr)) {'
    kernel=sub(kernel,anchor,"""        if(fused){
            recover_vector(fused+(head_mode?0:32*base.dimension),dot.data(),slots,count,
                           query_scale,query_norm,distances,!tile);
        } else if (method == Method::full_tile_inline || (budget != nullptr && tile != nullptr)) {""")
    (work/'trial.inc').write_text(kernel)
    orig=(source/'queue_native.cpp').read_text().replace('"serving_kernels.inc"','"trial.inc"')
    anchor='    std::array<faiss::idx_t, 100> shortlist_ids{};'
    orig=sub(orig,anchor,'''    if(const char* path=std::getenv("MASK_FILE")) {
        collect_masks=std::fopen(path,"wb"); require(collect_masks,"mask file");
    }
    if(native_mode){
        require((full || selected) && !vector_replica && dim<=128,"invalid layout");
        auto& payload=full?tiles.payload:budget.payload;
        convert_native(reinterpret_cast<int8_t*>(payload.data()),payload.size()*128,dim);
    }
    if(fused_mode){
        require(full || selected || neighborhood,"invalid fused layout");
        auto& payload=full?tiles.payload:(neighborhood?neighborhood_rows:budget.payload);
        split_fields(reinterpret_cast<int8_t*>(payload.data()),payload.size()*128,dim,neighborhood||vector_replica);
    }
    if(slab_mode){
        require(method=="rvv_row_inline","unexpected slab mode");
        bytes+=slabs.init(index->hnsw,n,dim,reinterpret_cast<const int8_t*>(scorer.inline_data.data()),bytes);
    }
    if (pair_mode) {
        require(method=="rvv_row_inline", "unexpected pair mode");
        bytes+=paired.init(n,dim,reinterpret_cast<const int8_t*>(scorer.inline_data.data()));
    }
'''+anchor)
    (work/'trial.cpp').write_text(orig)
    flags='-O3 -std=c++20 -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int -march=rv64gcv_zvfhmin -mabi=lp64d -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize -fopenmp'
    objs=[build/f'{name}.o' for name in ('compact_ime','queue_native','replay_scalar','ime_kernel','MinimaxHeap.novec')]
    subprocess.run(['c++','-c','-march=rv64gcv_zvfhmin_xsmtvdotii','-mabi=lp64d',work/'native.S','-o',work/'native.o'],check=True)
    subprocess.run(['c++',*flags.split(),'-I'+str(online),'-I'+str(faiss),'-I'+str(source),work/'trial.cpp',work/'native.o',*objs,faiss/'build-rvv/faiss/libfaiss.a','-lopenblas','-o',work/'trial.new'],check=True)
    (work/'trial.new').replace(work/'trial')
if __name__=='__main__': compile_trial()
