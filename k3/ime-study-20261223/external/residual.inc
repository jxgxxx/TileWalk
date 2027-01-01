// Store the low and high nibbles for the first and second halves of each vector.
void residual_top(const float* x, const faiss::idx_t* ids, size_t count, const Scorer& scorer,
                  const std::vector<uint8_t>& residual, size_t d, Answer& answer) {
    std::array<std::pair<float, faiss::idx_t>,100> ranked;
    const size_t vl=__riscv_vsetvl_e8mf2(d/2);
    require(vl==d/2, "residual vector width");
    const auto zero=__riscv_vfmv_v_f_f32m1(0,1);
    for (size_t i=0;i<count;++i) {
        const auto id=ids[i];
        require(id>=0 && size_t(id)<residual.size()/(d/2),"candidate id");
        const auto* code=scorer.record(id);
        double scale;
        std::memcpy(&scale,code+d,8);
        const auto bytes=__riscv_vle8_v_u8mf2(residual.data()+size_t(id)*vl,vl);
        auto squared=__riscv_vfmv_v_f_f32m2(0,vl);
        for (size_t part=0;part<2;++part) {
            const auto nibble=part?__riscv_vsrl_vx_u8mf2(bytes,4,vl):__riscv_vand_vx_u8mf2(bytes,15,vl);
            const auto error=__riscv_vsub_vx_i8mf2(__riscv_vreinterpret_v_u8mf2_i8mf2(nibble),7,vl);
            const auto coarse=__riscv_vle8_v_i8mf2(code+part*vl,vl);
            const auto refined=__riscv_vwadd_wv_i16m1(__riscv_vwmul_vx_i16m1(coarse,14,vl),error,vl);
            const auto v=__riscv_vfmul_vf_f32m2(__riscv_vfwcvt_f_x_v_f32m2(refined,vl),float(scale/14.0),vl);
            const auto diff=__riscv_vfsub_vv_f32m2(v,__riscv_vle32_v_f32m2(x+part*vl,vl),vl);
            squared=__riscv_vfadd_vv_f32m2(squared,__riscv_vfmul_vv_f32m2(diff,diff,vl),vl);
        }
        const float dist=__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(squared,zero,vl));
        if(scorer.trace){
            double expected=0;
            const auto* bytes=residual.data()+size_t(id)*vl;
            for(size_t j=0;j<d;++j){
                const int e=int((bytes[j%vl]>>(j<vl?0:4))&15)-7;
                const double diff=x[j]-(double(code[j])+e/14.0)*scale;
                expected+=diff*diff;
            }
            require(std::abs(expected-dist)<1e-5*(1+expected),"residual distance");
        }
        ranked[i]={dist,id};
    }
    std::partial_sort(ranked.begin(),ranked.begin()+kTop,ranked.begin()+count);
    for(size_t i=0;i<kTop;++i){
        answer.distances[i]=ranked[i].first;
        answer.ids[i]=ranked[i].second;
    }
}
