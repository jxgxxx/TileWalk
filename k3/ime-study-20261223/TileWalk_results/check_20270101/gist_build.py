from build import out, study, online, supp, old, replay, flags, libs, subprocess
from pathlib import Path
folder=out/'gist'
folder.mkdir(exist_ok=True)
for file in ['trial.cpp','trial.inc','options.h','replay_prepare.cpp','unified.inc']:
    s=(out/file).read_text()
    s=s.replace('kMaxDimension = 128;', 'kMaxDimension = 960;').replace('padded[128]','padded[1088]').replace('kTrainCount = 2048;','kTrainCount = 488;')
    s=s.replace('(!limit || (limit>=2 && limit<=6))','(limit<=6)')
    s=s.replace('size_t left=limit?((limit-1)*bytes-4*(n+1)-256)/(dim+16):SIZE_MAX;', '''const size_t cap=limit==1?fs::file_size(argv[3]):limit*bytes;
    require(!limit || cap>bytes+4*(n+1)+256,"too small");
    size_t left=limit?(cap-bytes-4*(n+1)-256)/(dim+16):SIZE_MAX;''')
    s=s.replace('bytes<=limit*baseline','bytes<=cap')
    s=s.replace('    if (training) {\n        require(argc == 11','    if (training) {\n        require(argc == 11')
    (folder/file).write_text(s)
origin=(supp/'supplement_assets.inc').read_text()
a=origin.index('    const size_t vl = __riscv_vsetvl_e16m2(dim);')
b=origin.index('    std::partial_sort',a)
(folder/'supplement_assets.inc').write_text(origin[:a]+'''    const auto zero = __riscv_vfmv_v_f_f32m1(0, 1);
    for (size_t i=0;i<count;++i){
        const auto id=ids[i];
        require(id>=0 && size_t(id)<codes.size()/dim,"rerank id");
        float dist=0;
        for(size_t off=0;off<dim;){
            const size_t vl=__riscv_vsetvl_e16m2(dim-off);
            const auto x=__riscv_vle32_v_f32m4(query+off,vl);
            const auto half=__riscv_vle16_v_f16m2(codes.data()+size_t(id)*dim+off,vl);
            const auto value=__riscv_vfwcvt_f_f_v_f32m4(half,vl);
            const auto diff=__riscv_vfsub_vv_f32m4(x,value,vl);
            const auto square=__riscv_vfmul_vv_f32m4(diff,diff,vl);
            dist+=__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(square,zero,vl));
            off+=vl;
        }
        ranked[i]={dist,id};
    }
'''+origin[b:])
asm=(study/'native.S').read_text()
a=asm.index('    vl1r.v v1,(a0)',asm.index('.macro grouped'))
b=asm.index('    .if \\groups == 4',a)
(folder/'native.S').write_text(asm[:a]+'''1:
    vl1r.v v1,(a0)
    addi a0,a0,32
    li t2,0
'''+asm[b:])
subprocess.run(['c++','-c','-march=rv64gcv_zvfhmin_xsmtvdotii','-mabi=lp64d',folder/'native.S','-o',folder/'native.o'],check=True)
objects=[replay/'build2'/f'{name}.o' for name in ('compact_ime','replay_scalar','ime_kernel','MinimaxHeap.novec')]
subprocess.run([*flags,'-I'+str(online),'-I'+str(supp),'-march=rv64gcv_zvfhmin_zicbop','-fno-tree-vectorize','-fno-tree-slp-vectorize',folder/'trial.cpp',folder/'native.o',old/'queue.o',*objects,*libs,'-o',folder/'serve'],check=True)
print('GIST built')
