/*
 * K3 IME2 INT8 dot product with direct indexed loads. Four K32 rows fit
 * into each 1024-bit source register as sixteen consecutive 64-bit words.
 * The IME permutation follows the existing llama.cpp-derived K3 kernel.
 */
    .text
    .align 2

    .macro row_offsets destination
    vsetivli      zero, 4, e32, mf2, ta, ma
    vle32.v       v6, (a3)
    addi          a3, a3, 16
    vsetivli      zero, 16, e32, mf2, ta, ma
    vrgather.vv   \destination, v6, v4
    vmul.vx       \destination, \destination, a2
    vadd.vv       \destination, \destination, v5
    .endm

    .macro load_four_rows destination
    # Fill four 32-byte lanes using one contiguous load per candidate.
    vsetivli      zero, 4, e64, m1, tu, mu
    ld            t3, 0(a3)
    add           t3, t3, a6
    vle64.v       \destination, (t3)
    .irp lane,1,2,3
    vsetivli      zero, 4, e64, m1, tu, mu
    ld            t3, (8 * \lane)(a3)
    add           t3, t3, a6
    vle64.v       v13, (t3)
    vsetivli      zero, (4 * (\lane + 1)), e64, m1, tu, mu
    vslideup.vi   \destination, v13, (4 * \lane)
    .endr
    addi          a3, a3, 32
    .endm

    .macro input_kernel width, rowload=0
    .if \rowload
    .globl ime_rowload_1x\width
    .type ime_rowload_1x\width, @function
ime_rowload_1x\width:
    mv            a7, a3
    li            a6, 0
    .else
    .globl ime_indexed_1x\width
    .type ime_indexed_1x\width, @function
ime_indexed_1x\width:
    vsetivli      zero, 16, e32, mf2, ta, ma
    vid.v         v4
    vand.vi       v5, v4, 3
    vsll.vi       v5, v5, 3
    vsrl.vi       v4, v4, 2

    row_offsets   v0
    row_offsets   v1
    .if \width >= 16
    row_offsets   v2
    row_offsets   v13
    .endif
    .if \width >= 24
    row_offsets   v14
    row_offsets   v15
    .endif
    .if \width >= 32
    # The four IME accumulator pairs leave six free offset registers.
    addi          sp, sp, -128
    addi          t2, sp, 64
    row_offsets   v16
    row_offsets   v18
    vse32.v       v16, (sp)
    vse32.v       v18, (t2)
    .endif
    .endif

    srli          a5, a2, 5
    vsetvli       t0, zero, e32, m1, tu, mu
    vxor.vv       v12, v12, v12
1:
    .if \rowload
    mv            a3, a7
    load_four_rows v4
    load_four_rows v5
    .if \width >= 16
    load_four_rows v6
    load_four_rows v7
    .endif
    .if \width >= 24
    load_four_rows v8
    load_four_rows v9
    .endif
    .if \width >= 32
    load_four_rows v10
    load_four_rows v11
    .endif
    addi          a6, a6, 32
    .else
    vsetivli      zero, 16, e64, m1, ta, ma
    vluxei32.v    v4, (a1), v0
    vluxei32.v    v5, (a1), v1
    .if \width >= 16
    vluxei32.v    v6, (a1), v2
    vluxei32.v    v7, (a1), v13
    .endif
    .if \width >= 24
    vluxei32.v    v8, (a1), v14
    vluxei32.v    v9, (a1), v15
    .endif
    .if \width >= 32
    vle32.v       v16, (sp)
    vle32.v       v18, (t2)
    vluxei32.v    v10, (a1), v16
    vluxei32.v    v11, (a1), v18
    .endif
    .endif

    vsetvli       t0, zero, e8, mf4, tu, mu
    vle8.v        v3, (a0)
    vsetvli       t0, zero, e32, m1, tu, mu
    vupack.vv     v24, v4, v5, 1
    .if \width >= 16
    vupack.vv     v26, v6, v7, 1
    .endif
    .if \width >= 24
    vupack.vv     v28, v8, v9, 1
    .endif
    .if \width >= 32
    vupack.vv     v30, v10, v11, 1
    .endif

    vslidedown.vi v4, v3, 4
    vxor.vv       v16, v16, v16
    vxor.vv       v18, v18, v18
    vxor.vv       v20, v20, v20
    vxor.vv       v22, v22, v22
    vmadot        v16, v3, v24, i8
    .if \width >= 16
    vmadot        v18, v3, v26, i8
    .endif
    .if \width >= 24
    vmadot        v20, v3, v28, i8
    .endif
    .if \width >= 32
    vmadot        v22, v3, v30, i8
    .endif
    vmadot        v16, v4, v25, i8
    .if \width >= 16
    vmadot        v18, v4, v27, i8
    .endif
    .if \width >= 24
    vmadot        v20, v4, v29, i8
    .endif
    .if \width >= 32
    vmadot        v22, v4, v31, i8
    .endif

    vpack.vv      v24, v16, v18, 2
    vpack.vv      v26, v20, v22, 2
    vpack.vv      v10, v24, v26, 3
    vadd.vv       v12, v12, v10
    addi          a0, a0, 32
    addi          a1, a1, 32
    addi          a5, a5, -1
    bnez          a5, 1b
    li            t1, \width
    vsetvli       t0, t1, e32, m1, ta, ma
    vse32.v       v12, (a4)
    .if \rowload
    ret
    .size ime_rowload_1x\width, .-ime_rowload_1x\width
    .else
    .if \width >= 32
    addi          sp, sp, 128
    .endif
    ret
    .size ime_indexed_1x\width, .-ime_indexed_1x\width
    .endif
    .endm

    .irp width,8,16,24,32
    input_kernel \width
    input_kernel \width, 1
    .endr

    .section .note.GNU-stack,"",@progbits
