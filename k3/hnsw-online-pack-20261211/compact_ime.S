/*
 * K3 IME2 signed INT8 M1 x N8/N16/N24 kernel.
 * The IME register sequence follows the existing board M1 x N32 kernel,
 * adapted there from the MIT-licensed llama.cpp SpacemiT implementation.
 * The buffer is K32-major, with N contiguous 32-byte fragments per block.
 */
    .text
    .align 2

    .macro compact_kernel width
    .globl ime_int8_ip_1x\width\()_k
    .type ime_int8_ip_1x\width\()_k, @function
ime_int8_ip_1x\width\()_k:
    vsetvli       t0, zero, e32, m1
    vxor.vv       v12, v12, v12
    beqz          a2, 2f
1:
    vsetvli       t0, zero, e8, m1
    .if \width == 8
    vl2r.v        v4, (a1)
    .else
    vl4r.v        v4, (a1)
    .endif
    .if \width == 24
    addi          t1, a1, 512
    vl2r.v        v8, (t1)
    .endif

    vsetvli       t0, zero, e8, mf4
    vle8.v        v3, (a0)
    vsetvli       t0, zero, e32, m1

    vupack.vv     v24, v4, v5, 1
    .if \width >= 16
    vupack.vv     v26, v6, v7, 1
    .endif
    .if \width == 24
    vupack.vv     v28, v8, v9, 1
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
    .if \width == 24
    vmadot        v20, v3, v28, i8
    .endif
    vmadot        v16, v4, v25, i8
    .if \width >= 16
    vmadot        v18, v4, v27, i8
    .endif
    .if \width == 24
    vmadot        v20, v4, v29, i8
    .endif

    vpack.vv      v24, v16, v18, 2
    vpack.vv      v26, v20, v22, 2
    vpack.vv      v16, v24, v26, 3
    vadd.vv       v12, v12, v16
    addi          a0, a0, 32
    addi          a1, a1, (32 * \width)
    addi          a2, a2, -1
    bnez          a2, 1b
2:
    li            t1, \width
    vsetvli       t0, t1, e32, m1
    vse32.v       v12, (a3)
    ret
    .size ime_int8_ip_1x\width\()_k, .-ime_int8_ip_1x\width\()_k
    .endm

    compact_kernel 8
    compact_kernel 16
    compact_kernel 24

    .section .note.GNU-stack,"",@progbits
