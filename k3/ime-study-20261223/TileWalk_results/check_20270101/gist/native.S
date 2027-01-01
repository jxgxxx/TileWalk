    .text
    .align 4
    .globl native32
    .type native32,@function
# Each 16-coordinate slice holds consecutive groups of eight neighbors.
# a0 query (128 bytes padded), a1 operand, a2 K32 count, a3 output.
native32:
    vsetvli t0,zero,e32,m2
    vmv.v.i v16,0
    vmv.v.i v18,0
    vmv.v.i v20,0
    vmv.v.i v22,0
    vsetvli t0,zero,e32,m1
    vl1r.v v1,(a0)
    li t2,0
1:
    vl4r.v v4,(a1)
    addi t1,a1,512
    vl4r.v v8,(t1)
    vslidedown.vx v2,v1,t2
    addi t2,t2,4
    vslidedown.vx v3,v1,t2
    addi t2,t2,4
    vmadot v16,v2,v4,i8
    vmadot v18,v2,v5,i8
    vmadot v20,v2,v6,i8
    vmadot v22,v2,v7,i8
    vmadot v16,v3,v8,i8
    vmadot v18,v3,v9,i8
    vmadot v20,v3,v10,i8
    vmadot v22,v3,v11,i8
    addi a1,a1,1024
    addi a2,a2,-1
    bnez a2,1b
    vpack.vv v24,v16,v18,2
    vpack.vv v26,v20,v22,2
    vpack.vv v12,v24,v26,3
    vse32.v v12,(a3)
    ret
    .size native32,.-native32

# Accumulate two dots from four 16-dimension fragments per row, then gather the matching parts.
    .align 4
    .globl folded
    .type folded,@function
folded:
    vsetvli t0,zero,e32,m2
    vmv.v.i v16,0
    vsetvli t0,zero,e32,m1
    vl1r.v v1,(a0)
    vl1r.v v4,(a1)
    addi a1,a1,128
    vslidedown.vi v2,v1,16
    li t1,96
    beq a3,t1,2f
    vl1r.v v5,(a1)
    j 3f
2:
    li t1,16
    vsetvli zero,t1,e32,m1,tu,mu
    vle32.v v5,(a1)
    vsetvli t0,zero,e32,m1
    vmv.v.v v6,v5
    vslideup.vi v5,v6,8
3:
    vmadot v16,v1,v4,i8
    vmadot v16,v2,v5,i8
    la t0,diag
    li t1,8
    vsetvli zero,t1,e32,m1
    vle32.v v6,(t0)
    vrgather.vv v8,v16,v6
    vse32.v v8,(a2)
    ret
    .size folded,.-folded
    .section .rodata
    .align 5
diag: .word 0,9,18,27,4,13,22,31
    .section .note.GNU-stack,"",@progbits
    .text
    .align 4
# For a partial group the high lanes read into the next slice or metadata.
# Only valid slots are used. Last block is protected by allocated guard bytes.
    .macro grouped groups
    .globl slab\groups
    .type slab\groups,@function
slab\groups:
    vsetvli t0,zero,e32,m2
    vmv.v.i v16,0
    vmv.v.i v18,0
    vmv.v.i v20,0
    vmv.v.i v22,0
    vsetvli t0,zero,e32,m1
1:
    vl1r.v v1,(a0)
    addi a0,a0,32
    li t2,0
    .if \groups == 4
    vl4r.v v4,(a1)
    add a1,a1,a4
    vl4r.v v8,(a1)
    .elseif \groups == 3
    vl2r.v v4,(a1)
    addi t1,a1,256
    vl1r.v v6,(t1)
    add a1,a1,a4
    vl2r.v v8,(a1)
    addi t1,a1,256
    vl1r.v v10,(t1)
    .elseif \groups == 2
    vl2r.v v4,(a1)
    add a1,a1,a4
    vl2r.v v8,(a1)
    .else
    vl1r.v v4,(a1)
    add a1,a1,a4
    vl1r.v v8,(a1)
    .endif
    add a1,a1,a4
    vslidedown.vx v2,v1,t2
    addi t2,t2,4
    vslidedown.vx v3,v1,t2
    addi t2,t2,4
    vmadot v16,v2,v4,i8
    .if \groups >= 2
    vmadot v18,v2,v5,i8
    .endif
    .if \groups >= 3
    vmadot v20,v2,v6,i8
    .endif
    .if \groups == 4
    vmadot v22,v2,v7,i8
    .endif
    vmadot v16,v3,v8,i8
    .if \groups >= 2
    vmadot v18,v3,v9,i8
    .endif
    .if \groups >= 3
    vmadot v20,v3,v10,i8
    .endif
    .if \groups == 4
    vmadot v22,v3,v11,i8
    .endif
    addi a2,a2,-1
    bnez a2,1b
    vpack.vv v24,v16,v18,2
    vpack.vv v26,v20,v22,2
    vpack.vv v12,v24,v26,3
    vse32.v v12,(a3)
    ret
    .size slab\groups,.-slab\groups
    .endm
    grouped 1
    grouped 2
    grouped 3
    grouped 4
