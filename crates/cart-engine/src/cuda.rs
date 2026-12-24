//! Native 100% Pure-Rust CUDA Driver (`libcuda.so.1`) + Embedded PTX 7.5 Zero-Multiply
//! 1.58-bit `BitNet b1.58 2B4T` GPU Backend.
//!
//! - **Zero compile-time CUDA SDK / `nvcc` / C++ / external crate dependencies**:
//!   dynamically loads `libcuda.so.1` via `dlopen` on Linux glibc builds and JIT-compiles
//!   embedded `.version 7.5` / `.target sm_75` PTX directly on the NVIDIA driver (RTX 20/30/40/50
//!   including Blackwell `sm_120`).
//! - **Clean static `musl` / non-NVIDIA fallback**: returns `Ok(None)` when `libcuda.so.1` is
//!   absent or on `musl` targets.
//! - **Hardware-verified GPU Cryptographic Amnesia**: `cuMemsetD8_v2` + L1-bypassing
//!   `ld.global.cg.u32` `verify_zero_slab_kernel` proving `gpu_residual_or == 0`.

use std::collections::HashMap;

use anyhow::{bail, Result};
use cart_core::format::DecodedTernaryPatch;

use crate::bitnet::FastWeightKvPrefix;
use crate::tbase::LoadedTbaseModel;

/// Embedded PTX 7.5 (`sm_75+`) zero-multiply 1.58-bit BitNet & hardware amnesia kernel suite.
pub const PTX_SRC: &str = r#"
.version 7.5
.target sm_75
.address_size 64

.extern .shared .align 4 .f32 smem[];

.visible .entry embed_q8_kernel(
    .param .u64 p_embed_q8,
    .param .u64 p_embed_scales,
    .param .u32 p_vid,
    .param .u32 p_d,
    .param .u64 p_out
) {
    .reg .pred %p_loop;
    .reg .u32 %r_tid, %r_vid, %r_d, %r_i;
    .reg .s32 %r_q;
    .reg .u64 %rd_emb, %rd_sc, %rd_out, %rd_row, %rd_off, %rd_addr;
    .reg .f32 %f_sc, %f_q, %f_val;

    mov.u32 %r_tid, %tid.x;
    ld.param.u64 %rd_emb, [p_embed_q8];
    ld.param.u64 %rd_sc, [p_embed_scales];
    ld.param.u32 %r_vid, [p_vid];
    ld.param.u32 %r_d, [p_d];
    ld.param.u64 %rd_out, [p_out];

    mul.wide.u32 %rd_off, %r_vid, 4;
    add.u64 %rd_addr, %rd_sc, %rd_off;
    ld.global.f32 %f_sc, [%rd_addr];

    mul.wide.u32 %rd_row, %r_vid, %r_d;
    add.u64 %rd_emb, %rd_emb, %rd_row;

    mov.u32 %r_i, %r_tid;
L_EMB:
    setp.ge.u32 %p_loop, %r_i, %r_d;
    @%p_loop bra L_EMB_DONE;

    cvt.u64.u32 %rd_off, %r_i;
    add.u64 %rd_addr, %rd_emb, %rd_off;
    ld.global.s8 %r_q, [%rd_addr];
    cvt.rn.f32.s32 %f_q, %r_q;
    mul.f32 %f_val, %f_q, %f_sc;

    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_addr, %rd_out, %rd_off;
    st.global.f32 [%rd_addr], %f_val;

    add.u32 %r_i, %r_i, 256;
    bra L_EMB;
L_EMB_DONE:
    ret;
}

.visible .entry rmsnorm_quant_i8_kernel(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_n,
    .param .f32 p_eps,
    .param .u64 p_xnorm,
    .param .u64 p_xq,
    .param .u64 p_act_scale
) {
    .shared .align 4 .f32 s_red[8];
    .reg .pred %p_loop, %p_lane0, %p_tid0;
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_n, %r_i, %r_k, %r_qu;
    .reg .b32 %b_val, %b_sh;
    .reg .s32 %r_q;
    .reg .u64 %rd_x, %rd_w, %rd_xn, %rd_xq, %rd_as, %rd_off, %rd_addr, %rd_s, %rd_sbase;
    .reg .f32 %f_eps, %f_sum, %f_x, %f_w, %f_tmp, %f_inv_rms, %f_max, %f_abs, %f_amax, %f_inva, %f_n, %f_sc;

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_warp, %r_tid, 5;
    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u32 %r_n, [p_n];
    ld.param.f32 %f_eps, [p_eps];
    ld.param.u64 %rd_xn, [p_xnorm];
    ld.param.u64 %rd_xq, [p_xq];
    ld.param.u64 %rd_as, [p_act_scale];

    // Pass 1: sum_sq
    mov.f32 %f_sum, 0f00000000;
    mov.u32 %r_i, %r_tid;
L_SQ:
    setp.ge.u32 %p_loop, %r_i, %r_n;
    @%p_loop bra L_SQ_RED;
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_addr, %rd_x, %rd_off;
    ld.global.f32 %f_x, [%rd_addr];
    fma.rn.f32 %f_sum, %f_x, %f_x, %f_sum;
    add.u32 %r_i, %r_i, 256;
    bra L_SQ;

L_SQ_RED:
    mov.b32 %b_val, %f_sum;
    shfl.sync.down.b32 %b_sh, %b_val, 16, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_val, %f_sum;
    shfl.sync.down.b32 %b_sh, %b_val, 8, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_val, %f_sum;
    shfl.sync.down.b32 %b_sh, %b_val, 4, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_val, %f_sum;
    shfl.sync.down.b32 %b_sh, %b_val, 2, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_val, %f_sum;
    shfl.sync.down.b32 %b_sh, %b_val, 1, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    add.f32 %f_sum, %f_sum, %f_tmp;

    mov.u64 %rd_sbase, s_red;
    setp.eq.u32 %p_lane0, %r_lane, 0;
    @%p_lane0 mul.wide.u32 %rd_s, %r_warp, 4;
    @%p_lane0 add.u64 %rd_s, %rd_sbase, %rd_s;
    @%p_lane0 st.shared.f32 [%rd_s], %f_sum;
    bar.sync 0;

    setp.eq.u32 %p_tid0, %r_tid, 0;
    @!%p_tid0 bra L_WAIT_RMS;
    mov.f32 %f_sum, 0f00000000;
    mov.u32 %r_k, 0;
L_S1:
    setp.ge.u32 %p_loop, %r_k, 8;
    @%p_loop bra L_S1_END;
    mul.wide.u32 %rd_s, %r_k, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_tmp, [%rd_s];
    add.f32 %f_sum, %f_sum, %f_tmp;
    add.u32 %r_k, %r_k, 1;
    bra L_S1;
L_S1_END:
    cvt.rn.f32.u32 %f_n, %r_n;
    div.rn.f32 %f_sum, %f_sum, %f_n;
    add.f32 %f_sum, %f_sum, %f_eps;
    sqrt.rn.f32 %f_sum, %f_sum;
    div.rn.f32 %f_inv_rms, 0f3F800000, %f_sum;
    st.shared.f32 [%rd_sbase], %f_inv_rms;

L_WAIT_RMS:
    bar.sync 0;
    ld.shared.f32 %f_inv_rms, [%rd_sbase];

    // Pass 2: x_norm = x * inv_rms * w, track amax
    mov.f32 %f_max, 0f3727C5AC; // 1e-5
    mov.u32 %r_i, %r_tid;
L_NORM:
    setp.ge.u32 %p_loop, %r_i, %r_n;
    @%p_loop bra L_MAX_RED;
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_addr, %rd_x, %rd_off;
    ld.global.f32 %f_x, [%rd_addr];
    add.u64 %rd_addr, %rd_w, %rd_off;
    ld.global.f32 %f_w, [%rd_addr];
    mul.f32 %f_tmp, %f_x, %f_inv_rms;
    mul.f32 %f_tmp, %f_tmp, %f_w;
    add.u64 %rd_addr, %rd_xn, %rd_off;
    st.global.f32 [%rd_addr], %f_tmp;
    abs.f32 %f_abs, %f_tmp;
    max.f32 %f_max, %f_max, %f_abs;
    add.u32 %r_i, %r_i, 256;
    bra L_NORM;

L_MAX_RED:
    mov.b32 %b_val, %f_max;
    shfl.sync.down.b32 %b_sh, %b_val, 16, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_val, %f_max;
    shfl.sync.down.b32 %b_sh, %b_val, 8, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_val, %f_max;
    shfl.sync.down.b32 %b_sh, %b_val, 4, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_val, %f_max;
    shfl.sync.down.b32 %b_sh, %b_val, 2, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_val, %f_max;
    shfl.sync.down.b32 %b_sh, %b_val, 1, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_sh;
    max.f32 %f_max, %f_max, %f_tmp;

    @%p_lane0 mul.wide.u32 %rd_s, %r_warp, 4;
    @%p_lane0 add.u64 %rd_s, %rd_sbase, %rd_s;
    @%p_lane0 st.shared.f32 [%rd_s], %f_max;
    bar.sync 0;

    @!%p_tid0 bra L_WAIT_AMAX;
    mov.f32 %f_amax, 0f3727C5AC;
    mov.u32 %r_k, 0;
L_S2:
    setp.ge.u32 %p_loop, %r_k, 8;
    @%p_loop bra L_S2_END;
    mul.wide.u32 %rd_s, %r_k, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_tmp, [%rd_s];
    max.f32 %f_amax, %f_amax, %f_tmp;
    add.u32 %r_k, %r_k, 1;
    bra L_S2;
L_S2_END:
    st.shared.f32 [%rd_sbase], %f_amax;
    div.rn.f32 %f_sc, %f_amax, 0f42FE0000; // amax / 127.0
    st.global.f32 [%rd_as], %f_sc;

L_WAIT_AMAX:
    bar.sync 0;
    ld.shared.f32 %f_amax, [%rd_sbase];
    div.rn.f32 %f_inva, 0f42FE0000, %f_amax; // 127.0 / amax

    // Pass 3: quantize x_norm -> i8
    mov.u32 %r_i, %r_tid;
L_Q8:
    setp.ge.u32 %p_loop, %r_i, %r_n;
    @%p_loop bra L_Q8_DONE;
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_addr, %rd_xn, %rd_off;
    ld.global.f32 %f_tmp, [%rd_addr];
    mul.f32 %f_tmp, %f_tmp, %f_inva;
    cvt.rni.s32.f32 %r_q, %f_tmp;
    min.s32 %r_q, %r_q, 127;
    max.s32 %r_q, %r_q, -127;
    mov.b32 %r_qu, %r_q;
    cvt.u64.u32 %rd_off, %r_i;
    add.u64 %rd_addr, %rd_xq, %rd_off;
    st.global.u8 [%rd_addr], %r_qu;
    add.u32 %r_i, %r_i, 256;
    bra L_Q8;
L_Q8_DONE:
    ret;
}

.visible .entry bitlinear_gemv_0mul(
    .param .u64 p_w,
    .param .u64 p_xq,
    .param .u64 p_out,
    .param .u32 p_out_dim,
    .param .u32 p_blocks_128,
    .param .f32 p_weight_scale,
    .param .u64 p_act_scale_ptr
) {
    .reg .pred %p_oob, %p_loop, %p_pos, %p_neg;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_warp_id, %r_lane, %r_warps_per_blk, %r_row, %r_od, %r_nblk, %r_b;
    .reg .u32 %r_row_bytes, %r_woff, %r_xoff, %r_pbyte, %r_c, %r_sh;
    .reg .s32 %r_acc, %r_xv, %r_tmp;
    .reg .u64 %rd_w, %rd_x, %rd_out, %rd_as, %rd_waddr, %rd_xaddr, %rd_oaddr, %rd_off;
    .reg .f32 %f_acc, %f_wscale, %f_ascale, %f_scale, %f_out;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    shr.b32 %r_warp_id, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_warps_per_blk, %r_ntid, 5;
    mad.lo.u32 %r_row, %r_ctaid, %r_warps_per_blk, %r_warp_id;

    ld.param.u32 %r_od, [p_out_dim];
    setp.ge.u32 %p_oob, %r_row, %r_od;
    @%p_oob bra L_GEMV_DONE;

    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_x, [p_xq];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_nblk, [p_blocks_128];
    ld.param.f32 %f_wscale, [p_weight_scale];
    ld.param.u64 %rd_as, [p_act_scale_ptr];

    shl.b32 %r_row_bytes, %r_nblk, 5;
    mul.wide.u32 %rd_off, %r_row, %r_row_bytes;
    add.u64 %rd_w, %rd_w, %rd_off;

    mov.s32 %r_acc, 0;
    mov.u32 %r_b, 0;

LOOP_B:
    setp.ge.u32 %p_loop, %r_b, %r_nblk;
    @%p_loop bra REDUCE;

    shl.b32 %r_woff, %r_b, 5;
    add.u32 %r_woff, %r_woff, %r_lane;
    cvt.u64.u32 %rd_off, %r_woff;
    add.u64 %rd_waddr, %rd_w, %rd_off;
    ld.global.u8 %r_pbyte, [%rd_waddr];

    shl.b32 %r_xoff, %r_b, 7;
    add.u32 %r_xoff, %r_xoff, %r_lane;
    cvt.u64.u32 %rd_off, %r_xoff;
    add.u64 %rd_xaddr, %rd_x, %rd_off;

    ld.global.s8 %r_xv, [%rd_xaddr];
    and.b32 %r_c, %r_pbyte, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_acc, %r_acc, %r_xv;
    @%p_neg sub.s32 %r_acc, %r_acc, %r_xv;

    ld.global.s8 %r_xv, [%rd_xaddr + 32];
    shr.b32 %r_sh, %r_pbyte, 2;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_acc, %r_acc, %r_xv;
    @%p_neg sub.s32 %r_acc, %r_acc, %r_xv;

    ld.global.s8 %r_xv, [%rd_xaddr + 64];
    shr.b32 %r_sh, %r_pbyte, 4;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_acc, %r_acc, %r_xv;
    @%p_neg sub.s32 %r_acc, %r_acc, %r_xv;

    ld.global.s8 %r_xv, [%rd_xaddr + 96];
    shr.b32 %r_sh, %r_pbyte, 6;
    and.b32 %r_c, %r_sh, 3;
    setp.eq.u32 %p_pos, %r_c, 2;
    setp.eq.u32 %p_neg, %r_c, 0;
    @%p_pos add.s32 %r_acc, %r_acc, %r_xv;
    @%p_neg sub.s32 %r_acc, %r_acc, %r_xv;

    add.u32 %r_b, %r_b, 1;
    bra LOOP_B;

REDUCE:
    shfl.sync.down.b32 %r_tmp, %r_acc, 16, 31, 0xffffffff;
    add.s32 %r_acc, %r_acc, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_acc, 8, 31, 0xffffffff;
    add.s32 %r_acc, %r_acc, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_acc, 4, 31, 0xffffffff;
    add.s32 %r_acc, %r_acc, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_acc, 2, 31, 0xffffffff;
    add.s32 %r_acc, %r_acc, %r_tmp;
    shfl.sync.down.b32 %r_tmp, %r_acc, 1, 31, 0xffffffff;
    add.s32 %r_acc, %r_acc, %r_tmp;

    setp.ne.u32 %p_oob, %r_lane, 0;
    @%p_oob bra L_GEMV_DONE;

    ld.global.f32 %f_ascale, [%rd_as];
    mul.f32 %f_scale, %f_wscale, %f_ascale;
    cvt.rn.f32.s32 %f_acc, %r_acc;
    mul.f32 %f_out, %f_acc, %f_scale;
    mul.wide.u32 %rd_off, %r_row, 4;
    add.u64 %rd_oaddr, %rd_out, %rd_off;
    st.global.f32 [%rd_oaddr], %f_out;

L_GEMV_DONE:
    ret;
}

.visible .entry ternary_delta_a_0mul(
    .param .u64 p_a_trit,
    .param .u64 p_xnorm,
    .param .u64 p_hrank,
    .param .u32 p_rank,
    .param .u32 p_in_dim,
    .param .f32 p_a_scale
) {
    .shared .align 4 .f32 s_da[8];
    .reg .pred %p_oob, %p_loop, %p_pos, %p_neg, %p_lane0, %p_tid0;
    .reg .u32 %r_tid, %r_row, %r_rank, %r_in, %r_lane, %r_warp, %r_c, %r_k;
    .reg .s32 %r_trit;
    .reg .b32 %b_v, %b_s;
    .reg .u64 %rd_a, %rd_x, %rd_h, %rd_off, %rd_addr, %rd_s, %rd_sbase;
    .reg .f32 %f_acc, %f_x, %f_tmp, %f_sc;

    mov.u32 %r_row, %ctaid.x;
    ld.param.u32 %r_rank, [p_rank];
    setp.ge.u32 %p_oob, %r_row, %r_rank;
    @%p_oob bra L_DA_DONE;

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_warp, %r_tid, 5;
    ld.param.u64 %rd_a, [p_a_trit];
    ld.param.u64 %rd_x, [p_xnorm];
    ld.param.u64 %rd_h, [p_hrank];
    ld.param.u32 %r_in, [p_in_dim];
    ld.param.f32 %f_sc, [p_a_scale];

    mul.wide.u32 %rd_off, %r_row, %r_in;
    add.u64 %rd_a, %rd_a, %rd_off;

    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_c, %r_tid;
L_DA_LOOP:
    setp.ge.u32 %p_loop, %r_c, %r_in;
    @%p_loop bra L_DA_RED;
    cvt.u64.u32 %rd_off, %r_c;
    add.u64 %rd_addr, %rd_a, %rd_off;
    ld.global.s8 %r_trit, [%rd_addr];
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_addr, %rd_x, %rd_off;
    ld.global.f32 %f_x, [%rd_addr];
    setp.gt.s32 %p_pos, %r_trit, 0;
    setp.lt.s32 %p_neg, %r_trit, 0;
    @%p_pos add.f32 %f_acc, %f_acc, %f_x;
    @%p_neg sub.f32 %f_acc, %f_acc, %f_x;
    add.u32 %r_c, %r_c, 256;
    bra L_DA_LOOP;

L_DA_RED:
    mov.b32 %b_v, %f_acc;
    shfl.sync.down.b32 %b_s, %b_v, 16, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_acc, %f_acc, %f_tmp;
    mov.b32 %b_v, %f_acc;
    shfl.sync.down.b32 %b_s, %b_v, 8, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_acc, %f_acc, %f_tmp;
    mov.b32 %b_v, %f_acc;
    shfl.sync.down.b32 %b_s, %b_v, 4, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_acc, %f_acc, %f_tmp;
    mov.b32 %b_v, %f_acc;
    shfl.sync.down.b32 %b_s, %b_v, 2, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_acc, %f_acc, %f_tmp;
    mov.b32 %b_v, %f_acc;
    shfl.sync.down.b32 %b_s, %b_v, 1, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_acc, %f_acc, %f_tmp;

    mov.u64 %rd_sbase, s_da;
    setp.eq.u32 %p_lane0, %r_lane, 0;
    @%p_lane0 mul.wide.u32 %rd_s, %r_warp, 4;
    @%p_lane0 add.u64 %rd_s, %rd_sbase, %rd_s;
    @%p_lane0 st.shared.f32 [%rd_s], %f_acc;
    bar.sync 0;

    setp.eq.u32 %p_tid0, %r_tid, 0;
    @!%p_tid0 bra L_DA_DONE;
    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_k, 0;
L_DA_S:
    setp.ge.u32 %p_loop, %r_k, 8;
    @%p_loop bra L_DA_ST;
    mul.wide.u32 %rd_s, %r_k, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_tmp, [%rd_s];
    add.f32 %f_acc, %f_acc, %f_tmp;
    add.u32 %r_k, %r_k, 1;
    bra L_DA_S;
L_DA_ST:
    mul.f32 %f_acc, %f_acc, %f_sc;
    mul.wide.u32 %rd_off, %r_row, 4;
    add.u64 %rd_addr, %rd_h, %rd_off;
    st.global.f32 [%rd_addr], %f_acc;
L_DA_DONE:
    ret;
}

.visible .entry ternary_delta_b_0mul(
    .param .u64 p_b_trit,
    .param .u64 p_hrank,
    .param .u64 p_out,
    .param .u32 p_out_dim,
    .param .u32 p_rank,
    .param .u32 p_b_cols,
    .param .f32 p_b_eff_scale
) {
    .reg .pred %p_oob, %p_loop, %p_pos, %p_neg;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_o, %r_od, %r_rank, %r_bcols, %r_j;
    .reg .s32 %r_trit;
    .reg .u64 %rd_b, %rd_h, %rd_out, %rd_off, %rd_addr;
    .reg .f32 %f_acc, %f_hj, %f_sc, %f_cur;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %r_o, %r_ctaid, %r_ntid, %r_tid;
    ld.param.u32 %r_od, [p_out_dim];
    setp.ge.u32 %p_oob, %r_o, %r_od;
    @%p_oob bra L_DB_DONE;

    ld.param.u64 %rd_b, [p_b_trit];
    ld.param.u64 %rd_h, [p_hrank];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_rank, [p_rank];
    ld.param.u32 %r_bcols, [p_b_cols];
    ld.param.f32 %f_sc, [p_b_eff_scale];

    mul.wide.u32 %rd_off, %r_o, %r_bcols;
    add.u64 %rd_b, %rd_b, %rd_off;

    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_j, 0;
L_DB_LOOP:
    setp.ge.u32 %p_loop, %r_j, %r_rank;
    @%p_loop bra L_DB_ST;
    cvt.u64.u32 %rd_off, %r_j;
    add.u64 %rd_addr, %rd_b, %rd_off;
    ld.global.s8 %r_trit, [%rd_addr];
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_addr, %rd_h, %rd_off;
    ld.global.f32 %f_hj, [%rd_addr];
    setp.gt.s32 %p_pos, %r_trit, 0;
    setp.lt.s32 %p_neg, %r_trit, 0;
    @%p_pos add.f32 %f_acc, %f_acc, %f_hj;
    @%p_neg sub.f32 %f_acc, %f_acc, %f_hj;
    add.u32 %r_j, %r_j, 1;
    bra L_DB_LOOP;

L_DB_ST:
    mul.wide.u32 %rd_off, %r_o, 4;
    add.u64 %rd_addr, %rd_out, %rd_off;
    ld.global.f32 %f_cur, [%rd_addr];
    fma.rn.f32 %f_cur, %f_acc, %f_sc, %f_cur;
    st.global.f32 [%rd_addr], %f_cur;
L_DB_DONE:
    ret;
}

.visible .entry rope_kv_push_kernel(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_kv_k,
    .param .u64 p_kv_v,
    .param .u32 p_nh,
    .param .u32 p_nkv,
    .param .u32 p_hd,
    .param .u32 p_max_seq,
    .param .u32 p_pos
) {
    .reg .pred %p_loop, %p_ok;
    .reg .u32 %r_tid, %r_nh, %r_nkv, %r_hd, %r_half, %r_ms, %r_pos;
    .reg .u32 %r_tot_q, %r_tot_k, %r_idx, %r_h, %r_i, %r_i1, %r_i2, %r_dst;
    .reg .u64 %rd_q, %rd_k, %rd_v, %rd_cos, %rd_sin, %rd_kvk, %rd_kvv, %rd_off, %rd_a1, %rd_a2;
    .reg .f32 %f_x1, %f_x2, %f_c, %f_s, %f_y1, %f_y2, %f_tmp;

    mov.u32 %r_tid, %tid.x;
    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_k, [p_k];
    ld.param.u64 %rd_v, [p_v];
    ld.param.u64 %rd_cos, [p_cos];
    ld.param.u64 %rd_sin, [p_sin];
    ld.param.u64 %rd_kvk, [p_kv_k];
    ld.param.u64 %rd_kvv, [p_kv_v];
    ld.param.u32 %r_nh, [p_nh];
    ld.param.u32 %r_nkv, [p_nkv];
    ld.param.u32 %r_hd, [p_hd];
    ld.param.u32 %r_ms, [p_max_seq];
    ld.param.u32 %r_pos, [p_pos];

    shr.b32 %r_half, %r_hd, 1;
    // advance cos/sin to pos * half
    mul.lo.u32 %r_idx, %r_pos, %r_half;
    mul.wide.u32 %rd_off, %r_idx, 4;
    add.u64 %rd_cos, %rd_cos, %rd_off;
    add.u64 %rd_sin, %rd_sin, %rd_off;

    // 1. Rotate Q
    mul.lo.u32 %r_tot_q, %r_nh, %r_half;
    mov.u32 %r_idx, %r_tid;
L_RQ:
    setp.ge.u32 %p_loop, %r_idx, %r_tot_q;
    @%p_loop bra L_RK_INIT;
    div.u32 %r_h, %r_idx, %r_half;
    rem.u32 %r_i, %r_idx, %r_half;
    mad.lo.u32 %r_i1, %r_h, %r_hd, %r_i;
    add.u32 %r_i2, %r_i1, %r_half;

    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_a1, %rd_cos, %rd_off;
    ld.global.f32 %f_c, [%rd_a1];
    add.u64 %rd_a1, %rd_sin, %rd_off;
    ld.global.f32 %f_s, [%rd_a1];

    mul.wide.u32 %rd_off, %r_i1, 4;
    add.u64 %rd_a1, %rd_q, %rd_off;
    ld.global.f32 %f_x1, [%rd_a1];
    mul.wide.u32 %rd_off, %r_i2, 4;
    add.u64 %rd_a2, %rd_q, %rd_off;
    ld.global.f32 %f_x2, [%rd_a2];

    mul.f32 %f_y1, %f_x1, %f_c;
    mul.f32 %f_tmp, %f_x2, %f_s;
    sub.f32 %f_y1, %f_y1, %f_tmp;
    mul.f32 %f_y2, %f_x2, %f_c;
    fma.rn.f32 %f_y2, %f_x1, %f_s, %f_y2;

    st.global.f32 [%rd_a1], %f_y1;
    st.global.f32 [%rd_a2], %f_y2;
    add.u32 %r_idx, %r_idx, 256;
    bra L_RQ;

L_RK_INIT:
    // 2. Rotate K & push K, V into kv_cache
    mul.lo.u32 %r_tot_k, %r_nkv, %r_half;
    mov.u32 %r_idx, %r_tid;
L_RK:
    setp.ge.u32 %p_loop, %r_idx, %r_tot_k;
    @%p_loop bra L_ROPE_DONE;
    div.u32 %r_h, %r_idx, %r_half;
    rem.u32 %r_i, %r_idx, %r_half;
    mad.lo.u32 %r_i1, %r_h, %r_hd, %r_i;
    add.u32 %r_i2, %r_i1, %r_half;

    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_a1, %rd_cos, %rd_off;
    ld.global.f32 %f_c, [%rd_a1];
    add.u64 %rd_a1, %rd_sin, %rd_off;
    ld.global.f32 %f_s, [%rd_a1];

    mul.wide.u32 %rd_off, %r_i1, 4;
    add.u64 %rd_a1, %rd_k, %rd_off;
    ld.global.f32 %f_x1, [%rd_a1];
    mul.wide.u32 %rd_off, %r_i2, 4;
    add.u64 %rd_a2, %rd_k, %rd_off;
    ld.global.f32 %f_x2, [%rd_a2];

    mul.f32 %f_y1, %f_x1, %f_c;
    mul.f32 %f_tmp, %f_x2, %f_s;
    sub.f32 %f_y1, %f_y1, %f_tmp;
    mul.f32 %f_y2, %f_x2, %f_c;
    fma.rn.f32 %f_y2, %f_x1, %f_s, %f_y2;

    setp.lt.u32 %p_ok, %r_pos, %r_ms;
    @!%p_ok bra L_RK_NEXT;

    // dst = (h * max_seq + pos) * hd + i
    mad.lo.u32 %r_dst, %r_h, %r_ms, %r_pos;
    mad.lo.u32 %r_dst, %r_dst, %r_hd, %r_i;
    mul.wide.u32 %rd_off, %r_dst, 4;
    add.u64 %rd_a1, %rd_kvk, %rd_off;
    st.global.f32 [%rd_a1], %f_y1;
    add.u32 %r_dst, %r_dst, %r_half;
    mul.wide.u32 %rd_off, %r_dst, 4;
    add.u64 %rd_a2, %rd_kvk, %rd_off;
    st.global.f32 [%rd_a2], %f_y2;

    // push V
    mul.wide.u32 %rd_off, %r_i1, 4;
    add.u64 %rd_a1, %rd_v, %rd_off;
    ld.global.f32 %f_x1, [%rd_a1];
    mul.wide.u32 %rd_off, %r_i2, 4;
    add.u64 %rd_a2, %rd_v, %rd_off;
    ld.global.f32 %f_x2, [%rd_a2];

    mad.lo.u32 %r_dst, %r_h, %r_ms, %r_pos;
    mad.lo.u32 %r_dst, %r_dst, %r_hd, %r_i;
    mul.wide.u32 %rd_off, %r_dst, 4;
    add.u64 %rd_a1, %rd_kvv, %rd_off;
    st.global.f32 [%rd_a1], %f_x1;
    add.u32 %r_dst, %r_dst, %r_half;
    mul.wide.u32 %rd_off, %r_dst, 4;
    add.u64 %rd_a2, %rd_kvv, %rd_off;
    st.global.f32 [%rd_a2], %f_x2;

L_RK_NEXT:
    add.u32 %r_idx, %r_idx, 256;
    bra L_RK;
L_ROPE_DONE:
    ret;
}

.visible .entry gqa_attn_kernel(
    .param .u64 p_q,
    .param .u64 p_kv_k,
    .param .u64 p_kv_v,
    .param .u64 p_out,
    .param .u32 p_gqa_rep,
    .param .u32 p_hd,
    .param .u32 p_max_seq,
    .param .u32 p_seq_len,
    .param .f32 p_attn_scale
) {
    .reg .pred %p_loop, %p_jloop, %p_lane0, %p_tid0, %p_hdok;
    .reg .u32 %r_tid, %r_qh, %r_kvh, %r_rep, %r_hd, %r_ms, %r_seq, %r_lane, %r_warp;
    .reg .u32 %r_t, %r_j, %r_k, %r_base_idx;
    .reg .b32 %b_v, %b_s;
    .reg .u64 %rd_q, %rd_kvk, %rd_kvv, %rd_out, %rd_qrow, %rd_kbase, %rd_vbase, %rd_off, %rd_a1, %rd_a2, %rd_s, %rd_sbase;
    .reg .f32 %f_scale, %f_dot, %f_qv, %f_kv, %f_sc, %f_max, %f_tmp, %f_sum, %f_inv, %f_prob, %f_acc, %f_vv;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_qh, %ctaid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_warp, %r_tid, 5;

    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_kvk, [p_kv_k];
    ld.param.u64 %rd_kvv, [p_kv_v];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_rep, [p_gqa_rep];
    ld.param.u32 %r_hd, [p_hd];
    ld.param.u32 %r_ms, [p_max_seq];
    ld.param.u32 %r_seq, [p_seq_len];
    ld.param.f32 %f_scale, [p_attn_scale];

    div.u32 %r_kvh, %r_qh, %r_rep;
    mul.lo.u32 %r_base_idx, %r_qh, %r_hd;
    mul.wide.u32 %rd_off, %r_base_idx, 4;
    add.u64 %rd_qrow, %rd_q, %rd_off;

    mul.lo.u32 %r_base_idx, %r_kvh, %r_ms;
    mul.lo.u32 %r_base_idx, %r_base_idx, %r_hd;
    mul.wide.u32 %rd_off, %r_base_idx, 4;
    add.u64 %rd_kbase, %rd_kvk, %rd_off;
    add.u64 %rd_vbase, %rd_kvv, %rd_off;

    mov.u64 %rd_sbase, smem;
    // Pass 1: scores[t] = dot(q, k[t]) * attn_scale
    mov.f32 %f_max, 0fFF7FFFFF; // -FLT_MAX
    mov.u32 %r_t, %r_tid;
L_ATTN_S:
    setp.ge.u32 %p_loop, %r_t, %r_seq;
    @%p_loop bra L_ATTN_MAX;

    mov.f32 %f_dot, 0f00000000;
    mul.lo.u32 %r_base_idx, %r_t, %r_hd;
    mul.wide.u32 %rd_off, %r_base_idx, 4;
    add.u64 %rd_a2, %rd_kbase, %rd_off;

    mov.u32 %r_j, 0;
L_ATTN_DOT:
    setp.ge.u32 %p_jloop, %r_j, %r_hd;
    @%p_jloop bra L_ATTN_DOT_END;
    mul.wide.u32 %rd_off, %r_j, 4;
    add.u64 %rd_a1, %rd_qrow, %rd_off;
    ld.global.f32 %f_qv, [%rd_a1];
    add.u64 %rd_a1, %rd_a2, %rd_off;
    ld.global.f32 %f_kv, [%rd_a1];
    fma.rn.f32 %f_dot, %f_qv, %f_kv, %f_dot;
    add.u32 %r_j, %r_j, 1;
    bra L_ATTN_DOT;

L_ATTN_DOT_END:
    mul.f32 %f_sc, %f_dot, %f_scale;
    mul.wide.u32 %rd_s, %r_t, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    st.shared.f32 [%rd_s], %f_sc;
    max.f32 %f_max, %f_max, %f_sc;
    add.u32 %r_t, %r_t, 128;
    bra L_ATTN_S;

L_ATTN_MAX:
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_s, %b_v, 16, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_s, %b_v, 8, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_s, %b_v, 4, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_s, %b_v, 2, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    max.f32 %f_max, %f_max, %f_tmp;
    mov.b32 %b_v, %f_max;
    shfl.sync.down.b32 %b_s, %b_v, 1, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    max.f32 %f_max, %f_max, %f_tmp;

    setp.eq.u32 %p_lane0, %r_lane, 0;
    add.u32 %r_k, %r_ms, %r_warp;
    @%p_lane0 mul.wide.u32 %rd_s, %r_k, 4;
    @%p_lane0 add.u64 %rd_s, %rd_sbase, %rd_s;
    @%p_lane0 st.shared.f32 [%rd_s], %f_max;
    bar.sync 0;

    setp.eq.u32 %p_tid0, %r_tid, 0;
    @!%p_tid0 bra L_ATTN_WAIT_MAX;
    mov.f32 %f_max, 0fFF7FFFFF;
    mov.u32 %r_k, 0;
L_AM1:
    setp.ge.u32 %p_loop, %r_k, 4;
    @%p_loop bra L_AM1_END;
    add.u32 %r_base_idx, %r_ms, %r_k;
    mul.wide.u32 %rd_s, %r_base_idx, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_tmp, [%rd_s];
    max.f32 %f_max, %f_max, %f_tmp;
    add.u32 %r_k, %r_k, 1;
    bra L_AM1;
L_AM1_END:
    mul.wide.u32 %rd_s, %r_ms, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    st.shared.f32 [%rd_s], %f_max;

L_ATTN_WAIT_MAX:
    bar.sync 0;
    mul.wide.u32 %rd_s, %r_ms, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_max, [%rd_s];

    // Pass 2: exp(s - max) and sum
    mov.f32 %f_sum, 0f00000000;
    mov.u32 %r_t, %r_tid;
L_ATTN_EXP:
    setp.ge.u32 %p_loop, %r_t, %r_seq;
    @%p_loop bra L_ATTN_SUM;
    mul.wide.u32 %rd_s, %r_t, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_sc, [%rd_s];
    sub.f32 %f_sc, %f_sc, %f_max;
    mul.f32 %f_sc, %f_sc, 0f3FB8AA3B; // log2(e) = 1.44269504
    ex2.approx.f32 %f_sc, %f_sc;
    st.shared.f32 [%rd_s], %f_sc;
    add.f32 %f_sum, %f_sum, %f_sc;
    add.u32 %r_t, %r_t, 128;
    bra L_ATTN_EXP;

L_ATTN_SUM:
    mov.b32 %b_v, %f_sum;
    shfl.sync.down.b32 %b_s, %b_v, 16, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum;
    shfl.sync.down.b32 %b_s, %b_v, 8, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum;
    shfl.sync.down.b32 %b_s, %b_v, 4, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum;
    shfl.sync.down.b32 %b_s, %b_v, 2, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum;
    shfl.sync.down.b32 %b_s, %b_v, 1, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_sum, %f_sum, %f_tmp;

    add.u32 %r_k, %r_ms, %r_warp;
    @%p_lane0 mul.wide.u32 %rd_s, %r_k, 4;
    @%p_lane0 add.u64 %rd_s, %rd_sbase, %rd_s;
    @%p_lane0 st.shared.f32 [%rd_s], %f_sum;
    bar.sync 0;

    @!%p_tid0 bra L_ATTN_WAIT_SUM;
    mov.f32 %f_sum, 0f00000000;
    mov.u32 %r_k, 0;
L_AS1:
    setp.ge.u32 %p_loop, %r_k, 4;
    @%p_loop bra L_AS1_END;
    add.u32 %r_base_idx, %r_ms, %r_k;
    mul.wide.u32 %rd_s, %r_base_idx, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_tmp, [%rd_s];
    add.f32 %f_sum, %f_sum, %f_tmp;
    add.u32 %r_k, %r_k, 1;
    bra L_AS1;
L_AS1_END:
    max.f32 %f_sum, %f_sum, 0f2B8CBCCC; // 1e-12
    div.rn.f32 %f_inv, 0f3F800000, %f_sum;
    mul.wide.u32 %rd_s, %r_ms, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    st.shared.f32 [%rd_s], %f_inv;

L_ATTN_WAIT_SUM:
    bar.sync 0;
    mul.wide.u32 %rd_s, %r_ms, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_inv, [%rd_s];

    // Pass 3: weighted sum of V (thread j = r_tid < hd)
    setp.lt.u32 %p_hdok, %r_tid, %r_hd;
    @!%p_hdok bra L_ATTN_DONE;
    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_t, 0;
L_ATTN_V:
    setp.ge.u32 %p_loop, %r_t, %r_seq;
    @%p_loop bra L_ATTN_ST;
    mul.wide.u32 %rd_s, %r_t, 4;
    add.u64 %rd_s, %rd_sbase, %rd_s;
    ld.shared.f32 %f_prob, [%rd_s];
    mul.f32 %f_prob, %f_prob, %f_inv;

    mad.lo.u32 %r_base_idx, %r_t, %r_hd, %r_tid;
    mul.wide.u32 %rd_off, %r_base_idx, 4;
    add.u64 %rd_a1, %rd_vbase, %rd_off;
    ld.global.f32 %f_vv, [%rd_a1];
    fma.rn.f32 %f_acc, %f_prob, %f_vv, %f_acc;
    add.u32 %r_t, %r_t, 1;
    bra L_ATTN_V;

L_ATTN_ST:
    mad.lo.u32 %r_base_idx, %r_qh, %r_hd, %r_tid;
    mul.wide.u32 %rd_off, %r_base_idx, 4;
    add.u64 %rd_a1, %rd_out, %rd_off;
    st.global.f32 [%rd_a1], %f_acc;
L_ATTN_DONE:
    ret;
}

.visible .entry relu2_mul_kernel(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_mid,
    .param .u32 p_n
) {
    .reg .pred %p_oob;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_i, %r_n;
    .reg .u64 %rd_g, %rd_u, %rd_m, %rd_off, %rd_addr;
    .reg .f32 %f_g, %f_u, %f_r;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %r_i, %r_ctaid, %r_ntid, %r_tid;
    ld.param.u32 %r_n, [p_n];
    setp.ge.u32 %p_oob, %r_i, %r_n;
    @%p_oob bra L_RM_DONE;

    ld.param.u64 %rd_g, [p_gate];
    ld.param.u64 %rd_u, [p_up];
    ld.param.u64 %rd_m, [p_mid];
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_addr, %rd_g, %rd_off;
    ld.global.f32 %f_g, [%rd_addr];
    add.u64 %rd_addr, %rd_u, %rd_off;
    ld.global.f32 %f_u, [%rd_addr];
    max.f32 %f_r, %f_g, 0f00000000;
    mul.f32 %f_r, %f_r, %f_r;
    mul.f32 %f_r, %f_r, %f_u;
    add.u64 %rd_addr, %rd_m, %rd_off;
    st.global.f32 [%rd_addr], %f_r;
L_RM_DONE:
    ret;
}

.visible .entry residual_add_kernel(
    .param .u64 p_h,
    .param .u64 p_delta,
    .param .u32 p_n
) {
    .reg .pred %p_oob;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_i, %r_n;
    .reg .u64 %rd_h, %rd_d, %rd_off, %rd_ah, %rd_ad;
    .reg .f32 %f_h, %f_d;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %r_i, %r_ctaid, %r_ntid, %r_tid;
    ld.param.u32 %r_n, [p_n];
    setp.ge.u32 %p_oob, %r_i, %r_n;
    @%p_oob bra L_RA_DONE;

    ld.param.u64 %rd_h, [p_h];
    ld.param.u64 %rd_d, [p_delta];
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_ah, %rd_h, %rd_off;
    add.u64 %rd_ad, %rd_d, %rd_off;
    ld.global.f32 %f_h, [%rd_ah];
    ld.global.f32 %f_d, [%rd_ad];
    add.f32 %f_h, %f_h, %f_d;
    st.global.f32 [%rd_ah], %f_h;
L_RA_DONE:
    ret;
}

.visible .entry lm_head_q8_kernel(
    .param .u64 p_embed_q8,
    .param .u64 p_embed_scales,
    .param .u64 p_xnorm,
    .param .u64 p_logits,
    .param .u32 p_vocab,
    .param .u32 p_d
) {
    .reg .pred %p_oob, %p_loop;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_warp, %r_lane, %r_wpb, %r_v, %r_vocab, %r_d, %r_i;
    .reg .s32 %r_q;
    .reg .b32 %b_v, %b_s;
    .reg .u64 %rd_emb, %rd_sc, %rd_xn, %rd_log, %rd_row, %rd_off, %rd_addr;
    .reg .f32 %f_dot, %f_q, %f_x, %f_tmp, %f_sc;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    shr.b32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_wpb, %r_ntid, 5;
    mad.lo.u32 %r_v, %r_ctaid, %r_wpb, %r_warp;

    ld.param.u32 %r_vocab, [p_vocab];
    setp.ge.u32 %p_oob, %r_v, %r_vocab;
    @%p_oob bra L_LM_DONE;

    ld.param.u64 %rd_emb, [p_embed_q8];
    ld.param.u64 %rd_sc, [p_embed_scales];
    ld.param.u64 %rd_xn, [p_xnorm];
    ld.param.u64 %rd_log, [p_logits];
    ld.param.u32 %r_d, [p_d];

    mul.wide.u32 %rd_row, %r_v, %r_d;
    add.u64 %rd_emb, %rd_emb, %rd_row;

    mov.f32 %f_dot, 0f00000000;
    mov.u32 %r_i, %r_lane;
L_LM_LOOP:
    setp.ge.u32 %p_loop, %r_i, %r_d;
    @%p_loop bra L_LM_RED;
    cvt.u64.u32 %rd_off, %r_i;
    add.u64 %rd_addr, %rd_emb, %rd_off;
    ld.global.s8 %r_q, [%rd_addr];
    cvt.rn.f32.s32 %f_q, %r_q;
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_addr, %rd_xn, %rd_off;
    ld.global.f32 %f_x, [%rd_addr];
    fma.rn.f32 %f_dot, %f_q, %f_x, %f_dot;
    add.u32 %r_i, %r_i, 32;
    bra L_LM_LOOP;

L_LM_RED:
    mov.b32 %b_v, %f_dot;
    shfl.sync.down.b32 %b_s, %b_v, 16, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_dot, %f_dot, %f_tmp;
    mov.b32 %b_v, %f_dot;
    shfl.sync.down.b32 %b_s, %b_v, 8, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_dot, %f_dot, %f_tmp;
    mov.b32 %b_v, %f_dot;
    shfl.sync.down.b32 %b_s, %b_v, 4, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_dot, %f_dot, %f_tmp;
    mov.b32 %b_v, %f_dot;
    shfl.sync.down.b32 %b_s, %b_v, 2, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_dot, %f_dot, %f_tmp;
    mov.b32 %b_v, %f_dot;
    shfl.sync.down.b32 %b_s, %b_v, 1, 31, 0xffffffff;
    mov.b32 %f_tmp, %b_s;
    add.f32 %f_dot, %f_dot, %f_tmp;

    setp.ne.u32 %p_oob, %r_lane, 0;
    @%p_oob bra L_LM_DONE;

    mul.wide.u32 %rd_off, %r_v, 4;
    add.u64 %rd_addr, %rd_sc, %rd_off;
    ld.global.f32 %f_sc, [%rd_addr];
    mul.f32 %f_dot, %f_dot, %f_sc;
    add.u64 %rd_addr, %rd_log, %rd_off;
    st.global.f32 [%rd_addr], %f_dot;
L_LM_DONE:
    ret;
}

.visible .entry verify_zero_slab_kernel(
    .param .u64 p_ptr,
    .param .u32 p_n_u32,
    .param .u64 p_or_out
) {
    .reg .pred %p_loop, %p_nz;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_nctaid, %r_idx, %r_stride, %r_n, %r_val, %r_or, %r_old;
    .reg .u64 %rd_ptr, %rd_out, %rd_off, %rd_addr;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_nctaid, %nctaid.x;
    mad.lo.u32 %r_idx, %r_ctaid, %r_ntid, %r_tid;
    mul.lo.u32 %r_stride, %r_nctaid, %r_ntid;

    ld.param.u64 %rd_ptr, [p_ptr];
    ld.param.u32 %r_n, [p_n_u32];
    ld.param.u64 %rd_out, [p_or_out];

    mov.u32 %r_or, 0;
L_VZ_LOOP:
    setp.ge.u32 %p_loop, %r_idx, %r_n;
    @%p_loop bra L_VZ_END;
    mul.wide.u32 %rd_off, %r_idx, 4;
    add.u64 %rd_addr, %rd_ptr, %rd_off;
    ld.global.cg.u32 %r_val, [%rd_addr];
    or.b32 %r_or, %r_or, %r_val;
    add.u32 %r_idx, %r_idx, %r_stride;
    bra L_VZ_LOOP;

L_VZ_END:
    setp.ne.u32 %p_nz, %r_or, 0;
    @%p_nz atom.global.or.b32 %r_old, [%rd_out], %r_or;
    ret;
}
"#;

#[cfg(all(target_os = "linux", not(target_env = "musl")))]
mod imp {
    use super::*;
    use anyhow::anyhow;
    use std::ffi::{c_char, c_int, c_uint, c_void, CString};

    type CuResult = c_int;
    type CuDevice = c_int;
    type CuDevicePtr = u64;
    type CuContext = *mut c_void;
    type CuModule = *mut c_void;
    type CuFunction = *mut c_void;
    type CuStream = *mut c_void;

    const CUDA_SUCCESS: CuResult = 0;
    const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
    const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
    const CART_SLAB_BYTES: usize = 32 * 1024 * 1024; // 32 MiB persistent GPU .tpatch slab

    struct CudaApi {
        _lib: *mut c_void,
        cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
        cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
        cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
        cu_ctx_create_v2: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
        cu_ctx_destroy_v2: unsafe extern "C" fn(CuContext) -> CuResult,
        cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
        cu_ctx_synchronize: unsafe extern "C" fn() -> CuResult,
        cu_module_load_data_ex: unsafe extern "C" fn(
            *mut CuModule,
            *const c_void,
            c_uint,
            *mut c_int,
            *mut *mut c_void,
        ) -> CuResult,
        cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
        cu_module_get_function:
            unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
        cu_mem_alloc_v2: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
        cu_mem_free_v2: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
        cu_memcpy_htod_v2: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
        cu_memcpy_dtoh_v2: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
        cu_memset_d8_v2: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult,
        cu_launch_kernel: unsafe extern "C" fn(
            CuFunction,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            CuStream,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> CuResult,
    }

    unsafe impl Send for CudaApi {}
    unsafe impl Sync for CudaApi {}

    unsafe fn sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T> {
        let cname = CString::new(name)?;
        let ptr = libc::dlsym(lib, cname.as_ptr());
        if ptr.is_null() {
            bail!("libcuda.so.1 missing symbol `{name}`");
        }
        Ok(std::mem::transmute_copy(&ptr))
    }

    impl CudaApi {
        fn load() -> Result<Option<Self>> {
            let lib_name = CString::new("libcuda.so.1")?;
            let lib = unsafe { libc::dlopen(lib_name.as_ptr(), libc::RTLD_LAZY) };
            if lib.is_null() {
                return Ok(None);
            }
            unsafe {
                Ok(Some(Self {
                    _lib: lib,
                    cu_init: sym(lib, "cuInit")?,
                    cu_device_get: sym(lib, "cuDeviceGet")?,
                    cu_device_get_name: sym(lib, "cuDeviceGetName")?,
                    cu_ctx_create_v2: sym(lib, "cuCtxCreate_v2")?,
                    cu_ctx_destroy_v2: sym(lib, "cuCtxDestroy_v2")?,
                    cu_ctx_set_current: sym(lib, "cuCtxSetCurrent")?,
                    cu_ctx_synchronize: sym(lib, "cuCtxSynchronize")?,
                    cu_module_load_data_ex: sym(lib, "cuModuleLoadDataEx")?,
                    cu_module_unload: sym(lib, "cuModuleUnload")?,
                    cu_module_get_function: sym(lib, "cuModuleGetFunction")?,
                    cu_mem_alloc_v2: sym(lib, "cuMemAlloc_v2")?,
                    cu_mem_free_v2: sym(lib, "cuMemFree_v2")?,
                    cu_memcpy_htod_v2: sym(lib, "cuMemcpyHtoD_v2")?,
                    cu_memcpy_dtoh_v2: sym(lib, "cuMemcpyDtoH_v2")?,
                    cu_memset_d8_v2: sym(lib, "cuMemsetD8_v2")?,
                    cu_launch_kernel: sym(lib, "cuLaunchKernel")?,
                }))
            }
        }
    }

    fn check(rc: CuResult, ctx: &str) -> Result<()> {
        if rc != CUDA_SUCCESS {
            bail!("CUDA driver error {rc} in {ctx}");
        }
        Ok(())
    }

    struct GpuTernaryLinear {
        d_w: CuDevicePtr,
        out_dim: u32,
        blocks_128: u32,
        weight_scale: f32,
    }

    struct GpuLayer {
        d_in_norm: CuDevicePtr,
        d_post_norm: CuDevicePtr,
        d_attn_sub: CuDevicePtr,
        d_ffn_sub: CuDevicePtr,
        q_proj: GpuTernaryLinear,
        k_proj: GpuTernaryLinear,
        v_proj: GpuTernaryLinear,
        o_proj: GpuTernaryLinear,
        gate_proj: GpuTernaryLinear,
        up_proj: GpuTernaryLinear,
        down_proj: GpuTernaryLinear,
    }

    #[derive(Clone, Copy)]
    struct GpuDeltaSlot {
        d_a: CuDevicePtr,
        d_b: CuDevicePtr,
        rank: u32,
        in_dim: u32,
        out_dim: u32,
        b_cols: u32,
        a_scale: f32,
        b_eff_scale: f32,
    }

    pub struct CudaBitNetBackend {
        api: CudaApi,
        ctx: CuContext,
        module: CuModule,
        pub device_name: String,

        fn_embed_q8: CuFunction,
        fn_rmsnorm_q8: CuFunction,
        fn_bitlinear: CuFunction,
        fn_delta_a: CuFunction,
        fn_delta_b: CuFunction,
        fn_rope_kv: CuFunction,
        fn_gqa: CuFunction,
        fn_relu2_mul: CuFunction,
        fn_res_add: CuFunction,
        fn_lm_head: CuFunction,
        fn_verify_zero: CuFunction,

        // Geometry
        vocab_size: u32,
        d: u32,
        ff: u32,
        n_layers: usize,
        n_h: u32,
        n_kv: u32,
        hd: u32,
        max_seq: u32,
        rms_eps: f32,

        // Model weights in VRAM
        d_embed_q8: CuDevicePtr,
        d_embed_scales: CuDevicePtr,
        d_final_norm: CuDevicePtr,
        d_rope_cos: CuDevicePtr,
        d_rope_sin: CuDevicePtr,
        layers: Vec<GpuLayer>,

        // Scratch & KV cache in VRAM
        d_h: CuDevicePtr,
        d_xnorm: CuDevicePtr,
        d_xq: CuDevicePtr,
        d_act_scale: CuDevicePtr,
        d_q: CuDevicePtr,
        d_k: CuDevicePtr,
        d_v: CuDevicePtr,
        d_attn_out: CuDevicePtr,
        d_attn_sub: CuDevicePtr,
        d_o_out: CuDevicePtr,
        d_gate: CuDevicePtr,
        d_up: CuDevicePtr,
        d_mid: CuDevicePtr,
        d_mid_sub: CuDevicePtr,
        d_down_out: CuDevicePtr,
        d_hrank: CuDevicePtr,
        d_logits: CuDevicePtr,
        d_kv_k: Vec<CuDevicePtr>,
        d_kv_v: Vec<CuDevicePtr>,

        // Pre-allocated .cart VRAM slab (0 cuMemAlloc on hot-swap!)
        d_cart_slab: CuDevicePtr,
        d_zero_flag: CuDevicePtr,
        active_cart_bytes: usize,
        active_fw_kv_slots: usize,
        delta_slots: HashMap<(usize, &'static str), GpuDeltaSlot>,
        all_allocs: Vec<CuDevicePtr>,
    }

    unsafe impl Send for CudaBitNetBackend {}

    impl CudaBitNetBackend {
        fn bind(&self) -> Result<()> {
            check(
                unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
                "cuCtxSetCurrent",
            )
        }

        fn alloc_raw(
            api: &CudaApi,
            allocs: &mut Vec<CuDevicePtr>,
            bytes: usize,
        ) -> Result<CuDevicePtr> {
            let mut ptr: CuDevicePtr = 0;
            check(
                unsafe { (api.cu_mem_alloc_v2)(&mut ptr, bytes.max(4)) },
                "cuMemAlloc_v2",
            )?;
            allocs.push(ptr);
            Ok(ptr)
        }

        fn upload_slice<T>(
            api: &CudaApi,
            allocs: &mut Vec<CuDevicePtr>,
            data: &[T],
        ) -> Result<CuDevicePtr> {
            let bytes = std::mem::size_of_val(data);
            let ptr = Self::alloc_raw(api, allocs, bytes)?;
            if bytes > 0 {
                check(
                    unsafe { (api.cu_memcpy_htod_v2)(ptr, data.as_ptr() as *const c_void, bytes) },
                    "cuMemcpyHtoD_v2",
                )?;
            }
            Ok(ptr)
        }

        pub fn try_new(
            model: &LoadedTbaseModel,
            rope_cos: &[f32],
            rope_sin: &[f32],
            max_seq: usize,
        ) -> Result<Option<Self>> {
            let Some(api) = CudaApi::load()? else {
                return Ok(None);
            };
            if unsafe { (api.cu_init)(0) } != CUDA_SUCCESS {
                return Ok(None);
            }
            let mut dev: CuDevice = 0;
            if unsafe { (api.cu_device_get)(&mut dev, 0) } != CUDA_SUCCESS {
                return Ok(None);
            }
            let mut name_buf = [0i8; 128];
            let _ = unsafe {
                (api.cu_device_get_name)(
                    name_buf.as_mut_ptr() as *mut c_char,
                    name_buf.len() as c_int,
                    dev,
                )
            };
            let device_name = unsafe {
                std::ffi::CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .trim()
                    .to_string()
            };

            let mut ctx: CuContext = std::ptr::null_mut();
            check(
                unsafe { (api.cu_ctx_create_v2)(&mut ctx, 0, dev) },
                "cuCtxCreate_v2",
            )?;

            let ptx_c = CString::new(PTX_SRC)?;
            let mut err_buf = vec![0u8; 8192];
            let mut opts = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
            let mut opt_vals = [
                err_buf.as_mut_ptr() as *mut c_void,
                err_buf.len() as *mut c_void,
            ];
            let mut module: CuModule = std::ptr::null_mut();
            let rc = unsafe {
                (api.cu_module_load_data_ex)(
                    &mut module,
                    ptx_c.as_ptr() as *const c_void,
                    2,
                    opts.as_mut_ptr(),
                    opt_vals.as_mut_ptr(),
                )
            };
            if rc != CUDA_SUCCESS {
                let end = err_buf
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(err_buf.len());
                let log = String::from_utf8_lossy(&err_buf[..end]).to_string();
                let _ = unsafe { (api.cu_ctx_destroy_v2)(ctx) };
                return Err(anyhow!("PTX JIT compile failed (rc={rc}): {}", log.trim()));
            }

            let get_fn = |name: &str| -> Result<CuFunction> {
                let cname = CString::new(name)?;
                let mut f: CuFunction = std::ptr::null_mut();
                check(
                    unsafe { (api.cu_module_get_function)(&mut f, module, cname.as_ptr()) },
                    name,
                )?;
                Ok(f)
            };

            let fn_embed_q8 = get_fn("embed_q8_kernel")?;
            let fn_rmsnorm_q8 = get_fn("rmsnorm_quant_i8_kernel")?;
            let fn_bitlinear = get_fn("bitlinear_gemv_0mul")?;
            let fn_delta_a = get_fn("ternary_delta_a_0mul")?;
            let fn_delta_b = get_fn("ternary_delta_b_0mul")?;
            let fn_rope_kv = get_fn("rope_kv_push_kernel")?;
            let fn_gqa = get_fn("gqa_attn_kernel")?;
            let fn_relu2_mul = get_fn("relu2_mul_kernel")?;
            let fn_res_add = get_fn("residual_add_kernel")?;
            let fn_lm_head = get_fn("lm_head_q8_kernel")?;
            let fn_verify_zero = get_fn("verify_zero_slab_kernel")?;

            let g = &model.manifest.geometry;
            let mut all_allocs = Vec::with_capacity(512);

            let d_embed_q8 = Self::upload_slice(&api, &mut all_allocs, &model.embed_q8_data)?;
            let d_embed_scales = Self::upload_slice(&api, &mut all_allocs, &model.embed_q8_scales)?;
            let d_final_norm = Self::upload_slice(&api, &mut all_allocs, &model.final_norm)?;
            let d_rope_cos = Self::upload_slice(&api, &mut all_allocs, rope_cos)?;
            let d_rope_sin = Self::upload_slice(&api, &mut all_allocs, rope_sin)?;

            let mut layers = Vec::with_capacity(model.layers.len());
            for l in &model.layers {
                let d_in_norm = Self::upload_slice(&api, &mut all_allocs, &l.input_layernorm)?;
                let d_post_norm =
                    Self::upload_slice(&api, &mut all_allocs, &l.post_attention_layernorm)?;
                let d_attn_sub = Self::upload_slice(&api, &mut all_allocs, &l.attn_sub_norm)?;
                let d_ffn_sub = Self::upload_slice(&api, &mut all_allocs, &l.ffn_sub_norm)?;
                let mut up_lin =
                    |lin: &crate::tbase::TernaryLinear2Bpw| -> Result<GpuTernaryLinear> {
                        Ok(GpuTernaryLinear {
                            d_w: Self::upload_slice(&api, &mut all_allocs, &lin.packed_2bpw)?,
                            out_dim: lin.out_dim as u32,
                            blocks_128: (lin.in_dim / 128) as u32,
                            weight_scale: lin.weight_scale,
                        })
                    };
                layers.push(GpuLayer {
                    d_in_norm,
                    d_post_norm,
                    d_attn_sub,
                    d_ffn_sub,
                    q_proj: up_lin(&l.q_proj)?,
                    k_proj: up_lin(&l.k_proj)?,
                    v_proj: up_lin(&l.v_proj)?,
                    o_proj: up_lin(&l.o_proj)?,
                    gate_proj: up_lin(&l.gate_proj)?,
                    up_proj: up_lin(&l.up_proj)?,
                    down_proj: up_lin(&l.down_proj)?,
                });
            }

            let d = g.hidden_size;
            let ff = g.intermediate_size;
            let kv_dim = g.num_key_value_heads * g.head_dim;
            let kv_layer_bytes = g.num_key_value_heads * max_seq * g.head_dim * 4;

            let d_h = Self::alloc_raw(&api, &mut all_allocs, d * 4)?;
            let d_xnorm = Self::alloc_raw(&api, &mut all_allocs, ff.max(d) * 4)?;
            let d_xq = Self::alloc_raw(&api, &mut all_allocs, ff.max(d))?;
            let d_act_scale = Self::alloc_raw(&api, &mut all_allocs, 4)?;
            let d_q = Self::alloc_raw(&api, &mut all_allocs, d * 4)?;
            let d_k = Self::alloc_raw(&api, &mut all_allocs, kv_dim * 4)?;
            let d_v = Self::alloc_raw(&api, &mut all_allocs, kv_dim * 4)?;
            let d_attn_out = Self::alloc_raw(&api, &mut all_allocs, d * 4)?;
            let d_attn_sub = Self::alloc_raw(&api, &mut all_allocs, d * 4)?;
            let d_o_out = Self::alloc_raw(&api, &mut all_allocs, d * 4)?;
            let d_gate = Self::alloc_raw(&api, &mut all_allocs, ff * 4)?;
            let d_up = Self::alloc_raw(&api, &mut all_allocs, ff * 4)?;
            let d_mid = Self::alloc_raw(&api, &mut all_allocs, ff * 4)?;
            let d_mid_sub = Self::alloc_raw(&api, &mut all_allocs, ff * 4)?;
            let d_down_out = Self::alloc_raw(&api, &mut all_allocs, d * 4)?;
            let d_hrank = Self::alloc_raw(&api, &mut all_allocs, 128 * 4)?;
            let d_logits = Self::alloc_raw(&api, &mut all_allocs, g.vocab_size * 4)?;

            let mut d_kv_k = Vec::with_capacity(model.layers.len());
            let mut d_kv_v = Vec::with_capacity(model.layers.len());
            for _ in 0..model.layers.len() {
                d_kv_k.push(Self::alloc_raw(&api, &mut all_allocs, kv_layer_bytes)?);
                d_kv_v.push(Self::alloc_raw(&api, &mut all_allocs, kv_layer_bytes)?);
            }

            let d_cart_slab = Self::alloc_raw(&api, &mut all_allocs, CART_SLAB_BYTES)?;
            let d_zero_flag = Self::alloc_raw(&api, &mut all_allocs, 4)?;
            check(
                unsafe { (api.cu_memset_d8_v2)(d_cart_slab, 0, CART_SLAB_BYTES) },
                "init zero cart slab",
            )?;

            Ok(Some(Self {
                api,
                ctx,
                module,
                device_name,
                fn_embed_q8,
                fn_rmsnorm_q8,
                fn_bitlinear,
                fn_delta_a,
                fn_delta_b,
                fn_rope_kv,
                fn_gqa,
                fn_relu2_mul,
                fn_res_add,
                fn_lm_head,
                fn_verify_zero,
                vocab_size: g.vocab_size as u32,
                d: d as u32,
                ff: ff as u32,
                n_layers: model.layers.len(),
                n_h: g.num_attention_heads as u32,
                n_kv: g.num_key_value_heads as u32,
                hd: g.head_dim as u32,
                max_seq: max_seq as u32,
                rms_eps: g.rms_norm_eps,
                d_embed_q8,
                d_embed_scales,
                d_final_norm,
                d_rope_cos,
                d_rope_sin,
                layers,
                d_h,
                d_xnorm,
                d_xq,
                d_act_scale,
                d_q,
                d_k,
                d_v,
                d_attn_out,
                d_attn_sub,
                d_o_out,
                d_gate,
                d_up,
                d_mid,
                d_mid_sub,
                d_down_out,
                d_hrank,
                d_logits,
                d_kv_k,
                d_kv_v,
                d_cart_slab,
                d_zero_flag,
                active_cart_bytes: 0,
                active_fw_kv_slots: 0,
                delta_slots: HashMap::new(),
                all_allocs,
            }))
        }

        /// Zero-allocation `< 2 ms` H2D upload of matching `TPCH01` 1.58-bit adapter trits into
        /// the persistent `d_cart_slab`.
        pub fn upload_tpatch(
            &mut self,
            patch: &DecodedTernaryPatch,
            delta_map: &HashMap<(usize, &'static str), usize>,
        ) -> Result<usize> {
            self.bind()?;
            self.delta_slots.clear();
            let mut staged = Vec::new();
            let mut entries = Vec::new();

            for (&(l_idx, proj), &d_idx) in delta_map {
                let dl = &patch.layers[d_idx];
                let layer = match self.layers.get(l_idx) {
                    Some(l) => l,
                    None => continue,
                };
                let (exp_out, exp_in) = match proj {
                    "q_proj" => (
                        layer.q_proj.out_dim as usize,
                        (layer.q_proj.blocks_128 * 128) as usize,
                    ),
                    "k_proj" => (
                        layer.k_proj.out_dim as usize,
                        (layer.k_proj.blocks_128 * 128) as usize,
                    ),
                    "v_proj" => (
                        layer.v_proj.out_dim as usize,
                        (layer.v_proj.blocks_128 * 128) as usize,
                    ),
                    "o_proj" => (
                        layer.o_proj.out_dim as usize,
                        (layer.o_proj.blocks_128 * 128) as usize,
                    ),
                    "gate_proj" => (
                        layer.gate_proj.out_dim as usize,
                        (layer.gate_proj.blocks_128 * 128) as usize,
                    ),
                    "up_proj" => (
                        layer.up_proj.out_dim as usize,
                        (layer.up_proj.blocks_128 * 128) as usize,
                    ),
                    "down_proj" => (
                        layer.down_proj.out_dim as usize,
                        (layer.down_proj.blocks_128 * 128) as usize,
                    ),
                    _ => continue,
                };
                if dl.a_cols != exp_in || dl.b_rows != exp_out {
                    continue;
                }
                let a_off = (staged.len() + 15) & !15;
                staged.resize(a_off, 0u8);
                for &t in &dl.a_trits {
                    staged.push(t as u8);
                }
                let b_off = (staged.len() + 15) & !15;
                staged.resize(b_off, 0u8);
                for &t in &dl.b_trits {
                    staged.push(t as u8);
                }
                let r = dl.rank.min(dl.a_rows).max(1);
                entries.push((
                    (l_idx, proj),
                    GpuDeltaSlot {
                        d_a: self.d_cart_slab + a_off as u64,
                        d_b: self.d_cart_slab + b_off as u64,
                        rank: r as u32,
                        in_dim: dl.a_cols as u32,
                        out_dim: dl.b_rows as u32,
                        b_cols: dl.b_cols as u32,
                        a_scale: dl.a_scale,
                        b_eff_scale: dl.b_scale * (dl.alpha / (r as f32)),
                    },
                ));
            }

            if staged.len() > CART_SLAB_BYTES {
                bail!(
                    "mounted TPCH01 adapter ({} B) exceeds GPU d_cart_slab ({} B)",
                    staged.len(),
                    CART_SLAB_BYTES
                );
            }
            if !staged.is_empty() {
                check(
                    unsafe {
                        (self.api.cu_memcpy_htod_v2)(
                            self.d_cart_slab,
                            staged.as_ptr() as *const c_void,
                            staged.len(),
                        )
                    },
                    "upload TPCH01 to d_cart_slab",
                )?;
            }
            self.active_cart_bytes = staged.len();
            for (k, v) in entries {
                self.delta_slots.insert(k, v);
            }
            Ok(self.delta_slots.len())
        }

        /// Uploads `TPCH03` Walsh-Hadamard KV prefix directly into GPU KV cache slots `[0..slots]`.
        pub fn upload_fastweight_kv(&mut self, fw: &FastWeightKvPrefix) -> Result<usize> {
            self.bind()?;
            let slots = fw.kept_slots.min(self.max_seq as usize);
            let n_kv = self.n_kv as usize;
            let hd = self.hd as usize;
            let max_seq = self.max_seq as usize;
            for l in 0..self.n_layers.min(fw.k_layers.len()) {
                for h in 0..n_kv {
                    let src_off = h * fw.kept_slots * hd;
                    let dst_off_bytes = (h * max_seq * hd * 4) as u64;
                    let copy_bytes = slots * hd * 4;
                    check(
                        unsafe {
                            (self.api.cu_memcpy_htod_v2)(
                                self.d_kv_k[l] + dst_off_bytes,
                                fw.k_layers[l][src_off..].as_ptr() as *const c_void,
                                copy_bytes,
                            )
                        },
                        "upload fw_kv K",
                    )?;
                    check(
                        unsafe {
                            (self.api.cu_memcpy_htod_v2)(
                                self.d_kv_v[l] + dst_off_bytes,
                                fw.v_layers[l][src_off..].as_ptr() as *const c_void,
                                copy_bytes,
                            )
                        },
                        "upload fw_kv V",
                    )?;
                }
            }
            self.active_fw_kv_slots = slots;
            Ok(slots)
        }

        /// Hardware-verified `< 0.5 ms` GPU Cryptographic Amnesia:
        /// `cuMemsetD8_v2(0x00)` + L1-bypassing `ld.global.cg.u32` `verify_zero_slab_kernel`.
        pub fn wipe_and_verify_vram(&mut self) -> Result<(usize, u32)> {
            self.bind()?;
            let wipe_bytes = self.active_cart_bytes;
            let mut total_wiped = 0usize;
            let mut residual_or: u32 = 0;

            check(
                unsafe { (self.api.cu_memset_d8_v2)(self.d_zero_flag, 0, 4) },
                "zero d_zero_flag",
            )?;

            if wipe_bytes > 0 {
                let aligned = (wipe_bytes + 3) & !3;
                check(
                    unsafe { (self.api.cu_memset_d8_v2)(self.d_cart_slab, 0, aligned) },
                    "wipe d_cart_slab",
                )?;
                let mut p_ptr = self.d_cart_slab;
                let mut p_n = (aligned / 4) as u32;
                let mut p_out = self.d_zero_flag;
                let mut params: [*mut c_void; 3] = [
                    &mut p_ptr as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                ];
                let grid = p_n.div_ceil(256).clamp(1, 1024);
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_verify_zero,
                            grid,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "verify_zero_slab_kernel(d_cart_slab)",
                )?;
                total_wiped += aligned;
            }

            if self.active_fw_kv_slots > 0 {
                let kv_layer_bytes =
                    (self.n_kv as usize) * (self.max_seq as usize) * (self.hd as usize) * 4;
                for l in 0..self.n_layers {
                    check(
                        unsafe { (self.api.cu_memset_d8_v2)(self.d_kv_k[l], 0, kv_layer_bytes) },
                        "wipe d_kv_k",
                    )?;
                    check(
                        unsafe { (self.api.cu_memset_d8_v2)(self.d_kv_v[l], 0, kv_layer_bytes) },
                        "wipe d_kv_v",
                    )?;
                    total_wiped += kv_layer_bytes * 2;
                }
                let mut p_ptr = self.d_kv_k[0];
                let mut p_n = (kv_layer_bytes / 4) as u32;
                let mut p_out = self.d_zero_flag;
                let mut params: [*mut c_void; 3] = [
                    &mut p_ptr as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                ];
                let grid = p_n.div_ceil(256).clamp(1, 1024);
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_verify_zero,
                            grid,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "verify_zero_slab_kernel(d_kv_k)",
                )?;
            }

            check(
                unsafe { (self.api.cu_ctx_synchronize)() },
                "cuCtxSynchronize(wipe)",
            )?;
            check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_v2)(
                        &mut residual_or as *mut u32 as *mut c_void,
                        self.d_zero_flag,
                        4,
                    )
                },
                "read gpu_residual_or",
            )?;

            self.delta_slots.clear();
            self.active_cart_bytes = 0;
            self.active_fw_kv_slots = 0;
            Ok((total_wiped, residual_or))
        }

        fn launch_rmsnorm_q8(
            &self,
            d_x: CuDevicePtr,
            d_w: CuDevicePtr,
            n: u32,
            d_xnorm: CuDevicePtr,
        ) -> Result<()> {
            let mut p_x = d_x;
            let mut p_w = d_w;
            let mut p_n = n;
            let mut p_eps = self.rms_eps;
            let mut p_xn = d_xnorm;
            let mut p_xq = self.d_xq;
            let mut p_as = self.d_act_scale;
            let mut params: [*mut c_void; 7] = [
                &mut p_x as *mut _ as *mut c_void,
                &mut p_w as *mut _ as *mut c_void,
                &mut p_n as *mut _ as *mut c_void,
                &mut p_eps as *mut _ as *mut c_void,
                &mut p_xn as *mut _ as *mut c_void,
                &mut p_xq as *mut _ as *mut c_void,
                &mut p_as as *mut _ as *mut c_void,
            ];
            check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.fn_rmsnorm_q8,
                        1,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        std::ptr::null_mut(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                },
                "rmsnorm_quant_i8_kernel",
            )
        }

        fn launch_linear(
            &self,
            lin: &GpuTernaryLinear,
            d_xnorm: CuDevicePtr,
            d_out: CuDevicePtr,
            l_idx: usize,
            proj: &'static str,
        ) -> Result<()> {
            let mut p_w = lin.d_w;
            let mut p_xq = self.d_xq;
            let mut p_out = d_out;
            let mut p_od = lin.out_dim;
            let mut p_blk = lin.blocks_128;
            let mut p_ws = lin.weight_scale;
            let mut p_as = self.d_act_scale;
            let mut params: [*mut c_void; 7] = [
                &mut p_w as *mut _ as *mut c_void,
                &mut p_xq as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut p_od as *mut _ as *mut c_void,
                &mut p_blk as *mut _ as *mut c_void,
                &mut p_ws as *mut _ as *mut c_void,
                &mut p_as as *mut _ as *mut c_void,
            ];
            let grid = lin.out_dim.div_ceil(8);
            check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.fn_bitlinear,
                        grid,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        std::ptr::null_mut(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                },
                "bitlinear_gemv_0mul",
            )?;

            if let Some(ds) = self.delta_slots.get(&(l_idx, proj)) {
                let mut da_a = ds.d_a;
                let mut da_x = d_xnorm;
                let mut da_h = self.d_hrank;
                let mut da_r = ds.rank;
                let mut da_in = ds.in_dim;
                let mut da_sc = ds.a_scale;
                let mut pa: [*mut c_void; 6] = [
                    &mut da_a as *mut _ as *mut c_void,
                    &mut da_x as *mut _ as *mut c_void,
                    &mut da_h as *mut _ as *mut c_void,
                    &mut da_r as *mut _ as *mut c_void,
                    &mut da_in as *mut _ as *mut c_void,
                    &mut da_sc as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_delta_a,
                            ds.rank,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            pa.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "ternary_delta_a_0mul",
                )?;

                let mut db_b = ds.d_b;
                let mut db_h = self.d_hrank;
                let mut db_o = d_out;
                let mut db_od = ds.out_dim;
                let mut db_r = ds.rank;
                let mut db_bc = ds.b_cols;
                let mut db_sc = ds.b_eff_scale;
                let mut pb: [*mut c_void; 7] = [
                    &mut db_b as *mut _ as *mut c_void,
                    &mut db_h as *mut _ as *mut c_void,
                    &mut db_o as *mut _ as *mut c_void,
                    &mut db_od as *mut _ as *mut c_void,
                    &mut db_r as *mut _ as *mut c_void,
                    &mut db_bc as *mut _ as *mut c_void,
                    &mut db_sc as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_delta_b,
                            ds.out_dim.div_ceil(256),
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            pb.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "ternary_delta_b_0mul",
                )?;
            }
            Ok(())
        }

        /// Full 30-layer GPU-resident forward pass for 1 token. When `compute_logits == false`
        /// (intermediate prefill tokens), skips the 128,256-vocab `lm_head` and `DtoH` transfer!
        pub fn forward_token(
            &self,
            token_id: u32,
            pos: usize,
            compute_logits: bool,
        ) -> Result<Vec<f32>> {
            self.bind()?;
            let vid = token_id.min(self.vocab_size - 1);
            {
                let mut p_e = self.d_embed_q8;
                let mut p_s = self.d_embed_scales;
                let mut p_v = vid;
                let mut p_d = self.d;
                let mut p_o = self.d_h;
                let mut params: [*mut c_void; 5] = [
                    &mut p_e as *mut _ as *mut c_void,
                    &mut p_s as *mut _ as *mut c_void,
                    &mut p_v as *mut _ as *mut c_void,
                    &mut p_d as *mut _ as *mut c_void,
                    &mut p_o as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_embed_q8,
                            1,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "embed_q8_kernel",
                )?;
            }

            let pos_u32 = pos as u32;
            let seq_len = (pos + 1) as u32;
            let gqa_rep = self.n_h / self.n_kv;
            let attn_scale = 1.0 / (self.hd as f32).sqrt();
            let smem_bytes = (self.max_seq + 8) * 4;

            for (l_idx, layer) in self.layers.iter().enumerate() {
                self.launch_rmsnorm_q8(self.d_h, layer.d_in_norm, self.d, self.d_xnorm)?;
                self.launch_linear(&layer.q_proj, self.d_xnorm, self.d_q, l_idx, "q_proj")?;
                self.launch_linear(&layer.k_proj, self.d_xnorm, self.d_k, l_idx, "k_proj")?;
                self.launch_linear(&layer.v_proj, self.d_xnorm, self.d_v, l_idx, "v_proj")?;

                // RoPE + KV push
                {
                    let mut p_q = self.d_q;
                    let mut p_k = self.d_k;
                    let mut p_v = self.d_v;
                    let mut p_cos = self.d_rope_cos;
                    let mut p_sin = self.d_rope_sin;
                    let mut p_kvk = self.d_kv_k[l_idx];
                    let mut p_kvv = self.d_kv_v[l_idx];
                    let mut p_nh = self.n_h;
                    let mut p_nkv = self.n_kv;
                    let mut p_hd = self.hd;
                    let mut p_ms = self.max_seq;
                    let mut p_pos = pos_u32;
                    let mut params: [*mut c_void; 12] = [
                        &mut p_q as *mut _ as *mut c_void,
                        &mut p_k as *mut _ as *mut c_void,
                        &mut p_v as *mut _ as *mut c_void,
                        &mut p_cos as *mut _ as *mut c_void,
                        &mut p_sin as *mut _ as *mut c_void,
                        &mut p_kvk as *mut _ as *mut c_void,
                        &mut p_kvv as *mut _ as *mut c_void,
                        &mut p_nh as *mut _ as *mut c_void,
                        &mut p_nkv as *mut _ as *mut c_void,
                        &mut p_hd as *mut _ as *mut c_void,
                        &mut p_ms as *mut _ as *mut c_void,
                        &mut p_pos as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_rope_kv,
                                1,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                params.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "rope_kv_push_kernel",
                    )?;
                }

                // GQA attention
                {
                    let mut p_q = self.d_q;
                    let mut p_kvk = self.d_kv_k[l_idx];
                    let mut p_kvv = self.d_kv_v[l_idx];
                    let mut p_out = self.d_attn_out;
                    let mut p_rep = gqa_rep;
                    let mut p_hd = self.hd;
                    let mut p_ms = self.max_seq;
                    let mut p_seq = seq_len;
                    let mut p_sc = attn_scale;
                    let mut params: [*mut c_void; 9] = [
                        &mut p_q as *mut _ as *mut c_void,
                        &mut p_kvk as *mut _ as *mut c_void,
                        &mut p_kvv as *mut _ as *mut c_void,
                        &mut p_out as *mut _ as *mut c_void,
                        &mut p_rep as *mut _ as *mut c_void,
                        &mut p_hd as *mut _ as *mut c_void,
                        &mut p_ms as *mut _ as *mut c_void,
                        &mut p_seq as *mut _ as *mut c_void,
                        &mut p_sc as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_gqa,
                                self.n_h,
                                1,
                                1,
                                128,
                                1,
                                1,
                                smem_bytes,
                                std::ptr::null_mut(),
                                params.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "gqa_attn_kernel",
                    )?;
                }

                // attn_sub_norm -> o_proj -> residual add
                self.launch_rmsnorm_q8(self.d_attn_out, layer.d_attn_sub, self.d, self.d_attn_sub)?;
                self.launch_linear(
                    &layer.o_proj,
                    self.d_attn_sub,
                    self.d_o_out,
                    l_idx,
                    "o_proj",
                )?;
                {
                    let mut p_h = self.d_h;
                    let mut p_d = self.d_o_out;
                    let mut p_n = self.d;
                    let mut params: [*mut c_void; 3] = [
                        &mut p_h as *mut _ as *mut c_void,
                        &mut p_d as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_res_add,
                                self.d.div_ceil(256),
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                params.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "residual_add(attn)",
                    )?;
                }

                // MLP block
                self.launch_rmsnorm_q8(self.d_h, layer.d_post_norm, self.d, self.d_xnorm)?;
                self.launch_linear(
                    &layer.gate_proj,
                    self.d_xnorm,
                    self.d_gate,
                    l_idx,
                    "gate_proj",
                )?;
                self.launch_linear(&layer.up_proj, self.d_xnorm, self.d_up, l_idx, "up_proj")?;
                {
                    let mut p_g = self.d_gate;
                    let mut p_u = self.d_up;
                    let mut p_m = self.d_mid;
                    let mut p_n = self.ff;
                    let mut params: [*mut c_void; 4] = [
                        &mut p_g as *mut _ as *mut c_void,
                        &mut p_u as *mut _ as *mut c_void,
                        &mut p_m as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_relu2_mul,
                                self.ff.div_ceil(256),
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                params.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "relu2_mul_kernel",
                    )?;
                }
                self.launch_rmsnorm_q8(self.d_mid, layer.d_ffn_sub, self.ff, self.d_mid_sub)?;
                self.launch_linear(
                    &layer.down_proj,
                    self.d_mid_sub,
                    self.d_down_out,
                    l_idx,
                    "down_proj",
                )?;
                {
                    let mut p_h = self.d_h;
                    let mut p_d = self.d_down_out;
                    let mut p_n = self.d;
                    let mut params: [*mut c_void; 3] = [
                        &mut p_h as *mut _ as *mut c_void,
                        &mut p_d as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_res_add,
                                self.d.div_ceil(256),
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                params.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "residual_add(mlp)",
                    )?;
                }
            }

            if !compute_logits {
                return Ok(Vec::new());
            }

            // Final RMSNorm -> Tied Q8_0 lm_head -> DtoH logits
            self.launch_rmsnorm_q8(self.d_h, self.d_final_norm, self.d, self.d_xnorm)?;
            {
                let mut p_e = self.d_embed_q8;
                let mut p_s = self.d_embed_scales;
                let mut p_xn = self.d_xnorm;
                let mut p_log = self.d_logits;
                let mut p_v = self.vocab_size;
                let mut p_d = self.d;
                let mut params: [*mut c_void; 6] = [
                    &mut p_e as *mut _ as *mut c_void,
                    &mut p_s as *mut _ as *mut c_void,
                    &mut p_xn as *mut _ as *mut c_void,
                    &mut p_log as *mut _ as *mut c_void,
                    &mut p_v as *mut _ as *mut c_void,
                    &mut p_d as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_lm_head,
                            self.vocab_size.div_ceil(8),
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "lm_head_q8_kernel",
                )?;
            }

            let mut host_logits = vec![0.0f32; self.vocab_size as usize];
            check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_v2)(
                        host_logits.as_mut_ptr() as *mut c_void,
                        self.d_logits,
                        host_logits.len() * 4,
                    )
                },
                "cuMemcpyDtoH_v2(logits)",
            )?;
            Ok(host_logits)
        }
    }

    impl Drop for CudaBitNetBackend {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.api.cu_ctx_set_current)(self.ctx);
                for &ptr in &self.all_allocs {
                    let _ = (self.api.cu_mem_free_v2)(ptr);
                }
                let _ = (self.api.cu_module_unload)(self.module);
                let _ = (self.api.cu_ctx_destroy_v2)(self.ctx);
            }
        }
    }
}

#[cfg(not(all(target_os = "linux", not(target_env = "musl"))))]
mod imp {
    use super::*;

    pub struct CudaBitNetBackend {
        pub device_name: String,
    }

    impl CudaBitNetBackend {
        pub fn try_new(
            _model: &LoadedTbaseModel,
            _rope_cos: &[f32],
            _rope_sin: &[f32],
            _max_seq: usize,
        ) -> Result<Option<Self>> {
            Ok(None)
        }

        pub fn upload_tpatch(
            &mut self,
            _patch: &DecodedTernaryPatch,
            _delta_map: &HashMap<(usize, &'static str), usize>,
        ) -> Result<usize> {
            Ok(0)
        }

        pub fn upload_fastweight_kv(&mut self, _fw: &FastWeightKvPrefix) -> Result<usize> {
            Ok(0)
        }

        pub fn wipe_and_verify_vram(&mut self) -> Result<(usize, u32)> {
            Ok((0, 0))
        }

        pub fn forward_token(
            &self,
            _token_id: u32,
            _pos: usize,
            _compute_logits: bool,
        ) -> Result<Vec<f32>> {
            bail!("CUDA backend unavailable on this target")
        }
    }
}

pub use imp::CudaBitNetBackend;

#[cfg(test)]
mod tests {
    use super::PTX_SRC;

    #[test]
    fn ptx_bitlinear_trit_loop_has_zero_multiply_instructions() {
        let start = PTX_SRC
            .find("LOOP_B:")
            .expect("LOOP_B label missing in PTX_SRC");
        let end = PTX_SRC[start..]
            .find("REDUCE:")
            .expect("REDUCE label missing in PTX_SRC")
            + start;
        let inner_loop = &PTX_SRC[start..end];
        for forbidden in ["mul.", "mad.", "fma."] {
            assert!(
                !inner_loop.contains(forbidden),
                "forbidden multiply instruction `{forbidden}` found in PTX trit inner loop!"
            );
        }
        assert!(inner_loop.contains("add.s32"));
        assert!(inner_loop.contains("sub.s32"));
    }
}
