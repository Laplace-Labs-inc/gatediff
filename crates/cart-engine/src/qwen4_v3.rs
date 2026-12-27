//! Standalone Pure-Rust Full 40-Layer Zero-Multiply `Qwen4-35B-A3B` (`qwen4exp`, 34.491B Params)
//! Inference Engine for 12 GB Consumer GPUs (`TBASE03F`).
//!
//! - **Zero PyTorch / Zero Basalt / Zero C++ / Zero CUDA SDK**: dynamically loads `libcuda.so.1`,
//!   memory-maps multi-GB `.tbase3` archives + `IQ4_NL` PLE n-gram tables via `memmap2::Mmap`,
//!   and executes all 40 layers (30 Gated DeltaNet + 10 Full GQA + Layer-1 PLE + 4-stream
//!   Hyper-Connections + 256-expert Top-8 MoE + shared expert + final HC mixer + `head_i8`).
//! - **100% Zero-Multiply Inner Loops**: reuses `gemv_4plane_core_0mul`, `gemv_2plane_3to1_g32_0mul`,
//!   `quant_i8_group128_kernel`, `quant_i8_per_token_kernel`, `silu_mul_f32_kernel`,
//!   `lm_head_q8_kernel`, and `verify_zero_slab_kernel` from `multiplane.rs` & `cuda.rs`.
//! - **Hardware-Verified GPU Cryptographic Amnesia**: wipes all 30 DeltaNet states, 30 conv states,
//!   10 GQA KV caches, PLE conv state, ephemeral scratch buffers, and all dynamic LRU expert slots
//!   via `cuMemsetD8_v2(0x00)` + L1-bypassing `ld.global.cg.u32` (`gpu_residual_or == 0`).

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use cart_core::amnesia::{AmnesiaReceipt, CryptographicAmnesiaGuard, MlockedArena};
use cart_core::format::{
    decode_tpatch_158b, sha256_hex, verify_and_unpack_cartridge, DecodedTernaryPatch,
    UnpackedCartridge, TPATCH_MAGIC,
};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::bitnet::DevicePreference;
use crate::moe_stream::{route_top_k, ExpertLayout};
use crate::multiplane::{
    gemv_4plane_core_cpu, swiglu_2plane_cpu, Core4PlaneBalanced, MultiPlane2P3to1,
};
use crate::tbase::TbaseBlob;
use crate::tokenizer::BpeTokenizer;

pub const TBASE3F_MAGIC: &[u8; 8] = b"TBASE03F";

const KVALUES_IQ4NL: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Core4PRef {
    pub out_dim: usize,
    pub in_dim: usize,
    pub blob: TbaseBlob,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleLayerMeta {
    pub ple_key_f32: TbaseBlob,
    pub ple_value_f32: TbaseBlob,
    pub ple_norm_key_f32: TbaseBlob,
    pub ple_norm_query_f32: TbaseBlob,
    pub ple_norm_conv_f32: TbaseBlob,
    pub ple_conv1d_f32: TbaseBlob,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaNetLayerMeta {
    pub attn_qkv: Core4PRef,
    pub attn_gate: Core4PRef,
    pub ssm_out: Core4PRef,
    pub ssm_alpha_f32: TbaseBlob,
    pub ssm_beta_f32: TbaseBlob,
    pub ssm_conv1d_f32: TbaseBlob,
    pub ssm_a_f32: TbaseBlob,
    pub ssm_dt_bias_f32: TbaseBlob,
    pub ssm_norm_f32: TbaseBlob,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttnLayerMeta {
    pub attn_q: Core4PRef,
    pub attn_k: Core4PRef,
    pub attn_v: Core4PRef,
    pub attn_output: Core4PRef,
    pub attn_q_norm_f32: TbaseBlob,
    pub attn_k_norm_f32: TbaseBlob,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4LayerMeta {
    pub layer_idx: usize,
    pub is_full_attention: bool,
    pub hc_attn_norm_f32: TbaseBlob,
    pub hc_attn_down: Core4PRef,
    pub hc_attn_up: Core4PRef,
    pub hc_attn_inject_f32: TbaseBlob,
    pub hc_ffn_norm_f32: TbaseBlob,
    pub hc_ffn_down: Core4PRef,
    pub hc_ffn_up: Core4PRef,
    pub hc_ffn_inject_f32: TbaseBlob,
    pub ple: Option<PleLayerMeta>,
    pub deltanet: Option<DeltaNetLayerMeta>,
    pub attention: Option<AttnLayerMeta>,
    pub router_f32: TbaseBlob,
    pub shared_gate_inp_f32: TbaseBlob,
    pub shared_expert_blob: TbaseBlob,
    pub experts_offset: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleConfig {
    pub eos_token_id: u32,
    pub layer_multipliers: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub external_path: String,
    pub external_offset: u64,
    pub external_length: u64,
    pub inline_blob: Option<TbaseBlob>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4V3Manifest {
    pub schema: String,
    pub model_id: String,
    pub num_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub moe_intermediate_size: usize,
    pub group_size: usize,
    pub vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    pub ssm_head_dim: usize,
    pub conv_kernel: usize,
    pub rms_norm_eps: f32,
    pub effective_bpw: f32,
    pub expert_blob_bytes: usize,
    pub tokenizer_json: TbaseBlob,
    pub token_embd_q8_0: TbaseBlob,
    pub head_i8_codes: TbaseBlob,
    pub head_i8_scales: TbaseBlob,
    pub output_hc_norm_f32: TbaseBlob,
    pub output_hc_down: Core4PRef,
    pub output_hc_up: Core4PRef,
    pub ple_config: PleConfig,
    pub pinned_order: Vec<[u16; 2]>,
    pub layers: Vec<Qwen4LayerMeta>,
}

pub struct LoadedQwen4V3Archive {
    mmap: Mmap,
    ple_mmap: Option<Mmap>,
    payload_off: usize,
    pub manifest: Qwen4V3Manifest,
    pub layout: ExpertLayout,
    pub sha256: String,
    pub tokenizer: BpeTokenizer,
    pub routers: Vec<Vec<f32>>,
    pub shared_gates: Vec<Vec<f32>>,
}

fn read_blob<'a>(payload: &'a [u8], blob: &TbaseBlob) -> Result<&'a [u8]> {
    let s = blob.offset as usize;
    let e = s + blob.length as usize;
    if e > payload.len() {
        bail!("TBASE03F blob out of bounds ({s}..{e} > {})", payload.len());
    }
    Ok(&payload[s..e])
}

fn read_f32_blob(payload: &[u8], blob: &TbaseBlob) -> Result<Vec<f32>> {
    let raw = read_blob(payload, blob)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

impl LoadedQwen4V3Archive {
    pub fn load(path: &Path) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        // SAFETY: read-only memory map of immutable TBASE03F archive.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 16 || &mmap[0..8] != TBASE3F_MAGIC {
            bail!("invalid TBASE03F magic header");
        }
        let mlen = u64::from_le_bytes(mmap[8..16].try_into()?) as usize;
        if 16 + mlen > mmap.len() {
            bail!("truncated TBASE03F manifest");
        }
        let manifest: Qwen4V3Manifest = serde_json::from_slice(&mmap[16..16 + mlen])?;
        let layout = ExpertLayout::new(
            manifest.hidden_size,
            manifest.moe_intermediate_size,
            manifest.group_size,
        )?;
        let payload_off = (16 + mlen).div_ceil(64) * 64;
        let payload = &mmap[payload_off..];

        let mut hasher = Sha256::new();
        hasher.update(&mmap[..16 + mlen]);
        let sha256 = sha256_hex(&hasher.finalize());

        let tokenizer =
            BpeTokenizer::from_json_bytes(read_blob(payload, &manifest.tokenizer_json)?)?;

        let ple_mmap = if manifest.ple_config.inline_blob.is_some() {
            None
        } else if !manifest.ple_config.external_path.is_empty() {
            let pf = File::open(&manifest.ple_config.external_path).with_context(|| {
                format!(
                    "failed to open external PLE file {}",
                    manifest.ple_config.external_path
                )
            })?;
            // SAFETY: read-only mmap of immutable external IQ4_NL PLE table.
            Some(unsafe { Mmap::map(&pf)? })
        } else {
            None
        };

        let mut routers = Vec::with_capacity(manifest.layers.len());
        let mut shared_gates = Vec::with_capacity(manifest.layers.len());
        for lm in &manifest.layers {
            routers.push(read_f32_blob(payload, &lm.router_f32)?);
            shared_gates.push(read_f32_blob(payload, &lm.shared_gate_inp_f32)?);
        }

        Ok(Self {
            mmap,
            ple_mmap,
            payload_off,
            manifest,
            layout,
            sha256,
            tokenizer,
            routers,
            shared_gates,
        })
    }

    pub fn payload(&self) -> &[u8] {
        &self.mmap[self.payload_off..]
    }

    pub fn expert_bytes(&self, layer_pos: usize, eid: usize) -> Result<&[u8]> {
        let lm = &self.manifest.layers[layer_pos];
        let s = self.payload_off + (lm.experts_offset as usize) + eid * self.layout.total_bytes;
        let e = s + self.layout.total_bytes;
        if e > self.mmap.len() {
            bail!("TBASE03F expert slice out of bounds");
        }
        Ok(&self.mmap[s..e])
    }

    pub fn shared_expert_bytes(&self, layer_pos: usize) -> Result<&[u8]> {
        read_blob(
            self.payload(),
            &self.manifest.layers[layer_pos].shared_expert_blob,
        )
    }

    pub fn embed_q8_0_row(&self, token_id: u32, out: &mut [f32]) -> Result<()> {
        let d = self.manifest.hidden_size;
        let vid = (token_id as usize).min(self.manifest.vocab_size - 1);
        let row_bytes = (d / 32) * 34;
        let base = self.payload_off + (self.manifest.token_embd_q8_0.offset as usize);
        let row = &self.mmap[base + vid * row_bytes..base + (vid + 1) * row_bytes];
        for b in 0..(d / 32) {
            let blk = &row[b * 34..(b + 1) * 34];
            let sc = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for i in 0..32 {
                out[b * 32 + i] = (blk[2 + i] as i8 as f32) * sc;
            }
        }
        Ok(())
    }

    /// Computes the exact 2048-dim `IQ4_NL` Layer-1 PLE n-gram embedding for one token step.
    pub fn ple_embed_token(&self, token_history_3: [u32; 3], out: &mut [f32]) -> Result<()> {
        let pc = &self.manifest.ple_config;
        let ple_bytes: &[u8] = if let Some(inline) = &pc.inline_blob {
            read_blob(self.payload(), inline)?
        } else if let Some(pm) = &self.ple_mmap {
            let s = pc.external_offset as usize;
            let e = s + pc.external_length as usize;
            &pm[s..e]
        } else {
            out.fill(0.0);
            return Ok(());
        };

        let eos = pc.eos_token_id;
        let mut shifted = token_history_3; // [t, t-1, t-2]
        if shifted[0] == eos {
            shifted[1] = eos;
            shifted[2] = eos;
        } else if shifted[1] == eos {
            shifted[2] = eos;
        }

        let head_dim = 128usize;
        let row_bytes = (head_dim / 32) * 18; // 72 B
        let heads_per_ng = 8usize;

        for ng in 2..=3usize {
            let start_h = (ng - 2) * heads_per_ng;
            let mut mixed: u64 = (shifted[0] as u64).wrapping_mul(pc.layer_multipliers[0]);
            for (p, &tok) in shifted.iter().enumerate().take(ng).skip(1) {
                mixed ^= (tok as u64).wrapping_mul(pc.layer_multipliers[p]);
            }
            let mixed_s = mixed as i64;
            for hi in 0..heads_per_ng {
                let h_idx = start_h + hi;
                let sz = pc.head_vocab_sizes[h_idx] as i64;
                let rem = mixed_s.rem_euclid(sz) as u64;
                let row_id = (rem + pc.head_offsets[h_idx]) as usize;
                let s = row_id * row_bytes;
                let raw = &ple_bytes[s..s + row_bytes];
                let dst = &mut out[h_idx * head_dim..(h_idx + 1) * head_dim];
                for b in 0..(head_dim / 32) {
                    let blk = &raw[b * 18..(b + 1) * 18];
                    let sc = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for i in 0..16 {
                        let byte = blk[2 + i];
                        dst[b * 32 + i] = KVALUES_IQ4NL[(byte & 0x0F) as usize] * sc;
                        dst[b * 32 + 16 + i] = KVALUES_IQ4NL[(byte >> 4) as usize] * sc;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Embedded PTX 7.5 kernels for Qwen4-Exp Hyper-Connections, Gated DeltaNet, Partial-RoPE GQA,
/// and AXPY accumulation. (Every `%ctaid.x` / `%ntid.x` / `%tid.x` is copied into a `.reg .u32`
/// before `mad.lo.u32` for strict PTX 7.5 validity across Turing–Blackwell.)
const QWEN4_V3_PTX_SRC: &str = r#"
.version 7.5
.target sm_75
.address_size 64

.extern .shared .align 4 .f32 q4_smem[];

.visible .entry axpy_f32_kernel(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .f32 p_alpha,
    .param .u32 p_n
) {
    .reg .pred %p_oob;
    .reg .u32 %r_cta, %r_ntid, %r_tid, %r_i, %r_n;
    .reg .u64 %rd_d, %rd_s, %rd_off, %rd_ad, %rd_as;
    .reg .f32 %f_a, %f_d, %f_s;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_i, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %r_n, [p_n];
    setp.ge.u32 %p_oob, %r_i, %r_n;
    @%p_oob bra L_AX_DONE;
    ld.param.u64 %rd_d, [p_dst];
    ld.param.u64 %rd_s, [p_src];
    ld.param.f32 %f_a, [p_alpha];
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_ad, %rd_d, %rd_off;
    add.u64 %rd_as, %rd_s, %rd_off;
    ld.global.f32 %f_d, [%rd_ad];
    ld.global.f32 %f_s, [%rd_as];
    fma.rn.f32 %f_d, %f_a, %f_s, %f_d;
    st.global.f32 [%rd_ad], %f_d;
L_AX_DONE:
    ret;
}

.visible .entry group_rmsnorm_f32_kernel(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_group_size,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 s_red[8];
    .reg .pred %p_loop, %p_lane0, %p_tid0;
    .reg .u32 %r_g, %r_tid, %r_lane, %r_warp, %r_gs, %r_i, %r_k, %r_base;
    .reg .b32 %b_v, %b_s;
    .reg .u64 %rd_x, %rd_w, %rd_o, %rd_off, %rd_a, %rd_sb;
    .reg .f32 %f_eps, %f_sum, %f_x, %f_w, %f_tmp, %f_inv, %f_gs;

    mov.u32 %r_g, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_warp, %r_tid, 5;
    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_o, [p_out];
    ld.param.u32 %r_gs, [p_group_size];
    ld.param.f32 %f_eps, [p_eps];
    mul.lo.u32 %r_base, %r_g, %r_gs;

    mov.f32 %f_sum, 0f00000000;
    mov.u32 %r_i, %r_tid;
L_GR_SQ:
    setp.ge.u32 %p_loop, %r_i, %r_gs;
    @%p_loop bra L_GR_RED;
    add.u32 %r_k, %r_base, %r_i;
    mul.wide.u32 %rd_off, %r_k, 4;
    add.u64 %rd_a, %rd_x, %rd_off;
    ld.global.f32 %f_x, [%rd_a];
    fma.rn.f32 %f_sum, %f_x, %f_x, %f_sum;
    add.u32 %r_i, %r_i, 256;
    bra L_GR_SQ;

L_GR_RED:
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 16, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 8, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 4, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 2, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 1, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;

    mov.u64 %rd_sb, s_red;
    setp.eq.u32 %p_lane0, %r_lane, 0;
    @%p_lane0 mul.wide.u32 %rd_off, %r_warp, 4;
    @%p_lane0 add.u64 %rd_a, %rd_sb, %rd_off;
    @%p_lane0 st.shared.f32 [%rd_a], %f_sum;
    bar.sync 0;

    setp.eq.u32 %p_tid0, %r_tid, 0;
    @!%p_tid0 bra L_GR_WAIT;
    mov.f32 %f_sum, 0f00000000;
    ld.shared.f32 %f_tmp, [%rd_sb + 0]; add.f32 %f_sum, %f_sum, %f_tmp;
    ld.shared.f32 %f_tmp, [%rd_sb + 4]; add.f32 %f_sum, %f_sum, %f_tmp;
    ld.shared.f32 %f_tmp, [%rd_sb + 8]; add.f32 %f_sum, %f_sum, %f_tmp;
    ld.shared.f32 %f_tmp, [%rd_sb + 12]; add.f32 %f_sum, %f_sum, %f_tmp;
    ld.shared.f32 %f_tmp, [%rd_sb + 16]; add.f32 %f_sum, %f_sum, %f_tmp;
    ld.shared.f32 %f_tmp, [%rd_sb + 20]; add.f32 %f_sum, %f_sum, %f_tmp;
    ld.shared.f32 %f_tmp, [%rd_sb + 24]; add.f32 %f_sum, %f_sum, %f_tmp;
    ld.shared.f32 %f_tmp, [%rd_sb + 28]; add.f32 %f_sum, %f_sum, %f_tmp;
    cvt.rn.f32.u32 %f_gs, %r_gs;
    div.rn.f32 %f_sum, %f_sum, %f_gs;
    add.f32 %f_sum, %f_sum, %f_eps;
    sqrt.rn.f32 %f_sum, %f_sum;
    div.rn.f32 %f_inv, 0f3F800000, %f_sum;
    st.shared.f32 [%rd_sb], %f_inv;

L_GR_WAIT:
    bar.sync 0;
    ld.shared.f32 %f_inv, [%rd_sb];
    mov.u32 %r_i, %r_tid;
L_GR_OUT:
    setp.ge.u32 %p_loop, %r_i, %r_gs;
    @%p_loop bra L_GR_DONE;
    add.u32 %r_k, %r_base, %r_i;
    mul.wide.u32 %rd_off, %r_k, 4;
    add.u64 %rd_a, %rd_x, %rd_off; ld.global.f32 %f_x, [%rd_a];
    add.u64 %rd_a, %rd_w, %rd_off; ld.global.f32 %f_w, [%rd_a];
    mul.f32 %f_tmp, %f_x, %f_inv;
    mul.f32 %f_tmp, %f_tmp, %f_w;
    add.u64 %rd_a, %rd_o, %rd_off; st.global.f32 [%rd_a], %f_tmp;
    add.u32 %r_i, %r_i, 256;
    bra L_GR_OUT;
L_GR_DONE:
    ret;
}

.visible .entry silu_scale_f32_kernel(
    .param .u64 p_x,
    .param .f32 p_scale,
    .param .u32 p_n
) {
    .reg .pred %p_oob;
    .reg .u32 %r_cta, %r_ntid, %r_tid, %r_i, %r_n;
    .reg .u64 %rd_x, %rd_off, %rd_a;
    .reg .f32 %f_s, %f_v, %f_neg, %f_e, %f_sig;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_i, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %r_n, [p_n];
    setp.ge.u32 %p_oob, %r_i, %r_n;
    @%p_oob bra L_SS_DONE;
    ld.param.u64 %rd_x, [p_x];
    ld.param.f32 %f_s, [p_scale];
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_a, %rd_x, %rd_off;
    ld.global.f32 %f_v, [%rd_a];
    mul.f32 %f_v, %f_v, %f_s;
    neg.f32 %f_neg, %f_v;
    mul.f32 %f_neg, %f_neg, 0f3FB8AA3B;
    ex2.approx.f32 %f_e, %f_neg;
    add.f32 %f_e, %f_e, 0f3F800000;
    rcp.rn.f32 %f_sig, %f_e;
    mul.f32 %f_v, %f_v, %f_sig;
    st.global.f32 [%rd_a], %f_v;
L_SS_DONE:
    ret;
}

.visible .entry hc_mix_f32_kernel(
    .param .u64 p_hnorm,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_hc,
    .param .u32 p_d
) {
    .reg .pred %p_oob, %p_loop;
    .reg .u32 %r_cta, %r_ntid, %r_tid, %r_j, %r_hc, %r_d, %r_s, %r_idx;
    .reg .u64 %rd_h, %rd_u, %rd_o, %rd_off, %rd_a;
    .reg .f32 %f_acc, %f_hv, %f_uv, %f_neg, %f_e, %f_sig, %f_hc;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_j, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %r_d, [p_d];
    setp.ge.u32 %p_oob, %r_j, %r_d;
    @%p_oob bra L_HM_DONE;
    ld.param.u64 %rd_h, [p_hnorm];
    ld.param.u64 %rd_u, [p_up];
    ld.param.u64 %rd_o, [p_out];
    ld.param.u32 %r_hc, [p_hc];
    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_s, 0;
L_HM_LOOP:
    setp.ge.u32 %p_loop, %r_s, %r_hc;
    @%p_loop bra L_HM_END;
    mad.lo.u32 %r_idx, %r_s, %r_d, %r_j;
    mul.wide.u32 %rd_off, %r_idx, 4;
    add.u64 %rd_a, %rd_h, %rd_off; ld.global.f32 %f_hv, [%rd_a];
    add.u64 %rd_a, %rd_u, %rd_off; ld.global.f32 %f_uv, [%rd_a];
    neg.f32 %f_neg, %f_uv;
    mul.f32 %f_neg, %f_neg, 0f3FB8AA3B;
    ex2.approx.f32 %f_e, %f_neg;
    add.f32 %f_e, %f_e, 0f3F800000;
    rcp.rn.f32 %f_sig, %f_e;
    fma.rn.f32 %f_acc, %f_hv, %f_sig, %f_acc;
    add.u32 %r_s, %r_s, 1;
    bra L_HM_LOOP;
L_HM_END:
    cvt.rn.f32.u32 %f_hc, %r_hc;
    div.rn.f32 %f_acc, %f_acc, %f_hc;
    mul.wide.u32 %rd_off, %r_j, 4;
    add.u64 %rd_a, %rd_o, %rd_off;
    st.global.f32 [%rd_a], %f_acc;
L_HM_DONE:
    ret;
}

.visible .entry hc_inject_f32_kernel(
    .param .u64 p_hyper,
    .param .u64 p_y,
    .param .u64 p_inj_w,
    .param .u32 p_hc,
    .param .u32 p_d
) {
    .reg .pred %p_oob;
    .reg .u32 %r_cta, %r_ntid, %r_tid, %r_idx, %r_hc, %r_d, %r_tot, %r_s, %r_j;
    .reg .u64 %rd_h, %rd_y, %rd_w, %rd_off, %rd_a;
    .reg .f32 %f_hv, %f_yv, %f_wv;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_idx, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %r_hc, [p_hc];
    ld.param.u32 %r_d, [p_d];
    mul.lo.u32 %r_tot, %r_hc, %r_d;
    setp.ge.u32 %p_oob, %r_idx, %r_tot;
    @%p_oob bra L_HI_DONE;
    div.u32 %r_s, %r_idx, %r_d;
    rem.u32 %r_j, %r_idx, %r_d;
    ld.param.u64 %rd_h, [p_hyper];
    ld.param.u64 %rd_y, [p_y];
    ld.param.u64 %rd_w, [p_inj_w];
    mul.wide.u32 %rd_off, %r_s, 4; add.u64 %rd_a, %rd_w, %rd_off; ld.global.f32 %f_wv, [%rd_a];
    mul.wide.u32 %rd_off, %r_j, 4; add.u64 %rd_a, %rd_y, %rd_off; ld.global.f32 %f_yv, [%rd_a];
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_h, %rd_off; ld.global.f32 %f_hv, [%rd_a];
    fma.rn.f32 %f_hv, %f_wv, %f_yv, %f_hv;
    st.global.f32 [%rd_a], %f_hv;
L_HI_DONE:
    ret;
}

// Single-step Gated DeltaNet kernel:
// 1 CTA per value head (`grid = n_v_heads`, `block = head_dim <= 128`).
// Handles causal conv1d `k=4` + SiLU + L2-norm + `kh = vh % n_k_heads` +
// state decay/delta update on `S[vh, k_dim, v_dim]` + RMSNormGated(sigmoid(z)).
.visible .entry deltanet_step_f32_kernel(
    .param .u64 p_qkv_raw,
    .param .u64 p_z,
    .param .u64 p_conv_state,
    .param .u64 p_conv_w,
    .param .u64 p_dec,
    .param .u64 p_beta,
    .param .u64 p_ssm_state,
    .param .u64 p_ssm_norm,
    .param .u64 p_out,
    .param .u32 p_n_k,
    .param .u32 p_n_v,
    .param .u32 p_hd,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 s_q[128];
    .shared .align 4 .f32 s_k[128];
    .shared .align 4 .f32 s_v[128];
    .shared .align 4 .f32 s_o[128];
    .shared .align 4 .f32 s_red[4];
    .reg .pred %p_oob, %p_loop, %p_lane0, %p_tid0;
    .reg .u32 %r_vh, %r_kh, %r_tid, %r_lane, %r_warp, %r_nk, %r_nv, %r_hd, %r_key_dim, %r_i;
    .reg .u32 %r_ch, %r_cbase, %r_sbase, %r_idx, %r_t;
    .reg .b32 %b_v, %b_s;
    .reg .u64 %rd_qkv, %rd_z, %rd_cs, %rd_cw, %rd_dec, %rd_beta, %rd_ss, %rd_sn, %rd_out, %rd_off, %rd_a, %rd_sb;
    .reg .f32 %f_eps, %f_dec, %f_beta, %f_s0, %f_s1, %f_s2, %f_s3, %f_w0, %f_w1, %f_w2, %f_w3;
    .reg .f32 %f_val, %f_neg, %f_e, %f_sig, %f_sum, %f_tmp, %f_inv, %f_hd, %f_kv, %f_delta, %f_kj, %f_qj, %f_st;

    mov.u32 %r_vh, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_warp, %r_tid, 5;
    ld.param.u32 %r_nk, [p_n_k];
    ld.param.u32 %r_nv, [p_n_v];
    ld.param.u32 %r_hd, [p_hd];
    ld.param.f32 %f_eps, [p_eps];
    setp.ge.u32 %p_oob, %r_tid, %r_hd;
    @%p_oob bra L_DN_DONE;

    rem.u32 %r_kh, %r_vh, %r_nk;
    mul.lo.u32 %r_key_dim, %r_nk, %r_hd;

    ld.param.u64 %rd_qkv, [p_qkv_raw];
    ld.param.u64 %rd_z, [p_z];
    ld.param.u64 %rd_cs, [p_conv_state];
    ld.param.u64 %rd_cw, [p_conv_w];
    ld.param.u64 %rd_dec, [p_dec];
    ld.param.u64 %rd_beta, [p_beta];
    ld.param.u64 %rd_ss, [p_ssm_state];
    ld.param.u64 %rd_sn, [p_ssm_norm];
    ld.param.u64 %rd_out, [p_out];

    // Macro-like conv1d+SiLU for V channel (each vh updates its own v channel)
    shl.b32 %r_ch, %r_key_dim, 1;
    mad.lo.u32 %r_ch, %r_vh, %r_hd, %r_ch;
    add.u32 %r_ch, %r_ch, %r_tid;
    mul.lo.u32 %r_cbase, %r_ch, 3; // 3 history slots per channel
    mul.wide.u32 %rd_off, %r_cbase, 4; add.u64 %rd_a, %rd_cs, %rd_off;
    ld.global.f32 %f_s0, [%rd_a + 0];
    ld.global.f32 %f_s1, [%rd_a + 4];
    ld.global.f32 %f_s2, [%rd_a + 8];
    mul.wide.u32 %rd_off, %r_ch, 4; add.u64 %rd_sb, %rd_qkv, %rd_off;
    ld.global.f32 %f_s3, [%rd_sb];
    // Shift history
    st.global.f32 [%rd_a + 0], %f_s1;
    st.global.f32 [%rd_a + 4], %f_s2;
    st.global.f32 [%rd_a + 8], %f_s3;
    shl.b32 %r_idx, %r_ch, 2; // 4 weights
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_cw, %rd_off;
    ld.global.f32 %f_w0, [%rd_a + 0];
    ld.global.f32 %f_w1, [%rd_a + 4];
    ld.global.f32 %f_w2, [%rd_a + 8];
    ld.global.f32 %f_w3, [%rd_a + 12];
    mul.f32 %f_val, %f_s0, %f_w0;
    fma.rn.f32 %f_val, %f_s1, %f_w1, %f_val;
    fma.rn.f32 %f_val, %f_s2, %f_w2, %f_val;
    fma.rn.f32 %f_val, %f_s3, %f_w3, %f_val;
    neg.f32 %f_neg, %f_val; mul.f32 %f_neg, %f_neg, 0f3FB8AA3B; ex2.approx.f32 %f_e, %f_neg; add.f32 %f_e, %f_e, 0f3F800000; rcp.rn.f32 %f_sig, %f_e; mul.f32 %f_val, %f_val, %f_sig;
    mov.u64 %rd_sb, s_v; mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_a, %rd_sb, %rd_off; st.shared.f32 [%rd_a], %f_val;

    // Q channel (conv1d read-only history from BEFORE host shifts q/k history!)
    mad.lo.u32 %r_ch, %r_kh, %r_hd, %r_tid;
    mul.lo.u32 %r_cbase, %r_ch, 3;
    mul.wide.u32 %rd_off, %r_cbase, 4; add.u64 %rd_a, %rd_cs, %rd_off;
    ld.global.f32 %f_s0, [%rd_a + 0];
    ld.global.f32 %f_s1, [%rd_a + 4];
    ld.global.f32 %f_s2, [%rd_a + 8];
    mul.wide.u32 %rd_off, %r_ch, 4; add.u64 %rd_sb, %rd_qkv, %rd_off;
    ld.global.f32 %f_s3, [%rd_sb];
    shl.b32 %r_idx, %r_ch, 2;
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_cw, %rd_off;
    ld.global.f32 %f_w0, [%rd_a + 0];
    ld.global.f32 %f_w1, [%rd_a + 4];
    ld.global.f32 %f_w2, [%rd_a + 8];
    ld.global.f32 %f_w3, [%rd_a + 12];
    mul.f32 %f_val, %f_s0, %f_w0;
    fma.rn.f32 %f_val, %f_s1, %f_w1, %f_val;
    fma.rn.f32 %f_val, %f_s2, %f_w2, %f_val;
    fma.rn.f32 %f_val, %f_s3, %f_w3, %f_val;
    neg.f32 %f_neg, %f_val; mul.f32 %f_neg, %f_neg, 0f3FB8AA3B; ex2.approx.f32 %f_e, %f_neg; add.f32 %f_e, %f_e, 0f3F800000; rcp.rn.f32 %f_sig, %f_e; mul.f32 %f_val, %f_val, %f_sig;
    mov.u64 %rd_sb, s_q; mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_a, %rd_sb, %rd_off; st.shared.f32 [%rd_a], %f_val;

    // K channel
    add.u32 %r_ch, %r_ch, %r_key_dim;
    mul.lo.u32 %r_cbase, %r_ch, 3;
    mul.wide.u32 %rd_off, %r_cbase, 4; add.u64 %rd_a, %rd_cs, %rd_off;
    ld.global.f32 %f_s0, [%rd_a + 0];
    ld.global.f32 %f_s1, [%rd_a + 4];
    ld.global.f32 %f_s2, [%rd_a + 8];
    mul.wide.u32 %rd_off, %r_ch, 4; add.u64 %rd_sb, %rd_qkv, %rd_off;
    ld.global.f32 %f_s3, [%rd_sb];
    shl.b32 %r_idx, %r_ch, 2;
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_cw, %rd_off;
    ld.global.f32 %f_w0, [%rd_a + 0];
    ld.global.f32 %f_w1, [%rd_a + 4];
    ld.global.f32 %f_w2, [%rd_a + 8];
    ld.global.f32 %f_w3, [%rd_a + 12];
    mul.f32 %f_val, %f_s0, %f_w0;
    fma.rn.f32 %f_val, %f_s1, %f_w1, %f_val;
    fma.rn.f32 %f_val, %f_s2, %f_w2, %f_val;
    fma.rn.f32 %f_val, %f_s3, %f_w3, %f_val;
    neg.f32 %f_neg, %f_val; mul.f32 %f_neg, %f_neg, 0f3FB8AA3B; ex2.approx.f32 %f_e, %f_neg; add.f32 %f_e, %f_e, 0f3F800000; rcp.rn.f32 %f_sig, %f_e; mul.f32 %f_val, %f_val, %f_sig;
    mov.u64 %rd_sb, s_k; mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_a, %rd_sb, %rd_off; st.shared.f32 [%rd_a], %f_val;
    bar.sync 0;

    // L2-norm Q and K
    mov.u64 %rd_sb, s_q; mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_a, %rd_sb, %rd_off; ld.shared.f32 %f_val, [%rd_a];
    mul.f32 %f_sum, %f_val, %f_val;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 16, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 8, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 4, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 2, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 1, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.u64 %rd_sb, s_red;
    setp.eq.u32 %p_lane0, %r_lane, 0;
    @%p_lane0 mul.wide.u32 %rd_off, %r_warp, 4; @%p_lane0 add.u64 %rd_a, %rd_sb, %rd_off; @%p_lane0 st.shared.f32 [%rd_a], %f_sum;
    bar.sync 0;
    setp.eq.u32 %p_tid0, %r_tid, 0;
    @%p_tid0 ld.shared.f32 %f_tmp, [%rd_sb + 0];
    @%p_tid0 ld.shared.f32 %f_s0, [%rd_sb + 4];
    @%p_tid0 add.f32 %f_tmp, %f_tmp, %f_s0;
    @%p_tid0 ld.shared.f32 %f_s0, [%rd_sb + 8];
    @%p_tid0 add.f32 %f_tmp, %f_tmp, %f_s0;
    @%p_tid0 ld.shared.f32 %f_s0, [%rd_sb + 12];
    @%p_tid0 add.f32 %f_tmp, %f_tmp, %f_s0;
    @%p_tid0 add.f32 %f_tmp, %f_tmp, 0f358637BD; // 1e-6
    @%p_tid0 sqrt.rn.f32 %f_tmp, %f_tmp;
    @%p_tid0 cvt.rn.f32.u32 %f_hd, %r_hd;
    @%p_tid0 sqrt.rn.f32 %f_hd, %f_hd;
    @%p_tid0 mul.f32 %f_tmp, %f_tmp, %f_hd;
    @%p_tid0 div.rn.f32 %f_inv, 0f3F800000, %f_tmp;
    @%p_tid0 st.shared.f32 [%rd_sb], %f_inv;
    bar.sync 0;
    ld.shared.f32 %f_inv, [%rd_sb];
    mul.f32 %f_val, %f_val, %f_inv;
    mov.u64 %rd_sb, s_q; mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_a, %rd_sb, %rd_off; st.shared.f32 [%rd_a], %f_val;

    // L2-norm K
    mov.u64 %rd_sb, s_k; add.u64 %rd_a, %rd_sb, %rd_off; ld.shared.f32 %f_val, [%rd_a];
    mul.f32 %f_sum, %f_val, %f_val;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 16, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 8, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 4, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 2, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 1, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    bar.sync 0;
    mov.u64 %rd_sb, s_red;
    @%p_lane0 mul.wide.u32 %rd_off, %r_warp, 4; @%p_lane0 add.u64 %rd_a, %rd_sb, %rd_off; @%p_lane0 st.shared.f32 [%rd_a], %f_sum;
    bar.sync 0;
    @%p_tid0 ld.shared.f32 %f_tmp, [%rd_sb + 0];
    @%p_tid0 ld.shared.f32 %f_s0, [%rd_sb + 4];
    @%p_tid0 add.f32 %f_tmp, %f_tmp, %f_s0;
    @%p_tid0 ld.shared.f32 %f_s0, [%rd_sb + 8];
    @%p_tid0 add.f32 %f_tmp, %f_tmp, %f_s0;
    @%p_tid0 ld.shared.f32 %f_s0, [%rd_sb + 12];
    @%p_tid0 add.f32 %f_tmp, %f_tmp, %f_s0;
    @%p_tid0 add.f32 %f_tmp, %f_tmp, 0f358637BD;
    @%p_tid0 sqrt.rn.f32 %f_tmp, %f_tmp;
    @%p_tid0 div.rn.f32 %f_inv, 0f3F800000, %f_tmp;
    @%p_tid0 st.shared.f32 [%rd_sb], %f_inv;
    bar.sync 0;
    ld.shared.f32 %f_inv, [%rd_sb];
    mul.f32 %f_val, %f_val, %f_inv;
    mov.u64 %rd_sb, s_k; mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_a, %rd_sb, %rd_off; st.shared.f32 [%rd_a], %f_val;
    bar.sync 0;

    // Load decay & beta for this value head
    mul.wide.u32 %rd_off, %r_vh, 4;
    add.u64 %rd_a, %rd_dec, %rd_off; ld.global.f32 %f_dec, [%rd_a];
    add.u64 %rd_a, %rd_beta, %rd_off; ld.global.f32 %f_beta, [%rd_a];

    // State base: S[vh, j, tid] where j in 0..hd is key dim, tid is value dim!
    mul.lo.u32 %r_sbase, %r_hd, %r_hd;
    mul.lo.u32 %r_sbase, %r_vh, %r_sbase;
    mov.f32 %f_kv, 0f00000000;
    mov.u32 %r_t, 0;
L_DN_KV:
    setp.ge.u32 %p_loop, %r_t, %r_hd;
    @%p_loop bra L_DN_DELTA;
    mad.lo.u32 %r_idx, %r_t, %r_hd, %r_tid;
    add.u32 %r_idx, %r_sbase, %r_idx;
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_ss, %rd_off;
    ld.global.f32 %f_st, [%rd_a];
    mul.f32 %f_st, %f_st, %f_dec;
    st.global.f32 [%rd_a], %f_st;
    mov.u64 %rd_sb, s_k; mul.wide.u32 %rd_off, %r_t, 4; add.u64 %rd_a, %rd_sb, %rd_off;
    ld.shared.f32 %f_kj, [%rd_a];
    fma.rn.f32 %f_kv, %f_st, %f_kj, %f_kv;
    add.u32 %r_t, %r_t, 1;
    bra L_DN_KV;

L_DN_DELTA:
    mov.u64 %rd_sb, s_v; mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_a, %rd_sb, %rd_off;
    ld.shared.f32 %f_val, [%rd_a];
    sub.f32 %f_delta, %f_val, %f_kv;
    mul.f32 %f_delta, %f_delta, %f_beta;

    mov.f32 %f_sum, 0f00000000; // output accumulator
    mov.u32 %r_t, 0;
L_DN_UPD:
    setp.ge.u32 %p_loop, %r_t, %r_hd;
    @%p_loop bra L_DN_NORM;
    mov.u64 %rd_sb, s_k; mul.wide.u32 %rd_off, %r_t, 4; add.u64 %rd_a, %rd_sb, %rd_off;
    ld.shared.f32 %f_kj, [%rd_a];
    mov.u64 %rd_sb, s_q; add.u64 %rd_a, %rd_sb, %rd_off;
    ld.shared.f32 %f_qj, [%rd_a];
    mad.lo.u32 %r_idx, %r_t, %r_hd, %r_tid;
    add.u32 %r_idx, %r_sbase, %r_idx;
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_ss, %rd_off;
    ld.global.f32 %f_st, [%rd_a];
    fma.rn.f32 %f_st, %f_kj, %f_delta, %f_st;
    st.global.f32 [%rd_a], %f_st;
    fma.rn.f32 %f_sum, %f_st, %f_qj, %f_sum;
    add.u32 %r_t, %r_t, 1;
    bra L_DN_UPD;

L_DN_NORM:
    mov.u64 %rd_sb, s_o; mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_a, %rd_sb, %rd_off;
    st.shared.f32 [%rd_a], %f_sum;
    mul.f32 %f_kv, %f_sum, %f_sum;
    mov.b32 %b_v, %f_kv; shfl.sync.down.b32 %b_s, %b_v, 16, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_kv, %f_kv, %f_tmp;
    mov.b32 %b_v, %f_kv; shfl.sync.down.b32 %b_s, %b_v, 8, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_kv, %f_kv, %f_tmp;
    mov.b32 %b_v, %f_kv; shfl.sync.down.b32 %b_s, %b_v, 4, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_kv, %f_kv, %f_tmp;
    mov.b32 %b_v, %f_kv; shfl.sync.down.b32 %b_s, %b_v, 2, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_kv, %f_kv, %f_tmp;
    mov.b32 %b_v, %f_kv; shfl.sync.down.b32 %b_s, %b_v, 1, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_kv, %f_kv, %f_tmp;
    bar.sync 0;
    mov.u64 %rd_sb, s_red;
    @%p_lane0 mul.wide.u32 %rd_off, %r_warp, 4; @%p_lane0 add.u64 %rd_a, %rd_sb, %rd_off; @%p_lane0 st.shared.f32 [%rd_a], %f_kv;
    bar.sync 0;
    @%p_tid0 ld.shared.f32 %f_tmp, [%rd_sb + 0];
    @%p_tid0 ld.shared.f32 %f_s0, [%rd_sb + 4];
    @%p_tid0 add.f32 %f_tmp, %f_tmp, %f_s0;
    @%p_tid0 ld.shared.f32 %f_s0, [%rd_sb + 8];
    @%p_tid0 add.f32 %f_tmp, %f_tmp, %f_s0;
    @%p_tid0 ld.shared.f32 %f_s0, [%rd_sb + 12];
    @%p_tid0 add.f32 %f_tmp, %f_tmp, %f_s0;
    @%p_tid0 cvt.rn.f32.u32 %f_hd, %r_hd;
    @%p_tid0 div.rn.f32 %f_tmp, %f_tmp, %f_hd;
    @%p_tid0 add.f32 %f_tmp, %f_tmp, %f_eps;
    @%p_tid0 sqrt.rn.f32 %f_tmp, %f_tmp;
    @%p_tid0 div.rn.f32 %f_inv, 0f3F800000, %f_tmp;
    @%p_tid0 st.shared.f32 [%rd_sb], %f_inv;
    bar.sync 0;
    ld.shared.f32 %f_inv, [%rd_sb];
    mul.wide.u32 %rd_off, %r_tid, 4;
    add.u64 %rd_a, %rd_sn, %rd_off; ld.global.f32 %f_w0, [%rd_a];
    mad.lo.u32 %r_idx, %r_vh, %r_hd, %r_tid;
    mul.wide.u32 %rd_off, %r_idx, 4;
    add.u64 %rd_a, %rd_z, %rd_off; ld.global.f32 %f_val, [%rd_a];
    neg.f32 %f_neg, %f_val; mul.f32 %f_neg, %f_neg, 0f3FB8AA3B; ex2.approx.f32 %f_e, %f_neg; add.f32 %f_e, %f_e, 0f3F800000; rcp.rn.f32 %f_sig, %f_e;
    mul.f32 %f_sum, %f_sum, %f_inv;
    mul.f32 %f_sum, %f_sum, %f_w0;
    mul.f32 %f_sum, %f_sum, %f_sig;
    add.u64 %rd_a, %rd_out, %rd_off;
    st.global.f32 [%rd_a], %f_sum;
L_DN_DONE:
    ret;
}

.visible .entry shift_qk_conv_state_kernel(
    .param .u64 p_qkv_raw,
    .param .u64 p_conv_state,
    .param .u32 p_total_qk_ch
) {
    .reg .pred %p_oob;
    .reg .u32 %r_cta, %r_ntid, %r_tid, %r_ch, %r_tot, %r_cb;
    .reg .u64 %rd_qkv, %rd_cs, %rd_off, %rd_a;
    .reg .f32 %f_s1, %f_s2, %f_s3;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_ch, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %r_tot, [p_total_qk_ch];
    setp.ge.u32 %p_oob, %r_ch, %r_tot;
    @%p_oob bra L_SQK_DONE;
    ld.param.u64 %rd_qkv, [p_qkv_raw];
    ld.param.u64 %rd_cs, [p_conv_state];
    mul.lo.u32 %r_cb, %r_ch, 3;
    mul.wide.u32 %rd_off, %r_cb, 4; add.u64 %rd_a, %rd_cs, %rd_off;
    ld.global.f32 %f_s1, [%rd_a + 4];
    ld.global.f32 %f_s2, [%rd_a + 8];
    mul.wide.u32 %rd_off, %r_ch, 4; add.u64 %rd_a, %rd_qkv, %rd_off;
    ld.global.f32 %f_s3, [%rd_a];
    mul.wide.u32 %rd_off, %r_cb, 4; add.u64 %rd_a, %rd_cs, %rd_off;
    st.global.f32 [%rd_a + 0], %f_s1;
    st.global.f32 [%rd_a + 4], %f_s2;
    st.global.f32 [%rd_a + 8], %f_s3;
L_SQK_DONE:
    ret;
}

// Per-head RMSNorm + Partial NeoX RoPE (for Qwen4 Full GQA `head_dim=256`, `rope_dim=64`)
// plus optional KV cache write (when `p_kv_dst != 0`).
.visible .entry qwen4_qk_prep_kernel(
    .param .u64 p_in,
    .param .u64 p_norm_w,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_out,
    .param .u32 p_in_stride,
    .param .u32 p_hd,
    .param .u32 p_rope_dim,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 s_buf[256];
    .shared .align 4 .f32 s_red[8];
    .reg .pred %p_loop, %p_lane0, %p_tid0, %p_rope;
    .reg .u32 %r_h, %r_tid, %r_lane, %r_warp, %r_str, %r_hd, %r_rd, %r_half, %r_i, %r_idx;
    .reg .b32 %b_v, %b_s;
    .reg .u64 %rd_in, %rd_nw, %rd_c, %rd_s, %rd_o, %rd_off, %rd_a, %rd_sb;
    .reg .f32 %f_eps, %f_sum, %f_tmp, %f_inv, %f_hd, %f_x1, %f_x2, %f_c, %f_sn, %f_w;

    mov.u32 %r_h, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_warp, %r_tid, 5;
    ld.param.u32 %r_str, [p_in_stride];
    ld.param.u32 %r_hd, [p_hd];
    ld.param.u32 %r_rd, [p_rope_dim];
    ld.param.f32 %f_eps, [p_eps];
    shr.b32 %r_half, %r_rd, 1;
    ld.param.u64 %rd_in, [p_in];
    ld.param.u64 %rd_nw, [p_norm_w];
    ld.param.u64 %rd_c, [p_cos];
    ld.param.u64 %rd_s, [p_sin];
    ld.param.u64 %rd_o, [p_out];

    setp.ge.u32 %p_loop, %r_tid, %r_hd;
    @%p_loop bra L_QKP_DONE;

    mad.lo.u32 %r_idx, %r_h, %r_str, %r_tid;
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_in, %rd_off;
    ld.global.f32 %f_x1, [%rd_a];
    mul.f32 %f_sum, %f_x1, %f_x1;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 16, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 8, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 4, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 2, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.b32 %b_v, %f_sum; shfl.sync.down.b32 %b_s, %b_v, 1, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_sum, %f_sum, %f_tmp;
    mov.u64 %rd_sb, s_red;
    setp.eq.u32 %p_lane0, %r_lane, 0;
    @%p_lane0 mul.wide.u32 %rd_off, %r_warp, 4; @%p_lane0 add.u64 %rd_a, %rd_sb, %rd_off; @%p_lane0 st.shared.f32 [%rd_a], %f_sum;
    bar.sync 0;

    setp.eq.u32 %p_tid0, %r_tid, 0;
    @!%p_tid0 bra L_QKP_WAIT;
    mov.f32 %f_sum, 0f00000000;
    shr.b32 %r_i, %r_hd, 5; // n_warps = hd / 32
    mov.u32 %r_idx, 0;
L_QKP_SR:
    setp.ge.u32 %p_loop, %r_idx, %r_i;
    @%p_loop bra L_QKP_SR_END;
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_sb, %rd_off; ld.shared.f32 %f_tmp, [%rd_a];
    add.f32 %f_sum, %f_sum, %f_tmp;
    add.u32 %r_idx, %r_idx, 1;
    bra L_QKP_SR;
L_QKP_SR_END:
    cvt.rn.f32.u32 %f_hd, %r_hd;
    div.rn.f32 %f_sum, %f_sum, %f_hd;
    add.f32 %f_sum, %f_sum, %f_eps;
    sqrt.rn.f32 %f_sum, %f_sum;
    div.rn.f32 %f_inv, 0f3F800000, %f_sum;
    st.shared.f32 [%rd_sb], %f_inv;

L_QKP_WAIT:
    bar.sync 0;
    ld.shared.f32 %f_inv, [%rd_sb];
    mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_a, %rd_nw, %rd_off; ld.global.f32 %f_w, [%rd_a];
    mul.f32 %f_x1, %f_x1, %f_inv;
    mul.f32 %f_x1, %f_x1, %f_w;
    mov.u64 %rd_sb, s_buf; add.u64 %rd_a, %rd_sb, %rd_off; st.shared.f32 [%rd_a], %f_x1;
    bar.sync 0;

    setp.lt.u32 %p_rope, %r_tid, %r_half;
    @%p_rope bra L_QKP_ROT;
    setp.lt.u32 %p_rope, %r_tid, %r_rd;
    @%p_rope bra L_QKP_DONE; // handled by pair thread < half
    // Unrotated tail [rope_dim..hd]
    mad.lo.u32 %r_idx, %r_h, %r_hd, %r_tid;
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_o, %rd_off;
    st.global.f32 [%rd_a], %f_x1;
    bra L_QKP_DONE;

L_QKP_ROT:
    add.u32 %r_i, %r_tid, %r_half;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_a, %rd_sb, %rd_off; ld.shared.f32 %f_x2, [%rd_a];
    mul.wide.u32 %rd_off, %r_tid, 4;
    add.u64 %rd_a, %rd_c, %rd_off; ld.global.f32 %f_c, [%rd_a];
    add.u64 %rd_a, %rd_s, %rd_off; ld.global.f32 %f_sn, [%rd_a];
    neg.f32 %f_sn, %f_sn;
    mul.f32 %f_tmp, %f_x1, %f_c; fma.rn.f32 %f_tmp, %f_x2, %f_sn, %f_tmp;
    neg.f32 %f_sn, %f_sn;
    mul.f32 %f_inv, %f_x2, %f_c; fma.rn.f32 %f_inv, %f_x1, %f_sn, %f_inv;

    mad.lo.u32 %r_idx, %r_h, %r_hd, %r_tid;
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_o, %rd_off;
    st.global.f32 [%rd_a], %f_tmp;
    mad.lo.u32 %r_idx, %r_h, %r_hd, %r_i;
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_o, %rd_off;
    st.global.f32 [%rd_a], %f_inv;
L_QKP_DONE:
    ret;
}

.visible .entry mul_sigmoid_gate_strided_kernel(
    .param .u64 p_out,
    .param .u64 p_qg,
    .param .u32 p_n_h,
    .param .u32 p_hd
) {
    .reg .pred %p_oob;
    .reg .u32 %r_cta, %r_ntid, %r_tid, %r_idx, %r_nh, %r_hd, %r_tot, %r_h, %r_j, %r_gidx;
    .reg .u64 %rd_o, %rd_qg, %rd_off, %rd_a;
    .reg .f32 %f_o, %f_g, %f_neg, %f_e, %f_sig;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_idx, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %r_nh, [p_n_h];
    ld.param.u32 %r_hd, [p_hd];
    mul.lo.u32 %r_tot, %r_nh, %r_hd;
    setp.ge.u32 %p_oob, %r_idx, %r_tot;
    @%p_oob bra L_MSG_DONE;
    div.u32 %r_h, %r_idx, %r_hd;
    rem.u32 %r_j, %r_idx, %r_hd;
    shl.b32 %r_gidx, %r_hd, 1;
    mad.lo.u32 %r_gidx, %r_h, %r_gidx, %r_hd;
    add.u32 %r_gidx, %r_gidx, %r_j;
    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_qg, [p_qg];
    mul.wide.u32 %rd_off, %r_gidx, 4; add.u64 %rd_a, %rd_qg, %rd_off; ld.global.f32 %f_g, [%rd_a];
    neg.f32 %f_neg, %f_g; mul.f32 %f_neg, %f_neg, 0f3FB8AA3B; ex2.approx.f32 %f_e, %f_neg; add.f32 %f_e, %f_e, 0f3F800000; rcp.rn.f32 %f_sig, %f_e;
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_o, %rd_off; ld.global.f32 %f_o, [%rd_a];
    mul.f32 %f_o, %f_o, %f_sig;
    st.global.f32 [%rd_a], %f_o;
L_MSG_DONE:
    ret;
}

.visible .entry kv_push_f32_kernel(
    .param .u64 p_k_in,
    .param .u64 p_v_in,
    .param .u64 p_kv_k,
    .param .u64 p_kv_v,
    .param .u32 p_n_kv,
    .param .u32 p_hd,
    .param .u32 p_max_seq,
    .param .u32 p_pos
) {
    .reg .pred %p_oob;
    .reg .u32 %r_cta, %r_ntid, %r_tid, %r_idx, %r_nkv, %r_hd, %r_tot, %r_ms, %r_pos, %r_h, %r_j, %r_dst;
    .reg .u64 %rd_ki, %rd_vi, %rd_ko, %rd_vo, %rd_off, %rd_a;
    .reg .f32 %f_v;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_idx, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %r_nkv, [p_n_kv];
    ld.param.u32 %r_hd, [p_hd];
    ld.param.u32 %r_ms, [p_max_seq];
    ld.param.u32 %r_pos, [p_pos];
    mul.lo.u32 %r_tot, %r_nkv, %r_hd;
    setp.ge.u32 %p_oob, %r_idx, %r_tot;
    @%p_oob bra L_KVP_DONE;
    div.u32 %r_h, %r_idx, %r_hd;
    rem.u32 %r_j, %r_idx, %r_hd;
    mad.lo.u32 %r_dst, %r_h, %r_ms, %r_pos;
    mad.lo.u32 %r_dst, %r_dst, %r_hd, %r_j;
    ld.param.u64 %rd_ki, [p_k_in];
    ld.param.u64 %rd_vi, [p_v_in];
    ld.param.u64 %rd_ko, [p_kv_k];
    ld.param.u64 %rd_vo, [p_kv_v];
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_ki, %rd_off; ld.global.f32 %f_v, [%rd_a];
    mul.wide.u32 %rd_off, %r_dst, 4; add.u64 %rd_a, %rd_ko, %rd_off; st.global.f32 [%rd_a], %f_v;
    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_a, %rd_vi, %rd_off; ld.global.f32 %f_v, [%rd_a];
    mul.wide.u32 %rd_off, %r_dst, 4; add.u64 %rd_a, %rd_vo, %rd_off; st.global.f32 [%rd_a], %f_v;
L_KVP_DONE:
    ret;
}

// Qwen4 GQA Attention for `head_dim = 256` (1 CTA = 1 query head, `block = 256`).
.visible .entry qwen4_gqa_f32_kernel(
    .param .u64 p_q,
    .param .u64 p_kv_k,
    .param .u64 p_kv_v,
    .param .u64 p_out,
    .param .u32 p_rep,
    .param .u32 p_hd,
    .param .u32 p_max_seq,
    .param .u32 p_seq_len,
    .param .f32 p_scale
) {
    .shared .align 4 .f32 s_q256[256];
    .shared .align 4 .f32 s_red256[8];
    .reg .pred %p_loop, %p_lane0, %p_tid0, %p_gt;
    .reg .u32 %r_qh, %r_kvh, %r_tid, %r_lane, %r_warp, %r_rep, %r_hd, %r_ms, %r_seq, %r_t, %r_i, %r_nw;
    .reg .b32 %b_v, %b_s;
    .reg .u64 %rd_q, %rd_kvk, %rd_kvv, %rd_out, %rd_off, %rd_a, %rd_sb, %rd_kb, %rd_vb;
    .reg .f32 %f_sc, %f_qv, %f_kv, %f_dot, %f_tmp, %f_max, %f_sum, %f_inv, %f_prob, %f_acc;

    mov.u32 %r_qh, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.b32 %r_warp, %r_tid, 5;
    ld.param.u32 %r_rep, [p_rep];
    ld.param.u32 %r_hd, [p_hd];
    ld.param.u32 %r_ms, [p_max_seq];
    ld.param.u32 %r_seq, [p_seq_len];
    ld.param.f32 %f_sc, [p_scale];
    setp.ge.u32 %p_loop, %r_tid, %r_hd;
    @%p_loop bra L_Q4G_DONE;

    div.u32 %r_kvh, %r_qh, %r_rep;
    shr.b32 %r_nw, %r_hd, 5;
    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_kvk, [p_kv_k];
    ld.param.u64 %rd_kvv, [p_kv_v];
    ld.param.u64 %rd_out, [p_out];

    mad.lo.u32 %r_i, %r_qh, %r_hd, %r_tid;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_a, %rd_q, %rd_off;
    ld.global.f32 %f_qv, [%rd_a];
    mov.u64 %rd_sb, s_q256; mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_a, %rd_sb, %rd_off;
    st.shared.f32 [%rd_a], %f_qv;

    mul.lo.u32 %r_i, %r_kvh, %r_ms; mul.lo.u32 %r_i, %r_i, %r_hd;
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_kb, %rd_kvk, %rd_off;
    add.u64 %rd_vb, %rd_kvv, %rd_off;

    mov.u64 %rd_sb, q4_smem;
    setp.eq.u32 %p_lane0, %r_lane, 0;
    setp.eq.u32 %p_tid0, %r_tid, 0;
    mov.f32 %f_max, 0fFF800000;
    mov.u32 %r_t, 0;
L_Q4G_SC:
    setp.ge.u32 %p_loop, %r_t, %r_seq;
    @%p_loop bra L_Q4G_EXP;
    mad.lo.u32 %r_i, %r_t, %r_hd, %r_tid;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_a, %rd_kb, %rd_off;
    ld.global.f32 %f_kv, [%rd_a];
    mul.f32 %f_dot, %f_qv, %f_kv;
    mov.b32 %b_v, %f_dot; shfl.sync.down.b32 %b_s, %b_v, 16, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_dot, %f_dot, %f_tmp;
    mov.b32 %b_v, %f_dot; shfl.sync.down.b32 %b_s, %b_v, 8, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_dot, %f_dot, %f_tmp;
    mov.b32 %b_v, %f_dot; shfl.sync.down.b32 %b_s, %b_v, 4, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_dot, %f_dot, %f_tmp;
    mov.b32 %b_v, %f_dot; shfl.sync.down.b32 %b_s, %b_v, 2, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_dot, %f_dot, %f_tmp;
    mov.b32 %b_v, %f_dot; shfl.sync.down.b32 %b_s, %b_v, 1, 31, 0xffffffff; mov.b32 %f_tmp, %b_s; add.f32 %f_dot, %f_dot, %f_tmp;
    mov.u64 %rd_a, s_red256;
    @%p_lane0 mul.wide.u32 %rd_off, %r_warp, 4;
    @%p_lane0 add.u64 %rd_a, %rd_a, %rd_off;
    @%p_lane0 st.shared.f32 [%rd_a], %f_dot;
    bar.sync 0;
    @%p_tid0 mov.f32 %f_dot, 0f00000000;
    @%p_tid0 mov.u32 %r_i, 0;
L_Q4G_WR:
    @!%p_tid0 bra L_Q4G_WR_SKIP;
    setp.ge.u32 %p_loop, %r_i, %r_nw;
    @%p_loop bra L_Q4G_WR_END;
    mov.u64 %rd_a, s_red256; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_a, %rd_a, %rd_off;
    ld.shared.f32 %f_tmp, [%rd_a]; add.f32 %f_dot, %f_dot, %f_tmp;
    add.u32 %r_i, %r_i, 1;
    bra L_Q4G_WR;
L_Q4G_WR_END:
    mul.f32 %f_dot, %f_dot, %f_sc;
    mul.wide.u32 %rd_off, %r_t, 4; add.u64 %rd_a, %rd_sb, %rd_off;
    st.shared.f32 [%rd_a], %f_dot;
    setp.gt.f32 %p_gt, %f_dot, %f_max;
    @%p_gt mov.f32 %f_max, %f_dot;
L_Q4G_WR_SKIP:
    bar.sync 0;
    add.u32 %r_t, %r_t, 1;
    bra L_Q4G_SC;

L_Q4G_EXP:
    @!%p_tid0 bra L_Q4G_EXP_WAIT;
    mov.f32 %f_sum, 0f00000000;
    mov.u32 %r_t, 0;
L_Q4G_EL:
    setp.ge.u32 %p_loop, %r_t, %r_seq;
    @%p_loop bra L_Q4G_EL_END;
    mul.wide.u32 %rd_off, %r_t, 4; add.u64 %rd_a, %rd_sb, %rd_off;
    ld.shared.f32 %f_tmp, [%rd_a];
    sub.f32 %f_tmp, %f_tmp, %f_max;
    mul.f32 %f_tmp, %f_tmp, 0f3FB8AA3B;
    ex2.approx.f32 %f_tmp, %f_tmp;
    st.shared.f32 [%rd_a], %f_tmp;
    add.f32 %f_sum, %f_sum, %f_tmp;
    add.u32 %r_t, %r_t, 1;
    bra L_Q4G_EL;
L_Q4G_EL_END:
    max.f32 %f_sum, %f_sum, 0f2B8CBCCC; // 1e-12
    rcp.rn.f32 %f_inv, %f_sum;
    mov.u64 %rd_a, s_red256; st.shared.f32 [%rd_a], %f_inv;

L_Q4G_EXP_WAIT:
    bar.sync 0;
    mov.u64 %rd_a, s_red256; ld.shared.f32 %f_inv, [%rd_a];
    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_t, 0;
L_Q4G_V:
    setp.ge.u32 %p_loop, %r_t, %r_seq;
    @%p_loop bra L_Q4G_ST;
    mul.wide.u32 %rd_off, %r_t, 4; add.u64 %rd_a, %rd_sb, %rd_off;
    ld.shared.f32 %f_prob, [%rd_a];
    mul.f32 %f_prob, %f_prob, %f_inv;
    mad.lo.u32 %r_i, %r_t, %r_hd, %r_tid;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_a, %rd_vb, %rd_off;
    ld.global.f32 %f_kv, [%rd_a];
    fma.rn.f32 %f_acc, %f_prob, %f_kv, %f_acc;
    add.u32 %r_t, %r_t, 1;
    bra L_Q4G_V;

L_Q4G_ST:
    mad.lo.u32 %r_i, %r_qh, %r_hd, %r_tid;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_a, %rd_out, %rd_off;
    st.global.f32 [%rd_a], %f_acc;
L_Q4G_DONE:
    ret;
}
"#;

#[inline]
fn sigmoid_f32(v: f32) -> f32 {
    1.0 / (1.0 + (-v.clamp(-40.0, 40.0)).exp())
}

#[inline]
fn silu_f32(v: f32) -> f32 {
    v * sigmoid_f32(v)
}

#[inline]
fn softplus_f32(v: f32) -> f32 {
    if v > 20.0 {
        v
    } else {
        (1.0 + v.clamp(-40.0, 20.0).exp()).ln()
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn group_rms_norm_cpu(x: &[f32], w: &[f32], gs: usize, eps: f32, out: &mut [f32]) {
    let ng = x.len() / gs;
    for g in 0..ng {
        let s = g * gs;
        let ms: f32 = x[s..s + gs].iter().map(|v| v * v).sum::<f32>() / (gs as f32);
        let inv = 1.0 / (ms + eps).sqrt();
        for i in 0..gs {
            out[s + i] = x[s + i] * inv * w[s + i];
        }
    }
}

fn unpack_4p_from_blob(payload: &[u8], cref: &Core4PRef) -> Result<Core4PlaneBalanced> {
    let raw = read_blob(payload, &cref.blob)?;
    let p_len = cref.out_dim * (cref.in_dim / 4);
    let sc_len = cref.out_dim * 4;
    if raw.len() != p_len * 4 + sc_len {
        bail!(
            "4P blob size mismatch: {} vs {}",
            raw.len(),
            p_len * 4 + sc_len
        );
    }
    let planes = [
        raw[0..p_len].to_vec(),
        raw[p_len..p_len * 2].to_vec(),
        raw[p_len * 2..p_len * 3].to_vec(),
        raw[p_len * 3..p_len * 4].to_vec(),
    ];
    let scales = raw[p_len * 4..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(Core4PlaneBalanced {
        out_dim: cref.out_dim,
        in_dim: cref.in_dim,
        planes_2bpw: planes,
        row_step_scales: scales,
    })
}

fn parse_mp2p_slice(blob: &[u8], out_dim: usize, in_dim: usize, g: usize) -> MultiPlane2P3to1 {
    let p_len = out_dim * (in_dim / 4);
    let sc_len = out_dim * (in_dim / g) * 4;
    MultiPlane2P3to1 {
        out_dim,
        in_dim,
        group_size: g,
        plane1_2bpw: blob[..p_len].to_vec(),
        plane2_2bpw: blob[p_len..p_len * 2].to_vec(),
        group_scales: blob[p_len * 2..p_len * 2 + sc_len]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    }
}

fn build_partial_rope_tables(max_seq: usize, rope_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = rope_dim / 2;
    let mut cos_t = vec![0.0f32; max_seq * half];
    let mut sin_t = vec![0.0f32; max_seq * half];
    for pos in 0..max_seq {
        for i in 0..half {
            let inv_f = 1.0 / theta.powf((2 * i) as f32 / (rope_dim as f32));
            let ang = (pos as f32) * inv_f;
            cos_t[pos * half + i] = ang.cos();
            sin_t[pos * half + i] = ang.sin();
        }
    }
    (cos_t, sin_t)
}

/// Exact CPU reference forward step (used by tiny synthetic unit test parity check).
pub fn cpu_forward_qwen4_tokens(
    archive: &LoadedQwen4V3Archive,
    token_ids: &[u32],
    max_seq: usize,
) -> Result<Vec<f32>> {
    let m = &archive.manifest;
    let pay = archive.payload();
    let d = m.hidden_size;
    let hc = m.hc_count;
    let hc_dim = d * hc;
    let lay = archive.layout;
    let (rope_cos, rope_sin) = build_partial_rope_tables(max_seq, m.rope_dim, m.rope_theta);

    let ssm_key_dim = m.ssm_k_heads * m.ssm_head_dim;
    let ssm_val_dim = m.ssm_v_heads * m.ssm_head_dim;
    let ssm_qkv_dim = 2 * ssm_key_dim + ssm_val_dim;

    let mut conv_states = vec![vec![0.0f32; ssm_qkv_dim * 3]; m.num_layers];
    let mut ssm_states =
        vec![vec![0.0f32; m.ssm_v_heads * m.ssm_head_dim * m.ssm_head_dim]; m.num_layers];
    let mut kv_k = vec![vec![0.0f32; m.num_kv_heads * max_seq * m.head_dim]; m.num_layers];
    let mut kv_v = vec![vec![0.0f32; m.num_kv_heads * max_seq * m.head_dim]; m.num_layers];
    let mut ple_hist: Vec<Vec<f32>> = Vec::new();
    let mut tok_hist: Vec<u32> = Vec::new();
    let mut last_logits = Vec::new();

    let run_hc_read = |hyper: &[f32],
                       norm_b: &TbaseBlob,
                       down_r: &Core4PRef,
                       up_r: &Core4PRef,
                       inj_b: Option<&TbaseBlob>|
     -> Result<(Vec<f32>, Vec<f32>)> {
        let w_n = read_f32_blob(pay, norm_b)?;
        let mut h_n = vec![0.0f32; hc_dim];
        group_rms_norm_cpu(hyper, &w_n, d, m.rms_norm_eps, &mut h_n);
        let mut h_q = vec![0i8; hc_dim];
        let asc = crate::kernels::quantize_act_i8(&h_n, &mut h_q);
        let w_d = unpack_4p_from_blob(pay, down_r)?;
        let mut low = vec![0.0f32; m.hc_low_rank];
        gemv_4plane_core_cpu(&w_d, &h_q, asc, &mut low);
        for v in &mut low {
            *v = silu_f32(*v / (hc as f32));
        }
        let mut low_q = vec![0i8; m.hc_low_rank];
        let lsc = crate::kernels::quantize_act_i8(&low, &mut low_q);
        let w_u = unpack_4p_from_blob(pay, up_r)?;
        let mut up = vec![0.0f32; hc_dim];
        gemv_4plane_core_cpu(&w_u, &low_q, lsc, &mut up);
        let mut mixed = vec![0.0f32; d];
        for j in 0..d {
            let mut acc = 0.0f32;
            for s in 0..hc {
                acc += h_n[s * d + j] * sigmoid_f32(up[s * d + j]);
            }
            mixed[j] = acc / (hc as f32);
        }
        let inj = if let Some(ib) = inj_b {
            let wi = read_f32_blob(pay, ib)?;
            (0..hc)
                .map(|s| {
                    2.0 * sigmoid_f32(
                        dot_f32(&wi[s * hc_dim..(s + 1) * hc_dim], &h_n) / (hc as f32),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok((mixed, inj))
    };

    for (pos, &tid) in token_ids.iter().enumerate() {
        let mut emb = vec![0.0f32; d];
        archive.embed_q8_0_row(tid, &mut emb)?;
        let mut hyper = vec![0.0f32; hc_dim];
        for s in 0..hc {
            hyper[s * d..(s + 1) * d].copy_from_slice(&emb);
        }
        tok_hist.push(tid);
        let eos = m.ple_config.eos_token_id;
        let t0 = *tok_hist.last().unwrap_or(&eos);
        let t1 = if tok_hist.len() >= 2 {
            tok_hist[tok_hist.len() - 2]
        } else {
            eos
        };
        let t2 = if tok_hist.len() >= 3 {
            tok_hist[tok_hist.len() - 3]
        } else {
            eos
        };

        for (l, lm) in m.layers.iter().enumerate() {
            if let Some(pm) = &lm.ple {
                let mut p_emb = vec![0.0f32; d];
                archive.ple_embed_token([t0, t1, t2], &mut p_emb)?;
                let wk = read_f32_blob(pay, &pm.ple_key_f32)?;
                let wv = read_f32_blob(pay, &pm.ple_value_f32)?;
                let nk = read_f32_blob(pay, &pm.ple_norm_key_f32)?;
                let nq = read_f32_blob(pay, &pm.ple_norm_query_f32)?;
                let nc = read_f32_blob(pay, &pm.ple_norm_conv_f32)?;
                let cv = read_f32_blob(pay, &pm.ple_conv1d_f32)?;
                let mut k_raw = vec![0.0f32; hc_dim];
                for r in 0..hc_dim {
                    k_raw[r] = dot_f32(&wk[r * d..(r + 1) * d], &p_emb);
                }
                let mut val = vec![0.0f32; d];
                for r in 0..d {
                    val[r] = dot_f32(&wv[r * d..(r + 1) * d], &p_emb);
                }
                let mut kn = vec![0.0f32; hc_dim];
                let mut qn = vec![0.0f32; hc_dim];
                group_rms_norm_cpu(&k_raw, &nk, d, m.rms_norm_eps, &mut kn);
                group_rms_norm_cpu(&hyper, &nq, d, m.rms_norm_eps, &mut qn);
                let mut gated = vec![0.0f32; hc_dim];
                for s in 0..hc {
                    let g_raw = dot_f32(&kn[s * d..(s + 1) * d], &qn[s * d..(s + 1) * d])
                        / (d as f32).sqrt();
                    let g_sh = g_raw.abs().max(1e-6).sqrt() * g_raw.signum();
                    let sig = sigmoid_f32(g_sh);
                    for j in 0..d {
                        gated[s * d + j] = sig * val[j];
                    }
                }
                let mut gn = vec![0.0f32; hc_dim];
                group_rms_norm_cpu(&gated, &nc, d, m.rms_norm_eps, &mut gn);
                ple_hist.push(gn);
                for j in 0..hc_dim {
                    let mut acc = 0.0f32;
                    for ki in 0..4usize {
                        let back = (3 - ki) * 3;
                        if ple_hist.len() > back {
                            acc += ple_hist[ple_hist.len() - 1 - back][j] * cv[j * 4 + ki];
                        }
                    }
                    hyper[j] += gated[j] + silu_f32(acc);
                }
            }

            let (mixed, inj_w) = run_hc_read(
                &hyper,
                &lm.hc_attn_norm_f32,
                &lm.hc_attn_down,
                &lm.hc_attn_up,
                Some(&lm.hc_attn_inject_f32),
            )?;
            let mut xq = vec![0i8; d];
            let xsc = crate::kernels::quantize_act_i8(&mixed, &mut xq);

            let sub_out = if let Some(dn) = &lm.deltanet {
                let w_qkv = unpack_4p_from_blob(pay, &dn.attn_qkv)?;
                let w_gate = unpack_4p_from_blob(pay, &dn.attn_gate)?;
                let w_out = unpack_4p_from_blob(pay, &dn.ssm_out)?;
                let w_a = read_f32_blob(pay, &dn.ssm_alpha_f32)?;
                let w_b = read_f32_blob(pay, &dn.ssm_beta_f32)?;
                let w_conv = read_f32_blob(pay, &dn.ssm_conv1d_f32)?;
                let ssm_a = read_f32_blob(pay, &dn.ssm_a_f32)?;
                let ssm_dt = read_f32_blob(pay, &dn.ssm_dt_bias_f32)?;
                let ssm_norm = read_f32_blob(pay, &dn.ssm_norm_f32)?;

                let mut qkv_raw = vec![0.0f32; ssm_qkv_dim];
                let mut z = vec![0.0f32; ssm_val_dim];
                gemv_4plane_core_cpu(&w_qkv, &xq, xsc, &mut qkv_raw);
                gemv_4plane_core_cpu(&w_gate, &xq, xsc, &mut z);

                let mut qkv_c = vec![0.0f32; ssm_qkv_dim];
                for ch in 0..ssm_qkv_dim {
                    let s0 = conv_states[l][ch * 3];
                    let s1 = conv_states[l][ch * 3 + 1];
                    let s2 = conv_states[l][ch * 3 + 2];
                    let s3 = qkv_raw[ch];
                    conv_states[l][ch * 3] = s1;
                    conv_states[l][ch * 3 + 1] = s2;
                    conv_states[l][ch * 3 + 2] = s3;
                    let w = &w_conv[ch * 4..ch * 4 + 4];
                    qkv_c[ch] = silu_f32(s0 * w[0] + s1 * w[1] + s2 * w[2] + s3 * w[3]);
                }

                let hd = m.ssm_head_dim;
                let mut dn_out = vec![0.0f32; ssm_val_dim];
                let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
                for vh in 0..m.ssm_v_heads {
                    let kh = vh % m.ssm_k_heads;
                    let q_src = &qkv_c[kh * hd..(kh + 1) * hd];
                    let k_src = &qkv_c[ssm_key_dim + kh * hd..ssm_key_dim + (kh + 1) * hd];
                    let v_src = &qkv_c[2 * ssm_key_dim + vh * hd..2 * ssm_key_dim + (vh + 1) * hd];
                    let qn_inv = (q_src.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                    let kn_inv = (k_src.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                    let q: Vec<f32> = q_src.iter().map(|v| v / qn_inv * inv_sqrt_hd).collect();
                    let k: Vec<f32> = k_src.iter().map(|v| v / kn_inv).collect();
                    let a_v = dot_f32(&w_a[vh * d..(vh + 1) * d], &mixed);
                    let b_v = dot_f32(&w_b[vh * d..(vh + 1) * d], &mixed);
                    let beta = sigmoid_f32(b_v);
                    let dec = (ssm_a[vh] * softplus_f32(a_v + ssm_dt[vh])).exp();
                    let st = &mut ssm_states[l][vh * hd * hd..(vh + 1) * hd * hd];
                    for v_i in st.iter_mut() {
                        *v_i *= dec;
                    }
                    let mut kv_mem = vec![0.0f32; hd];
                    for j in 0..hd {
                        let kj = k[j];
                        for i in 0..hd {
                            kv_mem[i] += st[j * hd + i] * kj;
                        }
                    }
                    let delta: Vec<f32> = (0..hd).map(|i| (v_src[i] - kv_mem[i]) * beta).collect();
                    let mut o = vec![0.0f32; hd];
                    for j in 0..hd {
                        let kj = k[j];
                        let qj = q[j];
                        for i in 0..hd {
                            st[j * hd + i] += kj * delta[i];
                            o[i] += st[j * hd + i] * qj;
                        }
                    }
                    let mut o_n = vec![0.0f32; hd];
                    group_rms_norm_cpu(&o, &ssm_norm, hd, m.rms_norm_eps, &mut o_n);
                    for i in 0..hd {
                        dn_out[vh * hd + i] = o_n[i] * sigmoid_f32(z[vh * hd + i]);
                    }
                }
                let mut dq = vec![0i8; ssm_val_dim];
                let dsc = crate::kernels::quantize_act_i8(&dn_out, &mut dq);
                let mut out = vec![0.0f32; d];
                gemv_4plane_core_cpu(&w_out, &dq, dsc, &mut out);
                out
            } else if let Some(at) = &lm.attention {
                let w_q = unpack_4p_from_blob(pay, &at.attn_q)?;
                let w_k = unpack_4p_from_blob(pay, &at.attn_k)?;
                let w_v = unpack_4p_from_blob(pay, &at.attn_v)?;
                let w_o = unpack_4p_from_blob(pay, &at.attn_output)?;
                let qn = read_f32_blob(pay, &at.attn_q_norm_f32)?;
                let kn = read_f32_blob(pay, &at.attn_k_norm_f32)?;
                let hd = m.head_dim;
                let half = m.rope_dim / 2;
                let mut qg = vec![0.0f32; m.num_attention_heads * hd * 2];
                let mut k = vec![0.0f32; m.num_kv_heads * hd];
                let mut v = vec![0.0f32; m.num_kv_heads * hd];
                gemv_4plane_core_cpu(&w_q, &xq, xsc, &mut qg);
                gemv_4plane_core_cpu(&w_k, &xq, xsc, &mut k);
                gemv_4plane_core_cpu(&w_v, &xq, xsc, &mut v);

                let c_row = &rope_cos[pos * half..(pos + 1) * half];
                let s_row = &rope_sin[pos * half..(pos + 1) * half];
                let mut q = vec![0.0f32; m.num_attention_heads * hd];
                for h in 0..m.num_attention_heads {
                    group_rms_norm_cpu(
                        &qg[h * hd * 2..h * hd * 2 + hd],
                        &qn,
                        hd,
                        m.rms_norm_eps,
                        &mut q[h * hd..(h + 1) * hd],
                    );
                    for i in 0..half {
                        let x1 = q[h * hd + i];
                        let x2 = q[h * hd + i + half];
                        q[h * hd + i] = x1 * c_row[i] - x2 * s_row[i];
                        q[h * hd + i + half] = x2 * c_row[i] + x1 * s_row[i];
                    }
                }
                let mut kn_out = vec![0.0f32; m.num_kv_heads * hd];
                for h in 0..m.num_kv_heads {
                    group_rms_norm_cpu(
                        &k[h * hd..(h + 1) * hd],
                        &kn,
                        hd,
                        m.rms_norm_eps,
                        &mut kn_out[h * hd..(h + 1) * hd],
                    );
                    for i in 0..half {
                        let x1 = kn_out[h * hd + i];
                        let x2 = kn_out[h * hd + i + half];
                        kn_out[h * hd + i] = x1 * c_row[i] - x2 * s_row[i];
                        kn_out[h * hd + i + half] = x2 * c_row[i] + x1 * s_row[i];
                    }
                    let dst = (h * max_seq + pos) * hd;
                    kv_k[l][dst..dst + hd].copy_from_slice(&kn_out[h * hd..(h + 1) * hd]);
                    kv_v[l][dst..dst + hd].copy_from_slice(&v[h * hd..(h + 1) * hd]);
                }
                let rep = m.num_attention_heads / m.num_kv_heads;
                let sc_att = 1.0 / (hd as f32).sqrt();
                let mut aout = vec![0.0f32; m.num_attention_heads * hd];
                for qh in 0..m.num_attention_heads {
                    let kvh = qh / rep;
                    let mut scores = vec![0.0f32; pos + 1];
                    let mut smax = f32::NEG_INFINITY;
                    for (t, slot) in scores.iter_mut().enumerate() {
                        let ko = (kvh * max_seq + t) * hd;
                        let val =
                            dot_f32(&q[qh * hd..(qh + 1) * hd], &kv_k[l][ko..ko + hd]) * sc_att;
                        *slot = val;
                        smax = smax.max(val);
                    }
                    let mut ssum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - smax).exp();
                        ssum += *s;
                    }
                    for (t, &pr) in scores.iter().enumerate() {
                        let p = pr / ssum.max(1e-12);
                        let vo = (kvh * max_seq + t) * hd;
                        for j in 0..hd {
                            aout[qh * hd + j] += p * kv_v[l][vo + j];
                        }
                    }
                    for j in 0..hd {
                        aout[qh * hd + j] *= sigmoid_f32(qg[qh * hd * 2 + hd + j]);
                    }
                }
                let mut aq = vec![0i8; m.num_attention_heads * hd];
                let asc = crate::kernels::quantize_act_i8(&aout, &mut aq);
                let mut out = vec![0.0f32; d];
                gemv_4plane_core_cpu(&w_o, &aq, asc, &mut out);
                out
            } else {
                vec![0.0f32; d]
            };

            for s in 0..hc {
                for j in 0..d {
                    hyper[s * d + j] += inj_w[s] * sub_out[j];
                }
            }

            let (mixed_m, inj_m) = run_hc_read(
                &hyper,
                &lm.hc_ffn_norm_f32,
                &lm.hc_ffn_down,
                &lm.hc_ffn_up,
                Some(&lm.hc_ffn_inject_f32),
            )?;
            let routes = route_top_k(&archive.routers[l], &mixed_m, m.num_experts, d, m.top_k);
            let mut moe_out = vec![0.0f32; d];
            for (eid, w) in routes {
                let eb = archive.expert_bytes(l, eid)?;
                let gm = parse_mp2p_slice(&eb[..lay.gate_bytes], lay.ff, lay.d, lay.g);
                let um = parse_mp2p_slice(
                    &eb[lay.up_base..lay.up_base + lay.gate_bytes],
                    lay.ff,
                    lay.d,
                    lay.g,
                );
                let dm = parse_mp2p_slice(&eb[lay.down_base..], lay.d, lay.ff, lay.g);
                let y = swiglu_2plane_cpu(&gm, &um, &dm, &mixed_m, false);
                for j in 0..d {
                    moe_out[j] += w * y[j];
                }
            }
            let sb = archive.shared_expert_bytes(l)?;
            let alpha = sigmoid_f32(dot_f32(&archive.shared_gates[l], &mixed_m));
            let sgm = parse_mp2p_slice(&sb[..lay.gate_bytes], lay.ff, lay.d, lay.g);
            let sum = parse_mp2p_slice(
                &sb[lay.up_base..lay.up_base + lay.gate_bytes],
                lay.ff,
                lay.d,
                lay.g,
            );
            let sdm = parse_mp2p_slice(&sb[lay.down_base..], lay.d, lay.ff, lay.g);
            let sy = swiglu_2plane_cpu(&sgm, &sum, &sdm, &mixed_m, false);
            for j in 0..d {
                moe_out[j] += alpha * sy[j];
            }
            for s in 0..hc {
                for j in 0..d {
                    hyper[s * d + j] += inj_m[s] * moe_out[j];
                }
            }
        }

        if pos + 1 == token_ids.len() {
            let (fx, _) = run_hc_read(
                &hyper,
                &m.output_hc_norm_f32,
                &m.output_hc_down,
                &m.output_hc_up,
                None,
            )?;
            let h_c = read_blob(pay, &m.head_i8_codes)?;
            let h_s = read_f32_blob(pay, &m.head_i8_scales)?;
            last_logits = (0..m.vocab_size)
                .map(|v| {
                    let row = &h_c[v * d..(v + 1) * d];
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += (row[i] as i8 as f32) * fx[i];
                    }
                    dot * h_s[v]
                })
                .collect();
        }
    }
    Ok(last_logits)
}

#[cfg(all(target_os = "linux", not(target_env = "musl")))]
mod gpu_q4 {
    use super::*;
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

    unsafe fn sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T> {
        let cname = CString::new(name)?;
        let ptr = libc::dlsym(lib, cname.as_ptr());
        if ptr.is_null() {
            bail!("libcuda.so.1 missing `{name}`");
        }
        Ok(std::mem::transmute_copy(&ptr))
    }

    fn check(rc: CuResult, ctx: &str) -> Result<()> {
        if rc != CUDA_SUCCESS {
            bail!("CUDA error {rc} in {ctx}");
        }
        Ok(())
    }

    fn load_ptx(api: &CudaApi, src: &str, label: &str) -> Result<CuModule> {
        let ptx_c = CString::new(src)?;
        let mut err_buf = vec![0u8; 8192];
        let mut opts = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut vals: [*mut c_void; 2] = [
            err_buf.as_mut_ptr() as *mut c_void,
            err_buf.len() as *mut c_void,
        ];
        let mut m: CuModule = std::ptr::null_mut();
        let rc = unsafe {
            (api.cu_module_load_data_ex)(
                &mut m,
                ptx_c.as_ptr() as *const c_void,
                2,
                opts.as_mut_ptr(),
                vals.as_mut_ptr(),
            )
        };
        if rc != CUDA_SUCCESS {
            let nul = err_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(err_buf.len());
            bail!(
                "{label} PTX JIT failed (rc={rc}): {}",
                String::from_utf8_lossy(&err_buf[..nul])
            );
        }
        Ok(m)
    }

    fn get_fn(api: &CudaApi, m: CuModule, name: &str) -> Result<CuFunction> {
        let c = CString::new(name)?;
        let mut f: CuFunction = std::ptr::null_mut();
        check(
            unsafe { (api.cu_module_get_function)(&mut f, m, c.as_ptr()) },
            name,
        )?;
        Ok(f)
    }

    fn alloc_dev(
        api: &CudaApi,
        all_allocs: &mut Vec<CuDevicePtr>,
        bytes: usize,
    ) -> Result<CuDevicePtr> {
        let mut p: CuDevicePtr = 0;
        check(
            unsafe { (api.cu_mem_alloc_v2)(&mut p, bytes.max(4)) },
            "cuMemAlloc",
        )?;
        all_allocs.push(p);
        Ok(p)
    }

    fn upload_dev(
        api: &CudaApi,
        all_allocs: &mut Vec<CuDevicePtr>,
        bytes: &[u8],
    ) -> Result<CuDevicePtr> {
        let p = alloc_dev(api, all_allocs, bytes.len())?;
        if !bytes.is_empty() {
            check(
                unsafe { (api.cu_memcpy_htod_v2)(p, bytes.as_ptr() as *const c_void, bytes.len()) },
                "cuMemcpyHtoD",
            )?;
        }
        Ok(p)
    }

    #[derive(Clone, Copy)]
    struct Gpu4P {
        d_w: [CuDevicePtr; 4],
        d_steps: CuDevicePtr,
        out_dim: u32,
        blocks_128: u32,
    }

    fn upload_4p_ref(
        api: &CudaApi,
        all_allocs: &mut Vec<CuDevicePtr>,
        pay: &[u8],
        cref: &Core4PRef,
    ) -> Result<Gpu4P> {
        let raw = read_blob(pay, &cref.blob)?;
        let p_len = cref.out_dim * (cref.in_dim / 4);
        Ok(Gpu4P {
            d_w: [
                upload_dev(api, all_allocs, &raw[0..p_len])?,
                upload_dev(api, all_allocs, &raw[p_len..p_len * 2])?,
                upload_dev(api, all_allocs, &raw[p_len * 2..p_len * 3])?,
                upload_dev(api, all_allocs, &raw[p_len * 3..p_len * 4])?,
            ],
            d_steps: upload_dev(api, all_allocs, &raw[p_len * 4..])?,
            out_dim: cref.out_dim as u32,
            blocks_128: (cref.in_dim / 128) as u32,
        })
    }

    struct GpuHc {
        d_norm: CuDevicePtr,
        down: Gpu4P,
        up: Gpu4P,
        inject_cpu: Option<Vec<f32>>,
    }

    struct GpuPle {
        ple_key: Vec<f32>,
        ple_value: Vec<f32>,
        norm_key: Vec<f32>,
        norm_query: Vec<f32>,
        norm_conv: Vec<f32>,
        conv1d: Vec<f32>,
    }

    struct GpuDeltaNet {
        qkv: Gpu4P,
        gate: Gpu4P,
        ssm_out: Gpu4P,
        alpha_cpu: Vec<f32>,
        beta_cpu: Vec<f32>,
        ssm_a_cpu: Vec<f32>,
        ssm_dt_cpu: Vec<f32>,
        d_conv_w: CuDevicePtr,
        d_ssm_norm: CuDevicePtr,
        d_conv_state: CuDevicePtr,
        d_ssm_state: CuDevicePtr,
    }

    struct GpuAttn {
        q: Gpu4P,
        k: Gpu4P,
        v: Gpu4P,
        o: Gpu4P,
        d_q_norm: CuDevicePtr,
        d_k_norm: CuDevicePtr,
        d_kv_k: CuDevicePtr,
        d_kv_v: CuDevicePtr,
    }

    struct GpuLayer {
        hc_attn: GpuHc,
        hc_ffn: GpuHc,
        ple: Option<GpuPle>,
        dn: Option<GpuDeltaNet>,
        at: Option<GpuAttn>,
        d_shared: CuDevicePtr,
    }

    pub struct Qwen4V3GpuEngine {
        api: CudaApi,
        ctx: CuContext,
        mod_base: CuModule,
        mod_mp: CuModule,
        mod_q4: CuModule,
        pub device_name: String,

        fn_q8_tok: CuFunction,
        fn_q8_g128: CuFunction,
        fn_gemv_4p: CuFunction,
        fn_gemv_2p_g32: CuFunction,
        fn_silu_mul: CuFunction,
        fn_lm_head: CuFunction,
        fn_verify_zero: CuFunction,
        fn_axpy: CuFunction,
        fn_group_rms: CuFunction,
        fn_silu_scale: CuFunction,
        fn_hc_mix: CuFunction,
        fn_hc_inj: CuFunction,
        fn_dn_step: CuFunction,
        fn_shift_qk: CuFunction,
        fn_qk_prep: CuFunction,
        fn_mul_sig_gate: CuFunction,
        fn_kv_push: CuFunction,
        fn_gqa: CuFunction,

        d: u32,
        hc: u32,
        hc_dim: u32,
        hc_rank: u32,
        n_h: u32,
        n_kv: u32,
        hd: u32,
        rope_dim: u32,
        ssm_nk: u32,
        ssm_nv: u32,
        ssm_hd: u32,
        max_seq: u32,
        vocab: u32,
        rms_eps: f32,
        layout: ExpertLayout,

        rope_cos: Vec<f32>,
        rope_sin: Vec<f32>,
        d_rope_cos_cur: CuDevicePtr,
        d_rope_sin_cur: CuDevicePtr,

        d_head_codes: CuDevicePtr,
        d_head_scales: CuDevicePtr,
        out_hc: GpuHc,
        layers: Vec<GpuLayer>,

        d_slot_pool: CuDevicePtr,
        pub total_slots: usize,
        pub pinned_slots: usize,
        pub lru_slots: usize,
        slot_map: HashMap<(usize, usize), usize>,
        slot_owner: Vec<Option<(usize, usize)>>,
        slot_last_used: Vec<u64>,
        clock: u64,
        pub cache_hits: u64,
        pub cache_misses: u64,
        pub pcie_streamed_bytes: u64,

        // Ephemeral state & scratch
        ple_hist: Vec<Vec<f32>>,
        tok_hist: Vec<u32>,
        d_hyper: CuDevicePtr,
        d_hnorm: CuDevicePtr,
        d_low: CuDevicePtr,
        d_up: CuDevicePtr,
        d_mixed: CuDevicePtr,
        d_xq: CuDevicePtr,
        d_act_scale: CuDevicePtr,
        d_xas: CuDevicePtr,
        d_qkv: CuDevicePtr,
        d_z: CuDevicePtr,
        d_dn_out: CuDevicePtr,
        d_dn_q: CuDevicePtr,
        d_dec: CuDevicePtr,
        d_beta: CuDevicePtr,
        d_qg: CuDevicePtr,
        d_q_rot: CuDevicePtr,
        d_k_raw: CuDevicePtr,
        d_k_rot: CuDevicePtr,
        d_v_raw: CuDevicePtr,
        d_attn_out: CuDevicePtr,
        d_sub_out: CuDevicePtr,
        d_inj_w: CuDevicePtr,
        d_gate: CuDevicePtr,
        d_up_m: CuDevicePtr,
        d_mid: CuDevicePtr,
        d_mq: CuDevicePtr,
        d_mas: CuDevicePtr,
        d_down: CuDevicePtr,
        d_moe_out: CuDevicePtr,
        d_logits: CuDevicePtr,
        d_zero_flag: CuDevicePtr,
        ephemeral_regions: Vec<(CuDevicePtr, usize)>,
        all_allocs: Vec<CuDevicePtr>,
    }

    unsafe impl Send for Qwen4V3GpuEngine {}

    impl Qwen4V3GpuEngine {
        pub fn try_new(
            archive: &LoadedQwen4V3Archive,
            max_seq: usize,
            vram_cache_mb: usize,
            pin_ratio: f32,
        ) -> Result<Option<Self>> {
            let lib_name = CString::new("libcuda.so.1")?;
            let lib = unsafe { libc::dlopen(lib_name.as_ptr(), libc::RTLD_LAZY) };
            if lib.is_null() {
                return Ok(None);
            }
            let api = unsafe {
                CudaApi {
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
                }
            };
            if unsafe { (api.cu_init)(0) } != CUDA_SUCCESS {
                return Ok(None);
            }
            let mut dev: CuDevice = 0;
            if unsafe { (api.cu_device_get)(&mut dev, 0) } != CUDA_SUCCESS {
                return Ok(None);
            }
            let mut nbuf = [0u8; 128];
            check(
                unsafe { (api.cu_device_get_name)(nbuf.as_mut_ptr() as *mut c_char, 128, dev) },
                "name",
            )?;
            let nul = nbuf.iter().position(|&b| b == 0).unwrap_or(128);
            let device_name = String::from_utf8_lossy(&nbuf[..nul]).to_string();

            let mut ctx: CuContext = std::ptr::null_mut();
            check(
                unsafe { (api.cu_ctx_create_v2)(&mut ctx, 0, dev) },
                "ctx_create",
            )?;

            let mod_base = load_ptx(&api, crate::cuda::PTX_SRC, "PTX_SRC")?;
            let mod_mp = load_ptx(
                &api,
                crate::multiplane::MULTIPLANE_PTX_SRC,
                "MULTIPLANE_PTX_SRC",
            )?;
            let mod_q4 = load_ptx(&api, QWEN4_V3_PTX_SRC, "QWEN4_V3_PTX_SRC")?;

            let m = &archive.manifest;
            let pay = archive.payload();
            let lay = archive.layout;
            let hc_dim = m.hidden_size * m.hc_count;
            let ssm_key_dim = m.ssm_k_heads * m.ssm_head_dim;
            let ssm_val_dim = m.ssm_v_heads * m.ssm_head_dim;
            let ssm_qkv_dim = 2 * ssm_key_dim + ssm_val_dim;
            let mut all_allocs = Vec::new();
            let mut ephemeral_regions = Vec::new();

            let d_head_codes =
                upload_dev(&api, &mut all_allocs, read_blob(pay, &m.head_i8_codes)?)?;
            let d_head_scales =
                upload_dev(&api, &mut all_allocs, read_blob(pay, &m.head_i8_scales)?)?;
            let out_hc = GpuHc {
                d_norm: upload_dev(
                    &api,
                    &mut all_allocs,
                    read_blob(pay, &m.output_hc_norm_f32)?,
                )?,
                down: upload_4p_ref(&api, &mut all_allocs, pay, &m.output_hc_down)?,
                up: upload_4p_ref(&api, &mut all_allocs, pay, &m.output_hc_up)?,
                inject_cpu: None,
            };

            let mut layers = Vec::with_capacity(m.layers.len());
            for (l_idx, lm) in m.layers.iter().enumerate() {
                let hc_attn = GpuHc {
                    d_norm: upload_dev(
                        &api,
                        &mut all_allocs,
                        read_blob(pay, &lm.hc_attn_norm_f32)?,
                    )?,
                    down: upload_4p_ref(&api, &mut all_allocs, pay, &lm.hc_attn_down)?,
                    up: upload_4p_ref(&api, &mut all_allocs, pay, &lm.hc_attn_up)?,
                    inject_cpu: Some(read_f32_blob(pay, &lm.hc_attn_inject_f32)?),
                };
                let hc_ffn = GpuHc {
                    d_norm: upload_dev(
                        &api,
                        &mut all_allocs,
                        read_blob(pay, &lm.hc_ffn_norm_f32)?,
                    )?,
                    down: upload_4p_ref(&api, &mut all_allocs, pay, &lm.hc_ffn_down)?,
                    up: upload_4p_ref(&api, &mut all_allocs, pay, &lm.hc_ffn_up)?,
                    inject_cpu: Some(read_f32_blob(pay, &lm.hc_ffn_inject_f32)?),
                };
                let ple = if let Some(pm) = &lm.ple {
                    Some(GpuPle {
                        ple_key: read_f32_blob(pay, &pm.ple_key_f32)?,
                        ple_value: read_f32_blob(pay, &pm.ple_value_f32)?,
                        norm_key: read_f32_blob(pay, &pm.ple_norm_key_f32)?,
                        norm_query: read_f32_blob(pay, &pm.ple_norm_query_f32)?,
                        norm_conv: read_f32_blob(pay, &pm.ple_norm_conv_f32)?,
                        conv1d: read_f32_blob(pay, &pm.ple_conv1d_f32)?,
                    })
                } else {
                    None
                };
                let dn = if let Some(dm) = &lm.deltanet {
                    let cs_b = ssm_qkv_dim * 3 * 4;
                    let ss_b = m.ssm_v_heads * m.ssm_head_dim * m.ssm_head_dim * 4;
                    let d_conv_state = alloc_dev(&api, &mut all_allocs, cs_b)?;
                    let d_ssm_state = alloc_dev(&api, &mut all_allocs, ss_b)?;
                    check(
                        unsafe { (api.cu_memset_d8_v2)(d_conv_state, 0, cs_b) },
                        "z_cs",
                    )?;
                    check(
                        unsafe { (api.cu_memset_d8_v2)(d_ssm_state, 0, ss_b) },
                        "z_ss",
                    )?;
                    ephemeral_regions.push((d_conv_state, cs_b));
                    ephemeral_regions.push((d_ssm_state, ss_b));
                    Some(GpuDeltaNet {
                        qkv: upload_4p_ref(&api, &mut all_allocs, pay, &dm.attn_qkv)?,
                        gate: upload_4p_ref(&api, &mut all_allocs, pay, &dm.attn_gate)?,
                        ssm_out: upload_4p_ref(&api, &mut all_allocs, pay, &dm.ssm_out)?,
                        alpha_cpu: read_f32_blob(pay, &dm.ssm_alpha_f32)?,
                        beta_cpu: read_f32_blob(pay, &dm.ssm_beta_f32)?,
                        ssm_a_cpu: read_f32_blob(pay, &dm.ssm_a_f32)?,
                        ssm_dt_cpu: read_f32_blob(pay, &dm.ssm_dt_bias_f32)?,
                        d_conv_w: upload_dev(
                            &api,
                            &mut all_allocs,
                            read_blob(pay, &dm.ssm_conv1d_f32)?,
                        )?,
                        d_ssm_norm: upload_dev(
                            &api,
                            &mut all_allocs,
                            read_blob(pay, &dm.ssm_norm_f32)?,
                        )?,
                        d_conv_state,
                        d_ssm_state,
                    })
                } else {
                    None
                };
                let at = if let Some(am) = &lm.attention {
                    let kv_b = m.num_kv_heads * max_seq * m.head_dim * 4;
                    let d_kv_k = alloc_dev(&api, &mut all_allocs, kv_b)?;
                    let d_kv_v = alloc_dev(&api, &mut all_allocs, kv_b)?;
                    ephemeral_regions.push((d_kv_k, kv_b));
                    ephemeral_regions.push((d_kv_v, kv_b));
                    Some(GpuAttn {
                        q: upload_4p_ref(&api, &mut all_allocs, pay, &am.attn_q)?,
                        k: upload_4p_ref(&api, &mut all_allocs, pay, &am.attn_k)?,
                        v: upload_4p_ref(&api, &mut all_allocs, pay, &am.attn_v)?,
                        o: upload_4p_ref(&api, &mut all_allocs, pay, &am.attn_output)?,
                        d_q_norm: upload_dev(
                            &api,
                            &mut all_allocs,
                            read_blob(pay, &am.attn_q_norm_f32)?,
                        )?,
                        d_k_norm: upload_dev(
                            &api,
                            &mut all_allocs,
                            read_blob(pay, &am.attn_k_norm_f32)?,
                        )?,
                        d_kv_k,
                        d_kv_v,
                    })
                } else {
                    None
                };
                let d_shared =
                    upload_dev(&api, &mut all_allocs, archive.shared_expert_bytes(l_idx)?)?;
                layers.push(GpuLayer {
                    hc_attn,
                    hc_ffn,
                    ple,
                    dn,
                    at,
                    d_shared,
                });
            }

            // Fixed-slot `.prof`-pinned + dynamic LRU GDDR7 expert pool
            let max_possible = m.num_layers * m.num_experts;
            let budget_bytes = vram_cache_mb.saturating_mul(1024 * 1024);
            let total_slots = (budget_bytes / lay.total_bytes).clamp(m.top_k, max_possible);
            let pinned_slots = if total_slots >= max_possible {
                max_possible
            } else {
                let target = ((total_slots as f32) * pin_ratio.clamp(0.0, 0.9)).round() as usize;
                target.min(total_slots.saturating_sub(m.top_k))
            };
            let lru_slots = total_slots - pinned_slots;
            let d_slot_pool = alloc_dev(&api, &mut all_allocs, total_slots * lay.total_bytes)?;

            let mut slot_map = HashMap::with_capacity(total_slots);
            let mut slot_owner = vec![None; total_slots];
            let slot_last_used = vec![0u64; total_slots];
            let mut next_slot = 0usize;
            for &[li, ei] in &m.pinned_order {
                if next_slot >= pinned_slots {
                    break;
                }
                let (lp, eid) = (li as usize, ei as usize);
                if lp >= m.num_layers || eid >= m.num_experts || slot_map.contains_key(&(lp, eid)) {
                    continue;
                }
                let raw = archive.expert_bytes(lp, eid)?;
                let dst = d_slot_pool + (next_slot as u64) * (lay.total_bytes as u64);
                check(
                    unsafe {
                        (api.cu_memcpy_htod_v2)(dst, raw.as_ptr() as *const c_void, raw.len())
                    },
                    "pin hot expert",
                )?;
                slot_map.insert((lp, eid), next_slot);
                slot_owner[next_slot] = Some((lp, eid));
                next_slot += 1;
            }
            'fill: for lp in 0..m.num_layers {
                for eid in 0..m.num_experts {
                    if next_slot >= pinned_slots {
                        break 'fill;
                    }
                    if slot_map.contains_key(&(lp, eid)) {
                        continue;
                    }
                    let raw = archive.expert_bytes(lp, eid)?;
                    let dst = d_slot_pool + (next_slot as u64) * (lay.total_bytes as u64);
                    check(
                        unsafe {
                            (api.cu_memcpy_htod_v2)(dst, raw.as_ptr() as *const c_void, raw.len())
                        },
                        "pin fallback expert",
                    )?;
                    slot_map.insert((lp, eid), next_slot);
                    slot_owner[next_slot] = Some((lp, eid));
                    next_slot += 1;
                }
            }

            let (rope_cos, rope_sin) = build_partial_rope_tables(max_seq, m.rope_dim, m.rope_theta);
            let half_rope = m.rope_dim / 2;
            let d_rope_cos_cur = alloc_dev(&api, &mut all_allocs, half_rope * 4)?;
            let d_rope_sin_cur = alloc_dev(&api, &mut all_allocs, half_rope * 4)?;

            let d = m.hidden_size;
            let ff = m.moe_intermediate_size;
            let max_q = hc_dim
                .max(ssm_val_dim)
                .max(m.num_attention_heads * m.head_dim);
            let d_hyper = alloc_dev(&api, &mut all_allocs, hc_dim * 4)?;
            let d_hnorm = alloc_dev(&api, &mut all_allocs, hc_dim * 4)?;
            let d_low = alloc_dev(&api, &mut all_allocs, m.hc_low_rank * 4)?;
            let d_up = alloc_dev(&api, &mut all_allocs, hc_dim * 4)?;
            let d_mixed = alloc_dev(&api, &mut all_allocs, d * 4)?;
            let d_xq = alloc_dev(&api, &mut all_allocs, max_q)?;
            let d_act_scale = alloc_dev(&api, &mut all_allocs, 4)?;
            let d_xas = alloc_dev(&api, &mut all_allocs, (d / 128) * 4)?;
            let d_qkv = alloc_dev(&api, &mut all_allocs, ssm_qkv_dim * 4)?;
            let d_z = alloc_dev(&api, &mut all_allocs, ssm_val_dim * 4)?;
            let d_dn_out = alloc_dev(&api, &mut all_allocs, ssm_val_dim * 4)?;
            let d_dn_q = alloc_dev(&api, &mut all_allocs, ssm_val_dim)?;
            let d_dec = alloc_dev(&api, &mut all_allocs, m.ssm_v_heads * 4)?;
            let d_beta = alloc_dev(&api, &mut all_allocs, m.ssm_v_heads * 4)?;
            let d_qg = alloc_dev(
                &api,
                &mut all_allocs,
                m.num_attention_heads * m.head_dim * 2 * 4,
            )?;
            let d_q_rot = alloc_dev(
                &api,
                &mut all_allocs,
                m.num_attention_heads * m.head_dim * 4,
            )?;
            let d_k_raw = alloc_dev(&api, &mut all_allocs, m.num_kv_heads * m.head_dim * 4)?;
            let d_k_rot = alloc_dev(&api, &mut all_allocs, m.num_kv_heads * m.head_dim * 4)?;
            let d_v_raw = alloc_dev(&api, &mut all_allocs, m.num_kv_heads * m.head_dim * 4)?;
            let d_attn_out = alloc_dev(
                &api,
                &mut all_allocs,
                m.num_attention_heads * m.head_dim * 4,
            )?;
            let d_sub_out = alloc_dev(&api, &mut all_allocs, d * 4)?;
            let d_inj_w = alloc_dev(&api, &mut all_allocs, m.hc_count * 4)?;
            let d_gate = alloc_dev(&api, &mut all_allocs, ff * 4)?;
            let d_up_m = alloc_dev(&api, &mut all_allocs, ff * 4)?;
            let d_mid = alloc_dev(&api, &mut all_allocs, ff * 4)?;
            let d_mq = alloc_dev(&api, &mut all_allocs, ff)?;
            let d_mas = alloc_dev(&api, &mut all_allocs, (ff / 128) * 4)?;
            let d_down = alloc_dev(&api, &mut all_allocs, d * 4)?;
            let d_moe_out = alloc_dev(&api, &mut all_allocs, d * 4)?;
            let d_logits = alloc_dev(&api, &mut all_allocs, m.vocab_size * 4)?;
            let d_zero_flag = alloc_dev(&api, &mut all_allocs, 4)?;

            ephemeral_regions.extend_from_slice(&[
                (d_hyper, hc_dim * 4),
                (d_hnorm, hc_dim * 4),
                (d_low, m.hc_low_rank * 4),
                (d_up, hc_dim * 4),
                (d_mixed, d * 4),
                (d_xq, max_q),
                (d_act_scale, 4),
                (d_xas, (d / 128) * 4),
                (d_qkv, ssm_qkv_dim * 4),
                (d_z, ssm_val_dim * 4),
                (d_dn_out, ssm_val_dim * 4),
                (d_dn_q, ssm_val_dim),
                (d_dec, m.ssm_v_heads * 4),
                (d_beta, m.ssm_v_heads * 4),
                (d_qg, m.num_attention_heads * m.head_dim * 2 * 4),
                (d_q_rot, m.num_attention_heads * m.head_dim * 4),
                (d_k_raw, m.num_kv_heads * m.head_dim * 4),
                (d_k_rot, m.num_kv_heads * m.head_dim * 4),
                (d_v_raw, m.num_kv_heads * m.head_dim * 4),
                (d_attn_out, m.num_attention_heads * m.head_dim * 4),
                (d_sub_out, d * 4),
                (d_inj_w, m.hc_count * 4),
                (d_gate, ff * 4),
                (d_up_m, ff * 4),
                (d_mid, ff * 4),
                (d_mq, ff),
                (d_mas, (ff / 128) * 4),
                (d_down, d * 4),
                (d_moe_out, d * 4),
                (d_logits, m.vocab_size * 4),
                (d_rope_cos_cur, half_rope * 4),
                (d_rope_sin_cur, half_rope * 4),
            ]);

            Ok(Some(Self {
                fn_q8_tok: get_fn(&api, mod_mp, "quant_i8_per_token_kernel")?,
                fn_q8_g128: get_fn(&api, mod_mp, "quant_i8_group128_kernel")?,
                fn_gemv_4p: get_fn(&api, mod_mp, "gemv_4plane_core_0mul")?,
                fn_gemv_2p_g32: get_fn(&api, mod_mp, "gemv_2plane_3to1_g32_0mul")?,
                fn_silu_mul: get_fn(&api, mod_mp, "silu_mul_f32_kernel")?,
                fn_lm_head: get_fn(&api, mod_base, "lm_head_q8_kernel")?,
                fn_verify_zero: get_fn(&api, mod_base, "verify_zero_slab_kernel")?,
                fn_axpy: get_fn(&api, mod_q4, "axpy_f32_kernel")?,
                fn_group_rms: get_fn(&api, mod_q4, "group_rmsnorm_f32_kernel")?,
                fn_silu_scale: get_fn(&api, mod_q4, "silu_scale_f32_kernel")?,
                fn_hc_mix: get_fn(&api, mod_q4, "hc_mix_f32_kernel")?,
                fn_hc_inj: get_fn(&api, mod_q4, "hc_inject_f32_kernel")?,
                fn_dn_step: get_fn(&api, mod_q4, "deltanet_step_f32_kernel")?,
                fn_shift_qk: get_fn(&api, mod_q4, "shift_qk_conv_state_kernel")?,
                fn_qk_prep: get_fn(&api, mod_q4, "qwen4_qk_prep_kernel")?,
                fn_mul_sig_gate: get_fn(&api, mod_q4, "mul_sigmoid_gate_strided_kernel")?,
                fn_kv_push: get_fn(&api, mod_q4, "kv_push_f32_kernel")?,
                fn_gqa: get_fn(&api, mod_q4, "qwen4_gqa_f32_kernel")?,
                api,
                ctx,
                mod_base,
                mod_mp,
                mod_q4,
                device_name,
                d: d as u32,
                hc: m.hc_count as u32,
                hc_dim: hc_dim as u32,
                hc_rank: m.hc_low_rank as u32,
                n_h: m.num_attention_heads as u32,
                n_kv: m.num_kv_heads as u32,
                hd: m.head_dim as u32,
                rope_dim: m.rope_dim as u32,
                ssm_nk: m.ssm_k_heads as u32,
                ssm_nv: m.ssm_v_heads as u32,
                ssm_hd: m.ssm_head_dim as u32,
                max_seq: max_seq as u32,
                vocab: m.vocab_size as u32,
                rms_eps: m.rms_norm_eps,
                layout: lay,
                rope_cos,
                rope_sin,
                d_rope_cos_cur,
                d_rope_sin_cur,
                d_head_codes,
                d_head_scales,
                out_hc,
                layers,
                d_slot_pool,
                total_slots,
                pinned_slots,
                lru_slots,
                slot_map,
                slot_owner,
                slot_last_used,
                clock: 0,
                cache_hits: 0,
                cache_misses: 0,
                pcie_streamed_bytes: 0,
                ple_hist: Vec::new(),
                tok_hist: Vec::new(),
                d_hyper,
                d_hnorm,
                d_low,
                d_up,
                d_mixed,
                d_xq,
                d_act_scale,
                d_xas,
                d_qkv,
                d_z,
                d_dn_out,
                d_dn_q,
                d_dec,
                d_beta,
                d_qg,
                d_q_rot,
                d_k_raw,
                d_k_rot,
                d_v_raw,
                d_attn_out,
                d_sub_out,
                d_inj_w,
                d_gate,
                d_up_m,
                d_mid,
                d_mq,
                d_mas,
                d_down,
                d_moe_out,
                d_logits,
                d_zero_flag,
                ephemeral_regions,
                all_allocs,
            }))
        }

        pub fn reset_sequence_state(&mut self) -> Result<()> {
            check(
                unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
                "set_cur",
            )?;
            self.ple_hist.clear();
            self.tok_hist.clear();
            let ssm_qkv_dim = (2 * self.ssm_nk + self.ssm_nv) * self.ssm_hd;
            let cs_b = (ssm_qkv_dim * 3 * 4) as usize;
            let ss_b = (self.ssm_nv * self.ssm_hd * self.ssm_hd * 4) as usize;
            for l in &self.layers {
                if let Some(dn) = &l.dn {
                    check(
                        unsafe { (self.api.cu_memset_d8_v2)(dn.d_conv_state, 0, cs_b) },
                        "rst_cs",
                    )?;
                    check(
                        unsafe { (self.api.cu_memset_d8_v2)(dn.d_ssm_state, 0, ss_b) },
                        "rst_ss",
                    )?;
                }
            }
            Ok(())
        }

        pub fn reset_stats(&mut self) {
            self.cache_hits = 0;
            self.cache_misses = 0;
            self.pcie_streamed_bytes = 0;
        }

        fn launch_4p(
            &self,
            w: Gpu4P,
            d_xq: CuDevicePtr,
            d_as: CuDevicePtr,
            d_out: CuDevicePtr,
        ) -> Result<()> {
            let (mut w0, mut w1, mut w2, mut w3, mut rs, mut xq, mut asc, mut out, mut od, mut nb) = (
                w.d_w[0],
                w.d_w[1],
                w.d_w[2],
                w.d_w[3],
                w.d_steps,
                d_xq,
                d_as,
                d_out,
                w.out_dim,
                w.blocks_128,
            );
            let mut ps: [*mut c_void; 10] = [
                &mut w0 as *mut _ as *mut c_void,
                &mut w1 as *mut _ as *mut c_void,
                &mut w2 as *mut _ as *mut c_void,
                &mut w3 as *mut _ as *mut c_void,
                &mut rs as *mut _ as *mut c_void,
                &mut xq as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut nb as *mut _ as *mut c_void,
            ];
            check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.fn_gemv_4p,
                        od.div_ceil(8),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        std::ptr::null_mut(),
                        ps.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                },
                "gemv_4p",
            )
        }

        fn launch_q8_tok(
            &self,
            d_x: CuDevicePtr,
            d_q: CuDevicePtr,
            d_as: CuDevicePtr,
            n: u32,
        ) -> Result<()> {
            let (mut x, mut q, mut a, mut nn) = (d_x, d_q, d_as, n);
            let mut ps: [*mut c_void; 4] = [
                &mut x as *mut _ as *mut c_void,
                &mut q as *mut _ as *mut c_void,
                &mut a as *mut _ as *mut c_void,
                &mut nn as *mut _ as *mut c_void,
            ];
            check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.fn_q8_tok,
                        1,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        std::ptr::null_mut(),
                        ps.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                },
                "q8_tok",
            )
        }

        fn launch_q8_g128(
            &self,
            d_x: CuDevicePtr,
            d_q: CuDevicePtr,
            d_as: CuDevicePtr,
            nb: u32,
        ) -> Result<()> {
            let (mut x, mut q, mut a, mut n) = (d_x, d_q, d_as, nb);
            let mut ps: [*mut c_void; 4] = [
                &mut x as *mut _ as *mut c_void,
                &mut q as *mut _ as *mut c_void,
                &mut a as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.fn_q8_g128,
                        nb,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        std::ptr::null_mut(),
                        ps.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                },
                "q8_g128",
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn launch_2p(
            &self,
            w1: CuDevicePtr,
            w2: CuDevicePtr,
            ws: CuDevicePtr,
            xq: CuDevicePtr,
            asc: CuDevicePtr,
            out: CuDevicePtr,
            od: u32,
            nb: u32,
        ) -> Result<()> {
            let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) =
                (w1, w2, ws, xq, asc, out, od, nb);
            let mut ps: [*mut c_void; 8] = [
                &mut a as *mut _ as *mut c_void,
                &mut b as *mut _ as *mut c_void,
                &mut c as *mut _ as *mut c_void,
                &mut d as *mut _ as *mut c_void,
                &mut e as *mut _ as *mut c_void,
                &mut f as *mut _ as *mut c_void,
                &mut g as *mut _ as *mut c_void,
                &mut h as *mut _ as *mut c_void,
            ];
            check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.fn_gemv_2p_g32,
                        od.div_ceil(8),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        std::ptr::null_mut(),
                        ps.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                },
                "gemv_2p_g32",
            )
        }

        fn ensure_expert_resident(
            &mut self,
            archive: &LoadedQwen4V3Archive,
            l_pos: usize,
            eid: usize,
        ) -> Result<CuDevicePtr> {
            self.clock += 1;
            if let Some(&slot) = self.slot_map.get(&(l_pos, eid)) {
                self.cache_hits += 1;
                self.slot_last_used[slot] = self.clock;
                return Ok(self.d_slot_pool + (slot as u64) * (self.layout.total_bytes as u64));
            }
            self.cache_misses += 1;
            let mut victim = self.pinned_slots;
            let mut oldest = u64::MAX;
            for s in self.pinned_slots..self.total_slots {
                if self.slot_owner[s].is_none() {
                    victim = s;
                    break;
                }
                if self.slot_last_used[s] < oldest {
                    oldest = self.slot_last_used[s];
                    victim = s;
                }
            }
            if let Some(old_k) = self.slot_owner[victim].take() {
                self.slot_map.remove(&old_k);
            }
            let raw = archive.expert_bytes(l_pos, eid)?;
            let dst = self.d_slot_pool + (victim as u64) * (self.layout.total_bytes as u64);
            check(
                unsafe {
                    (self.api.cu_memcpy_htod_v2)(dst, raw.as_ptr() as *const c_void, raw.len())
                },
                "stream expert",
            )?;
            self.pcie_streamed_bytes += raw.len() as u64;
            self.slot_owner[victim] = Some((l_pos, eid));
            self.slot_last_used[victim] = self.clock;
            self.slot_map.insert((l_pos, eid), victim);
            Ok(dst)
        }

        fn execute_expert(&self, slab: CuDevicePtr, weight: f32) -> Result<()> {
            let lay = self.layout;
            let nb_d = (lay.d / 128) as u32;
            let nb_ff = (lay.ff / 128) as u32;
            self.launch_2p(
                slab + lay.gate_p1_off as u64,
                slab + lay.gate_p2_off as u64,
                slab + lay.gate_sc_off as u64,
                self.d_xq,
                self.d_xas,
                self.d_gate,
                lay.ff as u32,
                nb_d,
            )?;
            self.launch_2p(
                slab + (lay.up_base + lay.gate_p1_off) as u64,
                slab + (lay.up_base + lay.gate_p2_off) as u64,
                slab + (lay.up_base + lay.gate_sc_off) as u64,
                self.d_xq,
                self.d_xas,
                self.d_up_m,
                lay.ff as u32,
                nb_d,
            )?;
            {
                let (mut g, mut u, mut m, mut n) =
                    (self.d_gate, self.d_up_m, self.d_mid, lay.ff as u32);
                let mut ps: [*mut c_void; 4] = [
                    &mut g as *mut _ as *mut c_void,
                    &mut u as *mut _ as *mut c_void,
                    &mut m as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_silu_mul,
                            n.div_ceil(256),
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            ps.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "silu_mul",
                )?;
            }
            self.launch_q8_g128(self.d_mid, self.d_mq, self.d_mas, nb_ff)?;
            self.launch_2p(
                slab + lay.down_p1_off as u64,
                slab + lay.down_p2_off as u64,
                slab + lay.down_sc_off as u64,
                self.d_mq,
                self.d_mas,
                self.d_down,
                lay.d as u32,
                nb_ff,
            )?;
            {
                let (mut dst, mut src, mut a, mut n) =
                    (self.d_moe_out, self.d_down, weight, lay.d as u32);
                let mut ps: [*mut c_void; 4] = [
                    &mut dst as *mut _ as *mut c_void,
                    &mut src as *mut _ as *mut c_void,
                    &mut a as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_axpy,
                            n.div_ceil(256),
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            ps.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "axpy",
                )?;
            }
            Ok(())
        }

        fn run_hc_read_gpu(&self, hc: &GpuHc) -> Result<Vec<f32>> {
            // group_rmsnorm(hyper -> hnorm)
            {
                let (mut x, mut w, mut o, mut gs, mut eps) =
                    (self.d_hyper, hc.d_norm, self.d_hnorm, self.d, self.rms_eps);
                let mut ps: [*mut c_void; 5] = [
                    &mut x as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut o as *mut _ as *mut c_void,
                    &mut gs as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_group_rms,
                            self.hc,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            ps.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "hc_rms",
                )?;
            }
            self.launch_q8_tok(self.d_hnorm, self.d_xq, self.d_act_scale, self.hc_dim)?;
            self.launch_4p(hc.down, self.d_xq, self.d_act_scale, self.d_low)?;
            {
                let (mut x, mut sc, mut n) = (self.d_low, 1.0f32 / (self.hc as f32), self.hc_rank);
                let mut ps: [*mut c_void; 3] = [
                    &mut x as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_silu_scale,
                            n.div_ceil(256),
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            ps.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "silu_div",
                )?;
            }
            self.launch_q8_tok(self.d_low, self.d_xq, self.d_act_scale, self.hc_rank)?;
            self.launch_4p(hc.up, self.d_xq, self.d_act_scale, self.d_up)?;
            {
                let (mut hn, mut up, mut out, mut hcc, mut dd) =
                    (self.d_hnorm, self.d_up, self.d_mixed, self.hc, self.d);
                let mut ps: [*mut c_void; 5] = [
                    &mut hn as *mut _ as *mut c_void,
                    &mut up as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut hcc as *mut _ as *mut c_void,
                    &mut dd as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_hc_mix,
                            dd.div_ceil(256),
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            ps.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "hc_mix",
                )?;
            }
            // Download mixed[d] (only 8 KB) for tiny CPU router/alpha/beta/inject dots
            let mut mixed_cpu = vec![0.0f32; self.d as usize];
            check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_v2)(
                        mixed_cpu.as_mut_ptr() as *mut c_void,
                        self.d_mixed,
                        mixed_cpu.len() * 4,
                    )
                },
                "dtoh mixed",
            )?;
            Ok(mixed_cpu)
        }

        fn launch_hc_inject(&self, inj_w: &[f32], d_y: CuDevicePtr) -> Result<()> {
            check(
                unsafe {
                    (self.api.cu_memcpy_htod_v2)(
                        self.d_inj_w,
                        inj_w.as_ptr() as *const c_void,
                        inj_w.len() * 4,
                    )
                },
                "htod inj",
            )?;
            let (mut h, mut y, mut w, mut hcc, mut dd) =
                (self.d_hyper, d_y, self.d_inj_w, self.hc, self.d);
            let mut ps: [*mut c_void; 5] = [
                &mut h as *mut _ as *mut c_void,
                &mut y as *mut _ as *mut c_void,
                &mut w as *mut _ as *mut c_void,
                &mut hcc as *mut _ as *mut c_void,
                &mut dd as *mut _ as *mut c_void,
            ];
            check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.fn_hc_inj,
                        self.hc_dim.div_ceil(256),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        std::ptr::null_mut(),
                        ps.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                },
                "hc_inj",
            )
        }

        pub fn forward_token(
            &mut self,
            archive: &LoadedQwen4V3Archive,
            token_id: u32,
            pos: usize,
            compute_logits: bool,
        ) -> Result<Vec<f32>> {
            check(
                unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
                "set_cur",
            )?;
            let d = self.d as usize;
            let hc = self.hc as usize;
            let hc_dim = self.hc_dim as usize;
            let mut emb = vec![0.0f32; d];
            archive.embed_q8_0_row(token_id, &mut emb)?;
            let mut hyper_init = vec![0.0f32; hc_dim];
            for s in 0..hc {
                hyper_init[s * d..(s + 1) * d].copy_from_slice(&emb);
            }
            check(
                unsafe {
                    (self.api.cu_memcpy_htod_v2)(
                        self.d_hyper,
                        hyper_init.as_ptr() as *const c_void,
                        hc_dim * 4,
                    )
                },
                "htod hyper",
            )?;

            self.tok_hist.push(token_id);
            let eos = archive.manifest.ple_config.eos_token_id;
            let t0 = *self.tok_hist.last().unwrap_or(&eos);
            let t1 = if self.tok_hist.len() >= 2 {
                self.tok_hist[self.tok_hist.len() - 2]
            } else {
                eos
            };
            let t2 = if self.tok_hist.len() >= 3 {
                self.tok_hist[self.tok_hist.len() - 3]
            } else {
                eos
            };

            let half_rope = (self.rope_dim / 2) as usize;
            let r_off = pos * half_rope;
            check(
                unsafe {
                    (self.api.cu_memcpy_htod_v2)(
                        self.d_rope_cos_cur,
                        self.rope_cos[r_off..r_off + half_rope].as_ptr() as *const c_void,
                        half_rope * 4,
                    )
                },
                "htod cos",
            )?;
            check(
                unsafe {
                    (self.api.cu_memcpy_htod_v2)(
                        self.d_rope_sin_cur,
                        self.rope_sin[r_off..r_off + half_rope].as_ptr() as *const c_void,
                        half_rope * 4,
                    )
                },
                "htod sin",
            )?;

            for l in 0..archive.manifest.num_layers {
                // Layer 1 PLE (CPU, 1x per token — tiny compared to 40 MoE layers)
                if let Some(ple) = &self.layers[l].ple {
                    let mut p_emb = vec![0.0f32; d];
                    archive.ple_embed_token([t0, t1, t2], &mut p_emb)?;
                    let mut h_cpu = vec![0.0f32; hc_dim];
                    check(
                        unsafe {
                            (self.api.cu_memcpy_dtoh_v2)(
                                h_cpu.as_mut_ptr() as *mut c_void,
                                self.d_hyper,
                                hc_dim * 4,
                            )
                        },
                        "dtoh hyper ple",
                    )?;
                    let mut k_raw = vec![0.0f32; hc_dim];
                    for (r, dst) in k_raw.iter_mut().enumerate().take(hc_dim) {
                        *dst = dot_f32(&ple.ple_key[r * d..(r + 1) * d], &p_emb);
                    }
                    let mut val = vec![0.0f32; d];
                    for (r, dst) in val.iter_mut().enumerate().take(d) {
                        *dst = dot_f32(&ple.ple_value[r * d..(r + 1) * d], &p_emb);
                    }
                    let mut kn = vec![0.0f32; hc_dim];
                    let mut qn = vec![0.0f32; hc_dim];
                    group_rms_norm_cpu(&k_raw, &ple.norm_key, d, self.rms_eps, &mut kn);
                    group_rms_norm_cpu(&h_cpu, &ple.norm_query, d, self.rms_eps, &mut qn);
                    let mut gated = vec![0.0f32; hc_dim];
                    for s in 0..hc {
                        let g_raw = dot_f32(&kn[s * d..(s + 1) * d], &qn[s * d..(s + 1) * d])
                            / (d as f32).sqrt();
                        let g_sh = g_raw.abs().max(1e-6).sqrt() * g_raw.signum();
                        let sig = sigmoid_f32(g_sh);
                        for j in 0..d {
                            gated[s * d + j] = sig * val[j];
                        }
                    }
                    let mut gn = vec![0.0f32; hc_dim];
                    group_rms_norm_cpu(&gated, &ple.norm_conv, d, self.rms_eps, &mut gn);
                    self.ple_hist.push(gn);
                    for j in 0..hc_dim {
                        let mut acc = 0.0f32;
                        for ki in 0..4usize {
                            let back = (3 - ki) * 3;
                            if self.ple_hist.len() > back {
                                acc += self.ple_hist[self.ple_hist.len() - 1 - back][j]
                                    * ple.conv1d[j * 4 + ki];
                            }
                        }
                        h_cpu[j] += gated[j] + silu_f32(acc);
                    }
                    check(
                        unsafe {
                            (self.api.cu_memcpy_htod_v2)(
                                self.d_hyper,
                                h_cpu.as_ptr() as *const c_void,
                                hc_dim * 4,
                            )
                        },
                        "htod hyper ple",
                    )?;
                }

                // Attn/GDN Hyper-Connection read
                let mixed_a = self.run_hc_read_gpu(&self.layers[l].hc_attn)?;
                let mut hnorm_cpu = vec![0.0f32; hc_dim];
                check(
                    unsafe {
                        (self.api.cu_memcpy_dtoh_v2)(
                            hnorm_cpu.as_mut_ptr() as *mut c_void,
                            self.d_hnorm,
                            hc_dim * 4,
                        )
                    },
                    "dtoh hn",
                )?;
                let wi_a = self.layers[l].hc_attn.inject_cpu.as_ref().unwrap();
                let inj_a: Vec<f32> = (0..hc)
                    .map(|s| {
                        2.0 * sigmoid_f32(
                            dot_f32(&wi_a[s * hc_dim..(s + 1) * hc_dim], &hnorm_cpu) / (hc as f32),
                        )
                    })
                    .collect();

                self.launch_q8_tok(self.d_mixed, self.d_xq, self.d_act_scale, self.d)?;
                if let Some(dn) = &self.layers[l].dn {
                    self.launch_4p(dn.qkv, self.d_xq, self.d_act_scale, self.d_qkv)?;
                    self.launch_4p(dn.gate, self.d_xq, self.d_act_scale, self.d_z)?;
                    let nv = self.ssm_nv as usize;
                    let dec_v: Vec<f32> = (0..nv)
                        .map(|vh| {
                            let av = dot_f32(&dn.alpha_cpu[vh * d..(vh + 1) * d], &mixed_a);
                            (dn.ssm_a_cpu[vh] * softplus_f32(av + dn.ssm_dt_cpu[vh])).exp()
                        })
                        .collect();
                    let beta_v: Vec<f32> = (0..nv)
                        .map(|vh| {
                            sigmoid_f32(dot_f32(&dn.beta_cpu[vh * d..(vh + 1) * d], &mixed_a))
                        })
                        .collect();
                    check(
                        unsafe {
                            (self.api.cu_memcpy_htod_v2)(
                                self.d_dec,
                                dec_v.as_ptr() as *const c_void,
                                nv * 4,
                            )
                        },
                        "htod dec",
                    )?;
                    check(
                        unsafe {
                            (self.api.cu_memcpy_htod_v2)(
                                self.d_beta,
                                beta_v.as_ptr() as *const c_void,
                                nv * 4,
                            )
                        },
                        "htod beta",
                    )?;
                    {
                        let (
                            mut qkv,
                            mut z,
                            mut cs,
                            mut cw,
                            mut dec,
                            mut beta,
                            mut ss,
                            mut sn,
                            mut out,
                            mut nk,
                            mut nvv,
                            mut hd,
                            mut eps,
                        ) = (
                            self.d_qkv,
                            self.d_z,
                            dn.d_conv_state,
                            dn.d_conv_w,
                            self.d_dec,
                            self.d_beta,
                            dn.d_ssm_state,
                            dn.d_ssm_norm,
                            self.d_dn_out,
                            self.ssm_nk,
                            self.ssm_nv,
                            self.ssm_hd,
                            self.rms_eps,
                        );
                        let mut ps: [*mut c_void; 13] = [
                            &mut qkv as *mut _ as *mut c_void,
                            &mut z as *mut _ as *mut c_void,
                            &mut cs as *mut _ as *mut c_void,
                            &mut cw as *mut _ as *mut c_void,
                            &mut dec as *mut _ as *mut c_void,
                            &mut beta as *mut _ as *mut c_void,
                            &mut ss as *mut _ as *mut c_void,
                            &mut sn as *mut _ as *mut c_void,
                            &mut out as *mut _ as *mut c_void,
                            &mut nk as *mut _ as *mut c_void,
                            &mut nvv as *mut _ as *mut c_void,
                            &mut hd as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ];
                        check(
                            unsafe {
                                (self.api.cu_launch_kernel)(
                                    self.fn_dn_step,
                                    self.ssm_nv,
                                    1,
                                    1,
                                    self.ssm_hd,
                                    1,
                                    1,
                                    0,
                                    std::ptr::null_mut(),
                                    ps.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                )
                            },
                            "dn_step",
                        )?;
                    }
                    // Shift Q/K conv history AFTER all 32 V-heads finished reading it!
                    {
                        let (mut qkv, mut cs, mut tot) =
                            (self.d_qkv, dn.d_conv_state, 2 * self.ssm_nk * self.ssm_hd);
                        let mut ps: [*mut c_void; 3] = [
                            &mut qkv as *mut _ as *mut c_void,
                            &mut cs as *mut _ as *mut c_void,
                            &mut tot as *mut _ as *mut c_void,
                        ];
                        check(
                            unsafe {
                                (self.api.cu_launch_kernel)(
                                    self.fn_shift_qk,
                                    tot.div_ceil(256),
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    std::ptr::null_mut(),
                                    ps.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                )
                            },
                            "shift_qk",
                        )?;
                    }
                    self.launch_q8_tok(
                        self.d_dn_out,
                        self.d_dn_q,
                        self.d_act_scale,
                        self.ssm_nv * self.ssm_hd,
                    )?;
                    self.launch_4p(dn.ssm_out, self.d_dn_q, self.d_act_scale, self.d_sub_out)?;
                } else if let Some(at) = &self.layers[l].at {
                    self.launch_4p(at.q, self.d_xq, self.d_act_scale, self.d_qg)?;
                    self.launch_4p(at.k, self.d_xq, self.d_act_scale, self.d_k_raw)?;
                    self.launch_4p(at.v, self.d_xq, self.d_act_scale, self.d_v_raw)?;
                    {
                        let (
                            mut pin,
                            mut nw,
                            mut cc,
                            mut ss,
                            mut po,
                            mut strd,
                            mut hd,
                            mut rd,
                            mut eps,
                        ) = (
                            self.d_qg,
                            at.d_q_norm,
                            self.d_rope_cos_cur,
                            self.d_rope_sin_cur,
                            self.d_q_rot,
                            self.hd * 2,
                            self.hd,
                            self.rope_dim,
                            self.rms_eps,
                        );
                        let mut ps: [*mut c_void; 9] = [
                            &mut pin as *mut _ as *mut c_void,
                            &mut nw as *mut _ as *mut c_void,
                            &mut cc as *mut _ as *mut c_void,
                            &mut ss as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut strd as *mut _ as *mut c_void,
                            &mut hd as *mut _ as *mut c_void,
                            &mut rd as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ];
                        check(
                            unsafe {
                                (self.api.cu_launch_kernel)(
                                    self.fn_qk_prep,
                                    self.n_h,
                                    1,
                                    1,
                                    self.hd,
                                    1,
                                    1,
                                    0,
                                    std::ptr::null_mut(),
                                    ps.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                )
                            },
                            "q_prep",
                        )?;
                    }
                    {
                        let (
                            mut pin,
                            mut nw,
                            mut cc,
                            mut ss,
                            mut po,
                            mut strd,
                            mut hd,
                            mut rd,
                            mut eps,
                        ) = (
                            self.d_k_raw,
                            at.d_k_norm,
                            self.d_rope_cos_cur,
                            self.d_rope_sin_cur,
                            self.d_k_rot,
                            self.hd,
                            self.hd,
                            self.rope_dim,
                            self.rms_eps,
                        );
                        let mut ps: [*mut c_void; 9] = [
                            &mut pin as *mut _ as *mut c_void,
                            &mut nw as *mut _ as *mut c_void,
                            &mut cc as *mut _ as *mut c_void,
                            &mut ss as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut strd as *mut _ as *mut c_void,
                            &mut hd as *mut _ as *mut c_void,
                            &mut rd as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ];
                        check(
                            unsafe {
                                (self.api.cu_launch_kernel)(
                                    self.fn_qk_prep,
                                    self.n_kv,
                                    1,
                                    1,
                                    self.hd,
                                    1,
                                    1,
                                    0,
                                    std::ptr::null_mut(),
                                    ps.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                )
                            },
                            "k_prep",
                        )?;
                    }
                    {
                        let (mut ki, mut vi, mut ko, mut vo, mut nkv, mut hd, mut ms, mut ppos) = (
                            self.d_k_rot,
                            self.d_v_raw,
                            at.d_kv_k,
                            at.d_kv_v,
                            self.n_kv,
                            self.hd,
                            self.max_seq,
                            pos as u32,
                        );
                        let mut ps: [*mut c_void; 8] = [
                            &mut ki as *mut _ as *mut c_void,
                            &mut vi as *mut _ as *mut c_void,
                            &mut ko as *mut _ as *mut c_void,
                            &mut vo as *mut _ as *mut c_void,
                            &mut nkv as *mut _ as *mut c_void,
                            &mut hd as *mut _ as *mut c_void,
                            &mut ms as *mut _ as *mut c_void,
                            &mut ppos as *mut _ as *mut c_void,
                        ];
                        check(
                            unsafe {
                                (self.api.cu_launch_kernel)(
                                    self.fn_kv_push,
                                    (self.n_kv * self.hd).div_ceil(256),
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    std::ptr::null_mut(),
                                    ps.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                )
                            },
                            "kv_push",
                        )?;
                    }
                    {
                        let (
                            mut pq,
                            mut kk,
                            mut kv,
                            mut po,
                            mut rep,
                            mut hd,
                            mut ms,
                            mut sl,
                            mut sc,
                        ) = (
                            self.d_q_rot,
                            at.d_kv_k,
                            at.d_kv_v,
                            self.d_attn_out,
                            self.n_h / self.n_kv,
                            self.hd,
                            self.max_seq,
                            ((pos + 1) as u32).min(self.max_seq),
                            1.0f32 / (self.hd as f32).sqrt(),
                        );
                        let mut ps: [*mut c_void; 9] = [
                            &mut pq as *mut _ as *mut c_void,
                            &mut kk as *mut _ as *mut c_void,
                            &mut kv as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut rep as *mut _ as *mut c_void,
                            &mut hd as *mut _ as *mut c_void,
                            &mut ms as *mut _ as *mut c_void,
                            &mut sl as *mut _ as *mut c_void,
                            &mut sc as *mut _ as *mut c_void,
                        ];
                        check(
                            unsafe {
                                (self.api.cu_launch_kernel)(
                                    self.fn_gqa,
                                    self.n_h,
                                    1,
                                    1,
                                    self.hd,
                                    1,
                                    1,
                                    self.max_seq * 4,
                                    std::ptr::null_mut(),
                                    ps.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                )
                            },
                            "q4_gqa",
                        )?;
                    }
                    {
                        let (mut po, mut qg, mut nh, mut hd) =
                            (self.d_attn_out, self.d_qg, self.n_h, self.hd);
                        let mut ps: [*mut c_void; 4] = [
                            &mut po as *mut _ as *mut c_void,
                            &mut qg as *mut _ as *mut c_void,
                            &mut nh as *mut _ as *mut c_void,
                            &mut hd as *mut _ as *mut c_void,
                        ];
                        check(
                            unsafe {
                                (self.api.cu_launch_kernel)(
                                    self.fn_mul_sig_gate,
                                    (nh * hd).div_ceil(256),
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    std::ptr::null_mut(),
                                    ps.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                )
                            },
                            "sig_gate",
                        )?;
                    }
                    self.launch_q8_tok(
                        self.d_attn_out,
                        self.d_xq,
                        self.d_act_scale,
                        self.n_h * self.hd,
                    )?;
                    self.launch_4p(at.o, self.d_xq, self.d_act_scale, self.d_sub_out)?;
                }
                self.launch_hc_inject(&inj_a, self.d_sub_out)?;

                // FFN Hyper-Connection read + Top-8 MoE + Shared Expert
                let mixed_m = self.run_hc_read_gpu(&self.layers[l].hc_ffn)?;
                check(
                    unsafe {
                        (self.api.cu_memcpy_dtoh_v2)(
                            hnorm_cpu.as_mut_ptr() as *mut c_void,
                            self.d_hnorm,
                            hc_dim * 4,
                        )
                    },
                    "dtoh hn2",
                )?;
                let wi_m = self.layers[l].hc_ffn.inject_cpu.as_ref().unwrap();
                let inj_m: Vec<f32> = (0..hc)
                    .map(|s| {
                        2.0 * sigmoid_f32(
                            dot_f32(&wi_m[s * hc_dim..(s + 1) * hc_dim], &hnorm_cpu) / (hc as f32),
                        )
                    })
                    .collect();

                let routes = route_top_k(
                    &archive.routers[l],
                    &mixed_m,
                    archive.manifest.num_experts,
                    d,
                    archive.manifest.top_k,
                );
                check(
                    unsafe { (self.api.cu_memset_d8_v2)(self.d_moe_out, 0, d * 4) },
                    "zero moe_out",
                )?;
                self.launch_q8_g128(self.d_mixed, self.d_xq, self.d_xas, self.d / 128)?;
                for (eid, w) in routes {
                    let slab = self.ensure_expert_resident(archive, l, eid)?;
                    self.execute_expert(slab, w)?;
                }
                let alpha_sh = sigmoid_f32(dot_f32(&archive.shared_gates[l], &mixed_m));
                self.execute_expert(self.layers[l].d_shared, alpha_sh)?;
                self.launch_hc_inject(&inj_m, self.d_moe_out)?;
            }

            if !compute_logits {
                return Ok(Vec::new());
            }

            let _ = self.run_hc_read_gpu(&self.out_hc)?;
            {
                let (mut pe, mut ps_, mut px, mut pl, mut pv, mut pd) = (
                    self.d_head_codes,
                    self.d_head_scales,
                    self.d_mixed,
                    self.d_logits,
                    self.vocab,
                    self.d,
                );
                let mut ps: [*mut c_void; 6] = [
                    &mut pe as *mut _ as *mut c_void,
                    &mut ps_ as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_lm_head,
                            self.vocab.div_ceil(8),
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            ps.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "lm_head",
                )?;
            }
            check(unsafe { (self.api.cu_ctx_synchronize)() }, "sync")?;
            let mut host = vec![0.0f32; self.vocab as usize];
            check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_v2)(
                        host.as_mut_ptr() as *mut c_void,
                        self.d_logits,
                        host.len() * 4,
                    )
                },
                "dtoh logits",
            )?;
            Ok(host)
        }

        pub fn wipe_session_vram(&mut self) -> Result<(usize, u32)> {
            check(
                unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
                "set_cur(wipe)",
            )?;
            check(
                unsafe { (self.api.cu_memset_d8_v2)(self.d_zero_flag, 0, 4) },
                "z_flag",
            )?;
            self.ple_hist.clear();
            self.tok_hist.clear();

            let mut total_wiped = 0usize;
            let mut regions = self.ephemeral_regions.clone();
            if self.lru_slots > 0 {
                let lru_ptr = self.d_slot_pool
                    + (self.pinned_slots as u64) * (self.layout.total_bytes as u64);
                regions.push((lru_ptr, self.lru_slots * self.layout.total_bytes));
            }
            for (ptr, bytes) in regions {
                if bytes == 0 {
                    continue;
                }
                check(
                    unsafe { (self.api.cu_memset_d8_v2)(ptr, 0, bytes) },
                    "wipe vram",
                )?;
                let n_u32 = (bytes / 4) as u32;
                if n_u32 > 0 {
                    let (mut pp, mut pn, mut po) = (ptr, n_u32, self.d_zero_flag);
                    let mut ps: [*mut c_void; 3] = [
                        &mut pp as *mut _ as *mut c_void,
                        &mut pn as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                    ];
                    check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.fn_verify_zero,
                                n_u32.div_ceil(256).clamp(1, 1024),
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "verify_zero",
                    )?;
                }
                total_wiped += bytes;
            }
            for s in self.pinned_slots..self.total_slots {
                if let Some(old_k) = self.slot_owner[s].take() {
                    self.slot_map.remove(&old_k);
                }
                self.slot_last_used[s] = 0;
            }
            check(unsafe { (self.api.cu_ctx_synchronize)() }, "sync wipe")?;
            let mut residual_or: u32 = 0;
            check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_v2)(
                        &mut residual_or as *mut u32 as *mut c_void,
                        self.d_zero_flag,
                        4,
                    )
                },
                "dtoh or",
            )?;
            Ok((total_wiped, residual_or))
        }
    }

    impl Drop for Qwen4V3GpuEngine {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.api.cu_ctx_set_current)(self.ctx);
                for &p in &self.all_allocs {
                    let _ = (self.api.cu_mem_free_v2)(p);
                }
                let _ = (self.api.cu_module_unload)(self.mod_base);
                let _ = (self.api.cu_module_unload)(self.mod_mp);
                let _ = (self.api.cu_module_unload)(self.mod_q4);
                let _ = (self.api.cu_ctx_destroy_v2)(self.ctx);
            }
        }
    }
}

#[cfg(not(all(target_os = "linux", not(target_env = "musl"))))]
mod gpu_q4 {
    use super::*;
    pub struct Qwen4V3GpuEngine {
        pub device_name: String,
        pub total_slots: usize,
        pub pinned_slots: usize,
        pub lru_slots: usize,
        pub cache_hits: u64,
        pub cache_misses: u64,
        pub pcie_streamed_bytes: u64,
    }
    unsafe impl Send for Qwen4V3GpuEngine {}
    impl Qwen4V3GpuEngine {
        pub fn try_new(
            _a: &LoadedQwen4V3Archive,
            _ms: usize,
            _v: usize,
            _p: f32,
        ) -> Result<Option<Self>> {
            Ok(None)
        }
        pub fn reset_sequence_state(&mut self) -> Result<()> {
            Ok(())
        }
        pub fn reset_stats(&mut self) {}
        pub fn forward_token(
            &mut self,
            _a: &LoadedQwen4V3Archive,
            _t: u32,
            _p: usize,
            _c: bool,
        ) -> Result<Vec<f32>> {
            bail!("CUDA unavailable")
        }
        pub fn wipe_session_vram(&mut self) -> Result<(usize, u32)> {
            Ok((0, 0))
        }
    }
}

pub use gpu_q4::Qwen4V3GpuEngine;

fn argmax_f32(v: &[f32]) -> u32 {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &val) in v.iter().enumerate() {
        if val > bv {
            bv = val;
            bi = i;
        }
    }
    bi as u32
}

pub struct MountedCartridgeV3 {
    pub cartridge_id: String,
    pub version: String,
    pub cart_sha256: String,
    pub dsl_arena: MlockedArena,
    pub routing_arena: MlockedArena,
    pub unpacked: UnpackedCartridge,
    pub tpatch_v1: Option<DecodedTernaryPatch>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Qwen4V3ChatResult {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_per_sec: f64,
    pub backend: String,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_hit_rate_pct: f64,
    pub pcie_streamed_mb: f64,
    pub gpu_vram_wiped_bytes: usize,
    pub gpu_residual_or: u32,
    pub vram_wipe_verified: bool,
    pub mounted_cartridge_id: Option<String>,
}

pub struct Qwen4V3Session {
    pub archive: LoadedQwen4V3Archive,
    gpu: Qwen4V3GpuEngine,
    pub max_seq: usize,
    pub mounted: Option<MountedCartridgeV3>,
    pub total_requests: u64,
    pub last_gpu_vram_wiped_bytes: usize,
    pub last_gpu_residual_or: Option<u32>,
}

impl Qwen4V3Session {
    pub fn new(
        archive: LoadedQwen4V3Archive,
        max_seq: usize,
        vram_cache_mb: usize,
        pin_ratio: f32,
        pref: DevicePreference,
    ) -> Result<Self> {
        if pref == DevicePreference::Cpu {
            bail!("serve-v3 / prompt-v3 35B requires CUDA driver (libcuda.so.1)");
        }
        let gpu = Qwen4V3GpuEngine::try_new(&archive, max_seq, vram_cache_mb, pin_ratio)?
            .context("CUDA driver (libcuda.so.1) unavailable for Qwen4V3")?;
        Ok(Self {
            archive,
            gpu,
            max_seq,
            mounted: None,
            total_requests: 0,
            last_gpu_vram_wiped_bytes: 0,
            last_gpu_residual_or: None,
        })
    }

    pub fn active_backend_name(&self) -> String {
        format!("rust-qwen4-v3-ptx75-0mul ({})", self.gpu.device_name)
    }

    pub fn cache_summary(&self) -> (usize, usize, usize) {
        (
            self.gpu.total_slots,
            self.gpu.pinned_slots,
            self.gpu.lru_slots,
        )
    }

    pub fn mount_cartridge(
        &mut self,
        raw_cart: &[u8],
    ) -> Result<(String, String, String, f64, usize, bool)> {
        if self.mounted.is_some() {
            let _ = self.evict_cartridge();
        }
        let t0 = Instant::now();
        let unpacked = verify_and_unpack_cartridge(raw_cart, None, None)?;
        let id = unpacked.manifest.cartridge_id.clone();
        let ver = unpacked.manifest.version.clone();
        let sha = unpacked.cart_sha256.clone();
        let dsl_bytes = unpacked.invariants_dsl_yaml_bytes.len();
        let dsl_arena = MlockedArena::from_slice(&unpacked.invariants_dsl_yaml_bytes);
        let routing_arena = MlockedArena::from_slice(&unpacked.routing_prof_bytes);
        let mlock_protected = dsl_arena.is_mlocked() || routing_arena.is_mlocked();
        let tpatch_v1 = if unpacked.skill_158b_tpatch_bytes.starts_with(TPATCH_MAGIC) {
            decode_tpatch_158b(&unpacked.skill_158b_tpatch_bytes).ok()
        } else {
            None
        };
        let ms = (t0.elapsed().as_micros() as f64) / 1000.0;
        self.mounted = Some(MountedCartridgeV3 {
            cartridge_id: id.clone(),
            version: ver.clone(),
            cart_sha256: sha.clone(),
            dsl_arena,
            routing_arena,
            unpacked,
            tpatch_v1,
        });
        Ok((id, ver, sha, ms, dsl_bytes, mlock_protected))
    }

    pub fn evict_cartridge(&mut self) -> AmnesiaReceipt {
        let base_anchor = self.archive.sha256.clone();
        let (gpu_wiped, gpu_res_or) = self.gpu.wipe_session_vram().unwrap_or((0, 0xFFFF_FFFF));
        self.last_gpu_vram_wiped_bytes = gpu_wiped;
        self.last_gpu_residual_or = Some(gpu_res_or);
        if let Some(mut m) = self.mounted.take() {
            let (dw, dor) = m.dsl_arena.wipe_and_verify();
            let (rw, ror) = m.routing_arena.wipe_and_verify();
            let mut patch = m.tpatch_v1.take().unwrap_or(DecodedTernaryPatch {
                metadata: serde_json::json!({}),
                num_layers: 0,
                payload_bytes: 0,
                total_trits: 0,
                nonzero_trits: 0,
                sparsity_zero_pct: 0.0,
                layers: Vec::new(),
            });
            let mut rec = CryptographicAmnesiaGuard::wipe(
                &mut m.unpacked,
                &mut patch,
                base_anchor.as_bytes(),
            );
            rec.zeroed_bytes += dw + rw;
            rec.residual_byte_or |= dor | ror;
            rec.gpu_vram_wiped_bytes = gpu_wiped;
            rec.gpu_residual_or = gpu_res_or;
            rec
        } else {
            let prefix = sha256_hex(base_anchor.as_bytes())
                .chars()
                .take(16)
                .collect();
            AmnesiaReceipt {
                wipe_us: 0,
                wipe_ms: 0.0,
                zeroed_trits: 0,
                zeroed_bytes: 0,
                residual_trit_sum: 0,
                residual_byte_or: 0,
                mlock_protected: cfg!(target_os = "linux"),
                base_sha256_intact: true,
                base_sha256_prefix: prefix,
                gpu_vram_wiped_bytes: gpu_wiped,
                gpu_residual_or: gpu_res_or,
            }
        }
    }

    pub fn generate_raw(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        wipe_after: bool,
    ) -> Result<Qwen4V3ChatResult> {
        let prompt_ids = self.archive.tokenizer.encode(prompt);
        self.generate_ids(&prompt_ids, max_tokens, wipe_after)
    }

    pub fn chat_completions(
        &mut self,
        messages: &[(String, String)],
        max_tokens: usize,
        wipe_after: bool,
        enable_thinking: bool,
    ) -> Result<Qwen4V3ChatResult> {
        let mut formatted = String::new();
        for (role, content) in messages {
            let r = match role.trim().to_ascii_lowercase().as_str() {
                "system" => "system",
                "assistant" => "assistant",
                _ => "user",
            };
            formatted.push_str(&format!("<|im_start|>{r}\n{content}<|im_end|>\n"));
        }
        formatted.push_str("<|im_start|>assistant\n");
        if !enable_thinking {
            formatted.push_str("<think></think>");
        }
        let prompt_ids = self.archive.tokenizer.encode(&formatted);
        self.generate_ids(&prompt_ids, max_tokens, wipe_after)
    }

    fn generate_ids(
        &mut self,
        raw_prompt_ids: &[u32],
        max_tokens: usize,
        wipe_after: bool,
    ) -> Result<Qwen4V3ChatResult> {
        if raw_prompt_ids.is_empty() {
            bail!("empty prompt token sequence");
        }
        let gen_budget = max_tokens.clamp(1, (self.max_seq / 2).max(1));
        let max_prompt = self.max_seq.saturating_sub(gen_budget.min(128)).max(1);
        let prompt_ids: Vec<u32> = if raw_prompt_ids.len() > max_prompt {
            let h = max_prompt / 3;
            let t = max_prompt - h;
            let mut v = Vec::with_capacity(max_prompt);
            v.extend_from_slice(&raw_prompt_ids[..h]);
            v.extend_from_slice(&raw_prompt_ids[raw_prompt_ids.len() - t..]);
            v
        } else {
            raw_prompt_ids.to_vec()
        };

        self.gpu.reset_sequence_state()?;
        self.gpu.reset_stats();

        let t_pre = Instant::now();
        let mut logits = Vec::new();
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            logits =
                self.gpu
                    .forward_token(&self.archive, tid, pos, pos + 1 == prompt_ids.len())?;
        }
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let mut gen_ids = Vec::with_capacity(gen_budget);
        let t_dec = Instant::now();
        for (pos, step) in (prompt_ids.len()..).zip(0..gen_budget) {
            let next = argmax_f32(&logits);
            if next == self.archive.tokenizer.eos_id || next == self.archive.tokenizer.eot_id {
                break;
            }
            gen_ids.push(next);
            if step + 1 == gen_budget || pos >= self.max_seq {
                break;
            }
            logits = self.gpu.forward_token(&self.archive, next, pos, true)?;
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let tok_s = if gen_ids.len() > 1 && decode_ms > 0.0 {
            ((gen_ids.len() - 1) as f64) / (decode_ms / 1000.0)
        } else if !gen_ids.is_empty() && decode_ms > 0.0 {
            (gen_ids.len() as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };

        let hits = self.gpu.cache_hits;
        let misses = self.gpu.cache_misses;
        let hit_rate = (hits as f64) * 100.0 / ((hits + misses).max(1) as f64);
        let pcie_mb = (self.gpu.pcie_streamed_bytes as f64) / (1024.0 * 1024.0);

        let (wiped, res_or, verified) = if wipe_after {
            let (w, r) = self.gpu.wipe_session_vram()?;
            self.last_gpu_vram_wiped_bytes = w;
            self.last_gpu_residual_or = Some(r);
            (w, r, w > 0 && r == 0)
        } else {
            (0, 0, false)
        };
        self.total_requests += 1;

        Ok(Qwen4V3ChatResult {
            text: self.archive.tokenizer.decode(&gen_ids, true),
            token_ids: gen_ids.clone(),
            prompt_tokens: prompt_ids.len(),
            generated_tokens: gen_ids.len(),
            prefill_ms: (prefill_ms * 100.0).round() / 100.0,
            decode_ms: (decode_ms * 100.0).round() / 100.0,
            decode_tok_per_sec: (tok_s * 10.0).round() / 10.0,
            backend: self.active_backend_name(),
            cache_hits: hits,
            cache_misses: misses,
            cache_hit_rate_pct: (hit_rate * 100.0).round() / 100.0,
            pcie_streamed_mb: (pcie_mb * 100.0).round() / 100.0,
            gpu_vram_wiped_bytes: wiped,
            gpu_residual_or: res_or,
            vram_wipe_verified: verified,
            mounted_cartridge_id: self.mounted.as_ref().map(|m| m.cartridge_id.clone()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multiplane::snr_cos_f32;
    use std::io::Write;

    fn pack_4p(w: &[f32], r: usize, c: usize) -> Vec<u8> {
        let cp = Core4PlaneBalanced::quantize_from_f32(w, r, c).unwrap();
        let mut out = Vec::new();
        for p in &cp.planes_2bpw {
            out.extend_from_slice(p);
        }
        for &s in &cp.row_step_scales {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn pack_mp(mp: &MultiPlane2P3to1) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&mp.plane1_2bpw);
        out.extend_from_slice(&mp.plane2_2bpw);
        for &s in &mp.group_scales {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn qwen4_v3_tiny_cpu_gpu_parity_and_amnesia() {
        let (d, hc, hcr, ff, n_e, top_k, g, vocab) = (
            128usize, 4usize, 128usize, 128usize, 16usize, 4usize, 32usize, 64usize,
        );
        let (hc_dim, n_h, n_kv, hd, rope_dim) = (d * hc, 2usize, 1usize, 128usize, 32usize);
        let (ssm_nk, ssm_nv, ssm_hd) = (2usize, 4usize, 64usize);
        let ssm_qkv = (2 * ssm_nk + ssm_nv) * ssm_hd;
        let ssm_val = ssm_nv * ssm_hd;
        let lay = ExpertLayout::new(d, ff, g).unwrap();

        let mk_w = |r: usize, c: usize, seed: usize| -> Vec<f32> {
            (0..r * c)
                .map(|i| ((((i * 31 + seed * 17) % 997) as f32) - 498.0) * 0.001)
                .collect()
        };
        let mk_exp = |seed: usize| -> Vec<u8> {
            let gm = MultiPlane2P3to1::quantize_from_f32(&mk_w(ff, d, seed), ff, d, g).unwrap();
            let um = MultiPlane2P3to1::quantize_from_f32(&mk_w(ff, d, seed + 1), ff, d, g).unwrap();
            let dm = MultiPlane2P3to1::quantize_from_f32(&mk_w(d, ff, seed + 2), d, ff, g).unwrap();
            let mut b = pack_mp(&gm);
            b.extend_from_slice(&pack_mp(&um));
            b.extend_from_slice(&pack_mp(&dm));
            b
        };

        let mut pay = Vec::new();
        let align64 = |b: &mut Vec<u8>| {
            let rem = b.len() % 64;
            if rem != 0 {
                b.resize(b.len() + (64 - rem), 0);
            }
        };
        let push = |pay: &mut Vec<u8>, bytes: &[u8]| -> TbaseBlob {
            align64(pay);
            let off = pay.len() as u64;
            pay.extend_from_slice(bytes);
            TbaseBlob {
                offset: off,
                length: bytes.len() as u64,
            }
        };
        let push4p = |pay: &mut Vec<u8>, r: usize, c: usize, seed: usize| -> Core4PRef {
            let raw = pack_4p(&mk_w(r, c, seed), r, c);
            let b = push(pay, &raw);
            Core4PRef {
                out_dim: r,
                in_dim: c,
                blob: b,
            }
        };

        let tok_json = br#"{"added_tokens":[],"model":{"vocab":{"a":0,"b":1},"merges":[]}}"#;
        let tokenizer_json = push(&mut pay, tok_json);

        // Synthetic Q8_0 embeddings (34 B / 32 elems)
        let mut emb_raw = Vec::new();
        for v in 0..vocab {
            for blk in 0..(d / 32) {
                emb_raw.extend_from_slice(&0x2400u16.to_le_bytes()); // small f16 scale
                for i in 0..32 {
                    emb_raw.push((((v * 7 + blk * 13 + i * 3) % 100) as i32 - 50) as i8 as u8);
                }
            }
        }
        let token_embd_q8_0 = push(&mut pay, &emb_raw);

        let head_c: Vec<u8> = (0..vocab * d)
            .map(|i| (((i * 11) % 120) as i32 - 60) as i8 as u8)
            .collect();
        let head_s = vec![0.02f32; vocab];
        let head_i8_codes = push(&mut pay, &head_c);
        let head_i8_scales = push(&mut pay, &f32_bytes(&head_s));

        let output_hc_norm_f32 = push(&mut pay, &f32_bytes(&vec![1.0f32; hc_dim]));
        let output_hc_down = push4p(&mut pay, hcr, hc_dim, 90);
        let output_hc_up = push4p(&mut pay, hc_dim, hcr, 91);

        let mut layers = Vec::new();
        for l in 0..4usize {
            let is_attn = l == 3;
            let hc_attn_norm_f32 = push(&mut pay, &f32_bytes(&vec![1.0f32; hc_dim]));
            let hc_attn_down = push4p(&mut pay, hcr, hc_dim, 100 + l * 10);
            let hc_attn_up = push4p(&mut pay, hc_dim, hcr, 101 + l * 10);
            let hc_attn_inject_f32 = push(&mut pay, &f32_bytes(&mk_w(hc, hc_dim, 102 + l)));
            let hc_ffn_norm_f32 = push(&mut pay, &f32_bytes(&vec![1.0f32; hc_dim]));
            let hc_ffn_down = push4p(&mut pay, hcr, hc_dim, 103 + l * 10);
            let hc_ffn_up = push4p(&mut pay, hc_dim, hcr, 104 + l * 10);
            let hc_ffn_inject_f32 = push(&mut pay, &f32_bytes(&mk_w(hc, hc_dim, 105 + l)));

            let deltanet = if !is_attn {
                Some(DeltaNetLayerMeta {
                    attn_qkv: push4p(&mut pay, ssm_qkv, d, 200 + l * 10),
                    attn_gate: push4p(&mut pay, ssm_val, d, 201 + l * 10),
                    ssm_out: push4p(&mut pay, d, ssm_val, 202 + l * 10),
                    ssm_alpha_f32: push(&mut pay, &f32_bytes(&mk_w(ssm_nv, d, 203 + l))),
                    ssm_beta_f32: push(&mut pay, &f32_bytes(&mk_w(ssm_nv, d, 204 + l))),
                    ssm_conv1d_f32: push(&mut pay, &f32_bytes(&mk_w(ssm_qkv, 4, 205 + l))),
                    ssm_a_f32: push(&mut pay, &f32_bytes(&vec![-0.5f32; ssm_nv])),
                    ssm_dt_bias_f32: push(&mut pay, &f32_bytes(&vec![0.1f32; ssm_nv])),
                    ssm_norm_f32: push(&mut pay, &f32_bytes(&vec![1.0f32; ssm_hd])),
                })
            } else {
                None
            };
            let attention = if is_attn {
                Some(AttnLayerMeta {
                    attn_q: push4p(&mut pay, n_h * hd * 2, d, 300),
                    attn_k: push4p(&mut pay, n_kv * hd, d, 301),
                    attn_v: push4p(&mut pay, n_kv * hd, d, 302),
                    attn_output: push4p(&mut pay, d, n_h * hd, 303),
                    attn_q_norm_f32: push(&mut pay, &f32_bytes(&vec![1.0f32; hd])),
                    attn_k_norm_f32: push(&mut pay, &f32_bytes(&vec![1.0f32; hd])),
                })
            } else {
                None
            };

            let router_f32 = push(&mut pay, &f32_bytes(&mk_w(n_e, d, 400 + l)));
            let shared_gate_inp_f32 = push(&mut pay, &f32_bytes(&mk_w(1, d, 410 + l)));
            let shared_expert_blob = push(&mut pay, &mk_exp(500 + l * 5));
            align64(&mut pay);
            let experts_offset = pay.len() as u64;
            for e in 0..n_e {
                pay.extend_from_slice(&mk_exp(1000 + l * 50 + e * 3));
            }
            layers.push(Qwen4LayerMeta {
                layer_idx: l,
                is_full_attention: is_attn,
                hc_attn_norm_f32,
                hc_attn_down,
                hc_attn_up,
                hc_attn_inject_f32,
                hc_ffn_norm_f32,
                hc_ffn_down,
                hc_ffn_up,
                hc_ffn_inject_f32,
                ple: None,
                deltanet,
                attention,
                router_f32,
                shared_gate_inp_f32,
                shared_expert_blob,
                experts_offset,
            });
        }

        let manifest = Qwen4V3Manifest {
            schema: "tbase03-qwen4-full-test".to_string(),
            model_id: "tiny-qwen4-v3".to_string(),
            num_layers: 4,
            num_experts: n_e,
            top_k,
            hidden_size: d,
            hc_count: hc,
            hc_low_rank: hcr,
            moe_intermediate_size: ff,
            group_size: g,
            vocab_size: vocab,
            num_attention_heads: n_h,
            num_kv_heads: n_kv,
            head_dim: hd,
            rope_dim,
            rope_theta: 10_000_000.0,
            ssm_k_heads: ssm_nk,
            ssm_v_heads: ssm_nv,
            ssm_head_dim: ssm_hd,
            conv_kernel: 4,
            rms_norm_eps: 1e-6,
            effective_bpw: 3.65,
            expert_blob_bytes: lay.total_bytes,
            tokenizer_json,
            token_embd_q8_0,
            head_i8_codes,
            head_i8_scales,
            output_hc_norm_f32,
            output_hc_down,
            output_hc_up,
            ple_config: PleConfig {
                eos_token_id: 0,
                layer_multipliers: vec![1, 3, 5],
                head_vocab_sizes: vec![16; 16],
                head_offsets: vec![0; 16],
                external_path: String::new(),
                external_offset: 0,
                external_length: 0,
                inline_blob: None,
            },
            pinned_order: vec![[0, 0], [1, 0]],
            layers,
        };

        let mb = serde_json::to_vec(&manifest).unwrap();
        let tmp = std::env::temp_dir().join("test_qwen4_v3_unit.tbase3");
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(TBASE3F_MAGIC).unwrap();
            f.write_all(&(mb.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&mb).unwrap();
            let pad = (16 + mb.len()).div_ceil(64) * 64 - (16 + mb.len());
            if pad > 0 {
                f.write_all(&vec![0u8; pad]).unwrap();
            }
            f.write_all(&pay).unwrap();
        }

        let archive = LoadedQwen4V3Archive::load(&tmp).unwrap();
        let ids = [1u32, 2u32, 3u32];
        let cpu_logits = cpu_forward_qwen4_tokens(&archive, &ids, 32).unwrap();

        if let Some(mut gpu) = Qwen4V3GpuEngine::try_new(&archive, 32, 0, 0.5).unwrap() {
            let _ = gpu.forward_token(&archive, ids[0], 0, false).unwrap();
            let _ = gpu.forward_token(&archive, ids[1], 1, false).unwrap();
            let gpu_logits = gpu.forward_token(&archive, ids[2], 2, true).unwrap();
            let (snr, cos) = snr_cos_f32(&cpu_logits, &gpu_logits);
            assert!(
                snr > 35.0 && cos > 0.999,
                "Qwen4V3 CPU vs GPU mismatch: {snr} dB / cos={cos}"
            );
            let (wiped, res_or) = gpu.wipe_session_vram().unwrap();
            assert!(wiped > 0 && res_or == 0);
        }

        let _ = std::fs::remove_file(&tmp);
    }
}
