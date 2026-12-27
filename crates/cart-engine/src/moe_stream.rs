//! Standalone Pure-Rust `TBASE03` Zero-Multiply MoE Streaming Engine (`Qwen4-35B-A3B`).
//!
//! - **Zero PyTorch / Zero Basalt / Zero C++ / Zero CUDA SDK**: memory-maps multi-GB `.tbase3`
//!   expert archives directly via `memmap2::Mmap` and executes Top-K routed + shared SwiGLU MoE
//!   layers using embedded zero-multiply PTX 7.5 (`gemv_2plane_3to1_g32_0mul` +
//!   `silu_mul_f32_kernel` + `quant_i8_group128_kernel`) with a bit-compatible CPU AVX2 fallback.
//! - **Fixed-Slot `.prof`-Pinned + Dynamic LRU GDDR7 Expert Cache**: pins the hottest experts
//!   statically in GPU VRAM and single-DMA streams cold misses (`cuMemcpyHtoD_v2`, zero heap
//!   allocations during inference) into the dynamic LRU ring.
//! - **Hardware-Verified GPU Cryptographic Amnesia**: `cuMemsetD8_v2(0x00)` + L1-bypassing
//!   `ld.global.cg.u32` (`verify_zero_slab_kernel`) across all scratch buffers and dynamic LRU
//!   expert slots, proving `gpu_residual_or == 0`.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use cart_core::format::sha256_hex;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::multiplane::{snr_cos_f32, swiglu_2plane_cpu, MultiPlane2P3to1};
use crate::tbase::TbaseBlob;

pub const TBASE3_MAGIC: &[u8; 8] = b"TBASE03\0";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tbase3LayerMeta {
    pub layer_idx: usize,
    pub router_f32: TbaseBlob,
    pub shared_gate_inp_f32: Option<TbaseBlob>,
    pub shared_expert_blob: Option<TbaseBlob>,
    pub experts_offset: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tbase3Manifest {
    pub schema: String,
    pub model_id: String,
    pub num_layers: usize,
    pub total_model_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub group_size: usize,
    pub effective_bpw: f32,
    pub expert_blob_bytes: usize,
    pub pinned_order: Vec<[u16; 2]>,
    pub layers: Vec<Tbase3LayerMeta>,
}

/// Byte layout inside one fixed-size GPU-ready `2-Plane 3:1 g=32` expert slab (`gate || up || down`).
#[derive(Debug, Clone, Copy)]
pub struct ExpertLayout {
    pub d: usize,
    pub ff: usize,
    pub g: usize,
    pub gate_p1_off: usize,
    pub gate_p2_off: usize,
    pub gate_sc_off: usize,
    pub gate_bytes: usize,
    pub up_base: usize,
    pub down_base: usize,
    pub down_p1_off: usize,
    pub down_p2_off: usize,
    pub down_sc_off: usize,
    pub total_bytes: usize,
}

impl ExpertLayout {
    pub fn new(d: usize, ff: usize, g: usize) -> Result<Self> {
        if d % 128 != 0 || ff % 128 != 0 || g != 32 {
            bail!("TBASE03 requires d%128==0, ff%128==0, g==32 (got d={d}, ff={ff}, g={g})");
        }
        let g_p_len = ff * (d / 4);
        let g_sc_len = ff * (d / g) * 4;
        let gate_bytes = g_p_len * 2 + g_sc_len;

        let d_p_len = d * (ff / 4);
        let d_sc_len = d * (ff / g) * 4;
        let down_bytes = d_p_len * 2 + d_sc_len;

        Ok(Self {
            d,
            ff,
            g,
            gate_p1_off: 0,
            gate_p2_off: g_p_len,
            gate_sc_off: g_p_len * 2,
            gate_bytes,
            up_base: gate_bytes,
            down_base: gate_bytes * 2,
            down_p1_off: gate_bytes * 2,
            down_p2_off: gate_bytes * 2 + d_p_len,
            down_sc_off: gate_bytes * 2 + d_p_len * 2,
            total_bytes: gate_bytes * 2 + down_bytes,
        })
    }
}

pub struct LoadedTbase3Archive {
    mmap: Mmap,
    payload_off: usize,
    pub manifest: Tbase3Manifest,
    pub layout: ExpertLayout,
    pub sha256: String,
    pub routers: Vec<Vec<f32>>,
    pub shared_gates: Vec<Option<Vec<f32>>>,
}

fn read_blob<'a>(payload: &'a [u8], blob: &TbaseBlob) -> Result<&'a [u8]> {
    let s = blob.offset as usize;
    let e = s + blob.length as usize;
    if e > payload.len() {
        bail!("TBASE03 blob out of bounds ({s}..{e} > {})", payload.len());
    }
    Ok(&payload[s..e])
}

fn read_f32_blob(payload: &[u8], blob: &TbaseBlob) -> Result<Vec<f32>> {
    let raw = read_blob(payload, blob)?;
    if raw.len() % 4 != 0 {
        bail!("TBASE03 f32 blob not aligned to 4 bytes");
    }
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

impl LoadedTbase3Archive {
    pub fn load(path: &Path) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        // SAFETY: read-only memory map of immutable TBASE03 archive.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 16 || &mmap[0..8] != TBASE3_MAGIC {
            bail!("invalid TBASE03 magic header");
        }
        let mlen = u64::from_le_bytes(mmap[8..16].try_into()?) as usize;
        if 16 + mlen > mmap.len() {
            bail!("truncated TBASE03 manifest");
        }
        let manifest: Tbase3Manifest = serde_json::from_slice(&mmap[16..16 + mlen])?;
        let layout = ExpertLayout::new(
            manifest.hidden_size,
            manifest.moe_intermediate_size,
            manifest.group_size,
        )?;
        if manifest.expert_blob_bytes != layout.total_bytes {
            bail!(
                "TBASE03 expert_blob_bytes mismatch: manifest={} vs layout={}",
                manifest.expert_blob_bytes,
                layout.total_bytes
            );
        }
        let payload_off = (16 + mlen).div_ceil(64) * 64;
        if payload_off > mmap.len() {
            bail!("truncated TBASE03 payload alignment");
        }
        let payload = &mmap[payload_off..];

        let mut hasher = Sha256::new();
        hasher.update(&mmap[..16 + mlen]);
        let sha256 = sha256_hex(&hasher.finalize());

        let mut routers = Vec::with_capacity(manifest.layers.len());
        let mut shared_gates = Vec::with_capacity(manifest.layers.len());
        for lm in &manifest.layers {
            routers.push(read_f32_blob(payload, &lm.router_f32)?);
            let sg = match &lm.shared_gate_inp_f32 {
                Some(b) => Some(read_f32_blob(payload, b)?),
                None => None,
            };
            shared_gates.push(sg);
        }

        Ok(Self {
            mmap,
            payload_off,
            manifest,
            layout,
            sha256,
            routers,
            shared_gates,
        })
    }

    /// Zero-copy slice directly into the mmap backing store for `(layer_pos, eid)`.
    pub fn expert_bytes(&self, layer_pos: usize, eid: usize) -> Result<&[u8]> {
        let lm = self
            .manifest
            .layers
            .get(layer_pos)
            .context("layer_pos out of bounds")?;
        if eid >= self.manifest.num_experts {
            bail!("expert id {eid} out of bounds");
        }
        let s = self.payload_off + (lm.experts_offset as usize) + eid * self.layout.total_bytes;
        let e = s + self.layout.total_bytes;
        if e > self.mmap.len() {
            bail!("TBASE03 expert slice out of bounds");
        }
        Ok(&self.mmap[s..e])
    }

    pub fn shared_expert_bytes(&self, layer_pos: usize) -> Result<Option<&[u8]>> {
        let lm = self
            .manifest
            .layers
            .get(layer_pos)
            .context("layer_pos out of bounds")?;
        match &lm.shared_expert_blob {
            Some(blob) => Ok(Some(read_blob(&self.mmap[self.payload_off..], blob)?)),
            None => Ok(None),
        }
    }
}

/// Softmax + Top-K normalized routing matching `qwen4exp.expert_weights_norm = True`.
pub fn route_top_k(
    router_w: &[f32],
    x: &[f32],
    num_experts: usize,
    d: usize,
    top_k: usize,
) -> Vec<(usize, f32)> {
    let mut logits = vec![0.0f32; num_experts];
    let mut max_l = f32::NEG_INFINITY;
    for (e, slot) in logits.iter_mut().enumerate() {
        let row = &router_w[e * d..(e + 1) * d];
        let mut dot = 0.0f32;
        for i in 0..d {
            dot += row[i] * x[i];
        }
        *slot = dot;
        if dot > max_l {
            max_l = dot;
        }
    }
    let mut sum = 0.0f32;
    for l in &mut logits {
        *l = (*l - max_l).exp();
        sum += *l;
    }
    let inv = 1.0 / sum.max(1e-12);
    let mut scored: Vec<(usize, f32)> = logits
        .into_iter()
        .enumerate()
        .map(|(e, v)| (e, v * inv))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k.min(num_experts));
    let w_sum: f32 = scored.iter().map(|(_, w)| *w).sum::<f32>().max(1e-12);
    for (_, w) in &mut scored {
        *w /= w_sum;
    }
    scored
}

fn sigmoid_f32(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn parse_matrix_2p(blob: &[u8], out_dim: usize, in_dim: usize, g: usize) -> MultiPlane2P3to1 {
    let p_len = out_dim * (in_dim / 4);
    let sc_len = out_dim * (in_dim / g) * 4;
    let p1 = blob[..p_len].to_vec();
    let p2 = blob[p_len..p_len * 2].to_vec();
    let sc = blob[p_len * 2..p_len * 2 + sc_len]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    MultiPlane2P3to1 {
        out_dim,
        in_dim,
        group_size: g,
        plane1_2bpw: p1,
        plane2_2bpw: p2,
        group_scales: sc,
    }
}

/// Bit-compatible CPU AVX2/Scalar zero-multiply reference engine for `LoadedTbase3Archive`.
pub struct MoeStreamCpuEngine;

impl MoeStreamCpuEngine {
    pub fn forward_layer(
        archive: &LoadedTbase3Archive,
        layer_pos: usize,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let m = &archive.manifest;
        let lay = archive.layout;
        let routes = route_top_k(
            &archive.routers[layer_pos],
            x,
            m.num_experts,
            lay.d,
            m.top_k,
        );
        let mut out = vec![0.0f32; lay.d];

        for (eid, w) in routes {
            let blob = archive.expert_bytes(layer_pos, eid)?;
            let gate = parse_matrix_2p(&blob[..lay.gate_bytes], lay.ff, lay.d, lay.g);
            let up = parse_matrix_2p(
                &blob[lay.up_base..lay.up_base + lay.gate_bytes],
                lay.ff,
                lay.d,
                lay.g,
            );
            let down = parse_matrix_2p(&blob[lay.down_base..], lay.d, lay.ff, lay.g);
            let y = swiglu_2plane_cpu(&gate, &up, &down, x, false);
            for i in 0..lay.d {
                out[i] += w * y[i];
            }
        }

        if let Some(sh_blob) = archive.shared_expert_bytes(layer_pos)? {
            let alpha = match &archive.shared_gates[layer_pos] {
                Some(sg) => sigmoid_f32(dot_f32(sg, x)),
                None => 1.0,
            };
            let gate = parse_matrix_2p(&sh_blob[..lay.gate_bytes], lay.ff, lay.d, lay.g);
            let up = parse_matrix_2p(
                &sh_blob[lay.up_base..lay.up_base + lay.gate_bytes],
                lay.ff,
                lay.d,
                lay.g,
            );
            let down = parse_matrix_2p(&sh_blob[lay.down_base..], lay.d, lay.ff, lay.g);
            let y = swiglu_2plane_cpu(&gate, &up, &down, x, false);
            for i in 0..lay.d {
                out[i] += alpha * y[i];
            }
        }

        Ok(out)
    }
}

/// Tiny auxiliary PTX 7.5 kernel for GPU-resident weighted MoE expert accumulation (`dst += alpha * src`).
const MOE_AUX_PTX_SRC: &str = r#"
.version 7.5
.target sm_75
.address_size 64

.visible .entry axpy_f32_kernel(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .f32 p_alpha,
    .param .u32 p_n
) {
    .reg .pred %p_oob;
    .reg .u32 %r_cta, %r_ntid, %r_tid, %r_i, %r_n;
    .reg .u64 %rd_dst, %rd_src, %rd_off, %rd_ad, %rd_as;
    .reg .f32 %f_alpha, %f_d, %f_s;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_i, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %r_n, [p_n];
    setp.ge.u32 %p_oob, %r_i, %r_n;
    @%p_oob bra L_AXPY_DONE;

    ld.param.u64 %rd_dst, [p_dst];
    ld.param.u64 %rd_src, [p_src];
    ld.param.f32 %f_alpha, [p_alpha];
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_ad, %rd_dst, %rd_off;
    add.u64 %rd_as, %rd_src, %rd_off;
    ld.global.f32 %f_d, [%rd_ad];
    ld.global.f32 %f_s, [%rd_as];
    fma.rn.f32 %f_d, %f_alpha, %f_s, %f_d;
    st.global.f32 [%rd_ad], %f_d;
L_AXPY_DONE:
    ret;
}
"#;

#[cfg(all(target_os = "linux", not(target_env = "musl")))]
mod gpu_moe {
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

    pub struct MoeStreamGpuEngine {
        api: CudaApi,
        ctx: CuContext,
        mod_base: CuModule,
        mod_mp: CuModule,
        mod_aux: CuModule,
        pub device_name: String,

        fn_q8_g128: CuFunction,
        fn_gemv_2p_g32: CuFunction,
        fn_silu_mul: CuFunction,
        fn_axpy: CuFunction,
        fn_verify_zero: CuFunction,

        layout: ExpertLayout,
        d_slot_pool: CuDevicePtr,
        d_shared_experts: Vec<Option<CuDevicePtr>>,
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

        d_x: CuDevicePtr,
        d_xq: CuDevicePtr,
        d_xas: CuDevicePtr,
        d_gate: CuDevicePtr,
        d_up: CuDevicePtr,
        d_mid: CuDevicePtr,
        d_mq: CuDevicePtr,
        d_mas: CuDevicePtr,
        d_down: CuDevicePtr,
        d_out: CuDevicePtr,
        d_zero_flag: CuDevicePtr,
        ephemeral_scratch: Vec<(CuDevicePtr, usize)>,
        all_allocs: Vec<CuDevicePtr>,
    }

    unsafe impl Send for MoeStreamGpuEngine {}

    impl MoeStreamGpuEngine {
        pub fn try_new(
            archive: &LoadedTbase3Archive,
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
            let mod_aux = load_ptx(&api, MOE_AUX_PTX_SRC, "MOE_AUX_PTX_SRC")?;

            let m = &archive.manifest;
            let lay = archive.layout;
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

            let mut all_allocs = Vec::new();
            let d_slot_pool = alloc_dev(&api, &mut all_allocs, total_slots * lay.total_bytes)?;

            // Upload resident shared experts (1 per layer)
            let mut d_shared_experts = Vec::with_capacity(m.num_layers);
            for l in 0..m.num_layers {
                if let Some(sh) = archive.shared_expert_bytes(l)? {
                    let p = alloc_dev(&api, &mut all_allocs, lay.total_bytes)?;
                    check(
                        unsafe {
                            (api.cu_memcpy_htod_v2)(p, sh.as_ptr() as *const c_void, sh.len())
                        },
                        "upload shared_expert",
                    )?;
                    d_shared_experts.push(Some(p));
                } else {
                    d_shared_experts.push(None);
                }
            }

            // Pre-pin hottest experts according to `.prof` pinned_order
            let mut slot_map = HashMap::with_capacity(total_slots);
            let mut slot_owner = vec![None; total_slots];
            let slot_last_used = vec![0u64; total_slots];
            let mut next_slot = 0usize;

            for &[li, ei] in &m.pinned_order {
                if next_slot >= pinned_slots {
                    break;
                }
                let l_pos = li as usize;
                let eid = ei as usize;
                if l_pos >= m.num_layers || eid >= m.num_experts {
                    continue;
                }
                if slot_map.contains_key(&(l_pos, eid)) {
                    continue;
                }
                let raw = archive.expert_bytes(l_pos, eid)?;
                let dst = d_slot_pool + (next_slot as u64) * (lay.total_bytes as u64);
                check(
                    unsafe {
                        (api.cu_memcpy_htod_v2)(dst, raw.as_ptr() as *const c_void, raw.len())
                    },
                    "pin hot expert",
                )?;
                slot_map.insert((l_pos, eid), next_slot);
                slot_owner[next_slot] = Some((l_pos, eid));
                next_slot += 1;
            }
            // Fill any remaining pinned slots sequentially
            'outer: for l_pos in 0..m.num_layers {
                for eid in 0..m.num_experts {
                    if next_slot >= pinned_slots {
                        break 'outer;
                    }
                    if slot_map.contains_key(&(l_pos, eid)) {
                        continue;
                    }
                    let raw = archive.expert_bytes(l_pos, eid)?;
                    let dst = d_slot_pool + (next_slot as u64) * (lay.total_bytes as u64);
                    check(
                        unsafe {
                            (api.cu_memcpy_htod_v2)(dst, raw.as_ptr() as *const c_void, raw.len())
                        },
                        "pin fallback expert",
                    )?;
                    slot_map.insert((l_pos, eid), next_slot);
                    slot_owner[next_slot] = Some((l_pos, eid));
                    next_slot += 1;
                }
            }

            let d_x = alloc_dev(&api, &mut all_allocs, lay.d * 4)?;
            let d_xq = alloc_dev(&api, &mut all_allocs, lay.d)?;
            let d_xas = alloc_dev(&api, &mut all_allocs, (lay.d / 128) * 4)?;
            let d_gate = alloc_dev(&api, &mut all_allocs, lay.ff * 4)?;
            let d_up = alloc_dev(&api, &mut all_allocs, lay.ff * 4)?;
            let d_mid = alloc_dev(&api, &mut all_allocs, lay.ff * 4)?;
            let d_mq = alloc_dev(&api, &mut all_allocs, lay.ff)?;
            let d_mas = alloc_dev(&api, &mut all_allocs, (lay.ff / 128) * 4)?;
            let d_down = alloc_dev(&api, &mut all_allocs, lay.d * 4)?;
            let d_out = alloc_dev(&api, &mut all_allocs, lay.d * 4)?;
            let d_zero_flag = alloc_dev(&api, &mut all_allocs, 4)?;

            let ephemeral_scratch = vec![
                (d_x, lay.d * 4),
                (d_xq, lay.d),
                (d_xas, (lay.d / 128) * 4),
                (d_gate, lay.ff * 4),
                (d_up, lay.ff * 4),
                (d_mid, lay.ff * 4),
                (d_mq, lay.ff),
                (d_mas, (lay.ff / 128) * 4),
                (d_down, lay.d * 4),
                (d_out, lay.d * 4),
            ];

            Ok(Some(Self {
                fn_q8_g128: get_fn(&api, mod_mp, "quant_i8_group128_kernel")?,
                fn_gemv_2p_g32: get_fn(&api, mod_mp, "gemv_2plane_3to1_g32_0mul")?,
                fn_silu_mul: get_fn(&api, mod_mp, "silu_mul_f32_kernel")?,
                fn_axpy: get_fn(&api, mod_aux, "axpy_f32_kernel")?,
                fn_verify_zero: get_fn(&api, mod_base, "verify_zero_slab_kernel")?,
                api,
                ctx,
                mod_base,
                mod_mp,
                mod_aux,
                device_name,
                layout: lay,
                d_slot_pool,
                d_shared_experts,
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
                d_x,
                d_xq,
                d_xas,
                d_gate,
                d_up,
                d_mid,
                d_mq,
                d_mas,
                d_down,
                d_out,
                d_zero_flag,
                ephemeral_scratch,
                all_allocs,
            }))
        }

        pub fn reset_stats(&mut self) {
            self.cache_hits = 0;
            self.cache_misses = 0;
            self.pcie_streamed_bytes = 0;
        }

        fn ensure_expert_resident(
            &mut self,
            archive: &LoadedTbase3Archive,
            layer_pos: usize,
            eid: usize,
        ) -> Result<CuDevicePtr> {
            self.clock += 1;
            if let Some(&slot) = self.slot_map.get(&(layer_pos, eid)) {
                self.cache_hits += 1;
                self.slot_last_used[slot] = self.clock;
                return Ok(self.d_slot_pool + (slot as u64) * (self.layout.total_bytes as u64));
            }

            self.cache_misses += 1;
            // Pick victim in dynamic LRU ring [pinned_slots..total_slots]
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
            if let Some(old_key) = self.slot_owner[victim].take() {
                self.slot_map.remove(&old_key);
            }
            let raw = archive.expert_bytes(layer_pos, eid)?;
            let dst = self.d_slot_pool + (victim as u64) * (self.layout.total_bytes as u64);
            check(
                unsafe {
                    (self.api.cu_memcpy_htod_v2)(dst, raw.as_ptr() as *const c_void, raw.len())
                },
                "stream cold expert HtoD",
            )?;
            self.pcie_streamed_bytes += raw.len() as u64;
            self.slot_owner[victim] = Some((layer_pos, eid));
            self.slot_last_used[victim] = self.clock;
            self.slot_map.insert((layer_pos, eid), victim);
            Ok(dst)
        }

        fn launch_q8_g128(
            &self,
            d_in: CuDevicePtr,
            d_q: CuDevicePtr,
            d_as: CuDevicePtr,
            nb: u32,
        ) -> Result<()> {
            let (mut px, mut pq, mut pas, mut pnb) = (d_in, d_q, d_as, nb);
            let mut ps: [*mut c_void; 4] = [
                &mut px as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut pas as *mut _ as *mut c_void,
                &mut pnb as *mut _ as *mut c_void,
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
                "quant_i8_group128",
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn launch_2p_g32(
            &self,
            d_w1: CuDevicePtr,
            d_w2: CuDevicePtr,
            d_ws: CuDevicePtr,
            d_xq: CuDevicePtr,
            d_as: CuDevicePtr,
            d_out: CuDevicePtr,
            out_dim: u32,
            nb: u32,
        ) -> Result<()> {
            let (mut w1, mut w2, mut ws, mut xq, mut asc, mut out, mut od, mut nblk) =
                (d_w1, d_w2, d_ws, d_xq, d_as, d_out, out_dim, nb);
            let mut ps: [*mut c_void; 8] = [
                &mut w1 as *mut _ as *mut c_void,
                &mut w2 as *mut _ as *mut c_void,
                &mut ws as *mut _ as *mut c_void,
                &mut xq as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut nblk as *mut _ as *mut c_void,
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
                "gemv_2plane_3to1_g32_0mul",
            )
        }

        fn execute_expert_slab(&self, slab_ptr: CuDevicePtr, weight: f32) -> Result<()> {
            let lay = self.layout;
            let nb_d = (lay.d / 128) as u32;
            let nb_ff = (lay.ff / 128) as u32;

            // gate_proj
            self.launch_2p_g32(
                slab_ptr + lay.gate_p1_off as u64,
                slab_ptr + lay.gate_p2_off as u64,
                slab_ptr + lay.gate_sc_off as u64,
                self.d_xq,
                self.d_xas,
                self.d_gate,
                lay.ff as u32,
                nb_d,
            )?;
            // up_proj
            self.launch_2p_g32(
                slab_ptr + (lay.up_base + lay.gate_p1_off) as u64,
                slab_ptr + (lay.up_base + lay.gate_p2_off) as u64,
                slab_ptr + (lay.up_base + lay.gate_sc_off) as u64,
                self.d_xq,
                self.d_xas,
                self.d_up,
                lay.ff as u32,
                nb_d,
            )?;
            // SiLU(gate) * up -> d_mid
            {
                let (mut pg, mut pu, mut pm, mut pn) =
                    (self.d_gate, self.d_up, self.d_mid, lay.ff as u32);
                let mut ps: [*mut c_void; 4] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_silu_mul,
                            pn.div_ceil(256),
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
            // quantize d_mid -> d_mq, d_mas
            self.launch_q8_g128(self.d_mid, self.d_mq, self.d_mas, nb_ff)?;
            // down_proj
            self.launch_2p_g32(
                slab_ptr + lay.down_p1_off as u64,
                slab_ptr + lay.down_p2_off as u64,
                slab_ptr + lay.down_sc_off as u64,
                self.d_mq,
                self.d_mas,
                self.d_down,
                lay.d as u32,
                nb_ff,
            )?;
            // d_out += weight * d_down
            {
                let (mut pd, mut ps_, mut pa, mut pn) =
                    (self.d_out, self.d_down, weight, lay.d as u32);
                let mut ps: [*mut c_void; 4] = [
                    &mut pd as *mut _ as *mut c_void,
                    &mut ps_ as *mut _ as *mut c_void,
                    &mut pa as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                ];
                check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.fn_axpy,
                            pn.div_ceil(256),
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
                    "axpy_f32",
                )?;
            }
            Ok(())
        }

        pub fn forward_layer(
            &mut self,
            archive: &LoadedTbase3Archive,
            layer_pos: usize,
            x: &[f32],
        ) -> Result<Vec<f32>> {
            check(
                unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
                "set_current",
            )?;
            let m = &archive.manifest;
            let lay = self.layout;
            let routes = route_top_k(
                &archive.routers[layer_pos],
                x,
                m.num_experts,
                lay.d,
                m.top_k,
            );

            check(
                unsafe {
                    (self.api.cu_memcpy_htod_v2)(self.d_x, x.as_ptr() as *const c_void, lay.d * 4)
                },
                "htod x",
            )?;
            check(
                unsafe { (self.api.cu_memset_d8_v2)(self.d_out, 0, lay.d * 4) },
                "zero d_out",
            )?;
            self.launch_q8_g128(self.d_x, self.d_xq, self.d_xas, (lay.d / 128) as u32)?;

            for (eid, w) in routes {
                let slab_ptr = self.ensure_expert_resident(archive, layer_pos, eid)?;
                self.execute_expert_slab(slab_ptr, w)?;
            }

            if let Some(sh_ptr) = self.d_shared_experts[layer_pos] {
                let alpha = match &archive.shared_gates[layer_pos] {
                    Some(sg) => sigmoid_f32(dot_f32(sg, x)),
                    None => 1.0,
                };
                self.execute_expert_slab(sh_ptr, alpha)?;
            }

            check(unsafe { (self.api.cu_ctx_synchronize)() }, "sync layer")?;
            let mut out = vec![0.0f32; lay.d];
            check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_v2)(
                        out.as_mut_ptr() as *mut c_void,
                        self.d_out,
                        lay.d * 4,
                    )
                },
                "dtoh out",
            )?;
            Ok(out)
        }

        /// Hardware-verified GPU Cryptographic Amnesia across ALL ephemeral scratch buffers
        /// and dynamic LRU expert cache slots (`cuMemsetD8_v2` + L1-bypass `verify_zero_slab_kernel`).
        pub fn wipe_session_vram(&mut self) -> Result<(usize, u32)> {
            check(
                unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
                "set_current(wipe)",
            )?;
            check(
                unsafe { (self.api.cu_memset_d8_v2)(self.d_zero_flag, 0, 4) },
                "zero d_zero_flag",
            )?;

            let mut total_wiped = 0usize;
            let mut regions = self.ephemeral_scratch.clone();
            if self.lru_slots > 0 {
                let lru_ptr = self.d_slot_pool
                    + (self.pinned_slots as u64) * (self.layout.total_bytes as u64);
                let lru_bytes = self.lru_slots * self.layout.total_bytes;
                regions.push((lru_ptr, lru_bytes));
            }

            for (ptr, bytes) in regions {
                if bytes == 0 {
                    continue;
                }
                check(
                    unsafe { (self.api.cu_memset_d8_v2)(ptr, 0, bytes) },
                    "wipe vram region",
                )?;
                let n_u32 = (bytes / 4) as u32;
                if n_u32 > 0 {
                    let mut p_ptr = ptr;
                    let mut p_n = n_u32;
                    let mut p_out = self.d_zero_flag;
                    let mut ps: [*mut c_void; 3] = [
                        &mut p_ptr as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                        &mut p_out as *mut _ as *mut c_void,
                    ];
                    let grid = n_u32.div_ceil(256).clamp(1, 1024);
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
                                ps.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        },
                        "verify_zero_slab_kernel",
                    )?;
                }
                total_wiped += bytes;
            }

            for s in self.pinned_slots..self.total_slots {
                if let Some(old_key) = self.slot_owner[s].take() {
                    self.slot_map.remove(&old_key);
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
                "dtoh residual_or",
            )?;
            Ok((total_wiped, residual_or))
        }
    }

    impl Drop for MoeStreamGpuEngine {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.api.cu_ctx_set_current)(self.ctx);
                for &p in &self.all_allocs {
                    let _ = (self.api.cu_mem_free_v2)(p);
                }
                let _ = (self.api.cu_module_unload)(self.mod_base);
                let _ = (self.api.cu_module_unload)(self.mod_mp);
                let _ = (self.api.cu_module_unload)(self.mod_aux);
                let _ = (self.api.cu_ctx_destroy_v2)(self.ctx);
            }
        }
    }
}

#[cfg(not(all(target_os = "linux", not(target_env = "musl"))))]
mod gpu_moe {
    use super::*;

    pub struct MoeStreamGpuEngine {
        pub device_name: String,
        pub total_slots: usize,
        pub pinned_slots: usize,
        pub lru_slots: usize,
        pub cache_hits: u64,
        pub cache_misses: u64,
        pub pcie_streamed_bytes: u64,
    }

    impl MoeStreamGpuEngine {
        pub fn try_new(
            _archive: &LoadedTbase3Archive,
            _vram_cache_mb: usize,
            _pin_ratio: f32,
        ) -> Result<Option<Self>> {
            Ok(None)
        }
        pub fn reset_stats(&mut self) {}
        pub fn forward_layer(
            &mut self,
            _archive: &LoadedTbase3Archive,
            _layer_pos: usize,
            _x: &[f32],
        ) -> Result<Vec<f32>> {
            bail!("CUDA unavailable")
        }
        pub fn wipe_session_vram(&mut self) -> Result<(usize, u32)> {
            Ok((0, 0))
        }
    }
}

pub use gpu_moe::MoeStreamGpuEngine;

#[derive(Debug, Clone, Serialize)]
pub struct MoeBenchReport {
    pub model_id: String,
    pub backend: String,
    pub zero_multiply: bool,
    pub num_layers: usize,
    pub total_model_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub vram_cache_mb: usize,
    pub vram_pool_mb: f64,
    pub total_slots: usize,
    pub pinned_slots: usize,
    pub lru_slots: usize,
    pub steps: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub hit_rate_pct: f64,
    pub pcie_streamed_mb: f64,
    pub avg_layer_us: f64,
    pub avg_full_model_moe_ms: f64,
    pub proj_full_model_moe_tok_per_sec: f64,
    pub teacher_snr_db: Option<f64>,
    pub teacher_cos: Option<f64>,
    pub gpu_vram_wiped_bytes: usize,
    pub gpu_residual_or: u32,
    pub vram_wipe_verified: bool,
}

/// High-level benchmark & real-weight teacher parity runner for `TBASE03` archives.
pub fn run_moe_stream_bench(
    archive: &LoadedTbase3Archive,
    vram_cache_mb: usize,
    pin_ratio: f32,
    steps: usize,
    ref_check: Option<&Path>,
) -> Result<MoeBenchReport> {
    let m = &archive.manifest;
    let mut gpu = MoeStreamGpuEngine::try_new(archive, vram_cache_mb, pin_ratio)?
        .context("CUDA driver (libcuda.so.1) unavailable for bench-moe")?;

    // Optional FP32 Teacher reference verification ("M3RF" binary format)
    let (teacher_snr_db, teacher_cos) = if let Some(rpath) = ref_check {
        let raw = std::fs::read(rpath)?;
        if raw.len() < 16 || &raw[0..4] != b"M3RF" {
            bail!("invalid M3RF reference header");
        }
        let n_l = u32::from_le_bytes(raw[4..8].try_into()?) as usize;
        let n_p = u32::from_le_bytes(raw[8..12].try_into()?) as usize;
        let d = u32::from_le_bytes(raw[12..16].try_into()?) as usize;
        if d != m.hidden_size || n_l != m.num_layers {
            bail!("M3RF dimension mismatch");
        }
        let floats: Vec<f32> = raw[16..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let x_len = n_p * d;
        let x_all = &floats[..x_len];
        let y_all = &floats[x_len..];

        let mut snrs = Vec::new();
        let mut coss = Vec::new();
        for l in 0..n_l {
            for p in 0..n_p {
                let xp = &x_all[p * d..(p + 1) * d];
                let y_ref = &y_all[(l * n_p + p) * d..(l * n_p + p + 1) * d];
                let y_got = gpu.forward_layer(archive, l, xp)?;
                let (snr, cos) = snr_cos_f32(y_ref, &y_got);
                snrs.push(snr);
                coss.push(cos);
            }
        }
        let avg_snr = snrs.iter().sum::<f64>() / snrs.len().max(1) as f64;
        let avg_cos = coss.iter().sum::<f64>() / coss.len().max(1) as f64;
        (
            Some((avg_snr * 100.0).round() / 100.0),
            Some((avg_cos * 100000.0).round() / 100000.0),
        )
    } else {
        (None, None)
    };

    // Timed streaming benchmark across `steps` token steps × all exported layers
    gpu.reset_stats();
    let d = m.hidden_size;
    let mut x_vecs: Vec<Vec<f32>> = Vec::with_capacity(steps);
    for s in 0..steps {
        // Generate deterministic unit-norm token activations (with mild temporal locality)
        let mut v = vec![0.0f32; d];
        let mut norm2 = 0.0f32;
        for (i, slot) in v.iter_mut().enumerate() {
            let val = (((s * 131 + i * 17) % 1009) as f32 - 504.0) * 0.002
                + ((((s / 4) * 37 + i * 7) % 503) as f32 - 251.0) * 0.003;
            *slot = val;
            norm2 += val * val;
        }
        let scale = (d as f32).sqrt() / norm2.sqrt().max(1e-6);
        for slot in &mut v {
            *slot *= scale;
        }
        x_vecs.push(v);
    }

    let t0 = Instant::now();
    for x in &x_vecs {
        for l in 0..m.num_layers {
            let _ = gpu.forward_layer(archive, l, x)?;
        }
    }
    let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
    let total_layer_calls = (steps * m.num_layers).max(1) as f64;
    let avg_layer_us = elapsed_us / total_layer_calls;
    let avg_full_model_moe_ms = (avg_layer_us * (m.total_model_layers as f64)) / 1000.0;
    let proj_tok_s = if avg_full_model_moe_ms > 0.0 {
        1000.0 / avg_full_model_moe_ms
    } else {
        0.0
    };

    let total_lookups = (gpu.cache_hits + gpu.cache_misses).max(1);
    let hit_rate_pct = (gpu.cache_hits as f64) * 100.0 / (total_lookups as f64);
    let pcie_mb = (gpu.pcie_streamed_bytes as f64) / (1024.0 * 1024.0);
    let vram_pool_mb = ((gpu.total_slots * archive.layout.total_bytes) as f64) / (1024.0 * 1024.0);

    let (gpu_vram_wiped_bytes, gpu_residual_or) = gpu.wipe_session_vram()?;

    Ok(MoeBenchReport {
        model_id: m.model_id.clone(),
        backend: format!("rust-tbase03-moe-ptx75-0mul ({})", gpu.device_name),
        zero_multiply: true,
        num_layers: m.num_layers,
        total_model_layers: m.total_model_layers,
        num_experts: m.num_experts,
        top_k: m.top_k,
        vram_cache_mb,
        vram_pool_mb: (vram_pool_mb * 100.0).round() / 100.0,
        total_slots: gpu.total_slots,
        pinned_slots: gpu.pinned_slots,
        lru_slots: gpu.lru_slots,
        steps,
        cache_hits: gpu.cache_hits,
        cache_misses: gpu.cache_misses,
        hit_rate_pct: (hit_rate_pct * 100.0).round() / 100.0,
        pcie_streamed_mb: (pcie_mb * 100.0).round() / 100.0,
        avg_layer_us: (avg_layer_us * 10.0).round() / 10.0,
        avg_full_model_moe_ms: (avg_full_model_moe_ms * 100.0).round() / 100.0,
        proj_full_model_moe_tok_per_sec: (proj_tok_s * 10.0).round() / 10.0,
        teacher_snr_db,
        teacher_cos,
        gpu_vram_wiped_bytes,
        gpu_residual_or,
        vram_wipe_verified: gpu_vram_wiped_bytes > 0 && gpu_residual_or == 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn pack_mp_bytes(mp: &MultiPlane2P3to1) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&mp.plane1_2bpw);
        v.extend_from_slice(&mp.plane2_2bpw);
        for &s in &mp.group_scales {
            v.extend_from_slice(&s.to_le_bytes());
        }
        v
    }

    #[test]
    fn moe_stream_tiny_cpu_gpu_parity_and_lru_eviction() {
        let (n_l, n_e, top_k, d, ff, g) = (2usize, 16usize, 4usize, 128usize, 128usize, 32usize);
        let lay = ExpertLayout::new(d, ff, g).unwrap();

        let mk_w = |r: usize, c: usize, seed: usize| -> Vec<f32> {
            (0..r * c)
                .map(|i| ((((i * 37 + seed * 19) % 1000) as f32) - 500.0) * 0.001)
                .collect()
        };
        let mk_expert = |seed: usize| -> Vec<u8> {
            let g_m = MultiPlane2P3to1::quantize_from_f32(&mk_w(ff, d, seed), ff, d, g).unwrap();
            let u_m =
                MultiPlane2P3to1::quantize_from_f32(&mk_w(ff, d, seed + 1), ff, d, g).unwrap();
            let d_m =
                MultiPlane2P3to1::quantize_from_f32(&mk_w(d, ff, seed + 2), d, ff, g).unwrap();
            let mut b = pack_mp_bytes(&g_m);
            b.extend_from_slice(&pack_mp_bytes(&u_m));
            b.extend_from_slice(&pack_mp_bytes(&d_m));
            assert_eq!(b.len(), lay.total_bytes);
            b
        };

        let mut payload = Vec::new();
        let align64 = |buf: &mut Vec<u8>| {
            let rem = buf.len() % 64;
            if rem != 0 {
                buf.resize(buf.len() + (64 - rem), 0);
            }
        };

        let mut layers = Vec::new();
        for l in 0..n_l {
            align64(&mut payload);
            let r_off = payload.len() as u64;
            let r_w = mk_w(n_e, d, 100 + l);
            for &v in &r_w {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let router_f32 = TbaseBlob {
                offset: r_off,
                length: (r_w.len() * 4) as u64,
            };

            align64(&mut payload);
            let sg_off = payload.len() as u64;
            let sg_w = mk_w(1, d, 200 + l);
            for &v in &sg_w {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let shared_gate_inp_f32 = Some(TbaseBlob {
                offset: sg_off,
                length: (sg_w.len() * 4) as u64,
            });

            align64(&mut payload);
            let sh_off = payload.len() as u64;
            let sh_b = mk_expert(300 + l * 10);
            payload.extend_from_slice(&sh_b);
            let shared_expert_blob = Some(TbaseBlob {
                offset: sh_off,
                length: sh_b.len() as u64,
            });

            align64(&mut payload);
            let experts_offset = payload.len() as u64;
            for e in 0..n_e {
                let eb = mk_expert(1000 + l * 100 + e * 3);
                payload.extend_from_slice(&eb);
            }
            layers.push(Tbase3LayerMeta {
                layer_idx: l,
                router_f32,
                shared_gate_inp_f32,
                shared_expert_blob,
                experts_offset,
            });
        }

        let manifest = Tbase3Manifest {
            schema: "tbase03-test".to_string(),
            model_id: "tiny-moe-test".to_string(),
            num_layers: n_l,
            total_model_layers: n_l,
            num_experts: n_e,
            top_k,
            hidden_size: d,
            moe_intermediate_size: ff,
            group_size: g,
            effective_bpw: 3.65,
            expert_blob_bytes: lay.total_bytes,
            pinned_order: vec![[0, 0], [0, 1], [1, 0], [1, 1]],
            layers,
        };
        let m_bytes = serde_json::to_vec(&manifest).unwrap();
        let tmp_path = std::env::temp_dir().join("test_tbase3_unit.bin");
        {
            let mut f = File::create(&tmp_path).unwrap();
            f.write_all(TBASE3_MAGIC).unwrap();
            f.write_all(&(m_bytes.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&m_bytes).unwrap();
            let pad = (16 + m_bytes.len()).div_ceil(64) * 64 - (16 + m_bytes.len());
            if pad > 0 {
                f.write_all(&vec![0u8; pad]).unwrap();
            }
            f.write_all(&payload).unwrap();
        }

        let archive = LoadedTbase3Archive::load(&tmp_path).unwrap();
        let x1: Vec<f32> = (0..d).map(|i| ((i as f32) - 64.0) * 0.02).collect();
        let x2: Vec<f32> = (0..d).map(|i| (64.0 - (i as f32)) * 0.015).collect();

        let cpu_y0 = MoeStreamCpuEngine::forward_layer(&archive, 0, &x1).unwrap();
        let cpu_y1 = MoeStreamCpuEngine::forward_layer(&archive, 1, &x2).unwrap();

        // Force tiny VRAM cache (0 MB -> clamped to top_k=4 slots, with 0 pinned + 4 LRU)
        // so cache misses, evictions, and subsequent repeat hits ALL exercise!
        if let Some(mut gpu) = MoeStreamGpuEngine::try_new(&archive, 0, 0.5).unwrap() {
            let gpu_y0 = gpu.forward_layer(&archive, 0, &x1).unwrap();
            let gpu_y0_repeat = gpu.forward_layer(&archive, 0, &x1).unwrap();
            let gpu_y1 = gpu.forward_layer(&archive, 1, &x2).unwrap();

            let (snr0, cos0) = snr_cos_f32(&cpu_y0, &gpu_y0);
            let (snr1, cos1) = snr_cos_f32(&cpu_y1, &gpu_y1);
            assert!(snr0 > 45.0 && cos0 > 0.9999, "L0 mismatch: {snr0} / {cos0}");
            assert!(snr1 > 45.0 && cos1 > 0.9999, "L1 mismatch: {snr1} / {cos1}");
            assert_eq!(gpu_y0, gpu_y0_repeat);
            assert!(gpu.cache_hits > 0 && gpu.cache_misses > 0);

            let (wiped, res_or) = gpu.wipe_session_vram().unwrap();
            assert!(wiped > 0);
            assert_eq!(res_or, 0);
        }

        let _ = std::fs::remove_file(&tmp_path);
    }
}
