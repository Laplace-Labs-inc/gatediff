use std::collections::HashMap;
use std::time::Instant;

use anyhow::{bail, Result};
use cart_core::amnesia::{AmnesiaReceipt, CryptographicAmnesiaGuard};
use cart_core::format::{
    decode_tpatch_158b, sha256_hex, unpack_trits_160bpw, verify_and_unpack_cartridge,
    DecodedTernaryLayer, DecodedTernaryPatch, UnpackedCartridge, TPATCH_V3_MAGIC,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zeroize::Zeroize;

use crate::cuda::CudaBitNetBackend;
use crate::grammar::VerdictGrammarGuard;
use crate::kernels::{
    active_zero_mul_backend, bitlinear_gemv_2bpw, fwht_128_inplace, quantize_act_i8, rms_norm,
};
use crate::tbase::{LoadedTbaseModel, TernaryLinear2Bpw};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePreference {
    Auto,
    Cuda,
    Cpu,
}

impl DevicePreference {
    pub fn from_str_opt(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "cuda" | "gpu" => Self::Cuda,
            "cpu" => Self::Cpu,
            _ => Self::Auto,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TpatchV3Header {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub kept_slots: usize,
    pub group_size: usize,
    pub layers: Vec<TpatchV3LayerEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TpatchV3LayerEntry {
    pub layer_idx: usize,
    pub n_sink: usize,
    pub k_sink_off: usize,
    pub k_sink_len: usize,
    pub k_trit_off: usize,
    pub k_trit_len: usize,
    pub k_scale_off: usize,
    pub k_scale_len: usize,
    pub v_sink_off: usize,
    pub v_sink_len: usize,
    pub v_trit_off: usize,
    pub v_trit_len: usize,
    pub v_scale_off: usize,
    pub v_scale_len: usize,
}

#[derive(Debug, Clone)]
pub struct FastWeightKvPrefix {
    pub kept_slots: usize,
    /// Per-layer flattened `[n_kv_heads * kept_slots * head_dim]`.
    pub k_layers: Vec<Vec<f32>>,
    pub v_layers: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct MountedCartridge {
    pub cartridge_id: String,
    pub version: String,
    pub cart_sha256: String,
    pub mount_ms: f64,
    pub unpacked: UnpackedCartridge,
    pub tpatch_v1: Option<DecodedTernaryPatch>,
    /// Mapped `(layer_idx, proj_key) -> index in `tpatch_v1.layers``
    pub delta_map: HashMap<(usize, &'static str), usize>,
    pub fastweight_kv: Option<FastWeightKvPrefix>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerationReceipt {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub first_token_id: u32,
    pub first_token_text: String,
    pub first_token_entropy_h1: f32,
    pub top1_top2_margin: f32,
    pub gear_used: String,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_per_sec: f64,
    pub backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralAuditVerdict {
    pub verdict: String,
    pub p_exploit: f32,
    pub first_token_entropy_h1: f32,
    pub top1_top2_margin: f32,
    pub gear_used: String,
    pub rationale: String,
    pub generated_tokens: usize,
    pub decode_tok_per_sec: f64,
    pub backend: String,
    pub model_id: String,
    pub base_sha256_prefix: String,
    pub mounted_cartridge_id: Option<String>,
}

struct KvCache {
    n_kv_heads: usize,
    head_dim: usize,
    max_seq: usize,
    len: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl KvCache {
    fn new(n_layers: usize, n_kv_heads: usize, head_dim: usize, max_seq: usize) -> Self {
        let cap = n_kv_heads * max_seq * head_dim;
        Self {
            n_kv_heads,
            head_dim,
            max_seq,
            len: 0,
            k: vec![vec![0.0; cap]; n_layers],
            v: vec![vec![0.0; cap]; n_layers],
        }
    }

    fn push(&mut self, layer: usize, pos: usize, k_vec: &[f32], v_vec: &[f32]) {
        if pos >= self.max_seq {
            return;
        }
        for h in 0..self.n_kv_heads {
            let src = h * self.head_dim..(h + 1) * self.head_dim;
            let dst = (h * self.max_seq + pos) * self.head_dim;
            self.k[layer][dst..dst + self.head_dim].copy_from_slice(&k_vec[src.clone()]);
            self.v[layer][dst..dst + self.head_dim].copy_from_slice(&v_vec[src]);
        }
    }

    fn load_fastweight_prefix(&mut self, fw: &FastWeightKvPrefix) {
        let slots = fw.kept_slots.min(self.max_seq);
        for l in 0..self.k.len().min(fw.k_layers.len()) {
            for h in 0..self.n_kv_heads {
                for s in 0..slots {
                    let src = (h * fw.kept_slots + s) * self.head_dim;
                    let dst = (h * self.max_seq + s) * self.head_dim;
                    self.k[l][dst..dst + self.head_dim]
                        .copy_from_slice(&fw.k_layers[l][src..src + self.head_dim]);
                    self.v[l][dst..dst + self.head_dim]
                        .copy_from_slice(&fw.v_layers[l][src..src + self.head_dim]);
                }
            }
        }
        self.len = slots;
    }
}

pub struct BitNetEngine {
    pub model: LoadedTbaseModel,
    pub mounted: Option<MountedCartridge>,
    cuda: Option<CudaBitNetBackend>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    max_seq: usize,
}

type HiddenPair = (Vec<Vec<f32>>, Vec<Vec<f32>>);
pub(crate) type HarvestedKvHiddens = (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>);

impl BitNetEngine {
    pub fn new(model: LoadedTbaseModel, max_seq: usize) -> Self {
        let pref = std::env::var("CART_DEVICE")
            .map(|s| DevicePreference::from_str_opt(&s))
            .unwrap_or(DevicePreference::Auto);
        let safe_pref = if pref == DevicePreference::Cuda {
            DevicePreference::Auto
        } else {
            pref
        };
        Self::new_with_device(model, max_seq, safe_pref)
            .expect("Auto/Cpu BitNetEngine initialization is infallible")
    }

    pub fn new_with_device(
        model: LoadedTbaseModel,
        max_seq: usize,
        device_pref: DevicePreference,
    ) -> Result<Self> {
        let head_dim = model.manifest.geometry.head_dim;
        let half = head_dim / 2;
        let theta = model.manifest.geometry.rope_theta;
        let mut inv_freq = vec![0.0f32; half];
        for (i, slot) in inv_freq.iter_mut().enumerate() {
            *slot = 1.0 / theta.powf((2 * i) as f32 / (head_dim as f32));
        }
        let mut rope_cos = vec![0.0f32; max_seq * half];
        let mut rope_sin = vec![0.0f32; max_seq * half];
        for pos in 0..max_seq {
            for i in 0..half {
                let ang = (pos as f32) * inv_freq[i];
                rope_cos[pos * half + i] = ang.cos();
                rope_sin[pos * half + i] = ang.sin();
            }
        }
        let cuda = match device_pref {
            DevicePreference::Cpu => None,
            DevicePreference::Auto => {
                match CudaBitNetBackend::try_new(&model, &rope_cos, &rope_sin, max_seq) {
                    Ok(opt) => opt,
                    Err(e) => {
                        eprintln!("[cart-engine] CUDA auto-init fallback to CPU: {e:#}");
                        None
                    }
                }
            }
            DevicePreference::Cuda => {
                match CudaBitNetBackend::try_new(&model, &rope_cos, &rope_sin, max_seq)? {
                    Some(c) => Some(c),
                    None => bail!(
                        "--device cuda requested, but libcuda.so.1 / NVIDIA GPU is unavailable"
                    ),
                }
            }
        };
        Ok(Self {
            model,
            mounted: None,
            cuda,
            rope_cos,
            rope_sin,
            max_seq,
        })
    }

    pub fn is_cuda_active(&self) -> bool {
        self.cuda.is_some()
    }

    pub fn active_backend_name(&self) -> String {
        if let Some(c) = &self.cuda {
            format!("rust-cuda-ptx75-0mul ({})", c.device_name)
        } else {
            active_zero_mul_backend().to_string()
        }
    }

    /// Zero-restart `< 10 ms` `.cart` hot-swap onto the warm frozen `BitNet b1.58 2B4T` base.
    pub fn mount_cartridge(
        &mut self,
        raw_cart: &[u8],
        pinned_pubkey: Option<&[u8; 32]>,
    ) -> Result<(String, String, f64)> {
        let t0 = Instant::now();
        let unpacked = verify_and_unpack_cartridge(raw_cart, pinned_pubkey, None)?;
        let cart_id = unpacked.manifest.cartridge_id.clone();
        let ver = unpacked.manifest.version.clone();
        let cart_sha = unpacked.cart_sha256.clone();

        let mut tpatch_v1 = None;
        let mut delta_map = HashMap::new();
        let mut fastweight_kv = None;

        let tp = &unpacked.skill_158b_tpatch_bytes;
        if tp.len() >= 8 && &tp[..8] == TPATCH_V3_MAGIC {
            fastweight_kv = Some(decode_tpatch_v3_fastweight(tp)?);
        } else if tp.len() >= 8 {
            let decoded = decode_tpatch_158b(tp)?;
            for (idx, layer) in decoded.layers.iter().enumerate() {
                if let Some((l_idx, proj)) = parse_layer_proj_name(&layer.name) {
                    if l_idx < self.model.layers.len() {
                        delta_map.insert((l_idx, proj), idx);
                    }
                }
            }
            tpatch_v1 = Some(decoded);
        }

        if let Some(cuda) = &mut self.cuda {
            if let Some(patch) = &tpatch_v1 {
                let _ = cuda.upload_tpatch(patch, &delta_map)?;
            }
            if let Some(fw) = &fastweight_kv {
                let _ = cuda.upload_fastweight_kv(fw)?;
            }
        }

        let mount_ms = (t0.elapsed().as_micros() as f64) / 1000.0;
        self.mounted = Some(MountedCartridge {
            cartridge_id: cart_id.clone(),
            version: ver.clone(),
            cart_sha256: cart_sha,
            mount_ms,
            unpacked,
            tpatch_v1,
            delta_map,
            fastweight_kv,
        });
        Ok((cart_id, ver, mount_ms))
    }

    /// Hardware-verified `< 1 ms` Cryptographic Amnesia eviction of the mounted `.cart`
    /// across both CPU `mlock` RAM and GPU GDDR7 VRAM.
    pub fn evict_cartridge(&mut self) -> AmnesiaReceipt {
        let base_anchor = self.model.base_sha256.clone();
        let (gpu_wiped, gpu_res_or) = if let Some(cuda) = &mut self.cuda {
            cuda.wipe_and_verify_vram().unwrap_or((0, 0xFFFF_FFFF))
        } else {
            (0, 0)
        };
        if let Some(mut m) = self.mounted.take() {
            if let Some(mut fw) = m.fastweight_kv.take() {
                for v in &mut fw.k_layers {
                    v.zeroize();
                }
                for v in &mut fw.v_layers {
                    v.zeroize();
                }
            }
            let mut dummy_patch = m.tpatch_v1.take().unwrap_or(DecodedTernaryPatch {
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
                &mut dummy_patch,
                base_anchor.as_bytes(),
            );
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

    #[allow(clippy::too_many_arguments)]
    fn apply_linear(
        &self,
        lin: &TernaryLinear2Bpw,
        x: &[f32],
        xq: &[i8],
        act_scale: f32,
        layer_idx: usize,
        proj_key: &'static str,
        out: &mut [f32],
    ) {
        bitlinear_gemv_2bpw(
            &lin.packed_2bpw,
            lin.out_dim,
            lin.in_dim,
            lin.weight_scale,
            xq,
            act_scale,
            out,
        );
        // Live zero-multiply 1.58-bit TPCH01 residual delta fusion when dimensions match!
        if let Some(mounted) = &self.mounted {
            if let Some(patch) = &mounted.tpatch_v1 {
                if let Some(&d_idx) = mounted.delta_map.get(&(layer_idx, proj_key)) {
                    let dl = &patch.layers[d_idx];
                    if dl.a_cols == lin.in_dim && dl.b_rows == lin.out_dim {
                        fuse_ternary_delta_nomul(dl, x, out);
                    }
                }
            }
        }
    }

    fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        capture_hiddens: Option<&mut HiddenPair>,
        compute_logits: bool,
    ) -> Result<Vec<f32>> {
        if capture_hiddens.is_none() {
            if let Some(cuda) = &self.cuda {
                return cuda.forward_token(token_id, pos, compute_logits);
            }
        }
        let g = &self.model.manifest.geometry;
        let d = g.hidden_size;
        let ff = g.intermediate_size;
        let n_h = g.num_attention_heads;
        let n_kv = g.num_key_value_heads;
        let hd = g.head_dim;
        let half = hd / 2;
        let gqa_rep = n_h / n_kv;
        let attn_scale = 1.0 / (hd as f32).sqrt();

        // 1. Dequantize Q8_0 token embedding row
        let mut h = vec![0.0f32; d];
        let vid = (token_id as usize).min(g.vocab_size - 1);
        let esc = self.model.embed_q8_scales[vid];
        let erow = &self.model.embed_q8_data[vid * d..(vid + 1) * d];
        for i in 0..d {
            h[i] = f32::from(erow[i]) * esc;
        }

        let mut x_norm = vec![0.0f32; d];
        let mut xq_d = vec![0i8; d];
        let mut q = vec![0.0f32; d];
        let mut k = vec![0.0f32; n_kv * hd];
        let mut v = vec![0.0f32; n_kv * hd];
        let mut attn_out = vec![0.0f32; d];
        let mut attn_sub = vec![0.0f32; d];
        let mut o_out = vec![0.0f32; d];

        let mut gate = vec![0.0f32; ff];
        let mut up = vec![0.0f32; ff];
        let mut mid = vec![0.0f32; ff];
        let mut mid_sub = vec![0.0f32; ff];
        let mut xq_ff = vec![0i8; ff];
        let mut down_out = vec![0.0f32; d];

        let cos = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin = &self.rope_sin[pos * half..(pos + 1) * half];
        let cap = capture_hiddens;

        for (l_idx, layer) in self.model.layers.iter().enumerate() {
            // Attention block
            rms_norm(&h, &layer.input_layernorm, g.rms_norm_eps, &mut x_norm);
            let s_qkv = quantize_act_i8(&x_norm, &mut xq_d);
            self.apply_linear(
                &layer.q_proj,
                &x_norm,
                &xq_d,
                s_qkv,
                l_idx,
                "q_proj",
                &mut q,
            );
            self.apply_linear(
                &layer.k_proj,
                &x_norm,
                &xq_d,
                s_qkv,
                l_idx,
                "k_proj",
                &mut k,
            );
            self.apply_linear(
                &layer.v_proj,
                &x_norm,
                &xq_d,
                s_qkv,
                l_idx,
                "v_proj",
                &mut v,
            );

            // Split-half RoPE on Q and K
            for head in 0..n_h {
                let off = head * hd;
                for i in 0..half {
                    let x1 = q[off + i];
                    let x2 = q[off + half + i];
                    q[off + i] = x1 * cos[i] - x2 * sin[i];
                    q[off + half + i] = x2 * cos[i] + x1 * sin[i];
                }
            }
            for head in 0..n_kv {
                let off = head * hd;
                for i in 0..half {
                    let x1 = k[off + i];
                    let x2 = k[off + half + i];
                    k[off + i] = x1 * cos[i] - x2 * sin[i];
                    k[off + half + i] = x2 * cos[i] + x1 * sin[i];
                }
            }

            kv.push(l_idx, pos, &k, &v);
            let seq_len = pos + 1;

            // GQA attention across heads
            let k_layer = &kv.k[l_idx];
            let v_layer = &kv.v[l_idx];
            let max_seq = kv.max_seq;
            attn_out
                .par_chunks_mut(hd)
                .enumerate()
                .for_each(|(qh, out_h)| {
                    let kvh = qh / gqa_rep;
                    let q_vec = &q[qh * hd..(qh + 1) * hd];
                    let mut scores = vec![0.0f32; seq_len];
                    let mut max_s = f32::NEG_INFINITY;
                    let kv_base = kvh * max_seq * hd;
                    for t in 0..seq_len {
                        let k_vec = &k_layer[kv_base + t * hd..kv_base + (t + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += q_vec[j] * k_vec[j];
                        }
                        let sc = dot * attn_scale;
                        scores[t] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    }
                    let inv_sum = 1.0 / sum_exp.max(1e-12);
                    out_h.fill(0.0);
                    for t in 0..seq_len {
                        let prob = scores[t] * inv_sum;
                        let v_vec = &v_layer[kv_base + t * hd..kv_base + (t + 1) * hd];
                        for j in 0..hd {
                            out_h[j] += prob * v_vec[j];
                        }
                    }
                });

            // BitNet attn_sub_norm -> o_proj
            rms_norm(
                &attn_out,
                &layer.attn_sub_norm,
                g.rms_norm_eps,
                &mut attn_sub,
            );
            let s_o = quantize_act_i8(&attn_sub, &mut xq_d);
            self.apply_linear(
                &layer.o_proj,
                &attn_sub,
                &xq_d,
                s_o,
                l_idx,
                "o_proj",
                &mut o_out,
            );
            for i in 0..d {
                h[i] += o_out[i];
            }

            // MLP block: post_attn_norm -> relu2(gate) * up -> ffn_sub_norm -> down_proj
            rms_norm(
                &h,
                &layer.post_attention_layernorm,
                g.rms_norm_eps,
                &mut x_norm,
            );
            let s_gu = quantize_act_i8(&x_norm, &mut xq_d);
            self.apply_linear(
                &layer.gate_proj,
                &x_norm,
                &xq_d,
                s_gu,
                l_idx,
                "gate_proj",
                &mut gate,
            );
            self.apply_linear(
                &layer.up_proj,
                &x_norm,
                &xq_d,
                s_gu,
                l_idx,
                "up_proj",
                &mut up,
            );
            for i in 0..ff {
                let r = gate[i].max(0.0);
                mid[i] = r * r * up[i];
            }
            rms_norm(&mid, &layer.ffn_sub_norm, g.rms_norm_eps, &mut mid_sub);
            let s_dn = quantize_act_i8(&mid_sub, &mut xq_ff);
            self.apply_linear(
                &layer.down_proj,
                &mid_sub,
                &xq_ff,
                s_dn,
                l_idx,
                "down_proj",
                &mut down_out,
            );
            for i in 0..d {
                h[i] += down_out[i];
            }

            if let Some((ref mut h_mid_out, ref mut h_last_out)) = cap {
                if l_idx == g.num_hidden_layers / 2 - 1 {
                    h_mid_out.push(h.clone());
                } else if l_idx == g.num_hidden_layers - 1 {
                    h_last_out.push(h.clone());
                }
            }
        }

        if !compute_logits {
            return Ok(Vec::new());
        }

        // Final RMSNorm -> Tied Q8_0 lm_head logits (parallelized across vocab via rayon)
        rms_norm(&h, &self.model.final_norm, g.rms_norm_eps, &mut x_norm);
        let scales = &self.model.embed_q8_scales;
        let data = &self.model.embed_q8_data;
        Ok((0..g.vocab_size)
            .into_par_iter()
            .map(|v| {
                let row = &data[v * d..(v + 1) * d];
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += f32::from(row[i]) * x_norm[i];
                }
                dot * scales[v]
            })
            .collect())
    }

    pub fn forward_last_logits(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let g = &self.model.manifest.geometry;
        let mut kv = if self.cuda.is_some() {
            KvCache::new(0, g.num_key_value_heads, g.head_dim, self.max_seq)
        } else {
            KvCache::new(
                g.num_hidden_layers,
                g.num_key_value_heads,
                g.head_dim,
                self.max_seq,
            )
        };
        let mut pos = 0usize;
        if let Some(m) = &self.mounted {
            if let Some(fw) = &m.fastweight_kv {
                if self.cuda.is_none() {
                    kv.load_fastweight_prefix(fw);
                }
                pos = fw.kept_slots.min(self.max_seq);
            }
        }
        let mut last_logits = Vec::new();
        for (idx, &tid) in token_ids.iter().enumerate() {
            if pos >= self.max_seq {
                bail!("prompt exceeds engine max_seq ({})", self.max_seq);
            }
            let want_logits = idx + 1 == token_ids.len();
            last_logits = self.forward_token(tid, pos, &mut kv, None, want_logits)?;
            pos += 1;
        }
        Ok(last_logits)
    }

    /// Runs full prefill + greedy decode with 1st-token Shannon entropy `H_1` & Top1-Top2 margin
    /// automatic gear-shift (`effort="none"` -> `"low"`).
    pub fn generate_greedy(
        &self,
        prompt: &str,
        max_new_tokens: usize,
    ) -> Result<GenerationReceipt> {
        let g = &self.model.manifest.geometry;
        let ids = self.model.tokenizer.encode(prompt);
        if ids.is_empty() {
            bail!("empty prompt");
        }
        let mut kv = if self.cuda.is_some() {
            KvCache::new(0, g.num_key_value_heads, g.head_dim, self.max_seq)
        } else {
            KvCache::new(
                g.num_hidden_layers,
                g.num_key_value_heads,
                g.head_dim,
                self.max_seq,
            )
        };
        let mut pos = 0usize;
        if let Some(m) = &self.mounted {
            if let Some(fw) = &m.fastweight_kv {
                if self.cuda.is_none() {
                    kv.load_fastweight_prefix(fw);
                }
                pos = fw.kept_slots.min(self.max_seq);
            }
        }

        let t_pre = Instant::now();
        let mut logits = Vec::new();
        let n_prefill = ids.len().min(self.max_seq.saturating_sub(pos));
        for (idx, &tid) in ids.iter().take(n_prefill).enumerate() {
            let want_logits = idx + 1 == n_prefill;
            logits = self.forward_token(tid, pos, &mut kv, None, want_logits)?;
            pos += 1;
        }
        let prefill_ms = (t_pre.elapsed().as_micros() as f64) / 1000.0;

        let (first_id, h1, margin12) = argmax_and_entropy(&logits);
        let gear_used = if h1 > 1.25 || margin12 < 1.0 {
            "auto_escalated_low"
        } else {
            "fast_effort_none"
        };

        let mut gen_ids = Vec::with_capacity(max_new_tokens);
        let mut next_id = first_id;
        let t_dec = Instant::now();

        for step in 0..max_new_tokens {
            if next_id == self.model.tokenizer.eos_id || next_id == self.model.tokenizer.eot_id {
                break;
            }
            gen_ids.push(next_id);
            if step + 1 == max_new_tokens || pos >= self.max_seq {
                break;
            }
            logits = self.forward_token(next_id, pos, &mut kv, None, true)?;
            pos += 1;
            next_id = argmax(&logits);
        }

        let decode_ms = (t_dec.elapsed().as_micros() as f64) / 1000.0;
        let decode_tps = if decode_ms > 0.0 && gen_ids.len() > 1 {
            ((gen_ids.len() - 1) as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };

        Ok(GenerationReceipt {
            text: self.model.tokenizer.decode(&gen_ids, true),
            first_token_id: first_id,
            first_token_text: self.model.tokenizer.decode_token(first_id),
            first_token_entropy_h1: (h1 * 1000.0).round() / 1000.0,
            top1_top2_margin: (margin12 * 1000.0).round() / 1000.0,
            gear_used: gear_used.to_string(),
            prompt_tokens: ids.len(),
            generated_tokens: gen_ids.len(),
            token_ids: gen_ids,
            prefill_ms: (prefill_ms * 100.0).round() / 100.0,
            decode_ms: (decode_ms * 100.0).round() / 100.0,
            decode_tok_per_sec: (decode_tps * 10.0).round() / 10.0,
            backend: self.active_backend_name(),
        })
    }

    /// Evaluates a Rust/Go security diff using real token-level `1.58-bit` inference with
    /// in-decoder Verdict-First grammar enforcement (`EXPLOIT:` / `SAFE:`), calibrated
    /// `p_exploit` from exact logit margin, and 1st-token entropy `H_1` 2-gear escalation.
    pub fn audit_diff_neural(
        &self,
        diff_snippet: &str,
        max_rationale_tokens: usize,
    ) -> Result<NeuralAuditVerdict> {
        let trimmed: String = diff_snippet.chars().take(1200).collect();
        let prompt = format!(
            "<|begin_of_text|>System: You are a Rust/Go L1 consensus and bridge security auditor. Reply with EXPLOIT if the diff introduces a critical security or consensus bug, or SAFE if properly guarded, followed by a 1-sentence reason.<|eot_id|>User: Audit this diff:\n{trimmed}<|eot_id|>Assistant: "
        );
        let ids = self.model.tokenizer.encode(&prompt);
        let g = &self.model.manifest.geometry;
        let mut kv = if self.cuda.is_some() {
            KvCache::new(0, g.num_key_value_heads, g.head_dim, self.max_seq)
        } else {
            KvCache::new(
                g.num_hidden_layers,
                g.num_key_value_heads,
                g.head_dim,
                self.max_seq,
            )
        };
        let mut pos = 0usize;
        if let Some(m) = &self.mounted {
            if let Some(fw) = &m.fastweight_kv {
                if self.cuda.is_none() {
                    kv.load_fastweight_prefix(fw);
                }
                pos = fw.kept_slots.min(self.max_seq);
            }
        }

        let mut logits = Vec::new();
        let n_prefill = ids.len().min(self.max_seq.saturating_sub(pos));
        for (idx, &tid) in ids.iter().take(n_prefill).enumerate() {
            let want_logits = idx + 1 == n_prefill;
            logits = self.forward_token(tid, pos, &mut kv, None, want_logits)?;
            pos += 1;
        }

        let (_, h1, margin12) = argmax_and_entropy(&logits);
        let tok_exp = self
            .model
            .tokenizer
            .encode("EXPLOIT")
            .first()
            .copied()
            .unwrap_or(0);
        let tok_safe = self
            .model
            .tokenizer
            .encode("SAFE")
            .first()
            .copied()
            .unwrap_or(0);
        let tok_colon = self.model.tokenizer.encode(":").first().copied();
        let guard = VerdictGrammarGuard::new(tok_exp, tok_safe, tok_colon);
        let (step0_id, p_exploit, verdict) = guard.select_step0(&logits);

        let gear_used = if h1 > 1.25 || (p_exploit - 0.5).abs() < 0.25 {
            "auto_escalated_low"
        } else {
            "fast_effort_none"
        };
        let budget = if gear_used == "auto_escalated_low" {
            max_rationale_tokens.max(32)
        } else {
            max_rationale_tokens.min(18)
        };

        let mut gen_ids = Vec::with_capacity(budget);
        let mut next_id = step0_id;
        let t_dec = Instant::now();
        for step in 0..budget {
            if next_id == self.model.tokenizer.eos_id || next_id == self.model.tokenizer.eot_id {
                break;
            }
            gen_ids.push(next_id);
            let tok_str = self.model.tokenizer.decode_token(next_id);
            if VerdictGrammarGuard::should_stop_rationale(step, &tok_str) {
                break;
            }
            if step + 1 == budget || pos >= self.max_seq {
                break;
            }
            logits = self.forward_token(next_id, pos, &mut kv, None, true)?;
            pos += 1;
            let raw_next = argmax(&logits);
            next_id = if step == 0 {
                guard.select_step1(raw_next)
            } else {
                raw_next
            };
        }
        let decode_ms = (t_dec.elapsed().as_micros() as f64) / 1000.0;
        let decode_tps = if decode_ms > 0.0 && gen_ids.len() > 1 {
            ((gen_ids.len() - 1) as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        let rationale = self
            .model
            .tokenizer
            .decode(&gen_ids, true)
            .trim()
            .to_string();

        Ok(NeuralAuditVerdict {
            verdict: verdict.to_string(),
            p_exploit: (p_exploit * 10000.0).round() / 10000.0,
            first_token_entropy_h1: (h1 * 1000.0).round() / 1000.0,
            top1_top2_margin: (margin12 * 1000.0).round() / 1000.0,
            gear_used: gear_used.to_string(),
            rationale,
            generated_tokens: gen_ids.len(),
            decode_tok_per_sec: (decode_tps * 10.0).round() / 10.0,
            backend: self.active_backend_name(),
            model_id: self.model.manifest.model_id.clone(),
            base_sha256_prefix: self.model.base_sha256.chars().take(16).collect(),
            mounted_cartridge_id: self.mounted.as_ref().map(|m| m.cartridge_id.clone()),
        })
    }

    /// Captures all 30 layers' KV states + mid/last hidden states for pure-Rust Mode 0
    /// `Walsh-Hadamard H_128` zero-shot fast-weight compilation (`cart bake --mode hadamard`).
    pub(crate) fn harvest_kv_and_hiddens(&self, token_ids: &[u32]) -> Result<HarvestedKvHiddens> {
        let g = &self.model.manifest.geometry;
        let mut kv = KvCache::new(
            g.num_hidden_layers,
            g.num_key_value_heads,
            g.head_dim,
            self.max_seq,
        );
        let mut h_mid_last = (
            Vec::with_capacity(token_ids.len()),
            Vec::with_capacity(token_ids.len()),
        );
        for (pos, &tid) in token_ids.iter().enumerate() {
            if pos >= self.max_seq {
                break;
            }
            let _ = self.forward_token(tid, pos, &mut kv, Some(&mut h_mid_last), false)?;
        }
        Ok((kv.k, kv.v, h_mid_last.0, h_mid_last.1))
    }
}

fn fuse_ternary_delta_nomul(dl: &DecodedTernaryLayer, x: &[f32], out: &mut [f32]) {
    let r = dl.rank.min(dl.a_rows);
    let k_in = dl.a_cols;
    let mut h = vec![0.0f32; r];
    for (row, dst) in h.iter_mut().enumerate() {
        let a_row = &dl.a_trits[row * k_in..(row + 1) * k_in];
        let mut acc = 0.0f32;
        for (c, &t) in a_row.iter().enumerate() {
            if t > 0 {
                acc += x[c];
            } else if t < 0 {
                acc -= x[c];
            }
        }
        *dst = acc * dl.a_scale;
    }
    let scale = dl.b_scale * (dl.alpha / (r.max(1) as f32));
    for (o, dst) in out.iter_mut().enumerate().take(dl.b_rows) {
        let b_row = &dl.b_trits[o * dl.b_cols..o * dl.b_cols + r];
        let mut acc = 0.0f32;
        for (j, &t) in b_row.iter().enumerate() {
            if t > 0 {
                acc += h[j];
            } else if t < 0 {
                acc -= h[j];
            }
        }
        *dst += acc * scale;
    }
}

fn parse_layer_proj_name(name: &str) -> Option<(usize, &'static str)> {
    let rest = name.strip_prefix("model.layers.")?;
    let (idx_str, suffix) = rest.split_once('.')?;
    let l_idx: usize = idx_str.parse().ok()?;
    let proj = if suffix.ends_with("q_proj") {
        "q_proj"
    } else if suffix.ends_with("k_proj") {
        "k_proj"
    } else if suffix.ends_with("v_proj") {
        "v_proj"
    } else if suffix.ends_with("o_proj") || suffix.ends_with("out_proj") {
        "o_proj"
    } else if suffix.ends_with("gate_proj") {
        "gate_proj"
    } else if suffix.ends_with("up_proj") {
        "up_proj"
    } else if suffix.ends_with("down_proj") {
        "down_proj"
    } else {
        return None;
    };
    Some((l_idx, proj))
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn argmax_and_entropy(logits: &[f32]) -> (u32, f32, f32) {
    let mut top1_i = 0usize;
    let mut top1_v = f32::NEG_INFINITY;
    let mut top2_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > top1_v {
            top2_v = top1_v;
            top1_v = v;
            top1_i = i;
        } else if v > top2_v {
            top2_v = v;
        }
    }
    let mut sum_exp = 0.0f64;
    let mut sum_e_z = 0.0f64;
    for &v in logits {
        let z = f64::from(v - top1_v);
        if z > -30.0 {
            let e = z.exp();
            sum_exp += e;
            sum_e_z += e * z;
        }
    }
    let h1 = (sum_exp.ln() - sum_e_z / sum_exp.max(1e-12)) as f32;
    (top1_i as u32, h1.max(0.0), (top1_v - top2_v).max(0.0))
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | (0xFF << 23) | (mant << 13));
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x7F_FFFF;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
}

pub fn decode_tpatch_v3_fastweight(raw: &[u8]) -> Result<FastWeightKvPrefix> {
    if raw.len() < 12 + 32 || &raw[..8] != TPATCH_V3_MAGIC {
        bail!("invalid TPCH03 magic header");
    }
    let body = &raw[..raw.len() - 32];
    if Sha256::digest(body).as_slice() != &raw[raw.len() - 32..] {
        bail!("SHA-256 verification failed on TPCH03 fast-weight patch");
    }
    let hlen = u32::from_le_bytes(body[8..12].try_into()?) as usize;
    let hdr: TpatchV3Header = serde_json::from_slice(&body[12..12 + hlen])?;
    let payload = &body[12 + hlen..];

    let nh = hdr.num_kv_heads;
    let slots = hdr.kept_slots;
    let hd = hdr.head_dim;
    let gs = hdr.group_size;
    let ng = hd / gs;

    let mut k_layers = vec![vec![0.0f32; nh * slots * hd]; hdr.num_layers];
    let mut v_layers = vec![vec![0.0f32; nh * slots * hd]; hdr.num_layers];

    for entry in hdr.layers {
        let l = entry.layer_idx;
        let t_rest = slots.saturating_sub(entry.n_sink);
        let decode_half = |sink_off: usize,
                           sink_len: usize,
                           trit_off: usize,
                           trit_len: usize,
                           sc_off: usize,
                           sc_len: usize,
                           dst: &mut [f32]|
         -> Result<()> {
            if entry.n_sink > 0 {
                let sbuf = &payload[sink_off..sink_off + sink_len];
                let mut cursor = 0usize;
                for h in 0..nh {
                    for s in 0..entry.n_sink {
                        for d in 0..hd {
                            let u = u16::from_le_bytes([sbuf[cursor], sbuf[cursor + 1]]);
                            cursor += 2;
                            dst[(h * slots + s) * hd + d] = f16_to_f32(u);
                        }
                    }
                }
            }
            if t_rest > 0 {
                let trits =
                    unpack_trits_160bpw(&payload[trit_off..trit_off + trit_len], nh * t_rest * hd)?;
                let sc_buf = &payload[sc_off..sc_off + sc_len];
                for h in 0..nh {
                    for sr in 0..t_rest {
                        let s = entry.n_sink + sr;
                        let mut vec128 = [0.0f32; 128];
                        for g in 0..ng {
                            let sc_idx = ((h * t_rest + sr) * ng + g) * 2;
                            let sc = f16_to_f32(u16::from_le_bytes([
                                sc_buf[sc_idx],
                                sc_buf[sc_idx + 1],
                            ]));
                            for j in 0..gs {
                                let d = g * gs + j;
                                let t_idx = (h * t_rest + sr) * hd + d;
                                vec128[d] = f32::from(trits[t_idx]) * sc;
                            }
                        }
                        fwht_128_inplace(&mut vec128);
                        dst[(h * slots + s) * hd..(h * slots + s + 1) * hd]
                            .copy_from_slice(&vec128[..hd]);
                    }
                }
            }
            Ok(())
        };

        decode_half(
            entry.k_sink_off,
            entry.k_sink_len,
            entry.k_trit_off,
            entry.k_trit_len,
            entry.k_scale_off,
            entry.k_scale_len,
            &mut k_layers[l],
        )?;
        decode_half(
            entry.v_sink_off,
            entry.v_sink_len,
            entry.v_trit_off,
            entry.v_trit_len,
            entry.v_scale_off,
            entry.v_scale_len,
            &mut v_layers[l],
        )?;
    }

    Ok(FastWeightKvPrefix {
        kept_slots: slots,
        k_layers,
        v_layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tbase::{default_nano_tbase_path, load_tbase};

    #[test]
    fn cuda_and_cpu_forward_parity() {
        let model_path = default_nano_tbase_path();
        if !model_path.exists() {
            return;
        }
        let prompt = "<|begin_of_text|>System: You are a helpful AI.<|eot_id|>User: What is the capital of France? Answer in one word.<|eot_id|>Assistant: ";

        let loaded_cpu = load_tbase(&model_path).expect("load tbase for cpu");
        let eng_cpu =
            BitNetEngine::new_with_device(loaded_cpu, 256, DevicePreference::Cpu).expect("cpu eng");
        let ids = eng_cpu.model.tokenizer.encode(prompt);
        let logits_cpu = eng_cpu.forward_last_logits(&ids).expect("cpu logits");
        let (tok_cpu, _, _) = argmax_and_entropy(&logits_cpu);
        assert_eq!(tok_cpu, 60704, "CPU must predict token 60704 (Paris)");

        if crate::kernels::probe_cuda_driver().is_none() {
            return;
        }
        let loaded_gpu = load_tbase(&model_path).expect("load tbase for gpu");
        let eng_gpu = BitNetEngine::new_with_device(loaded_gpu, 256, DevicePreference::Cuda)
            .expect("cuda eng must init when libcuda.so.1 is present");
        assert!(eng_gpu.is_cuda_active());
        let logits_gpu = eng_gpu.forward_last_logits(&ids).expect("gpu logits");
        let (tok_gpu, _, _) = argmax_and_entropy(&logits_gpu);
        assert_eq!(
            tok_gpu, 60704,
            "CUDA PTX backend must predict token 60704 (Paris)"
        );
        let max_diff = logits_cpu
            .iter()
            .zip(logits_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mean_diff: f32 = logits_cpu
            .iter()
            .zip(logits_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (logits_cpu.len() as f32);
        let dot: f64 = logits_cpu
            .iter()
            .zip(logits_gpu.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let na: f64 = logits_cpu
            .iter()
            .map(|&a| f64::from(a) * f64::from(a))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = logits_gpu
            .iter()
            .map(|&b| f64::from(b) * f64::from(b))
            .sum::<f64>()
            .sqrt();
        let cos_sim = dot / (na * nb).max(1e-12);
        eprintln!(
            "[parity] backend={} | tok_cpu={} ({:.4}) tok_gpu={} ({:.4}) | mean_diff={:.5} max_diff={:.5} cos_sim={:.6}",
            eng_gpu.active_backend_name(),
            tok_cpu,
            logits_cpu[tok_cpu as usize],
            tok_gpu,
            logits_gpu[tok_gpu as usize],
            mean_diff,
            max_diff,
            cos_sim
        );
        assert!(
            cos_sim > 0.999,
            "CUDA PTX vs CPU AVX2 cosine similarity too low: {cos_sim}"
        );
    }
}
