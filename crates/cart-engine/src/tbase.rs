use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use cart_core::format::{pack_trits_160bpw, sha256_hex, unpack_trits_160bpw};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kernels::pack_row_2bpw_strided32;
use crate::tokenizer::BpeTokenizer;

pub const TBASE_MAGIC: &[u8; 8] = b"TBASE01\0";
pub const HF_BITNET_2B4T_REPO: &str = "microsoft/bitnet-b1.58-2B-4T";
pub const DEFAULT_NANO_FILENAME: &str = "bitnet-b1.58-2b4t.tbase";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelGeometry {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TbaseBlob {
    pub offset: u64,
    pub length: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TbaseTernaryTensor {
    pub out_dim: usize,
    pub in_dim: usize,
    pub weight_scale: f32,
    pub offset: u64,
    pub length: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TbaseLayerMeta {
    pub input_layernorm: TbaseBlob,
    pub post_attention_layernorm: TbaseBlob,
    pub attn_sub_norm: TbaseBlob,
    pub ffn_sub_norm: TbaseBlob,
    pub q_proj: TbaseTernaryTensor,
    pub k_proj: TbaseTernaryTensor,
    pub v_proj: TbaseTernaryTensor,
    pub o_proj: TbaseTernaryTensor,
    pub gate_proj: TbaseTernaryTensor,
    pub up_proj: TbaseTernaryTensor,
    pub down_proj: TbaseTernaryTensor,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TbaseManifest {
    pub schema: String,
    pub model_id: String,
    pub license: String,
    pub geometry: ModelGeometry,
    pub tokenizer_json: TbaseBlob,
    pub embed_q8_scales: TbaseBlob,
    pub embed_q8_data: TbaseBlob,
    pub final_norm: TbaseBlob,
    pub layers: Vec<TbaseLayerMeta>,
}

pub struct TernaryLinear2Bpw {
    pub out_dim: usize,
    pub in_dim: usize,
    pub weight_scale: f32,
    /// Strided-32 2.0 bpw packed weights (`[out_dim, in_dim / 4]`).
    pub packed_2bpw: Vec<u8>,
}

pub struct LoadedBitNetLayer {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub attn_sub_norm: Vec<f32>,
    pub ffn_sub_norm: Vec<f32>,
    pub q_proj: TernaryLinear2Bpw,
    pub k_proj: TernaryLinear2Bpw,
    pub v_proj: TernaryLinear2Bpw,
    pub o_proj: TernaryLinear2Bpw,
    pub gate_proj: TernaryLinear2Bpw,
    pub up_proj: TernaryLinear2Bpw,
    pub down_proj: TernaryLinear2Bpw,
}

pub struct LoadedTbaseModel {
    pub manifest: TbaseManifest,
    pub base_sha256: String,
    pub tokenizer: BpeTokenizer,
    pub embed_q8_scales: Vec<f32>,
    pub embed_q8_data: Vec<i8>,
    pub final_norm: Vec<f32>,
    pub layers: Vec<LoadedBitNetLayer>,
}

#[derive(Debug, Deserialize)]
struct HfBitNetConfig {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    rope_theta: f32,
    rms_norm_eps: f32,
}

#[derive(Debug, Deserialize)]
struct SafetensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn read_bf16_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn write_f32_slice(buf: &mut Vec<u8>, data: &[f32]) -> TbaseBlob {
    pad_64(buf);
    let offset = buf.len() as u64;
    buf.reserve(data.len() * 4);
    for &v in data {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    TbaseBlob {
        offset,
        length: (data.len() * 4) as u64,
    }
}

fn pad_64(buf: &mut Vec<u8>) {
    let rem = buf.len() % 64;
    if rem != 0 {
        buf.resize(buf.len() + (64 - rem), 0);
    }
}

fn read_f32_blob(payload: &[u8], blob: &TbaseBlob) -> Result<Vec<f32>> {
    let start = blob.offset as usize;
    let end = start + blob.length as usize;
    if end > payload.len() || blob.length % 4 != 0 {
        bail!("out-of-bounds f32 blob in .tbase");
    }
    Ok(payload[start..end]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn unpack_hf_u8_to_t160(packed_u8: &[u8], packed_rows: usize, in_dim: usize) -> (usize, Vec<u8>) {
    let out_dim = packed_rows * 4;
    let mut trits = vec![0i8; out_dim * in_dim];
    // Verified exact formula from `transformers/integrations/bitnet.py:116-122`:
    // row o = i * packed_rows + p, trit = ((packed[p, k] >> (2*i)) & 0b11) - 1
    for i in 0..4 {
        let shift = (2 * i) as u8;
        for p in 0..packed_rows {
            let src_row = &packed_u8[p * in_dim..(p + 1) * in_dim];
            let dst_row =
                &mut trits[(i * packed_rows + p) * in_dim..(i * packed_rows + p + 1) * in_dim];
            for k in 0..in_dim {
                dst_row[k] = (((src_row[k] >> shift) & 0x03) as i8) - 1;
            }
        }
    }
    (out_dim, pack_trits_160bpw(&trits))
}

/// Converts an official HuggingFace `microsoft/bitnet-b1.58-2B-4T` directory
/// (`config.json` + `tokenizer.json` + `model.safetensors`) directly in pure Rust into a
/// compact, self-contained `TBASE01` (`.tbase`) file (`1.60 bpw` ternary + `Q8_0` tied head).
pub fn convert_hf_bitnet_to_tbase(hf_dir: &Path, out_path: &Path) -> Result<String> {
    let cfg: HfBitNetConfig = serde_json::from_slice(
        &fs::read(hf_dir.join("config.json")).context("missing config.json")?,
    )?;
    let tok_bytes = fs::read(hf_dir.join("tokenizer.json")).context("missing tokenizer.json")?;
    let sf_file =
        File::open(hf_dir.join("model.safetensors")).context("missing model.safetensors")?;
    // SAFETY: read-only memory map of immutable safetensors checkpoint.
    let mmap = unsafe { Mmap::map(&sf_file)? };
    if mmap.len() < 8 {
        bail!("truncated model.safetensors");
    }
    let hdr_len = u64::from_le_bytes(mmap[0..8].try_into()?) as usize;
    let data_base = 8 + hdr_len;
    if data_base > mmap.len() {
        bail!("truncated safetensors header");
    }
    let raw_hdr: HashMap<String, serde_json::Value> = serde_json::from_slice(&mmap[8..data_base])?;
    let mut tensors: HashMap<String, SafetensorEntry> = HashMap::new();
    for (k, v) in raw_hdr {
        if k == "__metadata__" {
            continue;
        }
        tensors.insert(k, serde_json::from_value(v)?);
    }

    let get_bytes = |name: &str| -> Result<(&SafetensorEntry, &[u8])> {
        let e = tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor `{name}` in model.safetensors"))?;
        let s = data_base + e.data_offsets[0];
        let end = data_base + e.data_offsets[1];
        if end > mmap.len() {
            bail!("tensor `{name}` out of bounds");
        }
        Ok((e, &mmap[s..end]))
    };

    let mut payload = Vec::with_capacity(780 * 1024 * 1024);

    // 1. Embedded tokenizer.json
    pad_64(&mut payload);
    let tok_blob = TbaseBlob {
        offset: payload.len() as u64,
        length: tok_bytes.len() as u64,
    };
    payload.extend_from_slice(&tok_bytes);

    // 2. Tied embed_tokens / lm_head quantized per-row to Q8_0 (parallelized via rayon)
    let (emb_entry, emb_raw) = get_bytes("model.embed_tokens.weight")?;
    if emb_entry.dtype != "BF16" || emb_entry.shape != [cfg.vocab_size, cfg.hidden_size] {
        bail!(
            "unexpected embed_tokens dtype={} shape={:?}",
            emb_entry.dtype,
            emb_entry.shape
        );
    }
    let row_bytes_bf16 = cfg.hidden_size * 2;
    let q8_rows: Vec<(f32, Vec<i8>)> = (0..cfg.vocab_size)
        .into_par_iter()
        .map(|v| {
            let row_slice = &emb_raw[v * row_bytes_bf16..(v + 1) * row_bytes_bf16];
            let mut amax = 1e-6_f32;
            let mut frow = vec![0.0f32; cfg.hidden_size];
            for (dst, c) in frow.iter_mut().zip(row_slice.chunks_exact(2)) {
                let val = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                let a = val.abs();
                if a > amax {
                    amax = a;
                }
                *dst = val;
            }
            let inv = 127.0 / amax;
            let qrow: Vec<i8> = frow
                .iter()
                .map(|&val| (val * inv).round_ties_even().clamp(-127.0, 127.0) as i8)
                .collect();
            (amax / 127.0, qrow)
        })
        .collect();

    let mut emb_scales = Vec::with_capacity(cfg.vocab_size);
    let mut emb_q8_bytes = Vec::with_capacity(cfg.vocab_size * cfg.hidden_size);
    for (sc, qrow) in q8_rows {
        emb_scales.push(sc);
        for q in qrow {
            emb_q8_bytes.push(q as u8);
        }
    }
    let embed_q8_scales = write_f32_slice(&mut payload, &emb_scales);
    pad_64(&mut payload);
    let embed_q8_data = TbaseBlob {
        offset: payload.len() as u64,
        length: emb_q8_bytes.len() as u64,
    };
    payload.extend_from_slice(&emb_q8_bytes);

    // 3. Final RMSNorm
    let (_, norm_raw) = get_bytes("model.norm.weight")?;
    let final_norm = write_f32_slice(&mut payload, &read_bf16_vec(norm_raw));

    // 4. All 30 BitNet layers (parallel T160 conversion per layer)
    let layer_converted: Result<Vec<_>> = (0..cfg.num_hidden_layers)
        .into_par_iter()
        .map(|l| {
            let pfx = format!("model.layers.{l}");
            let in_norm = read_bf16_vec(get_bytes(&format!("{pfx}.input_layernorm.weight"))?.1);
            let post_norm =
                read_bf16_vec(get_bytes(&format!("{pfx}.post_attention_layernorm.weight"))?.1);
            let attn_sub =
                read_bf16_vec(get_bytes(&format!("{pfx}.self_attn.attn_sub_norm.weight"))?.1);
            let ffn_sub = read_bf16_vec(get_bytes(&format!("{pfx}.mlp.ffn_sub_norm.weight"))?.1);

            let conv_proj = |sub: &str| -> Result<(usize, usize, f32, Vec<u8>)> {
                let (we, wb) = get_bytes(&format!("{pfx}.{sub}.weight"))?;
                let (_, sb) = get_bytes(&format!("{pfx}.{sub}.weight_scale"))?;
                let w_scale = bf16_to_f32(u16::from_le_bytes([sb[0], sb[1]]));
                let packed_rows = we.shape[0];
                let in_dim = we.shape[1];
                let (out_dim, t160) = unpack_hf_u8_to_t160(wb, packed_rows, in_dim);
                Ok((out_dim, in_dim, w_scale, t160))
            };

            Ok((
                in_norm,
                post_norm,
                attn_sub,
                ffn_sub,
                conv_proj("self_attn.q_proj")?,
                conv_proj("self_attn.k_proj")?,
                conv_proj("self_attn.v_proj")?,
                conv_proj("self_attn.o_proj")?,
                conv_proj("mlp.gate_proj")?,
                conv_proj("mlp.up_proj")?,
                conv_proj("mlp.down_proj")?,
            ))
        })
        .collect();

    let mut layers_meta = Vec::with_capacity(cfg.num_hidden_layers);
    for (in_n, post_n, attn_s, ffn_s, qp, kp, vp, op, gp, up, dp) in layer_converted? {
        let input_layernorm = write_f32_slice(&mut payload, &in_n);
        let post_attention_layernorm = write_f32_slice(&mut payload, &post_n);
        let attn_sub_norm = write_f32_slice(&mut payload, &attn_s);
        let ffn_sub_norm = write_f32_slice(&mut payload, &ffn_s);
        let mut push_t160 =
            |(out_dim, in_dim, weight_scale, bytes): (usize, usize, f32, Vec<u8>)| {
                pad_64(&mut payload);
                let offset = payload.len() as u64;
                let length = bytes.len() as u64;
                payload.extend_from_slice(&bytes);
                TbaseTernaryTensor {
                    out_dim,
                    in_dim,
                    weight_scale,
                    offset,
                    length,
                }
            };
        layers_meta.push(TbaseLayerMeta {
            input_layernorm,
            post_attention_layernorm,
            attn_sub_norm,
            ffn_sub_norm,
            q_proj: push_t160(qp),
            k_proj: push_t160(kp),
            v_proj: push_t160(vp),
            o_proj: push_t160(op),
            gate_proj: push_t160(gp),
            up_proj: push_t160(up),
            down_proj: push_t160(dp),
        });
    }

    let manifest = TbaseManifest {
        schema: "laplace.tbase/v1".to_string(),
        model_id: "bitnet-b1.58-2b4t".to_string(),
        license: "MIT".to_string(),
        geometry: ModelGeometry {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_hidden_layers: cfg.num_hidden_layers,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_key_value_heads,
            head_dim: cfg.hidden_size / cfg.num_attention_heads,
            rope_theta: cfg.rope_theta,
            rms_norm_eps: cfg.rms_norm_eps,
        },
        tokenizer_json: tok_blob,
        embed_q8_scales,
        embed_q8_data,
        final_norm,
        layers: layers_meta,
    };

    let manifest_bytes = serde_json::to_vec(&manifest)?;
    let manifest_len: u32 = manifest_bytes.len().try_into()?;

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = out_path.with_extension("tbase.tmp");
    let mut f = File::create(&tmp_path)?;
    let mut hasher = Sha256::new();

    f.write_all(TBASE_MAGIC)?;
    hasher.update(TBASE_MAGIC);
    let len_bytes = manifest_len.to_le_bytes();
    f.write_all(&len_bytes)?;
    hasher.update(len_bytes);
    f.write_all(&manifest_bytes)?;
    hasher.update(&manifest_bytes);
    let pad_hdr = (64 - ((12 + manifest_bytes.len()) % 64)) % 64;
    if pad_hdr > 0 {
        let zeros = vec![0u8; pad_hdr];
        f.write_all(&zeros)?;
        hasher.update(&zeros);
    }
    f.write_all(&payload)?;
    hasher.update(&payload);
    let digest = hasher.finalize();
    f.write_all(&digest)?;
    f.flush()?;
    drop(f);
    fs::rename(&tmp_path, out_path)?;
    Ok(hex::encode(digest))
}

fn load_t160_to_2bpw(payload: &[u8], meta: &TbaseTernaryTensor) -> Result<TernaryLinear2Bpw> {
    let start = meta.offset as usize;
    let end = start + meta.length as usize;
    if end > payload.len() {
        bail!("out-of-bounds T160 tensor in .tbase");
    }
    let total = meta.out_dim * meta.in_dim;
    let trits = unpack_trits_160bpw(&payload[start..end], total)?;
    let row_bytes = meta.in_dim / 4;
    let mut packed_2bpw = vec![0u8; meta.out_dim * row_bytes];
    for o in 0..meta.out_dim {
        pack_row_2bpw_strided32(
            &trits[o * meta.in_dim..(o + 1) * meta.in_dim],
            &mut packed_2bpw[o * row_bytes..(o + 1) * row_bytes],
        );
    }
    Ok(TernaryLinear2Bpw {
        out_dim: meta.out_dim,
        in_dim: meta.in_dim,
        weight_scale: meta.weight_scale,
        packed_2bpw,
    })
}

/// Loads a `TBASE01` (`.tbase`) file via `mmap`, verifies its SHA-256 trailer, and repacks all
/// `1.60 bpw` weights in parallel into RAM-resident `2.0 bpw` strided-32 zero-multiply slabs.
pub fn load_tbase(path: &Path) -> Result<LoadedTbaseModel> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    // SAFETY: read-only memory map of immutable .tbase artifact.
    let mmap = unsafe { Mmap::map(&file)? };
    if mmap.len() < 12 + 32 || &mmap[..8] != TBASE_MAGIC {
        bail!("invalid TBASE01 magic header");
    }
    let body = &mmap[..mmap.len() - 32];
    let expected_sha = &mmap[mmap.len() - 32..];
    let actual_sha = Sha256::digest(body);
    if actual_sha.as_slice() != expected_sha {
        bail!("SHA-256 verification failed on {}", path.display());
    }
    let base_sha256 = hex::encode(actual_sha);

    let mlen = u32::from_le_bytes(body[8..12].try_into()?) as usize;
    let pad_hdr = (64 - ((12 + mlen) % 64)) % 64;
    let payload_start = 12 + mlen + pad_hdr;
    if payload_start > body.len() {
        bail!("truncated .tbase manifest");
    }
    let manifest: TbaseManifest = serde_json::from_slice(&body[12..12 + mlen])?;
    let payload = &body[payload_start..];

    let tok_s = manifest.tokenizer_json.offset as usize;
    let tok_e = tok_s + manifest.tokenizer_json.length as usize;
    let tokenizer = BpeTokenizer::from_json_bytes(&payload[tok_s..tok_e])?;

    let embed_q8_scales = read_f32_blob(payload, &manifest.embed_q8_scales)?;
    let emb_s = manifest.embed_q8_data.offset as usize;
    let emb_e = emb_s + manifest.embed_q8_data.length as usize;
    let embed_q8_data: Vec<i8> = payload[emb_s..emb_e].iter().map(|&b| b as i8).collect();
    let final_norm = read_f32_blob(payload, &manifest.final_norm)?;

    let layers: Result<Vec<LoadedBitNetLayer>> = manifest
        .layers
        .par_iter()
        .map(|lm| {
            Ok(LoadedBitNetLayer {
                input_layernorm: read_f32_blob(payload, &lm.input_layernorm)?,
                post_attention_layernorm: read_f32_blob(payload, &lm.post_attention_layernorm)?,
                attn_sub_norm: read_f32_blob(payload, &lm.attn_sub_norm)?,
                ffn_sub_norm: read_f32_blob(payload, &lm.ffn_sub_norm)?,
                q_proj: load_t160_to_2bpw(payload, &lm.q_proj)?,
                k_proj: load_t160_to_2bpw(payload, &lm.k_proj)?,
                v_proj: load_t160_to_2bpw(payload, &lm.v_proj)?,
                o_proj: load_t160_to_2bpw(payload, &lm.o_proj)?,
                gate_proj: load_t160_to_2bpw(payload, &lm.gate_proj)?,
                up_proj: load_t160_to_2bpw(payload, &lm.up_proj)?,
                down_proj: load_t160_to_2bpw(payload, &lm.down_proj)?,
            })
        })
        .collect();

    Ok(LoadedTbaseModel {
        manifest,
        base_sha256,
        tokenizer,
        embed_q8_scales,
        embed_q8_data,
        final_norm,
        layers: layers?,
    })
}

pub fn default_nano_tbase_path() -> PathBuf {
    let base = std::env::var("CART_CACHE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
            PathBuf::from(home).join(".cache").join("cart")
        });
    base.join("models").join(DEFAULT_NANO_FILENAME)
}

pub fn discover_local_hf_bitnet_dir() -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let snaps = PathBuf::from(home)
        .join(".cache/huggingface/hub/models--microsoft--bitnet-b1.58-2B-4T/snapshots");
    let mut dirs: Vec<PathBuf> = fs::read_dir(snaps)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("model.safetensors").exists() && p.join("tokenizer.json").exists())
        .collect();
    dirs.sort();
    dirs.pop()
}

fn download_file(url: &str, dest: &Path) -> Result<()> {
    if dest.exists() && fs::metadata(dest)?.len() > 0 {
        eprintln!(
            "[cart init] reusing already downloaded {}",
            dest.file_name().and_then(|s| s.to_str()).unwrap_or("file")
        );
        return Ok(());
    }
    let agent = ureq::AgentBuilder::new()
        .redirects(10)
        .user_agent("cart-cli/0.1.0")
        .timeout_connect(std::time::Duration::from_secs(30))
        .timeout_read(std::time::Duration::from_secs(120))
        .build();
    let resp = agent
        .get(url)
        .call()
        .with_context(|| format!("failed to download {url}"))?;
    let total_bytes: Option<u64> = resp
        .header("Content-Length")
        .and_then(|v| v.parse::<u64>().ok());
    let mut reader = resp.into_reader();
    let part_path = dest.with_extension("part");
    let mut f = File::create(&part_path)?;
    let mut buf = vec![0u8; 256 * 1024];
    let mut downloaded: u64 = 0;
    let mut next_report: u64 = 32 * 1024 * 1024;
    let t0 = std::time::Instant::now();
    let label = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        f.write_all(&buf[..n])?;
        downloaded += n as u64;
        if downloaded >= next_report {
            let elapsed = t0.elapsed().as_secs_f64().max(0.001);
            let mib = (downloaded as f64) / (1024.0 * 1024.0);
            let speed = mib / elapsed;
            if let Some(tot) = total_bytes {
                let tot_mib = (tot as f64) / (1024.0 * 1024.0);
                let pct = (downloaded as f64) * 100.0 / (tot.max(1) as f64);
                eprintln!(
                    "[cart init]   {label}: {mib:.1} / {tot_mib:.1} MiB ({pct:.1}%) @ {speed:.1} MiB/s"
                );
            } else {
                eprintln!("[cart init]   {label}: {mib:.1} MiB @ {speed:.1} MiB/s");
            }
            next_report += 32 * 1024 * 1024;
        }
    }
    f.flush()?;
    drop(f);
    fs::rename(&part_path, dest)?;
    let elapsed = t0.elapsed().as_secs_f64().max(0.001);
    let mib = (downloaded as f64) / (1024.0 * 1024.0);
    eprintln!(
        "[cart init]   {label}: done ({mib:.2} MiB in {elapsed:.1}s, {:.1} MiB/s)",
        mib / elapsed
    );
    Ok(())
}

/// Downloads (or reuses cached HuggingFace snapshot) `microsoft/bitnet-b1.58-2B-4T` (MIT License)
/// and converts it in pure Rust to `~/.cache/cart/models/bitnet-b1.58-2b4t.tbase`.
pub fn init_tier_nano(hf_dir_opt: Option<&Path>, out_path: &Path) -> Result<String> {
    if out_path.exists() {
        let raw_head = fs::read(out_path)?;
        if raw_head.len() > 44 && &raw_head[..8] == TBASE_MAGIC {
            return Ok(sha256_hex(&raw_head[..raw_head.len() - 32]));
        }
    }
    if let Some(dir) = hf_dir_opt {
        return convert_hf_bitnet_to_tbase(dir, out_path);
    }
    if let Some(local_snap) = discover_local_hf_bitnet_dir() {
        eprintln!(
            "[cart init] reusing local HF snapshot {} -> converting to TBASE01...",
            local_snap.display()
        );
        return convert_hf_bitnet_to_tbase(&local_snap, out_path);
    }

    let tmp_hf = out_path.with_extension("hf_download");
    fs::create_dir_all(&tmp_hf)?;
    let base_url = format!("https://huggingface.co/{HF_BITNET_2B4T_REPO}/resolve/main");
    for fname in ["config.json", "tokenizer.json", "model.safetensors"] {
        eprintln!("[cart init] downloading {base_url}/{fname} ...");
        download_file(&format!("{base_url}/{fname}"), &tmp_hf.join(fname))?;
    }
    let sha = convert_hf_bitnet_to_tbase(&tmp_hf, out_path)?;
    let _ = fs::remove_dir_all(&tmp_hf);
    Ok(sha)
}
