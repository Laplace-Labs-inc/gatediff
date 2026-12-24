use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use cart_core::format::{
    pack_cartridge, pack_trits_160bpw, verify_and_unpack_cartridge, verify_tamper_rejection,
    PackCartridgeParams, TPATCH_V3_MAGIC,
};
use ed25519_dalek::SigningKey;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::bitnet::{f32_to_f16, BitNetEngine};
use crate::kernels::fwht_128_inplace;

#[derive(Debug, Clone, Serialize)]
pub struct BakeReceipt {
    pub mode: String,
    pub cartridge_id: String,
    pub output_path: String,
    pub total_bytes: usize,
    pub tpch03_bytes: usize,
    pub kept_slots: usize,
    pub total_doc_tokens: usize,
    pub bake_ms: f64,
    pub public_key_hex: String,
    pub tamper_1bit_rejected: bool,
}

#[derive(Debug, Serialize)]
struct TpatchV3WriteEntry {
    layer_idx: usize,
    n_sink: usize,
    k_sink_off: usize,
    k_sink_len: usize,
    k_trit_off: usize,
    k_trit_len: usize,
    k_scale_off: usize,
    k_scale_len: usize,
    v_sink_off: usize,
    v_sink_len: usize,
    v_trit_off: usize,
    v_trit_len: usize,
    v_scale_off: usize,
    v_scale_len: usize,
}

fn make_default_identity_prof() -> Vec<u8> {
    let n_layers = 40u32;
    let n_experts = 256u32;
    let n_total = n_layers * n_experts;
    let mut out = Vec::with_capacity(20 + (n_total as usize) * 8);
    for v in [1u32, n_layers, n_experts, n_total, n_total] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for l in 0..n_layers as u16 {
        for e in 0..n_experts as u16 {
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&e.to_le_bytes());
        }
    }
    for idx in 0..n_total {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    out
}

fn quantize_hadamard_kv_slice(
    src_layer: &[f32],
    nh: usize,
    max_seq: usize,
    hd: usize,
    kept_positions: &[usize],
    n_sink: usize,
    group_size: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let slots = kept_positions.len();
    let n_sink = n_sink.min(slots);
    let t_rest = slots - n_sink;
    let ng = hd / group_size;

    let mut sink_bytes = Vec::with_capacity(nh * n_sink * hd * 2);
    for h in 0..nh {
        for &pos in kept_positions.iter().take(n_sink) {
            let off = (h * max_seq + pos) * hd;
            for d in 0..hd {
                sink_bytes.extend_from_slice(&f32_to_f16(src_layer[off + d]).to_le_bytes());
            }
        }
    }

    let mut trits = Vec::with_capacity(nh * t_rest * hd);
    let mut scale_bytes = Vec::with_capacity(nh * t_rest * ng * 2);

    for h in 0..nh {
        for &pos in kept_positions.iter().skip(n_sink) {
            let off = (h * max_seq + pos) * hd;
            let mut vec128 = [0.0f32; 128];
            vec128[..hd].copy_from_slice(&src_layer[off..off + hd]);
            // Orthonormal Sylvester Walsh-Hadamard H_128 rotation (pure add/sub!)
            fwht_128_inplace(&mut vec128);

            for g in 0..ng {
                let slice = &vec128[g * group_size..(g + 1) * group_size];
                let mean_abs =
                    (slice.iter().map(|v| v.abs()).sum::<f32>() / (group_size as f32)).max(1e-6);
                let thresh = 0.7 * mean_abs;
                let mut g_trits = [0i8; 32];
                let mut num = 0.0f32;
                let mut den = 0.0f32;
                for j in 0..group_size {
                    let t: i8 = if slice[j] > thresh {
                        1
                    } else if slice[j] < -thresh {
                        -1
                    } else {
                        0
                    };
                    g_trits[j] = t;
                    if t != 0 {
                        num += slice[j] * f32::from(t);
                        den += 1.0;
                    }
                }
                let sc = if den > 0.0 { num / den } else { 0.0 };
                scale_bytes.extend_from_slice(&f32_to_f16(sc).to_le_bytes());
                trits.extend_from_slice(&g_trits[..group_size]);
            }
        }
    }

    let trit_bytes = pack_trits_160bpw(&trits);
    (sink_bytes, trit_bytes, scale_bytes)
}

/// Mode 0 (`100% Pure Rust`, `0` backprop, `0 B` cloud egress):
/// Compiles private repository docs / protocol specs in a single forward pass through the
/// frozen `BitNet b1.58 2B4T` engine into an Ed25519-signed `CART01` bundle containing a
/// `1.60 bpw` Walsh-Hadamard `H_128` (`TPCH03`) fast-weight patch.
#[allow(clippy::too_many_arguments)]
pub fn bake_hadamard_zero_shot(
    engine: &BitNetEngine,
    docs_text: &str,
    cartridge_id: &str,
    version: &str,
    dsl_yaml_bytes: &[u8],
    routing_prof_opt: Option<&[u8]>,
    privkey_file: &Path,
    out_path: &Path,
    max_slots: usize,
) -> Result<BakeReceipt> {
    let t0 = Instant::now();
    let priv_hex = fs::read_to_string(privkey_file).with_context(|| {
        format!(
            "failed to read Ed25519 signing key {}",
            privkey_file.display()
        )
    })?;
    let priv_raw = hex::decode(priv_hex.trim()).context("invalid Ed25519 private key hex")?;
    let priv_arr: [u8; 32] = priv_raw
        .as_slice()
        .try_into()
        .map_err(|_| anyhow!("Ed25519 signing key must be 32 bytes"))?;
    let signing_key = SigningKey::from_bytes(&priv_arr);
    let pub_arr = signing_key.verifying_key().to_bytes();

    let prefix = format!(
        "<|begin_of_text|>System: Protocol Invariant Knowledge Base.<|eot_id|>User: Document:\n{}\n\n",
        docs_text.trim()
    );
    let token_ids = engine.model.tokenizer.encode(&prefix);
    let total_tokens = token_ids.len().min(512);
    let ids = &token_ids[..total_tokens];

    let (k_all, v_all, h_mid, h_last) = engine.harvest_kv_and_hiddens(ids)?;

    // Select top `max_slots` factual tokens while protecting 4 leading BOS sinks & 4 trailing tokens.
    let kept_slots = max_slots.min(total_tokens).max(1);
    let mut kept_positions: Vec<usize> = if total_tokens <= kept_slots {
        (0..total_tokens).collect()
    } else {
        let mut chosen = Vec::with_capacity(kept_slots);
        let head_keep = 4usize.min(kept_slots);
        let tail_keep = 4usize.min(kept_slots.saturating_sub(head_keep));
        for i in 0..head_keep {
            chosen.push(i);
        }
        let mid_budget = kept_slots.saturating_sub(head_keep + tail_keep);
        let mid_start = head_keep;
        let mid_end = total_tokens.saturating_sub(tail_keep);
        let mut scored: Vec<(usize, f32)> = (mid_start..mid_end)
            .map(|t| {
                let n1: f32 = h_mid
                    .get(t)
                    .map(|v| v.iter().map(|x| x * x).sum::<f32>().sqrt())
                    .unwrap_or(0.0);
                let n2: f32 = h_last
                    .get(t)
                    .map(|v| v.iter().map(|x| x * x).sum::<f32>().sqrt())
                    .unwrap_or(0.0);
                (t, n1 + n2)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (idx, _) in scored.into_iter().take(mid_budget) {
            chosen.push(idx);
        }
        for i in mid_end..total_tokens {
            chosen.push(i);
        }
        chosen.sort_unstable();
        chosen.dedup();
        chosen
    };
    kept_positions.truncate(kept_slots);

    let g = &engine.model.manifest.geometry;
    let nh = g.num_key_value_heads;
    let hd = g.head_dim;
    let n_sink = 1usize.min(kept_positions.len());
    let group_size = 32usize;
    let max_seq = k_all[0].len() / (nh * hd);

    let mut payload = Vec::new();
    let mut entries = Vec::with_capacity(g.num_hidden_layers);

    for l in 0..g.num_hidden_layers {
        let (ks, kt, ksc) = quantize_hadamard_kv_slice(
            &k_all[l],
            nh,
            max_seq,
            hd,
            &kept_positions,
            n_sink,
            group_size,
        );
        let (vs, vt, vsc) = quantize_hadamard_kv_slice(
            &v_all[l],
            nh,
            max_seq,
            hd,
            &kept_positions,
            n_sink,
            group_size,
        );

        let k_sink_off = payload.len();
        payload.extend_from_slice(&ks);
        let k_trit_off = payload.len();
        payload.extend_from_slice(&kt);
        let k_scale_off = payload.len();
        payload.extend_from_slice(&ksc);

        let v_sink_off = payload.len();
        payload.extend_from_slice(&vs);
        let v_trit_off = payload.len();
        payload.extend_from_slice(&vt);
        let v_scale_off = payload.len();
        payload.extend_from_slice(&vsc);

        entries.push(TpatchV3WriteEntry {
            layer_idx: l,
            n_sink,
            k_sink_off,
            k_sink_len: ks.len(),
            k_trit_off,
            k_trit_len: kt.len(),
            k_scale_off,
            k_scale_len: ksc.len(),
            v_sink_off,
            v_sink_len: vs.len(),
            v_trit_off,
            v_trit_len: vt.len(),
            v_scale_off,
            v_scale_len: vsc.len(),
        });
    }

    let hdr = serde_json::json!({
        "num_layers": g.num_hidden_layers,
        "num_kv_heads": nh,
        "head_dim": hd,
        "kept_slots": kept_positions.len(),
        "group_size": group_size,
        "layers": entries,
    });
    let hdr_bytes = serde_json::to_vec(&hdr)?;
    let mut tpch03 = Vec::with_capacity(12 + hdr_bytes.len() + payload.len() + 32);
    tpch03.extend_from_slice(TPATCH_V3_MAGIC);
    tpch03.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
    tpch03.extend_from_slice(&hdr_bytes);
    tpch03.extend_from_slice(&payload);
    let digest = Sha256::digest(&tpch03);
    tpch03.extend_from_slice(&digest);

    let default_prof;
    let prof_bytes = match routing_prof_opt {
        Some(p) => p,
        None => {
            default_prof = make_default_identity_prof();
            &default_prof
        }
    };

    let (packed_cart, manifest) = pack_cartridge(PackCartridgeParams {
        cartridge_id,
        version,
        target_archetypes: vec![
            "L1_CONSENSUS_CLIENT".to_string(),
            "rust_l1_execution".to_string(),
            "go_cosmos_chain".to_string(),
        ],
        base_model_id: &engine.model.manifest.model_id,
        base_model_sha256: &engine.model.base_sha256,
        bitdistill_chip_base_sha256: &engine.model.base_sha256,
        lease_ttl_sec: 3600,
        routing_prof_bytes: prof_bytes,
        skill_158b_tpatch_bytes: &tpch03,
        invariants_dsl_yaml_bytes: dsl_yaml_bytes,
        signing_key: &signing_key,
        compress_sections: true,
    })?;

    let _verified = verify_and_unpack_cartridge(&packed_cart, Some(&pub_arr), None)?;
    let tamper_rejected = verify_tamper_rejection(&packed_cart, Some(&pub_arr));

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, &packed_cart)?;

    Ok(BakeReceipt {
        mode: "hadamard-zero-shot-rust".to_string(),
        cartridge_id: manifest.cartridge_id,
        output_path: out_path.display().to_string(),
        total_bytes: packed_cart.len(),
        tpch03_bytes: tpch03.len(),
        kept_slots: kept_positions.len(),
        total_doc_tokens: total_tokens,
        bake_ms: ((t0.elapsed().as_micros() as f64) / 10.0).round() / 100.0,
        public_key_hex: manifest.public_key_hex,
        tamper_1bit_rejected: tamper_rejected,
    })
}
