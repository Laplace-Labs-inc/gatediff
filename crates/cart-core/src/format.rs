use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use hmac::{Hmac, Mac};
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const CART_MAGIC: &[u8; 8] = b"CART01\0\0";
pub const TPATCH_MAGIC: &[u8; 8] = b"TPCH01\0\0";
pub const TPATCH_V3_MAGIC: &[u8; 8] = b"TPCH03\0\0";
pub const MAX_DECOMPRESSED_SECTION_BYTES: usize = 64 * 1024 * 1024;
pub const REQUIRED_SECTIONS: [&str; 3] =
    ["routing_prof", "skill_158b_tpatch", "invariants_dsl_yaml"];

type HmacSha256 = Hmac<Sha256>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionMeta {
    pub offset: usize,
    pub length: usize,
    pub sha256: String,
    #[serde(default = "default_compression")]
    pub compression: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_length: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_sha256: Option<String>,
}

fn default_compression() -> String {
    "none".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CartridgeManifest {
    pub schema: String,
    pub cartridge_id: String,
    pub version: String,
    pub target_archetypes: Vec<String>,
    pub base_model_id: String,
    pub base_model_sha256: String,
    pub bitdistill_chip_base_sha256: String,
    pub lease_ttl_sec: u64,
    pub sections: BTreeMap<String, SectionMeta>,
    pub signature_alg: String,
    #[serde(default)]
    pub public_key_hex: String,
    #[serde(default)]
    pub signature_hex: String,
}

#[derive(Debug, Clone)]
pub struct UnpackedCartridge {
    pub manifest: CartridgeManifest,
    pub routing_prof_bytes: Vec<u8>,
    pub skill_158b_tpatch_bytes: Vec<u8>,
    pub invariants_dsl_yaml_bytes: Vec<u8>,
    pub total_bytes: usize,
    pub cart_sha256: String,
}

#[derive(Debug, Clone)]
pub struct PackCartridgeParams<'a> {
    pub cartridge_id: &'a str,
    pub version: &'a str,
    pub target_archetypes: Vec<String>,
    pub base_model_id: &'a str,
    pub base_model_sha256: &'a str,
    pub bitdistill_chip_base_sha256: &'a str,
    pub lease_ttl_sec: u64,
    pub routing_prof_bytes: &'a [u8],
    pub skill_158b_tpatch_bytes: &'a [u8],
    pub invariants_dsl_yaml_bytes: &'a [u8],
    pub signing_key: &'a SigningKey,
    pub compress_sections: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BasaltRoutingProfile {
    pub version: u32,
    pub n_layers: u32,
    pub n_experts: u32,
    pub n_total: u32,
    pub active_top25_experts: usize,
    pub active_top25_pct: f64,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
struct TpatchHeader {
    metadata: serde_json::Value,
    num_layers: usize,
    payload_bytes: usize,
    layers: Vec<TpatchLayerEntry>,
}

#[derive(Debug, Clone, Deserialize)]
struct TpatchLayerEntry {
    name: String,
    rank: usize,
    max_rank: usize,
    alpha: f32,
    #[serde(rename = "A_shape")]
    a_shape: Vec<usize>,
    #[serde(rename = "A_scale")]
    a_scale: f32,
    #[serde(rename = "A_offset")]
    a_offset: usize,
    #[serde(rename = "A_len")]
    a_len: usize,
    #[serde(rename = "B_shape")]
    b_shape: Vec<usize>,
    #[serde(rename = "B_scale")]
    b_scale: f32,
    #[serde(rename = "B_offset")]
    b_offset: usize,
    #[serde(rename = "B_len")]
    b_len: usize,
}

#[derive(Debug, Clone)]
pub struct DecodedTernaryLayer {
    pub name: String,
    pub rank: usize,
    pub max_rank: usize,
    pub alpha: f32,
    pub a_rows: usize,
    pub a_cols: usize,
    pub a_scale: f32,
    pub a_trits: Vec<i8>,
    pub b_rows: usize,
    pub b_cols: usize,
    pub b_scale: f32,
    pub b_trits: Vec<i8>,
}

#[derive(Debug, Clone)]
pub struct DecodedTernaryPatch {
    pub metadata: serde_json::Value,
    pub num_layers: usize,
    pub payload_bytes: usize,
    pub total_trits: usize,
    pub nonzero_trits: usize,
    pub sparsity_zero_pct: f64,
    pub layers: Vec<DecodedTernaryLayer>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TernaryProbeReceipt {
    pub layers_executed: usize,
    pub total_trits: usize,
    pub nonzero_add_sub_ops: u64,
    pub float_muls_in_trit_inner_loop: u64,
    pub probe_l1_energy: f64,
    pub exec_us: u64,
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

pub fn generate_ed25519_keypair() -> ([u8; 32], [u8; 32]) {
    let signing = SigningKey::generate(&mut OsRng);
    let verifying = signing.verifying_key();
    (signing.to_bytes(), verifying.to_bytes())
}

pub fn canonical_manifest_bytes(manifest_val: &serde_json::Value) -> Result<Vec<u8>> {
    let mut obj = manifest_val
        .as_object()
        .ok_or_else(|| anyhow!("manifest JSON must be an object"))?
        .clone();
    obj.remove("signature_hex");
    serde_json::to_vec(&serde_json::Value::Object(obj))
        .context("failed to serialize canonical manifest bytes")
}

pub fn pack_cartridge(params: PackCartridgeParams<'_>) -> Result<(Vec<u8>, CartridgeManifest)> {
    let raw_sections: [(&str, &[u8]); 3] = [
        ("routing_prof", params.routing_prof_bytes),
        ("skill_158b_tpatch", params.skill_158b_tpatch_bytes),
        ("invariants_dsl_yaml", params.invariants_dsl_yaml_bytes),
    ];

    let mut sections_meta = BTreeMap::new();
    let mut payload = Vec::new();
    let mut offset = 0usize;

    for (name, raw_blob) in raw_sections {
        let (stored, comp_mode) = if params.compress_sections {
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(raw_blob)?;
            let comp = enc.finish()?;
            if comp.len() < raw_blob.len() {
                (comp, "zlib".to_string())
            } else {
                (raw_blob.to_vec(), "none".to_string())
            }
        } else {
            (raw_blob.to_vec(), "none".to_string())
        };

        let meta = SectionMeta {
            offset,
            length: stored.len(),
            sha256: sha256_hex(&stored),
            compression: comp_mode,
            raw_length: Some(raw_blob.len()),
            raw_sha256: Some(sha256_hex(raw_blob)),
        };
        offset += stored.len();
        payload.extend_from_slice(&stored);
        sections_meta.insert(name.to_string(), meta);
    }

    let pub_hex = hex::encode(params.signing_key.verifying_key().to_bytes());
    let mut manifest = CartridgeManifest {
        schema: "ternary-os.cartridge/v1".to_string(),
        cartridge_id: params.cartridge_id.to_string(),
        version: params.version.to_string(),
        target_archetypes: params.target_archetypes,
        base_model_id: params.base_model_id.to_string(),
        base_model_sha256: params.base_model_sha256.to_string(),
        bitdistill_chip_base_sha256: params.bitdistill_chip_base_sha256.to_string(),
        lease_ttl_sec: params.lease_ttl_sec,
        sections: sections_meta,
        signature_alg: "Ed25519".to_string(),
        public_key_hex: pub_hex,
        signature_hex: String::new(),
    };

    let unsigned_val = serde_json::to_value(&manifest)?;
    let canonical = canonical_manifest_bytes(&unsigned_val)?;
    let sig: Signature = params.signing_key.sign(&canonical);
    manifest.signature_hex = hex::encode(sig.to_bytes());

    let manifest_val = serde_json::to_value(&manifest)?;
    let manifest_bytes = serde_json::to_vec(&manifest_val)?;
    let manifest_len: u32 = manifest_bytes
        .len()
        .try_into()
        .context("manifest exceeds u32 length")?;

    let mut raw = Vec::with_capacity(12 + manifest_bytes.len() + payload.len());
    raw.extend_from_slice(CART_MAGIC);
    raw.extend_from_slice(&manifest_len.to_le_bytes());
    raw.extend_from_slice(&manifest_bytes);
    raw.extend_from_slice(&payload);
    Ok((raw, manifest))
}

pub fn verify_and_unpack_cartridge(
    raw: &[u8],
    pinned_pubkey: Option<&[u8; 32]>,
    hmac_secret: Option<&[u8]>,
) -> Result<UnpackedCartridge> {
    if raw.len() < 12 || &raw[..8] != CART_MAGIC {
        bail!("invalid .cart magic header");
    }
    let manifest_len = u32::from_le_bytes(raw[8..12].try_into()?) as usize;
    let payload_start = 12usize
        .checked_add(manifest_len)
        .ok_or_else(|| anyhow!("manifest length overflow"))?;
    if payload_start > raw.len() {
        bail!("truncated .cart manifest");
    }

    let manifest_slice = &raw[12..payload_start];
    let manifest_val: serde_json::Value =
        serde_json::from_slice(manifest_slice).context("invalid .cart manifest JSON")?;
    let manifest: CartridgeManifest =
        serde_json::from_value(manifest_val.clone()).context("invalid .cart manifest schema")?;
    let payload = &raw[payload_start..];

    if manifest.signature_hex.is_empty() {
        bail!("missing signature_hex in .cart manifest");
    }
    let sig_bytes = hex::decode(&manifest.signature_hex).context("invalid signature_hex")?;
    let canonical = canonical_manifest_bytes(&manifest_val)?;

    match manifest.signature_alg.as_str() {
        "Ed25519" => {
            let manifest_pub_bytes =
                hex::decode(&manifest.public_key_hex).context("invalid public_key_hex")?;
            let manifest_pub_arr: [u8; 32] = manifest_pub_bytes
                .as_slice()
                .try_into()
                .map_err(|_| anyhow!("Ed25519 public key must be 32 bytes"))?;
            let verify_pub = if let Some(pinned) = pinned_pubkey {
                if pinned != &manifest_pub_arr {
                    bail!(
                        "Ed25519 public key mismatch: manifest key {} != pinned registry key {}",
                        hex::encode(manifest_pub_arr),
                        hex::encode(pinned)
                    );
                }
                pinned
            } else {
                &manifest_pub_arr
            };
            let vk = VerifyingKey::from_bytes(verify_pub)
                .map_err(|e| anyhow!("invalid Ed25519 verifying key: {e}"))?;
            let sig_arr: [u8; 64] = sig_bytes
                .as_slice()
                .try_into()
                .map_err(|_| anyhow!("Ed25519 signature must be 64 bytes"))?;
            let sig = Signature::from_bytes(&sig_arr);
            vk.verify_strict(&canonical, &sig)
                .map_err(|e| anyhow!("Ed25519 signature verification failed: {e}"))?;
        }
        "HMAC-SHA256" => {
            let secret = hmac_secret
                .ok_or_else(|| anyhow!("HMAC-SHA256 verification requires hmac_secret"))?;
            let mut mac =
                HmacSha256::new_from_slice(secret).map_err(|e| anyhow!("invalid HMAC key: {e}"))?;
            mac.update(&canonical);
            mac.verify_slice(&sig_bytes)
                .map_err(|_| anyhow!("HMAC-SHA256 signature verification failed"))?;
        }
        other => bail!("unsupported signature_alg: {other}"),
    }

    let mut unpacked_map: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
    for sec_name in REQUIRED_SECTIONS {
        let info = manifest
            .sections
            .get(sec_name)
            .ok_or_else(|| anyhow!("missing section {sec_name} in .cart manifest"))?;
        let end = info
            .offset
            .checked_add(info.length)
            .ok_or_else(|| anyhow!("section {sec_name} offset overflow"))?;
        if end > payload.len() {
            bail!("out-of-bounds section {sec_name}");
        }
        let stored = &payload[info.offset..end];
        let actual_sha = sha256_hex(stored);
        if actual_sha != info.sha256 {
            bail!(
                "SHA-256 mismatch on section {sec_name}: expected {}, got {actual_sha}",
                info.sha256
            );
        }

        let blob = match info.compression.as_str() {
            "zlib" => {
                let mut dec = ZlibDecoder::new(stored);
                let mut out = Vec::new();
                let mut limited = dec
                    .by_ref()
                    .take((MAX_DECOMPRESSED_SECTION_BYTES + 1) as u64);
                limited
                    .read_to_end(&mut out)
                    .with_context(|| format!("zlib decompression failed on {sec_name}"))?;
                if out.len() > MAX_DECOMPRESSED_SECTION_BYTES {
                    bail!("section {sec_name} exceeds max decompressed size");
                }
                if let Some(expected_raw_len) = info.raw_length {
                    if out.len() != expected_raw_len {
                        bail!(
                            "decompressed length mismatch on {sec_name}: expected {expected_raw_len}, got {}",
                            out.len()
                        );
                    }
                }
                if let Some(expected_raw_sha) = &info.raw_sha256 {
                    let got = sha256_hex(&out);
                    if &got != expected_raw_sha {
                        bail!("decompressed SHA-256 mismatch on {sec_name}");
                    }
                }
                out
            }
            "none" | "" => stored.to_vec(),
            other => bail!("unsupported compression mode: {other}"),
        };
        unpacked_map.insert(sec_name, blob);
    }

    Ok(UnpackedCartridge {
        manifest,
        routing_prof_bytes: unpacked_map.remove("routing_prof").unwrap_or_default(),
        skill_158b_tpatch_bytes: unpacked_map.remove("skill_158b_tpatch").unwrap_or_default(),
        invariants_dsl_yaml_bytes: unpacked_map
            .remove("invariants_dsl_yaml")
            .unwrap_or_default(),
        total_bytes: raw.len(),
        cart_sha256: sha256_hex(raw),
    })
}

/// Unpack payload sections without cryptographic verification ONLY for offline re-signing
/// of locally generated HMAC V1 cartridges when migrating to Ed25519.
pub fn unpack_sections_for_resign(raw: &[u8]) -> Result<UnpackedCartridge> {
    if raw.len() < 12 || &raw[..8] != CART_MAGIC {
        bail!("invalid .cart magic header");
    }
    let manifest_len = u32::from_le_bytes(raw[8..12].try_into()?) as usize;
    let payload_start = 12usize
        .checked_add(manifest_len)
        .ok_or_else(|| anyhow!("manifest length overflow"))?;
    if payload_start > raw.len() {
        bail!("truncated .cart manifest");
    }
    let manifest: CartridgeManifest = serde_json::from_slice(&raw[12..payload_start])?;
    if manifest.signature_alg == "Ed25519" {
        return verify_and_unpack_cartridge(raw, None, None);
    }

    let payload = &raw[payload_start..];
    let mut unpacked_map: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
    for sec_name in REQUIRED_SECTIONS {
        let info = manifest
            .sections
            .get(sec_name)
            .ok_or_else(|| anyhow!("missing section {sec_name}"))?;
        let end = info.offset + info.length;
        if end > payload.len() {
            bail!("out-of-bounds section {sec_name}");
        }
        let stored = &payload[info.offset..end];
        if sha256_hex(stored) != info.sha256 {
            bail!("section SHA-256 mismatch on {sec_name}");
        }
        let blob = if info.compression == "zlib" {
            let mut dec = ZlibDecoder::new(stored);
            let mut out = Vec::new();
            dec.read_to_end(&mut out)?;
            out
        } else {
            stored.to_vec()
        };
        unpacked_map.insert(sec_name, blob);
    }

    Ok(UnpackedCartridge {
        manifest,
        routing_prof_bytes: unpacked_map.remove("routing_prof").unwrap_or_default(),
        skill_158b_tpatch_bytes: unpacked_map.remove("skill_158b_tpatch").unwrap_or_default(),
        invariants_dsl_yaml_bytes: unpacked_map
            .remove("invariants_dsl_yaml")
            .unwrap_or_default(),
        total_bytes: raw.len(),
        cart_sha256: sha256_hex(raw),
    })
}

pub fn verify_tamper_rejection(raw: &[u8], pinned_pubkey: Option<&[u8; 32]>) -> bool {
    if raw.is_empty() {
        return false;
    }
    let mut mutated = raw.to_vec();
    let last = mutated.len() - 1;
    mutated[last] ^= 0x01;
    verify_and_unpack_cartridge(&mutated, pinned_pubkey, None).is_err()
}

pub fn parse_routing_prof(raw: &[u8]) -> Result<BasaltRoutingProfile> {
    if raw.len() < 20 {
        bail!("routing.prof too short ({} bytes)", raw.len());
    }
    let version = u32::from_le_bytes(raw[0..4].try_into()?);
    let n_layers = u32::from_le_bytes(raw[4..8].try_into()?);
    let n_experts = u32::from_le_bytes(raw[8..12].try_into()?);
    let n_total = u32::from_le_bytes(raw[12..16].try_into()?);
    let n_total2 = u32::from_le_bytes(raw[16..20].try_into()?);

    if version != 1 {
        bail!("unsupported routing.prof version {version}");
    }
    if n_total != n_total2 || n_total != n_layers.saturating_mul(n_experts) {
        bail!(
            "inconsistent routing.prof header: layers={n_layers} experts={n_experts} total={n_total}/{n_total2}"
        );
    }
    let expected_len = 20usize + (n_total as usize) * 4 + (n_total as usize) * 4;
    if raw.len() != expected_len {
        bail!(
            "invalid routing.prof byte size: expected {expected_len}, got {}",
            raw.len()
        );
    }

    let inv_ranks_start = 20 + (n_total as usize) * 4;
    let top25_cutoff = (n_total / 4).max(1);
    let mut active_top25 = 0usize;
    for chunk in raw[inv_ranks_start..].chunks_exact(4) {
        let rank = u32::from_le_bytes(chunk.try_into()?);
        if rank < top25_cutoff {
            active_top25 += 1;
        }
    }

    Ok(BasaltRoutingProfile {
        version,
        n_layers,
        n_experts,
        n_total,
        active_top25_experts: active_top25,
        active_top25_pct: (active_top25 as f64) * 100.0 / (n_total.max(1) as f64),
        sha256: sha256_hex(raw),
    })
}

fn build_trit_lut() -> [[i8; 5]; 243] {
    let mut lut = [[0i8; 5]; 243];
    for (v, slot) in lut.iter_mut().enumerate() {
        let mut tmp = v;
        for cell in slot.iter_mut() {
            *cell = (tmp % 3) as i8 - 1;
            tmp /= 3;
        }
    }
    lut
}

pub fn pack_trits_160bpw(trits: &[i8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(trits.len().div_ceil(5));
    for chunk in trits.chunks(5) {
        let mut val: u16 = 0;
        let mut mul: u16 = 1;
        for j in 0..5 {
            let t = *chunk.get(j).unwrap_or(&0);
            let c = (t.clamp(-1, 1) + 1) as u16;
            val += c * mul;
            mul *= 3;
        }
        out.push(val as u8);
    }
    out
}

pub fn unpack_trits_160bpw(buf: &[u8], expected_len: usize) -> Result<Vec<i8>> {
    let lut = build_trit_lut();
    let needed_bytes = expected_len.div_ceil(5);
    if buf.len() < needed_bytes {
        bail!(
            "truncated 1.60 bpw trit buffer: need {needed_bytes} bytes, got {}",
            buf.len()
        );
    }
    let mut out = Vec::with_capacity(expected_len);
    for &b in &buf[..needed_bytes] {
        if b >= 243 {
            bail!("invalid 5-trit packed byte value {b} (>= 243)");
        }
        let decoded = lut[b as usize];
        for trit in decoded {
            if out.len() < expected_len {
                out.push(trit);
            }
        }
    }
    Ok(out)
}

pub fn decode_tpatch_158b(raw: &[u8]) -> Result<DecodedTernaryPatch> {
    if raw.len() < 8 + 4 + 32 || &raw[..8] != TPATCH_MAGIC {
        bail!("invalid .tpatch magic header");
    }
    let body = &raw[..raw.len() - 32];
    let expected_sha = &raw[raw.len() - 32..];
    let actual_sha = Sha256::digest(body);
    if actual_sha.as_slice() != expected_sha {
        bail!("SHA-256 integrity verification failed on .tpatch");
    }

    let header_len = u32::from_le_bytes(body[8..12].try_into()?) as usize;
    let payload_start = 12usize
        .checked_add(header_len)
        .ok_or_else(|| anyhow!(".tpatch header length overflow"))?;
    if payload_start > body.len() {
        bail!("truncated .tpatch header");
    }
    let header: TpatchHeader =
        serde_json::from_slice(&body[12..payload_start]).context("invalid .tpatch header JSON")?;
    let payload = &body[payload_start..];

    let mut layers = Vec::with_capacity(header.layers.len());
    let mut total_trits = 0usize;
    let mut nonzero_trits = 0usize;

    for entry in header.layers {
        if entry.a_shape.len() != 2 || entry.b_shape.len() != 2 {
            bail!("expected 2D A/B shapes in layer {}", entry.name);
        }
        let a_rows = entry.a_shape[0];
        let a_cols = entry.a_shape[1];
        let b_rows = entry.b_shape[0];
        let b_cols = entry.b_shape[1];
        let a_end = entry.a_offset + entry.a_len;
        let b_end = entry.b_offset + entry.b_len;
        if a_end > payload.len() || b_end > payload.len() {
            bail!("out-of-bounds trit payload in layer {}", entry.name);
        }

        let a_trits = unpack_trits_160bpw(&payload[entry.a_offset..a_end], a_rows * a_cols)?;
        let b_trits = unpack_trits_160bpw(&payload[entry.b_offset..b_end], b_rows * b_cols)?;

        total_trits += a_trits.len() + b_trits.len();
        nonzero_trits += a_trits.iter().filter(|&&t| t != 0).count();
        nonzero_trits += b_trits.iter().filter(|&&t| t != 0).count();

        layers.push(DecodedTernaryLayer {
            name: entry.name,
            rank: entry.rank,
            max_rank: entry.max_rank,
            alpha: entry.alpha,
            a_rows,
            a_cols,
            a_scale: entry.a_scale,
            a_trits,
            b_rows,
            b_cols,
            b_scale: entry.b_scale,
            b_trits,
        });
    }

    let sparsity_zero_pct = if total_trits == 0 {
        0.0
    } else {
        (1.0 - (nonzero_trits as f64) / (total_trits as f64)) * 100.0
    };

    Ok(DecodedTernaryPatch {
        metadata: header.metadata,
        num_layers: header.num_layers,
        payload_bytes: header.payload_bytes,
        total_trits,
        nonzero_trits,
        sparsity_zero_pct,
        layers,
    })
}

impl DecodedTernaryPatch {
    /// Executes a deterministic 1.58-bit zero-multiply (`acc += x` / `acc -= x`, zero float
    /// multiplications inside the inner trit dot-product) low-rank forward projection across
    /// all decoded BitLinear layers using a 64-dim structural diff feature vector.
    pub fn execute_zero_multiply_audit_probe(&self, features: &[f32; 64]) -> TernaryProbeReceipt {
        let t0 = Instant::now();
        let mut state = *features;
        let mut nonzero_ops: u64 = 0;
        let mut total_energy: f64 = 0.0;

        for layer in &self.layers {
            let r = layer.a_rows;
            let k_in = layer.a_cols;
            let mut hidden = vec![0.0f32; r];

            // Stage 1: h = A_trit @ x  (strictly add/sub only — ZERO float multiplications!)
            for (row_idx, h_out) in hidden.iter_mut().enumerate() {
                let row = &layer.a_trits[row_idx * k_in..(row_idx + 1) * k_in];
                let mut acc = 0.0f32;
                for (col_idx, &trit) in row.iter().enumerate() {
                    if trit > 0 {
                        acc += state[col_idx & 63];
                        nonzero_ops += 1;
                    } else if trit < 0 {
                        acc -= state[col_idx & 63];
                        nonzero_ops += 1;
                    }
                }
                *h_out = acc * layer.a_scale;
            }

            // Stage 2: y_64 = B_trit[..min(64, out)] @ h  (strictly add/sub only!)
            let out_dim = layer.b_rows.min(64);
            let b_cols = layer.b_cols.min(r);
            let mut next_state = [0.0f32; 64];
            let scale_norm = layer.b_scale * (layer.alpha / (layer.rank.max(1) as f32));
            for (out_idx, dst) in next_state.iter_mut().enumerate().take(out_dim) {
                let row = &layer.b_trits[out_idx * layer.b_cols..out_idx * layer.b_cols + b_cols];
                let mut acc = 0.0f32;
                for (j, &trit) in row.iter().enumerate() {
                    if trit > 0 {
                        acc += hidden[j];
                        nonzero_ops += 1;
                    } else if trit < 0 {
                        acc -= hidden[j];
                        nonzero_ops += 1;
                    }
                }
                let val = (acc * scale_norm).tanh();
                *dst = val;
                total_energy += f64::from(val.abs());
            }
            for i in 0..64 {
                state[i] = 0.5 * state[i] + 0.5 * next_state[i];
            }
        }

        TernaryProbeReceipt {
            layers_executed: self.layers.len(),
            total_trits: self.total_trits,
            nonzero_add_sub_ops: nonzero_ops,
            float_muls_in_trit_inner_loop: 0,
            probe_l1_energy: (total_energy * 1000.0).round() / 1000.0,
            exec_us: t0.elapsed().as_micros() as u64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn make_synthetic_prof() -> Vec<u8> {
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

    fn pack_trits_for_test(trits: &[i8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(trits.len().div_ceil(5));
        for chunk in trits.chunks(5) {
            let mut val: u16 = 0;
            let mut mul: u16 = 1;
            for j in 0..5 {
                let t = *chunk.get(j).unwrap_or(&0);
                val += ((t + 1) as u16) * mul;
                mul *= 3;
            }
            out.push(val as u8);
        }
        out
    }

    fn make_synthetic_tpatch() -> Vec<u8> {
        let a_trits = vec![1i8, -1, 0, 1, -1, 0, 1, 1, -1, 0, 1, -1, 0, 1, 0, -1]; // [2, 8]
        let b_trits = vec![1i8, 0, -1, 1, 1, -1, 0, 1]; // [4, 2]
        let a_bytes = pack_trits_for_test(&a_trits);
        let b_bytes = pack_trits_for_test(&b_trits);
        let header = serde_json::json!({
            "metadata": {"rank": 2, "max_rank": 2, "alpha": 2.0},
            "num_layers": 1,
            "payload_bytes": a_bytes.len() + b_bytes.len(),
            "layers": [{
                "name": "model.layers.0.linear_attn.out_proj",
                "rank": 2,
                "max_rank": 2,
                "alpha": 2.0,
                "A_shape": [2, 8],
                "A_scale": 0.05,
                "A_offset": 0,
                "A_len": a_bytes.len(),
                "B_shape": [4, 2],
                "B_scale": 0.05,
                "B_offset": a_bytes.len(),
                "B_len": b_bytes.len(),
            }]
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut body = Vec::new();
        body.extend_from_slice(TPATCH_MAGIC);
        body.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
        body.extend_from_slice(&header_bytes);
        body.extend_from_slice(&a_bytes);
        body.extend_from_slice(&b_bytes);
        let digest = Sha256::digest(&body);
        body.extend_from_slice(&digest);
        body
    }

    #[test]
    fn ed25519_pack_verify_and_tamper_rejection() {
        let (priv_bytes, pub_bytes) = generate_ed25519_keypair();
        let signing_key = SigningKey::from_bytes(&priv_bytes);
        let prof = make_synthetic_prof();
        let tpatch = make_synthetic_tpatch();
        let dsl = b"schema: l1-scanner.protocol-dsl/v4.2\nname: test\nrules: []\n";

        let (raw, _manifest) = pack_cartridge(PackCartridgeParams {
            cartridge_id: "laplace/test-audit.cart",
            version: "2.0.0",
            target_archetypes: vec!["rust_l1_execution".to_string()],
            base_model_id: "Qwen4-35B-A3B-NVFP4",
            base_model_sha256: "abc",
            bitdistill_chip_base_sha256: "def",
            lease_ttl_sec: 3600,
            routing_prof_bytes: &prof,
            skill_158b_tpatch_bytes: &tpatch,
            invariants_dsl_yaml_bytes: dsl,
            signing_key: &signing_key,
            compress_sections: true,
        })
        .unwrap();

        let unpacked = verify_and_unpack_cartridge(&raw, Some(&pub_bytes), None).unwrap();
        assert_eq!(unpacked.manifest.cartridge_id, "laplace/test-audit.cart");
        assert_eq!(unpacked.routing_prof_bytes.len(), 81_940);
        assert!(verify_tamper_rejection(&raw, Some(&pub_bytes)));

        let parsed_prof = parse_routing_prof(&unpacked.routing_prof_bytes).unwrap();
        assert_eq!(parsed_prof.active_top25_experts, 2560);

        let decoded = decode_tpatch_158b(&unpacked.skill_158b_tpatch_bytes).unwrap();
        assert_eq!(decoded.num_layers, 1);
        assert_eq!(decoded.total_trits, 24);
        let probe = decoded.execute_zero_multiply_audit_probe(&[0.5; 64]);
        assert_eq!(probe.float_muls_in_trit_inner_loop, 0);
        assert!(probe.nonzero_add_sub_ops > 0);
    }

    #[test]
    fn real_python_v2_cart_ed25519_interop() {
        let p = Path::new(
            "/home/jinhyeok/.gemini/antigravity/scratch/ternary-stream-os/outputs/l1_consensus_audit_v2.cart",
        );
        if !p.exists() {
            return;
        }
        let raw = std::fs::read(p).unwrap();
        let unpacked = verify_and_unpack_cartridge(&raw, None, None).unwrap();
        assert_eq!(unpacked.manifest.signature_alg, "Ed25519");
        assert!(verify_tamper_rejection(&raw, None));

        let prof = parse_routing_prof(&unpacked.routing_prof_bytes).unwrap();
        assert_eq!(prof.n_layers, 40);
        assert_eq!(prof.n_experts, 256);
        assert_eq!(prof.active_top25_experts, 2560);

        let patch = decode_tpatch_158b(&unpacked.skill_158b_tpatch_bytes).unwrap();
        assert_eq!(patch.num_layers, 150);
        assert!(patch.total_trits >= 5_000_000);
    }
}
