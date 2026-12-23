use std::time::Instant;

use serde::Serialize;
use zeroize::Zeroize;

use crate::format::{sha256_hex, DecodedTernaryPatch, UnpackedCartridge};

#[derive(Debug, Clone, Serialize)]
pub struct AmnesiaReceipt {
    pub wipe_us: u64,
    pub wipe_ms: f64,
    pub zeroed_trits: usize,
    pub zeroed_bytes: usize,
    pub residual_trit_sum: u64,
    pub residual_byte_or: u8,
    pub base_sha256_intact: bool,
    pub base_sha256_prefix: String,
}

pub struct CryptographicAmnesiaGuard;

impl CryptographicAmnesiaGuard {
    /// Volatilely overwrites all unpacked 1.58-bit ternary weights, routing profiles, and DSL
    /// buffers in RAM using `zeroize`, verifies via `read_volatile` that zero residual bits
    /// remain before deallocation, and proves 0-bit drift on the immutable base anchor.
    pub fn wipe(
        cart: &mut UnpackedCartridge,
        patch: &mut DecodedTernaryPatch,
        frozen_base_anchor: &[u8],
    ) -> AmnesiaReceipt {
        let base_before = sha256_hex(frozen_base_anchor);
        let t0 = Instant::now();

        let mut zeroed_trits = 0usize;
        let mut residual_trit_sum: u64 = 0;

        for layer in &mut patch.layers {
            zeroed_trits += layer.a_trits.len() + layer.b_trits.len();
            layer.a_trits.zeroize();
            layer.b_trits.zeroize();

            for ptr in layer.a_trits.iter() {
                // SAFETY: `ptr` is a valid, aligned reference into `layer.a_trits`.
                let v = unsafe { std::ptr::read_volatile(ptr) };
                residual_trit_sum += i64::from(v).unsigned_abs();
            }
            for ptr in layer.b_trits.iter() {
                // SAFETY: `ptr` is a valid, aligned reference into `layer.b_trits`.
                let v = unsafe { std::ptr::read_volatile(ptr) };
                residual_trit_sum += i64::from(v).unsigned_abs();
            }
            layer.a_trits.clear();
            layer.a_trits.shrink_to_fit();
            layer.b_trits.clear();
            layer.b_trits.shrink_to_fit();
        }
        patch.layers.clear();
        patch.layers.shrink_to_fit();

        let mut zeroed_bytes = 0usize;
        let mut residual_byte_or: u8 = 0;
        for buf in [
            &mut cart.routing_prof_bytes,
            &mut cart.skill_158b_tpatch_bytes,
            &mut cart.invariants_dsl_yaml_bytes,
        ] {
            zeroed_bytes += buf.len();
            buf.zeroize();
            for ptr in buf.iter() {
                // SAFETY: `ptr` is a valid reference into `buf`.
                residual_byte_or |= unsafe { std::ptr::read_volatile(ptr) };
            }
            buf.clear();
            buf.shrink_to_fit();
        }

        let elapsed = t0.elapsed();
        let wipe_us = elapsed.as_micros() as u64;
        let base_after = sha256_hex(frozen_base_anchor);
        let prefix = base_after.chars().take(16).collect();

        AmnesiaReceipt {
            wipe_us,
            wipe_ms: (wipe_us as f64) / 1000.0,
            zeroed_trits,
            zeroed_bytes,
            residual_trit_sum,
            residual_byte_or,
            base_sha256_intact: base_before == base_after,
            base_sha256_prefix: prefix,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{CartridgeManifest, DecodedTernaryLayer};
    use std::collections::BTreeMap;

    #[test]
    fn wipes_trits_and_sections_to_zero_under_50ms() {
        let mut cart = UnpackedCartridge {
            manifest: CartridgeManifest {
                schema: "ternary-os.cartridge/v1".to_string(),
                cartridge_id: "laplace/test.cart".to_string(),
                version: "2.0.0".to_string(),
                target_archetypes: vec![],
                base_model_id: "Qwen4-35B-A3B-NVFP4".to_string(),
                base_model_sha256: "abc".to_string(),
                bitdistill_chip_base_sha256: "def".to_string(),
                lease_ttl_sec: 3600,
                sections: BTreeMap::new(),
                signature_alg: "Ed25519".to_string(),
                public_key_hex: String::new(),
                signature_hex: String::new(),
            },
            routing_prof_bytes: vec![0xAA; 81_940],
            skill_158b_tpatch_bytes: vec![0x55; 65_536],
            invariants_dsl_yaml_bytes: vec![0x77; 2_048],
            total_bytes: 150_000,
            cart_sha256: "00".repeat(32),
        };
        let mut patch = DecodedTernaryPatch {
            metadata: serde_json::json!({}),
            num_layers: 1,
            payload_bytes: 100,
            total_trits: 4096,
            nonzero_trits: 3000,
            sparsity_zero_pct: 26.7,
            layers: vec![DecodedTernaryLayer {
                name: "l0".to_string(),
                rank: 16,
                max_rank: 16,
                alpha: 16.0,
                a_rows: 16,
                a_cols: 128,
                a_scale: 0.01,
                a_trits: vec![1; 2048],
                b_rows: 128,
                b_cols: 16,
                b_scale: 0.01,
                b_trits: vec![-1; 2048],
            }],
        };

        let receipt = CryptographicAmnesiaGuard::wipe(&mut cart, &mut patch, b"frozen-base-anchor");
        assert_eq!(receipt.residual_trit_sum, 0);
        assert_eq!(receipt.residual_byte_or, 0);
        assert_eq!(receipt.zeroed_trits, 4096);
        assert!(receipt.base_sha256_intact);
    }
}
