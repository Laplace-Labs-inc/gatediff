use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

pub const MAX_LEASE_REQUEST_BYTES: usize = 512;
const MAX_FIELD_LEN: usize = 96;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CartridgeLeaseRequest {
    pub cartridge_id: String,
    #[serde(default = "default_archetype")]
    pub archetype: String,
    #[serde(default = "default_hw_tier")]
    pub hw_tier: String,
    #[serde(default = "default_client_version")]
    pub client_version: String,
}

fn default_archetype() -> String {
    "L1_CONSENSUS_CLIENT".to_string()
}

fn default_hw_tier() -> String {
    "pro_full_r16".to_string()
}

fn default_client_version() -> String {
    "cart-cli/0.2.0".to_string()
}

fn is_allowed_metadata_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '@' | '/' | '-')
}

fn validate_metadata_field(name: &str, value: &str) -> Result<()> {
    if value.is_empty() || value.len() > MAX_FIELD_LEN {
        bail!(
            "zero_egress_violation: field `{name}` length {} out of bounds (1..={MAX_FIELD_LEN})",
            value.len()
        );
    }
    if value.contains("..") {
        bail!("zero_egress_violation: path traversal rejected in `{name}`");
    }
    if !value.chars().all(is_allowed_metadata_char) {
        bail!(
            "zero_egress_violation: field `{name}` contains non-metadata characters (source code egress blocked)"
        );
    }
    Ok(())
}

/// Enforces the Zero-Egress wire contract on both `cart-cli` (outbound) and `cart-pingora-server`
/// (inbound): strictly <= 512 bytes, strict schema (`deny_unknown_fields`), and ASCII metadata
/// tokens only so 0 bytes of source code, diffs, or local filesystem paths can ever cross the wire.
pub fn assert_zero_source_egress(raw_body: &[u8]) -> Result<CartridgeLeaseRequest> {
    if raw_body.is_empty() {
        bail!("zero_egress_violation: empty lease request body");
    }
    if raw_body.len() > MAX_LEASE_REQUEST_BYTES {
        bail!(
            "zero_egress_violation: request size {} bytes exceeds hard {} byte metadata cap",
            raw_body.len(),
            MAX_LEASE_REQUEST_BYTES
        );
    }

    let req: CartridgeLeaseRequest = serde_json::from_slice(raw_body)
        .map_err(|e| anyhow::anyhow!("zero_egress_violation: invalid metadata schema ({e})"))?;

    validate_metadata_field("cartridge_id", &req.cartridge_id)?;
    validate_metadata_field("archetype", &req.archetype)?;
    validate_metadata_field("hw_tier", &req.hw_tier)?;
    validate_metadata_field("client_version", &req.client_version)?;

    Ok(req)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_clean_metadata_request() {
        let req = CartridgeLeaseRequest {
            cartridge_id: "laplace/op-stack-diff-audit.cart".to_string(),
            archetype: "rust_l1_execution".to_string(),
            hw_tier: "pro_full_r16".to_string(),
            client_version: "cart-cli/0.2.0".to_string(),
        };
        let bytes = serde_json::to_vec(&req).unwrap();
        assert!(bytes.len() < 160);
        let parsed = assert_zero_source_egress(&bytes).unwrap();
        assert_eq!(parsed, req);
    }

    #[test]
    fn rejects_source_code_and_unknown_fields() {
        let bad_unknown =
            br#"{"cartridge_id":"laplace/op-stack-diff-audit.cart","code":"fn secret() {}"}"#;
        assert!(assert_zero_source_egress(bad_unknown).is_err());

        let bad_chars = br#"{"cartridge_id":"fn unlock() { return Ok(()); }"}"#;
        assert!(assert_zero_source_egress(bad_chars).is_err());

        let oversized = vec![b'a'; MAX_LEASE_REQUEST_BYTES + 1];
        assert!(assert_zero_source_egress(&oversized).is_err());
    }
}
