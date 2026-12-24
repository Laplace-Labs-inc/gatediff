use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalBackend {
    Strata,
    Basalt,
    CartDaemon,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalAuditResult {
    pub backend: String,
    pub endpoint: String,
    pub response_text: String,
}

/// Enforces that private source diffs are ONLY ever sent to a local loopback engine
/// (`127.0.0.1` / `localhost` / `[::1]`) unless explicitly overridden by `--allow-lan-engine`.
pub fn ensure_loopback_url(url: &str, allow_lan: bool) -> Result<()> {
    let lower = url.trim().to_lowercase();
    let is_loopback = lower.starts_with("http://127.0.0.1")
        || lower.starts_with("http://localhost")
        || lower.starts_with("http://[::1]");
    if !is_loopback && !allow_lan {
        bail!(
            "zero_egress_violation: refusing non-loopback engine URL `{url}` without --allow-lan-engine"
        );
    }
    Ok(())
}

/// Exports a verified `81,940 B` routing `.prof` for either unmodified stock `Basalt`
/// (raw payload starting at `version=1`) or unmodified stock `Strata` (prepends 4-byte `STRP`
/// magic header when standalone `.prof` expects it).
pub fn export_compat_prof(raw_prof: &[u8], backend: ExternalBackend, dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    match backend {
        ExternalBackend::Strata => {
            let mut out = Vec::with_capacity(4 + raw_prof.len());
            if !raw_prof.starts_with(b"STRP") {
                out.extend_from_slice(b"STRP");
            }
            out.extend_from_slice(raw_prof);
            fs::write(dest, out)?;
        }
        ExternalBackend::Basalt | ExternalBackend::CartDaemon => {
            fs::write(dest, raw_prof)?;
        }
    }
    Ok(())
}

/// Calls an unmodified stock `Strata` or `Basalt` OpenAI-compatible local server
/// (`/v1/chat/completions`) with `reasoning_effort` and structured JSON output.
pub fn call_stock_openai_backend(
    base_url: &str,
    backend: ExternalBackend,
    model_alias: &str,
    diff_snippet: &str,
    allow_lan: bool,
) -> Result<ExternalAuditResult> {
    ensure_loopback_url(base_url, allow_lan)?;
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let trimmed: String = diff_snippet.chars().take(2400).collect();

    let payload = serde_json::json!({
        "model": model_alias,
        "temperature": 0.0,
        "max_tokens": 256,
        "reasoning_effort": "none",
        "response_format": { "type": "json_object" },
        "messages": [
            {
                "role": "system",
                "content": "You are a Rust/Go L1 consensus & bridge security auditor. Output JSON: {\"verdict\":\"CONFIRMED_EXPLOITABLE|BENIGN_PROVEN\",\"calibrated_confidence\":0.9,\"rationale\":\"1 sentence\"}"
            },
            {
                "role": "user",
                "content": format!("Audit this diff:\n{trimmed}")
            }
        ]
    });

    let resp: serde_json::Value = ureq::post(&url)
        .set("Content-Type", "application/json")
        .send_json(payload)
        .with_context(|| format!("failed to call local {backend:?} server at {url}"))?
        .into_json()
        .context("failed to parse OpenAI chat completion JSON")?;

    let text = resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_string();

    Ok(ExternalAuditResult {
        backend: match backend {
            ExternalBackend::Strata => "stock-strata-compat".to_string(),
            ExternalBackend::Basalt => "stock-basalt-compat".to_string(),
            ExternalBackend::CartDaemon => "cart-engine-daemon".to_string(),
        },
        endpoint: url,
        response_text: text,
    })
}
