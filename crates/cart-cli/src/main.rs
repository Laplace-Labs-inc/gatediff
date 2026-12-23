use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use cart_core::amnesia::{AmnesiaReceipt, CryptographicAmnesiaGuard};
use cart_core::analyzer::{
    analyze_diff, infer_local_archetype, parse_unified_diff, AnalysisSummary,
};
use cart_core::egress::{assert_zero_source_egress, CartridgeLeaseRequest};
use cart_core::format::{
    decode_tpatch_158b, generate_ed25519_keypair, pack_cartridge, parse_routing_prof,
    unpack_sections_for_resign, verify_and_unpack_cartridge, verify_tamper_rejection,
    BasaltRoutingProfile, PackCartridgeParams, TernaryProbeReceipt,
};
use clap::{Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};

const DEFAULT_REGISTRY_URL: &str = "https://gatediff.laplace-labs.com";
const CLIENT_VERSION: &str = "cart-cli/0.2.0";

#[derive(Parser)]
#[command(
    name = "cart",
    version = "0.2.0",
    about = "Zero-Egress Open-Source Thin Runtime CLI for Laplace Registry signed .cart verification"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// List signed .cart domain cartridges available from the Pingora streaming gateway
    Catalog {
        #[arg(long, env = "CART_REGISTRY_URL", default_value = DEFAULT_REGISTRY_URL)]
        registry_url: String,
        #[arg(long, value_enum, default_value = "text")]
        format: OutputFormat,
    },
    /// Stream or read a .cart bundle, verify Ed25519 + SHA-256 + tamper rejection, inspect sections, and wipe RAM
    Inspect {
        #[arg(long, default_value = "laplace/op-stack-diff-audit.cart")]
        pack: String,
        #[arg(long)]
        cart_file: Option<PathBuf>,
        #[arg(long, env = "CART_REGISTRY_URL", default_value = DEFAULT_REGISTRY_URL)]
        registry_url: String,
        #[arg(long)]
        pubkey_hex: Option<String>,
        #[arg(long, value_enum, default_value = "text")]
        format: OutputFormat,
    },
    /// Verify a local Git diff (0 bytes of source code egress) using a signed .cart bundle
    Verify {
        #[arg(long, default_value = "laplace/op-stack-diff-audit.cart")]
        pack: String,
        #[arg(long)]
        cart_file: Option<PathBuf>,
        #[arg(long, env = "CART_REGISTRY_URL", default_value = DEFAULT_REGISTRY_URL)]
        registry_url: String,
        /// Read unified diff from stdin
        #[arg(long)]
        stdin: bool,
        /// Run `git diff <range>` locally (e.g. origin/main...HEAD)
        #[arg(long)]
        diff: Option<String>,
        /// Read unified diff from a local file
        #[arg(long)]
        file: Option<PathBuf>,
        /// Built-in reproducible protocol diff preset
        #[arg(long, value_enum)]
        preset: Option<DiffPreset>,
        /// Optional repository hint for local archetype profiling (never sent as source code)
        #[arg(long)]
        repo: Option<String>,
        /// Optional path to export the verified 81,940 B Basalt routing.prof for local 12GB GPU mounting
        #[arg(long)]
        export_prof: Option<PathBuf>,
        /// Optional local loopback Basalt 12GB GPU Stage-2 URL (must be 127.0.0.1/localhost unless --allow-lan-basalt)
        #[arg(long)]
        basalt_url: Option<String>,
        #[arg(long, default_value_t = false)]
        allow_lan_basalt: bool,
        /// Optional pinned Ed25519 public key hex (defaults to registry /v1/cartridges/public-key)
        #[arg(long)]
        pubkey_hex: Option<String>,
        #[arg(long, value_enum, default_value = "text")]
        format: OutputFormat,
        /// Exit with code 2 when verdict is BLOCK_MERGE
        #[arg(long, default_value_t = false)]
        exit_on_blocker: bool,
    },
    /// Generate a new RFC 8032 Ed25519 signing keypair (writes 0600 seed file, prints ONLY public key)
    Keygen {
        #[arg(long)]
        out_priv: PathBuf,
    },
    /// Repack a base .cart into the 5 canonical Ed25519-signed Laplace Registry packs
    SignRepack {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        privkey_file: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
    },
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum OutputFormat {
    Text,
    Markdown,
    Json,
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum DiffPreset {
    OpRethPrune,
    BridgeNonce,
    CosmosRollback,
    CleanSafe,
}

#[derive(Debug, Deserialize, Serialize)]
struct PublicKeyResponse {
    signature_alg: String,
    public_key_hex: String,
    #[serde(default)]
    schema: String,
}

#[derive(Debug, Deserialize, Serialize)]
struct CatalogResponse {
    gateway: String,
    engine: String,
    public_key_hex: String,
    packs: Vec<CatalogPack>,
}

#[derive(Debug, Deserialize, Serialize)]
struct CatalogPack {
    cartridge_id: String,
    version: String,
    total_bytes: usize,
    sha256: String,
    signature_alg: String,
    base_model_id: String,
    target_archetypes: Vec<String>,
}

#[derive(Debug, Serialize)]
struct VerifyReceipt {
    cartridge_id: String,
    cartridge_version: String,
    cartridge_sha256: String,
    signature_alg: String,
    ed25519_verified: bool,
    tamper_1bit_rejected: bool,
    outbound_metadata_bytes: usize,
    source_code_egress_bytes: usize,
    streamed_cart_bytes: usize,
    stream_ms: f64,
    routing_prof: BasaltRoutingProfile,
    ternary_probe: TernaryProbeReceipt,
    analysis: AnalysisSummary,
    basalt_stage2_status: String,
    amnesia: AmnesiaReceipt,
}

fn preset_diff(preset: DiffPreset) -> &'static str {
    match preset {
        DiffPreset::OpRethPrune => {
            r#"diff --git a/crates/state/src/prune.rs b/crates/state/src/prune.rs
--- a/crates/state/src/prune.rs
+++ b/crates/state/src/prune.rs
@@ -40,4 +40,8 @@ impl StateOverlay {
     pub fn prune_below(&mut self, height: u64) {
+        let _prev = self.cached_derived_root;
+        self.block_states.retain(|h, _| *h >= height);
     }
 }"#
        }
        DiffPreset::BridgeNonce => {
            r#"diff --git a/crates/bridge/src/vault.rs b/crates/bridge/src/vault.rs
--- a/crates/bridge/src/vault.rs
+++ b/crates/bridge/src/vault.rs
@@ -12,4 +12,11 @@ impl BridgeVault {
     pub fn claim(&mut self, msg: BridgeMsg) -> Result<(), Err> {
+        if self.relayer_allowlist.contains(&msg.sender) {
+            return self.unlock_tokens(msg.recipient, msg.amount);
+        }
+        self.verify_quorum(&msg)?;
+        self.claimed_nonces.insert(msg.nonce);
+        self.unlock_tokens(msg.recipient, msg.amount)
     }
 }"#
        }
        DiffPreset::CosmosRollback => {
            r#"diff --git a/x/settlement/keeper/settle.go b/x/settlement/keeper/settle.go
--- a/x/settlement/keeper/settle.go
+++ b/x/settlement/keeper/settle.go
@@ -20,3 +20,10 @@ func (k *Keeper) Settle(ctx Context, from, to Addr, amount uint64, bps uint64) error {
+    fee := (amount / 10000) * bps
+    k.SetPoolBalance(ctx, from, amount-fee)
+    if err := k.router.DispatchIBC(ctx, to, amount-fee); err != nil {
+        return err
+    }
+    return nil
 }"#
        }
        DiffPreset::CleanSafe => {
            r#"diff --git a/crates/state/src/prune.rs b/crates/state/src/prune.rs
--- a/crates/state/src/prune.rs
+++ b/crates/state/src/prune.rs
@@ -40,4 +40,9 @@ impl StateOverlay {
     pub fn prune_below(&mut self, height: u64) {
+        self.block_states.retain(|h, _| *h >= height);
+        self.cached_derived_root = None;
     }
 }"#
        }
    }
}

fn parse_pubkey_hex(hex_str: &str) -> Result<[u8; 32]> {
    let raw = hex::decode(hex_str.trim()).context("invalid pubkey hex")?;
    raw.as_slice()
        .try_into()
        .map_err(|_| anyhow!("Ed25519 public key must be exactly 32 bytes (64 hex chars)"))
}

fn fetch_registry_pubkey(registry_url: &str) -> Result<[u8; 32]> {
    let url = format!(
        "{}/v1/cartridges/public-key",
        registry_url.trim_end_matches('/')
    );
    let resp: PublicKeyResponse = ureq::get(&url)
        .call()
        .with_context(|| format!("failed to fetch registry public key from {url}"))?
        .into_json()
        .context("failed to parse public-key JSON")?;
    parse_pubkey_hex(&resp.public_key_hex)
}

fn stream_cartridge(
    registry_url: &str,
    pack: &str,
    archetype: &str,
) -> Result<(Vec<u8>, usize, f64)> {
    let req = CartridgeLeaseRequest {
        cartridge_id: pack.to_string(),
        archetype: archetype.to_string(),
        hw_tier: "pro_full_r16".to_string(),
        client_version: CLIENT_VERSION.to_string(),
    };
    let req_bytes = serde_json::to_vec(&req)?;
    // Local outbound Zero-Egress firewall check BEFORE opening any network socket.
    assert_zero_source_egress(&req_bytes)?;

    let url = format!(
        "{}/v1/cartridges/stream",
        registry_url.trim_end_matches('/')
    );
    let t0 = Instant::now();
    let resp = ureq::post(&url)
        .set("Content-Type", "application/json")
        .send_bytes(&req_bytes)
        .map_err(|e| anyhow!("failed to stream cartridge from {url}: {e}"))?;

    let mut raw = Vec::new();
    resp.into_reader()
        .take(32 * 1024 * 1024)
        .read_to_end(&mut raw)
        .context("failed to read streamed .cart body")?;
    let elapsed_ms = (t0.elapsed().as_micros() as f64) / 1000.0;
    Ok((raw, req_bytes.len(), elapsed_ms))
}

fn check_local_basalt(url: &str, allow_lan: bool) -> Result<String> {
    let lower = url.trim().to_lowercase();
    let is_loopback = lower.starts_with("http://127.0.0.1")
        || lower.starts_with("http://localhost")
        || lower.starts_with("http://[::1]");
    if !is_loopback && !allow_lan {
        bail!(
            "zero_egress_violation: refusing non-loopback --basalt-url `{url}` without --allow-lan-basalt"
        );
    }
    let health_url = format!("{}/health", url.trim_end_matches('/'));
    match ureq::get(&health_url).call() {
        Ok(r) if r.status() == 200 => Ok(format!("connected_local ({health_url})")),
        Ok(r) => Ok(format!("unreachable_status_{}", r.status())),
        Err(e) => Ok(format!("offline ({e})")),
    }
}

fn read_diff_input(
    stdin: bool,
    diff: Option<&str>,
    file: Option<&Path>,
    preset: Option<DiffPreset>,
) -> Result<String> {
    if let Some(p) = preset {
        return Ok(preset_diff(p).to_string());
    }
    if stdin {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        return Ok(buf);
    }
    if let Some(f) = file {
        return fs::read_to_string(f)
            .with_context(|| format!("failed to read diff file {}", f.display()));
    }
    let range = diff.unwrap_or("HEAD");
    let out = Command::new("git").args(["diff", range]).output().context(
        "failed to execute `git diff` (use --preset, --stdin, or --file outside a git repo)",
    )?;
    if !out.status.success() {
        bail!(
            "`git diff {range}` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

fn run_catalog(registry_url: &str, format: OutputFormat) -> Result<()> {
    let url = format!(
        "{}/v1/cartridges/catalog",
        registry_url.trim_end_matches('/')
    );
    let catalog: CatalogResponse = ureq::get(&url)
        .call()
        .with_context(|| format!("failed to fetch catalog from {url}"))?
        .into_json()
        .context("failed to decode catalog JSON")?;

    if format == OutputFormat::Json {
        println!("{}", serde_json::to_string_pretty(&catalog)?);
        return Ok(());
    }

    println!("Laplace Registry .cart Catalog ({url})");
    println!("Gateway : {} ({})", catalog.gateway, catalog.engine);
    println!("Ed25519 : {}", catalog.public_key_hex);
    println!("{}", "-".repeat(92));
    println!(
        "{:<36} {:<8} {:>10}  {:<16}  ARCHETYPES",
        "CARTRIDGE_ID", "VER", "BYTES", "SHA256"
    );
    for p in &catalog.packs {
        println!(
            "{:<36} {:<8} {:>10}  {:<16}  {}",
            p.cartridge_id,
            p.version,
            p.total_bytes,
            &p.sha256[..p.sha256.len().min(16)],
            p.target_archetypes.join(",")
        );
    }
    Ok(())
}

fn run_inspect(
    pack: &str,
    cart_file: Option<&Path>,
    registry_url: &str,
    pubkey_hex: Option<&str>,
    format: OutputFormat,
) -> Result<()> {
    let (raw, outbound_bytes, stream_ms, pinned_pub) = if let Some(path) = cart_file {
        let raw = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
        let pub_opt = match pubkey_hex {
            Some(h) => Some(parse_pubkey_hex(h)?),
            None => None,
        };
        (raw, 0usize, 0.0f64, pub_opt)
    } else {
        let pinned = match pubkey_hex {
            Some(h) => parse_pubkey_hex(h)?,
            None => fetch_registry_pubkey(registry_url)?,
        };
        let (raw, ob, ms) = stream_cartridge(registry_url, pack, "L1_CONSENSUS_CLIENT")?;
        (raw, ob, ms, Some(pinned))
    };

    let tamper_rejected = verify_tamper_rejection(&raw, pinned_pub.as_ref());
    let mut unpacked = verify_and_unpack_cartridge(&raw, pinned_pub.as_ref(), None)?;
    let prof = parse_routing_prof(&unpacked.routing_prof_bytes)?;
    let mut patch = decode_tpatch_158b(&unpacked.skill_158b_tpatch_bytes)?;
    let dsl = cart_core::analyzer::parse_protocol_dsl(&unpacked.invariants_dsl_yaml_bytes)?;
    let probe = patch.execute_zero_multiply_audit_probe(&[0.25; 64]);
    let base_anchor = unpacked.manifest.base_model_sha256.clone();
    let amnesia =
        CryptographicAmnesiaGuard::wipe(&mut unpacked, &mut patch, base_anchor.as_bytes());

    let summary = serde_json::json!({
        "cartridge_id": unpacked.manifest.cartridge_id,
        "version": unpacked.manifest.version,
        "signature_alg": unpacked.manifest.signature_alg,
        "public_key_hex": unpacked.manifest.public_key_hex,
        "cart_sha256": unpacked.cart_sha256,
        "total_bytes": unpacked.total_bytes,
        "outbound_metadata_bytes": outbound_bytes,
        "source_code_egress_bytes": 0,
        "stream_ms": (stream_ms * 100.0).round() / 100.0,
        "tamper_1bit_rejected": tamper_rejected,
        "routing_prof": prof,
        "tpatch_layers": patch.num_layers,
        "tpatch_total_trits": patch.total_trits,
        "tpatch_sparsity_zero_pct": (patch.sparsity_zero_pct * 100.0).round() / 100.0,
        "dsl_schema": dsl.schema,
        "dsl_rules": dsl.rules.len(),
        "ternary_probe": probe,
        "amnesia": amnesia,
    });

    if format == OutputFormat::Json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "Cartridge Inspect: {} (v{})",
            unpacked.manifest.cartridge_id, unpacked.manifest.version
        );
        println!(
            "  Signature    : {} VERIFIED (1-bit tamper rejected: {})",
            unpacked.manifest.signature_alg, tamper_rejected
        );
        println!("  Public Key   : {}", unpacked.manifest.public_key_hex);
        println!("  Cart SHA-256 : {}", unpacked.cart_sha256);
        println!(
            "  Wire Size    : {} B (outbound metadata: {} B, source egress: 0 B, stream: {:.1} ms)",
            unpacked.total_bytes, outbound_bytes, stream_ms
        );
        println!(
            "  Routing Prof : {}x{} MoE, {} active top-25% experts ({:.1}%)",
            prof.n_layers, prof.n_experts, prof.active_top25_experts, prof.active_top25_pct
        );
        println!("  1.58b TPatch : {} layers, {} trits ({:.2}% zero), {} add/sub ops, 0 float muls ({} us)", patch.num_layers, patch.total_trits, patch.sparsity_zero_pct, probe.nonzero_add_sub_ops, probe.exec_us);
        println!(
            "  Protocol DSL : {} ({} rules)",
            dsl.schema,
            dsl.rules.len()
        );
        println!("  Amnesia Wipe : {} trits + {} B zeroized in {:.3} ms (residual_trit_sum={}, base_intact={})", amnesia.zeroed_trits, amnesia.zeroed_bytes, amnesia.wipe_ms, amnesia.residual_trit_sum, amnesia.base_sha256_intact);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_verify(
    pack: &str,
    cart_file: Option<&Path>,
    registry_url: &str,
    stdin: bool,
    diff: Option<&str>,
    file: Option<&Path>,
    preset: Option<DiffPreset>,
    repo: Option<&str>,
    export_prof: Option<&Path>,
    basalt_url: Option<&str>,
    allow_lan_basalt: bool,
    pubkey_hex: Option<&str>,
    format: OutputFormat,
    exit_on_blocker: bool,
) -> Result<ExitCode> {
    let diff_text = read_diff_input(stdin, diff, file, preset)?;
    let local_hunks = parse_unified_diff(&diff_text);
    let archetype = infer_local_archetype(&local_hunks, repo);

    let (raw, outbound_bytes, stream_ms, pinned_pub) = if let Some(path) = cart_file {
        let raw = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
        let pub_opt = match pubkey_hex {
            Some(h) => Some(parse_pubkey_hex(h)?),
            None => None,
        };
        (raw, 0usize, 0.0f64, pub_opt)
    } else {
        let pinned = match pubkey_hex {
            Some(h) => parse_pubkey_hex(h)?,
            None => fetch_registry_pubkey(registry_url)?,
        };
        let (raw, ob, ms) = stream_cartridge(registry_url, pack, &archetype)?;
        (raw, ob, ms, Some(pinned))
    };

    let tamper_rejected = verify_tamper_rejection(&raw, pinned_pub.as_ref());
    let mut unpacked = verify_and_unpack_cartridge(&raw, pinned_pub.as_ref(), None)?;
    if let Some(prof_path) = export_prof {
        fs::write(prof_path, &unpacked.routing_prof_bytes)
            .with_context(|| format!("failed to export routing.prof to {}", prof_path.display()))?;
    }

    let prof = parse_routing_prof(&unpacked.routing_prof_bytes)?;
    let mut patch = decode_tpatch_158b(&unpacked.skill_158b_tpatch_bytes)?;
    let (analysis, feat) = analyze_diff(&diff_text, &unpacked.invariants_dsl_yaml_bytes, repo)?;
    let probe = patch.execute_zero_multiply_audit_probe(&feat);

    let basalt_stage2_status = match basalt_url {
        Some(url) => check_local_basalt(url, allow_lan_basalt)?,
        None => "not_configured (deterministic DSL + 1.58-bit zero-mul probe active)".to_string(),
    };

    let base_anchor = unpacked.manifest.base_model_sha256.clone();
    let amnesia =
        CryptographicAmnesiaGuard::wipe(&mut unpacked, &mut patch, base_anchor.as_bytes());
    let is_blocker = analysis.verdict == "BLOCK_MERGE";

    let receipt = VerifyReceipt {
        cartridge_id: unpacked.manifest.cartridge_id.clone(),
        cartridge_version: unpacked.manifest.version.clone(),
        cartridge_sha256: unpacked.cart_sha256.clone(),
        signature_alg: unpacked.manifest.signature_alg.clone(),
        ed25519_verified: true,
        tamper_1bit_rejected: tamper_rejected,
        outbound_metadata_bytes: outbound_bytes,
        source_code_egress_bytes: 0,
        streamed_cart_bytes: unpacked.total_bytes,
        stream_ms: (stream_ms * 100.0).round() / 100.0,
        routing_prof: prof,
        ternary_probe: probe,
        analysis,
        basalt_stage2_status,
        amnesia,
    };

    match format {
        OutputFormat::Json => {
            println!("{}", serde_json::to_string_pretty(&receipt)?);
        }
        OutputFormat::Markdown => {
            println!(
                "## GateDiff `.cart` Zero-Egress Verification: `{}`",
                receipt.analysis.verdict
            );
            println!(
                "- **Cartridge**: `{}` (`v{}`, `Ed25519` verified, `{} B`, stream `{:.1} ms`)",
                receipt.cartridge_id,
                receipt.cartridge_version,
                receipt.streamed_cart_bytes,
                receipt.stream_ms
            );
            println!(
                "- **Zero-Egress**: `{} B` metadata sent, **`0 B` private source code egress**",
                receipt.outbound_metadata_bytes
            );
            println!(
                "- **1.58-bit Kernel & Amnesia**: `{} trits` (`{} add/sub ops`, `0 float muls`) -> `zeroize` wiped in `{:.3} ms` (`residual_trit_sum={}`)",
                receipt.ternary_probe.total_trits,
                receipt.ternary_probe.nonzero_add_sub_ops,
                receipt.amnesia.wipe_ms,
                receipt.amnesia.residual_trit_sum
            );
            if receipt.analysis.findings.is_empty() {
                println!("\nNo merge-blocking protocol or security invariants violated.");
            } else {
                println!(
                    "\n### Merge-Blocking Findings ({}/3 max)",
                    receipt.analysis.findings.len()
                );
                for f in &receipt.analysis.findings {
                    println!(
                        "- **[{}] `{}`** at `{}:{}` — {}\n  - Fix: {}",
                        f.severity, f.rule_id, f.file, f.line, f.title, f.fix
                    );
                }
            }
        }
        OutputFormat::Text => {
            println!("=== GateDiff Zero-Egress .cart Verification ===");
            println!("Verdict       : {}", receipt.analysis.verdict);
            println!(
                "Cartridge     : {} (v{}, {} B, {:.1} ms)",
                receipt.cartridge_id,
                receipt.cartridge_version,
                receipt.streamed_cart_bytes,
                receipt.stream_ms
            );
            println!(
                "Signature     : {} VERIFIED (1-bit tamper rejected: {})",
                receipt.signature_alg, receipt.tamper_1bit_rejected
            );
            println!(
                "Zero-Egress   : {} B metadata sent | 0 B source code egress",
                receipt.outbound_metadata_bytes
            );
            println!(
                "Routing Prof  : {}x{} MoE ({} active top-25% experts)",
                receipt.routing_prof.n_layers,
                receipt.routing_prof.n_experts,
                receipt.routing_prof.active_top25_experts
            );
            println!(
                "1.58b Probe   : {} layers | {} trits | {} add/sub ops | 0 float muls ({} us)",
                receipt.ternary_probe.layers_executed,
                receipt.ternary_probe.total_trits,
                receipt.ternary_probe.nonzero_add_sub_ops,
                receipt.ternary_probe.exec_us
            );
            println!("Amnesia Wipe  : {} trits + {} B zeroized in {:.3} ms (residual_trit_sum={}, base_intact={})", receipt.amnesia.zeroed_trits, receipt.amnesia.zeroed_bytes, receipt.amnesia.wipe_ms, receipt.amnesia.residual_trit_sum, receipt.amnesia.base_sha256_intact);
            if receipt.analysis.findings.is_empty() {
                println!("Findings      : 0 merge-blockers (PASS_SILENT)");
            } else {
                println!(
                    "Findings      : {} merge-blocker(s)",
                    receipt.analysis.findings.len()
                );
                for (i, f) in receipt.analysis.findings.iter().enumerate() {
                    println!(
                        "  [{}] {} [{}] {}:{} — {}",
                        i + 1,
                        f.rule_id,
                        f.severity,
                        f.file,
                        f.line,
                        f.title
                    );
                    println!("      Code: {}", f.snippet);
                    println!("      Fix : {}", f.fix);
                }
            }
        }
    }

    if exit_on_blocker && is_blocker {
        Ok(ExitCode::from(2))
    } else {
        Ok(ExitCode::SUCCESS)
    }
}

fn run_keygen(out_priv: &Path) -> Result<()> {
    let (priv_bytes, pub_bytes) = generate_ed25519_keypair();
    if let Some(parent) = out_priv.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_priv, format!("{}\n", hex::encode(priv_bytes)))
        .with_context(|| format!("failed to write private key to {}", out_priv.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(out_priv, fs::Permissions::from_mode(0o600))?;
    }
    // Print ONLY the public key hex; never print private key bytes.
    println!("{}", hex::encode(pub_bytes));
    Ok(())
}

fn run_sign_repack(input: &Path, privkey_file: &Path, out_dir: &Path) -> Result<()> {
    let priv_hex = fs::read_to_string(privkey_file)
        .with_context(|| format!("failed to read signing key {}", privkey_file.display()))?;
    let priv_raw = hex::decode(priv_hex.trim()).context("invalid Ed25519 private key hex")?;
    let priv_arr: [u8; 32] = priv_raw
        .as_slice()
        .try_into()
        .map_err(|_| anyhow!("Ed25519 private key must be 32 bytes"))?;
    let signing_key = ed25519_dalek::SigningKey::from_bytes(&priv_arr);
    let pub_arr = signing_key.verifying_key().to_bytes();

    let src_raw =
        fs::read(input).with_context(|| format!("failed to read input {}", input.display()))?;
    let src = unpack_sections_for_resign(&src_raw)?;

    let laplace_dir = out_dir.join("laplace");
    fs::create_dir_all(&laplace_dir)?;

    let packs: [(&str, &str, Vec<&str>); 5] = [
        (
            "laplace/l1-consensus-audit.cart",
            "l1-consensus-audit.cart",
            vec![
                "L1_CONSENSUS_CLIENT",
                "ROLLUP_VM_RUNTIME",
                "rust_l1_execution",
                "bridge_escrow",
                "go_cosmos_chain",
            ],
        ),
        (
            "laplace/reth-state-consensus.cart",
            "reth-state-consensus.cart",
            vec![
                "rust_l1_execution",
                "L1_CONSENSUS_CLIENT",
                "ROLLUP_VM_RUNTIME",
            ],
        ),
        (
            "laplace/op-stack-diff-audit.cart",
            "op-stack-diff-audit.cart",
            vec![
                "ROLLUP_VM_RUNTIME",
                "rust_l1_execution",
                "L1_CONSENSUS_CLIENT",
            ],
        ),
        (
            "laplace/cosmos-ibc-rollback.cart",
            "cosmos-ibc-rollback.cart",
            vec!["go_cosmos_chain", "L1_CONSENSUS_CLIENT"],
        ),
        (
            "laplace/rust-l1-bridge-guard.cart",
            "rust-l1-bridge-guard.cart",
            vec!["bridge_escrow", "rust_l1_execution", "L1_CONSENSUS_CLIENT"],
        ),
    ];

    for (cart_id, filename, archetypes) in packs {
        let (packed, manifest) = pack_cartridge(PackCartridgeParams {
            cartridge_id: cart_id,
            version: &src.manifest.version,
            target_archetypes: archetypes.into_iter().map(str::to_string).collect(),
            base_model_id: &src.manifest.base_model_id,
            base_model_sha256: &src.manifest.base_model_sha256,
            bitdistill_chip_base_sha256: &src.manifest.bitdistill_chip_base_sha256,
            lease_ttl_sec: src.manifest.lease_ttl_sec,
            routing_prof_bytes: &src.routing_prof_bytes,
            skill_158b_tpatch_bytes: &src.skill_158b_tpatch_bytes,
            invariants_dsl_yaml_bytes: &src.invariants_dsl_yaml_bytes,
            signing_key: &signing_key,
            compress_sections: true,
        })?;
        // Immediate self-verification + 1-bit tamper rejection test before saving
        let _verified = verify_and_unpack_cartridge(&packed, Some(&pub_arr), None)?;
        if !verify_tamper_rejection(&packed, Some(&pub_arr)) {
            bail!("self-check failed: 1-bit tamper was not rejected for {cart_id}");
        }
        let dest = laplace_dir.join(filename);
        fs::write(&dest, &packed)?;
        println!(
            "Signed {} -> {} ({} B, v{}, Ed25519 pub={}...)",
            cart_id,
            dest.display(),
            packed.len(),
            manifest.version,
            &manifest.public_key_hex[..16]
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Catalog {
            registry_url,
            format,
        } => run_catalog(&registry_url, format).map(|()| ExitCode::SUCCESS),
        Commands::Inspect {
            pack,
            cart_file,
            registry_url,
            pubkey_hex,
            format,
        } => run_inspect(
            &pack,
            cart_file.as_deref(),
            &registry_url,
            pubkey_hex.as_deref(),
            format,
        )
        .map(|()| ExitCode::SUCCESS),
        Commands::Verify {
            pack,
            cart_file,
            registry_url,
            stdin,
            diff,
            file,
            preset,
            repo,
            export_prof,
            basalt_url,
            allow_lan_basalt,
            pubkey_hex,
            format,
            exit_on_blocker,
        } => run_verify(
            &pack,
            cart_file.as_deref(),
            &registry_url,
            stdin,
            diff.as_deref(),
            file.as_deref(),
            preset,
            repo.as_deref(),
            export_prof.as_deref(),
            basalt_url.as_deref(),
            allow_lan_basalt,
            pubkey_hex.as_deref(),
            format,
            exit_on_blocker,
        ),
        Commands::Keygen { out_priv } => run_keygen(&out_priv).map(|()| ExitCode::SUCCESS),
        Commands::SignRepack {
            input,
            privkey_file,
            out_dir,
        } => run_sign_repack(&input, &privkey_file, &out_dir).map(|()| ExitCode::SUCCESS),
    };

    match res {
        Ok(code) => code,
        Err(e) => {
            eprintln!("cart error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
