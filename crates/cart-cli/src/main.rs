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
    BasaltRoutingProfile, PackCartridgeParams, TernaryProbeReceipt, TPATCH_V3_MAGIC,
};
use cart_engine::bake::bake_hadamard_zero_shot;
use cart_engine::bitnet::{BitNetEngine, DevicePreference, NeuralAuditVerdict};
use cart_engine::compat::{
    call_stock_openai_backend, ensure_loopback_url, export_compat_prof, ExternalBackend,
};
use cart_engine::tbase::{default_nano_tbase_path, init_tier_nano, load_tbase};
use clap::{Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};

const DEFAULT_REGISTRY_URL: &str = "https://gatediff.laplace-labs.com";
const CLIENT_VERSION: &str = "cart-cli/0.1.0";

#[derive(Parser)]
#[command(
    name = "cart",
    version = "0.1.0",
    about = "Zero-Egress Open-Source Pure-Rust 1.58-bit Runtime CLI (cart-engine + Pingora Registry)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Download/convert the open MIT 1.58-bit base model (BitNet b1.58 2B4T -> TBASE01) & run a live zero-mul check
    Init {
        #[arg(long, default_value = "nano")]
        tier: String,
        #[arg(long)]
        hf_dir: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        skip_smoke: bool,
        #[arg(long, env = "CART_DEVICE", default_value = "auto")]
        device: String,
    },
    /// Run a direct local 1.58-bit zero-multiply LLM prompt using the from-scratch Rust cart-engine
    Prompt {
        prompt: String,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        cart_file: Option<PathBuf>,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long, env = "CART_DEVICE", default_value = "auto")]
        device: String,
    },
    /// Bake a custom Ed25519-signed .cart locally (0 B cloud egress): Mode 0 Hadamard (Rust) or Mode 1 12GB BitDistill
    Bake {
        #[arg(long, value_enum, default_value = "hadamard")]
        mode: BakeMode,
        #[arg(long)]
        docs: PathBuf,
        #[arg(long)]
        dsl: Option<PathBuf>,
        #[arg(long, default_value = "laplace/custom-local.cart")]
        id: String,
        #[arg(long, default_value = "0.1.0")]
        version: String,
        #[arg(long)]
        privkey_file: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value_t = 48)]
        max_slots: usize,
    },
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
    /// Verify a local Git diff (0 bytes of source code egress) using a signed .cart + pure-Rust 1.58-bit engine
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
        /// Optional repository hint for local archetype profiling
        #[arg(long)]
        repo: Option<String>,
        /// Execution backend: auto (uses local 1.58-bit TBASE01 if initialized), native, daemon, strata, basalt, dsl-only
        #[arg(long, value_enum, default_value = "auto")]
        backend: VerifyBackend,
        /// Optional path to local TBASE01 base model (defaults to ~/.cache/cart/models/bitnet-b1.58-2b4t.tbase)
        #[arg(long)]
        model: Option<PathBuf>,
        /// Compute device for native cart-engine: auto, cuda, cpu
        #[arg(long, env = "CART_DEVICE", default_value = "auto")]
        device: String,
        /// Optional local loopback engine URL (`cart-engine serve`, stock `Strata`, or stock `Basalt`)
        #[arg(long, alias = "basalt-url")]
        engine_url: Option<String>,
        #[arg(long, default_value = "qwen4")]
        model_alias: String,
        #[arg(long, default_value_t = false, alias = "allow-lan-basalt")]
        allow_lan_engine: bool,
        /// Optional path to export verified routing.prof (auto-prepends STRP header for --backend strata)
        #[arg(long)]
        export_prof: Option<PathBuf>,
        /// Optional pinned Ed25519 public key hex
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
        #[arg(long)]
        set_version: Option<String>,
    },
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum OutputFormat {
    Text,
    Markdown,
    Json,
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum BakeMode {
    Hadamard,
    Bitdistill,
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum VerifyBackend {
    Auto,
    Native,
    Daemon,
    Strata,
    Basalt,
    DslOnly,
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
    ternary_probe: Option<TernaryProbeReceipt>,
    neural_verdict: Option<NeuralAuditVerdict>,
    external_engine_note: String,
    analysis: AnalysisSummary,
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

fn resolve_bake_python() -> String {
    if let Ok(env_py) = std::env::var("CART_PYTHON") {
        if !env_py.trim().is_empty() {
            return env_py;
        }
    }
    for cand in [
        "/home/jinhyeok/qwen4-ternary-forge/.venv/bin/python",
        ".venv/bin/python",
        "python3",
    ] {
        if let Ok(out) = Command::new(cand).args(["-c", "import torch"]).output() {
            if out.status.success() {
                return cand.to_string();
            }
        }
    }
    "python3".to_string()
}

fn run_init(
    tier: &str,
    hf_dir: Option<&Path>,
    out: Option<&Path>,
    skip_smoke: bool,
    device: &str,
) -> Result<()> {
    if tier != "nano" {
        bail!("supported --tier values: `nano` (BitNet b1.58 2B4T MIT, 0 GPU required)");
    }
    let out_path = out
        .map(PathBuf::from)
        .unwrap_or_else(default_nano_tbase_path);
    let t0 = Instant::now();
    let sha = init_tier_nano(hf_dir, &out_path)?;
    let size = fs::metadata(&out_path)?.len();
    println!(
        "Initialized Tier Nano 1.58-bit Base (TBASE01): {}",
        out_path.display()
    );
    println!("  Model   : microsoft/bitnet-b1.58-2B-4T (MIT, 2.08B trits @ 1.60 bpw)");
    println!("  Size    : {} bytes ({:.1} MB)", size, (size as f64) / 1e6);
    println!("  SHA-256 : {sha}");
    println!("  Elapsed : {:.2}s", t0.elapsed().as_secs_f64());

    if !skip_smoke {
        println!("Running live pure-Rust zero-multiply 1.58-bit smoke inference...");
        let loaded = load_tbase(&out_path)?;
        let pref = DevicePreference::from_str_opt(device);
        let engine = BitNetEngine::new_with_device(loaded, 512, pref)?;
        let prompt = "<|begin_of_text|>System: You are a helpful AI.<|eot_id|>User: What is the capital of France? Answer in one word.<|eot_id|>Assistant: ";
        let rec = engine.generate_greedy(prompt, 4)?;
        println!(
            "  Smoke Output : {:?} (first_token={} {:?}, H1={:.3}, {:.1} tok/s, backend={})",
            rec.text.trim(),
            rec.first_token_id,
            rec.first_token_text,
            rec.first_token_entropy_h1,
            rec.decode_tok_per_sec,
            rec.backend
        );
    }
    Ok(())
}

fn run_prompt(
    prompt: &str,
    model: Option<&Path>,
    cart_file: Option<&Path>,
    max_tokens: usize,
    device: &str,
) -> Result<()> {
    let model_path = model
        .map(PathBuf::from)
        .unwrap_or_else(default_nano_tbase_path);
    if !model_path.exists() {
        bail!(
            "1.58-bit base model not found at {}. Run `cart init --tier nano` first.",
            model_path.display()
        );
    }
    let loaded = load_tbase(&model_path)?;
    let pref = DevicePreference::from_str_opt(device);
    let mut engine = BitNetEngine::new_with_device(loaded, 1024, pref)?;
    if let Some(cp) = cart_file {
        let raw = fs::read(cp)?;
        let (id, ver, ms) = engine.mount_cartridge(&raw, None)?;
        eprintln!("[cart] mounted {id} (v{ver}) in {ms:.2} ms");
    }
    let chat = if prompt.starts_with("<|begin_of_text|>") {
        prompt.to_string()
    } else {
        format!("<|begin_of_text|>System: You are a helpful AI.<|eot_id|>User: {prompt}<|eot_id|>Assistant: ")
    };
    let rec = engine.generate_greedy(&chat, max_tokens)?;
    println!("{}", rec.text);
    eprintln!(
        "[cart] {} tok | {:.1} tok/s | prefill {:.1} ms | H1={:.3} ({}) | backend={}",
        rec.generated_tokens,
        rec.decode_tok_per_sec,
        rec.prefill_ms,
        rec.first_token_entropy_h1,
        rec.gear_used,
        rec.backend
    );
    if engine.mounted.is_some() {
        let amn = engine.evict_cartridge();
        eprintln!(
            "[cart] evicted in {:.3} ms (residual_trit_sum={})",
            amn.wipe_ms, amn.residual_trit_sum
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_bake(
    mode: BakeMode,
    docs: &Path,
    dsl: Option<&Path>,
    id: &str,
    version: &str,
    privkey_file: &Path,
    out: &Path,
    model: Option<&Path>,
    max_slots: usize,
) -> Result<()> {
    let dsl_bytes = match dsl {
        Some(p) => fs::read(p).with_context(|| format!("failed to read DSL {}", p.display()))?,
        None => {
            b"schema: l1-scanner.protocol-dsl/v4.2\nname: local-baked-cart\nrules: []\n".to_vec()
        }
    };
    match mode {
        BakeMode::Hadamard => {
            let model_path = model
                .map(PathBuf::from)
                .unwrap_or_else(default_nano_tbase_path);
            if !model_path.exists() {
                bail!(
                    "1.58-bit base model not found at {}. Run `cart init --tier nano` first.",
                    model_path.display()
                );
            }
            let docs_text = fs::read_to_string(docs)
                .with_context(|| format!("failed to read docs {}", docs.display()))?;
            let loaded = load_tbase(&model_path)?;
            let engine = BitNetEngine::new(loaded, 1024);
            let receipt = bake_hadamard_zero_shot(
                &engine,
                &docs_text,
                id,
                version,
                &dsl_bytes,
                None,
                privkey_file,
                out,
                max_slots,
            )?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            Ok(())
        }
        BakeMode::Bitdistill => {
            let work_dir = out.with_extension("bake_work");
            let tpatch_path = work_dir.join("baked.tpatch");
            let py = resolve_bake_python();
            let status = Command::new(&py)
                .args([
                    "scripts/cart_bake_12gb.py",
                    "--docs",
                    &docs.display().to_string(),
                    "--work-dir",
                    &work_dir.display().to_string(),
                    "--out-tpatch",
                    &tpatch_path.display().to_string(),
                ])
                .status()
                .with_context(|| format!("failed to run scripts/cart_bake_12gb.py via {py}"))?;
            if !status.success() {
                bail!("12GB BitDistill studio script failed");
            }
            let tp_bytes = fs::read(&tpatch_path)?;
            let priv_hex = fs::read_to_string(privkey_file)?;
            let priv_arr: [u8; 32] = hex::decode(priv_hex.trim())?
                .as_slice()
                .try_into()
                .map_err(|_| anyhow!("Ed25519 private key must be 32 bytes"))?;
            let signing_key = ed25519_dalek::SigningKey::from_bytes(&priv_arr);

            // Preserve verified V2 25% MoE routing_prof (and DSL if --dsl not provided) when dist/seed_base.cart exists
            let mut prof = Vec::new();
            let mut effective_dsl = dsl_bytes.clone();
            let seed_path = Path::new("dist/seed_base.cart");
            if seed_path.exists() {
                if let Ok(seed_raw) = fs::read(seed_path) {
                    if let Ok(seed_unpacked) = unpack_sections_for_resign(&seed_raw) {
                        prof = seed_unpacked.routing_prof_bytes;
                        if dsl.is_none() && !seed_unpacked.invariants_dsl_yaml_bytes.is_empty() {
                            effective_dsl = seed_unpacked.invariants_dsl_yaml_bytes;
                        }
                    }
                }
            }
            if prof.is_empty() {
                prof = Vec::with_capacity(81_940);
                for v in [1u32, 40, 256, 10240, 10240] {
                    prof.extend_from_slice(&v.to_le_bytes());
                }
                for l in 0..40u16 {
                    for e in 0..256u16 {
                        prof.extend_from_slice(&l.to_le_bytes());
                        prof.extend_from_slice(&e.to_le_bytes());
                    }
                }
                for idx in 0..10240u32 {
                    prof.extend_from_slice(&idx.to_le_bytes());
                }
            }

            let model_path = model
                .map(PathBuf::from)
                .unwrap_or_else(default_nano_tbase_path);
            let base_sha = if model_path.exists() {
                fs::read(&model_path)
                    .ok()
                    .filter(|b| b.len() > 44)
                    .map(|b| hex::encode(&b[b.len() - 32..]))
                    .unwrap_or_else(|| "local-12gb-bitdistill".to_string())
            } else {
                "local-12gb-bitdistill".to_string()
            };

            let (packed, manifest) = pack_cartridge(PackCartridgeParams {
                cartridge_id: id,
                version,
                target_archetypes: vec![
                    "L1_CONSENSUS_CLIENT".to_string(),
                    "ROLLUP_VM_RUNTIME".to_string(),
                    "rust_l1_execution".to_string(),
                    "bridge_escrow".to_string(),
                    "go_cosmos_chain".to_string(),
                ],
                base_model_id: "bitnet-b1.58-2b4t",
                base_model_sha256: &base_sha,
                bitdistill_chip_base_sha256: &base_sha,
                lease_ttl_sec: 3600,
                routing_prof_bytes: &prof,
                skill_158b_tpatch_bytes: &tp_bytes,
                invariants_dsl_yaml_bytes: &effective_dsl,
                signing_key: &signing_key,
                compress_sections: true,
            })?;
            fs::write(out, &packed)?;
            let _ = fs::remove_dir_all(&work_dir);
            println!(
                "Baked 12GB BitDistill .cart -> {} ({} B, v{}, Ed25519 pub={}...)",
                out.display(),
                packed.len(),
                manifest.version,
                &manifest.public_key_hex[..16]
            );
            Ok(())
        }
    }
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
    let is_v3 = unpacked
        .skill_158b_tpatch_bytes
        .starts_with(TPATCH_V3_MAGIC);
    let mut patch = if is_v3 {
        cart_core::format::DecodedTernaryPatch {
            metadata: serde_json::json!({"format": "TPCH03-Walsh-Hadamard-H128"}),
            num_layers: 30,
            payload_bytes: unpacked.skill_158b_tpatch_bytes.len(),
            total_trits: 0,
            nonzero_trits: 0,
            sparsity_zero_pct: 0.0,
            layers: Vec::new(),
        }
    } else {
        decode_tpatch_158b(&unpacked.skill_158b_tpatch_bytes)?
    };
    let dsl = cart_core::analyzer::parse_protocol_dsl(&unpacked.invariants_dsl_yaml_bytes)?;
    let probe = if is_v3 {
        None
    } else {
        Some(patch.execute_zero_multiply_audit_probe(&[0.25; 64]))
    };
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
        "tpatch_format": if is_v3 { "TPCH03" } else { "TPCH01" },
        "tpatch_layers": patch.num_layers,
        "tpatch_total_trits": patch.total_trits,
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
        println!(
            "  1.58b TPatch : {} ({} layers, {} trits)",
            if is_v3 {
                "TPCH03 (H_128 FastWeight)"
            } else {
                "TPCH01 (Matryoshka Delta)"
            },
            patch.num_layers,
            patch.total_trits
        );
        println!(
            "  Protocol DSL : {} ({} rules)",
            dsl.schema,
            dsl.rules.len()
        );
        println!(
            "  Amnesia Wipe : {} trits + {} B zeroized in {:.3} ms (residual_trit_sum={}, base_intact={})",
            amnesia.zeroed_trits,
            amnesia.zeroed_bytes,
            amnesia.wipe_ms,
            amnesia.residual_trit_sum,
            amnesia.base_sha256_intact
        );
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
    backend: VerifyBackend,
    model: Option<&Path>,
    device: &str,
    engine_url: Option<&str>,
    model_alias: &str,
    allow_lan_engine: bool,
    export_prof: Option<&Path>,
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
        let ext_b = match backend {
            VerifyBackend::Strata => ExternalBackend::Strata,
            VerifyBackend::Basalt => ExternalBackend::Basalt,
            _ => ExternalBackend::CartDaemon,
        };
        export_compat_prof(&unpacked.routing_prof_bytes, ext_b, prof_path)?;
    }

    let prof = parse_routing_prof(&unpacked.routing_prof_bytes)?;
    let is_v3 = unpacked
        .skill_158b_tpatch_bytes
        .starts_with(TPATCH_V3_MAGIC);
    let mut patch = if is_v3 {
        cart_core::format::DecodedTernaryPatch {
            metadata: serde_json::json!({"format": "TPCH03"}),
            num_layers: 30,
            payload_bytes: unpacked.skill_158b_tpatch_bytes.len(),
            total_trits: 0,
            nonzero_trits: 0,
            sparsity_zero_pct: 0.0,
            layers: Vec::new(),
        }
    } else {
        decode_tpatch_158b(&unpacked.skill_158b_tpatch_bytes)?
    };
    let (analysis, feat) = analyze_diff(&diff_text, &unpacked.invariants_dsl_yaml_bytes, repo)?;
    let probe = if is_v3 {
        None
    } else {
        Some(patch.execute_zero_multiply_audit_probe(&feat))
    };

    let model_path = model
        .map(PathBuf::from)
        .unwrap_or_else(default_nano_tbase_path);

    let mut neural_verdict: Option<NeuralAuditVerdict> = None;
    let mut gpu_amnesia: (usize, u32) = (0, 0);
    let external_engine_note;

    match backend {
        VerifyBackend::DslOnly => {
            external_engine_note = "dsl-only (neural inference explicitly disabled)".to_string();
        }
        VerifyBackend::Strata | VerifyBackend::Basalt => {
            let url = engine_url.unwrap_or("http://127.0.0.1:8091");
            let ext_b = if backend == VerifyBackend::Strata {
                ExternalBackend::Strata
            } else {
                ExternalBackend::Basalt
            };
            let res =
                call_stock_openai_backend(url, ext_b, model_alias, &diff_text, allow_lan_engine)?;
            external_engine_note =
                format!("{} ({}): {}", res.backend, res.endpoint, res.response_text);
        }
        VerifyBackend::Daemon => {
            let url = engine_url.unwrap_or("http://127.0.0.1:8097");
            ensure_loopback_url(url, allow_lan_engine)?;
            let base = url.trim_end_matches('/');
            let _ = ureq::post(&format!("{base}/v1/cart/mount"))
                .set("Content-Type", "application/octet-stream")
                .send_bytes(&raw)?;
            let v: NeuralAuditVerdict = ureq::post(&format!("{base}/v1/cart/audit"))
                .set("Content-Type", "application/json")
                .send_json(serde_json::json!({"diff": diff_text, "max_tokens": 24}))?
                .into_json()?;
            let _ = ureq::post(&format!("{base}/v1/cart/evict")).call();
            external_engine_note = format!("cart-engine-daemon ({base})");
            neural_verdict = Some(v);
        }
        VerifyBackend::Native | VerifyBackend::Auto => {
            if let Some(url) = engine_url {
                ensure_loopback_url(url, allow_lan_engine)?;
                let base = url.trim_end_matches('/');
                let _ = ureq::post(&format!("{base}/v1/cart/mount"))
                    .set("Content-Type", "application/octet-stream")
                    .send_bytes(&raw)?;
                let v: NeuralAuditVerdict = ureq::post(&format!("{base}/v1/cart/audit"))
                    .set("Content-Type", "application/json")
                    .send_json(serde_json::json!({"diff": diff_text, "max_tokens": 24}))?
                    .into_json()?;
                let _ = ureq::post(&format!("{base}/v1/cart/evict")).call();
                external_engine_note = format!("cart-engine-daemon ({base})");
                neural_verdict = Some(v);
            } else if model_path.exists() {
                let loaded = load_tbase(&model_path)?;
                let pref = DevicePreference::from_str_opt(device);
                let mut engine = BitNetEngine::new_with_device(loaded, 1024, pref)?;
                let _ = engine.mount_cartridge(&raw, pinned_pub.as_ref())?;
                let v = engine.audit_diff_neural(&diff_text, 20)?;
                let eng_amn = engine.evict_cartridge();
                gpu_amnesia = (eng_amn.gpu_vram_wiped_bytes, eng_amn.gpu_residual_or);
                external_engine_note = format!("cart-engine-native ({})", model_path.display());
                neural_verdict = Some(v);
            } else if backend == VerifyBackend::Native {
                bail!(
                    "--backend native requested, but {} does not exist. Run `cart init --tier nano` first.",
                    model_path.display()
                );
            } else {
                external_engine_note =
                    "deterministic DSL + 1.58b probe (run `cart init --tier nano` to enable full 1.58-bit LLM inference)"
                        .to_string();
            }
        }
    }

    let base_anchor = unpacked.manifest.base_model_sha256.clone();
    let mut amnesia =
        CryptographicAmnesiaGuard::wipe(&mut unpacked, &mut patch, base_anchor.as_bytes());
    amnesia.gpu_vram_wiped_bytes = gpu_amnesia.0;
    amnesia.gpu_residual_or = gpu_amnesia.1;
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
        neural_verdict,
        external_engine_note,
        analysis,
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
            if let Some(nv) = &receipt.neural_verdict {
                println!(
                    "- **1.58-bit Rust `cart-engine` (`{}`)**: verdict=`{}` (`p_exploit={:.3}`, `H1={:.3}`, `{:.1} tok/s`, `{}`) — {}",
                    nv.model_id,
                    nv.verdict,
                    nv.p_exploit,
                    nv.first_token_entropy_h1,
                    nv.decode_tok_per_sec,
                    nv.backend,
                    nv.rationale
                );
            }
            println!(
                "- **Amnesia Wipe**: `{}` trits + `{}` B zeroized in `{:.3} ms` (`residual_trit_sum={}`)",
                receipt.amnesia.zeroed_trits,
                receipt.amnesia.zeroed_bytes,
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
            if let Some(nv) = &receipt.neural_verdict {
                println!(
                    "1.58b LLM     : {} | verdict={} (p_exploit={:.3}, H1={:.3}, gear={}, {:.1} tok/s, {})",
                    nv.model_id,
                    nv.verdict,
                    nv.p_exploit,
                    nv.first_token_entropy_h1,
                    nv.gear_used,
                    nv.decode_tok_per_sec,
                    nv.backend
                );
                println!("  Rationale   : {}", nv.rationale);
            } else {
                println!("1.58b Engine  : {}", receipt.external_engine_note);
            }
            println!(
                "Amnesia Wipe  : {} trits + {} B RAM + {} B GPU VRAM zeroized in {:.3} ms (residual_trit_sum={}, gpu_residual_or={}, mlock={}, base_intact={})",
                receipt.amnesia.zeroed_trits,
                receipt.amnesia.zeroed_bytes,
                receipt.amnesia.gpu_vram_wiped_bytes,
                receipt.amnesia.wipe_ms,
                receipt.amnesia.residual_trit_sum,
                receipt.amnesia.gpu_residual_or,
                receipt.amnesia.mlock_protected,
                receipt.amnesia.base_sha256_intact
            );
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
    println!("{}", hex::encode(pub_bytes));
    Ok(())
}

fn run_sign_repack(
    input: &Path,
    privkey_file: &Path,
    out_dir: &Path,
    set_version: Option<&str>,
) -> Result<()> {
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
            version: set_version.unwrap_or(&src.manifest.version),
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
        Commands::Init {
            tier,
            hf_dir,
            out,
            skip_smoke,
            device,
        } => run_init(
            &tier,
            hf_dir.as_deref(),
            out.as_deref(),
            skip_smoke,
            &device,
        )
        .map(|()| ExitCode::SUCCESS),
        Commands::Prompt {
            prompt,
            model,
            cart_file,
            max_tokens,
            device,
        } => run_prompt(
            &prompt,
            model.as_deref(),
            cart_file.as_deref(),
            max_tokens,
            &device,
        )
        .map(|()| ExitCode::SUCCESS),
        Commands::Bake {
            mode,
            docs,
            dsl,
            id,
            version,
            privkey_file,
            out,
            model,
            max_slots,
        } => run_bake(
            mode,
            &docs,
            dsl.as_deref(),
            &id,
            &version,
            &privkey_file,
            &out,
            model.as_deref(),
            max_slots,
        )
        .map(|()| ExitCode::SUCCESS),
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
            backend,
            model,
            device,
            engine_url,
            model_alias,
            allow_lan_engine,
            export_prof,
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
            backend,
            model.as_deref(),
            &device,
            engine_url.as_deref(),
            &model_alias,
            allow_lan_engine,
            export_prof.as_deref(),
            pubkey_hex.as_deref(),
            format,
            exit_on_blocker,
        ),
        Commands::Keygen { out_priv } => run_keygen(&out_priv).map(|()| ExitCode::SUCCESS),
        Commands::SignRepack {
            input,
            privkey_file,
            out_dir,
            set_version,
        } => run_sign_repack(&input, &privkey_file, &out_dir, set_version.as_deref())
            .map(|()| ExitCode::SUCCESS),
    };

    match res {
        Ok(code) => code,
        Err(e) => {
            eprintln!("cart error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
