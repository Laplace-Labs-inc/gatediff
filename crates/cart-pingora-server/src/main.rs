use std::collections::{BTreeMap, HashMap, VecDeque};
use std::env;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result};
use async_trait::async_trait;
use bytes::Bytes;
use cart_core::egress::{assert_zero_source_egress, MAX_LEASE_REQUEST_BYTES};
use cart_core::format::{verify_and_unpack_cartridge, CartridgeManifest};
use pingora_core::prelude::HttpPeer;
use pingora_core::server::Server;
use pingora_http::ResponseHeader;
use pingora_proxy::{http_proxy_service, ProxyHttp, Session};
use serde::Serialize;

const GATEWAY_ID: &str = "laplace-pingora-cart-gateway/0.1.0";
const ENGINE_ID: &str = "cloudflare-pingora/0.9.1";
const RATE_LIMIT_PER_MIN: usize = 60;

#[derive(Clone)]
struct LoadedCartridge {
    raw_bytes: Bytes,
    sha256: String,
    manifest: CartridgeManifest,
}

#[derive(Serialize)]
struct CatalogPackSummary {
    cartridge_id: String,
    version: String,
    total_bytes: usize,
    sha256: String,
    signature_alg: String,
    public_key_hex: String,
    base_model_id: String,
    target_archetypes: Vec<String>,
}

struct StoreInner {
    packs: BTreeMap<String, Arc<LoadedCartridge>>,
    aliases: HashMap<String, String>,
    public_key_hex: String,
    last_scan: Instant,
    dir_mtime: Option<SystemTime>,
}

struct CartridgeStore {
    dir: PathBuf,
    inner: RwLock<StoreInner>,
}

impl CartridgeStore {
    fn new(dir: PathBuf) -> Self {
        let store = Self {
            dir,
            inner: RwLock::new(StoreInner {
                packs: BTreeMap::new(),
                aliases: HashMap::new(),
                public_key_hex: String::new(),
                last_scan: Instant::now() - Duration::from_secs(10),
                dir_mtime: None,
            }),
        };
        let _ = store.reload_if_needed(true);
        store
    }

    fn collect_cart_files(dir: &Path, out: &mut Vec<PathBuf>, max_mtime: &mut Option<SystemTime>) {
        if let Ok(meta) = fs::metadata(dir) {
            if let Ok(mt) = meta.modified() {
                if max_mtime.is_none_or(|prev| mt > prev) {
                    *max_mtime = Some(mt);
                }
            }
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                Self::collect_cart_files(&path, out, max_mtime);
            } else if path.extension().and_then(|s| s.to_str()) == Some("cart") {
                if let Ok(meta) = entry.metadata() {
                    if let Ok(mt) = meta.modified() {
                        if max_mtime.is_none_or(|prev| mt > prev) {
                            *max_mtime = Some(mt);
                        }
                    }
                }
                out.push(path);
            }
        }
    }

    fn reload_if_needed(&self, force: bool) -> Result<()> {
        if !force {
            let guard = self.inner.read().unwrap();
            if guard.last_scan.elapsed() < Duration::from_secs(2) {
                return Ok(());
            }
        }

        let mut files = Vec::new();
        let mut latest_mtime = None;
        Self::collect_cart_files(&self.dir, &mut files, &mut latest_mtime);
        files.sort();

        {
            let guard = self.inner.read().unwrap();
            if !force && guard.dir_mtime == latest_mtime && !guard.packs.is_empty() {
                drop(guard);
                if let Ok(mut w) = self.inner.write() {
                    w.last_scan = Instant::now();
                }
                return Ok(());
            }
        }

        let mut packs = BTreeMap::new();
        let mut aliases = HashMap::new();
        let mut pubkey_hex = String::new();

        for path in files {
            let Ok(raw_vec) = fs::read(&path) else {
                continue;
            };
            match verify_and_unpack_cartridge(&raw_vec, None, None) {
                Ok(unpacked) => {
                    if pubkey_hex.is_empty() && !unpacked.manifest.public_key_hex.is_empty() {
                        pubkey_hex = unpacked.manifest.public_key_hex.clone();
                    }
                    let id = unpacked.manifest.cartridge_id.clone();
                    let loaded = Arc::new(LoadedCartridge {
                        raw_bytes: Bytes::from(raw_vec),
                        sha256: unpacked.cart_sha256,
                        manifest: unpacked.manifest,
                    });
                    if let Some(stem) = id.strip_prefix("laplace/") {
                        aliases.insert(stem.to_string(), id.clone());
                        if let Some(bare) = stem.strip_suffix(".cart") {
                            aliases.insert(bare.to_string(), id.clone());
                        }
                    }
                    packs.insert(id, loaded);
                }
                Err(e) => {
                    eprintln!(
                        "[cart-gateway] skipping invalid cartridge {}: {e}",
                        path.display()
                    );
                }
            }
        }

        let mut guard = self.inner.write().unwrap();
        guard.packs = packs;
        guard.aliases = aliases;
        guard.public_key_hex = pubkey_hex;
        guard.last_scan = Instant::now();
        guard.dir_mtime = latest_mtime;
        Ok(())
    }

    fn resolve(&self, id: &str) -> Option<Arc<LoadedCartridge>> {
        let _ = self.reload_if_needed(false);
        let guard = self.inner.read().unwrap();
        if let Some(p) = guard.packs.get(id) {
            return Some(Arc::clone(p));
        }
        if let Some(canonical) = guard.aliases.get(id) {
            return guard.packs.get(canonical).cloned();
        }
        None
    }

    fn catalog_snapshot(&self) -> (String, Vec<CatalogPackSummary>) {
        let _ = self.reload_if_needed(false);
        let guard = self.inner.read().unwrap();
        let list = guard
            .packs
            .values()
            .map(|p| CatalogPackSummary {
                cartridge_id: p.manifest.cartridge_id.clone(),
                version: p.manifest.version.clone(),
                total_bytes: p.raw_bytes.len(),
                sha256: p.sha256.clone(),
                signature_alg: p.manifest.signature_alg.clone(),
                public_key_hex: p.manifest.public_key_hex.clone(),
                base_model_id: p.manifest.base_model_id.clone(),
                target_archetypes: p.manifest.target_archetypes.clone(),
            })
            .collect();
        (guard.public_key_hex.clone(), list)
    }
}

struct IpRateLimiter {
    window: Duration,
    max_requests: usize,
    buckets: Mutex<HashMap<String, VecDeque<Instant>>>,
}

impl IpRateLimiter {
    fn new(window: Duration, max_requests: usize) -> Self {
        Self {
            window,
            max_requests,
            buckets: Mutex::new(HashMap::new()),
        }
    }

    fn allow(&self, ip: &str) -> bool {
        let now = Instant::now();
        let mut map = self.buckets.lock().unwrap();
        if map.len() > 4096 {
            map.retain(|_, q| {
                while let Some(&front) = q.front() {
                    if now.duration_since(front) > self.window {
                        q.pop_front();
                    } else {
                        break;
                    }
                }
                !q.is_empty()
            });
        }
        let q = map.entry(ip.to_string()).or_default();
        while let Some(&front) = q.front() {
            if now.duration_since(front) > self.window {
                q.pop_front();
            } else {
                break;
            }
        }
        if q.len() >= self.max_requests {
            return false;
        }
        q.push_back(now);
        true
    }
}

struct GatewayMetrics {
    streams_served: AtomicU64,
    bytes_streamed: AtomicU64,
    zero_egress_rejections: AtomicU64,
}

struct CartPingoraGateway {
    upstream_addr: SocketAddr,
    store: Arc<CartridgeStore>,
    limiter: Arc<IpRateLimiter>,
    metrics: Arc<GatewayMetrics>,
    chunk_size: usize,
}

async fn send_json_response(
    session: &mut Session,
    status: u16,
    body: serde_json::Value,
) -> pingora_core::Result<()> {
    let bytes = Bytes::from(serde_json::to_vec(&body).unwrap_or_else(|_| b"{}".to_vec()));
    let mut header = ResponseHeader::build(status, Some(6))?;
    header.insert_header("Content-Type", "application/json; charset=utf-8")?;
    header.insert_header("Content-Length", bytes.len().to_string())?;
    header.insert_header("Cache-Control", "no-store")?;
    header.insert_header("X-Powered-By", GATEWAY_ID)?;
    session
        .write_response_header(Box::new(header), false)
        .await?;
    session.write_response_body(Some(bytes), true).await?;
    Ok(())
}

fn client_ip(session: &Session) -> String {
    if let Some(cf) = session.req_header().headers.get("cf-connecting-ip") {
        if let Ok(s) = cf.to_str() {
            return s.trim().to_string();
        }
    }
    session
        .client_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

#[async_trait]
impl ProxyHttp for CartPingoraGateway {
    type CTX = ();

    fn new_ctx(&self) -> Self::CTX {}

    async fn request_filter(
        &self,
        session: &mut Session,
        _ctx: &mut Self::CTX,
    ) -> pingora_core::Result<bool> {
        let path = session.req_header().uri.path().to_string();
        if !path.starts_with("/v1/cartridges") && !path.starts_with("/v1/models") {
            return Ok(false);
        }

        let method = session.req_header().method.clone();
        match (method.as_str(), path.as_str()) {
            ("GET", "/v1/models/catalog") => {
                send_json_response(
                    session,
                    200,
                    serde_json::json!({
                        "gateway": GATEWAY_ID,
                        "engine": ENGINE_ID,
                        "schema": "laplace.tbase-catalog/v1",
                        "tiers": [
                            {
                                "tier": "nano",
                                "model_id": "bitnet-b1.58-2b4t",
                                "license": "MIT",
                                "source_repo": "microsoft/bitnet-b1.58-2B-4T",
                                "hf_base_url": "https://huggingface.co/microsoft/bitnet-b1.58-2B-4T/resolve/main",
                                "ternary_params": 2080000000u64,
                                "packed_160bpw_mb": 416.8,
                                "tbase_total_mb": 755.0,
                                "hardware_req": "0 GPU (Pure-Rust AVX2/NEON zero-multiply CPU) or NVIDIA GPU (zero-SDK embedded CUDA PTX 7.5)",
                                "release_binaries_url": "https://github.com/Laplace-Labs-inc/gatediff/releases/tag/v0.1.0",
                                "install_cmd": "cart init --tier nano"
                            },
                            {
                                "tier": "pro",
                                "model_id": "Qwen4-35B-A3B-NVFP4",
                                "license": "Apache-2.0",
                                "hardware_req": "12 GB GPU (6.50 GB VRAM 25% MoE via Strata/Basalt compat or cart-engine)",
                                "install_cmd": "cart verify --backend strata --engine-url http://127.0.0.1:8091 --export-prof audit.prof"
                            }
                        ]
                    }),
                )
                .await?;
                return Ok(true);
            }
            ("GET", "/v1/cartridges/health") => {
                let (pubkey, packs) = self.store.catalog_snapshot();
                send_json_response(
                    session,
                    200,
                    serde_json::json!({
                        "ok": true,
                        "gateway": GATEWAY_ID,
                        "engine": ENGINE_ID,
                        "packs_loaded": packs.len(),
                        "public_key_hex": pubkey,
                        "streams_served": self.metrics.streams_served.load(Ordering::Relaxed),
                        "bytes_streamed": self.metrics.bytes_streamed.load(Ordering::Relaxed),
                        "zero_egress_rejections": self.metrics.zero_egress_rejections.load(Ordering::Relaxed),
                    }),
                )
                .await?;
                return Ok(true);
            }
            ("GET", "/v1/cartridges/public-key") => {
                let (pubkey, _) = self.store.catalog_snapshot();
                send_json_response(
                    session,
                    200,
                    serde_json::json!({
                        "signature_alg": "Ed25519",
                        "public_key_hex": pubkey,
                        "schema": "ternary-os.cartridge/v1",
                    }),
                )
                .await?;
                return Ok(true);
            }
            ("GET", "/v1/cartridges/catalog") => {
                let (pubkey, packs) = self.store.catalog_snapshot();
                send_json_response(
                    session,
                    200,
                    serde_json::json!({
                        "gateway": GATEWAY_ID,
                        "engine": ENGINE_ID,
                        "public_key_hex": pubkey,
                        "packs": packs,
                    }),
                )
                .await?;
                return Ok(true);
            }
            ("POST", "/v1/cartridges/stream") => {
                let ip = client_ip(session);
                if !self.limiter.allow(&ip) {
                    send_json_response(
                        session,
                        429,
                        serde_json::json!({
                            "error": "rate_limit_exceeded",
                            "limit_per_min": RATE_LIMIT_PER_MIN,
                        }),
                    )
                    .await?;
                    return Ok(true);
                }

                let mut body = Vec::with_capacity(MAX_LEASE_REQUEST_BYTES + 1);
                while let Some(chunk) = session.read_request_body().await? {
                    if body.len() + chunk.len() > MAX_LEASE_REQUEST_BYTES {
                        self.metrics
                            .zero_egress_rejections
                            .fetch_add(1, Ordering::Relaxed);
                        send_json_response(
                            session,
                            400,
                            serde_json::json!({
                                "error": format!("zero_egress_violation: body exceeds hard {} byte metadata cap", MAX_LEASE_REQUEST_BYTES)
                            }),
                        )
                        .await?;
                        return Ok(true);
                    }
                    body.extend_from_slice(&chunk);
                }

                let lease_req = match assert_zero_source_egress(&body) {
                    Ok(req) => req,
                    Err(e) => {
                        self.metrics
                            .zero_egress_rejections
                            .fetch_add(1, Ordering::Relaxed);
                        send_json_response(
                            session,
                            400,
                            serde_json::json!({ "error": e.to_string() }),
                        )
                        .await?;
                        return Ok(true);
                    }
                };

                let Some(cart) = self.store.resolve(&lease_req.cartridge_id) else {
                    send_json_response(
                        session,
                        404,
                        serde_json::json!({
                            "error": format!("unknown cartridge_id: {}", lease_req.cartridge_id)
                        }),
                    )
                    .await?;
                    return Ok(true);
                };

                let total_len = cart.raw_bytes.len();
                let mut hdr = ResponseHeader::build(200, Some(12))?;
                hdr.insert_header("Content-Type", "application/octet-stream")?;
                hdr.insert_header("Content-Length", total_len.to_string())?;
                hdr.insert_header("Cache-Control", "no-store")?;
                hdr.insert_header("X-Powered-By", GATEWAY_ID)?;
                hdr.insert_header("X-Cartridge-Id", cart.manifest.cartridge_id.as_str())?;
                hdr.insert_header("X-Cartridge-Version", cart.manifest.version.as_str())?;
                hdr.insert_header("X-Cartridge-Sha256", cart.sha256.as_str())?;
                hdr.insert_header("X-Signature-Alg", cart.manifest.signature_alg.as_str())?;
                hdr.insert_header("X-Public-Key-Hex", cart.manifest.public_key_hex.as_str())?;
                hdr.insert_header("X-Zero-Egress-Verified", "true")?;
                hdr.insert_header("X-Inbound-Request-Bytes", body.len().to_string())?;
                session.write_response_header(Box::new(hdr), false).await?;

                let mut offset = 0usize;
                while offset < total_len {
                    let end = (offset + self.chunk_size).min(total_len);
                    let is_last = end == total_len;
                    let slice = cart.raw_bytes.slice(offset..end);
                    session.write_response_body(Some(slice), is_last).await?;
                    offset = end;
                }

                self.metrics.streams_served.fetch_add(1, Ordering::Relaxed);
                self.metrics
                    .bytes_streamed
                    .fetch_add(total_len as u64, Ordering::Relaxed);
                return Ok(true);
            }
            _ => {
                send_json_response(session, 404, serde_json::json!({ "error": "not_found" }))
                    .await?;
                return Ok(true);
            }
        }
    }

    async fn upstream_peer(
        &self,
        _session: &mut Session,
        _ctx: &mut Self::CTX,
    ) -> pingora_core::Result<Box<HttpPeer>> {
        Ok(Box::new(HttpPeer::new(
            self.upstream_addr,
            false,
            String::new(),
        )))
    }

    async fn upstream_response_filter(
        &self,
        _session: &mut Session,
        upstream_response: &mut ResponseHeader,
        _ctx: &mut Self::CTX,
    ) -> pingora_core::Result<()> {
        let _ = upstream_response.insert_header("X-Edge-Gateway", GATEWAY_ID);
        Ok(())
    }
}

fn main() -> Result<()> {
    let listen_addr = env::var("CART_LISTEN_ADDR").unwrap_or_else(|_| "127.0.0.1:8101".to_string());
    let upstream_str =
        env::var("CART_UPSTREAM_ADDR").unwrap_or_else(|_| "127.0.0.1:8102".to_string());
    let upstream_addr: SocketAddr = upstream_str
        .parse()
        .with_context(|| format!("invalid CART_UPSTREAM_ADDR: {upstream_str}"))?;
    let cart_dir = PathBuf::from(
        env::var("CART_DIR").unwrap_or_else(|_| "/var/lib/gatediff/cartridges".to_string()),
    );
    let chunk_size: usize = env::var("CART_STREAM_CHUNK_BYTES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(65_536)
        .clamp(4_096, 1_048_576);

    let store = Arc::new(CartridgeStore::new(cart_dir.clone()));
    let (pubkey, packs) = store.catalog_snapshot();
    eprintln!(
        "[cart-gateway] starting {} ({}) on {} -> upstream {}, dir={}, packs={}, pubkey={}...",
        GATEWAY_ID,
        ENGINE_ID,
        listen_addr,
        upstream_addr,
        cart_dir.display(),
        packs.len(),
        &pubkey[..pubkey.len().min(16)]
    );

    let mut server = Server::new(None).context("failed to initialize Pingora server")?;
    server.bootstrap();

    let gateway = CartPingoraGateway {
        upstream_addr,
        store,
        limiter: Arc::new(IpRateLimiter::new(
            Duration::from_secs(60),
            RATE_LIMIT_PER_MIN,
        )),
        metrics: Arc::new(GatewayMetrics {
            streams_served: AtomicU64::new(0),
            bytes_streamed: AtomicU64::new(0),
            zero_egress_rejections: AtomicU64::new(0),
        }),
        chunk_size,
    };

    let mut proxy_svc = http_proxy_service(&server.configuration, gateway);
    proxy_svc.add_tcp(&listen_addr);
    server.add_service(proxy_svc);
    server.run_forever();
}
