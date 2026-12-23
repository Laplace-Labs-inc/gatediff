# GateDiff // Laplace Registry

[![Laplace Registry](https://gatediff.laplace-labs.com/api/badge/paradigmxyz/reth.svg)](https://gatediff.laplace-labs.com)

**Code-Level Release & Upstream Patch-Parity Registry for Rust/Go L1s, Rollups & Bridges — paired with a Zero-Egress Local Differential Verification Gate.**

- **Live 26-Protocol Registry**: https://gatediff.laplace-labs.com
- **Q4 2026 Research Teardown (`go.mod replace` & Downstream Fork Blindspot)**: https://gatediff.laplace-labs.com/report
- **Raw Registry JSON API**: https://gatediff.laplace-labs.com/api/registry
- **Dynamic README SVG Badge**: `https://gatediff.laplace-labs.com/api/badge/{owner}/{repo}.svg`

---

## Why GateDiff / Laplace Registry Exists

Governance dashboards (like L2BEAT) track on-chain multisigs and upgrade timelocks. They cannot see **code-level divergence** across customized downstream forks (`go.mod replace =>` shadow forks, custom `op-geth` / `op-reth` rebase branches, or manually cherry-picked security backports).

1. **Standard SCA (`Dependabot`, `govulncheck`, `cargo audit`) goes blind on shadow forks**: Once a chain redirects `cosmos-sdk`, `ibc-go`, or `go-ethereum` via `replace`, version strings no longer verify whether a security fix or sibling-path variant is actually present.
2. **Cloud AI PR reviewers violate embargoed security**: L1 foundations and rollup teams cannot upload unpublished security patches or private hardfork branches to third-party cloud LLM APIs.
3. **Zero-Noise Merge Gate**: GateDiff enforces a hard cap of **max 3 verified merge-blockers per PR**, **0 style nits**, and stays completely silent on clean PRs.

---

## 16 Deterministic Merge-Blocker Rules (`<5ms`, `$0` API Key, Zero Code Egress)

### Protocol & Systems Differential Invariants (`Rust` & `Go`)
- `L1-SL-CACHE-ROOT`: State prune/reorg mutating block/trie map without invalidating `cached_derived_root`
- `L1-AV-FASTPATH-BYPASS`: Bridge relayer/allowlist early-return unlocking/minting before `verify_quorum` & `claimed_nonces`
- `L1-SL-GO-TX-ROLLBACK`: Go state keeper writing persistent store before fallible external/IBC call without `CacheContext()` or `defer Rollback()`
- `L1-AR-FEE-TRUNCATION`: Integer divide-before-multiply (`(amount / 10000) * bps`) rounding-to-zero drift

### Core Backend & Security Merge-Blockers (`Go`, `Rust`, `TS/JS`, `Python`)
`SEC-SQLI`, `SEC-CMD`, `SEC-SECRET`, `SEC-AUTH-TIMING`, `SEC-PATH-SSRF`, `SEC-XSS-EVAL`, `SEC-TLS-INSECURE`, `BUG-ERR-SWALLOW`, `BUG-RESOURCE-LEAK`, `BUG-MUTEX-LOCK`, `BUG-RUST-UNWRAP`, `BUG-FAILOPEN-AUTH` (explicitly immune to classic regex FPs like `description` or `container.key`).

---

## Add to GitHub Actions in 30 Seconds (`$0` Forever for Open Source)

```yaml
name: GateDiff Protocol Security Gate
on: [pull_request]
permissions:
  contents: read
  pull-requests: write
jobs:
  gatediff:
    runs-on: ubuntu-latest
    steps:
      - uses: Laplace-Labs-inc/gatediff@v0.1.0
        with:
          github-token: ${{ secrets.GITHUB_TOKEN }}
          fail-on-blocker: "false"
```

## Open-Source Rust `cart` Thin Runtime CLI & Cloudflare Pingora Gateway

Both the local Zero-Egress Thin Runtime CLI (`crates/cart-cli`, binary `cart`) and the live edge `.cart` streaming server (`crates/cart-pingora-server`, binary `cart-gateway` on Cloudflare `Pingora 0.9.1`) are 100% open-source Rust so protocol teams can directly audit the **0-byte source code egress** guarantee:

```bash
# Install the Rust `cart` Thin Runtime CLI
cargo install --git https://github.com/Laplace-Labs-inc/gatediff cart-cli

# List Ed25519-signed .cart packs from the live Pingora streaming gateway
cart catalog

# Verify a reproducible L1 state-prune preset end-to-end (streams .cart, verifies Ed25519, runs 1.58-bit zero-multiply probe & <1ms zeroize wipe)
cart verify --pack laplace/op-stack-diff-audit.cart --preset op-reth-prune

# Scan your own local Git diff (0 bytes of source code leave your machine)
git diff origin/main...HEAD | cart verify --pack laplace/op-stack-diff-audit.cart --stdin --exit-on-blocker
```

### Live Pingora `.cart` Streaming Endpoints
- `GET https://gatediff.laplace-labs.com/v1/cartridges/health` — Pingora gateway health & telemetry
- `GET https://gatediff.laplace-labs.com/v1/cartridges/public-key` — Official Laplace Registry RFC 8032 `Ed25519` public key
- `GET https://gatediff.laplace-labs.com/v1/cartridges/catalog` — Signed `.cart` pack catalog & SHA-256 digests
- `POST https://gatediff.laplace-labs.com/v1/cartridges/stream` — Zero-Egress metadata firewall (`<= 512 B`, rejects source code with `400`) + `64 KiB` chunked `.cart` stream

## Local Go CLI (Zero External Egress)

```bash
git clone https://github.com/Laplace-Labs-inc/gatediff.git && cd gatediff && go build -o gatediff ./cmd/gatediff

# Scan any local release diff (0 bytes leave your machine)
git diff origin/main...HEAD | ./gatediff --format markdown --exit-on-blocker

# Scan any public GitHub PR
./gatediff --pr-url https://github.com/Laplace-Labs-inc/gatediff/pull/1 --format markdown
```

---

## Zero-Egress `.cart` Local Verification Architecture (Founding Partner Tier)

For private forks and pre-disclosure upgrade branches, our local runtime pairs Rust/Go deterministic `Protocol Invariant DSL` (`CONFIRMED_BY_DSL`, `3/3 = 100%` on fork patch variants) with an **Ed25519-signed `1.99 MB` V2 domain cartridge (`.cart`)** streamed via Cloudflare `Pingora` onto your own 12 GB GPU / CI runner — acting as an air-gapped false-positive eliminator & fork patch-parity gate:
- **0 bytes** of private source code leave your runner (`~115 B` archetype header only; hard `<= 512 B` server firewall).
- **`6.50 GB` VRAM (`25%` specialist MoE) beats `19.1 GB` (`100%`) Full `Qwen4-35B-A3B`** on 26 unseen multi-slice holdout packets: **`76.9%` vs `73.1%`** overall accuracy, **`16/16 (100.0%)`** fail-closed benign FP suppression, **`26/26 (100.0%)`** `file:line` citation grounding, **`93.9%`** VRAM hit-rate (`36.5%` / `23.4/64` security-exclusive expert circuit), and **`1.76×–2.56×`** higher speed.
- **Cryptographic memory wipe (`< 1 ms` Rust `zeroize` / `3.82 ms` GPU)** + `0-bit` base model SHA-256 verification on exit.

Request Founding Protocol Partner onboarding (`$500–$1,500/mo` flat, zero per-PR token bills) at https://gatediff.laplace-labs.com/#pilot.

## License

MIT — see [LICENSE](LICENSE).
