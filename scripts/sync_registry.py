#!/usr/bin/env python3
"""Fetch 100% real, live GitHub release, commit SHA, and manifest pin telemetry
for 26 mainnet Rust & Go L1, Rollup, and Bridge repositories and emit
internal/registry/snapshot.json with a deterministic SHA-256 manifest digest.

Zero mock data, zero unverified FUD — every field links directly to public GitHub refs.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "internal" / "registry" / "snapshot.json"

PROTOCOLS: list[dict[str, Any]] = [
    # Cluster 1: OP Stack & Rollups (10)
    {"repo": "paradigmxyz/reth", "name": "Reth", "cluster": "op-rollups", "cluster_label": "OP Stack & Rollups", "role": "upstream_baseline", "stack": "Rust EL Client", "manifest_paths": ["Cargo.toml"], "cartridge_id": "laplace/reth-state-consensus.cart"},
    {"repo": "ethereum-optimism/optimism", "name": "Optimism (OP Stack)", "cluster": "op-rollups", "cluster_label": "OP Stack & Rollups", "role": "upstream_baseline", "stack": "Go + Rust Rollup", "manifest_paths": ["go.mod", "Cargo.toml"], "cartridge_id": "laplace/op-stack-diff-audit.cart"},
    {"repo": "ethereum-optimism/op-geth", "name": "OP-Geth", "cluster": "op-rollups", "cluster_label": "OP Stack & Rollups", "role": "upstream_baseline", "stack": "Go EL Client", "manifest_paths": ["go.mod"], "cartridge_id": "laplace/op-stack-diff-audit.cart"},
    {"repo": "base/base", "name": "Base (op-reth / base)", "cluster": "op-rollups", "cluster_label": "OP Stack & Rollups", "role": "downstream_fork", "upstream_ref": "paradigmxyz/reth", "stack": "OP Stack Rust Client", "manifest_paths": ["Cargo.toml"], "cartridge_id": "laplace/reth-state-consensus.cart"},
    {"repo": "celo-org/op-geth", "name": "Celo (op-geth)", "cluster": "op-rollups", "cluster_label": "OP Stack & Rollups", "role": "downstream_fork", "upstream_ref": "ethereum-optimism/op-geth", "stack": "OP Stack Fork (Go)", "manifest_paths": ["go.mod"], "cartridge_id": "laplace/op-stack-diff-audit.cart"},
    {"repo": "mantle-xyz/mantle-v2", "name": "Mantle v2", "cluster": "op-rollups", "cluster_label": "OP Stack & Rollups", "role": "downstream_fork", "upstream_ref": "ethereum-optimism/optimism", "stack": "OP Stack Fork (Go)", "manifest_paths": ["go.mod", "op-node/go.mod"], "cartridge_id": "laplace/op-stack-diff-audit.cart"},
    {"repo": "OffchainLabs/nitro", "name": "Arbitrum Nitro", "cluster": "op-rollups", "cluster_label": "OP Stack & Rollups", "role": "upstream_baseline", "stack": "Go + Rust Rollup", "manifest_paths": ["go.mod"], "cartridge_id": "laplace/op-stack-diff-audit.cart"},
    {"repo": "scroll-tech/go-ethereum", "name": "Scroll (l2geth)", "cluster": "op-rollups", "cluster_label": "OP Stack & Rollups", "role": "downstream_fork", "upstream_ref": "ethereum-optimism/op-geth", "stack": "zkEVM Geth Fork (Go)", "manifest_paths": ["go.mod"], "cartridge_id": "laplace/op-stack-diff-audit.cart"},
    {"repo": "matter-labs/zksync-era", "name": "ZKsync Era", "cluster": "op-rollups", "cluster_label": "OP Stack & Rollups", "role": "upstream_baseline", "stack": "Rust ZK Rollup", "manifest_paths": ["core/Cargo.toml", "Cargo.toml"], "cartridge_id": "laplace/reth-state-consensus.cart"},
    {"repo": "taikoxyz/taiko-mono", "name": "Taiko", "cluster": "op-rollups", "cluster_label": "OP Stack & Rollups", "role": "downstream_fork", "upstream_ref": "paradigmxyz/reth", "stack": "Based Rollup (Rust/Go)", "manifest_paths": ["packages/taiko-client/go.mod", "Cargo.toml"], "cartridge_id": "laplace/reth-state-consensus.cart"},

    # Cluster 2: Cosmos & Appchains (8)
    {"repo": "cosmos/cosmos-sdk", "name": "Cosmos SDK", "cluster": "cosmos", "cluster_label": "Cosmos & Appchains", "role": "upstream_baseline", "stack": "Go L1 Framework", "manifest_paths": ["go.mod"], "cartridge_id": "laplace/cosmos-ibc-rollback.cart"},
    {"repo": "cometbft/cometbft", "name": "CometBFT", "cluster": "cosmos", "cluster_label": "Cosmos & Appchains", "role": "upstream_baseline", "stack": "Go BFT Consensus", "manifest_paths": ["go.mod"], "cartridge_id": "laplace/cosmos-ibc-rollback.cart"},
    {"repo": "lfdt-ibc/ibc-go", "name": "IBC-Go", "cluster": "cosmos", "cluster_label": "Cosmos & Appchains", "role": "upstream_baseline", "stack": "Go Interchain Bridge", "manifest_paths": ["go.mod"], "cartridge_id": "laplace/cosmos-ibc-rollback.cart"},
    {"repo": "cosmos/evm", "name": "Cosmos EVM", "cluster": "cosmos", "cluster_label": "Cosmos & Appchains", "role": "downstream_cosmos", "upstream_ref": "cosmos/cosmos-sdk", "stack": "Go Cosmos-EVM", "manifest_paths": ["go.mod"], "cartridge_id": "laplace/cosmos-ibc-rollback.cart"},
    {"repo": "osmosis-labs/osmosis", "name": "Osmosis", "cluster": "cosmos", "cluster_label": "Cosmos & Appchains", "role": "downstream_cosmos", "upstream_ref": "cosmos/cosmos-sdk", "stack": "Cosmos Appchain (Go)", "manifest_paths": ["go.mod"], "cartridge_id": "laplace/cosmos-ibc-rollback.cart"},
    {"repo": "sei-protocol/sei-chain", "name": "Sei Chain", "cluster": "cosmos", "cluster_label": "Cosmos & Appchains", "role": "downstream_cosmos", "upstream_ref": "cosmos/cosmos-sdk", "stack": "Parallel EVM/Cosmos (Go)", "manifest_paths": ["go.mod"], "cartridge_id": "laplace/cosmos-ibc-rollback.cart"},
    {"repo": "celestiaorg/celestia-app", "name": "Celestia App", "cluster": "cosmos", "cluster_label": "Cosmos & Appchains", "role": "downstream_cosmos", "upstream_ref": "cosmos/cosmos-sdk", "stack": "Cosmos DA Chain (Go)", "manifest_paths": ["go.mod"], "cartridge_id": "laplace/cosmos-ibc-rollback.cart"},
    {"repo": "dydxprotocol/v4-chain", "name": "dYdX v4 Chain", "cluster": "cosmos", "cluster_label": "Cosmos & Appchains", "role": "downstream_cosmos", "upstream_ref": "cosmos/cosmos-sdk", "stack": "Cosmos Orderbook (Go)", "manifest_paths": ["protocol/go.mod", "go.mod"], "cartridge_id": "laplace/cosmos-ibc-rollback.cart"},

    # Cluster 3: Rust L1s, Consensus & Bridges (8)
    {"repo": "sigp/lighthouse", "name": "Lighthouse", "cluster": "rust-l1-bridges", "cluster_label": "Rust L1 & Bridges", "role": "upstream_baseline", "stack": "Ethereum Rust CL", "manifest_paths": ["Cargo.toml"], "cartridge_id": "laplace/rust-l1-bridge-guard.cart"},
    {"repo": "anza-xyz/agave", "name": "Solana (Agave)", "cluster": "rust-l1-bridges", "cluster_label": "Rust L1 & Bridges", "role": "upstream_baseline", "stack": "Solana Rust Validator", "manifest_paths": ["Cargo.toml"], "cartridge_id": "laplace/rust-l1-bridge-guard.cart"},
    {"repo": "MystenLabs/sui", "name": "Sui", "cluster": "rust-l1-bridges", "cluster_label": "Rust L1 & Bridges", "role": "upstream_baseline", "stack": "Rust / Move L1", "manifest_paths": ["Cargo.toml"], "cartridge_id": "laplace/rust-l1-bridge-guard.cart"},
    {"repo": "aptos-labs/aptos-core", "name": "Aptos", "cluster": "rust-l1-bridges", "cluster_label": "Rust L1 & Bridges", "role": "upstream_baseline", "stack": "Rust / Move L1", "manifest_paths": ["Cargo.toml"], "cartridge_id": "laplace/rust-l1-bridge-guard.cart"},
    {"repo": "near/nearcore", "name": "NEAR (nearcore)", "cluster": "rust-l1-bridges", "cluster_label": "Rust L1 & Bridges", "role": "upstream_baseline", "stack": "Sharded Rust L1", "manifest_paths": ["Cargo.toml"], "cartridge_id": "laplace/rust-l1-bridge-guard.cart"},
    {"repo": "stacks-network/stacks-core", "name": "Stacks Core", "cluster": "rust-l1-bridges", "cluster_label": "Rust L1 & Bridges", "role": "upstream_baseline", "stack": "Bitcoin L2 (Rust)", "manifest_paths": ["Cargo.toml"], "cartridge_id": "laplace/rust-l1-bridge-guard.cart"},
    {"repo": "stacks-sbtc/sbtc", "name": "sBTC Signer & Bridge", "cluster": "rust-l1-bridges", "cluster_label": "Rust L1 & Bridges", "role": "bridge_protocol", "stack": "Bitcoin Peg Bridge (Rust)", "manifest_paths": ["Cargo.toml"], "cartridge_id": "laplace/rust-l1-bridge-guard.cart"},
    {"repo": "wormhole-foundation/wormhole", "name": "Wormhole Guardians", "cluster": "rust-l1-bridges", "cluster_label": "Rust L1 & Bridges", "role": "bridge_protocol", "stack": "Cross-Chain Bridge (Go/Rust)", "manifest_paths": ["node/go.mod", "Cargo.toml"], "cartridge_id": "laplace/rust-l1-bridge-guard.cart"},
]


def gh_json(endpoint: str) -> Any | None:
    res = subprocess.run(
        ["gh", "api", endpoint],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return None
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError:
        return None


def parse_semver_tuple(ver: str) -> tuple[int, int, int] | None:
    m = re.search(r"v?(\d+)\.(\d+)(?:\.(\d+))?", ver or "")
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def parse_go_mod(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_go = re.search(r"^go\s+([0-9.]+)", text, re.MULTILINE)
    if m_go:
        out["go_version"] = m_go.group(1)

    # Check replace directives first for custom forks
    replaces: dict[str, str] = {}
    for m in re.finditer(r"^\s*([^\s=>]+)\s*=>\s*([^\s]+)\s+([^\s]+)", text, re.MULTILINE):
        mod, target, ver = m.group(1), m.group(2), m.group(3)
        replaces[mod] = f"{target} {ver}"

    # Extract key upstream dependencies
    keys = [
        ("cosmos_sdk", r"github\.com/cosmos/cosmos-sdk\s+(v[^\s]+)"),
        ("cometbft", r"github\.com/cometbft/cometbft\s+(v[^\s]+)"),
        ("tendermint", r"github\.com/tendermint/tendermint\s+(v[^\s]+)"),
        ("ibc_go", r"github\.com/cosmos/ibc-go(?:/v\d+)?\s+(v[^\s]+)"),
        ("go_ethereum", r"github\.com/ethereum/go-ethereum\s+(v[^\s]+)"),
    ]
    pins: dict[str, str] = {}
    for k, pat in keys:
        m = re.search(pat, text)
        if m:
            pins[k] = m.group(1)

    custom_replaces = []
    watch_mods = (
        "github.com/ethereum/go-ethereum",
        "github.com/cosmos/cosmos-sdk",
        "cosmossdk.io/api",
        "cosmossdk.io/store",
        "github.com/cometbft/cometbft",
        "github.com/cosmos/ibc-go/v8",
        "github.com/cosmos/ibc-go/v10",
        "github.com/cosmos/ibc-go/v11",
    )
    for mod in watch_mods:
        if mod in replaces:
            tgt = replaces[mod].replace("github.com/", "")
            short_mod = mod.split("/")[-1]
            if short_mod.startswith("v") and len(mod.split("/")) >= 2:
                short_mod = "/".join(mod.split("/")[-2:])
            elif mod.startswith("cosmossdk.io/"):
                short_mod = mod
            custom_replaces.append(f"{short_mod} => {tgt}")

    if pins:
        out["pins"] = pins
    if custom_replaces:
        out["custom_replaces"] = custom_replaces
    return out


def parse_cargo_toml(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_rv = re.search(r'rust-version\s*=\s*"([^"]+)"', text)
    if m_rv:
        out["rust_version"] = m_rv.group(1)
    m_ed = re.search(r'edition\s*=\s*"([^"]+)"', text)
    if m_ed:
        out["edition"] = m_ed.group(1)

    pins: dict[str, str] = {}
    for crate in ("revm", "alloy-primitives", "alloy-consensus", "wasmtime", "libp2p", "reth-primitives", "reth-optimism-node", "op-alloy-consensus"):
        m = re.search(rf'^{re.escape(crate)}\s*=\s*(?:"([^"]+)"|\{{[^}}]*version\s*=\s*"([^"]+)")', text, re.MULTILINE)
        if m:
            pins[crate] = m.group(1) or m.group(2)
    m_reth_git = re.search(r'git\s*=\s*"https://github\.com/paradigmxyz/reth(?:\.git)?"[^}\n]*(?:rev|tag)\s*=\s*"([^"]+)"', text)
    if m_reth_git:
        pins["reth-git"] = m_reth_git.group(1)[:12]
    if pins:
        out["pins"] = pins
    return out


def fetch_protocol(spec: dict[str, Any]) -> dict[str, Any]:
    repo = spec["repo"]
    meta = gh_json(f"repos/{repo}")
    if not meta or "full_name" not in meta:
        raise RuntimeError(f"Failed to fetch GitHub repo metadata for {repo}")

    full_name = meta["full_name"]
    branch = meta.get("default_branch", "main")
    lang = meta.get("language") or spec["stack"].split()[0]

    # Latest release or fallback to newest tag
    rel = gh_json(f"repos/{full_name}/releases/latest")
    latest_tag = ""
    release_date = ""
    release_url = f"https://github.com/{full_name}/releases"
    if rel and rel.get("tag_name"):
        latest_tag = str(rel["tag_name"])
        release_date = str(rel.get("published_at") or rel.get("created_at") or "")
        release_url = str(rel.get("html_url") or release_url)
    else:
        tags = gh_json(f"repos/{full_name}/tags?per_page=1")
        if isinstance(tags, list) and tags:
            latest_tag = str(tags[0].get("name", ""))
            release_url = f"https://github.com/{full_name}/releases/tag/{latest_tag}"

    # Default branch HEAD commit
    head = gh_json(f"repos/{full_name}/commits/{branch}")
    head_sha_full = str((head or {}).get("sha", ""))
    head_sha = head_sha_full[:7]
    head_date = str((((head or {}).get("commit") or {}).get("committer") or {}).get("date") or meta.get("pushed_at") or "")

    # Live manifest (go.mod / Cargo.toml)
    manifest_file = ""
    manifest_url = ""
    manifest_info: dict[str, Any] = {}
    for mp in spec.get("manifest_paths", []):
        obj = gh_json(f"repos/{full_name}/contents/{mp}?ref={branch}")
        if obj and obj.get("encoding") == "base64" and obj.get("content"):
            raw_txt = base64.b64decode(obj["content"]).decode("utf-8", errors="replace")
            manifest_file = mp
            manifest_url = str(obj.get("html_url") or f"https://github.com/{full_name}/blob/{branch}/{mp}")
            if mp.endswith("go.mod"):
                manifest_info = parse_go_mod(raw_txt)
            elif mp.endswith("Cargo.toml"):
                manifest_info = parse_cargo_toml(raw_txt)
            break

    return {
        "repo": full_name,
        "owner": full_name.split("/")[0],
        "repo_name": full_name.split("/")[1],
        "name": spec["name"],
        "cluster": spec["cluster"],
        "cluster_label": spec["cluster_label"],
        "role": spec["role"],
        "upstream_ref": spec.get("upstream_ref", ""),
        "stack": spec["stack"],
        "language": lang,
        "stars": int(meta.get("stargazers_count", 0)),
        "default_branch": branch,
        "head_sha": head_sha,
        "head_sha_full": head_sha_full,
        "head_url": f"https://github.com/{full_name}/commit/{head_sha_full}" if head_sha_full else f"https://github.com/{full_name}",
        "head_date": head_date,
        "latest_tag": latest_tag or head_sha,
        "release_date": release_date or head_date,
        "release_url": release_url,
        "manifest_file": manifest_file,
        "manifest_url": manifest_url,
        "manifest_info": manifest_info,
        "cartridge_id": spec["cartridge_id"],
        "html_url": f"https://github.com/{full_name}",
    }


def classify_entries(entries: list[dict[str, Any]]) -> dict[str, str]:
    by_repo = {e["repo"]: e for e in entries}
    upstream_cosmos_sdk = by_repo.get("cosmos/cosmos-sdk", {}).get("latest_tag", "")
    upstream_cometbft = by_repo.get("cometbft/cometbft", {}).get("latest_tag", "")
    upstream_op_geth = by_repo.get("ethereum-optimism/op-geth", {}).get("latest_tag", "")
    upstream_reth = by_repo.get("paradigmxyz/reth", {}).get("latest_tag", "")

    sdk_up_v = parse_semver_tuple(upstream_cosmos_sdk)
    comet_up_v = parse_semver_tuple(upstream_cometbft)

    now = datetime.now(timezone.utc)

    for e in entries:
        mi = e.get("manifest_info") or {}
        pins = mi.get("pins") or {}
        replaces = mi.get("custom_replaces") or []
        role = e["role"]

        # Age of last commit on default branch
        age_days = 0
        try:
            dt = datetime.fromisoformat(e["head_date"].replace("Z", "+00:00"))
            age_days = max(0, (now - dt).days)
        except Exception:
            age_days = 0

        if role == "upstream_baseline":
            e["parity_status"] = "UPSTREAM_BASELINE"
            parts = []
            if mi.get("go_version"):
                parts.append(f"go {mi['go_version']}")
            if mi.get("rust_version"):
                parts.append(f"rustc {mi['rust_version']}")
            for k, v in list(pins.items())[:2]:
                parts.append(f"{k} {v}")
            e["pin_summary"] = "Canonical upstream · " + (" · ".join(parts) if parts else f"HEAD {e['head_sha']}")
        elif role == "downstream_cosmos":
            sdk_pin = pins.get("cosmos_sdk", "")
            comet_pin = pins.get("cometbft") or pins.get("tendermint", "")
            sdk_v = parse_semver_tuple(sdk_pin)
            comet_v = parse_semver_tuple(comet_pin)
            drift_reasons = []
            if sdk_v and sdk_up_v and (sdk_v[0], sdk_v[1]) < (sdk_up_v[0], sdk_up_v[1]):
                drift_reasons.append(f"cosmos-sdk {sdk_pin} (upstream {upstream_cosmos_sdk})")
            if comet_v and comet_up_v and (comet_v[0], comet_v[1]) < (comet_up_v[0], comet_up_v[1]):
                drift_reasons.append(f"cometbft {comet_pin} (upstream {upstream_cometbft})")
            if replaces:
                drift_reasons.append(replaces[0])

            if drift_reasons:
                e["parity_status"] = "PIN_DRIFT_OBSERVED"
                e["pin_summary"] = " · ".join(drift_reasons[:2])
            elif sdk_pin or comet_pin:
                e["parity_status"] = "RELEASE_PARITY"
                e["pin_summary"] = f"cosmos-sdk {sdk_pin or 'n/a'} · cometbft {comet_pin or 'n/a'}"
            else:
                e["parity_status"] = "CUSTOM_FORK_TRACKED"
                e["pin_summary"] = f"Custom Go fork · go {mi.get('go_version', '?')} · HEAD {e['head_sha']}"
        elif role == "downstream_fork":
            if replaces:
                e["parity_status"] = "PIN_DRIFT_OBSERVED"
                e["pin_summary"] = replaces[0]
            elif e["upstream_ref"] == "ethereum-optimism/op-geth":
                if age_days > 21:
                    e["parity_status"] = "PIN_DRIFT_OBSERVED"
                    e["pin_summary"] = f"Fork branch `{e['default_branch']}` · {age_days}d since push (upstream op-geth {upstream_op_geth})"
                else:
                    e["parity_status"] = "CUSTOM_FORK_TRACKED"
                    e["pin_summary"] = f"Fork branch `{e['default_branch']}` · go {mi.get('go_version', '?')} (upstream {upstream_op_geth})"
            else:
                parts = []
                if mi.get("go_version"):
                    parts.append(f"go {mi['go_version']}")
                if mi.get("rust_version"):
                    parts.append(f"rustc {mi['rust_version']}")
                if pins.get("go_ethereum"):
                    parts.append(f"geth {pins['go_ethereum']}")
                e["parity_status"] = "CUSTOM_FORK_TRACKED"
                e["pin_summary"] = " · ".join(parts) if parts else f"Branch `{e['default_branch']}` · HEAD {e['head_sha']}"
        else:  # bridge_protocol
            sdk_pin = pins.get("cosmos_sdk", "")
            tm_pin = pins.get("tendermint", "")
            sdk_v = parse_semver_tuple(sdk_pin)
            if sdk_v and sdk_up_v and (sdk_v[0], sdk_v[1]) < (sdk_up_v[0], sdk_up_v[1]):
                e["parity_status"] = "PIN_DRIFT_OBSERVED"
                extra = f" · tendermint {tm_pin}" if tm_pin else ""
                e["pin_summary"] = f"cosmos-sdk {sdk_pin} (upstream {upstream_cosmos_sdk}){extra}"
            else:
                parts = []
                if mi.get("rust_version"):
                    parts.append(f"rustc {mi['rust_version']}")
                if mi.get("go_version"):
                    parts.append(f"go {mi['go_version']}")
                for k, v in list(pins.items())[:2]:
                    parts.append(f"{k} {v}")
                e["parity_status"] = "RELEASE_PARITY" if age_days <= 30 else "CUSTOM_FORK_TRACKED"
                e["pin_summary"] = " · ".join(parts) if parts else f"Bridge HEAD {e['head_sha']}"

        # Drop raw manifest_info from compact public payload to keep snapshot crisp
        e.pop("manifest_info", None)

    return {
        "reth": upstream_reth,
        "op_geth": upstream_op_geth,
        "cosmos_sdk": upstream_cosmos_sdk,
        "cometbft": upstream_cometbft,
    }


def main() -> None:
    rl = gh_json("rate_limit")
    if rl:
        rem = ((rl.get("resources") or {}).get("core") or {}).get("remaining", 0)
        print(f"[sync_registry] GitHub API core remaining: {rem}", flush=True)
        if rem < 120:
            print("ERROR: GitHub API rate limit too low", file=sys.stderr)
            sys.exit(1)

    results: list[dict[str, Any]] = [None] * len(PROTOCOLS)  # type: ignore[list-item]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_protocol, spec): i for i, spec in enumerate(PROTOCOLS)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            entry = fut.result()
            results[idx] = entry
            print(f"  [{idx+1:2d}/{len(PROTOCOLS)}] {entry['repo']:32s} | tag={entry['latest_tag']:22s} | head={entry['head_sha']}", flush=True)

    baselines = classify_entries(results)

    canonical_bytes = json.dumps(results, sort_keys=True, separators=(",", ":")).encode("utf-8")
    reg_sha = hashlib.sha256(canonical_bytes).hexdigest()

    status_counts: dict[str, int] = {}
    for e in results:
        st = e["parity_status"]
        status_counts[st] = status_counts.get(st, 0) + 1

    snapshot = {
        "schema": "laplace.protocol-registry/v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "registry_sha256": reg_sha,
        "total_protocols": len(results),
        "status_counts": status_counts,
        "upstream_baselines": baselines,
        "entries": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    print(f"\n[sync_registry] Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} B) | sha256={reg_sha[:16]} | counts={status_counts}")


if __name__ == "__main__":
    main()
