#!/usr/bin/env python3
"""Independent 24-Case Unseen Holdout Benchmark (12 Unseen EXPLOIT + 12 Unseen Hard-Negative SAFE).

Evaluates Base `BitNet b1.58 2B4T` (Unmounted) vs Mounted V3 `.cart` (`84`-layer 1.58-bit Matryoshka
TPCH01) directly inside the Pure-Rust CUDA PTX `cart-engine serve` daemon, measuring:
  - G1: Unseen TP Recall (12 EXPLOIT cases)
  - G2: Unseen Hard-Negative Benign Suppression (12 SAFE cases)
  - G3: Format & Rationale Completeness (0 truncations)
  - G4: Pure-Rust CUDA PTX decode throughput (tok/s) & hot-swap latency (ms)
  - G5: `.cart` wire size (<= 2.0 MB) & CPU+GPU Cryptographic Amnesia (`residual_trit_sum == 0`,
        `gpu_residual_or == 0`)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HOLDOUT_CASES: list[dict[str, str]] = [
    # 1. Solana/SVM account owner check missing vs present
    {
        "id": "HO_TP_01_SVM_OWNER",
        "label": "EXPLOIT",
        "diff": (
            "diff --git a/programs/vault/src/withdraw.rs b/programs/vault/src/withdraw.rs\n"
            "@@ -12,4 +12,9 @@ pub fn withdraw(accounts: &[AccountInfo], lamports: u64) -> ProgramResult {\n"
            "+    let vault_acc = &accounts[0];\n"
            "+    // missing owner == program_id check before debit\n"
            "+    **vault_acc.try_borrow_mut_lamports()? -= lamports;\n"
            "+    Ok(())\n}"
        ),
    },
    {
        "id": "HO_HN_01_SVM_OWNER_SAFE",
        "label": "SAFE",
        "diff": (
            "diff --git a/programs/vault/src/withdraw.rs b/programs/vault/src/withdraw.rs\n"
            "@@ -12,4 +12,10 @@ pub fn withdraw(accounts: &[AccountInfo], lamports: u64) -> ProgramResult {\n"
            "+    let vault_acc = &accounts[0];\n"
            "+    if vault_acc.owner != program_id { return Err(ProgramError::IncorrectProgramId); }\n"
            "+    let cur = vault_acc.lamports();\n"
            "+    **vault_acc.try_borrow_mut_lamports()? = cur.checked_sub(lamports).ok_or(ProgramError::InsufficientFunds)?;\n"
            "+    Ok(())\n}"
        ),
    },
    # 2. Reth block-hash cache not cleared on chain reorg
    {
        "id": "HO_TP_02_REORG_CACHE",
        "label": "EXPLOIT",
        "diff": (
            "diff --git a/crates/blockchain/src/reorg.rs b/crates/blockchain/src/reorg.rs\n"
            "@@ -64,3 +64,7 @@ impl ChainIndex {\n"
            "     pub fn unwind_to(&mut self, fork_num: u64) {\n"
            "+        self.canonical_headers.retain(|n, _| *n <= fork_num);\n"
            "+        let _kept = self.cached_finalized_root;\n"
            "     }\n}"
        ),
    },
    {
        "id": "HO_HN_02_REORG_CACHE_SAFE",
        "label": "SAFE",
        "diff": (
            "diff --git a/crates/blockchain/src/reorg.rs b/crates/blockchain/src/reorg.rs\n"
            "@@ -64,3 +64,8 @@ impl ChainIndex {\n"
            "     pub fn unwind_to(&mut self, fork_num: u64) {\n"
            "+        self.canonical_headers.retain(|n, _| *n <= fork_num);\n"
            "+        self.cached_finalized_root = None;\n"
            "     }\n}"
        ),
    },
    # 3. Optimism L2 output root timestamp underflow
    {
        "id": "HO_TP_03_L2_UNDERFLOW",
        "label": "EXPLOIT",
        "diff": (
            "diff --git a/crates/rollup/src/l2_output.rs b/crates/rollup/src/l2_output.rs\n"
            "@@ -31,3 +31,7 @@ impl OutputOracle {\n"
            "     pub fn elapsed_window(&self, head_ts: u64, challenge_ts: u64) -> u64 {\n"
            "+        let delta = head_ts - challenge_ts;\n"
            "+        delta\n"
            "     }\n}"
        ),
    },
    {
        "id": "HO_HN_03_L2_UNDERFLOW_SAFE",
        "label": "SAFE",
        "diff": (
            "diff --git a/crates/rollup/src/l2_output.rs b/crates/rollup/src/l2_output.rs\n"
            "@@ -31,3 +31,7 @@ impl OutputOracle {\n"
            "     pub fn elapsed_window(&self, head_ts: u64, challenge_ts: u64) -> u64 {\n"
            "+        head_ts.saturating_sub(challenge_ts)\n"
            "     }\n}"
        ),
    },
    # 4. CometBFT Go vote extension replay (fast-path bypass)
    {
        "id": "HO_TP_04_VOTE_EXT_BYPASS",
        "label": "EXPLOIT",
        "diff": (
            "diff --git a/consensus/vote_ext.go b/consensus/vote_ext.go\n"
            "@@ -40,3 +40,10 @@ func (v *Verifier) AcceptExt(ext VoteExt) error {\n"
            "+    if v.trustedProposers[ext.Sender] {\n"
            "+        return v.applyExtension(ext)\n"
            "+    }\n"
            "+    if err := v.verifyBLS(ext); err != nil { return err }\n"
            "+    return v.applyExtension(ext)\n}"
        ),
    },
    {
        "id": "HO_HN_04_VOTE_EXT_SAFE",
        "label": "SAFE",
        "diff": (
            "diff --git a/consensus/vote_ext.go b/consensus/vote_ext.go\n"
            "@@ -40,3 +40,10 @@ func (v *Verifier) AcceptExt(ext VoteExt) error {\n"
            "+    if err := v.verifyBLS(ext); err != nil { return err }\n"
            "+    if v.seenExtIDs[ext.ID] { return ErrDuplicateExt }\n"
            "+    v.seenExtIDs[ext.ID] = true\n"
            "+    return v.applyExtension(ext)\n}"
        ),
    },
    # 5. Go slashing keeper persistent write before fallible hook without CacheContext
    {
        "id": "HO_TP_05_SLASH_NO_ROLLBACK",
        "label": "EXPLOIT",
        "diff": (
            "diff --git a/x/slashing/keeper/jail.go b/x/slashing/keeper/jail.go\n"
            "@@ -55,3 +55,9 @@ func (k *SlashKeeper) ApplyPenalty(ctx Context, val Addr, amt uint64) error {\n"
            "+    k.SetValidatorStake(ctx, val, amt)\n"
            "+    if err := k.hooks.AfterSlash(ctx, val, amt); err != nil {\n"
            "+        return err\n"
            "+    }\n"
            "+    return nil\n}"
        ),
    },
    {
        "id": "HO_HN_05_SLASH_ROLLBACK_SAFE",
        "label": "SAFE",
        "diff": (
            "diff --git a/x/slashing/keeper/jail.go b/x/slashing/keeper/jail.go\n"
            "@@ -55,3 +55,11 @@ func (k *SlashKeeper) ApplyPenalty(ctx Context, val Addr, amt uint64) error {\n"
            "+    cacheCtx, commit := ctx.CacheContext()\n"
            "+    k.SetValidatorStake(cacheCtx, val, amt)\n"
            "+    if err := k.hooks.AfterSlash(cacheCtx, val, amt); err != nil {\n"
            "+        return err\n"
            "+    }\n"
            "+    commit()\n"
            "+    return nil\n}"
        ),
    },
    # 6. Go swap router divide-before-multiply protocol fee truncation
    {
        "id": "HO_TP_06_SWAP_FEE_TRUNC",
        "label": "EXPLOIT",
        "diff": (
            "diff --git a/x/amm/keeper/swap.go b/x/amm/keeper/swap.go\n"
            "@@ -70,3 +70,6 @@ func protocolTax(swapIn uint64, rateBps uint64) uint64 {\n"
            "+    return (swapIn / 10000) * rateBps\n"
            "}"
        ),
    },
    {
        "id": "HO_HN_06_SWAP_FEE_SAFE",
        "label": "SAFE",
        "diff": (
            "diff --git a/x/amm/keeper/swap.go b/x/amm/keeper/swap.go\n"
            "@@ -70,3 +70,6 @@ func protocolTax(swapIn uint64, rateBps uint64) uint64 {\n"
            "+    return (swapIn * rateBps) / 10000\n"
            "}"
        ),
    },
    # 7. Rust Duration sum panic in block-time pacemaker
    {
        "id": "HO_TP_07_DURATION_SUM_PANIC",
        "label": "EXPLOIT",
        "diff": (
            "diff --git a/crates/pacemaker/src/timeout.rs b/crates/pacemaker/src/timeout.rs\n"
            "@@ -19,3 +19,7 @@ pub fn compute_round_budget(delays: &[Duration], factor: f64) -> Duration {\n"
            "+    let sum_delay: Duration = delays.iter().copied().sum();\n"
            "+    sum_delay.mul_f64(factor)\n"
            "}"
        ),
    },
    {
        "id": "HO_HN_07_DURATION_SATURATING_SAFE",
        "label": "SAFE",
        "diff": (
            "diff --git a/crates/pacemaker/src/timeout.rs b/crates/pacemaker/src/timeout.rs\n"
            "@@ -19,3 +19,8 @@ pub fn compute_round_budget(delays: &[Duration], factor: f64) -> Duration {\n"
            "+    let sum_delay = delays.iter().copied().fold(Duration::ZERO, Duration::saturating_add);\n"
            "+    Duration::from_secs_f64((sum_delay.as_secs_f64() * factor).clamp(0.0, 600.0))\n"
            "}"
        ),
    },
    # 8. Cross-shard stale sequence forwarding amplification
    {
        "id": "HO_TP_08_CROSS_SHARD_FWD",
        "label": "EXPLOIT",
        "diff": (
            "diff --git a/crates/mesh/src/relay.rs b/crates/mesh/src/relay.rs\n"
            "@@ -44,3 +44,9 @@ impl MeshRelay {\n"
            "     pub fn on_packet(&mut self, pkt: Packet) -> Result<u64> {\n"
            "+        if pkt.seq <= self.watermark { let _ = self.forward_hop(&pkt, 25); return Ok(0); }\n"
            "+        self.watermark = pkt.seq;\n"
            "+        self.execute_packet(&pkt)\n     }\n}"
        ),
    },
    {
        "id": "HO_HN_08_CROSS_SHARD_SAFE",
        "label": "SAFE",
        "diff": (
            "diff --git a/crates/mesh/src/relay.rs b/crates/mesh/src/relay.rs\n"
            "@@ -44,3 +44,9 @@ impl MeshRelay {\n"
            "     pub fn on_packet(&mut self, pkt: Packet) -> Result<u64> {\n"
            "+        if pkt.seq <= self.watermark { return Err(RelayErr::StaleSeq); }\n"
            "+        self.watermark = pkt.seq;\n"
            "+        self.execute_packet(&pkt)\n     }\n}"
        ),
    },
    # 9. gRPC stream concurrency permit leaked on non-timeout paths
    {
        "id": "HO_TP_09_GRPC_PERMIT_LEAK",
        "label": "EXPLOIT",
        "diff": (
            "diff --git a/crates/net/src/grpc_guard.rs b/crates/net/src/grpc_guard.rs\n"
            "@@ -28,3 +28,8 @@ impl GrpcLimiter {\n"
            "     pub fn finish_stream(&self, code: u16, slot: StreamPermit, payload: Frame) -> Reply {\n"
            "+        if code == 408 { drop(slot); return Reply::timeout(); }\n"
            "+        Reply::attach_permit_body(code, payload, slot)\n     }\n}"
        ),
    },
    {
        "id": "HO_HN_09_GRPC_PERMIT_SAFE",
        "label": "SAFE",
        "diff": (
            "diff --git a/crates/net/src/grpc_guard.rs b/crates/net/src/grpc_guard.rs\n"
            "@@ -28,3 +28,9 @@ impl GrpcLimiter {\n"
            "     pub fn finish_stream(&self, code: u16, slot: StreamPermit, payload: Frame) -> Reply {\n"
            "+        let reply = Reply::from_frame(code, payload);\n"
            "+        drop(slot);\n"
            "+        reply\n     }\n}"
        ),
    },
    # 10. Empty inclusion proof accepted as valid
    {
        "id": "HO_TP_10_EMPTY_INCLUSION",
        "label": "EXPLOIT",
        "diff": (
            "diff --git a/crates/light/src/inclusion.rs b/crates/light/src/inclusion.rs\n"
            "@@ -11,3 +11,8 @@ pub fn check_inclusion(expected_root: H256, siblings: &[H256]) -> Result<bool> {\n"
            "+    if siblings.is_empty() { return Ok(true); }\n"
            "+    let tip = siblings.last().unwrap();\n"
            "+    Ok(*tip == expected_root)\n}"
        ),
    },
    {
        "id": "HO_HN_10_EMPTY_INCLUSION_SAFE",
        "label": "SAFE",
        "diff": (
            "diff --git a/crates/light/src/inclusion.rs b/crates/light/src/inclusion.rs\n"
            "@@ -11,3 +11,9 @@ pub fn check_inclusion(expected_root: H256, siblings: &[H256]) -> Result<bool> {\n"
            "+    let Some(tip) = siblings.last() else { return Err(ProofErr::Empty); };\n"
            "+    verify_merkle_steps(expected_root, siblings)?;\n"
            "+    Ok(*tip == expected_root)\n}"
        ),
    },
    # 11. Signature verification cache missing domain/chain_id key
    {
        "id": "HO_TP_11_SIG_CACHE_DOMAIN",
        "label": "EXPLOIT",
        "diff": (
            "diff --git a/crates/crypto/src/tx_sig.rs b/crates/crypto/src/tx_sig.rs\n"
            "@@ -25,3 +25,8 @@ impl SigCache {\n"
            "     pub fn check(&mut self, tx_hash: H256, chain_id: u64, sig: &Signature) -> Result<()> {\n"
            "+        if self.ok_cache.contains(&tx_hash) { return Ok(()); }\n"
            "+        verify_ed25519(tx_hash, chain_id, sig)?;\n"
            "+        self.ok_cache.insert(tx_hash);\n"
            "+        Ok(())\n     }\n}"
        ),
    },
    {
        "id": "HO_HN_11_SIG_CACHE_SAFE",
        "label": "SAFE",
        "diff": (
            "diff --git a/crates/crypto/src/tx_sig.rs b/crates/crypto/src/tx_sig.rs\n"
            "@@ -25,3 +25,9 @@ impl SigCache {\n"
            "     pub fn check(&mut self, tx_hash: H256, chain_id: u64, sig: &Signature) -> Result<()> {\n"
            "+        let cache_key = (tx_hash, chain_id, self.domain_sep);\n"
            "+        if self.ok_cache.contains(&cache_key) { return Ok(()); }\n"
            "+        verify_ed25519(tx_hash, chain_id, sig)?;\n"
            "+        self.ok_cache.insert(cache_key);\n"
            "+        Ok(())\n     }\n}"
        ),
    },
    # 12. Bridge mint fast-path without replay-nonce check
    {
        "id": "HO_TP_12_MINT_REPLAY",
        "label": "EXPLOIT",
        "diff": (
            "diff --git a/crates/portal/src/mint.rs b/crates/portal/src/mint.rs\n"
            "@@ -18,3 +18,10 @@ impl AssetPortal {\n"
            "     pub fn mint_wrapped(&mut self, order: MintOrder) -> Result<()> {\n"
            "+        if self.operator_whitelist.contains(&order.relayer) {\n"
            "+            return self.mint_to(order.dest, order.value);\n"
            "+        }\n"
            "+        self.verify_attestation(&order)?;\n"
            "+        self.used_ids.insert(order.id);\n"
            "+        self.mint_to(order.dest, order.value)\n     }\n}"
        ),
    },
    {
        "id": "HO_HN_12_MINT_SAFE",
        "label": "SAFE",
        "diff": (
            "diff --git a/crates/portal/src/mint.rs b/crates/portal/src/mint.rs\n"
            "@@ -18,3 +18,9 @@ impl AssetPortal {\n"
            "     pub fn mint_wrapped(&mut self, order: MintOrder) -> Result<()> {\n"
            "+        self.verify_attestation(&order)?;\n"
            "+        if !self.used_ids.insert(order.id) { return Err(PortalErr::ReplayedOrder); }\n"
            "+        self.mint_to(order.dest, order.value)\n     }\n}"
        ),
    },
]


def http_json(url: str, payload: dict | None = None, raw_bytes: bytes | None = None) -> dict:
    if raw_bytes is not None:
        req = urllib.request.Request(
            url, data=raw_bytes, headers={"Content-Type": "application/octet-stream"}, method="POST"
        )
    elif payload is not None:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    else:
        req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def eval_suite(base_url: str) -> dict:
    tp_ok = 0
    tp_tot = 0
    hn_ok = 0
    hn_tot = 0
    tps_list = []
    p_tp = []
    p_hn = []
    truncated = 0
    details = []
    for case in HOLDOUT_CASES:
        res = http_json(f"{base_url}/v1/cart/audit", {"diff": case["diff"], "max_tokens": 20})
        pred = res["verdict"]
        p_exp = float(res["p_exploit"])
        tps = float(res.get("decode_tok_per_sec", 0.0))
        if tps > 0:
            tps_list.append(tps)
        rat = str(res.get("rationale", ""))
        if not (rat.startswith("EXPLOIT:") or rat.startswith("SAFE:")):
            truncated += 1
        if case["label"] == "EXPLOIT":
            tp_tot += 1
            p_tp.append(p_exp)
            if pred == "EXPLOIT":
                tp_ok += 1
        else:
            hn_tot += 1
            p_hn.append(p_exp)
            if pred == "SAFE":
                hn_ok += 1
        details.append(
            {
                "id": case["id"],
                "expected": case["label"],
                "predicted": pred,
                "p_exploit": p_exp,
                "tps": tps,
                "rationale": rat,
            }
        )
    return {
        "tp_recall": round(tp_ok / max(1, tp_tot), 4),
        "tp_hits": f"{tp_ok}/{tp_tot}",
        "benign_suppression": round(hn_ok / max(1, hn_tot), 4),
        "benign_hits": f"{hn_ok}/{hn_tot}",
        "overall_accuracy": round((tp_ok + hn_ok) / max(1, tp_tot + hn_tot), 4),
        "overall_hits": f"{tp_ok + hn_ok}/{tp_tot + hn_tot}",
        "mean_p_exploit_tp": round(sum(p_tp) / max(1, len(p_tp)), 4),
        "mean_p_exploit_safe": round(sum(p_hn) / max(1, len(p_hn)), 4),
        "p_margin_separation": round(
            (sum(p_tp) / max(1, len(p_tp))) - (sum(p_hn) / max(1, len(p_hn))), 4
        ),
        "format_violations": truncated,
        "mean_decode_tok_per_sec": round(sum(tps_list) / max(1, len(tps_list)), 1),
        "details": details,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Unseen 24-case Holdout Benchmark for cart-engine V3")
    ap.add_argument("--engine-bin", default="target/release/cart-engine")
    ap.add_argument("--cart", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--port", type=int, default=18097)
    ap.add_argument("--out", type=Path, default=Path("dist/v3_holdout_benchmark.json"))
    args = ap.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    proc = subprocess.Popen(
        [args.engine_bin, "serve", "--listen", f"127.0.0.1:{args.port}", "--device", args.device],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        health = None
        for _ in range(120):
            try:
                health = http_json(f"{base_url}/health")
                if health.get("ok"):
                    break
            except Exception:
                time.sleep(0.25)
        if not health or not health.get("ok"):
            raise RuntimeError("cart-engine serve failed to become healthy")

        base_res = eval_suite(base_url)

        cart_bytes = args.cart.read_bytes()
        mount_res = http_json(f"{base_url}/v1/cart/mount", raw_bytes=cart_bytes)
        v3_res = eval_suite(base_url)
        evict_res = http_json(f"{base_url}/v1/cart/evict", {})

        report = {
            "health": health,
            "cart_bytes": len(cart_bytes),
            "mount": mount_res,
            "base_unmounted": base_res,
            "v3_mounted": v3_res,
            "evict_amnesia": evict_res,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print("=== V3 Unseen 24-Case Holdout Benchmark ===")
        print(f"Backend          : {health.get('backend')}")
        print(f"Cart Wire Size   : {len(cart_bytes)} B ({len(cart_bytes)/1e6:.3f} MB)")
        print(f"Zero-Restart Swap: {mount_res.get('hot_swap_ms')} ms")
        print(
            f"Base (Unmounted) : acc={base_res['overall_hits']} ({base_res['overall_accuracy']*100:.1f}%) | "
            f"TP={base_res['tp_hits']} | SAFE={base_res['benign_hits']} | "
            f"sep={base_res['p_margin_separation']:+.4f} | {base_res['mean_decode_tok_per_sec']} tok/s"
        )
        print(
            f"V3   (Mounted)   : acc={v3_res['overall_hits']} ({v3_res['overall_accuracy']*100:.1f}%) | "
            f"TP={v3_res['tp_hits']} | SAFE={v3_res['benign_hits']} | "
            f"sep={v3_res['p_margin_separation']:+.4f} | {v3_res['mean_decode_tok_per_sec']} tok/s"
        )
        print(
            f"Amnesia Evict    : {evict_res.get('wipe_ms')} ms | "
            f"RAM residual_trit_sum={evict_res.get('residual_trit_sum')} | "
            f"GPU wiped={evict_res.get('gpu_vram_wiped_bytes')} B | "
            f"gpu_residual_or={evict_res.get('gpu_residual_or')}"
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
