"""Stage 1b (Hypothesis H1): Full-Rank 20K-Token H_128 + Hessian GPTQ + Proximal Domino W_down
+ Stable PV-Tuning on real Qwen/Qwen3.5-2B layers [0, 11, 22].

All 5 primary methods are strictly 1-Plane g=128 (1.6625 bpw, T in {-1, 0, +1} verified):
  M0:          Unrotated 1-Plane g=128 PTQ
  M1:          + Online Hadamard H_128 PTQ (0 training)
  M2:          + H_128 + Full-Rank 20K Hessian GPTQ-Ternary
  M2_Domino:   + H_128 + GPTQ + Proximal Ridge Domino W_down (N~20K >> 6144)
  M3a_Scale:   M2_Domino-init Scale-Only PV-Refine (trits FROZEN, zero overfit)
  M3b_PVFlip:  M2_Domino-init Micro-LR PV Trit-Flip (lr_w=3e-5 + L2 anchor)
Plus 1 reference:
  Ref_2P:      2-Plane 3:1 + H_128 + GPTQ (3.2625 bpw, 100% zero-multiply)
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

transformers.logging.set_verbosity_error()

sys.path.insert(0, "/home/jinhyeok/.gemini/antigravity/scratch/ternary-stream-os/src")
from ternary_os.datasets import GENERAL_KO_DISTILL_TEXTS, HELD_OUT_PPL_TEXTS  # noqa: E402

MODEL_ID = "Qwen/Qwen3.5-2B"
TARGET_LAYERS = [0, 11, 22]
GROUP_SIZE = 128
REPO_ROOT = Path("/home/jinhyeok/mvp-lab/pr-guard")

VAL_EXTRA_DOCS: List[str] = [
    '''class TokenBucket:
    def __init__(self, capacity: float, refill_rate: float) -> None:
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = capacity
        self.last_ts = 0.0

    def allow(self, now: float, cost: float) -> bool:
        elapsed = max(0.0, now - self.last_ts)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_ts = now
        if self.tokens + 1e-12 >= cost:
            self.tokens -= cost
            return True
        return False

def matrix_rotate_90(mat: list[list[int]]) -> list[list[int]]:
    n = len(mat)
    return [[mat[n - 1 - r][c] for r in range(n)] for c in range(n)]
''',
    '''In cryptographic key management, hardware-enforced memory zeroization guarantees that ephemeral domain adapters leave zero residual state after a verification pass completes. On modern GPUs, cache-bypassing global loads confirm that every byte of the wiped VRAM slab reads back as zero across all streaming multiprocessors without restarting the inference daemon.
''',
    '''로컬 12GB GPU 환경에서 35B 이상의 대형 MoE 모델을 실행할 때는 활성 전문가 라우팅 패턴의 지프(Zipf) 분포를 활용해 핵심 전문가 캐시 히트율을 극대화해야 한다. 동시에 어텐션 코어의 극단적 이상치를 보존하지 않으면 장문 추론 과정에서 괄호 누락이나 반복 루프가 발생하므로, 이상치 무손실 균형 삼진 분해가 핵심적이다.
''',
]


def build_train_docs() -> List[str]:
    """Gather ~20K+ real diverse tokens from local repo source + Korean distill corpus (100% disjoint from val)."""
    docs: List[str] = list(GENERAL_KO_DISTILL_TEXTS)
    patterns = [
        "crates/cart-core/src/*.rs",
        "crates/cart-engine/src/*.rs",
        "crates/cart-cli/src/*.rs",
        "internal/**/*.go",
        "README.md",
        "scripts/cart_bake_12gb.py",
    ]
    for pat in patterns:
        for p in sorted(REPO_ROOT.glob(pat)):
            if p.is_file():
                txt = p.read_text(encoding="utf-8", errors="ignore")
                # Slice into ~2400-char chunks (~600-800 tokens each)
                for i in range(0, min(len(txt), 12000), 2400):
                    chunk = txt[i : i + 2400].strip()
                    if len(chunk) >= 200:
                        docs.append(chunk)
    return docs


def hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    sz = 1
    while sz < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        sz *= 2
    return h / math.sqrt(n)


def apply_hadamard(x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    g = H.shape[0]
    orig = x.shape
    return torch.matmul(x.reshape(-1, orig[-1] // g, g), H).reshape(orig)


def snr_cos(ref: torch.Tensor, est: torch.Tensor) -> Tuple[float, float]:
    r = ref.reshape(-1).float()
    e = est.reshape(-1).float()
    mse = (r - e).pow(2).mean().item()
    sig = r.pow(2).mean().item()
    snr = 10.0 * math.log10(max(sig, 1e-12) / max(mse, 1e-12))
    cos = F.cosine_similarity(r.unsqueeze(0), e.unsqueeze(0)).item()
    return round(snr, 3), round(cos, 5)


@torch.no_grad()
def quant_1plane_ptq(W: torch.Tensor, g: int = 128, iters: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    out_f, in_f = W.shape
    x = W.float().reshape(out_f, in_f // g, g)
    ax = x.abs()
    a = ax.mean(dim=-1, keepdim=True).clamp(min=1e-8)
    for _ in range(iters):
        t = torch.where(ax > 0.5 * a, torch.sign(x), torch.zeros_like(x))
        nz = (t != 0).float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        a = ((ax * (t != 0)).sum(dim=-1, keepdim=True) / nz).clamp(min=1e-8)
    a_f16 = a.squeeze(-1).to(torch.float16)
    t = torch.where(ax > 0.5 * a_f16.float().unsqueeze(-1), torch.sign(x), torch.zeros_like(x)).to(torch.int8)
    return t.reshape(out_f, in_f), a_f16


def dequant_1plane(t_i8: torch.Tensor, a_f16: torch.Tensor, g: int = 128) -> torch.Tensor:
    out_f, in_f = t_i8.shape
    return (t_i8.float().reshape(out_f, in_f // g, g) * a_f16.float().unsqueeze(-1)).reshape(out_f, in_f)


@torch.no_grad()
def quant_gptq_ternary(
    W: torch.Tensor, X: torch.Tensor, g: int = 128, planes: int = 1, damp_ratio: float = 0.01
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Hessian-weighted blockwise GPTQ-Ternary (1-Plane {-1,0,+1} or 2-Plane 3:1 {-4..+4})."""
    out_f, in_f = W.shape
    dev = W.device
    # Accumulate H = X^T X / N in chunks to keep VRAM tiny
    H = torch.zeros((in_f, in_f), dtype=torch.float32, device=dev)
    N = X.shape[0]
    for i0 in range(0, N, 2048):
        xb = X[i0 : i0 + 2048].to(dev, dtype=torch.float32)
        H.addmm_(xb.T, xb)
    H /= max(1, N)
    damp = damp_ratio * H.diagonal().mean().clamp(min=1e-6)
    H.diagonal().add_(damp)

    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    Wc = W.float().clone()
    Q_out = torch.empty((out_f, in_f), dtype=torch.int8, device=dev)
    A_out = torch.empty((out_f, in_f // g), dtype=torch.float16, device=dev)

    for b0 in range(0, in_f, g):
        b1 = b0 + g
        W_blk = Wc[:, b0:b1].clone()
        Hinv_blk = Hinv[b0:b1, b0:b1]
        if planes == 1:
            ax = W_blk.abs()
            a = ax.mean(dim=-1, keepdim=True).clamp(min=1e-8)
            for _ in range(3):
                t = torch.where(ax > 0.5 * a, torch.sign(W_blk), torch.zeros_like(W_blk))
                nz = (t != 0).float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                a = ((ax * (t != 0)).sum(dim=-1, keepdim=True) / nz).clamp(min=1e-8)
        else:
            a = (W_blk.abs().amax(dim=-1, keepdim=True) / 4.0).clamp(min=1e-8)
            for _ in range(4):
                q = torch.round(W_blk / a).clamp(-4, 4)
                a = ((W_blk * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1.0)).clamp(min=1e-8)
        a_f16 = a.squeeze(-1).to(torch.float16)
        a_f32 = a_f16.float().unsqueeze(-1).clamp(min=1e-8)
        A_out[:, b0 // g] = a_f16

        Err = torch.zeros_like(W_blk)
        for i in range(g):
            w_col = W_blk[:, i : i + 1]
            if planes == 1:
                q_int = torch.where(w_col.abs() > 0.5 * a_f32, torch.sign(w_col), torch.zeros_like(w_col))
            else:
                q_int = torch.round(w_col / a_f32).clamp(-4, 4)
            Q_out[:, b0 + i] = q_int.squeeze(-1).to(torch.int8)
            err_col = (w_col - q_int * a_f32) / Hinv_blk[i, i].clamp(min=1e-6)
            Err[:, i : i + 1] = err_col
            if i + 1 < g:
                W_blk[:, i + 1 :] -= err_col @ Hinv_blk[i : i + 1, i + 1 :]
        if b1 < in_f:
            Wc[:, b1:] -= Err @ Hinv[b0:b1, b1:]
    return Q_out, A_out


@torch.no_grad()
def compute_proximal_domino_wd(
    Wd_orig: torch.Tensor,
    X_tr_r_cpu: torch.Tensor,
    Y_tr_cpu: torch.Tensor,
    qWg: torch.Tensor,
    qWu: torch.Tensor,
    H_had: torch.Tensor,
    lam_ratio: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Proximal Ridge Domino target Wd* = (Y^T H_s + lam Wd)(H_s^T H_s + lam I)^-1 in chunks,
    and simultaneously return H_s_rot^T H_s_rot / N for exact GPTQ quantization of Wd*."""
    dev = Wd_orig.device
    out_f, mid_f = Wd_orig.shape  # [2048, 6144]
    gram = torch.zeros((mid_f, mid_f), dtype=torch.float32, device=dev)
    rhs = torch.zeros((mid_f, out_f), dtype=torch.float32, device=dev)
    N = X_tr_r_cpu.shape[0]
    for i0 in range(0, N, 1024):
        xb = X_tr_r_cpu[i0 : i0 + 1024].to(dev, dtype=torch.float32)
        yb = Y_tr_cpu[i0 : i0 + 1024].to(dev, dtype=torch.float32)
        hs = F.silu(F.linear(xb, qWg)) * F.linear(xb, qWu)
        gram.addmm_(hs.T, hs)
        rhs.addmm_(hs.T, yb)
    gram /= max(1, N)
    rhs /= max(1, N)
    lam = lam_ratio * gram.diagonal().mean().clamp(min=1e-6)
    # Solve (gram + lam I) Wd*^T = rhs + lam Wd_orig^T
    A = gram.clone()
    A.diagonal().add_(lam)
    B = rhs + lam * Wd_orig.float().T
    Wd_star = torch.linalg.solve(A, B).T  # [out_f, mid_f]
    # Also compute rotated H_down = H_had^T gram H_had (exact, 0 extra passes!)
    # Apply blockwise H_had on both sides of gram: reshape [mid//g, g, mid//g, g]
    # Even simpler: return Wd_star and let quant_gptq_ternary compute H on H_s_rot in chunks
    return Wd_star, gram


class PVLinear1P(nn.Module):
    """Initialized directly from GPTQ/Domino trits & scales for stable Phase A (scale-only) & Phase B (micro-LR flip)."""

    def __init__(self, t_init: torch.Tensor, a_init: torch.Tensor, W_ref_rot: torch.Tensor, g: int = 128) -> None:
        super().__init__()
        self.out_f, self.in_f = t_init.shape
        self.g = g
        self.register_buffer("t_frozen", t_init.clone())
        # Initialize latent w_lat at exact quantized values (or slight blend toward W_ref_rot)
        w_q = dequant_1plane(t_init, a_init, g)
        self.register_buffer("w_anchor", w_q.clone())
        self.w_lat = nn.Parameter(w_q.clone())
        self.alpha = nn.Parameter(a_init.float().clone().clamp(min=1e-6))

    def forward_scale_only(self, x_rot: torch.Tensor) -> torch.Tensor:
        w = (self.t_frozen.float().reshape(self.out_f, self.in_f // self.g, self.g) * self.alpha.abs().clamp(min=1e-6).unsqueeze(-1)).reshape(self.out_f, self.in_f)
        return F.linear(x_rot, w)

    def forward_ste(self, x_rot: torch.Tensor) -> torch.Tensor:
        w = self.w_lat.reshape(self.out_f, self.in_f // self.g, self.g)
        a = self.alpha.abs().clamp(min=1e-6).unsqueeze(-1)
        u = w / a
        q = torch.round(u).clamp(-1.0, 1.0)
        q_ste = u + (q - u).detach()
        w_eff = (q_ste * a).reshape(self.out_f, self.in_f)
        return F.linear(x_rot, w_eff)

    @torch.no_grad()
    def freeze_scale_only(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.t_frozen.clone(), self.alpha.abs().clamp(min=1e-6).to(torch.float16)

    @torch.no_grad()
    def freeze_ste(self) -> Tuple[torch.Tensor, torch.Tensor]:
        w = self.w_lat.reshape(self.out_f, self.in_f // self.g, self.g)
        a_f16 = self.alpha.abs().clamp(min=1e-6).to(torch.float16)
        t = torch.round(w / a_f16.float().unsqueeze(-1)).clamp(-1.0, 1.0).to(torch.int8)
        assert set(t.unique().tolist()) <= {-1, 0, 1}
        return t.reshape(self.out_f, self.in_f), a_f16


def run_stable_pv_tuning(
    fg_init: Tuple[torch.Tensor, torch.Tensor],
    fu_init: Tuple[torch.Tensor, torch.Tensor],
    fd_init: Tuple[torch.Tensor, torch.Tensor],
    Wg_r: torch.Tensor,
    Wu_r: torch.Tensor,
    Wd_r: torch.Tensor,
    X_tr_r_cpu: torch.Tensor,
    Y_tr_cpu: torch.Tensor,
    H: torch.Tensor,
) -> Tuple[
    Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
]:
    dev = Wg_r.device
    gm = PVLinear1P(*fg_init, Wg_r, GROUP_SIZE).to(dev)
    um = PVLinear1P(*fu_init, Wu_r, GROUP_SIZE).to(dev)
    dm = PVLinear1P(*fd_init, Wd_r, GROUP_SIZE).to(dev)

    N = X_tr_r_cpu.shape[0]
    gen = torch.Generator()
    gen.manual_seed(42)

    # Phase A: Scale-Only PV-Refine (60 steps, batch=1024, trits 100% FROZEN)
    opt_a = torch.optim.AdamW([gm.alpha, um.alpha, dm.alpha], lr=2e-3, weight_decay=0.0)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=60, eta_min=2e-4)
    for _ in range(60):
        idx = torch.randint(0, N, (min(1024, N),), generator=gen)
        xb = X_tr_r_cpu[idx].to(dev, dtype=torch.float32)
        yb = Y_tr_cpu[idx].to(dev, dtype=torch.float32)
        hs = F.silu(gm.forward_scale_only(xb)) * um.forward_scale_only(xb)
        ys = dm.forward_scale_only(apply_hadamard(hs, H))
        loss = F.mse_loss(ys, yb)
        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        opt_a.step()
        sched_a.step()
    m3a = (gm.freeze_scale_only(), um.freeze_scale_only(), dm.freeze_scale_only())

    # Sync w_lat to updated scales before Phase B
    with torch.no_grad():
        for m in (gm, um, dm):
            m.w_lat.copy_(dequant_1plane(m.t_frozen, m.alpha.abs().clamp(min=1e-6).to(torch.float16), GROUP_SIZE))
            m.w_anchor.copy_(m.w_lat)

    # Phase B: Micro-LR PV Trit-Flip (80 steps, lr_w=3e-5, lr_a=5e-4, L2 anchor)
    opt_b = torch.optim.AdamW(
        [
            {"params": [gm.w_lat, um.w_lat, dm.w_lat], "lr": 3e-5, "weight_decay": 0.0},
            {"params": [gm.alpha, um.alpha, dm.alpha], "lr": 5e-4, "weight_decay": 0.0},
        ]
    )
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=80, eta_min=5e-6)
    for _ in range(80):
        idx = torch.randint(0, N, (min(1024, N),), generator=gen)
        xb = X_tr_r_cpu[idx].to(dev, dtype=torch.float32)
        yb = Y_tr_cpu[idx].to(dev, dtype=torch.float32)
        hs = F.silu(gm.forward_ste(xb)) * um.forward_ste(xb)
        ys = dm.forward_ste(apply_hadamard(hs, H))
        reg = sum((m.w_lat - m.w_anchor).pow(2).mean() for m in (gm, um, dm))
        loss = F.mse_loss(ys, yb) + 1e-3 * reg
        opt_b.zero_grad(set_to_none=True)
        loss.backward()
        opt_b.step()
        sched_b.step()
    m3b = (gm.freeze_ste(), um.freeze_ste(), dm.freeze_ste())
    return m3a, m3b


def eval_swiglu(
    fg: Tuple[torch.Tensor, torch.Tensor],
    fu: Tuple[torch.Tensor, torch.Tensor],
    fd: Tuple[torch.Tensor, torch.Tensor],
    X_val: torch.Tensor,
    Y_val: torch.Tensor,
    H: torch.Tensor | None,
    planes: int = 1,
) -> Tuple[float, float]:
    with torch.no_grad():
        allowed = {-1, 0, 1} if planes == 1 else {-4, -3, -2, -1, 0, 1, 2, 3, 4}
        for t, _ in (fg, fu, fd):
            assert set(t.unique().tolist()) <= allowed
        qWg = dequant_1plane(*fg, GROUP_SIZE)
        qWu = dequant_1plane(*fu, GROUP_SIZE)
        qWd = dequant_1plane(*fd, GROUP_SIZE)
        xv = apply_hadamard(X_val.float(), H) if H is not None else X_val.float()
        hv = F.silu(F.linear(xv, qWg)) * F.linear(xv, qWu)
        hv_in = apply_hadamard(hv, H) if H is not None else hv
        yv = F.linear(hv_in, qWd)
        return snr_cos(Y_val, yv)


def main() -> None:
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    train_docs = build_train_docs()
    val_docs = list(VAL_EXTRA_DOCS) + list(HELD_OUT_PPL_TEXTS)
    print(f"=== Stage 1b (H1): Loading {MODEL_ID} ({len(train_docs)} train docs, {len(val_docs)} UNSEEN val docs) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=True, dtype=torch.bfloat16).to(dev)
    model.eval()

    def harvest(docs: List[str], max_tokens_cap: int = 22000) -> Dict[int, torch.Tensor]:
        buf: Dict[int, List[torch.Tensor]] = {l: [] for l in TARGET_LAYERS}
        handles = []
        for l in TARGET_LAYERS:
            def _make_hook(li: int):
                def _hook(_mod, inp, _out):
                    buf[li].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float16).cpu())
                return _hook
            handles.append(model.model.layers[l].mlp.register_forward_hook(_make_hook(l)))
        seen = 0
        with torch.no_grad():
            for d in docs:
                enc = tok(d, return_tensors="pt", truncation=True, max_length=768).to(dev)
                n_tok = int(enc["input_ids"].shape[1])
                if n_tok < 8:
                    continue
                _ = model(**enc, use_cache=False)
                seen += n_tok
                if seen >= max_tokens_cap:
                    break
        for h in handles:
            h.remove()
        return {l: torch.cat(buf[l], dim=0) for l in TARGET_LAYERS}

    X_train_map = harvest(train_docs, max_tokens_cap=22000)
    X_val_map = harvest(val_docs, max_tokens_cap=4000)
    print(
        f"Harvested real token activations in {time.perf_counter()-t0:.1f}s | "
        f"X_train={X_train_map[0].shape[0]} tokens, UNSEEN X_val={X_val_map[0].shape[0]} tokens",
        flush=True,
    )

    weights: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for l in TARGET_LAYERS:
        mlp = model.model.layers[l].mlp
        weights[l] = (
            mlp.gate_proj.weight.detach().cpu(),
            mlp.up_proj.weight.detach().cpu(),
            mlp.down_proj.weight.detach().cpu(),
        )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    H = hadamard_matrix(GROUP_SIZE, dev)
    methods = ["M0_ptq", "M1_h128", "M2_gptq", "M2_domino", "M3a_scale", "M3b_pvflip", "Ref_2P"]
    agg_snr: Dict[str, List[float]] = {m: [] for m in methods}
    agg_cos: Dict[str, List[float]] = {m: [] for m in methods}
    layers_out: Dict[str, dict] = {}

    for l in TARGET_LAYERS:
        Wg, Wu, Wd = (w.to(dev).float() for w in weights[l])
        X_tr_cpu = X_train_map[l]  # [N, 2048] fp16 on CPU
        X_va = X_val_map[l].to(dev, dtype=torch.float32)

        # Precompute Teacher Y_tr (CPU fp16) & rotated X_tr_r (CPU fp16) in chunks
        N_tr = X_tr_cpu.shape[0]
        X_tr_r_chunks, Y_tr_chunks = [], []
        with torch.no_grad():
            for i0 in range(0, N_tr, 1024):
                xb = X_tr_cpu[i0 : i0 + 1024].to(dev, dtype=torch.float32)
                X_tr_r_chunks.append(apply_hadamard(xb, H).to(torch.float16).cpu())
                yb = F.linear(F.silu(F.linear(xb, Wg)) * F.linear(xb, Wu), Wd)
                Y_tr_chunks.append(yb.to(torch.float16).cpu())
            Y_va = F.linear(F.silu(F.linear(X_va, Wg)) * F.linear(X_va, Wu), Wd)
        X_tr_r_cpu = torch.cat(X_tr_r_chunks, dim=0)
        Y_tr_cpu = torch.cat(Y_tr_chunks, dim=0)

        Wg_r, Wu_r, Wd_r = apply_hadamard(Wg, H), apply_hadamard(Wu, H), apply_hadamard(Wd, H)

        # M0: Unrotated 1P PTQ
        r0 = eval_swiglu(quant_1plane_ptq(Wg), quant_1plane_ptq(Wu), quant_1plane_ptq(Wd), X_va, Y_va, None)
        # M1: +H128 1P PTQ
        r1 = eval_swiglu(quant_1plane_ptq(Wg_r), quant_1plane_ptq(Wu_r), quant_1plane_ptq(Wd_r), X_va, Y_va, H)
        # M2: +H128 + Full-Rank 20K GPTQ
        fg2 = quant_gptq_ternary(Wg_r, X_tr_r_cpu, GROUP_SIZE, planes=1)
        fu2 = quant_gptq_ternary(Wu_r, X_tr_r_cpu, GROUP_SIZE, planes=1)
        qWg2, qWu2 = dequant_1plane(*fg2, GROUP_SIZE), dequant_1plane(*fu2, GROUP_SIZE)
        # Compute student-drifted H_s_rot on CPU in chunks for W_down GPTQ
        Hs_r_chunks = []
        with torch.no_grad():
            for i0 in range(0, N_tr, 1024):
                xb = X_tr_r_cpu[i0 : i0 + 1024].to(dev, dtype=torch.float32)
                hs = F.silu(F.linear(xb, qWg2)) * F.linear(xb, qWu2)
                Hs_r_chunks.append(apply_hadamard(hs, H).to(torch.float16).cpu())
        Hs_r_cpu = torch.cat(Hs_r_chunks, dim=0)
        fd2 = quant_gptq_ternary(Wd_r, Hs_r_cpu, GROUP_SIZE, planes=1)
        r2 = eval_swiglu(fg2, fu2, fd2, X_va, Y_va, H)

        # M2_domino: Proximal Ridge Domino W_down* -> GPTQ
        Wd_star, _ = compute_proximal_domino_wd(Wd, X_tr_r_cpu, Y_tr_cpu, qWg2, qWu2, H, lam_ratio=0.05)
        fd_dom = quant_gptq_ternary(apply_hadamard(Wd_star, H), Hs_r_cpu, GROUP_SIZE, planes=1)
        r_dom = eval_swiglu(fg2, fu2, fd_dom, X_va, Y_va, H)

        # M3a (Scale-Only) & M3b (Micro-LR PV Trit-Flip) initialized from M2_domino
        m3a_pack, m3b_pack = run_stable_pv_tuning(
            fg2, fu2, fd_dom, Wg_r, Wu_r, apply_hadamard(Wd_star, H), X_tr_r_cpu, Y_tr_cpu, H
        )
        r3a = eval_swiglu(*m3a_pack, X_va, Y_va, H)
        r3b = eval_swiglu(*m3b_pack, X_va, Y_va, H)

        # Ref_2P: 2-Plane 3:1 + H128 + GPTQ (3.2625 bpw)
        fg_2p = quant_gptq_ternary(Wg_r, X_tr_r_cpu, GROUP_SIZE, planes=2)
        fu_2p = quant_gptq_ternary(Wu_r, X_tr_r_cpu, GROUP_SIZE, planes=2)
        qWg_2p, qWu_2p = dequant_1plane(*fg_2p, GROUP_SIZE), dequant_1plane(*fu_2p, GROUP_SIZE)
        Hs2p_chunks = []
        with torch.no_grad():
            for i0 in range(0, N_tr, 1024):
                xb = X_tr_r_cpu[i0 : i0 + 1024].to(dev, dtype=torch.float32)
                hs = F.silu(F.linear(xb, qWg_2p)) * F.linear(xb, qWu_2p)
                Hs2p_chunks.append(apply_hadamard(hs, H).to(torch.float16).cpu())
        fd_2p = quant_gptq_ternary(Wd_r, torch.cat(Hs2p_chunks, dim=0), GROUP_SIZE, planes=2)
        r_2p = eval_swiglu(fg_2p, fu_2p, fd_2p, X_va, Y_va, H, planes=2)

        row_res = dict(zip(methods, [r0, r1, r2, r_dom, r3a, r3b, r_2p]))
        for m in methods:
            agg_snr[m].append(row_res[m][0])
            agg_cos[m].append(row_res[m][1])
        layers_out[f"layer_{l}"] = {m: {"val_snr_db": row_res[m][0], "val_cos": row_res[m][1]} for m in methods}
        print(
            f"  L{l:02d} | M0={r0[0]:5.2f} | M1={r1[0]:5.2f} | M2={r2[0]:5.2f} | "
            f"M2+Dom={r_dom[0]:5.2f} | M3a_Sc={r3a[0]:5.2f} | M3b_PV={r3b[0]:5.2f} ({r3b[1]:.4f}) | "
            f"Ref_2P={r_2p[0]:5.2f} ({r_2p[1]:.4f})",
            flush=True,
        )
        del Wg, Wu, Wd, X_va, Y_va, X_tr_r_cpu, Y_tr_cpu, Hs_r_cpu
        torch.cuda.empty_cache()

    peak_vram = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)
    means = {m: {"snr_db": round(sum(agg_snr[m]) / len(TARGET_LAYERS), 3), "cos": round(sum(agg_cos[m]) / len(TARGET_LAYERS), 5)} for m in methods}
    p1_methods = ["M0_ptq", "M1_h128", "M2_gptq", "M2_domino", "M3a_scale", "M3b_pvflip"]
    best_1p = max(p1_methods, key=lambda m: means[m]["snr_db"])
    g1b_pass = means[best_1p]["snr_db"] >= 8.5 and means[best_1p]["cos"] >= 0.925

    summary = {
        "model": MODEL_ID,
        "train_tokens": int(X_train_map[0].shape[0]),
        "val_tokens": int(X_val_map[0].shape[0]),
        "peak_1block_vram_gib": peak_vram,
        "means": means,
        "best_1plane_method": best_1p,
        "best_1plane_snr_db": means[best_1p]["snr_db"],
        "best_1plane_cos": means[best_1p]["cos"],
        "gate_g1b_pass": g1b_pass,
        "layers": layers_out,
    }
    out = REPO_ROOT / "dist" / "h1_swiglu_wall.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n=== STAGE 1b SUMMARY (20K train tokens, {X_val_map[0].shape[0]} UNSEEN val tokens) ===\n"
        + "\n".join(f"  {m:12s}: SNR={means[m]['snr_db']:6.2f} dB | cos={means[m]['cos']:.5f}" for m in methods)
        + f"\n  BEST 1-Plane (1.6625 bpw): {best_1p} -> {means[best_1p]['snr_db']:.2f} dB (cos={means[best_1p]['cos']:.5f})\n"
        + f"  Peak 1-block VRAM: {peak_vram} GiB | GATE G1b (>=8.5 dB & cos>=0.925): {'PASS' if g1b_pass else 'FAIL'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
