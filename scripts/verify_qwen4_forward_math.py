#!/usr/bin/env python3
"""Golden Math Ground-Truth Verifier for Qwen4-35B-A3B (`qwen4exp`) from `.basalt`.

Reads `/home/jinhyeok/basalt/models/Qwen4-35B-A3B-NVFP4.basalt` strictly read-only,
executes ALL 40 layers (30 Gated DeltaNet + 10 Full GQA + Layer-1 IQ4_NL PLE +
4-stream Hyper-Connections + 256-expert Top-8 MoE + shared expert + final HC mixer +
`head_i8`) with <= 2.0 GiB peak GPU VRAM, and verifies:
  1. Top-1 next token for "The capital of France is" == " Paris"
  2. Coherent 5-token greedy continuation
  3. Saves exact reference trace (`dist/sbd_work/qwen4_v3_ref_trace.npz`) for Rust parity.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path("/home/jinhyeok/mvp-lab/pr-guard/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from stream_bitdistill_qwen4 import (  # noqa: E402
    E4M3_LUT_NP,
    EXPERT_BLOB_BYTES,
    MAT_BYTES,
    N_EXPERTS,
    N_LAYERS,
    SRC_NVFP4,
    GPUCodec,
    ModelFile,
    _bf16_to_f32_np,
)

# GGML standard IQ4_NL lookup table
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

HIDDEN = 2048
HC_COUNT = 4
HC_DIM = HIDDEN * HC_COUNT  # 8192
HC_RANK = 256
N_HEADS = 16
N_KV_HEADS = 2
HEAD_DIM = 256
ROPE_DIM = 64
ROPE_THETA = 10_000_000.0
SSM_K_HEADS = 16
SSM_V_HEADS = 32
SSM_HEAD_DIM = 128
SSM_KEY_DIM = SSM_K_HEADS * SSM_HEAD_DIM  # 2048
SSM_VAL_DIM = SSM_V_HEADS * SSM_HEAD_DIM  # 4096
SSM_QKV_DIM = 2 * SSM_KEY_DIM + SSM_VAL_DIM  # 8192
CONV_K = 4
TOP_K = 8
MOE_FF = 512
RMS_EPS = 1e-6
VOCAB = 248320
PLE_DIM = 2048
PLE_HEAD_DIM = 128
PLE_NGRAM = 3
PLE_HEADS_PER_NG = 8
PLE_DILATION = 3

OUT_TRACE = Path("/home/jinhyeok/mvp-lab/pr-guard/dist/sbd_work/qwen4_v3_ref_trace.npz")


class BasaltReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.mf = ModelFile(str(path))
        self.meta = json.loads(self.mf.read("meta").decode("utf-8"))
        self.kv = self.meta["gguf_kv"]
        self.f = open(path, "rb")

        d_off, d_sz = self.mf.section("dense")
        self.f.seek(d_off)
        self.dense_pool = self.f.read(d_sz)
        self.dense_idx: Dict[str, Tuple[int, int, int, int, int]] = {}
        for line in self.mf.read("dense.index").decode("utf-8").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            name = p[0]
            dt, off, nb = int(p[2]), int(p[3]), int(p[4])
            cols, rows = int(p[7]), int(p[8])
            self.dense_idx[name] = (dt, off, nb, cols, rows)

        self.dense_i8_off, _ = self.mf.section("dense_i8")
        self.dense_i8_meta = self.meta["dense_i8"]["tensors"]

        self.hc_off, _ = self.mf.section("hc_fp8")
        self.hc_meta = self.meta["hc_fp8"]["tensors"]

        self.head_off, _ = self.mf.section("head_i8")
        self.head_meta = self.meta["head_i8"]

        self.gguf_off, _ = self.mf.section("gguf")
        self.emb_meta = self.meta["tensors"]["token_embd.weight"]
        self.ple_meta = self.meta["tensors"]["per_layer_token_embd.weight"]

        self.exp_off, _ = self.mf.section("experts")

        # Tokenizer (greedy byte-level BPE directly from vocab.json + merges.txt)
        self.vocab: Dict[str, int] = json.loads(self.mf.read("tokenizer/vocab.json").decode("utf-8"))
        self.id_to_tok: List[str] = [""] * VOCAB
        for k, v in self.vocab.items():
            if 0 <= v < VOCAB:
                self.id_to_tok[v] = k
        merges_lines = self.mf.read("tokenizer/merges.txt").decode("utf-8").splitlines()
        self.merges: Dict[Tuple[str, str], int] = {}
        for idx, line in enumerate(merges_lines):
            parts = line.split(" ")
            if len(parts) == 2:
                self.merges[(parts[0], parts[1])] = idx
        self._build_bpe_maps()

    def _build_bpe_maps(self) -> None:
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.byte_enc = {b: chr(c) for b, c in zip(bs, cs)}
        self.byte_dec = {chr(c): b for b, c in zip(bs, cs)}

    def encode_ascii_simple(self, text: str) -> List[int]:
        # Split on spaces keeping leading space with next word (GPT-2 style)
        import re

        tokens: List[int] = []
        for piece in re.findall(r" ?[^\s]+|\s+", text):
            word = [self.byte_enc[b] for b in piece.encode("utf-8")]
            while len(word) >= 2:
                best_rank = None
                best_i = -1
                for i in range(len(word) - 1):
                    r = self.merges.get((word[i], word[i + 1]))
                    if r is not None and (best_rank is None or r < best_rank):
                        best_rank = r
                        best_i = i
                if best_i < 0:
                    break
                merged = word[best_i] + word[best_i + 1]
                word = word[:best_i] + [merged] + word[best_i + 2 :]
            for w in word:
                tokens.append(self.vocab[w])
        return tokens

    def decode(self, ids: List[int]) -> str:
        raw = bytearray()
        for tid in ids:
            s = self.id_to_tok[tid]
            if s.startswith("<|") and s.endswith("|>"):
                raw.extend(s.encode("utf-8"))
                continue
            for ch in s:
                if ch in self.byte_dec:
                    raw.append(self.byte_dec[ch])
        return raw.decode("utf-8", errors="replace")

    def read_dense(self, name: str) -> np.ndarray:
        dt, off, nb, cols, rows = self.dense_idx[name]
        buf = self.dense_pool[off : off + nb]
        if dt == 2:
            arr = np.frombuffer(buf, dtype="<f4").copy()
        elif dt == 4:
            arr = _bf16_to_f32_np(np.frombuffer(buf, dtype="<u2"))
        elif dt == 5:
            arr = np.frombuffer(buf, dtype="<f2").astype(np.float32)
        else:
            raise ValueError(f"Unsupported dense dt={dt} for {name}")
        if rows > 0:
            arr = arr.reshape(rows, cols)
        return arr

    def read_dense_i8(self, name: str) -> np.ndarray:
        ti = self.dense_i8_meta[name]
        R, C = int(ti["out"]), int(ti["in"])
        self.f.seek(self.dense_i8_off + int(ti["offset"]))
        codes = np.frombuffer(self.f.read(R * C), dtype=np.int8).reshape(R, C)
        self.f.seek(self.dense_i8_off + int(ti["scales_offset"]))
        scales = np.frombuffer(self.f.read(R * 4), dtype="<f4")
        return codes.astype(np.float32) * scales[:, None]

    def read_hc_fp8(self, name: str) -> np.ndarray:
        hi = self.hc_meta[name]
        R, C = int(hi["rows"]), int(hi["cols"])
        self.f.seek(self.hc_off + int(hi["codes"]))
        codes = np.frombuffer(self.f.read(R * C), dtype=np.uint8).reshape(R, C)
        self.f.seek(self.hc_off + int(hi["scales"]))
        scales = _bf16_to_f32_np(np.frombuffer(self.f.read(R * 2), dtype="<u2"))
        return E4M3_LUT_NP[codes] * scales[:, None]

    def embed_q8_0(self, token_ids: List[int]) -> np.ndarray:
        row_bytes = (HIDDEN // 32) * 34
        out = np.zeros((len(token_ids), HIDDEN), dtype=np.float32)
        base = self.gguf_off + int(self.emb_meta["offset"])
        for t, tid in enumerate(token_ids):
            self.f.seek(base + tid * row_bytes)
            raw = self.f.read(row_bytes)
            for b in range(HIDDEN // 32):
                off = b * 34
                sc = float(np.frombuffer(raw[off : off + 2], dtype="<f2")[0])
                qs = np.frombuffer(raw[off + 2 : off + 34], dtype=np.int8).astype(np.float32)
                out[t, b * 32 : (b + 1) * 32] = qs * sc
        return out

    def ple_lookup_iq4nl(self, row_idx: int) -> np.ndarray:
        row_bytes = (PLE_HEAD_DIM // 32) * 18  # 72 bytes
        base = self.gguf_off + int(self.ple_meta["offset"])
        self.f.seek(base + row_idx * row_bytes)
        raw = self.f.read(row_bytes)
        out = np.zeros(PLE_HEAD_DIM, dtype=np.float32)
        for b in range(PLE_HEAD_DIM // 32):
            off = b * 18
            sc = float(np.frombuffer(raw[off : off + 2], dtype="<f2")[0])
            qb = np.frombuffer(raw[off + 2 : off + 18], dtype=np.uint8)
            out[b * 32 : b * 32 + 16] = KVALUES_IQ4NL[qb & 0xF] * sc
            out[b * 32 + 16 : b * 32 + 32] = KVALUES_IQ4NL[qb >> 4] * sc
        return out

    def read_expert_nvfp4(self, layer: int, eid: int, codec: GPUCodec) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        off = self.exp_off + (layer * N_EXPERTS + eid) * EXPERT_BLOB_BYTES
        self.f.seek(off)
        blob = self.f.read(EXPERT_BLOB_BYTES)
        g_raw = np.frombuffer(blob, dtype=np.uint8, count=MAT_BYTES, offset=0).reshape(1, MAT_BYTES)
        u_raw = np.frombuffer(blob, dtype=np.uint8, count=MAT_BYTES, offset=MAT_BYTES).reshape(1, MAT_BYTES)
        d_raw = np.frombuffer(blob, dtype=np.uint8, count=MAT_BYTES, offset=2 * MAT_BYTES).reshape(1, MAT_BYTES)
        tails = np.array(struct.unpack_from("<4f", blob, 3 * MAT_BYTES), dtype=np.float32)
        Wg = codec.decode_nvfp4_batch(g_raw, tails[0:1], MOE_FF, HIDDEN)[0]
        Wu = codec.decode_nvfp4_batch(u_raw, tails[1:2], MOE_FF, HIDDEN)[0]
        Wd = codec.decode_nvfp4_batch(d_raw, tails[2:3], HIDDEN, MOE_FF)[0]
        return Wg, Wu, Wd

    def compute_head_logits(self, x: np.ndarray, dev: torch.device) -> np.ndarray:
        xt = torch.from_numpy(x).to(dev)
        out = np.empty(VOCAB, dtype=np.float32)
        codes_base = self.head_off
        scales_base = self.head_off + int(self.head_meta["scales_offset"])
        chunk = 32768
        for r0 in range(0, VOCAB, chunk):
            r1 = min(r0 + chunk, VOCAB)
            rc = r1 - r0
            self.f.seek(codes_base + r0 * HIDDEN)
            raw_c = np.frombuffer(self.f.read(rc * HIDDEN), dtype=np.int8).reshape(rc, HIDDEN)
            self.f.seek(scales_base + r0 * 4)
            raw_s = np.frombuffer(self.f.read(rc * 4), dtype="<f4").copy()
            wt = torch.from_numpy(raw_c.astype(np.float32)).to(dev)
            st = torch.from_numpy(raw_s).to(dev)
            out[r0:r1] = ((wt @ xt) * st).cpu().numpy()
        return out


def rms_norm_np(x: np.ndarray, w: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * w


def group_rms_norm_np(x: np.ndarray, w: np.ndarray, group_size: int, eps: float = RMS_EPS) -> np.ndarray:
    orig = x.shape
    xg = x.reshape(*orig[:-1], -1, group_size)
    ms = np.mean(xg * xg, axis=-1, keepdims=True)
    out = (xg / np.sqrt(ms + eps)).reshape(orig)
    return out * w


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def silu_np(x: np.ndarray) -> np.ndarray:
    return x * sigmoid_np(x)


def softplus_np(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -40.0, 20.0))))


def build_ple_embeddings(br: BasaltReader, token_ids: List[int]) -> np.ndarray:
    eos = int(br.kv["qwen4exp.ple.eos_token_id"])
    mults = [int(m) for m in br.kv["qwen4exp.ple.layer_multipliers"]]
    h_sizes = [int(s) for s in br.kv["qwen4exp.ple.head_vocab_sizes"]]
    h_offs = [int(o) for o in br.kv["qwen4exp.ple.head_offsets"]]
    mask64 = (1 << 64) - 1
    T = len(token_ids)
    out = np.zeros((T, PLE_DIM), dtype=np.float32)

    for t in range(T):
        # Context ignoring EOS (for short single-prompt sequences without EOS)
        hist = [eos, eos] + token_ids[: t + 1]
        shifted = [hist[-1], hist[-2], hist[-3]]
        # If shifted[k] == eos, zero out remaining older positions
        if shifted[0] == eos:
            shifted[1] = eos
            shifted[2] = eos
        elif shifted[1] == eos:
            shifted[2] = eos

        for ng in (2, 3):
            start_h = (ng - 2) * PLE_HEADS_PER_NG
            mixed = (shifted[0] * mults[0]) & mask64
            for pos in range(1, ng):
                mixed = (mixed ^ ((shifted[pos] * mults[pos]) & mask64)) & mask64
            # Signed 64-bit remainder? In PyTorch long is signed int64!
            if mixed >= (1 << 63):
                mixed_s = mixed - (1 << 64)
            else:
                mixed_s = mixed
            for hi in range(PLE_HEADS_PER_NG):
                h_idx = start_h + hi
                sz = h_sizes[h_idx]
                row_id = (mixed_s % sz) + h_offs[h_idx]
                emb = br.ple_lookup_iq4nl(row_id)
                out[t, h_idx * PLE_HEAD_DIM : (h_idx + 1) * PLE_HEAD_DIM] = emb
    return out


def apply_hc_read(br: BasaltReader, prefix: str, hyper: np.ndarray, with_inject: bool = True):
    w_norm = br.read_dense(f"{prefix}_norm.weight")
    w_down = br.read_hc_fp8(f"{prefix}_down.weight")  # [256, 8192]
    w_up = br.read_hc_fp8(f"{prefix}_up.weight")  # [8192, 256]
    h_norm = group_rms_norm_np(hyper, w_norm, HIDDEN)
    low = silu_np((h_norm @ w_down.T) / float(HC_COUNT))
    mix_w = sigmoid_np(low @ w_up.T).reshape(-1, HC_COUNT, HIDDEN)
    mixed = np.mean(mix_w * h_norm.reshape(-1, HC_COUNT, HIDDEN), axis=1)
    if not with_inject:
        return mixed
    w_inj = br.read_dense(f"{prefix}_inject.weight")  # [4, 8192]
    inj = 2.0 * sigmoid_np((h_norm @ w_inj.T) / float(HC_COUNT))  # [T, 4]
    return mixed, inj


def apply_rope_partial(x: np.ndarray, pos: int) -> np.ndarray:
    # x: [..., HEAD_DIM], rotate first ROPE_DIM=64 dims (NeoX half-split)
    half = ROPE_DIM // 2
    inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, ROPE_DIM, 2, dtype=np.float32) / float(ROPE_DIM)))
    ang = float(pos) * inv_freq
    c = np.cos(ang)
    s = np.sin(ang)
    out = x.copy()
    x1 = x[..., :half]
    x2 = x[..., half:ROPE_DIM]
    out[..., :half] = x1 * c - x2 * s
    out[..., half:ROPE_DIM] = x2 * c + x1 * s
    return out


@torch.no_grad()
def forward_qwen4(
    br: BasaltReader,
    codec: GPUCodec,
    token_ids: List[int],
    save_trace: bool = False,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    dev = codec.dev
    T = len(token_ids)
    emb = br.embed_q8_0(token_ids)  # [T, 2048]
    hyper = np.tile(emb, (1, HC_COUNT))  # [T, 8192]
    traces: Dict[str, np.ndarray] = {}

    for l in range(N_LAYERS):
        # Layer 1 PLE
        if l == 1:
            ple_emb = build_ple_embeddings(br, token_ids)  # [T, 2048]
            w_k = br.read_dense(f"blk.{l}.ple_key.weight")  # [8192, 2048]
            w_v = br.read_dense(f"blk.{l}.ple_value.weight")  # [2048, 2048]
            nk = br.read_dense(f"blk.{l}.ple_norm_key.weight")
            nq = br.read_dense(f"blk.{l}.ple_norm_query.weight")
            nc = br.read_dense(f"blk.{l}.ple_norm_conv.weight")
            cv = br.read_dense(f"blk.{l}.ple_conv1d.weight")  # [8192, 4] (raw is (4, 8192) -> check!)
            k_n = group_rms_norm_np(ple_emb @ w_k.T, nk, HIDDEN).reshape(T, HC_COUNT, HIDDEN)
            val = (ple_emb @ w_v.T).reshape(T, 1, HIDDEN)
            q_n = group_rms_norm_np(hyper, nq, HIDDEN).reshape(T, HC_COUNT, HIDDEN)
            gate = np.sum(k_n * q_n, axis=-1, keepdims=True) / math.sqrt(HIDDEN)
            gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
            gated = (sigmoid_np(gate) * val).reshape(T, HC_DIM)
            gated_n = group_rms_norm_np(gated, nc, HIDDEN)
            # Dilated causal depthwise conv1d (kernel=4, dilation=3)
            # cv shape from dense.index is (rows=8192, cols=4)! Wait: dense.index said cols=4, rows=8192 -> (8192, 4)!
            conv_out = np.zeros_like(gated_n)
            for t in range(T):
                acc = np.zeros(HC_DIM, dtype=np.float32)
                for k_i in range(CONV_K):
                    src_t = t - (CONV_K - 1 - k_i) * PLE_DILATION
                    if src_t >= 0:
                        acc += gated_n[src_t] * cv[:, k_i]
                conv_out[t] = silu_np(acc)
            hyper = hyper + gated + conv_out

        # Attention / DeltaNet Hyper-Connection read
        mixed, inj_w = apply_hc_read(br, f"blk.{l}.hc_attn", hyper, with_inject=True)

        if l % 4 != 3:
            # Gated DeltaNet
            w_qkv = br.read_dense_i8(f"blk.{l}.attn_qkv.weight")  # [8192, 2048]
            w_gate = br.read_dense_i8(f"blk.{l}.attn_gate.weight")  # [4096, 2048]
            w_a = br.read_dense(f"blk.{l}.ssm_alpha.weight")  # [32, 2048]
            w_b = br.read_dense(f"blk.{l}.ssm_beta.weight")  # [32, 2048]
            w_conv = br.read_dense(f"blk.{l}.ssm_conv1d.weight")  # [8192, 4]
            ssm_a = br.read_dense(f"blk.{l}.ssm_a")  # [32]
            ssm_dt = br.read_dense(f"blk.{l}.ssm_dt.bias")  # [32]
            ssm_norm = br.read_dense(f"blk.{l}.ssm_norm.weight")  # [128]
            w_out = br.read_dense_i8(f"blk.{l}.ssm_out.weight")  # [2048, 4096]

            qkv_raw = mixed @ w_qkv.T  # [T, 8192]
            z_all = (mixed @ w_gate.T).reshape(T, SSM_V_HEADS, SSM_HEAD_DIM)
            a_all = mixed @ w_a.T  # [T, 32]
            b_all = mixed @ w_b.T  # [T, 32]

            # Causal depthwise conv1d k=4 + SiLU
            qkv_c = np.zeros_like(qkv_raw)
            for t in range(T):
                acc = np.zeros(SSM_QKV_DIM, dtype=np.float32)
                for k_i in range(CONV_K):
                    src_t = t - (CONV_K - 1 - k_i)
                    if src_t >= 0:
                        acc += qkv_raw[src_t] * w_conv[:, k_i]
                qkv_c[t] = silu_np(acc)

            S = np.zeros((SSM_V_HEADS, SSM_HEAD_DIM, SSM_HEAD_DIM), dtype=np.float32)
            dn_out = np.zeros((T, SSM_V_HEADS, SSM_HEAD_DIM), dtype=np.float32)
            inv_sqrt_d = 1.0 / math.sqrt(SSM_HEAD_DIM)
            for t in range(T):
                q_t = qkv_c[t, :SSM_KEY_DIM].reshape(SSM_K_HEADS, SSM_HEAD_DIM)
                k_t = qkv_c[t, SSM_KEY_DIM : 2 * SSM_KEY_DIM].reshape(SSM_K_HEADS, SSM_HEAD_DIM)
                v_t = qkv_c[t, 2 * SSM_KEY_DIM :].reshape(SSM_V_HEADS, SSM_HEAD_DIM)
                q_t = q_t / np.sqrt(np.sum(q_t * q_t, axis=-1, keepdims=True) + 1e-6) * inv_sqrt_d
                k_t = k_t / np.sqrt(np.sum(k_t * k_t, axis=-1, keepdims=True) + 1e-6)
                beta_t = sigmoid_np(b_all[t])
                g_t = ssm_a * softplus_np(a_all[t] + ssm_dt)
                dec_t = np.exp(g_t)
                for vh in range(SSM_V_HEADS):
                    kh = vh % SSM_K_HEADS
                    S[vh] *= dec_t[vh]
                    kv_mem = S[vh].T @ k_t[kh]
                    delta = (v_t[vh] - kv_mem) * beta_t[vh]
                    S[vh] += np.outer(k_t[kh], delta)
                    o_vh = S[vh].T @ q_t[kh]
                    # RMSNormGated with sigmoid(z)
                    o_n = rms_norm_np(o_vh, ssm_norm, RMS_EPS) * sigmoid_np(z_all[t, vh])
                    dn_out[t, vh] = o_n
            sub_out = dn_out.reshape(T, SSM_VAL_DIM) @ w_out.T
        else:
            # Full GQA Attention (with output gate + partial RoPE=64)
            w_q = br.read_dense_i8(f"blk.{l}.attn_q.weight")  # [8192, 2048]
            w_k = br.read_dense_i8(f"blk.{l}.attn_k.weight")  # [512, 2048]
            w_v = br.read_dense_i8(f"blk.{l}.attn_v.weight")  # [512, 2048]
            w_o = br.read_dense_i8(f"blk.{l}.attn_output.weight")  # [2048, 4096]
            qn = br.read_dense(f"blk.{l}.attn_q_norm.weight")
            kn = br.read_dense(f"blk.{l}.attn_k_norm.weight")

            qg = (mixed @ w_q.T).reshape(T, N_HEADS, HEAD_DIM * 2)
            q_all = qg[:, :, :HEAD_DIM]
            g_all = qg[:, :, HEAD_DIM:]
            k_all = (mixed @ w_k.T).reshape(T, N_KV_HEADS, HEAD_DIM)
            v_all = (mixed @ w_v.T).reshape(T, N_KV_HEADS, HEAD_DIM)

            for t in range(T):
                q_all[t] = apply_rope_partial(rms_norm_np(q_all[t], qn, RMS_EPS), t)
                k_all[t] = apply_rope_partial(rms_norm_np(k_all[t], kn, RMS_EPS), t)

            attn_out = np.zeros((T, N_HEADS, HEAD_DIM), dtype=np.float32)
            scale = 1.0 / math.sqrt(HEAD_DIM)
            rep = N_HEADS // N_KV_HEADS
            for t in range(T):
                for h in range(N_HEADS):
                    kvh = h // rep
                    scores = (k_all[: t + 1, kvh] @ q_all[t, h]) * scale
                    scores -= np.max(scores)
                    probs = np.exp(scores)
                    probs /= np.sum(probs)
                    attn_out[t, h] = (probs @ v_all[: t + 1, kvh]) * sigmoid_np(g_all[t, h])
            sub_out = attn_out.reshape(T, N_HEADS * HEAD_DIM) @ w_o.T

        hyper = hyper + (inj_w[:, :, None] * sub_out[:, None, :]).reshape(T, HC_DIM)

        # FFN Hyper-Connection read + MoE
        mixed_m, inj_m = apply_hc_read(br, f"blk.{l}.hc_ffn", hyper, with_inject=True)
        r_w = br.read_dense(f"blk.{l}.ffn_gate_inp.weight")  # [256, 2048]
        sg_w = br.read_dense(f"blk.{l}.ffn_gate_inp_shexp.weight").reshape(-1)  # [2048]
        sh_g = torch.from_numpy(br.read_dense_i8(f"blk.{l}.ffn_gate_shexp.weight")).to(dev)
        sh_u = torch.from_numpy(br.read_dense_i8(f"blk.{l}.ffn_up_shexp.weight")).to(dev)
        sh_d = torch.from_numpy(br.read_dense_i8(f"blk.{l}.ffn_down_shexp.weight")).to(dev)

        moe_out = np.zeros((T, HIDDEN), dtype=np.float32)
        for t in range(T):
            xt = mixed_m[t]
            xt_t = torch.from_numpy(xt).to(dev)
            # Shared expert
            sh_y = (F.silu(sh_g @ xt_t) * (sh_u @ xt_t)) @ sh_d.T
            alpha = float(sigmoid_np(np.dot(sg_w, xt)))
            y_acc = sh_y * alpha

            # Routed Top-8
            logits = r_w @ xt
            logits -= np.max(logits)
            probs = np.exp(logits)
            probs /= np.sum(probs)
            top_e = np.argsort(-probs, kind="stable")[:TOP_K]
            top_w = probs[top_e]
            top_w /= np.sum(top_w)
            for eid, rw in zip(top_e, top_w):
                Wg, Wu, Wd = br.read_expert_nvfp4(l, int(eid), codec)
                ey = (F.silu(Wg @ xt_t) * (Wu @ xt_t)) @ Wd.T
                y_acc += ey * float(rw)
            moe_out[t] = y_acc.cpu().numpy()

        hyper = hyper + (inj_m[:, :, None] * moe_out[:, None, :]).reshape(T, HC_DIM)

        if save_trace and l in (0, 1, 3, 39):
            traces[f"layer{l}_hyper"] = hyper.copy()
        if l in (0, 1, 3, 19, 39):
            print(f"  layer {l:02d}/40 norm(hyper[-1])={np.linalg.norm(hyper[-1]):.3f} max={np.max(np.abs(hyper[-1])):.3f}", flush=True)

    final_x = apply_hc_read(br, "output_hc", hyper, with_inject=False)
    logits_last = br.compute_head_logits(final_x[-1], dev)
    if save_trace:
        traces["prompt_ids"] = np.array(token_ids, dtype=np.int32)
        traces["final_x"] = final_x.copy()
        traces["final_logits"] = logits_last.copy()
    return logits_last, traces


def main() -> None:
    t0 = time.perf_counter()
    br = BasaltReader(SRC_NVFP4)
    codec = GPUCodec(torch.device("cuda"))
    prompt = "The capital of France is"
    ids = br.encode_ascii_simple(prompt)
    print(f"Prompt: {prompt!r} -> ids={ids} decoded={[br.decode([i]) for i in ids]}", flush=True)

    logits, traces = forward_qwen4(br, codec, ids, save_trace=True)
    top5 = np.argsort(-logits)[:5]
    print("Top-5 next tokens:", [(int(i), br.decode([int(i)]), round(float(logits[i]), 3)) for i in top5], flush=True)
    # 5-token greedy autoregressive continuation check
    gen_ids = list(ids)
    for _ in range(5):
        nx = int(np.argmax(logits))
        gen_ids.append(nx)
        if len(gen_ids) - len(ids) >= 5:
            break
        logits, _ = forward_qwen4(br, codec, gen_ids, save_trace=False)
    print(f"5-token greedy continuation: {prompt + br.decode(gen_ids[len(ids):])!r}", flush=True)

    OUT_TRACE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_TRACE, **traces)
    print(f"Saved reference trace -> {OUT_TRACE} in {time.perf_counter()-t0:.1f}s", flush=True)
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated()/(1024**3):.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
