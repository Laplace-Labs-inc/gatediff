#!/usr/bin/env python3
"""Bake ALL 40 layers of Qwen4-35B-A3B (34.491B params) into a standalone TBASE03F (.tbase3)
archive for Pure-Rust zero-multiply `cart-engine prompt-v3` / `serve-v3` on a 12 GB GPU.

- Reads `/home/jinhyeok/basalt/models/Qwen4-35B-A3B-NVFP4.basalt` (strictly read-only!)
  and `/home/jinhyeok/basalt/data/profiles/qwen4exp-40x256.prof`.
- Streams 1 layer / 32 experts at a time (<= 1.8 GiB peak GPU VRAM).
- Core (ALL Attention / Gated DeltaNet dense projections + ALL 4-stream Hyper-Connection
  down/up matrices including output_hc): 0%-Clipping 4-Plane Balanced Ternary (strided-32,
  100% zero-multiply, exact match to `gemv_4plane_core_0mul` PTX 7.5).
- Shared Experts (40) + Routed Experts (40 x 256 = 10,240): `Run D` 2-Plane 3:1 g=32 +
  Domino scalar-gamma calibration (strided-32 GPU-ready 1,966,080 B slabs, exact match to
  `gemv_2plane_3to1_g32_0mul` PTX 7.5).
- `token_embd`: exact Q8_0 (34 B / 32-elem block, CPU mmap lookup, 0 VRAM).
- `per_layer_token_embd` (PLE): read-only external IQ4_NL mmap reference (0 VRAM, 0 RAM copy)
  or optional `--embed-ple` inline mode for single-file portability.
- `lm_head`: exact row-INT8 `head_i8` (509 MB, exact match to `lm_head_q8_kernel`).
"""

from __future__ import annotations

import argparse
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

from export_qwen4_tbase3 import pack_matrix_2p_g32, pack_strided32_np, quantize_single_2p_g32  # noqa: E402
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
    load_expert_profile,
)

DEFAULT_PROF = Path("/home/jinhyeok/basalt/data/profiles/qwen4exp-40x256.prof")
DEFAULT_OUT = Path("/home/jinhyeok/mvp-lab/pr-guard/dist/sbd_work/qwen4-35b-v3.tbase3")

HIDDEN = 2048
HC_COUNT = 4
HC_DIM = HIDDEN * HC_COUNT
HC_RANK = 256
MOE_FF = 512
TOP_K = 8
GROUP_SIZE = 32
VOCAB = 248320


def quantize_pack_4p_balanced(w_f32: np.ndarray, dev: torch.device) -> Tuple[bytes, int, int]:
    """0%-Clipping 4-Plane Balanced Ternary (strided-32 GPU-ready):
    returns `(p0 || p1 || p2 || p3 || row_step_scales_f32, out_dim, in_dim)`.
    """
    R, C = w_f32.shape
    assert C % 128 == 0, f"in_dim {C} not multiple of 128"
    wt = torch.from_numpy(np.ascontiguousarray(w_f32, dtype=np.float32)).to(dev)
    rmax = wt.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    step = rmax / 40.0
    q = torch.round(wt / step).clamp(-40, 40).to(torch.int16).cpu().numpy()
    step_np = step.squeeze(1).cpu().numpy().astype(np.float32)

    u = q + 40
    t4 = ((u % 3) - 1).astype(np.int8)
    u //= 3
    t3 = ((u % 3) - 1).astype(np.int8)
    u //= 3
    t2 = ((u % 3) - 1).astype(np.int8)
    u //= 3
    t1 = (u - 1).astype(np.int8)
    # Exact match to `gemv_4plane_core_0mul`: 27*t1 + 9*t2 + 3*t3 + t4 == q
    p0 = pack_strided32_np(t1).tobytes()
    p1 = pack_strided32_np(t2).tobytes()
    p2 = pack_strided32_np(t3).tobytes()
    p3 = pack_strided32_np(t4).tobytes()
    return p0 + p1 + p2 + p3 + np.ascontiguousarray(step_np, dtype="<f4").tobytes(), R, C


def build_hf_tokenizer_json(mf: ModelFile) -> bytes:
    vocab: Dict[str, int] = json.loads(mf.read("tokenizer/vocab.json").decode("utf-8"))
    merges = [ln for ln in mf.read("tokenizer/merges.txt").decode("utf-8").splitlines() if " " in ln]
    added_tokens = []
    for tok_str, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid >= 248044 and tok_str.startswith("<|") and tok_str.endswith("|>"):
            added_tokens.append({"id": int(tid), "content": tok_str, "special": True})
        elif tok_str in ("<think>", "</think>", "<tool_call>", "</tool_call>"):
            added_tokens.append({"id": int(tid), "content": tok_str, "special": False})
    obj = {
        "added_tokens": added_tokens,
        "model": {
            "vocab": vocab,
            "merges": merges,
        },
    }
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Bake full 40-layer Qwen4-35B-A3B TBASE03F archive")
    ap.add_argument("--src-basalt", type=Path, default=SRC_NVFP4)
    ap.add_argument("--prof", type=Path, default=DEFAULT_PROF)
    ap.add_argument("--layers", type=int, default=N_LAYERS)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--embed-ple", action="store_true", help="Inline 11.5 GB IQ4_NL PLE table")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(dev)
    codec = GPUCodec(dev)

    mf = ModelFile(str(args.src_basalt))
    meta = json.loads(mf.read("meta").decode("utf-8"))
    kv = meta["gguf_kv"]

    d_off, d_sz = mf.section("dense")
    dense_i8_off, _ = mf.section("dense_i8")
    hc_off, _ = mf.section("hc_fp8")
    head_off, _ = mf.section("head_i8")
    gguf_off, _ = mf.section("gguf")
    exp_off, _ = mf.section("experts")

    dense_idx: Dict[str, Tuple[int, int, int, int, int]] = {}
    for line in mf.read("dense.index").decode("utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        dense_idx[p[0]] = (int(p[2]), int(p[3]), int(p[4]), int(p[7]), int(p[8]))

    dense_i8_meta = meta["dense_i8"]["tensors"]
    hc_meta = meta["hc_fp8"]["tensors"]
    head_meta = meta["head_i8"]
    emb_meta = meta["tensors"]["token_embd.weight"]
    ple_meta = meta["tensors"]["per_layer_token_embd.weight"]

    pinned_order: List[List[int]] = []
    if args.prof.exists():
        ranked_pairs, _ = load_expert_profile(args.prof)
        for li, ei in ranked_pairs:
            if int(li) < args.layers:
                pinned_order.append([int(li), int(ei)])

    gate_mat_bytes = 2 * (MOE_FF * (HIDDEN // 4)) + MOE_FF * (HIDDEN // GROUP_SIZE) * 4
    down_mat_bytes = 2 * (HIDDEN * (MOE_FF // 4)) + HIDDEN * (MOE_FF // GROUP_SIZE) * 4
    expert_blob_bytes = 2 * gate_mat_bytes + down_mat_bytes
    assert expert_blob_bytes == 1_966_080

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_payload = args.out.with_suffix(".payload.tmp")

    with open(args.src_basalt, "rb") as f_src, open(tmp_payload, "wb") as f_pay:
        f_src.seek(d_off)
        dense_pool = f_src.read(d_sz)

        def write_aligned(data: bytes) -> Dict[str, int]:
            pos = f_pay.tell()
            pad = (-pos) % 64
            if pad:
                f_pay.write(b"\x00" * pad)
            off = f_pay.tell()
            f_pay.write(data)
            return {"offset": off, "length": len(data)}

        def write_f32(arr: np.ndarray) -> Dict[str, int]:
            return write_aligned(np.ascontiguousarray(arr, dtype="<f4").tobytes())

        def read_dense(name: str) -> np.ndarray:
            dt, off, nb, cols, rows = dense_idx[name]
            buf = dense_pool[off : off + nb]
            if dt == 2:
                arr = np.frombuffer(buf, dtype="<f4").copy()
            elif dt == 4:
                arr = _bf16_to_f32_np(np.frombuffer(buf, dtype="<u2"))
            elif dt == 5:
                arr = np.frombuffer(buf, dtype="<f2").astype(np.float32)
            else:
                raise ValueError(f"Unsupported dense dt={dt} for {name}")
            return arr.reshape(rows, cols) if rows > 0 else arr

        def read_dense_i8(name: str) -> np.ndarray:
            ti = dense_i8_meta[name]
            R, C = int(ti["out"]), int(ti["in"])
            f_src.seek(dense_i8_off + int(ti["offset"]))
            codes = np.frombuffer(f_src.read(R * C), dtype=np.int8).reshape(R, C)
            f_src.seek(dense_i8_off + int(ti["scales_offset"]))
            scales = np.frombuffer(f_src.read(R * 4), dtype="<f4")
            return codes.astype(np.float32) * scales[:, None]

        def read_hc_fp8(name: str) -> np.ndarray:
            hi = hc_meta[name]
            R, C = int(hi["rows"]), int(hi["cols"])
            f_src.seek(hc_off + int(hi["codes"]))
            codes = np.frombuffer(f_src.read(R * C), dtype=np.uint8).reshape(R, C)
            f_src.seek(hc_off + int(hi["scales"]))
            scales = _bf16_to_f32_np(np.frombuffer(f_src.read(R * 2), dtype="<u2"))
            return E4M3_LUT_NP[codes] * scales[:, None]

        def write_4p(w: np.ndarray) -> Dict:
            blob_bytes, R, C = quantize_pack_4p_balanced(w, dev)
            b = write_aligned(blob_bytes)
            return {"out_dim": R, "in_dim": C, "blob": b}

        # 1. Tokenizer JSON
        tok_bytes = build_hf_tokenizer_json(mf)
        tok_blob = write_aligned(tok_bytes)
        print(f"  [1/5] tokenizer_json packed ({len(tok_bytes)/1e6:.2f} MB)", flush=True)

        # 2. token_embd Q8_0 (raw 34B/block copy)
        f_src.seek(gguf_off + int(emb_meta["offset"]))
        emb_raw = f_src.read(int(emb_meta["bytes"]))
        emb_blob = write_aligned(emb_raw)
        del emb_raw
        print(f"  [2/5] token_embd_q8_0 packed ({emb_blob['length']/1e6:.1f} MB)", flush=True)

        # 3. head_i8 (raw row-INT8 codes + FP32 scales copy for lm_head_q8_kernel)
        h_codes_len = VOCAB * HIDDEN
        f_src.seek(head_off)
        head_codes_blob = write_aligned(f_src.read(h_codes_len))
        f_src.seek(head_off + int(head_meta["scales_offset"]))
        head_scales_blob = write_aligned(f_src.read(VOCAB * 4))
        print(f"  [3/5] head_i8 packed ({(head_codes_blob['length']+head_scales_blob['length'])/1e6:.1f} MB)", flush=True)

        # 4. Output Hyper-Connection mixer
        out_hc_norm = write_f32(read_dense("output_hc_norm.weight"))
        out_hc_down = write_4p(read_hc_fp8("output_hc_down.weight"))
        out_hc_up = write_4p(read_hc_fp8("output_hc_up.weight"))

        # Optional inline PLE table
        ple_inline_blob: Optional[Dict[str, int]] = None
        if args.embed_ple:
            pos = f_pay.tell()
            pad = (-pos) % 64
            if pad:
                f_pay.write(b"\x00" * pad)
            ple_start = f_pay.tell()
            left = int(ple_meta["bytes"])
            f_src.seek(gguf_off + int(ple_meta["offset"]))
            while left > 0:
                chunk = f_src.read(min(64 << 20, left))
                f_pay.write(chunk)
                left -= len(chunk)
            ple_inline_blob = {"offset": ple_start, "length": int(ple_meta["bytes"])}
            print(f"  Inlined IQ4_NL PLE table ({ple_inline_blob['length']/1e9:.2f} GB)", flush=True)

        # 5. Stream all layers (4P Core + 4P HC + FP32 small tensors + 2P Shared + 2P Routed Experts)
        layer_metas: List[Dict] = []
        for l in range(args.layers):
            t_l = time.perf_counter()
            is_attn = (l % 4) == 3

            # Hyper-Connections
            hc_attn_norm = write_f32(read_dense(f"blk.{l}.hc_attn_norm.weight"))
            hc_attn_down = write_4p(read_hc_fp8(f"blk.{l}.hc_attn_down.weight"))
            hc_attn_up = write_4p(read_hc_fp8(f"blk.{l}.hc_attn_up.weight"))
            hc_attn_inject = write_f32(read_dense(f"blk.{l}.hc_attn_inject.weight"))

            hc_ffn_norm = write_f32(read_dense(f"blk.{l}.hc_ffn_norm.weight"))
            hc_ffn_down = write_4p(read_hc_fp8(f"blk.{l}.hc_ffn_down.weight"))
            hc_ffn_up = write_4p(read_hc_fp8(f"blk.{l}.hc_ffn_up.weight"))
            hc_ffn_inject = write_f32(read_dense(f"blk.{l}.hc_ffn_inject.weight"))

            # Layer-1 PLE
            ple_meta_entry = None
            if l == 1:
                ple_meta_entry = {
                    "ple_key_f32": write_f32(read_dense("blk.1.ple_key.weight")),
                    "ple_value_f32": write_f32(read_dense("blk.1.ple_value.weight")),
                    "ple_norm_key_f32": write_f32(read_dense("blk.1.ple_norm_key.weight")),
                    "ple_norm_query_f32": write_f32(read_dense("blk.1.ple_norm_query.weight")),
                    "ple_norm_conv_f32": write_f32(read_dense("blk.1.ple_norm_conv.weight")),
                    "ple_conv1d_f32": write_f32(read_dense("blk.1.ple_conv1d.weight")),
                }

            # Sequence-mixer block (DeltaNet or Full GQA)
            deltanet_entry = None
            attn_entry = None
            if not is_attn:
                deltanet_entry = {
                    "attn_qkv": write_4p(read_dense_i8(f"blk.{l}.attn_qkv.weight")),
                    "attn_gate": write_4p(read_dense_i8(f"blk.{l}.attn_gate.weight")),
                    "ssm_out": write_4p(read_dense_i8(f"blk.{l}.ssm_out.weight")),
                    "ssm_alpha_f32": write_f32(read_dense(f"blk.{l}.ssm_alpha.weight")),
                    "ssm_beta_f32": write_f32(read_dense(f"blk.{l}.ssm_beta.weight")),
                    "ssm_conv1d_f32": write_f32(read_dense(f"blk.{l}.ssm_conv1d.weight")),
                    "ssm_a_f32": write_f32(read_dense(f"blk.{l}.ssm_a")),
                    "ssm_dt_bias_f32": write_f32(read_dense(f"blk.{l}.ssm_dt.bias")),
                    "ssm_norm_f32": write_f32(read_dense(f"blk.{l}.ssm_norm.weight")),
                }
            else:
                attn_entry = {
                    "attn_q": write_4p(read_dense_i8(f"blk.{l}.attn_q.weight")),
                    "attn_k": write_4p(read_dense_i8(f"blk.{l}.attn_k.weight")),
                    "attn_v": write_4p(read_dense_i8(f"blk.{l}.attn_v.weight")),
                    "attn_output": write_4p(read_dense_i8(f"blk.{l}.attn_output.weight")),
                    "attn_q_norm_f32": write_f32(read_dense(f"blk.{l}.attn_q_norm.weight")),
                    "attn_k_norm_f32": write_f32(read_dense(f"blk.{l}.attn_k_norm.weight")),
                }

            # Router + Shared Expert (2P 3:1 g=32)
            r_mat = read_dense(f"blk.{l}.ffn_gate_inp.weight")
            r_dir = F.normalize(torch.from_numpy(r_mat).to(dev), dim=-1)
            router_blob = write_f32(r_mat)
            sg_blob = write_f32(read_dense(f"blk.{l}.ffn_gate_inp_shexp.weight").reshape(-1))

            b_g, _ = quantize_single_2p_g32(codec, read_dense_i8(f"blk.{l}.ffn_gate_shexp.weight"))
            b_u, _ = quantize_single_2p_g32(codec, read_dense_i8(f"blk.{l}.ffn_up_shexp.weight"))
            b_d, _ = quantize_single_2p_g32(codec, read_dense_i8(f"blk.{l}.ffn_down_shexp.weight"))
            shexp_blob = write_aligned(b_g + b_u + b_d)

            # Routed Experts (256 x 2P 3:1 g=32 + Domino gamma)
            pos = f_pay.tell()
            pad = (-pos) % 64
            if pad:
                f_pay.write(b"\x00" * pad)
            experts_offset = f_pay.tell()

            f_src.seek(exp_off + l * N_EXPERTS * EXPERT_BLOB_BYTES)
            layer_raw = f_src.read(N_EXPERTS * EXPERT_BLOB_BYTES)
            for b0 in range(0, N_EXPERTS, args.batch_size):
                b1 = min(b0 + args.batch_size, N_EXPERTS)
                B = b1 - b0
                g_raw = np.empty((B, MAT_BYTES), dtype=np.uint8)
                u_raw = np.empty((B, MAT_BYTES), dtype=np.uint8)
                d_raw = np.empty((B, MAT_BYTES), dtype=np.uint8)
                tails = np.empty((B, 4), dtype=np.float32)
                for bi, e in enumerate(range(b0, b1)):
                    oe = e * EXPERT_BLOB_BYTES
                    g_raw[bi] = np.frombuffer(layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=oe)
                    u_raw[bi] = np.frombuffer(layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=oe + MAT_BYTES)
                    d_raw[bi] = np.frombuffer(layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=oe + 2 * MAT_BYTES)
                    tails[bi] = struct.unpack_from("<4f", layer_raw, oe + 3 * MAT_BYTES)

                Wg = codec.decode_nvfp4_batch(g_raw, tails[:, 0], MOE_FF, HIDDEN)
                Wu = codec.decode_nvfp4_batch(u_raw, tails[:, 1], MOE_FF, HIDDEN)
                Wd = codec.decode_nvfp4_batch(d_raw, tails[:, 2], HIDDEN, MOE_FF)
                _, _, qWg, ex_g = codec.encode_nvfp4_ternary_batch(Wg, planes=2, group_size=GROUP_SIZE)
                _, _, qWu, ex_u = codec.encode_nvfp4_ternary_batch(Wu, planes=2, group_size=GROUP_SIZE)
                _, _, qWd, ex_d = codec.encode_nvfp4_ternary_batch(Wd, planes=2, group_size=GROUP_SIZE)
                assert ex_g is not None and ex_u is not None and ex_d is not None

                gen = torch.Generator(device=dev)
                gen.manual_seed(10000 + l * 100 + b0)
                X_cal = torch.randn((B, 192, HIDDEN), device=dev, generator=gen)
                X_cal = F.normalize(X_cal, dim=-1) + 0.35 * r_dir[b0:b1].unsqueeze(1)
                X_cal = X_cal * math.sqrt(HIDDEN) / X_cal.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                Y_t = torch.bmm(
                    F.silu(torch.bmm(X_cal, Wg.transpose(1, 2))) * torch.bmm(X_cal, Wu.transpose(1, 2)),
                    Wd.transpose(1, 2),
                )
                Y_s = torch.bmm(
                    F.silu(torch.bmm(X_cal, qWg.transpose(1, 2))) * torch.bmm(X_cal, qWu.transpose(1, 2)),
                    qWd.transpose(1, 2),
                )
                num = (Y_t * Y_s).sum(dim=(1, 2))
                den = (Y_s * Y_s).sum(dim=(1, 2)).clamp(min=1e-8)
                gamma = (num / den).clamp(0.75, 1.25).cpu().numpy().astype(np.float32)

                for bi in range(B):
                    sg_f = (E4M3_LUT_NP[ex_g["sc_b"][bi]] * float(ex_g["tail_s"][bi])).astype(np.float32)
                    su_f = (E4M3_LUT_NP[ex_u["sc_b"][bi]] * float(ex_u["tail_s"][bi])).astype(np.float32)
                    sd_f = (E4M3_LUT_NP[ex_d["sc_b"][bi]] * float(ex_d["tail_s"][bi]) * float(gamma[bi])).astype(np.float32)
                    blob = (
                        pack_matrix_2p_g32(ex_g["q_int"][bi], sg_f)
                        + pack_matrix_2p_g32(ex_u["q_int"][bi], su_f)
                        + pack_matrix_2p_g32(ex_d["q_int"][bi], sd_f)
                    )
                    f_pay.write(blob)

            layer_metas.append(
                {
                    "layer_idx": l,
                    "is_full_attention": is_attn,
                    "hc_attn_norm_f32": hc_attn_norm,
                    "hc_attn_down": hc_attn_down,
                    "hc_attn_up": hc_attn_up,
                    "hc_attn_inject_f32": hc_attn_inject,
                    "hc_ffn_norm_f32": hc_ffn_norm,
                    "hc_ffn_down": hc_ffn_down,
                    "hc_ffn_up": hc_ffn_up,
                    "hc_ffn_inject_f32": hc_ffn_inject,
                    "ple": ple_meta_entry,
                    "deltanet": deltanet_entry,
                    "attention": attn_entry,
                    "router_f32": router_blob,
                    "shared_gate_inp_f32": sg_blob,
                    "shared_expert_blob": shexp_blob,
                    "experts_offset": experts_offset,
                }
            )
            if l % 5 == 0 or l == args.layers - 1:
                print(
                    f"  [5/5] Layer {l:02d}/{args.layers} ({'GQA' if is_attn else 'GDN'}) "
                    f"in {time.perf_counter()-t_l:.1f}s | elapsed={time.perf_counter()-t0:.1f}s | "
                    f"peak VRAM={torch.cuda.max_memory_allocated(dev)/(1024**3):.2f} GiB",
                    flush=True,
                )

    manifest = {
        "schema": "tbase03-qwen4-full/v1",
        "model_id": "Qwen/Qwen4-35B-A3B",
        "num_layers": args.layers,
        "num_experts": N_EXPERTS,
        "top_k": TOP_K,
        "hidden_size": HIDDEN,
        "hc_count": HC_COUNT,
        "hc_low_rank": HC_RANK,
        "moe_intermediate_size": MOE_FF,
        "group_size": GROUP_SIZE,
        "vocab_size": VOCAB,
        "num_attention_heads": 16,
        "num_kv_heads": 2,
        "head_dim": 256,
        "rope_dim": 64,
        "rope_theta": 10_000_000.0,
        "ssm_k_heads": 16,
        "ssm_v_heads": 32,
        "ssm_head_dim": 128,
        "conv_kernel": 4,
        "rms_norm_eps": 1e-6,
        "effective_bpw": 3.65,
        "expert_blob_bytes": expert_blob_bytes,
        "tokenizer_json": tok_blob,
        "token_embd_q8_0": emb_blob,
        "head_i8_codes": head_codes_blob,
        "head_i8_scales": head_scales_blob,
        "output_hc_norm_f32": out_hc_norm,
        "output_hc_down": out_hc_down,
        "output_hc_up": out_hc_up,
        "ple_config": {
            "eos_token_id": int(kv["qwen4exp.ple.eos_token_id"]),
            "layer_multipliers": [int(m) for m in kv["qwen4exp.ple.layer_multipliers"]],
            "head_vocab_sizes": [int(s) for s in kv["qwen4exp.ple.head_vocab_sizes"]],
            "head_offsets": [int(o) for o in kv["qwen4exp.ple.head_offsets"]],
            "external_path": str(args.src_basalt),
            "external_offset": int(gguf_off + int(ple_meta["offset"])),
            "external_length": int(ple_meta["bytes"]),
            "inline_blob": ple_inline_blob,
        },
        "pinned_order": pinned_order,
        "layers": layer_metas,
    }

    m_bytes = json.dumps(manifest).encode("utf-8")
    pad_hdr = (-(16 + len(m_bytes))) % 64
    with open(args.out, "wb") as f_out, open(tmp_payload, "rb") as f_pay:
        f_out.write(b"TBASE03F")
        f_out.write(struct.pack("<Q", len(m_bytes)))
        f_out.write(m_bytes)
        if pad_hdr:
            f_out.write(b"\x00" * pad_hdr)
        while True:
            chunk = f_pay.read(64 << 20)
            if not chunk:
                break
            f_out.write(chunk)
    tmp_payload.unlink(missing_ok=True)
    sz_gb = args.out.stat().st_size / 1e9
    print(
        f"DONE: {args.out} ({sz_gb:.3f} GB) in {time.perf_counter()-t0:.1f}s | "
        f"peak VRAM={torch.cuda.max_memory_allocated(dev)/(1024**3):.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
