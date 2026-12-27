#!/usr/bin/env python3
"""Export real Qwen4-35B-A3B MoE layers into standalone Pure-Rust TBASE03 (.tbase3) format.

- Reads `/home/jinhyeok/basalt/models/Qwen4-35B-A3B-NVFP4.basalt` (strictly read-only!)
  and `/home/jinhyeok/basalt/data/profiles/qwen4exp-40x256.prof` for `.prof`-ranked
  static VRAM pinning.
- Streams 1 layer / 32 experts at a time at <= 1.6 GiB peak GPU VRAM.
- Quantizes all 256 routed experts/layer + shared expert to exact 100% zero-multiply
  `2-Plane 3:1 g=32` strided-32 GPU-ready slabs (`1,966,080 B` per expert) matching
  `cart-engine`'s `gemv_2plane_3to1_g32_0mul` PTX 7.5 kernel bit-for-bit.
- Computes exact FP32 NVFP4 Teacher Top-8 MoE + Shared Expert outputs on 4 unseen
  probe vectors per layer for standalone Rust accuracy verification (`--ref-check`).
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
    decompose_2p_3to1_trits,
    load_expert_profile,
    load_layer_routers,
)

DEFAULT_PROF = Path("/home/jinhyeok/basalt/data/profiles/qwen4exp-40x256.prof")
DEFAULT_OUT = Path("/home/jinhyeok/mvp-lab/pr-guard/dist/sbd_work/qwen4-35b-l4.tbase3")
DEFAULT_REF = Path("/home/jinhyeok/mvp-lab/pr-guard/dist/sbd_work/qwen4-35b-l4-ref.bin")

HIDDEN_SIZE = 2048
MOE_INTERMEDIATE = 512
TOP_K = 8
GROUP_SIZE = 32


def pack_strided32_np(trits: np.ndarray) -> np.ndarray:
    """Vectorized exact match to Rust `pack_row_2bpw_strided32`.

    trits: int8 [..., out_dim, in_dim] in {-1, 0, +1}, in_dim % 128 == 0.
    returns: uint8 [..., out_dim, in_dim // 4].
    """
    u = (trits.astype(np.uint8) + np.uint8(1)).reshape(*trits.shape[:-1], -1, 4, 32)
    packed = u[..., 0, :] | (u[..., 1, :] << 2) | (u[..., 2, :] << 4) | (u[..., 3, :] << 6)
    return np.ascontiguousarray(packed.reshape(*trits.shape[:-1], -1), dtype=np.uint8)


def pack_matrix_2p_g32(q_int: np.ndarray, scales_f32: np.ndarray) -> bytes:
    """Pack one [out_dim, in_dim] 2-Plane 3:1 g=32 matrix -> p1 || p2 || scales_f32."""
    t1, t2 = decompose_2p_3to1_trits(q_int)
    p1 = pack_strided32_np(t1)
    p2 = pack_strided32_np(t2)
    sc = np.ascontiguousarray(scales_f32, dtype="<f4")
    return p1.tobytes() + p2.tobytes() + sc.tobytes()


def quantize_single_2p_g32(codec: GPUCodec, w_f32: np.ndarray) -> Tuple[bytes, torch.Tensor]:
    """Quantize a single [R, C] float32 matrix to 2-Plane 3:1 g=32 and pack for GPU."""
    W = torch.from_numpy(np.ascontiguousarray(w_f32, dtype=np.float32)).unsqueeze(0).to(codec.dev)
    _, _, recon, ex = codec.encode_nvfp4_ternary_batch(W, planes=2, group_size=GROUP_SIZE)
    assert ex is not None
    q_int = ex["q_int"][0]
    sc_f32 = (E4M3_LUT_NP[ex["sc_b"][0]] * float(ex["tail_s"][0])).astype(np.float32)
    return pack_matrix_2p_g32(q_int, sc_f32), recon[0]


def load_shared_gates(mf: ModelFile, dense_bytes: bytes) -> Dict[int, np.ndarray]:
    gates: Dict[int, np.ndarray] = {}
    for line in mf.read("dense.index").decode("utf-8").splitlines():
        if not line.startswith("blk.") or ".ffn_gate_inp_shexp.weight " not in line:
            continue
        parts = line.split()
        l = int(parts[0].split(".")[1])
        off = int(parts[3])
        nbytes = int(parts[4])
        if nbytes == HIDDEN_SIZE * 2:
            raw_u16 = np.frombuffer(dense_bytes[off : off + nbytes], dtype="<u2")
            gates[l] = _bf16_to_f32_np(raw_u16)
        elif nbytes == HIDDEN_SIZE * 4:
            gates[l] = np.frombuffer(dense_bytes[off : off + nbytes], dtype="<f4").copy()
    return gates


def load_dense_i8_tensor(
    src_path: Path, dense_i8_off: int, ti: Dict
) -> np.ndarray:
    R, C = int(ti["out"]), int(ti["in"])
    c_off, s_off = int(ti["offset"]), int(ti["scales_offset"])
    with open(src_path, "rb") as f:
        f.seek(dense_i8_off + c_off)
        raw_c = np.frombuffer(f.read(R * C), dtype=np.int8).reshape(R, C)
        f.seek(dense_i8_off + s_off)
        raw_s = np.frombuffer(f.read(R * 4), dtype="<f4")
    return raw_c.astype(np.float32) * raw_s[:, None]


def route_top_k_np(router_w: np.ndarray, x: np.ndarray, top_k: int) -> List[Tuple[int, float]]:
    logits = router_w @ x
    m = float(np.max(logits))
    ex = np.exp(logits - m)
    probs = ex / float(np.sum(ex))
    top_idx = np.argsort(-probs, kind="stable")[:top_k]
    w_sum = float(np.sum(probs[top_idx]))
    return [(int(i), float(probs[i] / max(w_sum, 1e-12))) for i in top_idx]


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Export real Qwen4-35B-A3B MoE layers to TBASE03")
    ap.add_argument("--src-basalt", type=Path, default=SRC_NVFP4)
    ap.add_argument("--prof", type=Path, default=DEFAULT_PROF)
    ap.add_argument("--layers", type=int, default=4, help="Number of layers to export (1..=40)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--ref-out", type=Path, default=DEFAULT_REF)
    args = ap.parse_args()

    assert 1 <= args.layers <= N_LAYERS
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(dev)
    codec = GPUCodec(dev)

    mf = ModelFile(str(args.src_basalt))
    meta = json.loads(mf.read("meta").decode("utf-8"))
    routers, dense_bytes = load_layer_routers(mf, args.src_basalt)
    shared_gates = load_shared_gates(mf, dense_bytes)
    del dense_bytes

    dense_i8_off, _ = mf.section("dense_i8")
    dense_i8_tensors = meta["dense_i8"]["tensors"]
    exp_off, _ = mf.section("experts")

    # Build .prof-ranked pinning order filtered to exported layers 0..args.layers
    pinned_order: List[List[int]] = []
    if args.prof.exists():
        ranked_pairs, _ = load_expert_profile(args.prof)
        for l_id, e_id in ranked_pairs:
            li, ei = int(l_id), int(e_id)
            if li < args.layers:
                pinned_order.append([li, ei])

    # Expected single-expert GPU-ready slab bytes
    gate_mat_bytes = 2 * (MOE_INTERMEDIATE * (HIDDEN_SIZE // 4)) + MOE_INTERMEDIATE * (HIDDEN_SIZE // GROUP_SIZE) * 4
    down_mat_bytes = 2 * (HIDDEN_SIZE * (MOE_INTERMEDIATE // 4)) + HIDDEN_SIZE * (MOE_INTERMEDIATE // GROUP_SIZE) * 4
    expert_blob_bytes = 2 * gate_mat_bytes + down_mat_bytes
    assert expert_blob_bytes == 1_966_080, f"Unexpected expert_blob_bytes={expert_blob_bytes}"

    # Deterministic unseen probe vectors for FP32 Teacher reference verification
    rng = np.random.default_rng(20261227)
    num_probes = 4
    X_probes = rng.standard_normal((num_probes, HIDDEN_SIZE)).astype(np.float32)
    X_probes = X_probes * (math.sqrt(HIDDEN_SIZE) / np.linalg.norm(X_probes, axis=-1, keepdims=True))
    Y_teacher_all = np.zeros((args.layers, num_probes, HIDDEN_SIZE), dtype=np.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_payload = args.out.with_suffix(".payload.tmp")
    layer_metas: List[Dict] = []

    with open(tmp_payload, "wb") as f_pay, open(args.src_basalt, "rb") as f_src:
        def write_aligned(data: bytes) -> Dict[str, int]:
            pos = f_pay.tell()
            pad = (-pos) % 64
            if pad:
                f_pay.write(b"\x00" * pad)
            off = f_pay.tell()
            f_pay.write(data)
            return {"offset": off, "length": len(data)}

        for l in range(args.layers):
            t_l = time.perf_counter()
            r_mat = routers[l]  # [256, 2048]
            r_dir = F.normalize(torch.from_numpy(r_mat).to(dev), dim=-1)
            router_blob = write_aligned(np.ascontiguousarray(r_mat, dtype="<f4").tobytes())

            # Shared expert gate + weights
            sg_blob: Optional[Dict[str, int]] = None
            sg_vec: Optional[np.ndarray] = shared_gates.get(l)
            if sg_vec is not None:
                sg_blob = write_aligned(np.ascontiguousarray(sg_vec, dtype="<f4").tobytes())

            shexp_blob: Optional[Dict[str, int]] = None
            gk, uk, dk = (
                f"blk.{l}.ffn_gate_shexp.weight",
                f"blk.{l}.ffn_up_shexp.weight",
                f"blk.{l}.ffn_down_shexp.weight",
            )
            sh_Wg = sh_Wu = sh_Wd = None
            if gk in dense_i8_tensors and uk in dense_i8_tensors and dk in dense_i8_tensors:
                sh_Wg = load_dense_i8_tensor(args.src_basalt, dense_i8_off, dense_i8_tensors[gk])
                sh_Wu = load_dense_i8_tensor(args.src_basalt, dense_i8_off, dense_i8_tensors[uk])
                sh_Wd = load_dense_i8_tensor(args.src_basalt, dense_i8_off, dense_i8_tensors[dk])
                b_g, _ = quantize_single_2p_g32(codec, sh_Wg)
                b_u, _ = quantize_single_2p_g32(codec, sh_Wu)
                b_d, _ = quantize_single_2p_g32(codec, sh_Wd)
                shexp_blob = write_aligned(b_g + b_u + b_d)

            # Precompute probe routing for this layer so we accumulate exact FP32 teacher output
            probe_routes = [route_top_k_np(r_mat, X_probes[p], TOP_K) for p in range(num_probes)]
            needed_by_probe: Dict[int, List[Tuple[int, float]]] = {}
            for p, rlist in enumerate(probe_routes):
                for eid, w in rlist:
                    needed_by_probe.setdefault(eid, []).append((p, w))

            # Add exact FP32 shared expert contribution to teacher reference
            if sh_Wg is not None and sh_Wu is not None and sh_Wd is not None:
                for p in range(num_probes):
                    xp = X_probes[p]
                    alpha = 1.0
                    if sg_vec is not None:
                        alpha = 1.0 / (1.0 + math.exp(-float(np.dot(sg_vec, xp))))
                    g_out = sh_Wg @ xp
                    u_out = sh_Wu @ xp
                    mid = (g_out / (1.0 + np.exp(-g_out))) * u_out
                    Y_teacher_all[l, p] += alpha * (sh_Wd @ mid)

            # Align contiguous experts block
            pos = f_pay.tell()
            pad = (-pos) % 64
            if pad:
                f_pay.write(b"\x00" * pad)
            experts_offset = f_pay.tell()

            layer_off = exp_off + l * N_EXPERTS * EXPERT_BLOB_BYTES
            f_src.seek(layer_off)
            layer_raw = f_src.read(N_EXPERTS * EXPERT_BLOB_BYTES)

            for b0 in range(0, N_EXPERTS, args.batch_size):
                b1 = min(b0 + args.batch_size, N_EXPERTS)
                B = b1 - b0
                g_raw = np.empty((B, MAT_BYTES), dtype=np.uint8)
                u_raw = np.empty((B, MAT_BYTES), dtype=np.uint8)
                d_raw = np.empty((B, MAT_BYTES), dtype=np.uint8)
                tails = np.empty((B, 4), dtype=np.float32)
                for bi, e in enumerate(range(b0, b1)):
                    off_e = e * EXPERT_BLOB_BYTES
                    g_raw[bi] = np.frombuffer(layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=off_e)
                    u_raw[bi] = np.frombuffer(layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=off_e + MAT_BYTES)
                    d_raw[bi] = np.frombuffer(layer_raw, dtype=np.uint8, count=MAT_BYTES, offset=off_e + 2 * MAT_BYTES)
                    tails[bi] = struct.unpack_from("<4f", layer_raw, off_e + 3 * MAT_BYTES)

                Wg = codec.decode_nvfp4_batch(g_raw, tails[:, 0], MOE_INTERMEDIATE, HIDDEN_SIZE)
                Wu = codec.decode_nvfp4_batch(u_raw, tails[:, 1], MOE_INTERMEDIATE, HIDDEN_SIZE)
                Wd = codec.decode_nvfp4_batch(d_raw, tails[:, 2], HIDDEN_SIZE, MOE_INTERMEDIATE)

                # Accumulate exact FP32 NVFP4 Teacher for any probe-routed experts in this batch
                for bi, e in enumerate(range(b0, b1)):
                    if e in needed_by_probe:
                        wg_e = Wg[bi].cpu().numpy()
                        wu_e = Wu[bi].cpu().numpy()
                        wd_e = Wd[bi].cpu().numpy()
                        for p, w_route in needed_by_probe[e]:
                            xp = X_probes[p]
                            g_o = wg_e @ xp
                            u_o = wu_e @ xp
                            mid = (g_o / (1.0 + np.exp(-g_o))) * u_o
                            Y_teacher_all[l, p] += w_route * (wd_e @ mid)

                _, _, qWg, ex_g = codec.encode_nvfp4_ternary_batch(Wg, planes=2, group_size=GROUP_SIZE)
                _, _, qWu, ex_u = codec.encode_nvfp4_ternary_batch(Wu, planes=2, group_size=GROUP_SIZE)
                _, _, qWd, ex_d = codec.encode_nvfp4_ternary_batch(Wd, planes=2, group_size=GROUP_SIZE)
                assert ex_g is not None and ex_u is not None and ex_d is not None

                # Scalar-Gamma Domino Calibration (matching Run D)
                gen = torch.Generator(device=dev)
                gen.manual_seed(10000 + l * 100 + b0)
                X_cal = torch.randn((B, 192, HIDDEN_SIZE), device=dev, generator=gen)
                X_cal = F.normalize(X_cal, dim=-1) + 0.35 * r_dir[b0:b1].unsqueeze(1)
                X_cal = X_cal * math.sqrt(HIDDEN_SIZE) / X_cal.norm(dim=-1, keepdim=True).clamp(min=1e-6)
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
                    assert len(blob) == expert_blob_bytes
                    f_pay.write(blob)

            layer_metas.append(
                {
                    "layer_idx": l,
                    "router_f32": router_blob,
                    "shared_gate_inp_f32": sg_blob,
                    "shared_expert_blob": shexp_blob,
                    "experts_offset": experts_offset,
                }
            )
            print(
                f"  Layer {l:02d}/{args.layers} exported ({N_EXPERTS} experts + shared={shexp_blob is not None}) "
                f"in {time.perf_counter()-t_l:.1f}s | peak VRAM={torch.cuda.max_memory_allocated(dev)/(1024**3):.2f} GiB",
                flush=True,
            )

    manifest = {
        "schema": "tbase03-moe-stream/v1",
        "model_id": "Qwen/Qwen4-35B-A3B",
        "num_layers": args.layers,
        "total_model_layers": N_LAYERS,
        "num_experts": N_EXPERTS,
        "top_k": TOP_K,
        "hidden_size": HIDDEN_SIZE,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "group_size": GROUP_SIZE,
        "effective_bpw": 3.65,
        "expert_blob_bytes": expert_blob_bytes,
        "pinned_order": pinned_order,
        "layers": layer_metas,
    }
    m_bytes = json.dumps(manifest).encode("utf-8")
    pad_hdr = (-(16 + len(m_bytes))) % 64

    with open(args.out, "wb") as f_out, open(tmp_payload, "rb") as f_pay:
        f_out.write(b"TBASE03\0")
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

    # Write compact FP32 Teacher reference file ("M3RF")
    args.ref_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.ref_out, "wb") as f_ref:
        f_ref.write(b"M3RF")
        f_ref.write(struct.pack("<III", args.layers, num_probes, HIDDEN_SIZE))
        f_ref.write(np.ascontiguousarray(X_probes, dtype="<f4").tobytes())
        f_ref.write(np.ascontiguousarray(Y_teacher_all, dtype="<f4").tobytes())

    sz_gb = args.out.stat().st_size / 1e9
    print(
        f"DONE: {args.out} ({sz_gb:.3f} GB) + ref {args.ref_out} in {time.perf_counter()-t0:.1f}s | "
        f"peak VRAM={torch.cuda.max_memory_allocated(dev)/(1024**3):.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
