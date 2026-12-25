"""Evaluate Stream-BitDistill Qwen4-35B-A3B `.basalt` packs on the exact 34-task D1-D5 Arena."""

from __future__ import annotations

import argparse
import atexit
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, List, Optional

import httpx

PITSPEC_ROOT = Path("/home/jinhyeok/.gemini/antigravity/scratch/pitspec-slm-factory")
BASALT_DIR = Path("/home/jinhyeok/basalt")

sys.path.insert(0, str(PITSPEC_ROOT))
sys.path.insert(0, str(PITSPEC_ROOT / "src"))

from arena.tasks import (  # noqa: E402
    D1_EXTRACT_TASKS,
    D2_CONTEXT_TASKS,
    D3_CODING_TASKS,
    D4_KOREAN_TASKS,
    D5_REASONING_TASKS,
    FULL_HANDBOOK_TEXT,
    GPUEnergyMeter,
    extract_python_code,
    grade_d1,
    grade_d2,
    grade_d4,
    grade_d5,
    run_python_tests,
)
from pitspec_slm.distill import QUOTE_SYSTEM_PROMPT  # noqa: E402


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    lib_dirs: list[str] = []
    for base in [
        BASALT_DIR / ".venv" / "lib",
        Path("/home/jinhyeok/qwen4-ternary-forge/.venv/lib"),
    ]:
        if base.exists():
            for p in base.rglob("nvidia/*/lib"):
                if p.is_dir():
                    lib_dirs.append(str(p))
    lib_dirs.append("/usr/lib/wsl/lib")
    if env.get("LD_LIBRARY_PATH"):
        lib_dirs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
    return env


def _start_basalt(cfg_path: Path, log_path: Path, port: int, alias: str) -> subprocess.Popen:
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(BASALT_DIR / "bin" / "basalt"), "serve", "--config", str(cfg_path)],
        cwd=str(BASALT_DIR),
        env=_build_env(),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    t0 = time.perf_counter()
    with httpx.Client(timeout=5.0) as client:
        while time.perf_counter() - t0 < 150.0:
            if proc.poll() is not None:
                log_f.close()
                raise RuntimeError(
                    f"Basalt exited early ({proc.returncode}):\n{log_path.read_text(errors='ignore')[-2500:]}"
                )
            try:
                r = client.get(f"http://127.0.0.1:{port}/v1/models")
                if r.status_code == 200:
                    print(f"[Basalt {alias}] ready in {time.perf_counter() - t0:.1f}s", flush=True)
                    return proc
            except Exception:
                pass
            time.sleep(1.0)
    raise TimeoutError(f"Basalt failed to start within 150s; log tail:\n{log_path.read_text(errors='ignore')[-1500:]}")


def _stop_basalt(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass


def _call_basalt(
    client: httpx.Client,
    url: str,
    alias: str,
    system: str,
    user: str,
    max_tokens: int = 1800,
    reasoning_effort: str = "medium",
    temperature: float = 0.0,
    reasoning_budget_tokens: Optional[int] = None,
) -> tuple[str, int]:
    payload: dict[str, Any] = {
        "model": alias,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if reasoning_budget_tokens is not None:
        payload["reasoning_budget_tokens"] = reasoning_budget_tokens
    r = client.post(url, json=payload)
    r.raise_for_status()
    d = r.json()
    msg = d["choices"][0]["message"]
    text = msg.get("content") or ""
    toks = int(d.get("usage", {}).get("completion_tokens", 0))
    return text, toks


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Stream-BitDistill Qwen4-35B on D1-D5 Arena")
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--alias", required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--domains", default="d3", help="Comma-separated subset of d1,d2,d3,d4,d5")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--drafter", default="dflash2")
    ap.add_argument("--expert-profile", default="")
    args = ap.parse_args()

    domains: List[str] = [d.strip().lower() for d in args.domains.split(",") if d.strip()]
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    cfg_path = args.out_json.parent / f"_cfg_{args.alias}.json"
    log_path = args.out_json.parent / f"_basalt_{args.alias}.log"

    model_cfg: dict[str, Any] = {
        "alias": args.alias,
        "model": str(args.model_path.resolve()),
        "gpu": 0,
        "kv": "nvfp4",
        "max-context": 32768,
        "max-running": 2,
        "ple-io": "direct",
        "drafter": args.drafter,
        "vision": "dynamic",
        "temperature": 0.0,
    }
    if args.expert_profile:
        model_cfg["expert-profile"] = args.expert_profile

    cfg = {
        "version": 2,
        "models": [model_cfg],
        "server": {"host": "127.0.0.1", "port": args.port},
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    # Merge into existing JSON if adding more domains
    if args.out_json.exists():
        report: dict[str, Any] = json.loads(args.out_json.read_text(encoding="utf-8"))
    else:
        report = {
            "model": args.alias,
            "file": args.model_path.name,
            "hardware": f"RTX 5070 Ti Laptop 12GB (Basalt + {args.drafter})",
        }

    proc = _start_basalt(cfg_path, log_path, args.port, args.alias)
    atexit.register(_stop_basalt, proc)

    def _sig_handler(_signum: int, _frame: Any) -> None:
        _stop_basalt(proc)
        raise SystemExit(128 + _signum)

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)
    try:
        with httpx.Client(timeout=240.0) as client:
            warm_txt, _ = _call_basalt(client, url, args.alias, "", "Say hello in one word.", max_tokens=16, reasoning_effort="none")
            print(f"  [warmup] {warm_txt.strip()[:80]!r}", flush=True)

            if "d1" in domains:
                with GPUEnergyMeter() as m:
                    toks, passed, det = 0, 0, []
                    for t in D1_EXTRACT_TASKS:
                        raw, nt = _call_basalt(client, url, args.alias, QUOTE_SYSTEM_PROMPT, t["text"], max_tokens=260, reasoning_effort="none")
                        toks += nt
                        ok, info = grade_d1(raw, t)
                        passed += int(ok)
                        det.append({"id": t["id"], "ok": ok, **info})
                e = m.summary()
                report["d1"] = {
                    "pass": passed,
                    "total": len(D1_EXTRACT_TASKS),
                    "output_tokens": toks,
                    "tok_per_sec": round(toks / max(e["elapsed_s"], 1e-3), 1),
                    "energy": e,
                    "details": det,
                }
                print(
                    f"  [{args.alias} D1 Extract] {passed}/{len(D1_EXTRACT_TASKS)} | "
                    f"{e['elapsed_s']}s | {report['d1']['tok_per_sec']} tok/s | VRAM={e['peak_vram_mib']} MiB",
                    flush=True,
                )

            if "d2" in domains:
                d2_sys = "너는 기업 규정 정밀 분석기다. 제공된 문서만을 근거로 예외 조항까지 모두 확인한 뒤 요청된 순수 JSON만 출력하라."
                with GPUEnergyMeter() as m:
                    toks, passed, det = 0, 0, []
                    for t in D2_CONTEXT_TASKS:
                        raw, nt = _call_basalt(
                            client, url, args.alias, d2_sys,
                            f"[문서]\n{FULL_HANDBOOK_TEXT}\n\n[질문]\n{t['question']}",
                            max_tokens=600, reasoning_effort="low",
                        )
                        toks += nt
                        ok, info = grade_d2(raw, t)
                        passed += int(ok)
                        det.append({"id": t["id"], "ok": ok, **info})
                e = m.summary()
                report["d2"] = {
                    "pass": passed,
                    "total": len(D2_CONTEXT_TASKS),
                    "output_tokens": toks,
                    "tok_per_sec": round(toks / max(e["elapsed_s"], 1e-3), 1),
                    "energy": e,
                    "details": det,
                }
                print(
                    f"  [{args.alias} D2 Context] {passed}/{len(D2_CONTEXT_TASKS)} | "
                    f"{e['elapsed_s']}s | {report['d2']['tok_per_sec']} tok/s | VRAM={e['peak_vram_mib']} MiB",
                    flush=True,
                )

            if "d3" in domains:
                d3_sys = "너는 시니어 Python 백엔드 엔지니어다. 모든 엣지 케이스를 고려해 완전하고 버그 없는 Python 코드만 ```python ... ``` 블록에 작성하라."
                with GPUEnergyMeter() as m:
                    toks, passed, det = 0, 0, []
                    for t in D3_CODING_TASKS:
                        raw, nt = _call_basalt(
                            client, url, args.alias, d3_sys, t["prompt"],
                            max_tokens=3200, reasoning_effort="medium", reasoning_budget_tokens=1024,
                        )
                        toks += nt
                        code = extract_python_code(raw)
                        forbid = t["id"] == "D3_03_expr_eval"
                        hid_ok, err = run_python_tests(code, t["public_tests"] + "\n" + t["hidden_tests"], forbid_eval=forbid)
                        passed += int(hid_ok)
                        det.append({"id": t["id"], "hidden_ok": hid_ok, "err": "" if hid_ok else err[:300]})
                        print(f"    D3 {t['id']}: {'PASS' if hid_ok else 'FAIL'} ({nt} tok)", flush=True)
                e = m.summary()
                report["d3"] = {
                    "pass": passed,
                    "total": len(D3_CODING_TASKS),
                    "output_tokens": toks,
                    "tok_per_sec": round(toks / max(e["elapsed_s"], 1e-3), 1),
                    "energy": e,
                    "details": det,
                }
                print(
                    f"  [{args.alias} D3 Coding]  {passed}/{len(D3_CODING_TASKS)} | "
                    f"{e['elapsed_s']}s | {report['d3']['tok_per_sec']} tok/s | VRAM={e['peak_vram_mib']} MiB",
                    flush=True,
                )

            if "d4" in domains:
                d4_sys = "너는 한국어 비즈니스 문구 전문가다. 모든 글자 수·필수 포함어·금지어·불릿 개수 제약을 한 글자도 빠짐없이 정확히 지켜 본문만 출력하라."
                with GPUEnergyMeter() as m:
                    toks, passed, det = 0, 0, []
                    for t in D4_KOREAN_TASKS:
                        raw, nt = _call_basalt(client, url, args.alias, d4_sys, t["prompt"], max_tokens=1000, reasoning_effort="low")
                        toks += nt
                        ok, fails = grade_d4(raw, t)
                        passed += int(ok)
                        det.append({"id": t["id"], "ok": ok, "fails": fails})
                e = m.summary()
                report["d4"] = {
                    "pass": passed,
                    "total": len(D4_KOREAN_TASKS),
                    "output_tokens": toks,
                    "tok_per_sec": round(toks / max(e["elapsed_s"], 1e-3), 1),
                    "energy": e,
                    "details": det,
                }
                print(
                    f"  [{args.alias} D4 Korean]  {passed}/{len(D4_KOREAN_TASKS)} | "
                    f"{e['elapsed_s']}s | {report['d4']['tok_per_sec']} tok/s | VRAM={e['peak_vram_mib']} MiB",
                    flush=True,
                )

            if "d5" in domains:
                d5_sys = "너는 수학·논리 경시대회 전문가다. 단계적으로 정확히 풀고 마지막 줄에 반드시 `FINAL_ANSWER: <답>` 형식으로 답하라."
                with GPUEnergyMeter() as m:
                    toks, passed, det = 0, 0, []
                    for t in D5_REASONING_TASKS:
                        raw, nt = _call_basalt(
                            client, url, args.alias, d5_sys, t["prompt"],
                            max_tokens=4096, reasoning_effort="high", reasoning_budget_tokens=2048,
                        )
                        toks += nt
                        ok, info = grade_d5(raw, t)
                        passed += int(ok)
                        det.append({"id": t["id"], "ok": ok, **info})
                e = m.summary()
                report["d5"] = {
                    "pass": passed,
                    "total": len(D5_REASONING_TASKS),
                    "output_tokens": toks,
                    "tok_per_sec": round(toks / max(e["elapsed_s"], 1e-3), 1),
                    "energy": e,
                    "details": det,
                }
                print(
                    f"  [{args.alias} D5 Reason]  {passed}/{len(D5_REASONING_TASKS)} | "
                    f"{e['elapsed_s']}s | {report['d5']['tok_per_sec']} tok/s | VRAM={e['peak_vram_mib']} MiB",
                    flush=True,
                )

            present = [k for k in ["d1", "d2", "d3", "d4", "d5"] if k in report]
            if present:
                total_pass = sum(report[k]["pass"] for k in present)
                total_tasks = sum(report[k]["total"] for k in present)
                total_s = round(sum(report[k]["energy"]["elapsed_s"] for k in present), 2)
                total_j = round(sum(report[k]["energy"]["energy_joules"] for k in present), 1)
                report["summary"] = {
                    "domains": present,
                    "total_pass": total_pass,
                    "total_tasks": total_tasks,
                    "accuracy_pct": round(100.0 * total_pass / max(total_tasks, 1), 1),
                    "total_elapsed_s": total_s,
                    "total_energy_j": total_j,
                }
                print(
                    f"\n=== [{args.alias}] TOTAL ({','.join(present)}): "
                    f"{total_pass}/{total_tasks} ({report['summary']['accuracy_pct']}%) | "
                    f"{total_s}s | {total_j} J ===",
                    flush=True,
                )

        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"SAVED -> {args.out_json}", flush=True)
    finally:
        _stop_basalt(proc)
        print(f"[Basalt {args.alias}] stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
