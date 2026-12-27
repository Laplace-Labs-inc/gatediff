#!/usr/bin/env python3
"""Zero-dependency release & traction monitor for Laplace-Labs-inc/gatediff.

Queries GitHub repo/traffic/release stats via `gh api` plus live Pingora gateway
telemetry (`gatediff.laplace-labs.com`), prints a concise summary table, and
appends a timestamped JSON snapshot to `dist/metrics/release_snapshots.jsonl`.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO = "Laplace-Labs-inc/gatediff"
GATEWAY_HEALTH_URL = "https://gatediff.laplace-labs.com/v1/cartridges/health"
REGISTRY_API_URL = "https://gatediff.laplace-labs.com/api/registry"
SNAPSHOT_PATH = Path("/home/jinhyeok/mvp-lab/pr-guard/dist/metrics/release_snapshots.jsonl")


def gh_api(endpoint: str) -> Any:
    proc = subprocess.run(
        ["gh", "api", endpoint],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if proc.returncode != 0:
        return {"error": proc.stderr.strip() or f"exit {proc.returncode}"}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"raw": proc.stdout.strip()}


def http_json(url: str) -> Any:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "gatediff-monitor/0.2.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def main() -> int:
    now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    repo = gh_api(f"repos/{REPO}")
    views = gh_api(f"repos/{REPO}/traffic/views")
    clones = gh_api(f"repos/{REPO}/traffic/clones")
    referrers = gh_api(f"repos/{REPO}/traffic/popular/referrers")
    releases = gh_api(f"repos/{REPO}/releases")
    issues = gh_api(f"repos/{REPO}/issues?state=all&per_page=10")
    gateway = http_json(GATEWAY_HEALTH_URL)
    registry = http_json(REGISTRY_API_URL)

    rel_summary = {}
    if isinstance(releases, list):
        for rel in releases:
            tag = rel.get("tag_name", "unknown")
            assets = [
                {
                    "name": a.get("name"),
                    "downloads": a.get("download_count", 0),
                    "size_bytes": a.get("size", 0),
                }
                for a in rel.get("assets", [])
            ]
            rel_summary[tag] = {
                "published_at": rel.get("published_at"),
                "total_downloads": sum(a["downloads"] for a in assets),
                "assets": assets,
            }

    reg_count = (
        len(registry.get("protocols", []))
        if isinstance(registry, dict) and isinstance(registry.get("protocols"), list)
        else (len(registry) if isinstance(registry, list) else None)
    )

    snapshot = {
        "timestamp_utc": now_utc,
        "repo": {
            "stars": repo.get("stargazers_count"),
            "forks": repo.get("forks_count"),
            "open_issues": repo.get("open_issues_count"),
            "pushed_at": repo.get("pushed_at"),
        },
        "traffic_14d": {
            "views": views.get("count") if isinstance(views, dict) else None,
            "unique_visitors": views.get("uniques") if isinstance(views, dict) else None,
            "clones": clones.get("count") if isinstance(clones, dict) else None,
            "unique_cloners": clones.get("uniques") if isinstance(clones, dict) else None,
            "referrers": referrers if isinstance(referrers, list) else [],
        },
        "releases": rel_summary,
        "issues_count": len(issues) if isinstance(issues, list) else None,
        "gateway": gateway,
        "registry_protocols": reg_count,
    }

    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SNAPSHOT_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(snapshot, ensure_ascii=False) + "\n")

    print(f"=== GateDiff Release Monitor ({now_utc}) ===")
    print(
        f"Repo: stars={snapshot['repo']['stars']} | forks={snapshot['repo']['forks']} | "
        f"open_issues={snapshot['repo']['open_issues']} | pushed={snapshot['repo']['pushed_at']}"
    )
    t = snapshot["traffic_14d"]
    print(
        f"Traffic (14d): views={t['views']} (uniques={t['unique_visitors']}) | "
        f"clones={t['clones']} (uniques={t['unique_cloners']})"
    )
    if t["referrers"]:
        refs = ", ".join(f"{r.get('referrer')}:{r.get('count')}/{r.get('uniques')}" for r in t["referrers"])
        print(f"Referrers: {refs}")
    for tag, info in rel_summary.items():
        assets_str = ", ".join(f"{a['name']}={a['downloads']}" for a in info["assets"])
        print(f"Release {tag} (total_dl={info['total_downloads']}): {assets_str}")
    if isinstance(gateway, dict) and gateway.get("ok"):
        print(
            f"Pingora Gateway: ok=True | packs={gateway.get('packs_loaded')} | "
            f"streams={gateway.get('streams_served')} | bytes={gateway.get('bytes_streamed')} | "
            f"zero_egress_rejects={gateway.get('zero_egress_rejections')} | registry_protocols={reg_count}"
        )
    else:
        print(f"Pingora Gateway: {gateway}")
    print(f"Saved snapshot -> {SNAPSHOT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
