# GateDiff — Zero-Noise Security & Critical-Bug PR Auditor

**Stop muting your AI reviewer.**  
GateDiff posts **at most 3 verified merge-blocker security or critical logic findings per PR**, **0 style nits**, and stays **completely silent on clean PRs**.

- **Live Web Auditor (Try on any public GitHub PR)**: https://gatediff.laplace-labs.com
- **Zero Per-PR Tax**: Open-source Action is **$0 forever** (no LLM API key required). Pro Early Access is **$49/mo flat unlimited PRs** (no $1–$3/PR billing surprises when your team ships dozens of AI-assisted PRs/day).

---

## Why GateDiff Exists

| Tool | Common Developer Complaint | GateDiff Approach |
| :--- | :--- | :--- |
| **CodeRabbit** | *"Walls of style nits on bigger PRs — we almost muted it after a week."* | **Hard cap: max 3 merge-blockers/PR, 0 style nits.** Silent on clean PRs. |
| **Greptile** | *"$1–$3 per review adds up fast with Claude Code / Cursor PR volume."* | **$0 Open Source Action** · **$49/mo flat team unlimited** (Pro). |
| **Semgrep** | *"Regex false positives like flagging `description` as DES crypto or `container.key` as a private key."* | **Strict precision gates + Stage-2 witness verification** immune to noisy regex traps. |

---

## Add to GitHub Actions in 30 Seconds ($0 Free)

Create `.github/workflows/gatediff.yml` in your repository:

```yaml
name: GateDiff Security Gate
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
          # Optional: fail CI check when >=1 merge-blocker is verified
          fail-on-blocker: "false"
          # Optional: attach any OpenAI-compatible LLM (local vLLM or cloud) for Stage-2 witness filtering
          # llm-url: ${{ secrets.GATEDIFF_LLM_URL }}
          # llm-key: ${{ secrets.GATEDIFF_LLM_KEY }}
```

---

## CLI Usage (Local / CI)

```bash
git clone https://github.com/Laplace-Labs-inc/gatediff.git && cd gatediff && go build -o gatediff ./cmd/gatediff

# Scan any public GitHub PR directly
gatediff --pr-url https://github.com/owner/repo/pull/123 --format markdown

# Scan local git diff
git diff main...HEAD | gatediff --format markdown --exit-on-blocker
```

---

## Pipeline Architecture

1. **Stage 1 — Deterministic Precision Gates (`v0.1`, `<5ms`, `$0`)**:
   - 12 high-signal security & critical logic rules across **Go, TypeScript/JavaScript, Python, Rust** (`SEC-SQLI`, `SEC-CMD`, `SEC-SECRET`, `SEC-AUTH-TIMING`, `SEC-PATH-SSRF`, `SEC-XSS-EVAL`, `SEC-TLS-INSECURE`, `BUG-ERR-SWALLOW`, `BUG-RESOURCE-LEAK`, `BUG-MUTEX-LOCK`, `BUG-RUST-UNWRAP`, `BUG-FAILOPEN-AUTH`).
   - Test/fixture noise suppression, deduplication, and a hard cap of **3 merge-blockers per PR**.
2. **Stage 2 — Optional LLM Witness Cross-Verifier (`GATEDIFF_LLM_URL`)**:
   - Sends only Stage-1 candidates to an OpenAI-compatible endpoint to falsify false positives and attach exploit triggers + minimal fixes.
3. **Pro Engine (Early Access — Deep Rust & Go Formal-ish Pipeline)**:
   - Interprocedural **IR / CFG / MiniSSA / DevirtCallGraph** extraction for Rust & Go (`auth_verify`, `arithmetic`, `state_lifecycle`, `asymmetry_mining`) → domain-specific **Falsification Probes** → executable **PoC test (`go test` / `cargo test`) + minimal patch `.diff`** synthesis.
   - Join Early Access at https://gatediff.laplace-labs.com

---

## License

MIT — see [LICENSE](LICENSE).
