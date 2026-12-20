# GateDiff Launch Copy (Ready to Post — Show HN / Reddit / X)

> **Goal**: Test real developer demand in 48 hours without spending $1 on ads. Track real clicks, PR scans, GitHub stars/installs, and Early Access signups via Telegram alerts & `GET https://gatediff.laplace-labs.com/api/metrics`.

---

## 1. Show HN (`https://news.ycombinator.com/submit`)

- **Title**: `Show HN: GateDiff – Zero-noise security & bug PR auditor (max 3 blockers, 0 style nits)`
- **URL**: `https://gatediff.laplace-labs.com`
- **First Comment (paste right after submitting)**:
```text
Hi HN! I built GateDiff because I kept muting AI PR review bots after a week of style nits ("rename u to userObj", "add docstring") — and watching per-PR pricing ($1-$3/review) spike as teams ship more AI-assisted PRs.

GateDiff takes the opposite approach:
1. Hard noise cap: max 3 verified merge-blocker findings per PR, 0 style nits, and completely silent on clean PRs.
2. Stage-1 deterministic gates (<5ms, $0 API key) across Go, TypeScript/JS, Python, and Rust for real merge-blockers (SQLi, shell injection, non-constant-time HMAC comparisons, path traversal/SSRF, real credential leaks, swallowed DB/auth errors, unclosed rows/locks, Rust unwrap/narrowing casts) — while explicitly avoiding classic regex FPs like flagging "description" as DES or "container.key" as a private key.
3. Optional Stage-2 LLM witness verifier (bring any OpenAI-compatible local vLLM or cloud endpoint via GATEDIFF_LLM_URL) to falsify FPs and attach exploit triggers.

You can try it immediately on any public GitHub PR URL at https://gatediff.laplace-labs.com or drop the open-source GitHub Action into any repo in 30 seconds:
- Repo: https://github.com/Laplace-Labs-inc/gatediff
- Live dogfood PR showing GateDiff commenting on a vulnerable Go PR: https://github.com/Laplace-Labs-inc/gatediff/pull/1

I'm also working on wiring my deeper Rust & Go interprocedural IR/CFG/MiniSSA + falsification-probe + PoC/patch engine into a Pro tier if there's real demand. Brutally honest feedback welcome — what false positives or missing blocker rules would make you actually keep this enabled in CI?
```

---

## 2. Reddit (`r/ExperiencedDevs` / `r/codereview` / `r/golang`)

- **Title**: `I got tired of muting AI PR bots over walls of style nits, so I built a zero-noise GitHub Action (max 3 merge-blockers, 0 nits)`
- **Body**:
```text
Every AI PR reviewer I've tried recently suffers from the same two problems:
1. On medium/large PRs, they dump 15-25 comments where 80% are style nits or false positives, so engineers immediately stop reading them.
2. Per-review pricing ($1-$3/PR) gets painful fast if your team uses Claude Code/Cursor and opens lots of small PRs.

So I built an open-source, zero-noise alternative called GateDiff:
- Runs in <5ms with $0 API keys (deterministic Stage-1 security & critical-bug gates for Go/TS/Python/Rust) + optional Stage-2 LLM witness verifier if you want to hook up a local/cloud model.
- Hard cap of 3 merge-blockers per PR. Zero style/naming/docstring comments. Completely silent on clean PRs.
- Live demo (paste a diff or any public GitHub PR URL): https://gatediff.laplace-labs.com
- GitHub Action (`uses: Laplace-Labs-inc/gatediff@v0.1.0`): https://github.com/Laplace-Labs-inc/gatediff
- Example PR where it caught 3 blockers with 0 nits: https://github.com/Laplace-Labs-inc/gatediff/pull/1

Curious if other teams have hit the same alert fatigue with CodeRabbit/Greptile/Semgrep — and which blocker classes you'd want added next (e.g., deeper Go/Rust callgraph & race checks)?
```

---

## 3. X / Twitter Short Thread

```text
Most AI PR reviewers fail for one reason: alert fatigue.
18 style nits hide the 1 real SQLi or timing-attack bug.

So I built GateDiff — a zero-noise security & critical-bug PR auditor:
- Hard cap: max 3 merge-blockers/PR
- 0 style nits (silent on clean PRs)
- <5ms Stage-1 deterministic gates ($0 API key) + optional Stage-2 LLM witness
- Drop-in GitHub Action: `uses: Laplace-Labs-inc/gatediff@v0.1.0`

Try it live on any public GitHub PR: https://gatediff.laplace-labs.com
Repo: https://github.com/Laplace-Labs-inc/gatediff
Live demo PR: https://github.com/Laplace-Labs-inc/gatediff/pull/1
```
