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

---

## 4. Reddit — `r/golang` (Go-Native Engineering Angle)

- **Title**: `GateDiff: A zero-dependency Go stdlib PR security gate (max 3 blockers, 0 style nits, <5ms)`
- **Body**:
```text
I kept muting AI PR review bots after a week of style nits ("rename r to req", "add doc comment"), while per-PR pricing ($1-$3/review) started adding up as our team opened more small PRs.

So I built GateDiff — a zero-dependency Go stdlib CLI & GitHub Action focused strictly on merge-blocking security and reliability bugs, with a hard cap of 3 comments per PR and complete silence on clean PRs:

- Catches real Go merge-blockers in <5ms ($0 API key):
  - Multi-line & inline SQL interpolation (`fmt.Sprintf("SELECT ...")` -> `db.Query`) while explicitly excluding `r.URL.Query()` and parameterized `$1`/`?` queries
  - Non-constant-time token/signature comparisons (`==` instead of `hmac.Equal` / `subtle.ConstantTimeCompare`)
  - Swallowed DB/tx errors (`_ = db.Exec(...)`, `_, _ = db.Exec(...)`)
  - Unclosed `sql.Rows` / `http.Response.Body` and missing `defer tx.Rollback()` or `defer mu.Unlock()`
  - Fail-open auth branches (`if err != nil { return true }`)
  - Hardcoded live credentials while avoiding classic regex FPs (e.g., `description` flagged as DES or `container.key` as a private key)
- Optional Stage-2 LLM witness cross-verifier (`GATEDIFF_LLM_URL`) if you want to pipe Stage-1 candidates through a local vLLM/Ollama or cloud model to filter FPs.

Links:
- Repo & GitHub Action (`uses: Laplace-Labs-inc/gatediff@v0.1.0`): https://github.com/Laplace-Labs-inc/gatediff
- Live web workbench (try on any public GitHub PR): https://gatediff.laplace-labs.com
- Live dogfood PR showing GateDiff catching 3 blockers with 0 nits: https://github.com/Laplace-Labs-inc/gatediff/pull/1

v0.1 is intentionally lightweight to validate whether zero-noise UX actually keeps devs from muting CI bots; next step is wiring our deeper Go/Rust interprocedural CFG/SSA + falsification-probe engine. Would love brutal Go-dev feedback on false positives or missing Go blocker classes!
```

---

## 5. Reddit — `r/SideProject` (Indie Builder / Fast-Follower Angle)

- **Title**: `I got tired of muting AI PR review bots over style nits & $3/PR bills, so I shipped a zero-noise GitHub Action in Go`
- **Body**:
```text
Every AI PR reviewer I tried recently ended up muted by my team within a week: 15-20 style nits per PR drown out the 1 real security bug, and usage-based pricing ($1-$3/PR) gets brutal when you're shipping lots of AI-assisted PRs.

So I built GateDiff — an open-source, zero-noise PR security gate:
- Hard cap: max 3 merge-blockers per PR, 0 style nits, completely silent on clean PRs
- Runs in <5ms with $0 API keys (Go stdlib deterministic gates) + optional Stage-2 LLM witness verifier
- 30-second GitHub Action: `uses: Laplace-Labs-inc/gatediff@v0.1.0`

You can test it live on any public GitHub PR URL here (no signup):
- Live workbench: https://gatediff.laplace-labs.com
- GitHub repo: https://github.com/Laplace-Labs-inc/gatediff
- Live demo PR #1: https://github.com/Laplace-Labs-inc/gatediff/pull/1

I'm testing whether devs actually prefer a strict "max 3 blockers, 0 nits" contract before investing more into a Pro tier (deeper Rust/Go CFG analysis + automated PoC/patch synthesis at a flat $49/mo). Brutally honest feedback welcome!
```

---

## 6. GeekNews (`https://news.hada.io/show`) — 한국어 Show GN 원고

- **제목**: `Show GN: GateDiff - 스타일 잔소리 0개, 머지 차단 보안·치명 버그만 최대 3건 잡는 제로-노이즈 PR 감사 GitHub Action`
- **URL**: `https://gatediff.laplace-labs.com`
- **본문**:
```text
안녕하세요! 최근 AI 코드리뷰 봇(CodeRabbit, Greptile 등)을 쓰면서 크게 두 가지에 지쳐 직접 만든 오픈소스 GitHub Action **GateDiff**를 공유합니다.

1. PR이 조금만 커져도 변수명·주석 같은 사소한 스타일 잔소리(nitpick)가 15~20개씩 쏟아져 결국 알림을 끄게 됨
2. AI 코딩 도구로 PR 수가 늘어나면서 PR당 과금($1~$3/리뷰) 부담이 급격히 커짐

그래서 **GateDiff**는 정반대 철학으로 설계했습니다:
- **하드 노이즈 캡**: PR당 머지 차단급(CRITICAL/HIGH) 보안·치명 버그만 **최대 3건**, 스타일 잔소리 **0건**, 깨끗한 PR에는 **코멘트 0개(완전 침묵)**
- **Stage-1 결정론적 게이트 (<5ms, API 키 $0)**: Go 표준 라이브러리 단일 바이너리로 Go / TS / JS / Python / Rust의 SQLi(멀티라인 `fmt.Sprintf` 포함, `r.URL.Query()`·`$1` 파라미터화 쿼리 오탐 제외), 셸 인젝션, 비상수시간 토큰 비교(`==`), DB 에러 삼킴(`_, _ = db.Exec`), 리소스/Mutex 누수, Rust `.unwrap()`·정수 절삭 등을 즉시 차단
- **Stage-2 선택적 LLM 위트니스 검증**: `GATEDIFF_LLM_URL`에 로컬 vLLM/SLM이나 클라우드 OpenAI 호환 API를 연결하면 Stage-1 후보만 교차 검증해 오탐을 한 번 더 거름

직접 체험해 보실 수 있습니다:
- **웹 라이브 워크벤치** (아무 공개 GitHub PR URL이나 붙여 넣어 즉시 테스트): https://gatediff.laplace-labs.com
- **GitHub 저장소 & 30초 Action** (`uses: Laplace-Labs-inc/gatediff@v0.1.0`): https://github.com/Laplace-Labs-inc/gatediff
- **실제 취약 Go PR에 GateDiff가 3건만 딱 짚은 데모 PR #1**: https://github.com/Laplace-Labs-inc/gatediff/pull/1

v0.1 오픈소스로 "제로-노이즈 PR 게이트" UX의 실제 수요를 먼저 검증하고 있으며, 수요가 확인되면 기존에 개발해 둔 Rust/Go 교차-함수 IR·CFG·MiniSSA + 도메인 반증(Falsification) + 재현 PoC·최소 패치 생성 엔진을 Pro 백엔드로 연동할 계획입니다. 오탐 사례나 꼭 들어가야 할 차단 규칙 피드백 주시면 적극 반영하겠습니다!
```
