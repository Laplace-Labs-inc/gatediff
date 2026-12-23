# Laplace Registry / GateDiff v0.2 — Research-First Launch Copy (HN / X / GeekNews / Reddit)

> **Strategy**: Lead with **primary empirical research** (`https://gatediff.laplace-labs.com/report`), NOT a generic product pitch. Every claim links directly to live public GitHub `go.mod` / `Cargo.toml` manifests and commit SHAs (zero FUD, 100% verifiable).

---

## 1. Hacker News (`https://news.ycombinator.com/submit`)

- **Title (66 chars, no `Show HN:` prefix)**: `The go.mod replace blindspot across 26 Rust and Go L1/rollup repos`
- **URL**: `https://gatediff.laplace-labs.com/report`
- **Text**: *(leave blank — HN rule)*
- **Author First Comment (post immediately after submitting)**:
```text
Author here. While building a Rust/Go differential security verifier for L1/rollup codebases, I noticed why downstream forks keep getting hit weeks after upstream security patches (like the Aug 2026 Cosmos EVM wave and the Nov 2026 op-reth state-root bug):

Production chains intentionally pin older SDK generations and use `go.mod replace =>` shadow forks (e.g., `cosmos/go-ethereum`, `sei-protocol/go-ethereum`, `celestiaorg/cosmos-sdk`, `dydxprotocol/ibc-go`) so blind upgrades don't break consensus determinism. That's completely rational — but it breaks every version-string SCA scanner (`Dependabot`, `govulncheck`, `cargo audit`), because semver ranges can't tell whether a manual cherry-pick onto a custom fork missed a sibling path.

At the same time, protocol teams can't send embargoed security-patch branches to cloud AI PR bots without risking a pre-disclosure leak.

So we indexed 26 active mainnet Rust/Go repos into a public release & pin-parity registry (https://gatediff.laplace-labs.com) and tested a zero-egress local verification architecture: a deterministic Rust/Go AST/CFG pre-filter paired with a signed ~1.14 MB domain cartridge (82 KB 25% MoE expert routing map + 1.58-bit falsification chip + Protocol Invariant DSL) running on a local 12 GB GPU with 0 bytes of source-code egress.

One unexpected ML finding from profiling Qwen4-35B-A3B across 40 layers: Rust/Go security falsification recruits a 33.9% exclusive expert circuit (21.7/64 experts/layer absent from both Python coding and Olympiad math packs), lifting runtime VRAM hit-rate from 79.7% (generic coding pack) to 96.4% at 6.5 GB VRAM.

Every commit SHA and manifest pin in the report links straight to GitHub. Happy to answer questions on the fork data, the deterministic rules, or the local MoE cartridge tradeoffs (including where 25% single-file slices still fall short on cross-file callgraphs).
```

---

## 2. X / Twitter Forensic Thread (5 Tweets)

**Tweet 1/5**:
```text
L2BEAT tracks on-chain multisigs and timelocks.
Nobody tracks code-level `go.mod replace` shadow forks across L1s & rollups.

We indexed 26 live Rust & Go mainnet repos (OP Stack, Reth, Cosmos, Solana, Sui, Bridges). Here's what the live manifests actually show 🧵👇
https://gatediff.laplace-labs.com/report
```

**Tweet 2/5**:
```text
2/5 Upstream baselines today:
• cosmos-sdk v0.55.2
• cometbft v0.40.1
• ibc-go v11.3.0
• op-geth v1.101702.3
• reth v2.12.1

Meanwhile, major production chains intentionally pin prior generations or divert via `go.mod replace =>` to protect consensus determinism:
• cosmos/evm: go-ethereum => cosmos/go-ethereum v1.17.2-cosmos-0
• sei-chain: go-ethereum => sei-protocol/go-ethereum v1.17.10-sei-3
• celestia-app: cosmos-sdk v0.50.14 + celestiaorg/cosmos-sdk replace
• dydx v4-chain: cosmos-sdk v0.50.11 + dydxprotocol/ibc-go/v8 replace
• osmosis: cosmos-sdk v0.50.15 + custom store fork
```

**Tweet 3/5**:
```text
3/5 This isn't FUD — pinning consensus deps is rational engineering.
The real problem is the blindspot it creates:

1) Dependabot / govulncheck / cargo audit check semver strings, so they go blind on manual cherry-picks & sibling-path variants.
2) Foundations can't send embargoed patch branches to cloud AI PR bots (0-day leak risk).
```

**Tweet 4/5**:
```text
4/5 So we built two things:
1. A live, zero-FUD 26-protocol release & pin-parity registry (every SHA & manifest clickable + free README SVG badges): https://gatediff.laplace-labs.com
2. A zero-egress local verifier: deterministic Rust/Go AST/CFG invariants + signed 1.14 MB domain cartridge (.cart) running on a local 12 GB GPU (6.5 GB VRAM, 96.4% MoE expert hit-rate, 0 bytes source egress).
```

**Tweet 5/5**:
```text
5/5 Try the deterministic diff workbench on real op-reth state-root prune, bridge fast-path nonce bypass, or Cosmos CacheContext rollback bugs right in the browser — or drop the MIT open-source GitHub Action into CI:

Live Registry: https://gatediff.laplace-labs.com
Full Report: https://gatediff.laplace-labs.com/report
Open-Source CLI/Action: https://github.com/Laplace-Labs-inc/gatediff
```

---

## 3. GeekNews (`https://news.hada.io/write`) — 한국어 기술 리포트 원고

- **제목**: `26개 Rust/Go 블록체인·롤업 레포의 go.mod replace 포크 사각지대와 제로-이그레스 로컬 검증`
- **URL**: `https://gatediff.laplace-labs.com/report`
- **본문**:
```text
최근 대형 메인넷·롤업 보안 사고(2026년 8월 Cosmos EVM 다운스트림 연쇄 해킹, 11월 op-reth State Root 버그 등)의 공통점은 업스트림 패치 이후 커스텀 다운스트림 포크에 반영되는 시차(Patch-Diffing Window)에서 터진다는 점입니다.

실제 26개 주요 Rust/Go L1·롤업·브릿지 공개 레포의 `go.mod` / `Cargo.toml`과 커밋 해시를 전수 파싱해 정리한 실측 리포트와 라이브 레지스트리를 공유합니다.

- **핵심 발견 (`go.mod replace` 사각지대)**: 주요 메인넷들은 컨센서스 결정론을 지키기 위해 의도적으로 구세대 SDK(`cosmos-sdk v0.50.x` vs 업스트림 `v0.55.2`)나 자체 `replace =>` 포크(`cosmos/go-ethereum`, `sei-protocol/go-ethereum`, `celestiaorg/cosmos-sdk`, `dydxprotocol/ibc-go` 등)를 유지합니다. 문제는 이 구조에서 기존 버전 문자열 기반 SCA(`Dependabot`, `govulncheck`, `cargo audit`)가 수동 백포트 누락과 형제 함수 변종을 전혀 잡지 못한다는 점입니다.
- **제로-이그레스 로컬 검증(`.cart`)**: 보안 패치 엠바고 기간에는 미공개 브랜치를 클라우드 AI API에 올릴 수 없으므로, 정적 AST/CFG 필터 + `~1.14 MB` 서명 도메인 카트리지(`.prof` 25% MoE 전문가 지도 + 1.58-bit 반증 칩 + Protocol DSL)를 로컬 12 GB GPU(`6.5 GB VRAM`, 소스코드 외부 유출 `0 B`)에서 실행하는 구조를 실측했습니다. (보안 반증 태스크에서 코딩·수학과 겹치지 않는 33.9% 전용 MoE 전문가 회로 확인, VRAM 히트율 `79.7% → 96.4%`)

라이브 26개 프로토콜 성적표와 오픈소스 CLI/GitHub Action은 https://gatediff.laplace-labs.com 에서 바로 확인하실 수 있습니다.
```

---

## 4. Reddit — `r/LocalLLaMA` (Deep MoE Circuit Dissociation & Local Security Angle)

- **Title**: `We profiled Qwen4-35B-A3B across 40 layers on Rust/Go security auditing: 33.9% of top-64 experts are exclusive to security falsification (absent from Python coding & math), lifting 6.5 GB VRAM hit-rate from 79.7% to 96.4%`
- **Body**:
```text
Quick empirical finding for folks experimenting with MoE expert offloading / domain-specialized sub-models on consumer 12 GB GPUs (tested on RTX 5070 Ti Laptop 12GB, $0 cloud API):

We needed a zero-egress local verifier for Rust/Go L1 & rollup security diffs (protocol teams can't upload embargoed security patches to cloud LLM APIs). Instead of running a monolithic 19.1 GB 35B model slowly, we kept a fixed 25% expert cache (2,560 / 10,240 experts = 6.5 GB VRAM) and swapped ONLY an 82 KB per-layer expert routing profile (`.prof`) profiled on strictly disjoint Rust/Go security falsification packets:

- **Triple Dissociation (40 layers, top-64 experts/layer)**:
  - Coding vs Math overlap: 53.9% (Jaccard 0.373)
  - Security Audit vs Coding overlap: 47.9% (Jaccard 0.319)
  - Security Audit vs Math overlap: 49.9% (Jaccard 0.335)
  - **Pure Security-Audit-Exclusive experts** (`Audit \ (Coding U Math)`): **21.7 / 64 (33.9%)** (~867 dedicated experts across 40 layers)
- **Runtime impact on 26 unseen Holdout Rust/Go security packets (`reth`, `sbtc`, `sui`, `nearcore`)**:
  - 25% Generic Coding pack (`6.5 GB`): `79.7%` VRAM hit-rate, `157.2 tok/s`, `46.2%` overall accuracy
  - 25% Security Audit pack (`6.5 GB`): `96.4%` VRAM hit-rate, `177.7 tok/s`, `61.5%` accuracy (+15.3%p from swapping 82 KB alone)
  - Full 100% 35B baseline (`19.1 GB`): `129.9 tok/s`, `53.8%` accuracy (we're currently fixing 420-token JSON truncation and single-file callgraph limits for v2)

Full empirical report (including our live 26-repo `go.mod replace` fork registry) is here: https://gatediff.laplace-labs.com/report
Open-source deterministic pre-filter CLI: https://github.com/Laplace-Labs-inc/gatediff
```
