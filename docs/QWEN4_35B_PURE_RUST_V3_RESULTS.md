# Pure-Rust `Qwen4-35B-A3B` (`34.491B` Params) `TBASE03F` Zero-Multiply Engine (`v0.3.0`)

Measured live on **NVIDIA GeForce RTX 5070 Ti Laptop GPU (`12,227 MiB` GDDR7)** + **Intel Core Ultra 9 275HX** — 100% standalone Pure-Rust (`crates/cart-engine/src/qwen4_v3.rs`), **0 PyTorch, 0 Python runtime, 0 C++, 0 CUDA SDK/`nvcc`** (dynamic `libcuda.so.1` + embedded PTX 7.5).

---

## 1. Archive & Memory Footprint (`TBASE03F`)

| Metric | Value |
|---|---|
| Model | `Qwen/Qwen4-35B-A3B` (`qwen4exp`, `34.491B` params, 40 layers) |
| Architecture | 30 Gated DeltaNet (`kh = vh % 16` modulo head map) + 10 Full GQA (partial NeoX RoPE=64, `theta=1e7`, sigmoid gate) + 4-stream Hyper-Connections + Layer-1 `IQ4_NL` PLE n-gram hashing + 40 Top-8 MoE (10,240 routed + 40 shared experts) |
| Compression | 4-Plane Balanced Ternary Core/HC + 2-Plane 3:1 `g=32` + Domino experts (`3.65 bpw` effective) + `Q8_0` embeddings + INT8 `head_i8` (`509.6 MB`) + external read-only `IQ4_NL` PLE `mmap` |
| Baked archive | `dist/sbd_work/qwen4-35b-v3.tbase3` (**`23,100,467,584 B`**, `23.100 GB` / `21.51 GiB`) |
| Bake time & VRAM | **`312.5 s`** (`5m15s`) via `scripts/bake_qwen4_tbase3_full.py` at **`1.70 GiB` peak GPU VRAM** |
| Golden math check | `scripts/verify_qwen4_forward_math.py` (`0.52 GiB` peak VRAM): Top-1 **`' Paris'` (`17.095`)**, greedy **`"The capital of France is Paris. The capital of"`** |
| `serve-v3` startup | Healthy in **`6s`** (`base_sha256: 7ee30cd9d54b40551774e9bbfc4f49027f37955ce57b38b95d5182087fff0eae`) |
| `serve-v3` VRAM (`--vram-cache-mb 5600`) | **`9,211 MiB / 12,227 MiB`** (`2,734 MiB` free) · **`2,986` expert cache slots** (`1,941` pinned + `1,045` LRU) |
| GPU VRAM after shutdown | **`1,183 MiB / 12,227 MiB`** (`10,762 MiB` free) |

---

## 2. Live RTX 5070 Ti E2E Measurements

### Test 1 — `prompt-v3 --raw` (`"The capital of France is"`, `--max-tokens 24`)
- **Output**: `" Paris. The capital of France is not London.\nThe capital of France is Paris. The capital of France is not"` (`token_ids[0] = 11751`, exact Teacher Top-1 `" Paris"`)
- **Speed**: prefill **`2,761.08 ms`** (5 tok) · decode **`5,788.5 ms`** (24 tok, **`4.0 tok/s`**)
- **Expert Cache**: **`7,485` hits / `1,475` misses** (**`83.54%`** hit rate) · PCIe streamed **`2,765.63 MB`**
- **VRAM Amnesia**: **`2,205,585,508 B` (`2.21 GB`)** wiped · **`gpu_residual_or = 0`** (`vram_wipe_verified: true`)

### Test 2 — `prompt-v3 --no-think` (Korean & Python Coding)
| Prompt | Tokens (`p/g`) | Prefill | Decode | Speed | Hit Rate | PCIe Streamed | VRAM Wipe / Residual |
|---|---|---|---|---|---|---|---|
| Korean (`"로컬 AI의 장점 2가지를 한국어로 짧게 설명해줘."`) | `30 / 96` | `15,536.28 ms` | `19,878.66 ms` | **`4.8 tok/s`** | `79.27%` (`31,706 / 8,294`) | `15,551.25 MB` | `2,205,585,508 B` / **`0`** |
| Python (`"Write a Python function def binary_search_left(nums, target) without bisect."`) | `29 / 160` | `7,214.52 ms` | `25,600.77 ms` | **`6.2 tok/s`** | `75.72%` (`45,553 / 14,607`) | `27,388.13 MB` | `2,205,585,508 B` / **`0`** |

- **Korean excerpt**: `"... </think>## 로컬 AI의 주요 장점 2가지\n\n**1. 개인정보 보호 및 보안**\n모든 데이터"` (fluent reasoning and Korean markdown output).
- **Python excerpt**: exact lower-bound `nums[i] >= target` design analysis followed by `def binary_search_left(nums, target):` and docstring.

### Test 3 — Offline `serve-v3` + `.cart` Hot-Swap + `gatediff --local-engine`
- **`GET /health`**, **`GET /v1/models`**: `200 OK`, `engine: "cart-engine-rust/0.3.0"`, `zero_multiply: true`, `num_layers: 40`.
- **`POST /v1/chat/completions`** (`"Reply with one word: what is the capital of France?"`, `wipe_after: true`):
  - Content: **`" The user wants a one-word answer.</think>Paris"`** (`finish_reason: "stop"`, `25` prompt / `10` gen tok)
  - Speed: prefill `4,269.57 ms` · decode `1,426.39 ms` (**`6.3 tok/s`**) · hit rate **`76.61%`** · PCIe streamed **`4,912.5 MB`**
  - VRAM wipe: **`2,205,585,508 B`**, **`gpu_residual_or = 0`**
- **`POST /v1/cart/mount`** (`dist/seed_base_v3.cart`, `laplace/l1-consensus-audit.cart` v3.0.0): **`15.82 ms`** zero-restart hot-swap, `mlock_protected: true`.
- **`POST /v1/cart/evict`**: **`1.251 ms`** (`1,251 us`), `zeroed_bytes: 1,917,227`, `zeroed_trits: 8,650,752`, `residual_trit_sum: 0`, `residual_byte_or: 0`, **`gpu_vram_wiped_bytes: 2,205,585,508`**, **`gpu_residual_or: 0`**, `base_sha256_intact: true`.
- **`gatediff --diff test_sqli.diff --local-engine http://127.0.0.1:18098 --format json`**:
  - Verdict: **`BLOCK_MERGE`** (`llm_used: true`, `verified_by: "stage2_llm_witness"`, `SEC-SQLI`, `CRITICAL`, `HIGH`)
  - Witness authored by 35B local engine: *"An email like `x' OR '1'='1` is interpolated into the query, returning all users or enabling arbitrary SQL via a trailing statement/UNION exfiltration."*
  - Fix suggestion: *"Use a parameterized query: `db.Query(\"SELECT id, email, role FROM users WHERE email = ?\", email)` and drop the fmt.Sprintf."*
  - Metrics: **`7.5 tok/s`** (`293` prompt / `82` gen tok, **`51,223 ms`** total wall time), **`gpu_vram_wiped_bytes: 2,205,585,508`**, **`gpu_residual_or: 0`**, **`vram_wipe_verified: true`**.

---

## 3. Unit & Regression Verification

- `cargo fmt --all -- --check`: PASS
- `cargo clippy --workspace --all-targets -- -D warnings -A unknown-lints -A clippy::chunks_exact_to_as_chunks`: **0 warnings**
- `cargo test --workspace`: **20/20 PASS** (`7` `cart-core` + `13` `cart-engine`, including `qwen4_v3::tests::qwen4_v3_tiny_cpu_gpu_parity_and_amnesia` and `bitnet::tests::cuda_and_cpu_forward_parity`)
- `go vet ./... && go test -count=1 -race ./...`: **PASS**

---

## 4. Honest Current Limitations (`v0.3.0`)

1. **Throughput (`4.0–7.5 tok/s`) vs `serve-v2` (`117.1 tok/s`) & `bench-moe` projection (`17.3–31.5 tok/s`)**: Cold-cache PCIe streaming (`2.8–27.4 GB/request`), per-layer non-pipelined PTX launches, and synchronous `2.21 GB` GDDR7 wipe dominate wall latency (e.g., `51.2s` total on the `293`-token SQLi diff). Double-buffered async CUDA copy streams and fused decode kernels are deferred to `v0.4.0`.
2. **`--no-think` template**: The current prompt formatter still allows brief `<think>...</think>` reasoning before the final answer token in Test 2A and `chat/completions`.
3. **External PLE & archive size**: `qwen4-35b-v3.tbase3` is `23.100 GB` on disk (local NVMe) plus the read-only external `IQ4_NL` PLE `mmap` from the local `.basalt` source file.
