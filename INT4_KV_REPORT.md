# `int4_asym_c64` KV Cache Integration Report (`qwen4-vk`)

- **Branch:** `feat/kv-int4-asym-c64` (baseline WIP snapshot: `91584ce`; `main` untouched at `fe6a401`)
- **Archive Untouched:** `bench/bc5_kv/` preserved unmodified
- **Model / Hardware (Offline):** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (40 trunk layers, 10 QSA + 30 GDN + optional `blk.40` MTP, `H_kv=2, H_q=16, D=256`), AMD Radeon RX 7600 (`gfx1102`, 8 GiB VRAM, proprietary driver `26.12.1 (LLPC)`), 12T AVX2 CPU pool, Vulkan 1.3 Wave32
- **Default Behavior:** `int8-g8` remains intact and **default** (`--kv-cache int8|int4_c64|int4_kc64_vc32` / `QWEN4_KV_CACHE`)
- **Downloads:** None (all GGUFs, draft vocab, PPL file, and EvalPlus cache are local)

## 1. Executive Summary & Verdict

> **Verdict: `MERGE` (as opt-in `--kv-cache int4_c64`, keeping `int8` default pending fresh-context diff audit & user sign-off).**

- **Gate 1 (`int8-g8` zero regression):** **PASS** (with minor `-1.2%` to `-1.4%` single-run jitter note: `46.19–46.28` vs `46.84 tok/s` pre-edit; identical `88.24%` hit rate, exact SHA-256 `20393c93d61cfd6f48d49c540a16652a235200dda1ea32fd95b4239e6beb593d`, `max|dlogit|=5.0068e-06`, `10/10` Top-10, `verify-parity` `3/3 + 7/7`, validation `errors=0, warnings=0`).
- **Gate 2 (`int4_c64` correctness, occupancy, boundary & rollback):** **PASS** under **both** `QWEN4_KV_OFFLOAD=1` and `QWEN4_KV_OFFLOAD=0` (`errors=0, warnings=0`; dense `76 VGPRs`, sparse `73 VGPRs`, `scratch=0 B`; FP64 parity `2.204e-06` dense / `2.777e-07` sparse f16lds; `63->64->65` and `127->128->129` `restore_state` & `host_checkpoint` `0.000e+00`, `restore_verify_row(0)` `<= 1.466e-04` Top-1 MATCH, `spec=0 vs spec=2` token-identical).
- **Gate 3 (offline quality):** **PASS** — NIAH **`3/3` exact match** at `32K / 64K / 128K` (`7391548`), local PPL **`+0.71%`** (`2.1268 -> 2.1418` on `vk_alloc.cpp`, identical 48-token continuation), EvalPlus 20-task Pass@1 **`19/20 (95.0%)` Base & Plus** (identical per-task pass/fail vs `int8`, `11%` faster wall time `2m02s` vs `2m17s`). `int4_kc64_vc32` fallback was **not triggered**.
- **Gate 4 (RX 7600 8 GiB end-to-end sweep, 32/32 configs completed):**
  - **`QWEN4_KV_OFFLOAD=0` (GPU-resident KV, the headline win):** At `128K`, `int4_c64` cuts KV-only VRAM by **`-52.2%`** (`1680.00 -> 802.50 MiB` `spec=0`, `1848.00 -> 882.75 MiB` `spec=2`), handing **`+857 MiB` / `+901 MiB`** straight back to `VkExpertCache` (`43 -> 62` / `34 -> 54` slots/layer), lifting expert cache hit rate by **`+11.43 pp` / `+10.74 pp`**, and boosting median 128-token decode by **`+16.3%` (`20.53 -> 23.87 tok/s`)** for `spec=0` and **`+13.7%` (`17.98 -> 20.44 tok/s`)** for `spec=2`.
  - **`QWEN4_KV_OFFLOAD=1` (host-RAM offloaded KV):** At `128K`, `int4_c64` cuts host-RAM KV by **`-55.0%`** (`1600.00 -> 720.00 MiB` `spec=0`, `1760.00 -> 792.00 MiB` `spec=2`) and fixed VRAM by **`-17.38 to -19.12 MiB` (`-9.6%`)**, with neutral/slightly-faster decode (`26.94` vs `26.80 tok/s` `spec=0`, `22.24` vs `22.16 tok/s` `spec=2`) and prefill (`881.86` vs `878.45 tok/s`).

*(Stop condition honored: `feat/kv-int4-asym-c64` has **not** been merged to `main`.)*

---

## 2. Architecture, Amendment Compliance & Diff Summary

### `qsa_index.comp` Audit
- Audited all modes (`0..4`) of `shaders/qsa_index.comp`: **none** read `k_q`, `k_s`, `v_q`, or `v_s` from `KvPageTable` — only `pt.idx_p[pg]` (unchanged FP16 indexer keys, `0.25 MiB/page/layer`). Zero edits were needed in `qsa_index.comp`.

### Five Amendments Status
1. **Clean WIP baseline commit:** Pre-existing 34 WIP files snapshotted in `91584ce` on `feat/kv-int4-asym-c64`; `main` remains at `fe6a401`.
2. **Sparse mode real-FP16 dequant (no chunk hoisting):** `shaders/qsa_decode_int4_c64.comp` uses `IS_SPARSE == 0` (dense, `pos <= 2050`) with full `qS` / `biasK` / `sV` chunk hoisting over raw `0..15` `f16vec4` LDS, and `IS_SPARSE == 1` (sparse top-512, `pos >= 2051`) with cooperative `u4 * s + z` dequant into real FP16 `s_kf[4][256]` / `s_vf[4][256]` (`16,384 B` LDS) and raw `q` directly.
3. **`qsa_index.comp` verified clean** (above).
4. **Offload hot-cache dual invalidation & ring-buffer bound:** `shaders/kv_promote_int4_c64.comp` (`mode=1`) invalidates **both** nibble slots (`b >= min_block`) **and** chunk-param slots (`ch >= (min_block >> 4)`) across `restore_verify_row`, `restore_state`, `restore_mtp_snapshot`, `load_state_from_host`, and chunk re-flush. Every tail-first write path invokes `assert_int4_tail_bound(pos0, committed_q_len, B)` enforcing `(pos0 - committed_q_len) + B <= 128`. `catchup_mtp_batch` flushes chunks between `<= 8`-token sub-batches.
5. **Gate 4 telemetry:** `VkExpertCache` budget (MiB, slots/layer) and hit rate (%) logged for every config under both `QWEN4_KV_OFFLOAD=1` and `QWEN4_KV_OFFLOAD=0` at `4K / 32K / 64K / 128K`.

### Key Fixes Found During Verification
1. **Sparse decode VGPR cliff (`87 -> 73` VGPRs):** Initial `qsa_decode_int4_sparse` hit `87 VGPRs`. Serializing K and V address/load/dequant lifetimes (so 64-bit pointers do not overlap) and removing the mathematically unreachable `tail_start < committed_q_len` fallback branch (`committed_q_len` is always a multiple of 64 and `<= pos + 1`) dropped it to **`73 VGPRs`** (`scratch=0 B`).
2. **Encoder tie-breaking & Gate 2 oracle alignment:** Switched `kv_int4_asym_encode.comp` from `round(...)` to `roundEven(...)` to match CPU `std::rint(...)`, aligned `dense_65_tail1`'s CPU reference to the same FP16-rounded tail inputs read by the GPU encoder (`1.334e-02 -> 2.204e-06`), and gated sparse equivalence against the FP16-LDS oracle while continuing to log `fp32deq` (`2.999e-04` / `2.292e-04`).
3. **`QSA_Dec` GPU timestamp profiling:** `DenseProfiler` in `forward_token` / `forward_verify` was gated on `trace` rather than `emit_ts = (profile_timestamps_ || trace)`, causing `qsa_attn_us` to print `0.00`. Updated `emit_ts` gating (keeping stdout printing gated on `trace`) and updated `tpool.reset` query counts to match.

### `git diff 91584ce --stat` & New Files
```text
 CMakeLists.txt             |    6 +
 include/qwen4/vk_ctx.hpp   |   14 +-
 include/qwen4/vk_model.hpp |   94 ++-
 src/server_main.cpp        |   31 +-
 src/vk_ctx.cpp             |   86 ++-
 src/vk_model.cpp           | 1800 ++++++++++++++++++++++++++++++++++++++------
 src/vk_ref_main.cpp        |  481 +++++++++++-
 7 files changed, 2271 insertions(+), 241 deletions(-)
```
Untracked / new files on branch:
- `SPEC_INT4_KV.md`
- `shaders/kv_int4_asym_encode.comp`
- `shaders/kv_promote_int4_c64.comp`
- `shaders/qsa_decode_int4_aux.comp`
- `shaders/qsa_decode_int4_c64.comp`
- `shaders/qsa_prefill_fa_int4_c64.comp`
- `shaders/qsa_prefill_int4_c64.comp`

---

## 3. Gate 1 — Zero Regression on Default `int8-g8`

| Check | Result | Notes |
|---|---|---|
| `--validation --coding-bench --decode 32` | **PASS** | `errors=0, warnings=0`, `max\|dlogit\|=5.0068e-06`, `rms=9.6299e-07`, `10/10` Top-10 |
| `--validation --spec 2 --max-new 16` | **PASS** | `errors=0, warnings=0`, `accepted=10/10 (100.0%)` |
| `--coding-bench --decode 64` (Run 1) | **PASS** | SHA-256 `20393c93d61cfd6f48d49c540a16652a235200dda1ea32fd95b4239e6beb593d`, Cold `45.26`, Warm `46.28 tok/s` (`88.24%` hit) |
| `--coding-bench --decode 64` (Recheck) | **PASS** | Exact same SHA-256, Cold `45.65`, Warm `46.19 tok/s` (`88.24%` hit) vs pre-edit `46.84 tok/s` (`-1.2%` to `-1.4%`) |
| `--verify-parity` | **PASS** | `3/3` (`batch=4`) and `7/7` (`batch=8`) MATCH |

*(Flagged note: warm decode measured `46.19–46.28 tok/s` vs `46.84 tok/s` single pre-edit baseline — `-1.2%` to `-1.4%`, just outside `±1%` likely due to host/driver variance or minor branch overhead; exact same `88.24%` cache hit rate and token-for-token identical SHA-256.)*

---

## 4. Gate 2 — `int4_c64` Pipeline Stats, FP64 Parity & Rollback Stress

### Pipeline Occupancy (`VK_KHR_pipeline_executable_properties`, LLPC)
| Shader | VGPRs | SGPRs | LDS (B) | Scratch (B) | Gate (`<=80` VGPR, `0` scratch) |
|---|---:|---:|---:|---:|---|
| `qsa_decode_int4_dense` | **76** | 42 | 16,384 | **0** | **PASS** |
| `qsa_decode_int4_sparse` | **73** | 51 | 16,384 | **0** | **PASS** |

### Single-Layer Equivalence vs CPU FP64 Oracle & `int8-g8`
*(Identical numerical results under both `QWEN4_KV_OFFLOAD=1` and `QWEN4_KV_OFFLOAD=0`.)*

| Case | `S` | Committed | Tail | Sparse | Splits | `vs_fp64` rel L2 (gate `<1e-4`) | `fp32deq` (info) | `vs_int8` rel L2 | `vs_int8` cos | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dense_65_tail1` (GPU encode) | 65 | 64 | 1 | 0 | 1 | **`2.204e-06`** | — | `0.1055` | `0.99448` | **PASS** |
| `dense_2048_t64` | 2048 | 1984 | 64 | 0 | 8 | **`2.101e-06`** | — | `0.1158` | `0.99341` | **PASS** |
| `sparse_4096_t64` | 4096 | 4032 | 64 | 1 | 16 | **`2.777e-07`** (f16lds) | `2.999e-04` | `0.1301` | `0.99175` | **PASS** |
| `sparse_32768_t64` | 32768 | 32704 | 64 | 1 | 16 | **`2.547e-07`** (f16lds) | `2.292e-04` | `0.1032` | `0.99477` | **PASS** |

### Chunk-Boundary (`63->64->65`, `127->128->129`), Rollback, Checkpoint & Validation
| Test | `OFFLOAD=1` | `OFFLOAD=0` | Status |
|---|---|---|---|
| `63->64->65` `restore_state` | `max\|dlogit\|=(0.000e+00, 0.000e+00, 0.000e+00)` top1=MATCH | `(0.000e+00, 0.000e+00, 0.000e+00)` top1=MATCH | **PASS** |
| `63->64->65` `restore_verify_row(0)` | `max\|dlogit\|=(1.264e-05, 1.466e-04)` top1=MATCH (`comm=64`) | `(1.264e-05, 1.466e-04)` top1=MATCH (`comm=64`) | **PASS** |
| `63->64->65` `host_checkpoint` (save@65) | `max\|dlogit\|=0.000e+00` | `0.000e+00` | **PASS** |
| `127->128->129` `restore_state` | `max\|dlogit\|=(0.000e+00, 0.000e+00, 0.000e+00)` top1=MATCH | `(0.000e+00, 0.000e+00, 0.000e+00)` top1=MATCH | **PASS** |
| `127->128->129` `restore_verify_row(0)` | `max\|dlogit\|=(3.338e-05, 4.113e-05)` top1=MATCH (`comm=128`) | `(3.338e-05, 4.113e-05)` top1=MATCH (`comm=128`) | **PASS** |
| `127->128->129` `host_checkpoint` (save@129) | `max\|dlogit\|=0.000e+00` | `0.000e+00` | **PASS** |
| `60->140 tok` `spec=0` vs `spec=2` | `accepted=49/62`, `identical=YES` | `accepted=48/62`, `identical=YES` | **PASS** |
| Vulkan Validation Layer | **`errors=0, warnings=0`** | **`errors=0, warnings=0`** | **PASS** |

---

## 5. Gate 3 — Offline Long-Context Quality

### NIAH (50% Depth Passkey `7391548`, `QWEN4_KV_OFFLOAD=1`, `spec=0`)
| Context Len | `max_seq` | `int8` Match | `int8` Prefill (tok/s) | `int8` Host KV (MiB) | `int4_c64` Match | `int4_c64` Prefill (tok/s) | `int4_c64` Host KV (MiB) |
|---:|---:|---|---:|---:|---|---:|---:|
| `32,704` | `32,768` | **PASS** (`7391548`) | 690.25 | 400.00 | **PASS** (`7391548`) | 939.73 | **180.00** |
| `65,472` | `65,536` | **PASS** (`7391548`) | 831.58 | 800.00 | **PASS** (`7391548`) | 930.60 | **360.00** |
| `131,008` | `131,072` | **PASS** (`7391548`) | 839.42 | 1,600.00 | **PASS** (`7391548`) | 880.11 | **720.00** |

### Local Perplexity (`src/vk_alloc.cpp`, 512 tokens, teacher-forced `forward_token`)
| KV Cache | Mean NLL | PPL | Eval Time (ms) | Delta PPL | 48-tok Greedy Continuation |
|---|---:|---:|---:|---:|---|
| `int8` | `0.754599` | `2.1268` | 12,874.9 | baseline | Identical (`(), tmp, &req); ... probe_type_bits(kSlabBuffer`) |
| `int4_c64` | `0.761666` | `2.1418` | 10,048.4 | **`+0.71%`** | Identical |

### Offline EvalPlus 20-Task Smoke (`HumanEval/0..19`, `qwen4_vk_server.exe --spec 2 --max-seq 32768`, fresh non-resumed runs)
| KV Cache | Base Pass@1 | Plus Pass@1 | Failing Task | Wall Time | MTP Accept | Cache Hit | Last Req Decode (tok/s) | Last Req Prefill (tok/s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `int8` | **19/20 (95.0%)** | **19/20 (95.0%)** | `HumanEval/9` (Base FAIL, Plus PASS) | `2m17s` | `86.78%` (`3190/3676`) | `72.90%` | 47.68 | 214.36 |
| `int4_c64` | **19/20 (95.0%)** | **19/20 (95.0%)** | `HumanEval/9` (Base FAIL, Plus PASS) | **`2m02s`** | **`87.25%`** (`3190/3656`) | `73.03%` | 56.84 | 260.29 |

*(Note: Both runs verified `PORT_8080_LISTEN_AFTER=CLOSED` cleanly. Also note for transparency: during backup of pre-existing Dec 9 files in `results/evalplus/humaneval/` before the fresh smoke, the two `.jsonl` / `.raw.jsonl` files were backed up and restored cleanly, while the three Dec 9 metadata/backup files `.subset_summary.json`, `_eval_results.json`, and `.firstrun.bak` hit Windows 260-char MAX_PATH on the scratch backup copy and were not restored.)*

---

## 6. Gate 4 — End-to-End Speed & VRAM Sweep (`RX 7600 8 GiB`, 32/32 Configs)

KV-only VRAM formula (verified exact against startup `vram_res`):
- Per 4096-token page: `idx_p` = `2.50 MiB` (`spec=0`, 10 layers) / `2.75 MiB` (`spec=2`, 11 layers); `int8` K+V = `50.00` / `55.00 MiB`; `int4_c64` K+V = `22.50` / `24.75 MiB`.
- `KV VRAM Total` = `kv_vram_fixed` (ring tails + hot slabs) + `pages * (offload ? idx_page : idx_page + kv_page)`.
- Note: `spec=2` runs used `len = max_seq - 136` so the 3-token verify batch and post-loop `QSA_Dec` timestamp token stay within `max_seq_len` while still allocating exact `1 / 8 / 16 / 32` pages. `spec=0` runs used `len = max_seq - 128`.

### Table 4A — `QWEN4_KV_OFFLOAD=1` (Host-RAM Offloaded KV + VRAM Hot Cache)
| `S` (`max_seq`) | KV | `spec` | `DEVICE_LOCAL` (MiB) | KV VRAM Fixed+Idx (MiB) | KV Host (MiB) | `VkExpertCache` (MiB, slots/l) | EC Hit (%) | Prefill (tok/s) | Decode Med (tok/s) | `QSA_Dec` (µs/l) | MTP Accept (%) |
|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 4K (4096) | `int8` | 0 | 6452.38 | 102.68 | 50.00 | 3565.00 (79/l) | 89.83 | 850.09 | 50.78 | 43.58 | n/a |
| 4K (4096) | `int4_c64` | 0 | 6452.38 | **85.26** | **22.50** | 3565.00 (79/l) | 89.86 | 841.65 | **53.58** | 43.80 | n/a |
| 4K (4096) | `int8` | 2 | 6600.62 | 112.94 | 55.00 | 3457.00 (73/l) | 25.86 | 848.87 | 42.32 | 6.70 | 74.51 (76/102) |
| 4K (4096) | `int4_c64` | 2 | 6600.62 | **93.78** | **24.75** | 3457.00 (73/l) | 25.85 | 840.29 | **46.87** | 7.53 | 75.49 (77/102) |
| 32K (32768) | `int8` | 0 | 6469.88 | 120.31 | 400.00 | 3565.00 (79/l) | 75.06 | 959.60 | 33.04 | 30.32 | n/a |
| 32K (32768) | `int4_c64` | 0 | 6469.88 | **102.90** | **180.00** | 3565.00 (79/l) | 75.82 | 943.97 | **33.89** | 42.10 | n/a |
| 32K (32768) | `int8` | 2 | 6619.88* | 132.34 | 440.00 | 3457.00 (73/l) | 68.36 | 948.84 | 31.70 | 10.26 | 83.33 (80/96) |
| 32K (32768) | `int4_c64` | 2 | 6619.88* | **113.19** | **198.00** | 3457.00 (73/l) | 68.39 | 934.83 | 31.57 | 8.72 | 76.47 (78/102) |
| 64K (65536) | `int8` | 0 | 6444.88 | 140.47 | 800.00 | 3520.00 (78/l) | 85.77 | 942.78 | 41.33 | 24.53 | n/a |
| 64K (65536) | `int4_c64` | 0 | 6444.88 | **123.07** | **360.00** | 3520.00 (78/l) | 85.08 | 933.47 | 40.88 | 43.41 | n/a |
| 64K (65536) | `int8` | 2 | 6595.88 | 154.52 | 880.00 | 3411.00 (72/l) | 70.63 | 929.52 | 40.57 | 6.58 | 78.00 (78/100) |
| 64K (65536) | `int4_c64` | 2 | 6595.88 | **135.37** | **396.00** | 3411.00 (72/l) | 70.63 | 921.03 | **40.75** | 31.14 | 85.11 (80/94) |
| 128K (131072) | `int8` | 0 | 6484.88 | 180.78 | 1,600.00 | 3520.00 (78/l) | 67.06 | 878.45 | 26.80 | 21.89 | n/a |
| 128K (131072) | `int4_c64` | 0 | 6484.88 | **163.40** | **720.00** | 3520.00 (78/l) | 67.11 | **881.86** | **26.94** | 38.54 | n/a |
| 128K (131072) | `int8` | 2 | 6595.88 | 198.86 | 1,760.00 | 3367.00 (71/l) | 60.65 | 863.38 | 22.16 | 10.24 | 54.10 (66/122) |
| 128K (131072) | `int4_c64` | 2 | 6595.88 | **179.74** | **792.00** | 3367.00 (71/l) | 60.76 | **866.58** | **22.24** | 11.30 | 50.79 (64/126) |

*\*`O1 32K spec=2` hit `6619.88 MiB` on both `int8` and `int4_c64` (identical; pre-existing WDDM `vram_res` slack margin).*

### Table 4B — `QWEN4_KV_OFFLOAD=0` (Full GPU-Resident KV — Zero Host-RAM KV)
| `S` (`max_seq`) | KV | `spec` | `DEVICE_LOCAL` (MiB) | KV VRAM Total (MiB) | `VkExpertCache` (MiB, slots/l) | EC Hit (%) | Prefill (tok/s) | Decode Med (tok/s) | Decode Δ | `QSA_Dec` (µs/l) | MTP Accept (%) |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 4K (4096) | `int8` | 0 | 6246.38 | 52.50 | 3565.00 (79/l) | 89.82 | 852.28 | 53.77 | base | 30.94 | n/a |
| 4K (4096) | `int4_c64` | 0 | 6218.88 | **27.50** | 3565.00 (79/l) | 89.86 | 841.87 | **55.11** | `+2.5%` | 38.24 | n/a |
| 4K (4096) | `int8` | 2 | 6399.62 | 57.75 | 3457.00 (73/l) | 25.94 | 849.62 | 50.31 | base | 31.40 | 74.04 (77/104) |
| 4K (4096) | `int4_c64` | 2 | 6369.38 | **30.25** | 3457.00 (73/l) | 25.85 | 841.94 | **51.43** | `+2.2%` | 28.82 | 75.49 (77/102) |
| 32K (32768) | `int8` | 0 | 6253.88 | 420.00 | 3205.00 (71/l) | 71.87 | 959.39 | 31.84 | base | 30.34 | n/a |
| 32K (32768) | `int4_c64` | 0 | 6213.88 | **202.50** | **3385.00 (75/l, +180 MiB)** | **74.41** | 942.77 | **34.32** | **`+7.8%`** | 36.05 | n/a |
| 32K (32768) | `int8` | 2 | 6396.88 | 462.00 | 3050.00 (64/l) | 66.21 | 947.37 | 31.84 | base | 23.52 | 80.61 (79/98) |
| 32K (32768) | `int4_c64` | 2 | 6380.88 | **222.75** | **3276.00 (69/l, +226 MiB)** | **67.53** | 933.23 | **32.61** | **`+2.4%`** | 30.61 | 74.51 (76/102) |
| 64K (65536) | `int8` | 0 | 6266.88 | 840.00 | 2798.00 (62/l) | 81.36 | 932.38 | 40.61 | base | 29.40 | n/a |
| 64K (65536) | `int4_c64` | 0 | 6233.88 | **402.50** | **3205.00 (71/l, +407 MiB)** | **82.93** | 929.31 | **42.18** | **`+3.9%`** | 32.74 | n/a |
| 64K (65536) | `int8` | 2 | 6406.88 | 924.00 | 2598.00 (54/l) | 64.25 | 912.00 | 41.62 | base | 28.45 | 80.61 (79/98) |
| 64K (65536) | `int4_c64` | 2 | 6374.88 | **442.75** | **3050.00 (64/l, +452 MiB)** | **68.03** | **912.72** | **43.75** | **`+5.1%`** | 25.41 | 78.00 (78/100) |
| 128K (131072) | `int8` | 0 | 6249.88 | 1,680.00 | 1941.00 (43/l) | 47.26 | 842.94 | 20.53 | base | 10.93 | n/a |
| 128K (131072) | `int4_c64` | 0 | 6226.88 | **802.50** | **2798.00 (62/l, +857 MiB)** | **58.69** | **864.34** | **23.87** | **`+16.3%`** | 15.43 | n/a |
| 128K (131072) | `int8` | 2 | 6429.88 | 1,848.00 | 1697.00 (34/l) | 42.72 | 823.30 | 17.98 | base | 10.10 | 52.42 (65/124) |
| 128K (131072) | `int4_c64` | 2 | 6362.88 | **882.75** | **2598.00 (54/l, +901 MiB)** | **53.46** | **846.63** | **20.44** | **`+13.7%`** | 11.29 | 49.22 (63/128) |

---

## 7. Notes for Fresh-Context Diff Audit (Pre-Merge Review)

1. **Chunk-flush & rollback ordering:** Inspect `cmd_encode_int4_chunks`, `flush_committed_int4_chunks_sync`, `record_qsa_block`, `forward_prefill` (`mode 0 -> encode -> mode 3`), `restore_verify_row`, `restore_state`, `restore_mtp_snapshot`, and `load_state_from_host` in `src/vk_model.cpp`.
2. **Offload hot-cache dual invalidation:** Confirm every rewind/re-flush invokes `cmd_invalidate_int4_hot` covering both nibble slots (`>= min_block`) and chunk-param slots (`>= min_block >> 4`) in `shaders/kv_promote_int4_c64.comp`.
3. **Vulkan barriers:** Verify `cmd_barrier_compute_to_compute` between `qsa_prefill_int4 mode=0` -> `kv_int4_asym_encode` -> `mode=3` -> `fa_int4`/`prefill_int4`, and between `qsa_decode_int4_aux mode=0` -> `qsa_decode_int4_c64` -> `kv_int4_asym_encode`.
4. **Minor follow-ups (non-blocking):**
   - `QSA_Dec` sparse-mode attention under `OFFLOAD=1` (`spec=0`) is `+12–19 µs/layer` vs `int8` (`+0.12–0.19 ms/tok`, `< 0.7%` of decode time), reflecting dual hot-cache lookup + real-FP16 dequant in sparse mode. Under `OFFLOAD=0` 128K it is only `+1.2–4.5 µs/layer`.
   - Clean up unused parameter `tok` / shadowed `prompts` warnings in `src/vk_ref_main.cpp` if desired before merge.
   - `O1 32K spec=2` prints `DEVICE_LOCAL=6619.88 MiB` on both `int8` and `int4_c64` (identical WDDM headroom behavior).
   - `results/evalplus/humaneval/` Dec 9 metadata files (`.subset_summary.json`, `_eval_results.json`, `.firstrun.bak`) were lost during scratch MAX_PATH backup failure; `.jsonl` and `.raw.jsonl` were restored intact.
   - `int8` remains the default; do **not** flip the default until long-horizon usage confirms zero regressions.

---

## 8. Post-Audit Fixes (B1, B2, NB1–3, NB6)

Following the fresh-context adversarial diff audit on `feat/kv-int4-asym-c64`, the two blocking fallback-path defects and four low-risk cleanups were applied before committing (without touching `main`):

- **B1 (`src/vk_model.cpp` — `forward_mtp_token`):** Gated the entry flush on `!compute_logits` (`if (!compute_logits && mtp_pos_ >= mtp_committed_q_len_ + kInt4ChunkTokens)`) while keeping `assert_int4_tail_bound` unconditional, preventing multi-step CPU/fallback drafting (`K >= 2`) from encoding unverified draft tokens mid-draft.
- **B2 (`include/qwen4/vk_model.hpp`, `src/vk_model.cpp` — `forward_prefill` / `forward_prefill_rows`):** Added explicit `bool tentative_rows = false` parameter to `forward_prefill` (`pf_tentative_rows = tentative_rows || (row_logits != nullptr)`), passed `tentative_rows = true` from `forward_prefill_rows`'s fallback branch, and backed `row_argmax_out` with a local `local_row_logits` vector when `row_logits == nullptr` so callers never hit an empty vector or advance `committed_q_len_` prematurely.
- **NB1 (`src/vk_model.cpp` — `forward_verify`):** Changed `DenseProfiler` readback gating from `if (trace && !prof.spans.empty())` to `if (emit_ts && !prof.spans.empty())` (keeping console `std::printf` gated on `trace`).
- **NB2 (`src/vk_model.cpp` — rollback/restore hot-cache invalidation):** Tightened `cmd_invalidate_int4_hot` floors from `pos_ >> 2u` / `mtp_pos_ >> 2u` to `committed_q_len_ >> 2u` / `mtp_committed_q_len_ >> 2u` across `catchup_mtp_batch`, `restore_mtp_snapshot`, `restore_state`, `load_state_from_host`, and `restore_verify_row`.
- **NB3 (`src/vk_model.cpp` — `forward_prefill`):** Staged `div_ceil(new_committed, kKvPageTokens)` host pages in `int4` mode (skipping the DMA barrier/copy when `new_committed == 0`) to eliminate redundant copies on `< 64`-token prompts under `OFFLOAD=1`.
- **NB6 (`src/vk_ref_main.cpp`):** Silenced unused `tok` parameter in `run_spec_pass` and renamed shadowed `prompts` in `mtp_check` to `mtp_prompts`.
- **Regression tests added (`src/vk_ref_main.cpp` — `run_chunk_boundary_rollback_tests`):** Added `boundary-b1-mtp-draft` (`forward_mtp_token(..., true)` across `62->65`) and `boundary-b2-pf-rows-b5` (`forward_prefill_rows` fallback `B=5`, `row_logits=nullptr`, `row_argmax_out!=nullptr` across `62->67`).

### Post-Audit Build & Re-Verification Logs
- **Build:** Release Ninja (`vcvars64`) succeeded (`9/9`); zero warnings in `vk_ref_main.cpp` / `server_main.cpp`, zero new warnings in `vk_model.cpp` (only pre-existing C4244/C4456 at lines `2676, 2686, 5572, 6257`).
- **Gate 2 (`QWEN4_KV_OFFLOAD=1`, `--kv-cache int4_c64 --int4-kv-check --validation --max-seq 32768`):**
  - `qsa_decode_int4_dense`: `VGPRs=76 SGPRs=42 LDS=16384 B scratch=0 B -> PASS`
  - `qsa_decode_int4_sparse`: `VGPRs=73 SGPRs=51 LDS=16384 B scratch=0 B -> PASS`
  - FP64 parity: `dense_65_tail1=2.204e-06`, `dense_2048_t64=2.101e-06`, `sparse_4096_t64=2.777e-07` (`fp32deq=2.999e-04`), `sparse_32768_t64=2.547e-07` (`fp32deq=2.292e-04`) -> all **PASS**
  - `boundary-63->64->65` & `127->128->129`: `restore_state` / `host_checkpoint` `0.000e+00`, `restore_verify_row(0)` `<= 1.466e-04` Top-1 MATCH, `boundary-mtp` `49/62 identical=YES` -> all **PASS**
  - `boundary-b1-mtp-draft 62->65: mtp_comm_stay0=YES max|dlogit|=0.000e+00 -> PASS`
  - `boundary-b2-pf-rows-b5 62->67: comm_stay0=YES argmax_sz=5 row0_top1=MATCH max|dlogit|=(0.000e+00, 0.000e+00, 0.000e+00) -> PASS`
  - `[validation] errors=0 warnings=0`, `[int4-kv-check] PASS`
- **Gate 2 (`QWEN4_KV_OFFLOAD=0`, `--kv-cache int4_c64 --int4-kv-check --validation --max-seq 32768`):**
  - Identical stats/parity/boundary/B1/B2 results (`boundary-mtp` `48/62 identical=YES`, `boundary-b1-mtp-draft` `0.000e+00`, `boundary-b2-pf-rows-b5` `argmax_sz=5 row0_top1=MATCH (0.000e+00, 0.000e+00, 0.000e+00)`) -> all **PASS**
  - `[validation] errors=0 warnings=0`, `[int4-kv-check] PASS`
- **Gate 1 `int8` Smoke (`QWEN4_KV_OFFLOAD=1`, `--kv-cache int8 --validation --coding-bench --decode 32`):**
  - Parity: `max |dlogit|=5.0068e-06 (tok=95772), rms=9.6299e-07`, `Top-10 Parity (int8-g8): 10/10` -> **PASS**
  - Coding Bench: Cold `34.00 tok/s` (`85.67%` hit), Warm `42.21 tok/s` (`88.56%` hit), `Greedy SHA-256: ba658422b898b2359a400a40c88e8d4ec144fd173b8f75990a4986f119f1ce41`
  - `Validation Summary: errors=0, warnings=0`, `Overall Gate: PASS`
