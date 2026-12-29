# `qwen4-vk` Benchmarks & Verification Log (Milestone 1)

## 1. Hardware, Toolchain & Vulkan Capabilities

### Build Toolchain
- **OS / Shell:** Windows 11 (`x64`)
- **Compiler:** MSVC `19.29.30159` (`Compilateur d'optimisation Microsoft (R) C/C++ version 19.29.30159 pour x64`)
- **Build System:** CMake `4.4.0` + Ninja `1.10.2` (`Release`, C++20 `/std:c++20 /O2 /arch:AVX2 /fp:precise`)
- **Vulkan SDK:** LunarG Vulkan SDK `1.4.357.0` (`VULKAN_SDK=C:\VulkanSDK\1.4.357.0`, `glslangValidator.exe`, `glslc.exe`, `vulkan-1.lib`)

### `vulkaninfo --summary` Output
```text
VULKANINFO
==========

Vulkan Instance Version: 1.4.357

Devices:
========
GPU0:
	apiVersion         = 1.4.359
	driverVersion      = 2.0.416
	vendorID           = 0x1002
	deviceID           = 0x7480
	deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
	deviceName         = AMD Radeon RX 7600
	driverID           = DRIVER_ID_AMD_PROPRIETARY
	driverName         = AMD proprietary driver
	driverInfo         = 26.11.2 (LLPC)
	conformanceVersion = 1.4.3.3
```

### `qwen4_inspect.exe --vk-probe` Output
Command:
```cmd
C:\Users\Khalid\Documents\Projects\MOELocally\qwen4-vk\build\qwen4_inspect.exe --vk-probe
```

Verbatim output:
```text
=== Vulkan Device Probe ===
Vulkan Device       : AMD Radeon RX 7600 (DISCRETE_GPU)
Vendor / Device ID  : 0x1002 / 0x7480
Vulkan API (Inst/Dev): 1.4.357 / 1.4.359
Driver              : AMD proprietary driver | 26.11.2 (LLPC) (conformance 1.4.3.3)
Subgroup Size       : default=64 min=32 max=64 (subgroupSizeControl=true, computeFullSubgroups=true)
Compute Capabilities: shaderFloat16=true shaderInt8=true int8DotAccel(S/U/M)=1/1/1
Limits              : sharedMem=32768 B, pushConst=256 B, maxBuffer=2.00 GiB
Extensions          : VK_EXT_memory_budget=true, VK_KHR_cooperative_matrix=true (feature=true, robust=true)
ReBAR (DevLoc+HostVis): YES
Memory Heaps:
  heap[0] flags=0x0 (HOST) size=34278866944 (31.92 GiB) budget=33473560576 (31.17 GiB) usage=200704
  heap[1] flags=0x3 (DEVICE_LOCAL) size=8573157376 (7.98 GiB) budget=7723286528 (7.19 GiB) usage=0
Cooperative Matrix Modes (11):
  16x16x16 A=F16 B=F16 C=F32 R=F32 scope=Subgroup
  16x16x16 A=F16 B=F16 C=F16 R=F16 scope=Subgroup
  16x16x16 A=F16 B=F16 C=F16 R=F16 scope=Subgroup sat
  16x16x16 A=U8 B=U8 C=I32 R=I32 scope=Subgroup
  16x16x16 A=U8 B=U8 C=I32 R=I32 scope=Subgroup sat
  16x16x16 A=U8 B=I8 C=I32 R=I32 scope=Subgroup
  16x16x16 A=U8 B=I8 C=I32 R=I32 scope=Subgroup sat
  16x16x16 A=I8 B=U8 C=I32 R=I32 scope=Subgroup
  16x16x16 A=I8 B=U8 C=I32 R=I32 scope=Subgroup sat
  16x16x16 A=I8 B=I8 C=I32 R=I32 scope=Subgroup
  16x16x16 A=I8 B=I8 C=I32 R=I32 scope=Subgroup sat
```

---

## 2. Milestone 1 Logit Parity Gate

### Dequantizer Bit-Level Audit
All 13 unique `ggml_type` formats present in Shard 0 (`F32`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`) were extracted per-block from the real GGUF shards and compared against `strata-gguf-py` (`gguf.quants.dequantize`): `OVERALL max_abs_err = 0`.

### Gate Prompt: `"The capital of France is"`
Prompt tokens (both engines): `[760 ("The"), 6511 (" capital"), 314 (" of"), 9338 (" France"), 369 (" is")]`.

#### 2.1 `qwen4_ref.exe --ggml-act-quant` (matching `llama.cpp` CPU `Q8_K` / `Q8_0` / `BF16` activation rounding)
Command:
```cmd
C:\Users\Khalid\Documents\Projects\MOELocally\qwen4-vk\build\qwen4_ref.exe --ggml-act-quant --shards "C:\Users\Khalid\Documents\Projects\MOELocally\models\Qwen4-35B-A3B-GSQ-RCO-GGUF\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" "C:\Users\Khalid\Documents\Projects\MOELocally\models\ngram-qwen4\ngram\Qwen4-35B-A3B-ngram-Q8_0.gguf" --prompt "The capital of France is"
```

Verbatim output:
```text
Model        : Qwen4 35B A3B GSQ-RCO (40 trunk layers, 256 experts top-8)
Act mode     : ggml Q8_K/Q8_0/BF16
Prompt       : "The capital of France is"
Prompt tokens: 5 -> [760 ("The"), 6511 (" capital"), 314 (" of"), 9338 (" France"), 369 (" is")]
Timing       : load+init=88.5 ms, forward(5 tok)=18655.6 ms (3731.1 ms/tok)

Greedy next  : id=11751 " Paris" (logit=17.312790, logprob=-1.189922, prob=0.304245)

Top-10 Next-Token Logits:
  Rank |   TokenID | Token                |       Logit |    LogProb |       Prob
  -----+-----------+----------------------+-------------+------------+-----------
     1 |     11751 | " Paris"             |   17.312790 |  -1.189922 |  0.304245
     2 |      1259 | " __"                |   16.150232 |  -2.352480 |  0.095133
     3 |     31586 | " ______"            |   15.943954 |  -2.558759 |  0.077401
     4 |      3750 | " known"             |   15.807403 |  -2.695310 |  0.067521
     5 |      7172 | " located"           |   15.443498 |  -3.059215 |  0.046925
     6 |       264 | " a"                 |   15.353742 |  -3.148971 |  0.042896
     7 |      7201 | " ___"               |   15.105784 |  -3.396928 |  0.033476
     8 |     29739 | " ____"              |   14.830373 |  -3.672339 |  0.025417
     9 |       279 | " the"               |   14.643455 |  -3.859258 |  0.021084
    10 |      4444 | " …"                 |   14.269748 |  -4.232965 |  0.014509
```

#### 2.2 `qwen4_ref.exe` (Pure FP32 activations)
Command:
```cmd
C:\Users\Khalid\Documents\Projects\MOELocally\qwen4-vk\build\qwen4_ref.exe --shards "C:\Users\Khalid\Documents\Projects\MOELocally\models\Qwen4-35B-A3B-GSQ-RCO-GGUF\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" "C:\Users\Khalid\Documents\Projects\MOELocally\models\ngram-qwen4\ngram\Qwen4-35B-A3B-ngram-Q8_0.gguf" --prompt "The capital of France is"
```

Verbatim output:
```text
Model        : Qwen4 35B A3B GSQ-RCO (40 trunk layers, 256 experts top-8)
Act mode     : FP32
Prompt       : "The capital of France is"
Prompt tokens: 5 -> [760 ("The"), 6511 (" capital"), 314 (" of"), 9338 (" France"), 369 (" is")]
Timing       : load+init=83.6 ms, forward(5 tok)=18546.5 ms (3709.3 ms/tok)

Greedy next  : id=11751 " Paris" (logit=17.591295, logprob=-1.086399, prob=0.337429)

Top-10 Next-Token Logits:
  Rank |   TokenID | Token                |       Logit |    LogProb |       Prob
  -----+-----------+----------------------+-------------+------------+-----------
     1 |     11751 | " Paris"             |   17.591295 |  -1.086399 |  0.337429
     2 |     31586 | " ______"            |   16.203794 |  -2.473900 |  0.084256
     3 |      1259 | " __"                |   16.121710 |  -2.555985 |  0.077616
     4 |      3750 | " known"             |   15.904130 |  -2.773565 |  0.062439
     5 |      7201 | " ___"               |   15.318513 |  -3.359182 |  0.034764
     6 |      7172 | " located"           |   15.277544 |  -3.400151 |  0.033368
     7 |       264 | " a"                 |   15.056726 |  -3.620968 |  0.026757
     8 |     29739 | " ____"              |   15.028647 |  -3.649047 |  0.026016
     9 |     12812 | " _."                |   14.805640 |  -3.872054 |  0.020816
    10 |       279 | " the"               |   14.609402 |  -4.068293 |  0.017107
```

#### 2.3 `llama.cpp b12977` Oracle Outputs (`runtime\b12977\llama-server.exe`)
CPU oracle (`-ngl 0 -c 512 --no-warmup`, `/completion` with `n_predict=1, temperature=0.0, n_probs=10, post_sampling_probs=false`):
```text
=== PROMPT: 'The capital of France is' tokens_evaluated: 5
  id= 11751 tok=' Paris'       lp=-1.095828
  id= 31586 tok=' ______'      lp=-2.471132
  id=  1259 tok=' __'          lp=-2.516645
  id=  3750 tok=' known'       lp=-2.872895
  id=  7172 tok=' located'     lp=-3.134948
  id=   264 tok=' a'           lp=-3.236910
  id=  7201 tok=' ___'         lp=-3.622547
  id= 29739 tok=' ____'        lp=-3.702688
  id=   279 tok=' the'         lp=-3.852727
  id=  4444 tok=' …'           lp=-4.211854
```

CPU oracle with FP32 KV & non-FA (`-ngl 0 -c 512 --no-warmup -ctk f32 -ctv f32 -fa off`):
```text
  id= 11751 tok=' Paris'       lp=-1.179120
  id=  1259 tok=' __'          lp=-2.511155
  id= 31586 tok=' ______'      lp=-2.546212
  id=  3750 tok=' known'       lp=-2.702861
  id=  7172 tok=' located'     lp=-2.941304
  id=   264 tok=' a'           lp=-3.074294
  id=  7201 tok=' ___'         lp=-3.736504
  id= 29739 tok=' ____'        lp=-3.780032
  id=   279 tok=' the'         lp=-3.865656
  id=  4444 tok=' …'           lp=-4.322538
```

#### 2.4 Side-by-Side Top-10 Parity Comparison (`"The capital of France is"`)
| Rank | `qwen4_ref --ggml-act-quant` | LogProb | Oracle CPU (`-ctk f32 -fa off`) | LogProb | ΔLogProb (Q8_K vs Oracle f32) | Oracle CPU (`default`) | LogProb |
| ---: | --- | ---: | --- | ---: | ---: | --- | ---: |
| 1 | `11751 " Paris"` | `-1.189922` | `11751 " Paris"` | `-1.179120` | `-0.010802` | `11751 " Paris"` | `-1.095828` |
| 2 | `1259 " __"` | `-2.352480` | `1259 " __"` | `-2.511155` | `+0.158675` | `31586 " ______"` | `-2.471132` |
| 3 | `31586 " ______"` | `-2.558759` | `31586 " ______"` | `-2.546212` | `-0.012547` | `1259 " __"` | `-2.516645` |
| 4 | `3750 " known"` | `-2.695310` | `3750 " known"` | `-2.702861` | `+0.007551` | `3750 " known"` | `-2.872895` |
| 5 | `7172 " located"` | `-3.059215` | `7172 " located"` | `-2.941304` | `-0.117911` | `7172 " located"` | `-3.134948` |
| 6 | `264 " a"` | `-3.148971` | `264 " a"` | `-3.074294` | `-0.074677` | `264 " a"` | `-3.236910` |
| 7 | `7201 " ___"` | `-3.396928` | `7201 " ___"` | `-3.736504` | `+0.339576` | `7201 " ___"` | `-3.622547` |
| 8 | `29739 " ____"` | `-3.672339` | `29739 " ____"` | `-3.780032` | `+0.107693` | `29739 " ____"` | `-3.702688` |
| 9 | `279 " the"` | `-3.859258` | `279 " the"` | `-3.865656` | `+0.006398` | `279 " the"` | `-3.852727` |
| 10 | `4444 " …"` | `-4.232965` | `4444 " …"` | `-4.322538` | `+0.089573` | `4444 " …"` | `-4.211854` |

**Result:** **10/10 exact Top-10 Token ID and rank match** between `qwen4_ref.exe --ggml-act-quant` and `llama-server.exe -ngl 0 -ctk f32 -ctv f32 -fa off`, and **5/5 Top-5 ID set + 10/10 Top-10 ID set match** against default `llama-server.exe -ngl 0`. Small residual logprob differences (`~0.006–0.16` on ranks 1–6) reflect pure-FP32 dequantized dot accumulation order versus `llama.cpp` blockwise `int8` (`ggml_vec_dot_*_q8_K`) integer SIMD reductions across 40 low-bit (`IQ1_M`–`IQ3_S`) layers.

### Single-Token Sanity Check (`"The"`, token `[760]`)
- `qwen4_ref.exe --ggml-act-quant` (`load+init=82.7 ms`, `forward(1 tok)=4840.9 ms`): top-5 `2614 " following"` (`-2.695470`), `220 " "` (`-2.845018`), `328 " \""` (`-3.578831`), `359 " '"` (`-4.736460`), `3296 " question"` (`-4.978138`), `5289 " average"` (`-5.021621`).
- `qwen4_ref.exe` (FP32) (`load+init=84.1 ms`, `forward(1 tok)=4891.7 ms`): `#1 2614 " following"` (`-2.829042` vs `llama-server` Vulkan `-ngl 99 -ot exps=CPU` `-2.828122`, Δ=`-0.000920`).
- `llama-server.exe -ngl 0`: top-5 `2614 " following"` (`-2.821352`), `220 " "` (`-3.108065`), `328 " \""` (`-3.706828`), `359 " '"` (`-4.860463`), `5289 " average"` (`-5.009399`).

---

## 3. Milestone 2 (Step 1) — Wave32 BDA GEMV Microbenchmarks

### Validation & SPIR-V Verification
All 6 compute shaders compiled with `glslc.exe --target-env=vulkan1.3 -O` passed `spirv-val.exe --target-env vulkan1.3` with zero errors (`bf16_gemv.spv`, `f32_gemv.spv`, `q4_k_gemv.spv`, `q5_k_gemv.spv`, `q6_k_gemv.spv`, `q8_0_gemv.spv`).

Command (Vulkan validation layers active):
```cmd
C:\Users\Khalid\Documents\Projects\MOELocally\qwen4-vk\build\qwen4_vk_bench.exe --validation --iters 10 --warmup 2
```
Result: `Validation Summary : errors=0, warnings=0`, `Overall Gate : PASS`.

### Full Release Microbenchmark (`100` Timed Iterations, `10` Warmup)
Command:
```cmd
C:\Users\Khalid\Documents\Projects\MOELocally\qwen4-vk\build\qwen4_vk_bench.exe --iters 100 --warmup 10
```

Verbatim output:
```text
=== qwen4-vk Milestone 2 Step 1: Wave32 BDA GEMV Benchmark ===
Device             : AMD Radeon RX 7600 (AMD proprietary driver 26.11.2 (LLPC))
Vulkan API         : 1.4.359
Compute Queue      : family=1 flags=COMPUTE|TRANSFER|SPARSE tsValidBits=64 tsPeriod=10 ns
Subgroup Mode      : Wave32 enforced (requiredSubgroupSize=32 + REQUIRE_FULL_SUBGROUPS, 0 LDS)
Push Constants Max : 256 B (used=40 B, descriptorSets=0)
Validation Layer   : OFF
Memory Types       :
  DeviceLocal : type[0] heap[1] 0x1 (DEV_LOCAL)
  ReBAR       : type[2] heap[1] 0x7 (DEV_LOCAL|HOST_VIS|HOST_COH)
  StagingRing : type[1] heap[0] 0x6 (HOST_VIS|HOST_COH) (64.00 MiB)
Memory Budget (Before Upload):
  heap[0] HOST_RAM     size=31.92 GiB budget=31.17 GiB usage=64.32 MiB
  heap[1] DEVICE_LOCAL size=7.98 GiB budget=7.19 GiB usage=0.00 MiB
  Allocator Pools: DeviceLocal slabs=0 reserved=0.00 MiB used=0.00 MiB | ReBAR slabs=0 reserved=0.00 MiB used=0.00 MiB
Loaded GGUF Shard  : C:\Users\Khalid\Documents\Projects\MOELocally\models\Qwen4-35B-A3B-GSQ-RCO-GGUF\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf (911 tensors)
Memory Budget (After Upload):
  heap[0] HOST_RAM     size=31.92 GiB budget=31.17 GiB usage=64.32 MiB
  heap[1] DEVICE_LOCAL size=7.98 GiB budget=7.19 GiB usage=694.12 MiB
  Allocator Pools: DeviceLocal slabs=2 reserved=656.00 MiB used=466.13 MiB | ReBAR slabs=1 reserved=32.00 MiB used=1.18 MiB
Staging Ring Chunks Used: 14

Primary Accuracy & Timing Results (iters=100, warmup=10):
  Tensor                           | Format | Shape [K x N]    |      Bytes | max_abs_err |   rms_err |  avg_ms |  min_ms | eff_GB/s | Gate
  ---------------------------------+--------+------------------+------------+-------------+-----------+---------+---------+----------+-----
  blk.0.ffn_gate_inp.weight        | F32    | [2048 x 256]     |   2.00 MiB |    5.96e-07 |  1.43e-07 |  0.0044 |  0.0036 |   483.07 | PASS
  blk.1.ple_key.weight             | BF16   | [2048 x 8192]    |  32.00 MiB |    5.66e-07 |  7.54e-08 |  0.0464 |  0.0430 |   723.68 | PASS
  blk.0.hc_attn_down_inject.weight | Q8_0   | [8192 x 260]     |   2.16 MiB |    1.43e-06 |  3.51e-07 |  0.0129 |  0.0122 |   178.38 | PASS
  blk.0.hc_attn_up.weight          | Q8_0   | [256 x 8192]     |   2.12 MiB |    6.81e-07 |  5.84e-08 |  0.0070 |  0.0063 |   325.32 | PASS
  blk.0.attn_qkv_gate.weight       | Q4_K   | [2048 x 12288]   |  13.50 MiB |    8.34e-07 |  1.36e-07 |  0.0814 |  0.0745 |   174.68 | PASS
  blk.8.attn_qkv_gate.weight       | Q5_K   | [2048 x 12288]   |  16.50 MiB |    1.19e-06 |  1.43e-07 |  0.0907 |  0.0813 |   191.48 | PASS
  output.weight                    | Q6_K   | [2048 x 248320]  | 397.85 MiB |    2.38e-07 |  4.82e-08 |  1.5144 |  1.5023 |   276.13 | PASS

Q8_0 DP4A (dotPacked4x8EXT on-the-fly Q8 activation quant) Comparison:
  Tensor                           | err vs FP32 CPU | err vs Q8_0 CPU |  avg_ms |  min_ms | eff_GB/s
  ---------------------------------+-----------------+-----------------+---------+---------+---------
  blk.0.hc_attn_down_inject.weight |        3.25e-02 |        2.43e-03 |  0.0143 |  0.0139 |   160.98
  blk.0.hc_attn_up.weight          |        2.58e-02 |        1.17e-03 |  0.0078 |  0.0072 |   291.86

Overall Gate       : PASS
```

### Summary Notes
- **Peak DRAM Saturation (`output.weight`, `Q6_K`, `397.85 MiB`):** `276.13 GB/s` sustained (`1.5144 ms` avg, `1.5023 ms` min) against the RX 7600 theoretical `288 GB/s` GDDR6 bus (`95.9%` bus efficiency), with `max_abs_err = 2.38e-07`.
- **Q8_0 FP32-act vs `dotPacked4x8EXT` (DP4A):** The FP32-activation Wave32 path outperforms on-the-fly Q8 activation quantization both in precision (`1.43e-06` vs `3.25e-02` against FP32 CPU) and bandwidth (`325.32 GB/s` vs `291.86 GB/s` on `hc_attn_up`, `178.38 GB/s` vs `160.98 GB/s` on `hc_attn_down_inject`) because RDNA3 Wave32 FP32 arithmetic hides behind weight fetch latency without requiring `subgroupShuffleXor` reduction steps.

---

## 4. Milestone 2 (Steps 2–4) — Full GPU Dense Trunk Parity

### Validation & SPIR-V Verification
All 15 compute shaders (`bf16_gemv`, `f32_gemv`, `q8_0_gemv`, `q4_k_gemv`, `q5_k_gemv`, `q6_k_gemv`, `iq4_xs_gemv`, `rms_norm`, `hc_mix_gate`, `hc_write`, `ple_layer1`, `silu_mul`, `softmax_topk8`, `gdn_step`, `qsa_decode`) compiled cleanly via `glslc.exe --target-env=vulkan1.3 -O` and passed `spirv-val.exe --target-env vulkan1.3` with zero errors.

Command (Vulkan validation layers enabled on `"The"`):
```cmd
C:\Users\Khalid\Documents\Projects\MOELocally\qwen4-vk\build\qwen4_vk_ref.exe --validation --prompt "The"
```
Result: `Validation Summary : errors=0, warnings=0`, `max |dlogit|=3.8147e-06`, `Top-10 Parity : 10/10 exact ID+rank match`, `Overall Gate : PASS`.

### Full Release Parity & Timing Run (`"The"` and `"The capital of France is"`)
Command:
```cmd
C:\Users\Khalid\Documents\Projects\MOELocally\qwen4-vk\build\qwen4_vk_ref.exe
```

Verbatim output:
```text
=== qwen4-vk Milestone 2 (Steps 2-4): Full GPU Dense Trunk & Parity Gate ===
Model              : Qwen4 35B A3B GSQ-RCO (40 trunk layers, 256 experts top-8)
Device             : AMD Radeon RX 7600 (AMD proprietary driver 26.11.2 (LLPC))
Compute Queue      : family=1 tsPeriod=10 ns, Wave32 enforced, 0 descriptor sets
Validation Layer   : OFF
GGUF Mmap + Init   : 89.3 ms
VRAM Dense Weights : 720 tensors, 1800.36 MiB uploaded in 1001.2 ms
VRAM States (M2)   : 103.09 MiB (30x GDN S+conv + PLE hist + 10x QSA FP32 KV max_seq=1024)
VRAM Budget (Resident Dense Trunk + States):
  heap[0] HOST_RAM     size=31.92 GiB budget=31.17 GiB usage=64.32 MiB
  heap[1] DEVICE_LOCAL size=7.98 GiB budget=7.19 GiB usage=2070.12 MiB
  Allocator Pools: DeviceLocal slabs=2 reserved=2048.00 MiB used=1903.92 MiB | ReBAR slabs=1 reserved=16.00 MiB used=1.00 MiB

--- Prompt [1/2]: "The" (1 tok) ---
Prompt tokens      : [760 ("The")]
Timing (1 tok)   : total=1840.57 ms (1840.57 ms/tok)
  Per-Token Avg    : gpu_dense=16.35 ms/tok | gpu_wall=30.24 ms/tok | cpu_moe=1636.00 ms/tok | host_emb_ple=0.08 ms/tok
Logit Diff vs CPU  : max |dlogit|=3.8147e-06 (tok=163724), rms=6.3329e-07 (gate < 1.0000e-02 -> PASS)
Top-10 Parity       : 10/10 exact ID+rank match | CPU ref forward=4198.1 ms (4198.1 ms/tok)

  Rank | GPU ID  | CPU ID  | Token                |  GPU Logit  |  CPU Logit  |    |dLogit| | GPU Prob
  -----+---------+---------+----------------------+-------------+-------------+------------+---------
     1 |    2614 |    2614 | " following"         |   12.317216 |   12.317216 |   0.00e+00 | 0.059069
     2 |     220 |     220 | " "                  |   11.897971 |   11.897973 |   1.91e-06 | 0.038841
     3 |     328 |     328 | " \""                |   11.406143 |   11.406143 |   0.00e+00 | 0.023751
     4 |     359 |     359 | " '"                 |   10.212291 |   10.212291 |   0.00e+00 | 0.007198
     5 |    3296 |    3296 | " question"          |   10.209780 |   10.209780 |   0.00e+00 | 0.007180
     6 |    5289 |    5289 | " average"           |   10.150612 |   10.150611 |   9.54e-07 | 0.006767
     7 |    1118 |    1118 | " first"             |    9.978715 |    9.978715 |   0.00e+00 | 0.005699
     8 |    1324 |    1324 | " number"            |    9.890368 |    9.890368 |   0.00e+00 | 0.005217
     9 |    8057 |    8057 | " agent"             |    9.650152 |    9.650153 |   9.54e-07 | 0.004103
    10 |    5129 |    5129 | " standard"          |    9.551004 |    9.551004 |   0.00e+00 | 0.003715

--- Prompt [2/2]: "The capital of France is" (5 tok) ---
Prompt tokens      : [760 ("The"), 6511 (" capital"), 314 (" of"), 9338 (" France"), 369 (" is")]
Timing (5 tok)   : total=8298.46 ms (1659.69 ms/tok)
  Per-Token Avg    : gpu_dense=14.16 ms/tok | gpu_wall=27.96 ms/tok | cpu_moe=1597.84 ms/tok | host_emb_ple=0.05 ms/tok
Logit Diff vs CPU  : max |dlogit|=4.7684e-06 (tok=221548), rms=9.3682e-07 (gate < 1.0000e-02 -> PASS)
Top-10 Parity       : 10/10 exact ID+rank match | CPU ref forward=17596.9 ms (3519.4 ms/tok)

  Rank | GPU ID  | CPU ID  | Token                |  GPU Logit  |  CPU Logit  |    |dLogit| | GPU Prob
  -----+---------+---------+----------------------+-------------+-------------+------------+---------
     1 |   11751 |   11751 | " Paris"             |   17.591295 |   17.591295 |   0.00e+00 | 0.337430
     2 |   31586 |   31586 | " ______"            |   16.203793 |   16.203794 |   1.91e-06 | 0.084256
     3 |    1259 |    1259 | " __"                |   16.121708 |   16.121710 |   1.91e-06 | 0.077616
     4 |    3750 |    3750 | " known"             |   15.904128 |   15.904130 |   1.91e-06 | 0.062439
     5 |    7201 |    7201 | " ___"               |   15.318512 |   15.318513 |   9.54e-07 | 0.034764
     6 |    7172 |    7172 | " located"           |   15.277542 |   15.277544 |   1.91e-06 | 0.033368
     7 |     264 |     264 | " a"                 |   15.056725 |   15.056726 |   1.91e-06 | 0.026757
     8 |   29739 |   29739 | " ____"              |   15.028646 |   15.028647 |   1.91e-06 | 0.026016
     9 |   12812 |   12812 | " _."                |   14.805639 |   14.805640 |   9.54e-07 | 0.020816
    10 |     279 |     279 | " the"               |   14.609399 |   14.609402 |   2.86e-06 | 0.017107

Overall Gate       : PASS
```

### Summary Notes
- **Bit-Accurate GPU Dense Trunk:** Across all 40 layers (Layer-1 dilated PLE conv + history shift, 80 HC reads/writes, 30 GDN recurrent matrix updates, 10 QSA GQA + 64-dim NEOX RoPE layers, 40 routers + shared experts, and `output.weight`), GPU logits match pure-FP32 CPU reference `qwen4_ref` within **`max |Δlogit| = 4.77e-06`** (`rms = 9.37e-07`) across the full `248,320`-token vocabulary, with **10/10 exact Top-10 match** (`#1 11751 " Paris"`, `|Δlogit| = 0.00`).
- **GPU Trunk Speed vs CPU MoE Bounce:** On `"The capital of France is"`, the entire 40-layer GPU dense trunk + LM head executes in **`14.16 ms/tok`** (`gpu_dense`) / `27.96 ms/tok` (`gpu_wall` including 41 per-layer submits for CPU routed-MoE synchronization), while single-threaded CPU routed-MoE execution (`40 × 8` experts) takes `1,597.84 ms/tok` (`96%` of M2 runtime) — establishing the clear target for Milestone 3 GPU `IQ*` MoE shaders and VRAM LRU expert caching within the remaining **`~5.1 GiB`** RX 7600 budget.

---

## 5. Milestone 3 — GPU IQ* MoE, Zen 3 AVX2 Miss Pool & Per-Layer VRAM Expert Cache

Milestone 3 adds six Wave32 BDA `IQ*` compute shaders (`iq1_m_moe.comp`, `iq2_xxs_moe.comp`, `iq2_xs_moe.comp`, `iq2_s_moe.comp`, `iq3_xxs_moe.comp`, `iq3_s_moe.comp`), extended split-merge support in `silu_mul.comp`, a persistent 12-thread Zen 3 AVX2+FMA3 worker pool (`CpuMoePool`) for all 6 `IQ*` formats, a per-layer `2Q`/LFU-aging VRAM expert cache (`VkExpertCache`) backed by `4,062.00 MiB` (`90 slots/layer x 40 = 3,600` slots) across concurrent compute/transfer slabs, dedicated SDMA Queue Family `2` background promotions, and `HostCached` DMA readback (`hc_mixed_`, `hc_logits_`) replacing uncached WC-ReBAR CPU reads.

### Gate 3a & 3b — `qwen4_vk_bench.exe --moe-kernels` (SPIR-V + Vulkan Validation + Release Kernel Bench)

All 21 `.spv` binaries in `build/shaders/` pass `spirv-val.exe --target-env vulkan1.3` with exit code `0`.

```text
> qwen4_vk_bench.exe --moe-kernels --validation --iters 20 --warmup 2
Validation Summary : errors=0, warnings=0
Overall Gate       : PASS

> qwen4_vk_bench.exe --moe-kernels --iters 100 --warmup 10
=== qwen4-vk Milestone 3 Gate 3a/3b: IQ* GPU & Zen3 AVX2 MoE Kernels ===
Device             : AMD Radeon RX 7600 (AMD proprietary driver 26.11.2 (LLPC))
CPU Worker Pool    : 12 threads (AVX2 + FMA3)
Validation Layer   : OFF

Single-Expert IQ* Matvec Parity & Speed (iters=100, warmup=10):
  Tensor                       | Format  | Shape [K x N]  | GPU max_err | AVX2 max_err | GPU avg_ms | eff_GB/s | Gate
  -----------------------------+---------+----------------+-------------+--------------+------------+----------+-----
  blk.1.ffn_gate_exps.weight   | IQ1_M   | [2048 x 512]   |    2.38e-07 |     5.96e-07 |     0.0029 |    82.14 | PASS
  blk.0.ffn_gate_exps.weight   | IQ2_XXS | [2048 x 512]   |    2.38e-07 |     3.58e-07 |     0.0027 |   102.41 | PASS
  blk.2.ffn_down_exps.weight   | IQ2_XS  | [512 x 2048]   |    1.19e-07 |     1.79e-07 |     0.0055 |    57.04 | PASS
  blk.3.ffn_gate_exps.weight   | IQ2_S   | [2048 x 512]   |    2.38e-07 |     4.77e-07 |     0.0026 |   133.02 | PASS
  blk.8.ffn_down_exps.weight   | IQ3_XXS | [512 x 2048]   |    1.19e-07 |     1.68e-07 |     0.0054 |    76.26 | PASS
  blk.0.ffn_down_exps.weight   | IQ3_S   | [512 x 2048]   |    1.79e-07 |     1.19e-07 |     0.0056 |    81.96 | PASS

Fused 8-Expert MoE End-to-End Parity & Speedup (gate+up+SiLU -> down+scale+sum):
  Layer (Types)       | GPU 8-exp err | AVX2 8-exp err | Scalar ms | AVX2-12T ms | GPU 8-exp ms | Gate
  --------------------+---------------+----------------+-----------+-------------+--------------+-----
  L0 (IQ2_XXS/IQ3_S)  |      8.94e-08 |       7.45e-08 |     38.10 |       0.720 |        0.041 | PASS
  L1 (IQ1_M/IQ2_XXS)  |      6.71e-08 |       7.08e-08 |     32.69 |       1.016 |        0.153 | PASS
  L7 (IQ3_S/IQ3_S)    |      5.96e-08 |       6.71e-08 |     37.09 |       0.992 |        0.148 | PASS

Overall Gate       : PASS
```

### Gate 3a — Full-Model GPU `IQ*` MoE Validation (`--validation --force-gpu-moe`)

```text
> qwen4_vk_ref.exe --validation --force-gpu-moe --prompt "The capital of France is"
=== qwen4-vk Milestone 3: Split GPU+AVX2 MoE & VRAM Cache Engine ===
Model              : Qwen4 35B A3B GSQ-RCO (40 trunk layers, 256 experts top-8)
Device             : AMD Radeon RX 7600 (AMD proprietary driver 26.11.2 (LLPC))
Queues             : compute=family 1 (Wave32) | transfer=family 2 (Dedicated SDMA)
CPU Worker Pool    : 12 threads (AVX2 + FMA3)
MoE Exec Mode      : ForceGpuStream (All 8 Experts on GPU Wave32 IQ* Shaders)
Validation Layer   : ON
GGUF Mmap + Init   : 88.6 ms
VRAM Dense+LUTs    : 720 tensors, 1800.36 MiB uploaded in 1031.6 ms
VRAM States        : 103.09 MiB (max_seq=1024)
VRAM Expert Cache  : 0.00 MiB (0 slots/layer x 40 = 0 slots of 10240, 0.0%)
VRAM Budget (WDDM Guardrail < 6.60 GiB):
  heap[0] HOST_RAM     size=31.92 GiB budget=31.17 GiB usage=128.32 MiB
  heap[1] DEVICE_LOCAL size=7.98 GiB budget=7.19 GiB usage=2082.12 MiB
  Allocator Pools: DeviceLocal slabs=2 reserved=2048.00 MiB used=1904.92 MiB | ReBAR slabs=1 reserved=16.00 MiB used=0.05 MiB

--- Parity Prompt: "The capital of France is" (5 tok) ---
Prompt tokens      : [760 ("The"), 6511 (" capital"), 314 (" of"), 9338 (" France"), 369 (" is")]
Timing (5 tok)   : total=952.74 ms (190.55 ms/tok, 5.25 tok/s)
  Per-Token Avg    : gpu_dense=12.47 ms/tok | gpu_moe=1.70 ms/tok | cpu_miss=0.00 ms/tok | host_emb_ple=0.06 ms/tok
  MoE Cache        : hits=1600/1600 (100.00%), promos=0
Logit Diff vs CPU  : max |dlogit|=5.7220e-06 (tok=11), rms=9.7489e-07 (gate < 1.0000e-04 -> PASS)
Top-10 Parity       : 10/10 exact ID+rank match | CPU scalar ref=17590.6 ms (3518.1 ms/tok)

Validation Summary : errors=0, warnings=0
Overall Gate       : PASS
```

### Gate 3b — Pure 12-Thread Zen 3 AVX2+FMA3 CPU MoE (`--cpu-moe-only`)

```text
> qwen4_vk_ref.exe --cpu-moe-only --prompt "The capital of France is"
MoE Exec Mode      : CpuAvx2Only (All 8 Experts on 12T Zen3 AVX2+FMA3)
Validation Layer   : OFF
Timing (5 tok)   : total=335.71 ms (67.14 ms/tok, 14.89 tok/s)
  Per-Token Avg    : gpu_dense=12.52 ms/tok | gpu_moe=0.00 ms/tok | cpu_miss=46.53 ms/tok | host_emb_ple=0.06 ms/tok
  MoE Cache        : hits=0/1600 (0.00%), promos=0
Logit Diff vs CPU  : max |dlogit|=5.5432e-06 (tok=95921), rms=9.1848e-07 (gate < 1.0000e-04 -> PASS)
Top-10 Parity       : 10/10 exact ID+rank match | CPU scalar ref=17626.5 ms (3525.3 ms/tok)
Overall Gate       : PASS
```

### Gate 3c — `HybridSplitCache` Validation & Release Multi-Token Coding Benchmark

#### Validation Run (`VK_LAYER_KHRONOS_validation`)

```text
> qwen4_vk_ref.exe --validation --prompt "The capital of France is"
Queues             : compute=family 1 (Wave32) | transfer=family 2 (Dedicated SDMA)
MoE Exec Mode      : HybridSplitCache (VRAM LRU + 12T AVX2 Miss + Async SDMA)
Validation Layer   : ON
VRAM Expert Cache  : 4062.00 MiB (90 slots/layer x 40 = 3600 slots of 10240, 35.2%)
VRAM Budget (WDDM Guardrail < 6.60 GiB):
  heap[0] HOST_RAM     size=31.92 GiB budget=31.17 GiB usage=128.32 MiB
  heap[1] DEVICE_LOCAL size=7.98 GiB budget=6.30 GiB usage=6144.12 MiB
Timing (5 tok)   : total=417.29 ms (83.46 ms/tok, 11.98 tok/s)
  Per-Token Avg    : gpu_dense=17.38 ms/tok | gpu_moe=1.06 ms/tok | cpu_miss=35.58 ms/tok | host_emb_ple=0.06 ms/tok
  MoE Cache        : hits=568/1600 (35.50%), promos=1032
Logit Diff vs CPU  : max |dlogit|=4.7684e-06 (tok=29794), rms=8.8103e-07 (gate < 1.0000e-04 -> PASS)
Top-10 Parity       : 10/10 exact ID+rank match | CPU scalar ref=17626.4 ms (3525.3 ms/tok)
Validation Summary : errors=0, warnings=0
Overall Gate       : PASS
```

#### Release Multi-Token Coding Benchmark (`--coding-bench`)

```text
> qwen4_vk_ref.exe --coding-bench
=== qwen4-vk Milestone 3: Split GPU+AVX2 MoE & VRAM Cache Engine ===
Model              : Qwen4 35B A3B GSQ-RCO (40 trunk layers, 256 experts top-8)
Device             : AMD Radeon RX 7600 (AMD proprietary driver 26.11.2 (LLPC))
Queues             : compute=family 1 (Wave32) | transfer=family 2 (Dedicated SDMA)
CPU Worker Pool    : 12 threads (AVX2 + FMA3)
MoE Exec Mode      : HybridSplitCache (VRAM LRU + 12T AVX2 Miss + Async SDMA)
Validation Layer   : OFF
GGUF Mmap + Init   : 85.1 ms
VRAM Dense+LUTs    : 720 tensors, 1800.36 MiB uploaded in 999.4 ms
VRAM States        : 103.09 MiB (max_seq=1024)
VRAM Expert Cache  : 4062.00 MiB (90 slots/layer x 40 = 3600 slots of 10240, 35.2%)
VRAM Budget (WDDM Guardrail < 6.60 GiB):
  heap[0] HOST_RAM     size=31.92 GiB budget=31.17 GiB usage=128.32 MiB
  heap[1] DEVICE_LOCAL size=7.98 GiB budget=6.30 GiB usage=6144.12 MiB
  Allocator Pools: DeviceLocal slabs=2 reserved=2048.00 MiB used=1904.92 MiB | ReBAR slabs=1 reserved=16.00 MiB used=0.05 MiB

--- Parity Prompt: "The capital of France is" (5 tok) ---
Prompt tokens      : [760 ("The"), 6511 (" capital"), 314 (" of"), 9338 (" France"), 369 (" is")]
Timing (5 tok)   : total=374.32 ms (74.86 ms/tok, 13.36 tok/s)
  Per-Token Avg    : gpu_dense=17.91 ms/tok | gpu_moe=1.16 ms/tok | cpu_miss=34.97 ms/tok | host_emb_ple=0.07 ms/tok
  MoE Cache        : hits=568/1600 (35.50%), promos=1032
Logit Diff vs CPU  : max |dlogit|=4.7684e-06 (tok=29794), rms=8.8103e-07 (gate < 1.0000e-04 -> PASS)
Top-10 Parity       : 10/10 exact ID+rank match | CPU scalar ref=17643.0 ms (3528.6 ms/tok)

  Rank | GPU ID  | CPU ID  | Token                |  GPU Logit  |  CPU Logit  |    |dLogit| | GPU Prob
  -----+---------+---------+----------------------+-------------+-------------+------------+---------
     1 |   11751 |   11751 | " Paris"             |   17.591295 |   17.591295 |   0.00e+00 | 0.337429
     2 |   31586 |   31586 | " ______"            |   16.203794 |   16.203794 |   0.00e+00 | 0.084256
     3 |    1259 |    1259 | " __"                |   16.121712 |   16.121710 |   1.91e-06 | 0.077616
     4 |    3750 |    3750 | " known"             |   15.904130 |   15.904130 |   0.00e+00 | 0.062439
     5 |    7201 |    7201 | " ___"               |   15.318514 |   15.318513 |   9.54e-07 | 0.034764
     6 |    7172 |    7172 | " located"           |   15.277544 |   15.277544 |   0.00e+00 | 0.033368
     7 |     264 |     264 | " a"                 |   15.056726 |   15.056726 |   0.00e+00 | 0.026757
     8 |   29739 |   29739 | " ____"              |   15.028647 |   15.028647 |   0.00e+00 | 0.026016
     9 |   12812 |   12812 | " _."                |   14.805639 |   14.805640 |   9.54e-07 | 0.020816
    10 |     279 |     279 | " the"               |   14.609402 |   14.609402 |   0.00e+00 | 0.017107

=== Gate 3c Coding Benchmark (~270-tok Coding Prompt, +16 greedy decode tok) ===
  Pass 1 (Cold Start):
    Prefill (270 tok): 8692.70 ms (32.20 ms/tok)
    Decode  (16 tok) : 535.49 ms (33.47 ms/tok, 29.88 tok/s)
    Combined (286 tok): 30.99 tok/s | gpu_dense=13.64 ms/tok, gpu_moe=2.03 ms/tok, cpu_miss=6.30 ms/tok
    Cache Telemetry   : hits=80225/91520 (87.66%), promos=6052, evictions=2452, resident=3600/3600
    Greedy Sample     : "class SlabAllocator {\npublic:\n    SlabAllocator(VkDevice"
  Pass 2 (Warm Cache):
    Prefill (270 tok): 7621.55 ms (28.23 ms/tok)
    Decode  (16 tok) : 513.51 ms (32.09 ms/tok, 31.16 tok/s)
    Combined (286 tok): 35.16 tok/s | gpu_dense=13.21 ms/tok, gpu_moe=2.08 ms/tok, cpu_miss=3.53 ms/tok
    Cache Telemetry   : hits=83237/91520 (90.95%), promos=2579, evictions=2579, resident=3600/3600
    Greedy Sample     : "class SlabAllocator {\npublic:\n    SlabAllocator(VkDevice"
Peak VRAM Budget After Coding Bench:
  heap[0] HOST_RAM     size=31.92 GiB budget=31.17 GiB usage=128.32 MiB
  heap[1] DEVICE_LOCAL size=7.98 GiB budget=6.31 GiB usage=6146.12 MiB
  Allocator Pools: DeviceLocal slabs=2 reserved=2048.00 MiB used=1904.92 MiB | ReBAR slabs=1 reserved=16.00 MiB used=0.05 MiB

Overall Gate       : PASS
```

### Summary Notes
- **CPU Miss Path Speedup (M2 Scalar -> M3 12-Thread Zen 3 AVX2+FMA3):** Pure CPU routed-MoE latency dropped from `1,597.84 ms/tok` (M2 scalar) to **`46.53 ms/tok`** (`max |Δlogit| = 5.54e-06`), taking total 5-token end-to-end execution to `14.89 tok/s` even with zero cached experts.
- **Hybrid Split GPU+AVX2 + Per-Layer VRAM Cache + `HostCached` DMA Readback:** Storing `3,600` expert slots (`4,062.00 MiB`, `90` slots/layer) in `DEVICE_LOCAL` keeps peak VRAM at **`6,146.12 MiB` (`6.00 GiB`)**—safely under both the `6,550 MiB` hard ceiling and the `6.31 GiB` live `VK_EXT_memory_budget` (zero WDDM paging). On the ~270-token C++ coding prompt + 16 greedy decode tokens, cache hit rate climbs from **`87.66%`** (Pass 1 cold) to **`90.95%`** (Pass 2 warm), reducing `cpu_miss` to **`3.53 ms/tok`** alongside `gpu_dense = 13.21 ms/tok` and `gpu_moe = 2.08 ms/tok`, delivering **`28.23 ms/tok` prefill**, **`32.09 ms/tok` (`31.16 tok/s`) decode**, and **`35.16 tok/s` combined** with **`max |Δlogit| = 4.7684e-06`** and **10/10 exact Top-10 match**.

---

## 6. Milestone 4 — Decode Sync Collapse, int8 QSA KV (32K) & Cooperative-Matrix Prefill

### 6.1 Step 1 & Step 2 (Gates 4a & 4b) — Decode Sync Collapse, Paged `int8` Group-8 QSA KV (`max_seq = 32768`) & 4-Token Sparse Indexer

- **Command 1 (`--coding-bench --compare-coding-fp32`, Release):**

```text
> qwen4_vk_ref.exe --coding-bench --compare-coding-fp32 build\coding_fp32_ref.bin
=== qwen4-vk Milestone 3: Split GPU+AVX2 MoE & VRAM Cache Engine ===
Model              : Qwen4 35B A3B GSQ-RCO (40 trunk layers, 256 experts top-8)
Device             : AMD Radeon RX 7600 (AMD proprietary driver 26.11.2 (LLPC))
Queues             : compute=family 1 (Wave32) | transfer=family 2 (Dedicated SDMA)
CoopMatrix 16x16   : YES (F16*F16->F32)
CPU Worker Pool    : 12 threads (AVX2 + FMA3)
MoE Exec Mode      : HybridSplitCache (VRAM LRU + 12T AVX2 Miss + Async SDMA)
Validation Layer   : OFF
GGUF Mmap + Init   : 86.4 ms
VRAM Dense+LUTs    : 760 tensors, 1825.37 MiB uploaded in 1012.7 ms
VRAM States        : 118.11 MiB (max_seq=32768)
VRAM Expert Cache  : 4062.00 MiB (90 slots/layer x 40 = 3600 slots of 10240, 35.2%)
VRAM Budget (WDDM Guardrail < 6.60 GiB):
  heap[0] HOST_RAM     size=31.92 GiB budget=31.17 GiB usage=132.32 MiB
  heap[1] DEVICE_LOCAL size=7.98 GiB budget=6.31 GiB usage=6085.62 MiB
  Allocator Pools: DeviceLocal slabs=8 reserved=1988.88 MiB used=1945.01 MiB | ReBAR slabs=1 reserved=4.00 MiB used=0.09 MiB

--- Parity Prompt: "The capital of France is" (5 tok) ---
Prompt tokens      : [760 ("The"), 6511 (" capital"), 314 (" of"), 9338 (" France"), 369 (" is")]
Timing (5 tok)   : total=356.52 ms (71.30 ms/tok, 14.02 tok/s)
  Per-Token Avg    : gpu_dense=17.65 ms/tok | gpu_moe=1.20 ms/tok | cpu_miss=34.79 ms/tok | host_emb_ple=0.07 ms/tok | sync_overhead=17.60 ms/tok
  MoE Cache        : hits=568/1600 (35.50%), promos=1032
Logit Diff vs CPU (int8-g8): max |dlogit|=5.2452e-06 (tok=88240), rms=1.2438e-06 (gate < 1.0000e-04 -> PASS)
Logit Diff vs CPU (FP32 KV): max |dlogit|=1.8369e-01 (tok=26543), rms=2.3838e-02, #1 |dLogit|=9.8724e-03 (quant floor metric)
Top-10 Parity (int8-g8)    : 10/10 | Top-10 Parity (FP32 KV): 8/10 rank, 10/10 set | CPU scalar ref=17686.5 ms (3537.3 ms/tok)

  Rank | GPU ID  | Q8 ID   | FP32 ID | Token                |  GPU Logit  |  Q8 Logit   | FP32 Logit  |  |dLogit|Q8 | GPU Prob
  -----+---------+---------+---------+----------------------+-------------+-------------+-------------+-------------+---------
     1 |   11751 |   11751 |   11751 | " Paris"             |   17.581423 |   17.581423 |   17.591295 |    0.00e+00 | 0.337851
     2 |   31586 |   31586 |   31586 | " ______"            |   16.173794 |   16.173794 |   16.203794 |    0.00e+00 | 0.082680
     3 |    1259 |    1259 |    1259 | " __"                |   16.100590 |   16.100588 |   16.121710 |    1.91e-06 | 0.076844
     4 |    3750 |    3750 |    3750 | " known"             |   15.918173 |   15.918173 |   15.904130 |    0.00e+00 | 0.064030
     5 |    7172 |    7172 |    7201 | " located"           |   15.293509 |   15.293509 |   15.318513 |    9.54e-07 | 0.034284
     6 |    7201 |    7201 |    7172 | " ___"               |   15.279276 |   15.279275 |   15.277544 |    9.54e-07 | 0.033800
     7 |     264 |     264 |     264 | " a"                 |   15.050822 |   15.050824 |   15.056726 |    1.91e-06 | 0.026897
     8 |   29739 |   29739 |   29739 | " ____"              |   14.991666 |   14.991665 |   15.028647 |    9.54e-07 | 0.025352
     9 |   12812 |   12812 |   12812 | " _."                |   14.778980 |   14.778984 |   14.805640 |    3.81e-06 | 0.020495
    10 |     279 |     279 |     279 | " the"               |   14.595813 |   14.595813 |   14.609402 |    0.00e+00 | 0.017064

=== Gate 3c Coding Benchmark (~270-tok Coding Prompt, +16 greedy decode tok) ===
  Pass 1 (Cold Start):
    Prefill (270 tok): 7717.22 ms (28.58 ms/tok)
    Decode  (16 tok) : 471.07 ms (29.44 ms/tok, 33.97 tok/s)
      Decode Breakdown: gpu_dense=16.15 | gpu_moe=2.01 | cpu_miss=5.70 | host_emb=0.05 | sync_overhead=5.54 ms/tok
    Combined (286 tok): 34.93 tok/s | gpu_dense=14.04 ms/tok, gpu_moe=2.02 ms/tok, cpu_miss=6.47 ms/tok, sync_overhead=6.04 ms/tok
    Cache Telemetry   : hits=80192/91520 (87.62%), promos=6060, evictions=2460, resident=3600/3600
    Greedy Sample     : "class SlabAllocator {\npublic:\n    SlabAllocator(VkDevice"
  Pass 2 (Warm Cache):
    Prefill (270 tok): 6469.94 ms (23.96 ms/tok)
    Decode  (16 tok) : 447.86 ms (27.99 ms/tok, 35.73 tok/s)
      Decode Breakdown: gpu_dense=16.02 | gpu_moe=2.01 | cpu_miss=4.85 | host_emb=0.02 | sync_overhead=5.10 ms/tok
    Combined (286 tok): 41.34 tok/s | gpu_dense=13.57 ms/tok, gpu_moe=2.07 ms/tok, cpu_miss=3.58 ms/tok, sync_overhead=4.95 ms/tok
    Cache Telemetry   : hits=83294/91520 (91.01%), promos=2532, evictions=2532, resident=3600/3600
    Greedy Sample     : "class SlabAllocator {\npublic:\n    SlabAllocator(VkDevice"
  Coding Pass 2 vs FP32 Ref: max |dlogit|=1.8644e+00 (tok=12867), rms=2.8569e-01, Top-1=MATCH, Top-10=7/10, Greedy16=EXACT -> PASS
Peak VRAM Budget After Coding Bench:
  heap[0] HOST_RAM     size=31.92 GiB budget=31.17 GiB usage=132.32 MiB
  heap[1] DEVICE_LOCAL size=7.98 GiB budget=6.28 GiB usage=6087.62 MiB
  Allocator Pools: DeviceLocal slabs=8 reserved=1988.88 MiB used=1945.01 MiB | ReBAR slabs=1 reserved=4.00 MiB used=0.09 MiB

Overall Gate       : PASS
```

- **Command 2 (`--validation --smoke-8k`, Debug Validation Layer ON):**

```text
> qwen4_vk_ref.exe --validation --smoke-8k
=== Gate 4b Synthetic 8,192-Token Sparse QSA Top-512 Smoke Check ===
  [8K-QSA Oracle pos=8191 n_bid=2048 tail=0] top512_match=512/512 | sparse_gqa max_err=1.26e-08 -> PASS
  [8K-QSA Oracle pos=8193 n_bid=2048 tail=2] top512_match=512/512 | sparse_gqa max_err=1.26e-08 -> PASS
  [8K-QSA 40-Layer Steps pos=8191..8194] avg=89.57 ms/tok | kv_pages=3 | logits_finite=YES max_abs=18.34 -> PASS
Peak VRAM Budget After 8K Smoke:
  heap[0] HOST_RAM     size=31.92 GiB budget=31.17 GiB usage=132.32 MiB
  heap[1] DEVICE_LOCAL size=7.98 GiB budget=6.32 GiB usage=6197.62 MiB
  Allocator Pools: DeviceLocal slabs=10 reserved=2098.88 MiB used=2055.01 MiB | ReBAR slabs=1 reserved=4.00 MiB used=0.09 MiB

Validation Summary : errors=0, warnings=0

Overall Gate       : PASS
```

---

### 6.2 Step 3 (Gate 4c) — `VK_KHR_cooperative_matrix` (`16x16x16` F16×F16→F32) Batched Prefill (`B = 256` + Async CPU/GPU MoE Overlap)

- **Unit GEMM Benchmark (`--coop-gemm --validation` & Release `--coop-gemm`):**
  - `--validation` check: `Validation Summary : errors=0, warnings=0`, `17/17` tests `PASS` (`max_abs_err` `2.05e-04` to `1.98e-03 < 5.00e-03`).
  - Release timing (`--coop-gemm`, `warmup=10, iters=25`):

```text
> qwen4_vk_bench.exe --coop-gemm
=== qwen4-vk Milestone 4 Gate 4c: VK_KHR_cooperative_matrix 16x16x16 F16->F32 GEMM ===
Device             : AMD Radeon RX 7600 (AMD proprietary driver 26.11.2 (LLPC))
Subgroup Mode      : Wave32 enforced + VK_KHR_cooperative_matrix (16x16x16 F16*F16->F32)
Validation Layer   : OFF
Timing Config      : warmup=10, iters=25 (limit < 5.00e-03)

  Tensor / Test                     | Format  | Shape [M x N x K]  | max_abs_err |   rms_err | gemm_ms | tot_ms | eff_TFLOPS | Gate
  ----------------------------------+---------+--------------------+-------------+-----------+---------+--------+------------+-----
  blk.0.hc_attn_down_inject.weight  | Q8_0    | [5x260x8192]       |    1.24e-03 |  2.50e-04 |   0.007 |  0.260 |       2.95 | PASS
  blk.0.hc_attn_down_inject.weight  | Q8_0    | [64x260x8192]      |    1.98e-03 |  2.60e-04 |   0.376 |  0.563 |       0.73 | PASS
  blk.0.hc_attn_down_inject.weight  | Q8_0    | [128x260x8192]     |    1.75e-03 |  2.63e-04 |   0.007 |  0.292 |      77.24 | PASS
  blk.0.ssm_out.weight              | Q6_K    | [5x2048x4096]      |    5.07e-04 |  1.00e-04 |   0.187 |  0.323 |       0.45 | PASS
  blk.0.ssm_out.weight              | Q6_K    | [64x2048x4096]     |    5.95e-04 |  9.79e-05 |   0.008 |  0.216 |     135.79 | PASS
  blk.0.ssm_out.weight              | Q6_K    | [128x2048x4096]    |    6.03e-04 |  9.81e-05 |   0.009 |  0.255 |     244.70 | PASS
  blk.0.attn_qkv_gate.weight [tile] | Q4_K    | [5x4096x2048]      |    4.36e-04 |  8.15e-05 |   0.199 |  0.325 |       0.42 | PASS
  blk.0.attn_qkv_gate.weight [tile] | Q4_K    | [64x4096x2048]     |    6.56e-04 |  8.14e-05 |   0.204 |  0.366 |       5.27 | PASS
  blk.0.attn_qkv_gate.weight [tile] | Q4_K    | [128x4096x2048]    |    5.30e-04 |  8.15e-05 |   0.326 |  0.367 |       6.60 | PASS
  blk.0.ffn_gate_exps.weight [e0]   | IQ2_XXS | [8x512x2048]       |    3.09e-04 |  7.81e-05 |   0.007 |  0.130 |       2.35 | PASS
  blk.0.ffn_gate_exps.weight [e0]   | IQ2_XXS | [64x512x2048]      |    3.45e-04 |  7.91e-05 |   0.290 |  0.319 |       0.46 | PASS
  blk.0.ffn_down_exps.weight [e0]   | IQ3_S   | [8x2048x512]       |    2.26e-04 |  3.83e-05 |   0.004 |  0.062 |       4.12 | PASS
  blk.0.ffn_down_exps.weight [e0]   | IQ3_S   | [64x2048x512]      |    3.88e-04 |  3.81e-05 |   0.004 |  0.063 |      33.99 | PASS
  blk.1.ffn_gate_exps.weight [e0]   | IQ1_M   | [64x512x2048]      |    3.34e-04 |  7.83e-05 |   0.007 |  0.152 |      19.13 | PASS
  blk.2.ffn_down_exps.weight [e0]   | IQ2_XS  | [64x2048x512]      |    2.05e-04 |  3.74e-05 |   0.138 |  0.166 |       0.97 | PASS
  blk.3.ffn_gate_exps.weight [e0]   | IQ2_S   | [64x512x2048]      |    3.54e-04 |  7.82e-05 |   0.291 |  0.320 |       0.46 | PASS
  blk.8.ffn_down_exps.weight [e0]   | IQ3_XXS | [64x2048x512]      |    2.22e-04 |  3.97e-05 |   0.004 |  0.064 |      32.67 | PASS

Overall Gate       : PASS
```

- **Full `B = 256` Prefill Parity + Vulkan Validation (`--validation --prefill-parity`):**
  - Exited `0`, `Validation Summary : errors=0, warnings=0` across both 5-token (`"The capital of France is"`) and multi-chunk 270-token (`chunks=2`, `240.46 tok/s`) runs.

- **Full Release Prefill Benchmark (`--prefill-bench`, 270-tok & Exact `3,883`-tok Prompts):**

```text
> qwen4_vk_ref.exe --prefill-bench
=== qwen4-vk Milestone 3: Split GPU+AVX2 MoE & VRAM Cache Engine ===
Model              : Qwen4 35B A3B GSQ-RCO (40 trunk layers, 256 experts top-8)
Device             : AMD Radeon RX 7600 (AMD proprietary driver 26.11.2 (LLPC))
Queues             : compute=family 1 (Wave32) | transfer=family 2 (Dedicated SDMA)
CoopMatrix 16x16   : YES (F16*F16->F32)
CPU Worker Pool    : 12 threads (AVX2 + FMA3)
MoE Exec Mode      : HybridSplitCache (VRAM LRU + 12T AVX2 Miss + Async SDMA)
Validation Layer   : OFF
GGUF Mmap + Init   : 89.0 ms
VRAM Dense+LUTs    : 760 tensors, 1825.37 MiB uploaded in 1019.2 ms
VRAM States        : 118.11 MiB (max_seq=32768)
VRAM Expert Cache  : 4062.00 MiB (90 slots/layer x 40 = 3600 slots of 10240, 35.2%)
VRAM Budget (WDDM Guardrail < 6.60 GiB):
  heap[0] HOST_RAM     size=31.92 GiB budget=31.17 GiB usage=132.32 MiB
  heap[1] DEVICE_LOCAL size=7.98 GiB budget=6.31 GiB usage=6085.62 MiB
  Allocator Pools: DeviceLocal slabs=8 reserved=1988.88 MiB used=1945.01 MiB | ReBAR slabs=1 reserved=4.00 MiB used=0.09 MiB

=== Gate 4c Part 1: Cooperative-Matrix Prefill vs Single-Token Parity ===

--- Prefill Parity (The capital of France is, 5 tok) ---
Prefill Timing     : 157.26 ms (31.45 ms/tok, 31.79 tok/s, chunks=1) vs 1-tok dec-loop 354.99 ms (14.08 tok/s)
  Breakdown        : gpu_dense=73.69 ms | moe_wall=70.59 ms (gpu_moe=58.29 ms, cpu_miss=0.56 ms) | host_emb=0.09 ms | sync=12.90 ms
  MoE Dispatch     : hits=1598 | misses=2 (gpu_stream_exp=0, cpu_miss_exp=2, promos=2)
Logit Diff vs Dec  : rms=5.9769e-03, max |dlogit|=3.8019e-02 (tok=105426), #1 |dLogit|=1.1911e-02 (FP16 short gate: rms < 1e-2 & 10/10 rank)
Top-10 Parity       : 10/10 rank, 10/10 set, Top-1=MATCH -> PASS

  Rank | Prefill | Decode  | Token                | Prefill Logit | Decode Logit  |  |dLogit| | Prob
  -----+---------+---------+----------------------+---------------+---------------+-----------+---------
     1 |   11751 |   11751 | " Paris"             |     17.593334 |     17.581423 |  1.19e-02 | 0.339367
     2 |   31586 |   31586 | " ______"            |     16.185343 |     16.173794 |  1.15e-02 | 0.083021
     3 |    1259 |    1259 | " __"                |     16.109264 |     16.100590 |  8.67e-03 | 0.076939
     4 |    3750 |    3750 | " known"             |     15.919616 |     15.918173 |  1.44e-03 | 0.063648
     5 |    7172 |    7172 | " located"           |     15.289232 |     15.293509 |  4.28e-03 | 0.033885
     6 |    7201 |    7201 | " ___"               |     15.276151 |     15.279276 |  3.13e-03 | 0.033445
     7 |     264 |     264 | " a"                 |     15.052490 |     15.050822 |  1.67e-03 | 0.026742
     8 |   29739 |   29739 | " ____"              |     15.001653 |     14.991666 |  9.99e-03 | 0.025417
     9 |   12812 |   12812 | " _."                |     14.774379 |     14.778980 |  4.60e-03 | 0.020249
    10 |     279 |     279 | " the"               |     14.599199 |     14.595813 |  3.39e-03 | 0.016995

--- Prefill Parity (270-tok Coding Prompt, 270 tok) ---
Prefill Timing     : 1059.94 ms (3.93 ms/tok, 254.73 tok/s, chunks=2) vs 1-tok dec-loop 7671.53 ms (35.20 tok/s)
  Breakdown        : gpu_dense=262.82 ms | moe_wall=759.92 ms (gpu_moe=357.51 ms, cpu_miss=287.80 ms) | host_emb=3.66 ms | sync=33.55 ms
  MoE Dispatch     : hits=79788 | misses=6612 (gpu_stream_exp=856, cpu_miss_exp=1947, promos=141)
Logit Diff vs Dec  : rms=2.4575e-01, max |dlogit|=1.5205e+00 (tok=48296), #1 |dLogit|=5.5025e-01 (FP16 long gate: Top-1 & 10/10 set)
Top-10 Parity       : 6/10 rank, 10/10 set, Top-1=MATCH -> PASS

  Rank | Prefill | Decode  | Token                | Prefill Logit | Decode Logit  |  |dLogit| | Prob
  -----+---------+---------+----------------------+---------------+---------------+-----------+---------
     1 |    1005 |    1005 | "class"              |     20.049313 |     20.599560 |  5.50e-01 | 0.314095
     2 |    1032 |    1032 | "#include"           |     19.863121 |     19.919216 |  5.61e-02 | 0.260735
     3 |    1193 |    1193 | "struct"             |     19.751823 |     19.590679 |  1.61e-01 | 0.233272
     4 |     320 |     320 | "//"                 |     19.074505 |     19.027880 |  4.66e-02 | 0.118497
     5 |    4075 |    4075 | "template"           |     16.932507 |     17.340117 |  4.08e-01 | 0.013914
     6 |    5355 |    2159 | "#ifndef"            |     16.611284 |     16.776653 |  1.65e-01 | 0.010091
     7 |    2159 |    5355 | "namespace"          |     16.418377 |     16.658836 |  2.40e-01 | 0.008321
     8 |     972 |     972 | "void"               |     16.066828 |     16.054413 |  1.24e-02 | 0.005854
     9 |    8746 |    6287 | "enum"               |     15.821068 |     15.663098 |  1.58e-01 | 0.004579
    10 |    6287 |    8746 | "#pragma"            |     15.684971 |     15.445837 |  2.39e-01 | 0.003996

=== Gate 4c Part 2: 270-Token Coding Prefill Benchmark (+16 greedy decode) ===
  Pass 1 (Cold Start):
    Prefill (270 tok, 2 chunks): 1697.09 ms (6.29 ms/tok, 159.10 tok/s)
      Breakdown: gpu_dense=285.13 ms | moe_wall=1314.20 ms (gpu_moe=312.54 ms, cpu_miss=428.37 ms) | host_emb=3.93 ms | sync=93.82 ms
      MoE Cache: pf_hits=1866/86400 (2.16%), stream_exp=4461, cpu_exp=2962, promos=1114, evictions=0, resident=2188/3600
    Decode  (16 tok): 612.58 ms (38.29 ms/tok, 26.12 tok/s, dec_hits=79.02%)
    Greedy Sample: "class SlabAllocator {\npublic:\n    SlabAllocator(VkDevice"
  Pass 2 (Warm Cache):
    Prefill (270 tok, 2 chunks): 1357.21 ms (5.03 ms/tok, 198.94 tok/s)
      Breakdown: gpu_dense=279.81 ms | moe_wall=989.25 ms (gpu_moe=358.31 ms, cpu_miss=334.69 ms) | host_emb=4.02 ms | sync=84.13 ms
      MoE Cache: pf_hits=62513/86400 (72.35%), stream_exp=2433, cpu_exp=2149, promos=974, evictions=80, resident=3114/3600
    Decode  (16 tok): 384.39 ms (24.02 ms/tok, 41.62 tok/s, dec_hits=97.81%)
    Greedy Sample: "class SlabAllocator {\npublic:\n    SlabAllocator(VkDevice"
  Cold 270-tok Greedy16 vs FP32 Ref: EXACT -> PASS
  Warm 270-tok Greedy16 vs FP32 Ref: EXACT -> PASS

=== Gate 4c Part 3: Exact 3883-Token Long Coding Prefill Benchmark (+16 greedy decode) ===
  Pass 1 (Cold Start):
    Prefill (3883 tok, 16 chunks): 17704.06 ms (4.56 ms/tok, 219.33 tok/s)
      Breakdown: gpu_dense=4490.53 ms | moe_wall=12638.60 ms (gpu_moe=4262.75 ms, cpu_miss=4310.93 ms) | host_emb=90.53 ms | sync=484.41 ms
      MoE Cache: pf_hits=957229/1242560 (77.04%), stream_exp=26898, cpu_exp=27546, promos=4305, evictions=755, resident=3600/3600
    Decode  (16 tok): 599.01 ms (37.44 ms/tok, 26.71 tok/s, dec_hits=79.02%)
    Greedy Sample: "// File: include/qwen4/vk_expert_cache.hpp\n#pragma once"
  Pass 2 (Warm Cache):
    Prefill (3883 tok, 16 chunks): 15545.14 ms (4.00 ms/tok, 249.79 tok/s)
      Breakdown: gpu_dense=4430.00 ms | moe_wall=10804.05 ms (gpu_moe=4349.35 ms, cpu_miss=3733.03 ms) | host_emb=50.84 ms | sync=260.25 ms
      MoE Cache: pf_hits=1115369/1242560 (89.76%), stream_exp=16575, cpu_exp=25260, promos=717, evictions=751, resident=3600/3600
    Decode  (16 tok): 652.22 ms (40.76 ms/tok, 24.53 tok/s, dec_hits=79.75%)
    Greedy Sample: "// File: include/qwen4/vk_expert_cache.hpp\n#pragma once"
Peak VRAM Budget After Prefill Bench:
  heap[0] HOST_RAM     size=31.92 GiB budget=31.17 GiB usage=132.32 MiB
  heap[1] DEVICE_LOCAL size=7.98 GiB budget=6.32 GiB usage=6179.88 MiB
  Allocator Pools: DeviceLocal slabs=9 reserved=2069.06 MiB used=2025.20 MiB | ReBAR slabs=3 reserved=16.00 MiB used=12.96 MiB

Overall Gate       : PASS
```

### Summary Notes
- **Decode Sync Collapse & `int8` Group-8 QSA KV (Gates 4a & 4b):** Collapsing layer command submissions with `VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT` barriers and skipping `HostCached` readback on zero-miss layers reduced decode `sync_overhead` to **`5.10 ms/tok`** on Coding Pass 2 (`35.73 tok/s` standalone, and up to **`41.62 tok/s`** at `97.81%` cache hit rate after Gate 4c Pass 2 warm prefill) compared to `31.16 tok/s` in Milestone 3. Paging non-rotated per-head `int8` group-8 KV (`4,096`-token pages, `max_seq = 32768`) holds Page 0 GPU state to **`118.11 MiB`** while preserving all **`3,600` expert cache slots (`4,062.00 MiB`)**, passing `--validation --smoke-8k` (`top512_match = 512/512`, `sparse_gqa max_err = 1.26e-08`, `errors=0, warnings=0`) and matching FP32 Coding Pass 2 with `Greedy16 = EXACT`.
- **Cooperative-Matrix Batched Prefill (Gate 4c):** Using `VK_KHR_cooperative_matrix` (`16x16x16` F16×F16→F32) with `B = 256` chunks, Wave32 `gdn_prefill`/`qsa_prefill`, expert-grouped MoE GEMMs, `cnt >= 3` ping-pong SDMA streaming, and asynchronous `AsyncCpuRunner` 12-thread AVX2 overlap lifted `270`-token coding prefill from **`23.96 ms/tok` (`41.7 tok/s`)** single-token decode-loop up to **`254.73 tok/s`** (`1,059.94 ms`, `6.1x–7.2x` speedup; Pass 2 warm **`198.94 tok/s`** + **`41.62 tok/s`** decode) and achieved **`219.33 tok/s` cold / `249.79 tok/s` warm (`15.55 s` total)** on the exact **`3,883`-token** coding prompt while keeping peak `DEVICE_LOCAL` VRAM at **`6,179.88 MiB`** (`< 6,550 MiB`).





## 7. Milestone 5 - Native `blk.40` MTP Drafter, OpenAI Server & EvalPlus Gate

### 7.1 `blk.40` MTP residency & VRAM guardrail

`blk.40` is loaded as layer index `40` (a QSA + MoE layer with its own hyper-connections) plus the `nextn.{eh_proj,enorm,hnorm,hc_head_*}` fusion/head weights. Measured `DEVICE_LOCAL`:

| Configuration | `DEVICE_LOCAL` | Note |
| --- | --- | --- |
| `qwen4_vk_ref` with MTP, 90 slots/layer | `6,441.38 MiB` | `<= 6,450 MiB`, so the 88-slot reduction was **not** triggered; peak `<= 6,550 MiB` |
| `qwen4_vk_server` with MTP, at start (1 KV page) | `6,347.13 MiB` | prefill scratch is allocated lazily on first request |
| `qwen4_vk_ref --cpu-moe-only` (MTP), 1 MiB cache | `2,377.38 MiB` | deterministic-MoE equivalence runs |

### 7.2 Gate 5a - Exact greedy equivalence & validation

The MTP drafter runs on its own relative position origin, and the speculative window rolls back through a device snapshot of GDN `S`/conv, PLE conv history and indexer tails, replaying the accepted prefix.

**Gate command (PASS):**

```text
> qwen4_vk_ref.exe --validation --mtp-check --exact-rows --cpu-moe-only --max-new 64
[mtp-check] prompt=short spec=2 identical=YES
[mtp-check] prompt=short spec=3 identical=YES
[mtp-check] prompt=coding spec=2 identical=YES
[mtp-check] prompt=coding spec=3 identical=YES
[mtp-check] PASS (token-for-token identical)
[validation] errors=0 warnings=0
```

`--exact-rows` verifies each row through the same `forward_token` arithmetic as `--spec 0` (the batched verify is the default; see below). `--cpu-moe-only` makes expert execution deterministic.

**Default batched verify** (`forward_prefill_rows`, cooperative-matrix F16 activations) is not bit-identical to the F32 decode GEMV path. Measured batch-vs-decode agreement on the coding prompt (`--verify-parity`, 8 rows):

```text
[verify-parity] row=0 batched=6638 sequential=6638 MATCH margin=1.2029 max|dlogit|=0.4271
[verify-parity] row=1 batched=365 sequential=365 MATCH margin=9.2319 max|dlogit|=0.5703
[verify-parity] row=2 batched=41315 sequential=41315 MATCH margin=3.1727 max|dlogit|=0.3792
[verify-parity] row=3 batched=313 sequential=313 MATCH margin=3.5379 max|dlogit|=0.5106
[verify-parity] row=4 batched=198 sequential=198 MATCH margin=2.7175 max|dlogit|=0.3160
[verify-parity] row=5 batched=860 sequential=860 MATCH margin=1.5749 max|dlogit|=0.2971
[verify-parity] row=6 batched=25 sequential=25 MATCH margin=9.3001 max|dlogit|=0.7470
[verify-parity] 7/7 rows match
```

Every immediate row matches, but `max|dlogit|` reaches `0.75`, so a near-tie (margin below that) can flip the greedy choice over 64 tokens: in the default mode `--mtp-check` reports `spec=2/3 identical=YES` on `"The capital of France is"` and `identical=NO` on the coding prompt, while the exact-row mode is identical on both.

### 7.3 Gate 5a - Speculative throughput (270-token coding prompt, 64 new tokens, warm)

| `--spec` | draft vocab | tok/s | accept | tok/step | drafts | verify tok | replay tok | peak `DEVICE_LOCAL` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0` (baseline) | - | **38.92** | - | 1.00 | 0 | 0 | 0 | `6,441.38 MiB` |
| `2` | full | `10.66` | `50.0%` | `2.00` | 64 | 96 | 22 | `6,441.38 MiB` |
| `3` | full | `8.60` | `31.3%` | `1.94` | 99 | 132 | 38 | `6,441.38 MiB` |
| `7` | full | `8.87` | `39.3%` | `4.00` | 28 | 32 | 15 | `6,441.38 MiB` |
| `2` | `draft_vocab_en.bin` | `9.73` | `37.5%` | `1.78` | 72 | 108 | 27 | `6,441.38 MiB` |

Draft acceptance on the short prompt in batched mode was higher (`91.3%` at `--spec 2`, `87.0%` at `--spec 3`). Speculation **does not yet beat plain decode on this machine**: the batched verify pays a per-layer host sync (40 per chunk) that dominates at `B <= 8`, so a 3-row verify costs about as much as 3 decodes while each draft and replay is pure extra work. The acceptance rate is not the bottleneck; the small-batch prefill path is.

### 7.4 Gate 5b - `qwen4_vk_server` smoke

`qwen4_vk_server.exe --port 8080 --max-seq 32768` (default reasoning effort `none` -> template effort `off`).

- `GET /v1/models` -> `{"data":[{"id":"qwen4-35b-a3b-gsq-rco-iq3-xxs-vk","object":"model","owned_by":"qwen4-vk"}],"object":"list"}`
- `GET /metrics` -> `{"cache_hit_rate":0.508,"cache_hits":20009,"cache_misses":19351,"decode_tok_s":28.28,"device_local_mib":6179.875,"mtp_accept_rate":0.0,"mtp_accepted":0,"mtp_drafts":0,"prefill_tok_s":78.87,"requests":2}`
- **Reasoning off** (`reasoning_effort: "none"`, non-stream): `finish_reason=stop`, `17` completion tokens, `reasoning_content` absent, content:

```python
def add(a, b):
    return a + b
```

- **Reasoning budgeted** (`reasoning_effort: "low"`, `reasoning_budget_tokens: 64`, `max_tokens: 256`, SSE stream): `26` chunks, `finish_reason=stop`, `30` reasoning chars (`" The user wants just the code."`) followed by `45` content chars of Python - thinking closed cleanly and the answer was not starved.
- **Forced budget cutoff** (`reasoning_effort: "high"`, `reasoning_budget_tokens: 4`): reasoning capped at `4` tokens (`": The user wants"`), then a complete `mul(a, b)` answer was emitted.

The server runs the non-speculative engine, so `mtp_accept_rate` reads `0.0` (the MTP drafter is exercised by `qwen4_vk_ref --spec`).

### 7.5 Gate 5c - Full EvalPlus (`HumanEval` / `HumanEval+`, 164 tasks)

Harness entry added to `scripts/benchmark_evalplus.py` as `qwen4-vk` (alias `qwen4-35b-a3b-gsq-rco-iq3-xxs-vk`, `base_url http://127.0.0.1:8080/v1`, `temp 0.0`, reasoning off). Its output files are distinct from the existing `llama.cpp` / `strata` result files.

An earlier run of the same command scored `73.17% / 72.56%`; it was invalid because the server's `--reasoning-effort none` default was not normalized to the template's `off`, so 36/164 answers were emptied by unbudgeted thinking (all 768 requested tokens spent on reasoning). After the fix the same target was re-run:

| Engine | HumanEval Base | HumanEval+ | Warm decode | Warm prefill |
| --- | --- | --- | --- | --- |
| **`qwen4-vk`** (this engine, RX 7600 Vulkan) | **93.29%** (`153/164`) | **87.80%** (`144/164`) | **38.92 tok/s** (`--spec 0`, warm, 270-tok prompt) / `41.62 tok/s` (M4) | **249.79 tok/s** (M4, warm 3,883-tok) |
| Tuned **Strata HIP** | `93.90%` | `89.02%` | `58.0-58.7 tok/s` | `703.0 tok/s` |
| **`llama.cpp b12977`** | `91.5%` | `87.2%` | `29.8 tok/s` | `64.5 tok/s` |

`qwen4-vk` is within `0.61` points of the tuned Strata HIP build on Base and `1.22` on Plus, and above the `llama.cpp b12977` figures on both, with decode between the two and prefill between `llama.cpp` and Strata. The decode/prefill figures come from the engine benchmarks (Section 6 and 7.3), not from sampling during the eval run.

The server was stopped after the run (`qwen4_vk_server` processes: 0), freeing the GPU. `strata-rx7600` was only read for reference and no existing `results/` file was overwritten.

### 7.4 Milestone 5.1 - Multi-row (`M = 1..4`) Wave32 dense GEMV path

#### Kernel parity (`--gemv-parity`, real GGUF weights, RX 7600)

Each case runs `M` separate single-row `cmd_gemv` calls and one `cmd_gemv_multi(batch_m = M, in_stride = K, out_stride = N)`, then compares all `M` output vectors. Verbatim (M = 4 rows shown; M = 1..3 identical in verdict):

```text
[gemv-parity] ffn_gate_inp         type=F32     K=2048  N=256     M=4 max|d|=0.000e+00 PASS
[gemv-parity] ffn_gate_shexp       type=Q8_0    K=2048  N=512     M=4 max|d|=0.000e+00 PASS
[gemv-parity] ssm_out              type=Q6_K    K=4096  N=2048    M=4 max|d|=4.768e-07 PASS
[gemv-parity] attn_qkv_gate        type=Q4_K    K=2048  N=12288   M=4 max|d|=1.431e-06 PASS
[gemv-parity] ssm_out              type=Q5_K    K=4096  N=2048    M=4 max|d|=8.345e-07 PASS
[gemv-parity] attn_qkv_gate        type=IQ4_XS  K=2048  N=12288   M=4 max|d|=0.000e+00 PASS
[gemv-parity] ple_conv1d           type=BF16    K=4     N=8192    M=4 max|d|=0.000e+00 PASS
[gemv-parity] PASS
```

Worst case `1.431e-06`, far below the `1e-4` target. `batch_m = 1` is bit-identical (`0.000e+00`) because the shaders keep the original fast path untouched. All seven `.comp` files compile with `glslc --target-env=vulkan1.3 -O` and pass `spirv-val --target-env vulkan1.3`:

```text
f32_gemv : glslc=0 spirv-val=0      q5_k_gemv : glslc=0 spirv-val=0
bf16_gemv : glslc=0 spirv-val=0     q6_k_gemv : glslc=0 spirv-val=0
q8_0_gemv : glslc=0 spirv-val=0     iq4_xs_gemv : glslc=0 spirv-val=0
q4_k_gemv : glslc=0 spirv-val=0
```

Under `VK_LAYER_KHRONOS_validation` (`--gemv-parity --validation`): `[gemv-parity] PASS`, `[validation] errors=0 warnings=0`.

#### Speculative throughput, warm (270-token coding prompt, `--warmup`)

Measured with the existing verify path (the small-batch verify is not wired yet - see the status note below):

| max-new | `--spec` | draft vocab | tok/s | accept | tok/step | draft ms | verify ms | replay ms | peak `DEVICE_LOCAL` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | `0` | - | **38.92** | - | 1.00 | 0 | 0 | 0 | `6,441.38 MiB` |
| 64 | `2` | full | `10.66` | `50.0%` | `2.00` | 481.7 | 4,396.1 | 830.2 | `6,441.38 MiB` |
| 64 | `3` | full | `8.60` | `31.3%` | `1.94` | 680.2 | 5,038.8 | 1,377.1 | `6,441.38 MiB` |
| 64 | `7` | full | `8.87` | `39.3%` | `4.00` | - | - | - | `6,441.38 MiB` |
| 64 | `2` | `draft_vocab_en.bin` | `9.73` | `37.5%` | `1.78` | 474.9 | 4,912.5 | 894.1 | `6,441.38 MiB` |
| 128 | `0` | - | **34.86** | - | 1.00 | 0 | 0 | 0 | `6,441.38 MiB` |
| 128 | `2` | full | `10.49` | `47.7%` | `1.97` | 898.8 | 8,997.8 | 1,762.1 | `6,441.38 MiB` |
| 128 | `3` | full | `9.53` | `38.4%` | `2.17` | 1,198.0 | 8,717.6 | 2,910.0 | `6,441.38 MiB` |

Peak `DEVICE_LOCAL` stays at `6,441.38 MiB` (`<= 6,450`), so the 88-slot reduction is not needed.

#### Status of Milestone 5.1 (what is and is not wired)

Done and verified: multi-row `M = 1..4` support in all 7 dense GEMV shaders (`batch_m`, `in_stride`, `out_stride` push constants, original fast path preserved), `GemvPC`/`cmd_gemv_multi` plumbing, and the `--gemv-parity` gate.

Not yet done: the `IQ*` MoE shaders are still single-row; `forward_verify_small_batch` (single command buffer, per-row checkpoints, batched MoE) is not implemented, so `--spec` still verifies through the batched prefill path; `qwen4_vk_server --spec` is not wired, so its `mtp_accept_rate` reads `0.0`. Gate 5.1a passes only in the exact-row deterministic-MoE configuration recorded in 7.2, and spec is still slower than plain decode - the throughput rows above are the honest baseline for the next step.

---

### 7.6 RX 7600 Four-Stage Optimization Pass (Dense Profile, Single-CB Token, Multi-Row `forward_verify`, Batched Uploads)

Measured on native Windows 11 (`AMD Radeon RX 7600 8 GB`, `gfx1102`, `3600` expert slots = `4062.00 MiB`, `WDDM` guardrail `<= 6550 MiB`):

1. **Step 1 — `DenseProfiler` (`--coding-bench --decode 64 --no-cpu-compare --trace`) & `SPEC_MULTI_ROW` LDS audit:**
   - Audited all 7 `*_gemv.comp` shaders (`f32`, `bf16`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, `iq4_xs`): zero module-scope `shared` declarations exist in any of the 7 kernels, so `SPEC_MULTI_ROW=0` reserves zero extra LDS.
   - Warm `pos=270` (`compute_logits=1`, `total=16.94 ms`): `Q8_0=3.02 ms` (272 ops), `Q5_K=2.94 ms` (37 ops), `RouterSiLU=1.66 ms` (76 ops), `QSA=1.41 ms` (9 ops), `IQ4_XS=1.28 ms` (19 ops), `Q4_K=1.07 ms` (13 ops), `F32=0.67 ms` (77 ops), `HC=0.51 ms` (233 ops), `GDN=0.49 ms` (30 ops), `BF16=0.41 ms` (68 ops), `RMSNorm=0.28 ms` (81 ops), `Q6_K_trunk=0.25 ms` (9 ops), plus LM head (`compute_logits=0` `~15.39 ms` vs `compute_logits=1` `~17.00 ms`).

2. **Step 2 — Single-CB `forward_token` (`VK_EXT_external_memory_host` + on-device BDA resolution):**
   - Collapsed the 40 per-layer host syncs into one command buffer per token (`softmax_topk8.comp` resolving VRAM `slot_bda_table` on hit vs `VirtualAlloc`-backed `d_host_expert_bda_` on miss, writing `[40][8]` trace into `hc_chosen_experts_` for end-of-token LRU + async-publish SDMA promotion).
   - Warm 270-tok coding `--spec 0` (`--coding-bench --decode 64`): `sync_overhead` dropped from `5.10 ms/tok` to **`1.25 ms/tok`**, warm decode `38.92 -> 39.78 tok/s` (`90.41%` cache hit, peak `DEVICE_LOCAL = 6,349.12 MiB`).

3. **Step 3 — `B = 2..4` Speculative Verify (`forward_verify`, `SPEC_MULTI_ROW=1`):**
   - Added `forward_verify` fast path in `forward_prefill_rows` for `2 <= B <= 4` bypassing `dequant_dense_f16`, `dequant_iq_f16`, and `coop_gemm`: dense projections run via `cmd_gemv_multi`, `verify_moe_group.comp` deduplicates up to `8*B <= 32` expert selections into `VerifyMoeTable`, and all 6 `iq*_moe.comp` shaders (`mode=3/4`, `SPEC_MULTI_ROW=1`) evaluate each unique expert weight block once across active batch rows. Also fixed `d_mtp_cat_` allocation sizing (`2 * HC * N` floats instead of `2 * N`) which previously overflowed during `forward_mtp_token`.

4. **Step 4 — Batched `upload_to_device` (`begin_upload_batch` / `end_upload_batch`):**
   - Batched the 787 dense/LUT uploads (`1,857.61 MiB`) across the 64 MiB staging ring into ~30 ring flushes (grouping `vkCmdCopyBuffer` per destination slab) instead of per-tensor `submit_and_wait`: upload wall time dropped from `1,052.8 ms` to **`975.1–988.6 ms`** (warm/cold OS page cache variance noted; `--validation` `errors=0, warnings=0`).

#### Final Verification Summary (Post-Final-Edit Runs)

| Check / Benchmark | Before (M4 / M5.1) | After (Steps 1–4) | Notes / Telemetry |
| --- | --- | --- | --- |
| `--gemv-parity` | PASS (`max\|d\|=1.431e-06`) | **PASS (`max\|d\|=1.431e-06`)** | All 28 dense GEMV cases (`M=1..4`) |
| Top-10 `int8-g8` parity (`"The capital of France is"`) | `10/10` | **10/10** | `max\|dlogit\|=1.5552e-03`, `rms=2.5494e-04` (Ranks 1–10 match GPU Q8) |
| `--verify-parity` (`n=4` `forward_verify`, `n=8` `forward_prefill`) | `7/7` (`n=8`, `max\|dlogit\|=0.747`) | **`3/3` (`n=4`) + `7/7` (`n=8`)** | `n=4 max\|dlogit\|<=0.5000`; `n=8 <=0.9918` |
| `--coding-bench --decode 64` (`--spec 0`, warm) | `38.92 tok/s`, `sync=5.10 ms/tok` | **39.78 tok/s**, `sync=1.25 ms/tok` | Cold `36.62 tok/s`; hit `90.41%`; `DEVICE_LOCAL=6,349.12 MiB` |
| Coding warm (`--spec 2 --warmup --max-new 64`) | `10.66 tok/s` (`verify=4,396.1 ms`) | **22.75 tok/s** (`verify=1,423.6 ms`) | `40.0%` accept, `tok/step=1.83`, `DEVICE_LOCAL=6,441.38 MiB` |
| Coding warm (`--spec 3 --warmup --max-new 64`) | `8.60 tok/s` (`verify=5,038.8 ms`) | **23.42 tok/s** (`verify=1,334.6 ms`) | `41.7%` accept, `tok/step=2.29`, `DEVICE_LOCAL=6,441.38 MiB` |
| Prose decode (`--mtp-check`, `"The capital of France is"`, 64 tok) | - | **`49.18 tok/s` (`spec=2`) / `49.02 tok/s` (`spec=3`)** | Both `identical=YES` (`91.3%` / `87.0%` accept, `98.3%` / `99.3%` hit) |
| Coding `--mtp-check` (`spec=2` / `spec=3`, 64 tok) | `identical=NO` (Gate 5.1a) | **25.76 / 23.95 tok/s** (`identical=NO`) | Matches Gate 5.1a near-tie flip (`50.0%` / `44.4%` accept) |
| Cold-start `--spec 0 --max-new 1` & upload | `1,052.8 ms` upload | **`975.5 ms` upload**, `1,698.7 ms` prefill | `errors=0, warnings=0` under `--validation` (`--spec 0` & `--spec 2`) |

---

### 7.7 Speculative Replay Elimination, Rank-Ordered MoE Verify, `softmax_topk8` Wave32 & Fused HC Pass

Measured on native Windows 11 (`AMD Radeon RX 7600 8 GB`, `gfx1102`, live desktop WDDM budget `5.32–5.69 GiB` yielding `65–73` auto/requested expert slots/layer; `DEVICE_LOCAL <= 5,674.38 MiB`, within the `6,550 MiB` guardrail):

1. **Part 1 — Eliminate Post-Verify Sequential Replay (`replay`: `610.8 ms` -> `8.2 ms`, `replay_tok = 0`):**
   - Added bounded per-row verify snapshots `d_verify_row_snap_` (`189.35 MiB` inside existing Slab 8 slack; 3 rows × {GDN `S`, GDN `conv`, QSA `idx_tail`, PLE `hist`}) written inside `gdn_prefill.comp`, `qsa_index.comp`, and `ple_layer1.comp`, with QSA `K/V` written directly to `base_pos + row`.
   - On `0..B-1` acceptance, `restore_verify_row(r)` copies the row checkpoint and advances `pos_` directly without sequential replay; fixed `pf_last_rows_ = 0` reset at the end of `forward_token()` and `run_spec_pass` replay/chunk boundary `j0` clamping so `blk.40` seeds stay synchronized across rollbacks.
   - Coding acceptance jumped from `40.0%` (`--spec 2`) / `41.7%` (`--spec 3`) to **`66.1–70.4%`** (`--spec 2`) / **`53.3–62.1%`** (`--spec 3`), and coding `--mtp-check` reached **`PASS (token-for-token identical)`** across all 4 `(short, coding) x (spec=2, spec=3)` cases.

2. **Part 2 — Fix `forward_verify` Rank-Ordered MoE Accumulation & Measure Miss Offload:**
   - Added `k_used`, `tok_idx[32]`, and `tok_w[32]` to `VerifyMoeTable` (`1808 B`) + `s_moe_acc[4][32][4]` in all 6 `iq*_moe.comp` (`mode == 4u`) kernels so grouped verify reduces each token's 8 active experts in exact `top-1..8` rank order while reading each weight block once per batch.
   - `--verify-parity` (`n=4` `forward_verify`): `row=0 max|dlogit|=0.0000`, `row=1 0.0003`, `row=2 0.0008` (`3/3 MATCH`); `n=8` `forward_prefill`: `7/7 MATCH` (`max|dlogit|<=0.0210`). (Previously `n=4` had up to `0.5000`.)
   - Measured verify cold-miss offload (`100%` miss via `--cache-mib 1` `CpuMoePool` 12T AVX2 vs `94%` miss via `--validation --spec 2` GPU PCIe Host-BDA): CPU MoE took `1,270.6 ms` (`6.62 tok/s`, `verify=1,907.6 ms`) vs GPU Host-BDA `203.3 ms` (`28.56 tok/s`, `verify=400.0 ms`) — GPU Host-BDA is `~7.3x` faster on misses (keeps single-CB execution without 40 host syncs), so misses remain on GPU.

3. **Part 3 — `blk.40` MTP Audit & N-Gram Hybrid Evaluation (`--ngram` opt-in):**
   - With `pf_last_rows_` and replay seed fixes applied, pure `blk.40` MTP already achieved `66.1–70.4%` on `--spec 2` and `53.3–62.1%` on `--spec 3`.
   - Prototyped prompt+history suffix n-gram lookup (`match_ngram_suffix`): deterministic `min_n=3` override lowered `spec=3` coding acceptance (`63.6% -> 46.9%` / `21.28 tok/s`) and `p1<0.15, min_n=6` slightly dipped `spec=2` (`70.4% -> 66.7%`); kept opt-in behind `--ngram` in `qwen4_vk_ref` so pure `blk.40` MTP remains default.

4. **Part 4 — Wave32 Parallel `softmax_topk8.comp` & Fused `hc_down_silu` + `hc_up_mix`:**
   - Replaced the serial `tid == 0` `8 × 256` router loop in `shaders/softmax_topk8.comp` with Wave32 subgroup `subgroupMax` + `subgroupBallot` + `subgroupBroadcast` (8 experts/lane) and parallel `lane < k_used` cache/BDA resolution.
   - Added `shaders/hc_down_silu.comp` (Q8_0 `w_down` + `hc_mix_gate` `mode=0`) and `shaders/hc_up_mix.comp` (Q8_0 `w_up` + `hc_mix_gate` `mode=1`, removing the `d_hc_gate_raw_` roundtrip) for both `M = 1` and `M = 2..4` (`SPEC_MULTI_ROW`). Tested fusing `hc_write + rms_norm`, which regressed `int8-g8` parity (`1.5562e-03`) and GPU occupancy (`4` WGs), so `hc_write + rms_norm` was cleanly retained separately (`9.0599e-06` parity PASS).
   - Tuned WDDM allocation backoff in `src/vk_expert_cache.cpp` (`82% -> 91%`), raising live desktop auto-cache from `58` to **`71 slots/layer`** (`3,205.00 MiB`, `34.30 tok/s` auto-cache `--spec 2`).

#### Final Verification Summary (Post-Final-Edit Runs)

| Check / Benchmark | Before (§7.6) | After (§7.7) | Notes / Telemetry |
| --- | --- | --- | --- |
| `--verify-parity` (`n=4` `forward_verify`, `n=8` `forward_prefill`) | `3/3` (`n=4 <=0.5000`), `7/7` (`n=8`) | **`3/3` (`n=4 <=0.0008`), `7/7` (`n=8 <=0.0210`)** | `row=0 0.0000`, `row=1 0.0003`, `row=2 0.0008` |
| Top-10 `int8-g8` parity (`"The capital of France is"`) | `10/10` (`max\|dlogit\|=1.5552e-03`) | **`10/10` (`max\|dlogit\|=9.0599e-06`)** | `rms=2.0110e-06`, `" Paris"` diff `0.00e+00` (`PASS`) |
| `--mtp-check` `short` (`spec=2` / `spec=3`, `--cache-mib 3300`) | `49.18 / 49.02 tok/s` (`identical=YES`) | **`49.67 / 50.22 tok/s` (`identical=YES`)** | `91.3% / 87.0%` accept, `replay=3.1 / 3.1 ms`, `replay_tok=0` |
| `--mtp-check` `coding` (`spec=2` / `spec=3`, `--cache-mib 3300`) | `25.76 / 23.95 tok/s` (`identical=NO`) | **`30.54 / 27.90 tok/s` (`identical=YES`)** | `66.1% / 53.3%` accept, `replay=8.2 / 12.2 ms`, **`PASS`** |
| `--coding-bench --decode 64` (`--spec 0`, `--cache-mib 3300`) | `39.78 tok/s` (`90.41%` hit, `90` slots) | **`39.06 tok/s`** (`86.62%` hit, `73` slots) | Cold `38.61 tok/s`, `gpu_dense=14.33 ms/tok`, `sync=0.89 ms/tok` (`PASS`) |
| Coding warm (`--spec 2 --warmup --max-new 64`, `--cache-mib 3300`) | `22.75 tok/s` (`40.0%`, `verify=1,423.6`, `replay=610.8`) | **`35.59 tok/s` (`+56.4%`)** | `66.7%` accept, `tok/step=2.37`, `verify=1,151.0 ms`, `replay=8.2 ms`, `DEVICE_LOCAL=5,674.38 MiB` |
| Coding warm (`--spec 3 --warmup --max-new 64`, `--cache-mib 3300`) | `23.42 tok/s` (`41.7%`, `verify=1,334.6`, `replay=541.5`) | **`33.19 tok/s` (`+41.7%`)** | `62.1%` accept, `tok/step=2.91`, `verify=1,188.2 ms`, `replay=9.1 ms`, `DEVICE_LOCAL=5,674.38 MiB` |
| Coding warm auto-cache (`--spec 2 --warmup --max-new 64`) | - | **`34.30 tok/s`** (`71` slots/layer) | `66.1%` accept, `replay=8.7 ms`, `DEVICE_LOCAL=5,584.38 MiB` (WDDM budget `5.60 GiB`) |
| `--validation` (`--spec 2 --max-new 16 --cache-mib 3300`) | `errors=0, warnings=0` | **`errors=0, warnings=0`** | `DEVICE_LOCAL=5,674.38 MiB` |

---

### 7.8 Milestone 5.2: Single-CB Draft Loop, Pruned `draft_vocab_en`, `blk.40` Cache Floor, Confidence Gating & `qwen4_vk_server` MTP

Measured on native Windows 11 (`AMD Radeon RX 7600 8 GB`, `gfx1102`, auto WDDM cache budget yielding `67` trunk slots/layer + `20` `blk.40` slots when MTP is enabled at `5,437.38 MiB` peak `DEVICE_LOCAL`, and `79` trunk slots/layer = `3,160` slots at `5,590.62 MiB` peak `DEVICE_LOCAL` when `--spec 0` defers MTP allocations):

1. **Part 1 — Indirect Pruned Draft LM Head (`--draft-vocab`, `shaders/q6_k_gemv.comp`):**
   - Added `row_ids_bda` indirection to `shaders/q6_k_gemv.comp` (`SPEC_MULTI_ROW == 0u`), loading `draft_vocab_en.bin` (`40,525` `int32_t` IDs) into `DeviceLocal` via `VkQwen4Model::set_draft_vocab` for draft steps while keeping full `248,320`-row verification lossless in `forward_verify`.
   - On `spec=2` warm coding decode (`64` tok), draft LM-head + loop time dropped from `175.7 ms` (full vocab) to **`91.0 ms` (`1.42 ms/tok`)**, lifting warm coding decode from `41.54` to **`45.32 tok/s`** and `short` prose (`spec=3`) from `62.70` to **`70.23 tok/s`**.

2. **Part 2 — Single-Submission `K`-Step Draft Loop + GPU Argmax + `blk.40` Cache Floor:**
   - Added `shaders/emb_lookup_bf16.comp` (host-imported `VirtualAlloc` `token_embd.weight` via `VK_EXT_external_memory_host`, `0 MiB` VRAM), `shaders/q4_k_moe.comp` (Wave32 GPU MoE for `blk.40`), and `shaders/argmax_f32.comp` (Wave32 `(token_id, top1_softmax_prob)` reduction) so `draft_mtp_steps()` records all `K` (`1..3`) draft steps in a single command buffer without mid-draft CPU syncs, paired with `catchup_mtp_batch()` for single-submission MTP catchup.
   - Reserved a `20`-slot VRAM floor (`~33.75 MiB`) for `blk.40` (`mtp_layer_index_`) inside `VkExpertCache` and fixed an async SDMA promotion race (`promote_prefill_misses_async` now publishes through `slot_promoting` + `pending_pubs_`, matching `record_layers_batch_and_promote`, and `forward_token` / `forward_verify` / `plan_prefill_access` call `publish_completed_transfers()`).

3. **Part 3 — Confidence-Gated Speculation (`--spec-min-p`):**
   - Added `--spec-min-p` (defaults to `0.5` when `spec >= 3`, `0.0` otherwise) + `restore_mtp_snapshot()` when a truncated verify batch (`keep < orig_drafts`) accepts all `keep` drafts.
   - On `spec=3` warm coding (`draft_vocab_en.bin`), `--spec-min-p 0.5` raised acceptance from `55.6%` to **`75.9%`**, trimmed verified tokens from `96` to **`79`**, cut `verify` from `1,351.8 ms` to **`1,165.4 ms`**, and lifted decode from `39.37` to **`44.64 tok/s`**.

4. **Part 4 — `qwen4_vk_server.exe` MTP Wiring & Lazy Allocation:**
   - Enabled `--spec 3`, `--spec-min-p 0.5`, and auto-detected `draft_vocab_en.bin` by default in `src/server_main.cpp` (supporting greedy and stochastic residual-resampling verification, SSE streaming, `reasoning_budget_tokens` overrides, multi-request state reset, and `/metrics` `mtp_accept_rate`, `mtp_drafts`, `mtp_accepted`).
   - Deferred `blk.40` weights, `d_verify_row_snap_` (`189.35 MiB`), `d_snap_`, `d_mtp_*`, `host_embd_`, and the `blk.40` cache floor when `--spec 0`, freeing VRAM for **`3,160` expert slots** (`79` slots/layer) and **`40.38 tok/s`** warm `--spec 0` coding decode.

#### Milestone 5.2 Verification Summary (Post-Final-Edit Runs)

| Check / Benchmark | Before (§7.7) | After (§7.8) | Notes / Telemetry |
| --- | --- | --- | --- |
| `--gemv-parity --no-cpu-compare` | `PASS` | **`PASS`** | All `M=1..4` GEMV shapes `max\|d\| <= 1.431e-06` |
| `--verify-parity --no-cpu-compare` | `3/3 (n=4 <=0.0008)`, `7/7 (n=8 <=0.0210)` | **`3/3 (n=4 <=0.0008)`, `7/7 (n=8 <=0.0205)`** | `row=0 0.0000`, `row=1 0.0003`, `row=2 0.0008` |
| `--mtp-check --force-gpu-moe` (`min_p=0.0`, 36 tok) | - | **`PASS`** | `short` + `coding` `spec=2,3` all `identical=YES` |
| `--mtp-check` `short` (full vs `draft_vocab_en`, 64 tok) | `49.67 / 50.22 tok/s` | **`59.67 / 62.70`** (full) · **`64.55 / 70.23 tok/s`** (`en`) | `91.3% / 87.0%` accept, `tok/step=2.78 / 3.56`, `draft=106.4 / 115.4 ms` (`en`), `identical=YES` |
| `--mtp-check` `coding` (auto-cache `67` slots/layer, 64 tok) | `30.54 / 27.90 tok/s` (`--cache-mib 3300`) | `38.98 / 36.29` (full) · `39.29 / 39.22 tok/s` (`en`) | Auto-cache flips near-tie tok #22 between runs (`forward_prefill` GPU FP16 vs CPU FP32 miss split); `--force-gpu-moe` + `draft_vocab_en` matches 58/64 before verify FP tie |
| `--coding-bench --decode 64` (`--spec 0`, lazy MTP off) | `39.06 tok/s` (`73` slots, `86.62%` hit) | **`40.38 tok/s`** (`79` slots, `88.11%` hit) | Cold `36.82 tok/s`, `int8-g8` `max\|dlogit\|=9.0599e-06` (`PASS`), `DEVICE_LOCAL=5,590.62 MiB` |
| Coding `--decode 64` (`--spec 2`, full vocab, `min_p=0.0`) | `35.59 tok/s` (`66.7%`, `verify=1,151.0`) | **`41.54 tok/s`** warm (`34.26` cold) | `68.5%` accept, `tok/step=2.37`, `draft=175.7 ms`, `verify=1,240.6 ms`, `replay=8.1 ms`, `81.3%` hit |
| Coding `--decode 64` (`--spec 2`, `draft_vocab_en`, `min_p=0.0`) | - | **`45.32 tok/s`** warm (`36.48` cold) | `68.5%` accept, `tok/step=2.37`, **`draft=91.0 ms` (`1.42 ms/tok`)**, `verify=1,196.7 ms`, `DEVICE_LOCAL=5,437.38 MiB` |
| Coding `--decode 64` (`--spec 3`, `draft_vocab_en`, `min_p=0.0`) | `33.19 tok/s` (`62.1%`, `verify=1,188.2`) | **`39.37 tok/s`** warm (`33.40` cold) | `55.6%` accept, `tok/step=2.67`, `draft=124.2 ms`, `verify=1,351.8 ms`, `verify_tok=96` |
| Coding `--decode 64` (`--spec 3`, `draft_vocab_en`, `min_p=0.5`) | - | **`44.64 tok/s`** warm (`36.60` cold) | **`75.9%` accept**, `tok/step=2.56`, `draft=131.5 ms`, `verify=1,165.4 ms`, `verify_tok=79`, `DEVICE_LOCAL=5,437.38 MiB` |
| `qwen4_vk_server.exe` (`/metrics`, `--spec 3 --spec-min-p 0.5`) | - | **`mtp_accept_rate = 0.8767`** (`64/73`) | 3 requests (greedy C++, SSE stream, `temp=0.6` + budget); `device_local_mib=5437.38` |
| `--validation` (`--spec 3 --spec-min-p 0.5 --draft-vocab ... --max-new 16`) | `errors=0, warnings=0` | **`errors=0, warnings=0`** | `DEVICE_LOCAL=5,437.38 MiB` |

---

### 7.9 Windows 11 WDDM VRAM Debloat & Auto-Cache Uplift

Reversible registry/shell cleanup (`scripts/wddm_debloat.ps1`, backed up to `scripts/wddm_backup.reg`, revertible via `scripts/wddm_restore.ps1`) + safe idle GPU process cleanup on native Windows 11 (`AMD Radeon RX 7600 8 GB / gfx1102`):

- **Process Dedicated VRAM Reclaimed (`Get-Counter '\GPU Process Memory(*)\Dedicated Usage'`):** Total desktop Dedicated VRAM dropped from **`2,713.63 MiB`** (`msedge` `1,156.61 MiB`, `dwm` `713.84 MiB`, `chrome` `264.95 MiB`, `T3 Code (Beta)` `190.71 MiB`, `explorer` `108.46 MiB`, `msedgewebview2` `84.40 MiB`) down to **`1,120.03 MiB`** (`dwm` `623.92 MiB`, `T3 Code (Beta)` `182.96 MiB`, `msedgewebview2` `81.15 MiB`, `chrome-headless-shell` `44.50 MiB`, `explorer` `23.98 MiB`) — **`-1,593.60 MiB` (`-1.56 GiB`) reclaimed**. AMD Adrenalin processes (`AMDRSServ` `4.39 MiB` + `RadeonSoftware` `18.51 MiB` + `AMDRSSrcExt` `15.29 MiB` = `38.19 MiB`) were below the `80 MiB` threshold and left untouched.
- **Physical WDDM Thrashing Cliff Discovery:** While live `VK_EXT_memory_budget` under load rose from **`5.47–5.48 GiB`** to **`6.75–6.81 GiB`**, pushing `DEVICE_LOCAL` to `6,022.38 MiB` (`80` slots/layer, `3,643 MiB` cache) crossed Windows WDDM's physical eviction threshold (~`5.8 GiB`), slowing dense uploads (`987 -> 1,760 ms`) and dropping warm `--spec 2` coding (`draft_vocab_en`) to `31.76 tok/s`. Tuning `VkExpertCache` auto-cache to `kDefaultTargetCache = 3350 MiB` (`73` slots/layer, `DEVICE_LOCAL = 5,708.38 MiB`) captured `+240` trunk slots cleanly below the cliff (`988–990 ms` upload, `errors=0 warnings=0` under `--validation`).

| Metric | Pre-Debloat (`67` slots) | Post-Debloat (`67` slots, `3100 MiB` cap) | Post-Debloat (`73` slots, `3350 MiB` target) | Post-Debloat (`80` slots, WDDM cliff) |
| --- | --- | --- | --- | --- |
| Idle `qwen4_inspect --vk-probe` `DEVICE_LOCAL` budget / usage | `7.19 GiB` / `0 MiB` | `7.19 GiB` / `0 MiB` | — | — |
| Total desktop GPU Dedicated usage | `2,713.63 MiB` | **`1,120.03 MiB`** | `~1,120 MiB` | `~1,120 MiB` |
| Live `qwen4_vk_ref` `DEVICE_LOCAL` budget | `5.47–5.48 GiB` | **`6.75–6.78 GiB`** | **`6.80 GiB`** | `6.78–6.81 GiB` |
| Auto `VkExpertCache` slots/layer (total slots) | `67` (`2,700`) | `67` (`2,700`) | **`73` (`2,940`)** | `80` (`3,220`) |
| Peak `DEVICE_LOCAL` usage (`--spec 2`) | `5,437.38 MiB` | `5,437.38 MiB` | `5,708.38 MiB` | `6,022.38 MiB` (paging) |
| Warm `--spec 2` full-vocab coding (`cache_hit` / `gpu_moe` / `tok/s`) | `81.3%` / `627.5 ms` / `41.54` | `81.3%` / `627.7 ms` / **`42.48`** | **`82.3%` / `563.9 ms` / `42.61`** (`35.61` cold) | `81.1%` / `810.7 ms` / `22.82` |
| Warm `--spec 2` `draft_vocab_en` coding (`cache_hit` / `gpu_moe` / `tok/s`) | `81.3%` / `627.1 ms` / **`45.32`** | `81.3%` / `627.0 ms` / `45.11` | **`82.3%` / `602.4 ms`** / `43.75` (`37.06` cold; `62.5%` accept) | `81.1%` / `789.4 ms` / `31.76` |



