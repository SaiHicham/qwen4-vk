# `qwen4-vk` Architecture & 5-Milestone Roadmap

`qwen4-vk` is a clean-room, single-model C++20 + Vulkan Compute + Zen 3 AVX2 inference engine targeting **Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS` + `Q8_0` PLE)** on Windows 11 (`AMD Radeon RX 7600 8GB gfx1102` + `Ryzen 5 5600X` + `48 GB DDR4`).

---

## 1. Exact `Qwen4-35B-A3B` Architecture Layout (Verified from GGUF v3)

All dimensions and layer assignments are read directly from `qwen4exp.*` metadata and validated against the 912 tensors across Shard 0 (`14.471 GiB`) and Shard 1 (`20.266 GiB`):

### 1.1 Global Parameters
| Parameter | Metadata Key | Value |
| --- | --- | --- |
| Architecture | `general.architecture` | `qwen4exp` |
| Total Blocks / Trunk / MTP | `block_count` / `nextn_predict_layers` | `41` (`40` trunk `blk.0..39` + `1` MTP `blk.40`) |
| Hidden Size (`n_embd`) | `embedding_length` | `2048` |
| Hyper-Connection Streams (`hc`, `hc_lr`) | `hyper_connection.count` / `.low_rank` | `4` streams × `2048` = `8192` (`hc_dim`), bottleneck rank `256` |
| Vocabulary Size | `token_embd.weight` / `output.weight` | `248,320` (`tokenizer.ggml.pre = "qwen4"`, GPT-2 byte-level BPE, `ignore_merges=true`) |
| RMSNorm Epsilon | `attention.layer_norm_rms_epsilon` | `1e-6` |
| Partial IMRoPE | `rope.dimension_count` / `rope.freq_base` | `64` rotated dims (NEOX pairs `(i, i+32)`), `theta = 1e7`, sections `[11, 11, 10, 0]` |

### 1.2 Trunk Layer Schedule: 10 Stages × `[3 Gated DeltaNet + 1 QSA]`
Every stage `s = 0..9` contains 4 layers (`4s + 0..3`):
- **Layers `4s + 0, 4s + 1, 4s + 2` (`30` layers total, `recurrent_layers[l] = true`):**
  - **Gated DeltaNet (GDN) linear recurrence:**
    - `attn_qkv_gate.weight [2048, 12288]`: fused `[qkv (8192) | z_gate (4096)]`
    - `ssm_conv1d.weight [4, 8192]`: causal 1D conv over `8192` channels (`d_conv = 4`, state `[8192, 3]`) followed by `SiLU`
    - Split into `q` (`16 × 128`), `k` (`16 × 128`), `v` (`32 × 128`); L2-norm per head on `q, k`; `q *= 1/sqrt(128)`
    - `ssm_beta_alpha.weight [2048, 64]`: fused `[beta (32) | alpha (32)]` -> `beta = sigmoid(beta_raw)`, `decay = exp(softplus(alpha_raw + ssm_dt.bias) * ssm_a)`
    - Delta-rule state recurrence `S[32, 128, 128]` with **tiled Q/K-to-V head pairing** (`q_head = v_head % 16`, matching the `llama.cpp` GGUF converter head reordering; raw HF safetensors use grouped `v_head / 2`)
    - Gated per-head RMSNorm: `y = rms_norm(o, ssm_norm) * sigmoid(z)` -> `ssm_out.weight [4096, 2048]`
- **Layers `4s + 3` (`3, 7, 11, 15, 19, 23, 27, 31, 35, 39`, `10` layers total, `recurrent_layers[l] = false`):**
  - **Qwen Sparse Attention (QSA) + Block-Sparse Indexer:**
    - `attn_q.weight [2048, 8192]` -> `16` heads × `512` interleaved `[q_head (256) | q_gate (256)]`
    - `attn_k.weight [2048, 512]`, `attn_v.weight [2048, 512]` -> `2` KV heads × `256` (`8:1` GQA ratio)
    - Per-head RMSNorm (`attn_q_norm`, `attn_k_norm`) + 64-dim partial NEOX RoPE on `q` and `k`
    - Sparse Indexer: `indexer.q_proj [2048, 512]` (`4 × 128`, normed + RoPE) and `indexer.k_proj [2048, 128]`, pooling `4` raw keys per completed block (`idx_block = 4`), selecting top-`2048` cells (+ incomplete tail up to `2051`) via `sum_h relu(dot(k_pooled, q_idx[h]))`
    - Causal GQA softmax over selected cells -> `attn * sigmoid(q_gate)` -> `attn_output.weight [4096, 2048]`

### 1.3 4-Stream Rank-256 Gated Hyper-Connections (`hc_attn` & `hc_ffn`)
Every trunk block maintains a 4-stream residual stack `R ∈ R^(4 × 2048)`:
- **Read (`hc_read`):**
  1. Per-stream RMSNorm (`hc_*_norm.weight [8192]`) -> `xn[4 × 2048]`
  2. Low-rank bottleneck: `lo = SiLU((W_down @ xn) / 4.0)` (`W_down` = rows `0..255` of `hc_*_down_inject.weight [8192, 260]`)
  3. Stream mix gate: `mixed = (1/4) * sum_{c=0..3} (xn[c] * sigmoid(W_up @ lo)[c])`
  4. Stream write-back logits: `inject[0..3] = W_inject @ xn` (rows `256..259` of `hc_*_down_inject`)
- **Write (`hc_write`):** `R[c] += block_out * (2 * sigmoid(inject[c] / 4.0))`

### 1.4 Layer-1 (2nd Layer) PLE N-Gram Lookup & Dilated Conv1d
Applied **before** `blk.1.hc_attn`:
- Host 64-bit XOR hash over `[token, prev_1, prev_2]` (with forward EOS cut at `248044`) indexes `16` heads (`8` bigram + `8` trigram) into `per_layer_token_embd.weight [128, 160003584]` (`Q8_0`, `20.266 GiB` in shard 1), gathering `16 × 128 = 2048` floats.
- `blk.1.ple_key [2048, 8192] BF16` + `blk.1.ple_norm_key [8192]` -> per-stream dot product with `grouped_norm(R, ple_norm_query)` scaled by `1/sqrt(2048)` -> signed-sqrt sigmoid gate -> broadcasts `ple_value @ emb` across 4 streams (`gated[8192]`).
- `normalized = grouped_norm(gated, ple_norm_conv)` feeds a 4-tap dilated causal conv (`blk.1.ple_conv1d.weight [4, 8192] BF16`, `dil = 3`, history rows `0, 3, 6` + current `9` out of `9`-row state), followed by `SiLU`:
  `R = R + gated + silu(conv1d(normalized))`.

### 1.5 256-Expert Top-8 MoE + Gated Shared Expert (`blk.0..39`)
- Router: `ffn_gate_inp.weight [2048, 256] F32` -> softmax over all `256` -> top-`8` descending (ties by index) -> renormalize by `max(sum_top8, 2^-14)`.
- Routed experts: SwiGLU (`silu(gate) * up` then `down`) on `ffn_{gate,up,down}_exps.weight` (`n_ff = 512`, mixed `IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S`).
- Shared expert: `ffn_{gate,up,down}_shexp.weight` (`Q8_0`, `n_ff_shexp = 512`) gated by scalar `sigmoid(dot(ffn_gate_inp_shexp, mixed))` and added directly to routed output.

### 1.6 Output Head & `blk.40` MTP Head
- **Final LM Head:** `output_hc_{norm,down,up}` (no inject) collapses `R` -> `output.weight [2048, 248320] Q6_K`.
- **In-file MTP Head (`blk.40`):** `30` tensors (`Q4_K` / `BF16` / `F32`, `464.24 MiB`), combining `nextn.enorm`, `nextn.hnorm`, `nextn.eh_proj [4096, 2048]`, 1 QSA + MoE layer, and `nextn.hc_head_{norm,down,up}`.
  - **Seed fusion:** `R[c] = E * enorm(emb) + H * hnorm(R_trunk[c])` for each of the 4 hyper-connection streams (`eh_proj = [E | H]`, column split).
  - **Block:** one QSA + MoE layer with its own hyper-connections and its own paged INT8 KV / sparse indexer state.
  - **Head:** `nextn.hc_head_*` collapses the MTP `R` to a hidden vector, scored against the shared `output.weight` (optionally restricted to the English/code draft vocabulary).
  - **Positions:** the drafter runs on its own relative position origin, so only the last window of a long prompt has to be replayed through it (RoPE is shift-invariant and the window start is 4-aligned, keeping indexer blocks aligned).
  - **Speculative loop:** draft `K` tokens with `blk.40`, verify `K + 1` in one batched `forward_prefill_rows`, accept the matching prefix and emit the bonus token. Rejected windows roll back via a device snapshot of GDN `S`/conv, PLE conv history and indexer tails, then replay the accepted prefix.

---

## 2. RX 7600 8 GB VRAM Residency & Hybrid Offload Strategy

Live `VK_EXT_memory_budget` on the RX 7600 (`8,176 MiB` total, `7,365.50 MiB` budget, ReBAR `DEVICE_LOCAL | HOST_VISIBLE` active):
1. **Always VRAM-resident (`1,825.37 MiB`, M3 figure):** `output` + `output_hc`, 40× `hc_*`, 30× GDN, 10× QSA + indexer, layer-1 PLE weights, 40× router + shared experts. M5 adds the `blk.40` MTP block (`464.24 MiB`: its QSA + MoE + hyper-connections, `nextn.eh_proj`/`enorm`/`hnorm` and `hc_head_*`).
2. **Fixed VRAM state (`63.09 MiB`) + Scratch (`512.00 MiB`):** 30× GDN `S` + conv state and layer-1 PLE conv history; the MTP reuses a `KvPageTable` slot for its own paged KV and indexer state.
3. **VRAM QSA KV + Indexer (`~185 MiB` at 16K ctx, `~370 MiB` at 32K ctx, INT8 KV):** 11 QSA layers (10 trunk + the MTP block).
4. **Hot Routed Expert VRAM LRU Cache (`~4,595 MiB` at 32K ctx):** holds ~4,074 / 10,240 experts (`~39.8%`) directly in VRAM; cold experts stream/compute on Ryzen 5 5600X AVX2 overlapping with GPU shared-expert/GDN work.
5. **Zero-copy Host mmap / SSD Direct:** `token_embd.weight` (`970 MiB` RAM) and `per_layer_token_embd.weight` (`20.27 GiB` mmap / async `ReadFile` I/O).

---

## 3. Five-Milestone Roadmap

| Milestone | Scope | Gate / Deliverable |
| --- | --- | --- |
| **M1 (Current)** | Toolchain/Vulkan probe, standalone CMake/Ninja C++20 scaffold, zero-copy multi-shard GGUF v3 mmap loader, all 13 dequantizers, BPE tokenizer, scalar CPU forward pass | `qwen4_inspect` (`TENSORS.md`) + `qwen4_ref` matching `llama.cpp b12977` top-5 next tokens on `"The capital of France is"` (`BENCHMARKS.md`) |
| **M2** | Vulkan Compute foundation (`VK_KHR_cooperative_matrix` + explicit Wave32 `subgroupSizeControl`), SPIR-V / GLSL / shaderc pipeline, quantized GEMV/GEMM kernels for all 13 GGUF types, GPU dense trunk (HC + GDN + QSA + shared expert + LM head) | GPU trunk parity vs `qwen4_ref` (`max |Δlogit| < 1e-2`), microbench GB/s & Wave32 occupancy |
| **M3** | Hybrid MoE execution: ReBAR VRAM LRU expert cache (~4,074 hot experts @ 32K ctx) + Zen 3 AVX2 cold-expert threadpool (`dot_q8_k` / `IQ*` LUTs) overlapped via Vulkan timeline semaphores | End-to-end token decode & prompt prefill throughput benchmarks |
| **M4 (done)** | Long-context & speculation: INT8 paged KV cache, QSA sparse block indexer (`qsa_index` + top-2048 radix select), async PLE table reader, and cooperative-matrix prefill | 41.62 tok/s warm decode, 249.79 tok/s warm 3,883-tok prefill, 32K `int8-g8` KV, peak `DEVICE_LOCAL` 6,179.88 MiB |
| **M5 (current)** | Native `blk.40` NextN MTP speculative drafter (`--spec 2/3`, exact greedy equivalence, snapshot/rollback of GDN `S`/conv, PLE history and indexer tails), draft-vocab filtered head, OpenAI-compatible `qwen4_vk_server` (`/v1/models`, `/v1/chat/completions` with reasoning budget + SSE, `/metrics`) and EvalPlus gate | `--mtp-check` token-for-token identical to `--spec 0`; server smoke with reasoning off/budgeted; full HumanEval/HumanEval+ pass@1 |
