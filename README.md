# qwen4-vk

Pure C++20 / Vulkan 1.3 inference engine for Qwen4-35B-A3B MoE (`GSQ-RCO-IQ3_XXS` + `Q8_0` PLE) targeting 8 GB consumer GPUs (RX 7600 / RDNA 3) without ROCm.

![qwen4-vk benchmark dashboard on AMD Radeon RX 7600 8 GB](docs/assets/benchmarks-dashboard.svg)

## Headline Numbers (RX 7600 8 GB, Windows 11)

| Metric | Result | Configuration |
| --- | --- | --- |
| **Decode** | **70.23 tok/s** prose · **45.32 tok/s** coding (`40.38` `--spec 0`) | `spec=3`/`spec=2`, `draft_vocab_en`, warm ([BENCHMARKS.md §7.8](BENCHMARKS.md#78-milestone-52-single-cb-draft-loop-pruned-draft_vocab_en-blk40-cache-floor-confidence-gating--qwen4_vk_server-mtp)) |
| **Prefill** | **939.73 tok/s** (`32K`) · **880.11 tok/s** (`128K`) | `int4_c64`, `OFFLOAD=1` ([INT4_KV_REPORT.md](INT4_KV_REPORT.md#5-gate-3--offline-long-context-quality)) |
| **`int4_asym_c64` KV (`128K`)** | **-52.2% VRAM** (`1,680 -> 802.50 MiB`) · **-55.0% host RAM** (`1,600 -> 720 MiB`) | `spec=0`; `+16.3%` GPU-resident decode (`20.53 -> 23.87 tok/s`), NIAH `3/3` (`32K/64K/128K`) |
| **Parity (`qwen4_vk_ref`)** | **`max \|dlogit\| = 3.3379e-06`**, **10/10** Top-10 parity | vs CPU `int8-g8`, `--validation` `errors=0, warnings=0` |

- **Wave32 shaders:** Hand-tuned GLSL compute kernels enforcing `requiredSubgroupSize=32` with Buffer Device Address (BDA) push constants, zero descriptor sets on GEMV/MoE hot paths, `VK_KHR_cooperative_matrix` prefill, and fused `HC_WriteRN`/`HC_Down`/`HC_Up` + GPU `argmax_f32`.
- **`int4_asym_c64` paged KV cache:** Opt-in asymmetric 4-bit KV (`--kv-cache int4_c64`) alongside default `int8-g8`, with host-RAM offload (`QWEN4_KV_OFFLOAD=1`) and dual invalidation across MTP speculative rollbacks.
- **Decayed-LFU MoE expert cache:** Per-layer VRAM expert cache (`VkExpertCache`) backed by host-imported mmap pointers (`VK_EXT_external_memory_host`) with continuous decayed-LFU eviction, tail-warm prefill, and async SDMA promotion.
- **Zero-ROCm portability:** Built on standard Vulkan 1.3 + C++20 (`glslc`, CMake, Ninja) with no HIP/ROCm runtime dependency; runs natively on Windows 11 with a Ryzen 5 5600X (12T AVX2 fallback pool).

Docs: [ARCHITECTURE.md](ARCHITECTURE.md) · [BENCHMARKS.md](BENCHMARKS.md) · [INT4_KV_REPORT.md](INT4_KV_REPORT.md) · [TENSORS.md](TENSORS.md)

## Build

Requires MSVC (or Clang), CMake >= 3.24, Ninja, and the LunarG Vulkan SDK
(`glslc`, `vulkan-1.lib`).

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

## Targets

| Target | What it does |
| --- | --- |
| `qwen4_inspect` | Audits GGUF metadata, tensor shapes, quant types and memory footprint (`--write-tensors-md` regenerates `TENSORS.md`). |
| `qwen4_ref` | CPU reference: prompt logits, greedy/speculative generation (`--max-new`, `--spec`, `--draft-vocab`, `--mtp-check`). |
| `qwen4_vk_ref` | Vulkan engine: logit parity, decode/prefill benchmarks, coding bench and the MTP speculative gate (`--spec`, `--mtp-check`, `--validation`). |
| `qwen4_vk_bench` | Kernel microbenchmarks (GEMV bandwidth, IQ* MoE, dequantizers). |
| `qwen4_vk_server` | Minimal OpenAI-compatible HTTP server (`/v1/models`, `/v1/chat/completions`, `/metrics`, `/health`). |

## Model files

The engine loads two shards: the trunk/MTP GGUF and the PLE (n-gram) GGUF. Both are
passed with `--shards <trunk.gguf> <ngram.gguf>` (or `--model` / `--ple`). Routed
experts stay on the host mmap and are cached in VRAM by the per-layer LRU cache.

## Server

```powershell
build\qwen4_vk_server.exe --port 8080 --max-seq 32768
```

`POST /v1/chat/completions` accepts `temperature`, `top_k`, `top_p`, `max_tokens`,
`stop`, `stream` (SSE), `reasoning_effort` (`none`/`low`/`high`) and
`reasoning_budget_tokens` (default 2048; thinking is force-closed when the budget is
spent, so `content` is never starved). `GET /metrics` reports the expert cache hit
rate, MTP acceptance, last prefill/decode throughput and live `DEVICE_LOCAL` MiB.
