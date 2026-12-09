# qwen4-vk

Clean-room C++20 + Vulkan Compute inference engine for **Qwen4-35B-A3B**
(`GSQ-RCO-IQ3_XXS` trunk + `Q8_0` PLE n-gram table), tuned for
Windows 11 on an **AMD Radeon RX 7600 (gfx1102, Wave32, `VK_KHR_cooperative_matrix`)**
with a **Ryzen 5 5600X** CPU.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the verified layer layout and the
milestone roadmap, [TENSORS.md](TENSORS.md) for the complete tensor/quant audit
and [BENCHMARKS.md](BENCHMARKS.md) for every measured number on this machine.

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
