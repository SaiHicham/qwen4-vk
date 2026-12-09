#include "qwen4/gguf.hpp"
#include "qwen4/model.hpp"
#include "qwen4/quant.hpp"
#include "qwen4/tokenizer.hpp"
#include "qwen4/vk_ctx.hpp"
#include "qwen4/vk_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#ifndef QWEN4_DEFAULT_SHADER_DIR
#define QWEN4_DEFAULT_SHADER_DIR "shaders"
#endif

namespace {

using namespace qwen4;

std::string escape_printable(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c == '"') out += "\\\"";
        else if (c < 0x20 || c == 0x7F) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", c);
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

std::string fmt_mib(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MiB";
    return oss.str();
}

std::string fmt_gib(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB";
    return oss.str();
}

void print_budget(const char* label, const MemoryBudgetSnapshot& snap) {
    std::cout << label << ":\n";
    for (const auto& h : snap.heaps) {
        std::cout << "  heap[" << h.index << "] "
                  << ((h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? "DEVICE_LOCAL" : "HOST_RAM    ")
                  << " size=" << fmt_gib(h.size_bytes)
                  << " budget=" << fmt_gib(h.budget_bytes)
                  << " usage=" << fmt_mib(h.usage_bytes) << "\n";
    }
    std::cout << "  Allocator Pools: DeviceLocal slabs=" << snap.device_slab_count
              << " reserved=" << fmt_mib(snap.device_reserved_bytes)
              << " used=" << fmt_mib(snap.device_used_bytes)
              << " | ReBAR slabs=" << snap.rebar_slab_count
              << " reserved=" << fmt_mib(snap.rebar_reserved_bytes)
              << " used=" << fmt_mib(snap.rebar_used_bytes) << "\n";
}

const char* moe_mode_name(MoeExecMode m) {
    switch (m) {
        case MoeExecMode::HybridSplitCache: return "HybridSplitCache (VRAM LRU + 12T AVX2 Miss + Async SDMA)";
        case MoeExecMode::ForceGpuStream:   return "ForceGpuStream (All 8 Experts on GPU Wave32 IQ* Shaders)";
        case MoeExecMode::CpuAvx2Only:      return "CpuAvx2Only (All 8 Experts on 12T Zen3 AVX2+FMA3)";
    }
    return "Unknown";
}

void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --model <shard1>     Main GGUF shard path\n"
              << "  --ple <shard2>       N-gram PLE GGUF shard path\n"
              << "  --shards <s1> <s2>   Specify both shard paths\n"
              << "  --shader-dir <dir>   SPIR-V shader directory (default: " QWEN4_DEFAULT_SHADER_DIR ")\n"
              << "  --prompt <text>      Prompt to run (repeatable; defaults to \"The\" and \"The capital of France is\")\n"
              << "  --force-gpu-moe      Stream all 8 routed experts through GPU IQ* Wave32 shaders\n"
              << "  --cpu-moe-only       Force all 8 routed experts onto 12T Zen 3 AVX2 CPU pool\n"
              << "  --cache-mib <M>      VRAM expert cache budget override MiB (0=auto <=4350 MiB, 1=0 slots)\n"
              << "  --decode <N>         Generate N greedy decode tokens after prefill (default: 0)\n"
              << "  --coding-bench       Run parity + ~270-tok coding cold & warm passes + decode\n"
              << "  --prefill-parity     Verify batched coop-matrix prefill vs forward_token parity (<1e-2, 10/10)\n"
              << "  --prefill-bench      Run Gate 4c parity + 270-tok & 3883-tok coop-matrix prefill benchmarks\n"
              << "  --smoke-8k           Run synthetic 8192-token sparse QSA top-512 block & page-boundary test\n"
              << "  --dump-coding-fp32 <file>    Save Pass 2 post-prefill logits for parity check\n"
              << "  --compare-coding-fp32 <file> Compare Pass 2 post-prefill logits against saved FP32 ref\n"
              << "  --top-k <N>          Top-K candidates to verify (default: 10)\n"
              << "  --max-seq <M>        Max QSA KV cache sequence length (default: 32768)\n"
              << "  --validation         Enable VK_LAYER_KHRONOS_validation\n"
              << "  --trace              Print per-layer trace summary\n"
              << "  --no-cpu-compare     Skip CPU reference comparison\n";
}

struct PassMetrics {
    uint32_t prefill_tokens = 0;
    uint32_t decode_tokens = 0;
    double prefill_total_ms = 0.0;
    double decode_total_ms = 0.0;
    double gpu_dense_ms = 0.0;
    double gpu_moe_ms = 0.0;
    double cpu_moe_ms = 0.0;
    double host_emb_ms = 0.0;
    double sync_overhead_ms = 0.0;
    double decode_gpu_dense_ms = 0.0;
    double decode_gpu_moe_ms = 0.0;
    double decode_cpu_moe_ms = 0.0;
    double decode_host_emb_ms = 0.0;
    double decode_sync_ms = 0.0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t promos = 0;
    std::string generated_text;
};

PassMetrics run_vk_pass(
    VkQwen4Model& vk_model,
    const Tokenizer& tok,
    const std::vector<int32_t>& ids,
    uint32_t decode_tokens,
    bool compute_last_logits,
    std::vector<float>* last_prefill_logits,
    bool trace) {
    vk_model.reset_state();
    vk_model.reset_expert_cache_stats();

    PassMetrics pm;
    pm.prefill_tokens = static_cast<uint32_t>(ids.size());
    pm.decode_tokens = decode_tokens;

    std::vector<float> logits;
    for (size_t i = 0; i < ids.size(); ++i) {
        const bool is_last = (i + 1 == ids.size());
        const bool need_logits = is_last && (compute_last_logits || decode_tokens > 0);
        VkForwardTimings t{};
        vk_model.forward_token(ids[i], need_logits, need_logits ? &logits : nullptr, &t, trace);
        pm.prefill_total_ms += t.total_ms;
        pm.gpu_dense_ms     += t.gpu_dense_ms;
        pm.gpu_moe_ms       += t.gpu_moe_ms;
        pm.cpu_moe_ms       += t.cpu_moe_ms;
        pm.host_emb_ms      += t.host_embed_ple_ms;
        pm.sync_overhead_ms += t.sync_overhead_ms;
        pm.hits             += t.moe_hits;
        pm.misses           += t.moe_misses;
        pm.promos           += t.moe_promotions;
    }

    if (last_prefill_logits && compute_last_logits) {
        *last_prefill_logits = logits;
    }

    if (decode_tokens > 0 && !logits.empty()) {
        for (uint32_t d = 0; d < decode_tokens; ++d) {
            int32_t next_id = 0;
            float best_val = logits[0];
            for (size_t v = 1; v < logits.size(); ++v) {
                if (logits[v] > best_val) {
                    best_val = logits[v];
                    next_id = static_cast<int32_t>(v);
                }
            }
            pm.generated_text += tok.decode_token(next_id);

            const bool need_next = (d + 1 < decode_tokens);
            VkForwardTimings t{};
            vk_model.forward_token(next_id, need_next, need_next ? &logits : nullptr, &t, false);
            pm.decode_total_ms     += t.total_ms;
            pm.gpu_dense_ms        += t.gpu_dense_ms;
            pm.gpu_moe_ms          += t.gpu_moe_ms;
            pm.cpu_moe_ms          += t.cpu_moe_ms;
            pm.host_emb_ms         += t.host_embed_ple_ms;
            pm.sync_overhead_ms    += t.sync_overhead_ms;
            pm.decode_gpu_dense_ms += t.gpu_dense_ms;
            pm.decode_gpu_moe_ms   += t.gpu_moe_ms;
            pm.decode_cpu_moe_ms   += t.cpu_moe_ms;
            pm.decode_host_emb_ms  += t.host_embed_ple_ms;
            pm.decode_sync_ms      += t.sync_overhead_ms;
            pm.hits                += t.moe_hits;
            pm.misses              += t.moe_misses;
            pm.promos              += t.moe_promotions;
        }
    }

    return pm;
}

bool verify_prompt_parity(
    VkQwen4Model& vk_model,
    const Qwen4Model& cpu_model,
    const Tokenizer& tok,
    const std::string& prompt,
    int top_k,
    bool cpu_compare,
    bool trace) {
    const std::vector<int32_t> ids = tok.encode(prompt, true);

    std::cout << "\n--- Parity Prompt: \"" << escape_printable(prompt)
              << "\" (" << ids.size() << " tok) ---\n";
    std::cout << "Prompt tokens      : [";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << ids[i] << " (\"" << escape_printable(tok.decode_token(ids[i])) << "\")";
    }
    std::cout << "]\n";

    std::vector<float> gpu_logits;
    const PassMetrics pm = run_vk_pass(vk_model, tok, ids, 0, true, &gpu_logits, trace);
    const double inv_n = ids.empty() ? 1.0 : (1.0 / static_cast<double>(ids.size()));
    const double hit_pct = (pm.hits + pm.misses)
                               ? (100.0 * static_cast<double>(pm.hits) / static_cast<double>(pm.hits + pm.misses))
                               : 0.0;

    std::cout << std::fixed << std::setprecision(2)
              << "Timing (" << ids.size() << " tok)   : total=" << pm.prefill_total_ms << " ms ("
              << (pm.prefill_total_ms * inv_n) << " ms/tok, "
              << (pm.prefill_total_ms > 0.0 ? (1000.0 * ids.size() / pm.prefill_total_ms) : 0.0) << " tok/s)\n"
              << "  Per-Token Avg    : gpu_dense=" << (pm.gpu_dense_ms * inv_n) << " ms/tok"
              << " | gpu_moe=" << (pm.gpu_moe_ms * inv_n) << " ms/tok"
              << " | cpu_miss=" << (pm.cpu_moe_ms * inv_n) << " ms/tok"
              << " | host_emb_ple=" << (pm.host_emb_ms * inv_n) << " ms/tok"
              << " | sync_overhead=" << (pm.sync_overhead_ms * inv_n) << " ms/tok\n"
              << "  MoE Cache        : hits=" << pm.hits << "/" << (pm.hits + pm.misses)
              << " (" << hit_pct << "%), promos=" << pm.promos << "\n";

    const auto gpu_top = cpu_model.top_k_from_logits(gpu_logits, tok, top_k);

    if (!cpu_compare) {
        return true;
    }

    auto run_cpu_ref = [&](bool kv_int8_g8, std::vector<float>& out_logits, double& out_ms) {
        Qwen4State cpu_state;
        cpu_state.reset(cpu_model.config());
        cpu_state.kv_int8_g8 = kv_int8_g8;
        set_ggml_act_quant(false);
        const auto tc0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < ids.size(); ++i) {
            const bool is_last = (i + 1 == ids.size());
            cpu_model.forward_token(ids[i], cpu_state, is_last, is_last ? &out_logits : nullptr, trace);
        }
        const auto tc1 = std::chrono::steady_clock::now();
        out_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
    };

    std::vector<float> cpu_logits_q8;
    std::vector<float> cpu_logits_fp32;
    double cpu_q8_ms = 0.0;
    double cpu_fp32_ms = 0.0;
    run_cpu_ref(true, cpu_logits_q8, cpu_q8_ms);
    run_cpu_ref(false, cpu_logits_fp32, cpu_fp32_ms);

    const auto cpu_top_q8   = cpu_model.top_k_from_logits(cpu_logits_q8, tok, top_k);
    const auto cpu_top_fp32 = cpu_model.top_k_from_logits(cpu_logits_fp32, tok, top_k);

    auto diff_stats = [&](const std::vector<float>& ref) {
        double max_d = 0.0;
        uint32_t max_id = 0;
        double sq_sum = 0.0;
        for (size_t v = 0; v < gpu_logits.size(); ++v) {
            const double d = std::fabs(static_cast<double>(gpu_logits[v]) - static_cast<double>(ref[v]));
            if (d > max_d) { max_d = d; max_id = static_cast<uint32_t>(v); }
            sq_sum += d * d;
        }
        return std::tuple<double, uint32_t, double>(max_d, max_id, std::sqrt(sq_sum / static_cast<double>(gpu_logits.size())));
    };

    const auto [max_abs_q8, max_id_q8, rms_q8]       = diff_stats(cpu_logits_q8);
    const auto [max_abs_fp32, max_id_fp32, rms_fp32] = diff_stats(cpu_logits_fp32);

    int rank_matches_q8 = 0;
    int rank_matches_fp32 = 0;
    int set_matches_fp32 = 0;
    const size_t cmp_k = std::min({gpu_top.size(), cpu_top_q8.size(), cpu_top_fp32.size()});
    for (size_t k = 0; k < cmp_k; ++k) {
        if (gpu_top[k].id == cpu_top_q8[k].id) ++rank_matches_q8;
        if (gpu_top[k].id == cpu_top_fp32[k].id) ++rank_matches_fp32;
        for (size_t j = 0; j < cmp_k; ++j) {
            if (gpu_top[k].id == cpu_top_fp32[j].id) {
                ++set_matches_fp32;
                break;
            }
        }
    }

    const bool logit_q8_ok  = (max_abs_q8 < 1e-4);
    const bool rank_q8_ok   = (rank_matches_q8 == top_k);
    const bool top1_fp32_ok = !gpu_top.empty() && !cpu_top_fp32.empty() && (gpu_top[0].id == cpu_top_fp32[0].id);
    const bool set_fp32_ok  = (set_matches_fp32 == top_k);

    std::cout << std::scientific << std::setprecision(4)
              << "Logit Diff vs CPU (int8-g8): max |dlogit|=" << max_abs_q8
              << " (tok=" << max_id_q8 << "), rms=" << rms_q8
              << " (gate < 1.0000e-04 -> " << (logit_q8_ok ? "PASS" : "FAIL") << ")\n"
              << "Logit Diff vs CPU (FP32 KV): max |dlogit|=" << max_abs_fp32
              << " (tok=" << max_id_fp32 << "), rms=" << rms_fp32
              << ", #1 |dLogit|=" << std::fabs(static_cast<double>(gpu_top[0].logit) - static_cast<double>(cpu_top_fp32[0].logit))
              << " (quant floor metric)\n";
    std::cout << std::fixed << std::setprecision(1)
              << "Top-" << top_k << " Parity (int8-g8)    : " << rank_matches_q8 << "/" << top_k
              << " | Top-" << top_k << " Parity (FP32 KV): " << rank_matches_fp32 << "/" << top_k
              << " rank, " << set_matches_fp32 << "/" << top_k << " set"
              << " | CPU scalar ref=" << cpu_q8_ms << " ms (" << (cpu_q8_ms * inv_n) << " ms/tok)\n\n";

    std::cout << "  Rank | GPU ID  | Q8 ID   | FP32 ID | Token                |  GPU Logit  |  Q8 Logit   | FP32 Logit  |  |dLogit|Q8 | GPU Prob\n";
    std::cout << "  -----+---------+---------+---------+----------------------+-------------+-------------+-------------+-------------+---------\n";
    for (size_t k = 0; k < cmp_k; ++k) {
        const auto& g = gpu_top[k];
        const auto& q = cpu_top_q8[k];
        const auto& f = cpu_top_fp32[k];
        const double d = std::fabs(static_cast<double>(g.logit) - static_cast<double>(q.logit));
        std::cout << "  " << std::setw(4) << (k + 1)
                  << " | " << std::setw(7) << g.id
                  << " | " << std::setw(7) << q.id
                  << " | " << std::setw(7) << f.id
                  << " | " << std::left << std::setw(20) << ("\"" + escape_printable(g.token) + "\"")
                  << std::right << std::fixed << std::setprecision(6)
                  << " | " << std::setw(11) << g.logit
                  << " | " << std::setw(11) << q.logit
                  << " | " << std::setw(11) << f.logit
                  << " | " << std::scientific << std::setprecision(2) << std::setw(11) << d
                  << " | " << std::fixed << std::setprecision(6) << std::setw(8) << g.prob << "\n";
    }

    return logit_q8_ok && rank_q8_ok && top1_fp32_ok && set_fp32_ok;
}

std::string default_coding_prompt() {
    return
        "Implement a thread-safe, lock-free Vulkan 1.3 Buffer Device Address slab allocator in C++20 "
        "for an AMD RDNA3 GPU (gfx1102) running in Wave32 mode. Your implementation must:\n"
        "1. Manage multiple DeviceLocal VkBuffer slabs strictly <= 1.50 GiB each so every tensor "
        "fits cleanly beneath the hardware maxBufferSize of 2.00 GiB while returning lightweight "
        "GpuTensor handles containing VkDeviceAddress, byte size, ggml_type, and shape.\n"
        "2. Maintain a dedicated ReBAR pool (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT) for "
        "direct zero-copy CPU-to-GPU activation and router metadata writes without descriptor sets.\n"
        "3. Filter out AMD DEVICE_UNCACHED_BIT_AMD memory types to guarantee shader loads stay L1/L2 cached.\n"
        "4. Provide a chunked host-visible staging ring supporting asynchronous SDMA transfers over "
        "a dedicated transfer queue family synchronized via Vulkan 1.3 timeline semaphores and "
        "VK_SHARING_MODE_CONCURRENT buffer flags.\n"
        "5. Implement per-layer LFU-aging with a 2Q admission filter to prevent one-off outlier "
        "experts from evicting frequently accessed syntax and code generation experts.\n\n"
        "Write clean, production-grade C++20 code for the slab allocator class:\n```cpp\n";
}

std::vector<int32_t> build_exact_3883_coding_prompt(const Tokenizer& tok) {
    namespace fs = std::filesystem;
    fs::path repo_root = fs::current_path();
    if (!fs::exists(repo_root / "include" / "qwen4" / "vk_ctx.hpp")) {
        const fs::path alt = fs::path(QWEN4_DEFAULT_SHADER_DIR).parent_path().parent_path();
        if (fs::exists(alt / "include" / "qwen4" / "vk_ctx.hpp")) {
            repo_root = alt;
        }
    }

    const std::vector<const char*> rel_files = {
        "include/qwen4/vk_ctx.hpp",
        "include/qwen4/vk_alloc.hpp",
        "include/qwen4/vk_expert_cache.hpp",
        "src/vk_ctx.cpp",
        "src/vk_alloc.cpp",
        "src/vk_expert_cache.cpp",
        "include/qwen4/vk_model.hpp",
    };

    const std::string suffix =
        "\n```\n\nAnalyze the Vulkan 1.3 RDNA3 Wave32 C++20 code above and write a focused summary "
        "and next helper function in C++20:\n```cpp\n";
    const std::vector<int32_t> suffix_ids = tok.encode(suffix, false);
    constexpr size_t kTargetTokens = 3883u;
    const size_t body_target = kTargetTokens - suffix_ids.size();

    std::string combined = "Here is the C++20 Vulkan 1.3 implementation for review:\n```cpp\n";
    for (const char* rel : rel_files) {
        const fs::path p = repo_root / rel;
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) continue;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        combined += "// File: " + std::string(rel) + "\n" + ss.str() + "\n";
        if (tok.encode(combined, true).size() >= body_target + 64u) break;
    }

    std::vector<int32_t> body_ids = tok.encode(combined, true);
    if (body_ids.size() < body_target) {
        throw std::runtime_error("Failed to assemble >= 3883 tokens from qwen4-vk sources");
    }
    body_ids.resize(body_target);
    body_ids.insert(body_ids.end(), suffix_ids.begin(), suffix_ids.end());
    return body_ids;
}

bool verify_batched_prefill_parity(
    VkQwen4Model& vk_model,
    const Qwen4Model& cpu_model,
    const Tokenizer& tok,
    const std::string& label,
    const std::string& prompt,
    int top_k,
    bool trace) {
    const std::vector<int32_t> ids = tok.encode(prompt, true);
    std::cout << "\n--- Prefill Parity (" << label << ", " << ids.size() << " tok) ---\n";

    std::vector<float> dec_logits;
    const PassMetrics dec_pm = run_vk_pass(vk_model, tok, ids, 0, true, &dec_logits, false);

    vk_model.reset_state();
    vk_model.reset_expert_cache_stats();
    std::vector<float> pf_logits;
    VkPrefillTimings pft{};
    vk_model.forward_prefill(ids, true, &pf_logits, &pft, trace);

    if (pf_logits.size() != dec_logits.size()) {
        throw std::runtime_error("Prefill vs decode vocab logit length mismatch");
    }

    double max_d = 0.0;
    uint32_t max_id = 0;
    double sq_d = 0.0;
    for (size_t i = 0; i < pf_logits.size(); ++i) {
        const double d = std::fabs(static_cast<double>(pf_logits[i]) - static_cast<double>(dec_logits[i]));
        if (d > max_d) {
            max_d = d;
            max_id = static_cast<uint32_t>(i);
        }
        sq_d += d * d;
    }
    const double rms_d = std::sqrt(sq_d / static_cast<double>(pf_logits.size()));

    const auto pf_top  = cpu_model.top_k_from_logits(pf_logits, tok, top_k);
    const auto dec_top = cpu_model.top_k_from_logits(dec_logits, tok, top_k);
    int rank_matches = 0;
    int set_matches = 0;
    const size_t cmp_k = std::min(pf_top.size(), dec_top.size());
    for (size_t k = 0; k < cmp_k; ++k) {
        if (pf_top[k].id == dec_top[k].id) ++rank_matches;
        for (size_t j = 0; j < cmp_k; ++j) {
            if (pf_top[k].id == dec_top[j].id) {
                ++set_matches;
                break;
            }
        }
    }

    const bool top1_ok = !pf_top.empty() && !dec_top.empty() && (pf_top[0].id == dec_top[0].id);
    const bool is_short = (ids.size() < 32u);
    const bool gate_ok = is_short
                             ? ((rms_d < 1e-2) && (rank_matches == top_k))
                             : (top1_ok && (set_matches == top_k));
    const double pf_tok_s = (pft.total_ms > 0.0) ? (1000.0 * pft.tokens / pft.total_ms) : 0.0;
    const double dec_tok_s = (dec_pm.prefill_total_ms > 0.0) ? (1000.0 * ids.size() / dec_pm.prefill_total_ms) : 0.0;

    std::cout << std::fixed << std::setprecision(2)
              << "Prefill Timing     : " << pft.total_ms << " ms (" << (pft.total_ms / pft.tokens)
              << " ms/tok, " << pf_tok_s << " tok/s, chunks=" << pft.chunks
              << ") vs 1-tok dec-loop " << dec_pm.prefill_total_ms << " ms (" << dec_tok_s << " tok/s)\n"
              << "  Breakdown        : gpu_dense=" << pft.gpu_dense_ms << " ms | moe_wall=" << pft.moe_wall_ms
              << " ms (gpu_moe=" << pft.gpu_moe_ms << " ms, cpu_miss=" << pft.cpu_moe_ms
              << " ms) | host_emb=" << pft.host_embed_ple_ms << " ms | sync=" << pft.sync_overhead_ms << " ms\n"
              << "  MoE Dispatch     : hits=" << pft.moe_hits << " | misses=" << pft.moe_misses
              << " (gpu_stream_exp=" << pft.gpu_stream_experts
              << ", cpu_miss_exp=" << pft.cpu_miss_experts
              << ", promos=" << pft.moe_promotions << ")\n";
    std::cout << std::scientific << std::setprecision(4)
              << "Logit Diff vs Dec  : rms=" << rms_d << ", max |dlogit|=" << max_d
              << " (tok=" << max_id << "), #1 |dLogit|="
              << (top1_ok ? std::fabs(static_cast<double>(pf_top[0].logit) - static_cast<double>(dec_top[0].logit)) : -1.0)
              << (is_short ? " (FP16 short gate: rms < 1e-2 & 10/10 rank)" : " (FP16 long gate: Top-1 & 10/10 set)") << "\n"
              << "Top-" << top_k << " Parity       : " << rank_matches << "/" << top_k
              << " rank, " << set_matches << "/" << top_k << " set, Top-1="
              << (top1_ok ? "MATCH" : "MISMATCH") << " -> " << (gate_ok ? "PASS" : "FAIL") << "\n\n";

    std::cout << "  Rank | Prefill | Decode  | Token                | Prefill Logit | Decode Logit  |  |dLogit| | Prob\n";
    std::cout << "  -----+---------+---------+----------------------+---------------+---------------+-----------+---------\n";
    for (size_t k = 0; k < cmp_k; ++k) {
        const auto& p = pf_top[k];
        const auto& d = dec_top[k];
        const double dl = std::fabs(static_cast<double>(p.logit) - static_cast<double>(d.logit));
        std::cout << "  " << std::setw(4) << (k + 1)
                  << " | " << std::setw(7) << p.id
                  << " | " << std::setw(7) << d.id
                  << " | " << std::left << std::setw(20) << ("\"" + escape_printable(p.token) + "\"")
                  << std::right << std::fixed << std::setprecision(6)
                  << " | " << std::setw(13) << p.logit
                  << " | " << std::setw(13) << d.logit
                  << " | " << std::scientific << std::setprecision(2) << std::setw(9) << dl
                  << " | " << std::fixed << std::setprecision(6) << std::setw(8) << p.prob << "\n";
    }

    return gate_ok;
}

struct BatchedBenchPass {
    VkPrefillTimings prefill;
    uint32_t decode_tokens = 0;
    double decode_total_ms = 0.0;
    uint64_t decode_hits = 0;
    uint64_t decode_misses = 0;
    std::string generated_text;
};

BatchedBenchPass run_batched_bench_pass(
    VkQwen4Model& vk_model,
    const Tokenizer& tok,
    const std::vector<int32_t>& ids,
    uint32_t gen_n) {
    vk_model.reset_state();
    vk_model.reset_expert_cache_stats();

    BatchedBenchPass bp;
    bp.decode_tokens = gen_n;
    std::vector<float> logits;
    vk_model.forward_prefill(ids, gen_n > 0, gen_n > 0 ? &logits : nullptr, &bp.prefill, false);

    for (uint32_t d = 0; d < gen_n; ++d) {
        int32_t next_id = 0;
        float best_val = logits[0];
        for (size_t v = 1; v < logits.size(); ++v) {
            if (logits[v] > best_val) {
                best_val = logits[v];
                next_id = static_cast<int32_t>(v);
            }
        }
        bp.generated_text += tok.decode_token(next_id);

        const bool need_next = (d + 1 < gen_n);
        VkForwardTimings ft{};
        vk_model.forward_token(next_id, need_next, need_next ? &logits : nullptr, &ft, false);
        bp.decode_total_ms += ft.total_ms;
        bp.decode_hits += ft.moe_hits;
        bp.decode_misses += ft.moe_misses;
    }
    return bp;
}

void print_batched_bench_pass(const char* title, const BatchedBenchPass& bp, const ExpertCacheStats& ecs) {
    const double pf_tok_s = (bp.prefill.total_ms > 0.0) ? (1000.0 * bp.prefill.tokens / bp.prefill.total_ms) : 0.0;
    const double dec_tok_s = (bp.decode_total_ms > 0.0) ? (1000.0 * bp.decode_tokens / bp.decode_total_ms) : 0.0;
    const uint64_t pf_tot_lk = static_cast<uint64_t>(bp.prefill.moe_hits) + bp.prefill.moe_misses;
    const double pf_hit_pct = pf_tot_lk ? (100.0 * bp.prefill.moe_hits / static_cast<double>(pf_tot_lk)) : 0.0;
    const uint64_t dec_tot_lk = bp.decode_hits + bp.decode_misses;
    const double dec_hit_pct = dec_tot_lk ? (100.0 * bp.decode_hits / static_cast<double>(dec_tot_lk)) : 0.0;

    std::cout << std::fixed << std::setprecision(2)
              << "  " << title << ":\n"
              << "    Prefill (" << bp.prefill.tokens << " tok, " << bp.prefill.chunks << " chunks): "
              << bp.prefill.total_ms << " ms (" << (bp.prefill.total_ms / bp.prefill.tokens)
              << " ms/tok, " << pf_tok_s << " tok/s)\n"
              << "      Breakdown: gpu_dense=" << bp.prefill.gpu_dense_ms
              << " ms | moe_wall=" << bp.prefill.moe_wall_ms
              << " ms (gpu_moe=" << bp.prefill.gpu_moe_ms
              << " ms, cpu_miss=" << bp.prefill.cpu_moe_ms
              << " ms) | host_emb=" << bp.prefill.host_embed_ple_ms
              << " ms | sync=" << bp.prefill.sync_overhead_ms << " ms\n"
              << "      MoE Cache: pf_hits=" << bp.prefill.moe_hits << "/" << pf_tot_lk
              << " (" << pf_hit_pct << "%), stream_exp=" << bp.prefill.gpu_stream_experts
              << ", cpu_exp=" << bp.prefill.cpu_miss_experts
              << ", promos=" << bp.prefill.moe_promotions
              << ", evictions=" << ecs.evictions
              << ", resident=" << ecs.resident_slots << "/" << ecs.total_slots << "\n"
              << "    Decode  (" << bp.decode_tokens << " tok): "
              << bp.decode_total_ms << " ms (" << (bp.decode_total_ms / bp.decode_tokens)
              << " ms/tok, " << dec_tok_s << " tok/s, dec_hits=" << dec_hit_pct << "%)\n"
              << "    Greedy Sample: \"" << escape_printable(bp.generated_text) << "\"\n";
}

struct SpecMetrics {
    std::vector<int32_t> tokens;
    uint64_t drafts = 0;
    uint64_t accepted = 0;
    uint64_t steps = 0;
    uint64_t verify_tokens = 0;
    uint64_t replay_tokens = 0;
    double total_ms = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double replay_ms = 0.0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    double prefill_ms = 0.0;
    double verify_cpu_moe_ms = 0.0;
    double verify_gpu_moe_ms = 0.0;
    double verify_gpu_dense_ms = 0.0;
    double draft_head_ms = 0.0;
};

int32_t argmax_restricted(const std::vector<float>& logits, const std::vector<int32_t>* vocab) {
    int32_t best = -1;
    float bv = -std::numeric_limits<float>::infinity();
    if (vocab == nullptr) {
        for (size_t i = 0; i < logits.size(); ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = static_cast<int32_t>(i); }
        }
        return best;
    }
    for (int32_t id : *vocab) {
        if (id < 0 || static_cast<size_t>(id) >= logits.size()) continue;
        if (logits[id] > bv) { bv = logits[id]; best = id; }
    }
    return best;
}

SpecMetrics run_spec_pass(VkQwen4Model& vk_model, const Tokenizer& tok,
                          const std::vector<int32_t>& ids, int spec, uint32_t max_new,
                          const std::vector<int32_t>* draft_vocab, uint32_t window,
                          bool exact_rows = false) {
    using clk = std::chrono::steady_clock;
    vk_model.reset_state();
    vk_model.reset_expert_cache_stats();

    SpecMetrics sm;
    const uint32_t chunk = VkQwen4Model::kPrefillChunk;
    const auto t0 = clk::now();

    std::vector<float> logits;
    VkPrefillTimings pft{};
    vk_model.forward_prefill(ids, true, &logits, &pft);
    sm.prefill_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    const uint32_t p = static_cast<uint32_t>(ids.size());

    const bool spec_on = (spec > 0) && vk_model.mtp_available();
    if (spec_on) {
        // Bring the MTP up to the end of the prompt over the last `window` positions.
        // All needed R rows live in the last prefill chunk.
        const uint32_t chunk_start = ((p - 1) / chunk) * chunk;
        uint32_t j0 = (p > window) ? (p - window) : 1;
        j0 = std::max(1u, (j0 / 4) * 4);
        if (j0 <= chunk_start) j0 = std::min(p - 1, chunk_start + 4);
        for (uint32_t j = j0; j < p; ++j) {
            vk_model.forward_mtp_token(ids[j], vk_model.prefill_row_addr(j - 1 - chunk_start), false, nullptr);
        }
    }

    int32_t x = argmax_restricted(logits, nullptr);
    while (sm.tokens.size() < max_new) {
        sm.tokens.push_back(x);
        if (sm.tokens.size() >= max_new) break;

        if (!spec_on) {
            VkForwardTimings t{};
            vk_model.forward_token(x, true, &logits, &t);
            sm.total_ms += t.total_ms;
            sm.hits += t.moe_hits;
            sm.misses += t.moe_misses;
            x = argmax_restricted(logits, nullptr);
            continue;
        }

        const uint32_t pos = vk_model.pos();
        const uint32_t seed_row = vk_model.prefill_last_rows() - 1;
        VkDeviceAddress seed = vk_model.prefill_row_addr(seed_row);
        if (exact_rows) {
            vk_model.copy_current_R_to_seed();
            seed = vk_model.mtp_seed_addr();
        } else {
            vk_model.copy_prefill_row_to_seed(seed_row);
        }
        vk_model.snapshot_state();

        std::vector<int32_t> drafts;
        int32_t cur = x;
        for (int k = 0; k < spec; ++k) {
            VkForwardTimings t{};
            std::vector<float> mtp_logits;
            vk_model.forward_mtp_token(cur, seed, true, &mtp_logits, &t);
            sm.draft_ms += t.total_ms;
            ++sm.drafts;
            const int32_t d = argmax_restricted(mtp_logits, draft_vocab);
            drafts.push_back(d);
            if (exact_rows) {
                vk_model.copy_current_R_to_seed();
                seed = vk_model.mtp_seed_addr();
            } else {
                seed = vk_model.scratch_R_addr();
            }
            cur = d;
        }

        std::vector<int32_t> verify;
        verify.push_back(x);
        for (int32_t d : drafts) verify.push_back(d);

        std::vector<std::vector<float>> row_logits;
        std::vector<float> last_logits;
        VkPrefillTimings vt{};
        const auto tv0 = clk::now();
        if (exact_rows) {
            row_logits.resize(verify.size());
            for (size_t k = 0; k < verify.size(); ++k) {
                VkForwardTimings t{};
                vk_model.forward_token(verify[k], true, &row_logits[k], &t);
                sm.verify_gpu_dense_ms += t.total_ms;
            }
            last_logits = row_logits.back();
        } else {
            vk_model.forward_prefill_rows(verify, &row_logits, &last_logits, &vt);
            sm.verify_cpu_moe_ms += vt.cpu_moe_ms;
            sm.verify_gpu_moe_ms += vt.gpu_moe_ms;
            sm.verify_gpu_dense_ms += vt.gpu_dense_ms;
        }
        sm.verify_ms += std::chrono::duration<double, std::milli>(clk::now() - tv0).count();
        sm.verify_tokens += verify.size();

        int r = 0;
        for (int k = 0; k < spec; ++k) {
            if (drafts[k] == argmax_restricted(row_logits[k], nullptr)) ++r;
            else break;
        }
        sm.accepted += r;
        ++sm.steps;

        bool done = false;
        for (int k = 0; k < r; ++k) {
            sm.tokens.push_back(drafts[k]);
            if (sm.tokens.size() >= max_new) { done = true; break; }
        }
        if (done) break;
        const int32_t bonus = argmax_restricted(row_logits[r], nullptr);

        if (r == spec) {
            logits = row_logits.back();
            // the MTP is one position behind: catch it up on the last verified token
            const VkDeviceAddress cu_seed = exact_rows
                ? vk_model.mtp_seed_addr()
                : vk_model.prefill_row_addr(verify.size() - 2);
            vk_model.forward_mtp_token(verify.back(), cu_seed, false, nullptr);
            if (exact_rows) vk_model.copy_current_R_to_seed();
        } else {
            vk_model.restore_state();
            std::vector<int32_t> replay(verify.begin(), verify.begin() + r + 1);
            std::vector<std::vector<float>> rr;
            std::vector<float> rl;
            VkPrefillTimings rt{};
            const auto tr0 = clk::now();
            if (exact_rows) {
                for (size_t k = 0; k < replay.size(); ++k) {
                    vk_model.forward_token(replay[k], k + 1 == replay.size(), &rl, nullptr);
                }
            } else {
                vk_model.forward_prefill_rows(replay, &rr, &rl, &rt);
            }
            sm.replay_ms += std::chrono::duration<double, std::milli>(clk::now() - tr0).count();
            sm.replay_tokens += replay.size();
            logits = rl;
            VkDeviceAddress rs = vk_model.mtp_seed_addr();
            for (size_t k = 0; k < replay.size(); ++k) {
                vk_model.forward_mtp_token(replay[k], rs, false, nullptr);
                if (exact_rows) {
                    vk_model.copy_current_R_to_seed();
                    rs = vk_model.mtp_seed_addr();
                } else {
                    rs = vk_model.scratch_R_addr();
                }
            }
        }
        x = bonus;
    }
    const auto t1 = clk::now();
    sm.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const auto ecs = vk_model.expert_cache_stats();
    sm.hits = ecs.hits;
    sm.misses = ecs.misses;
    return sm;
}

bool verify_batch_parity(VkQwen4Model& vk_model, const std::vector<int32_t>& ids, int n) {
    vk_model.reset_state();
    std::vector<float> logits;
    vk_model.forward_prefill(ids, true, &logits, nullptr);

    std::vector<int32_t> toks;
    std::vector<std::vector<float>> seq_logits;  // seq_logits[i] predicts toks[i]
    for (int i = 0; i < n; ++i) {
        const int32_t t = argmax_restricted(logits, nullptr);
        toks.push_back(t);
        seq_logits.push_back(logits);
        vk_model.forward_token(t, true, &logits);
    }

    vk_model.reset_state();
    std::vector<float> l2;
    vk_model.forward_prefill(ids, true, &l2, nullptr);
    std::vector<std::vector<float>> batch_logits;  // batch_logits[i] = after toks[i]
    std::vector<float> last;
    vk_model.forward_prefill_rows(toks, &batch_logits, &last);

    int mismatches = 0;
    for (int i = 0; i + 1 < n; ++i) {
        const auto& b = batch_logits[static_cast<size_t>(i)];
        const auto& q = seq_logits[static_cast<size_t>(i + 1)];
        const int32_t ab = argmax_restricted(b, nullptr);
        const int32_t aq = argmax_restricted(q, nullptr);
        float maxdiff = 0.0f;
        for (size_t j = 0; j < b.size(); ++j) maxdiff = std::max(maxdiff, std::fabs(b[j] - q[j]));
        // margin of the sequential winner
        float second = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < q.size(); ++j) {
            if (static_cast<int32_t>(j) != aq) second = std::max(second, q[j]);
        }
        const bool same = (ab == aq);
        if (!same) ++mismatches;
        std::printf("[verify-parity] row=%d batched=%d sequential=%d %s margin=%.4f max|dlogit|=%.4f\n",
                    i, ab, aq, same ? "MATCH" : "DIFF", q[aq] - second, maxdiff);
    }
    std::printf("[verify-parity] %d/%d rows match\n", n - 1 - mismatches, n - 1);
    return mismatches == 0;
}

std::vector<int32_t> load_draft_vocab_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open draft vocab: " + path);
    f.seekg(0, std::ios::end);
    const std::streamoff bytes = f.tellg();
    f.seekg(0);
    std::vector<int32_t> ids(static_cast<size_t>(bytes) / sizeof(int32_t));
    f.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(ids.size() * sizeof(int32_t)));
    return ids;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::vector<std::string> shards;
        std::string model_path =
            "C:\\Users\\Khalid\\Documents\\Projects\\MOELocally\\models\\Qwen4-35B-A3B-GSQ-RCO-GGUF\\"
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
        std::string ple_path =
            "C:\\Users\\Khalid\\Documents\\Projects\\MOELocally\\models\\ngram-qwen4\\ngram\\"
            "Qwen4-35B-A3B-ngram-Q8_0.gguf";
        std::string shader_dir = QWEN4_DEFAULT_SHADER_DIR;
        std::vector<std::string> prompts;
        int top_k = 10;
        uint32_t max_seq = 32768;
        uint32_t decode_tokens = 0;
        uint64_t cache_mib = 0;
        MoeExecMode moe_mode = MoeExecMode::HybridSplitCache;
        bool coding_bench = false;
        bool prefill_parity = false;
        bool prefill_bench = false;
        bool smoke_8k = false;
        std::string dump_coding_fp32_path;
        std::string compare_coding_fp32_path;
        bool validation = false;
        bool trace = false;
        bool cpu_compare = true;
        bool spec_mode = false;
        int spec = 0;
        uint32_t max_new = 64;
        uint32_t mtp_window = 128;
        std::string draft_vocab_path;
        bool mtp_check = false;
        bool warmup = false;
        bool verify_parity = false;
        bool exact_rows = false;
        bool gemv_parity = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--model" && i + 1 < argc) {
                model_path = argv[++i];
            } else if (arg == "--ple" && i + 1 < argc) {
                ple_path = argv[++i];
            } else if (arg == "--shards") {
                shards.clear();
                while (i + 1 < argc && argv[i + 1][0] != '-') {
                    shards.emplace_back(argv[++i]);
                }
            } else if (arg == "--shader-dir" && i + 1 < argc) {
                shader_dir = argv[++i];
            } else if (arg == "--prompt" && i + 1 < argc) {
                prompts.emplace_back(argv[++i]);
            } else if (arg == "--force-gpu-moe") {
                moe_mode = MoeExecMode::ForceGpuStream;
            } else if (arg == "--cpu-moe-only") {
                moe_mode = MoeExecMode::CpuAvx2Only;
            } else if (arg == "--cache-mib" && i + 1 < argc) {
                cache_mib = std::stoull(argv[++i]);
            } else if (arg == "--decode" && i + 1 < argc) {
                decode_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--coding-bench") {
                coding_bench = true;
            } else if (arg == "--prefill-parity") {
                prefill_parity = true;
            } else if (arg == "--prefill-bench") {
                prefill_bench = true;
            } else if (arg == "--smoke-8k") {
                smoke_8k = true;
            } else if (arg == "--dump-coding-fp32" && i + 1 < argc) {
                dump_coding_fp32_path = argv[++i];
            } else if (arg == "--compare-coding-fp32" && i + 1 < argc) {
                compare_coding_fp32_path = argv[++i];
            } else if (arg == "--top-k" && i + 1 < argc) {
                top_k = std::stoi(argv[++i]);
            } else if (arg == "--max-seq" && i + 1 < argc) {
                max_seq = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--validation") {
                validation = true;
            } else if (arg == "--trace") {
                trace = true;
            } else if (arg == "--no-cpu-compare") {
                cpu_compare = false;
            } else if (arg == "--spec" && i + 1 < argc) {
                spec = std::stoi(argv[++i]);
                spec_mode = true;
            } else if (arg == "--max-new" && i + 1 < argc) {
                max_new = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--mtp-window" && i + 1 < argc) {
                mtp_window = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--draft-vocab" && i + 1 < argc) {
                draft_vocab_path = argv[++i];
            } else if (arg == "--mtp-check") {
                mtp_check = true;
            } else if (arg == "--warmup") {
                warmup = true;
            } else if (arg == "--verify-parity") {
                verify_parity = true;
            } else if (arg == "--exact-rows") {
                exact_rows = true;
            } else if (arg == "--gemv-parity") {
                gemv_parity = true;
            } else if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else {
                std::cerr << "Unknown argument: " << arg << "\n";
                print_usage(argv[0]);
                return 2;
            }
        }

        if (shards.empty()) {
            shards.push_back(model_path);
            shards.push_back(ple_path);
        }
        if (moe_mode == MoeExecMode::ForceGpuStream || moe_mode == MoeExecMode::CpuAvx2Only) {
            if (cache_mib == 0) cache_mib = 1; // save init time/VRAM when benchmarking streaming or pure CPU modes
        }

        using clk = std::chrono::steady_clock;
        const auto t_open0 = clk::now();
        GgufArchive arch = GgufArchive::open(shards);
        Tokenizer tok = Tokenizer::from_gguf(arch);
        Qwen4Model cpu_model = Qwen4Model::load(arch);
        const auto t_open1 = clk::now();
        const double gguf_open_ms = std::chrono::duration<double, std::milli>(t_open1 - t_open0).count();

        VkContextConfig vcfg;
        vcfg.enable_validation = validation;
        vcfg.prefer_dedicated_compute = true;
        VkContext ctx(vcfg);

        VkQwen4Model vk_model = VkQwen4Model::load(ctx, arch, shader_dir, max_seq, cache_mib);
        vk_model.set_moe_exec_mode(moe_mode);

        const auto cs = vk_model.expert_cache_stats();
        const auto snap = vk_model.memory_budget();

        std::cout << "=== qwen4-vk Milestone 3: Split GPU+AVX2 MoE & VRAM Cache Engine ===\n";
        std::cout << "Model              : " << arch.get_str("general.name").value_or("Qwen4")
                  << " (" << vk_model.config().n_trunk_layers << " trunk layers, "
                  << vk_model.config().n_expert << " experts top-" << vk_model.config().n_expert_used << ")\n";
        std::cout << "Device             : " << ctx.device_name() << " (" << ctx.driver_info() << ")\n";
        std::cout << "Queues             : compute=family " << ctx.compute_queue_family()
                  << " (Wave32) | transfer=family " << ctx.transfer_queue_family()
                  << (ctx.has_dedicated_transfer_queue() ? " (Dedicated SDMA)" : " (Shared)") << "\n";
        std::cout << "CoopMatrix 16x16   : " << (ctx.has_cooperative_matrix() ? "YES (F16*F16->F32)" : "NO") << "\n";
        std::cout << "CPU Worker Pool    : " << vk_model.cpu_worker_threads() << " threads (AVX2 + FMA3)\n";
        std::cout << "MoE Exec Mode      : " << moe_mode_name(moe_mode) << "\n";
        std::cout << "Validation Layer   : " << (ctx.validation_enabled() ? "ON" : "OFF") << "\n";
        std::cout << "GGUF Mmap + Init   : " << std::fixed << std::setprecision(1) << gguf_open_ms << " ms\n";
        std::cout << "VRAM Dense+LUTs    : " << vk_model.dense_tensor_count() << " tensors, "
                  << fmt_mib(vk_model.dense_weight_bytes()) << " uploaded in "
                  << std::setprecision(1) << vk_model.weight_upload_ms() << " ms\n";
        std::cout << "VRAM States        : " << fmt_mib(vk_model.state_bytes()) << " (max_seq=" << max_seq << ")\n";
        std::cout << "VRAM Expert Cache  : " << fmt_mib(cs.cache_bytes_reserved)
                  << " (" << cs.slots_per_layer << " slots/layer x 40 = " << cs.total_slots
                  << " slots of 10240, " << std::setprecision(1)
                  << (100.0 * cs.total_slots / 10240.0) << "%)\n";
        print_budget("VRAM Budget (WDDM Guardrail < 6.60 GiB)", snap);

        if (gemv_parity) {
            const bool ok = vk_model.verify_multrow_gemv(true);
            std::printf("[gemv-parity] %s\n", ok ? "PASS" : "FAIL");
            if (validation) {
                std::printf("[validation] errors=%llu warnings=%llu\n",
                            (unsigned long long) ctx.validation_errors(),
                            (unsigned long long) ctx.validation_warnings());
            }
            return ok ? 0 : 1;
        }

        if (verify_parity) {
            const auto ids = tok.encode(default_coding_prompt(), true);
            const bool ok = verify_batch_parity(vk_model, ids, 8);
            return ok ? 0 : 1;
        }

        if (spec_mode || mtp_check) {
            if (!vk_model.mtp_available()) {
                std::cerr << "MTP head not available in this GGUF\n";
                return 1;
            }
            std::vector<int32_t> vocab;
            if (!draft_vocab_path.empty()) vocab = load_draft_vocab_file(draft_vocab_path);
            const std::vector<int32_t>* vocab_p = vocab.empty() ? nullptr : &vocab;

            auto dev_local_mib = [&]() {
                const auto s = vk_model.memory_budget();
                uint64_t dev = 0;
                for (const auto& hh : s.heaps) {
                    if ((hh.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) dev += hh.usage_bytes;
                }
                return static_cast<double>(dev) / (1024.0 * 1024.0);
            };

            auto run_one = [&](const std::string& pr, int sp) {
                const auto ids = tok.encode(pr, true);
                return run_spec_pass(vk_model, tok, ids, sp, max_new, vocab_p, mtp_window, exact_rows);
            };
            auto report = [&](int sp, const SpecMetrics& r) {
                const double acc = r.drafts ? 100.0 * static_cast<double>(r.accepted) / static_cast<double>(r.drafts) : 0.0;
                const double dec_ms = std::max(0.0, r.total_ms - r.prefill_ms);
                const double tps = dec_ms > 0 ? 1000.0 * static_cast<double>(r.tokens.size()) / dec_ms : 0.0;
                const double hit = (r.hits + r.misses) ? 100.0 * static_cast<double>(r.hits) / static_cast<double>(r.hits + r.misses) : 0.0;
                std::printf("[spec=%d] tokens=%zu drafts=%llu accepted=%llu (%.1f%%) tok/step=%.2f "
                            "decode_tok_s=%.2f prefill=%.1f ms decode=%.1f ms "
                            "(draft=%.1f verify=%.1f replay=%.1f) verify_tok=%llu replay_tok=%llu "
                            "cache_hit=%.1f%% DEVICE_LOCAL=%.2f MiB\n",
                            sp, r.tokens.size(),
                            static_cast<unsigned long long>(r.drafts),
                            static_cast<unsigned long long>(r.accepted), acc,
                            r.steps ? static_cast<double>(r.tokens.size()) / static_cast<double>(r.steps) : 0.0,
                            tps, r.prefill_ms, dec_ms, r.draft_ms, r.verify_ms, r.replay_ms,
                            static_cast<unsigned long long>(r.verify_tokens),
                            static_cast<unsigned long long>(r.replay_tokens),
                            hit, dev_local_mib());
                std::printf("         verify breakdown: gpu_dense=%.1f ms gpu_moe=%.1f ms cpu_moe=%.1f ms\n",
                            r.verify_gpu_dense_ms, r.verify_gpu_moe_ms, r.verify_cpu_moe_ms);
                std::fflush(stdout);
            };

            bool ok = true;
            if (mtp_check) {
                const std::vector<std::pair<std::string, std::string>> prompts = {
                    {"short", "The capital of France is"},
                    {"coding", default_coding_prompt()},
                };
                for (const auto& [name, pr] : prompts) {
                    const auto base = run_one(pr, 0);
                    std::printf("[mtp-check] prompt=%s spec=0 baseline: ", name.c_str());
                    for (int32_t t : base.tokens) std::printf("%d ", t);
                    std::printf("\n");
                    for (int k : {2, 3}) {
                        const auto cand = run_one(pr, k);
                        const bool same = (cand.tokens == base.tokens);
                        ok = ok && same;
                        std::printf("[mtp-check] prompt=%s spec=%d identical=%s\n", name.c_str(), k,
                                    same ? "YES" : "NO");
                        if (!same) {
                            std::printf("  spec tokens: ");
                            for (int32_t t : cand.tokens) std::printf("%d ", t);
                            std::printf("\n");
                        }
                        report(k, cand);
                    }
                }
                std::printf("[mtp-check] %s\n", ok ? "PASS (token-for-token identical)" : "FAIL");
            } else {
                if (warmup) (void) run_one(default_coding_prompt(), spec);
                const auto r = run_one(default_coding_prompt(), spec);
                report(spec, r);
            }
            if (validation) {
                const uint64_t verr = ctx.validation_errors();
                const uint64_t vwarn = ctx.validation_warnings();
                std::printf("[validation] errors=%llu warnings=%llu\n",
                            static_cast<unsigned long long>(verr),
                            static_cast<unsigned long long>(vwarn));
                ok = ok && verr == 0 && vwarn == 0;
            }
            return ok ? 0 : 1;
        }

        bool all_passed = true;

        // Guardrail check: DEVICE_LOCAL usage <= 6550 MiB (< 6.6 GiB)
        for (const auto& h : snap.heaps) {
            if ((h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                if (h.usage_bytes > (static_cast<uint64_t>(6600) << 20)) {
                    std::cerr << "FAIL: DEVICE_LOCAL usage exceeds 6.6 GiB guardrail!\n";
                    all_passed = false;
                }
            }
        }

        if (coding_bench) {
            // 1. Strict parity gate on "The capital of France is"
            if (!verify_prompt_parity(vk_model, cpu_model, tok, "The capital of France is", top_k, true, trace)) {
                all_passed = false;
            }

            // 2. ~270-token C++/Vulkan coding prompt: Cold start vs Warm second pass + Decode tok/s
            const std::string coding_prompt = default_coding_prompt();

            const std::vector<int32_t> code_ids = tok.encode(coding_prompt, true);
            const uint32_t gen_n = (decode_tokens > 0) ? decode_tokens : 16u;

            std::cout << "\n=== Gate 3c Coding Benchmark (~" << code_ids.size() << "-tok Coding Prompt, +"
                      << gen_n << " greedy decode tok) ===\n";

            vk_model.reset_expert_cache(); // Guarantee true cold start
            const PassMetrics cold = run_vk_pass(vk_model, tok, code_ids, gen_n, false, nullptr, false);
            const auto cs_cold = vk_model.expert_cache_stats();

            // Warm second pass (cache stays resident; only recurrent state + counters reset!)
            std::vector<float> warm_logits;
            const bool need_warm_logits = !dump_coding_fp32_path.empty() || !compare_coding_fp32_path.empty();
            const PassMetrics warm = run_vk_pass(
                vk_model, tok, code_ids, gen_n, need_warm_logits,
                need_warm_logits ? &warm_logits : nullptr, false);
            const auto cs_warm = vk_model.expert_cache_stats();

            auto print_pass = [](const char* name, const PassMetrics& pm, const ExpertCacheStats& ecs) {
                const uint32_t total_tok = pm.prefill_tokens + pm.decode_tokens;
                const double total_ms = pm.prefill_total_ms + pm.decode_total_ms;
                const double inv = total_tok ? (1.0 / total_tok) : 1.0;
                const double inv_dec = pm.decode_tokens ? (1.0 / pm.decode_tokens) : 1.0;
                const double decode_tok_s = (pm.decode_total_ms > 0.0)
                                                ? (1000.0 * pm.decode_tokens / pm.decode_total_ms)
                                                : 0.0;
                const double overall_tok_s = (total_ms > 0.0) ? (1000.0 * total_tok / total_ms) : 0.0;
                const double hit_pct = (pm.hits + pm.misses)
                                           ? (100.0 * static_cast<double>(pm.hits) / static_cast<double>(pm.hits + pm.misses))
                                           : 0.0;
                std::cout << std::fixed << std::setprecision(2)
                          << "  " << name << ":\n"
                          << "    Prefill (" << pm.prefill_tokens << " tok): " << pm.prefill_total_ms << " ms ("
                          << (pm.prefill_total_ms / pm.prefill_tokens) << " ms/tok)\n"
                          << "    Decode  (" << pm.decode_tokens << " tok) : " << pm.decode_total_ms << " ms ("
                          << (pm.decode_total_ms / pm.decode_tokens) << " ms/tok, " << decode_tok_s << " tok/s)\n"
                          << "      Decode Breakdown: gpu_dense=" << (pm.decode_gpu_dense_ms * inv_dec)
                          << " | gpu_moe=" << (pm.decode_gpu_moe_ms * inv_dec)
                          << " | cpu_miss=" << (pm.decode_cpu_moe_ms * inv_dec)
                          << " | host_emb=" << (pm.decode_host_emb_ms * inv_dec)
                          << " | sync_overhead=" << (pm.decode_sync_ms * inv_dec) << " ms/tok\n"
                          << "    Combined (" << total_tok << " tok): " << overall_tok_s << " tok/s | "
                          << "gpu_dense=" << (pm.gpu_dense_ms * inv) << " ms/tok, "
                          << "gpu_moe=" << (pm.gpu_moe_ms * inv) << " ms/tok, "
                          << "cpu_miss=" << (pm.cpu_moe_ms * inv) << " ms/tok, "
                          << "sync_overhead=" << (pm.sync_overhead_ms * inv) << " ms/tok\n"
                          << "    Cache Telemetry   : hits=" << pm.hits << "/" << (pm.hits + pm.misses)
                          << " (" << hit_pct << "%), promos=" << pm.promos
                          << ", evictions=" << ecs.evictions
                          << ", resident=" << ecs.resident_slots << "/" << ecs.total_slots << "\n"
                          << "    Greedy Sample     : \"" << escape_printable(pm.generated_text) << "\"\n";
            };

            print_pass("Pass 1 (Cold Start)", cold, cs_cold);
            print_pass("Pass 2 (Warm Cache)", warm, cs_warm);
            if (!dump_coding_fp32_path.empty() && !warm_logits.empty()) {
                std::ofstream df(dump_coding_fp32_path, std::ios::binary);
                df.write(reinterpret_cast<const char*>(warm_logits.data()),
                         static_cast<std::streamsize>(warm_logits.size() * sizeof(float)));
                std::cout << "  Saved FP32 coding reference logits to: " << dump_coding_fp32_path << "\n";
            }
            if (!compare_coding_fp32_path.empty() && !warm_logits.empty()) {
                std::ifstream rf(compare_coding_fp32_path, std::ios::binary);
                std::vector<float> ref_logits(warm_logits.size());
                if (!rf.read(reinterpret_cast<char*>(ref_logits.data()),
                             static_cast<std::streamsize>(ref_logits.size() * sizeof(float)))) {
                    throw std::runtime_error("Failed to read FP32 coding reference: " + compare_coding_fp32_path);
                }
                double max_d = 0.0;
                uint32_t max_id = 0;
                double sq_d = 0.0;
                for (size_t v = 0; v < warm_logits.size(); ++v) {
                    const double d = std::fabs(static_cast<double>(warm_logits[v]) - static_cast<double>(ref_logits[v]));
                    if (d > max_d) { max_d = d; max_id = static_cast<uint32_t>(v); }
                    sq_d += d * d;
                }
                const double rms_d = std::sqrt(sq_d / static_cast<double>(warm_logits.size()));
                const auto cur_top = cpu_model.top_k_from_logits(warm_logits, tok, top_k);
                const auto ref_top = cpu_model.top_k_from_logits(ref_logits, tok, top_k);
                int rmatch = 0;
                for (int k = 0; k < top_k; ++k) {
                    if (cur_top[k].id == ref_top[k].id) ++rmatch;
                }
                const std::string fp32_greedy_prefix = "class SlabAllocator {\npublic:\n    SlabAllocator(VkDevice";
                const bool top1_ok = !cur_top.empty() && !ref_top.empty() && (cur_top[0].id == ref_top[0].id);
                const bool greedy_ok = (gen_n == 16u)
                                           ? (warm.generated_text == fp32_greedy_prefix)
                                           : (warm.generated_text.rfind(fp32_greedy_prefix, 0) == 0);
                std::cout << std::scientific << std::setprecision(4)
                          << "  Coding Pass 2 vs FP32 Ref: max |dlogit|=" << max_d << " (tok=" << max_id
                          << "), rms=" << rms_d << ", Top-1=" << (top1_ok ? "MATCH" : "MISMATCH")
                          << ", Top-" << top_k << "=" << rmatch << "/" << top_k
                          << ", Greedy16=" << (greedy_ok ? "EXACT" : "DIFF")
                          << " -> " << ((top1_ok && greedy_ok) ? "PASS" : "FAIL") << "\n";
                if (!top1_ok || !greedy_ok) all_passed = false;
            }
            print_budget("Peak VRAM Budget After Coding Bench", vk_model.memory_budget());
        } else if (prefill_parity) {
            if (prompts.empty()) {
                prompts = {"The capital of France is", default_coding_prompt()};
            }
            for (size_t idx = 0; idx < prompts.size(); ++idx) {
                const std::string lbl = (idx == 0 && prompts[0].size() < 40)
                                            ? prompts[0]
                                            : ("Prompt #" + std::to_string(idx + 1));
                if (!verify_batched_prefill_parity(vk_model, cpu_model, tok, lbl, prompts[idx], top_k, trace)) {
                    all_passed = false;
                }
            }
            if (cs.slots_per_layer != 90u || cs.total_slots != 3600u) {
                std::cerr << "FAIL: Cache slots (" << cs.total_slots << ") must remain 3600 (90/layer)!\n";
                all_passed = false;
            }
            print_budget("Peak VRAM Budget After Prefill Parity", vk_model.memory_budget());
        } else if (prefill_bench) {
            const std::string p5 = "The capital of France is";
            const std::string p_code = default_coding_prompt();
            const std::vector<int32_t> ids_270 = tok.encode(p_code, true);
            const std::vector<int32_t> ids_3883 = build_exact_3883_coding_prompt(tok);
            const uint32_t gen_n = (decode_tokens > 0) ? decode_tokens : 16u;

            std::cout << "\n=== Gate 4c Part 1: Cooperative-Matrix Prefill vs Single-Token Parity ===\n";
            if (!verify_batched_prefill_parity(vk_model, cpu_model, tok, "The capital of France is", p5, top_k, trace)) {
                all_passed = false;
            }
            if (!verify_batched_prefill_parity(vk_model, cpu_model, tok, "270-tok Coding Prompt", p_code, top_k, trace)) {
                all_passed = false;
            }

            std::cout << "\n=== Gate 4c Part 2: " << ids_270.size() << "-Token Coding Prefill Benchmark (+"
                      << gen_n << " greedy decode) ===\n";
            vk_model.reset_expert_cache();
            const BatchedBenchPass cold_270 = run_batched_bench_pass(vk_model, tok, ids_270, gen_n);
            const auto cs_270_cold = vk_model.expert_cache_stats();
            const BatchedBenchPass warm_270 = run_batched_bench_pass(vk_model, tok, ids_270, gen_n);
            const auto cs_270_warm = vk_model.expert_cache_stats();
            print_batched_bench_pass("Pass 1 (Cold Start)", cold_270, cs_270_cold);
            print_batched_bench_pass("Pass 2 (Warm Cache)", warm_270, cs_270_warm);

            const std::string fp32_greedy_prefix = "class SlabAllocator {\npublic:\n    SlabAllocator(VkDevice";
            auto check_greedy = [&](const char* label, const std::string& gen) -> bool {
                const bool ok = (gen_n == 16u)
                                    ? (gen == fp32_greedy_prefix)
                                    : (gen.rfind(fp32_greedy_prefix, 0) == 0);
                std::cout << "  " << label << " Greedy16 vs FP32 Ref: " << (ok ? "EXACT -> PASS" : "DIFF -> FAIL") << "\n";
                return ok;
            };
            if (!check_greedy("Cold 270-tok", cold_270.generated_text)) all_passed = false;
            if (!check_greedy("Warm 270-tok", warm_270.generated_text)) all_passed = false;

            std::cout << "\n=== Gate 4c Part 3: Exact " << ids_3883.size() << "-Token Long Coding Prefill Benchmark (+"
                      << gen_n << " greedy decode) ===\n";
            vk_model.reset_expert_cache();
            const BatchedBenchPass cold_3883 = run_batched_bench_pass(vk_model, tok, ids_3883, gen_n);
            const auto cs_3883_cold = vk_model.expert_cache_stats();
            const BatchedBenchPass warm_3883 = run_batched_bench_pass(vk_model, tok, ids_3883, gen_n);
            const auto cs_3883_warm = vk_model.expert_cache_stats();
            print_batched_bench_pass("Pass 1 (Cold Start)", cold_3883, cs_3883_cold);
            print_batched_bench_pass("Pass 2 (Warm Cache)", warm_3883, cs_3883_warm);

            if (cs.slots_per_layer != 90u || cs.total_slots != 3600u) {
                std::cerr << "FAIL: Cache slots (" << cs.total_slots << ") must remain 3600 (90/layer)!\n";
                all_passed = false;
            }
            const auto peak_snap = vk_model.memory_budget();
            print_budget("Peak VRAM Budget After Prefill Bench", peak_snap);
            for (const auto& h : peak_snap.heaps) {
                if ((h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                    if (h.usage_bytes > (static_cast<uint64_t>(6550) << 20)) {
                        std::cerr << "FAIL: Peak DEVICE_LOCAL exceeds 6550 MiB ceiling!\n";
                        all_passed = false;
                    }
                }
            }
        } else if (smoke_8k) {
            std::cout << "\n=== Gate 4b Synthetic 8,192-Token Sparse QSA Top-512 Smoke Check ===\n";
            if (!vk_model.verify_synthetic_8k_qsa(trace)) {
                all_passed = false;
            }
            const auto snap_8k = vk_model.memory_budget();
            print_budget("Peak VRAM Budget After 8K Smoke", snap_8k);
            for (const auto& h : snap_8k.heaps) {
                if ((h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                    if (h.usage_bytes > (static_cast<uint64_t>(6550) << 20)) {
                        std::cerr << "FAIL: 8K smoke DEVICE_LOCAL usage exceeds 6550 MiB ceiling!\n";
                        all_passed = false;
                    }
                }
            }
        } else {
            if (prompts.empty()) {
                prompts = {"The", "The capital of France is"};
            }
            for (const auto& pr : prompts) {
                if (!verify_prompt_parity(vk_model, cpu_model, tok, pr, top_k, cpu_compare, trace)) {
                    all_passed = false;
                }
            }
        }

        if (ctx.validation_enabled()) {
            const uint64_t errs = ctx.validation_errors();
            const uint64_t warns = ctx.validation_warnings();
            std::cout << "\nValidation Summary : errors=" << errs << ", warnings=" << warns << "\n";
            if (errs > 0 || warns > 0) all_passed = false;
        }

        std::cout << "\nOverall Gate       : " << (all_passed ? "PASS" : "FAIL") << "\n";
        return all_passed ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }
}
