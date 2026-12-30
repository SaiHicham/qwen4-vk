#include "qwen4/gguf.hpp"
#include "qwen4/model.hpp"
#include "qwen4/quant.hpp"
#include "qwen4/tokenizer.hpp"
#include "qwen4/vk_ctx.hpp"
#include "qwen4/vk_model.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

KvCacheMode parse_kv_mode(const std::string& raw) {
    std::string s = raw;
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "int8" || s == "int8-g8" || s == "int8_g8") return KvCacheMode::Int8G8;
    if (s == "int4" || s == "int4_c64" || s == "int4-c64" || s == "c64") return KvCacheMode::Int4C64;
    if (s == "int4_kc64_vc32" || s == "int4-kc64-vc32" || s == "kc64_vc32") return KvCacheMode::Int4Kc64Vc32;
    throw std::runtime_error("Unknown --kv-cache mode: " + raw + " (expected int8|int4_c64|int4_kc64_vc32)");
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
              << "  --spec <K>           Enable MTP speculative decode with K draft steps\n"
              << "  --spec-min-p <P>     Confidence cutoff for verify batch (default: 0.5 if spec>=3 else 0.0)\n"
              << "  --max-new <N>        Tokens to generate in --spec/--mtp-check mode (default: 64)\n"
              << "  --draft-vocab <file> Binary int32 draft vocab filter (e.g. draft_vocab_en.bin)\n"
              << "  --mtp-check          Verify token-for-token greedy parity across spec=0,2,3\n"
              << "  --warmup             Run one warmup pass before timed --spec run\n"
              << "  --verify-parity      Check multi-row verify parity against forward_token\n"
              << "  --kv-cache <mode>    KV cache format: int8 (default) | int4_c64 | int4_kc64_vc32\n"
              << "  --int4-kv-check      Run Gate 2 int4 stats, FP64 parity, boundary & rollback tests\n"
              << "  --niah <len>         Run offline NIAH exact-match test at target sequence length\n"
              << "  --ppl-file <path>    Evaluate offline NLL/PPL on local text/code file slice\n"
              << "  --ppl-tokens <N>     Token count for --ppl-file (default: 512)\n"
              << "  --kv-bench <len>     Run Gate 4 prefill + 128-tok decode benchmark at target length\n"
              << "  --validation         Enable VK_LAYER_KHRONOS_validation\n"
              << "  --trace              Print per-layer trace summary\n"
              << "  --profile-timestamps Enable per-layer GPU timestamp queries\n"
              << "  --no-cpu-compare     Skip CPU reference comparison\n";
}

std::string sha256_hex(const void* data, size_t len) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const uint8_t* p = static_cast<const uint8_t*>(data);
    std::vector<uint8_t> buf(p, p + len);
    buf.push_back(0x80u);
    while ((buf.size() % 64u) != 56u) buf.push_back(0u);
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
    for (int i = 7; i >= 0; --i) buf.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
    for (size_t off = 0; off < buf.size(); off += 64u) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(buf[off + 4 * i]) << 24) | (uint32_t(buf[off + 4 * i + 1]) << 16) |
                   (uint32_t(buf[off + 4 * i + 2]) << 8) | uint32_t(buf[off + 4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + i * 8, 9, "%08x", h[i]);
    return std::string(out, 64);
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
    vk_model.reset_mtp_profile_stats();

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
            vk_model.forward_token(next_id, need_next, need_next ? &logits : nullptr, &t, trace && (d == 0));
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
    vk_model.reset_mtp_profile_stats();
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
    vk_model.reset_mtp_profile_stats();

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
    double mtp_wu_ms = 0.0;
    double decode_ms = 0.0;
    uint32_t mtp_wu_toks = 0;
    double verify_cpu_moe_ms = 0.0;
    double verify_gpu_moe_ms = 0.0;
    double verify_gpu_moe_gu_ms = 0.0;
    double verify_gpu_moe_dn_ms = 0.0;
    double verify_gpu_dense_ms = 0.0;
    double draft_head_ms = 0.0;
    double copy_seed_ms = 0.0;
    double snapshot_ms = 0.0;
    double argmax_ms = 0.0;
    double catchup_ms = 0.0;
    uint64_t verify_hits = 0;
    uint64_t verify_misses = 0;
    uint64_t verify_unique_experts = 0;
    uint64_t adaptive_s0_steps = 0;
    bool adaptive_enabled = false;
    double adaptive_s1_ms = 0.0;
    double adaptive_s0_ms = 0.0;
    uint64_t adaptive_s0_misses = 0;
    uint64_t adaptive_s0_first16_misses = 0;
    uint64_t adaptive_s0_first16_n = 0;
    uint64_t adaptive_s0_rest_misses = 0;
    uint64_t adaptive_s0_rest_n = 0;
    VkQwen4Model::MtpProfileStats mtp_prof;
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

float top1_softmax_prob(const std::vector<float>& logits, int32_t top_id) {
    if (top_id < 0 || static_cast<size_t>(top_id) >= logits.size()) return 0.0f;
    const float m = logits[static_cast<size_t>(top_id)];
    double sum = 0.0;
    for (float v : logits) {
        const float d = v - m;
        if (d > -16.0f) sum += std::exp(static_cast<double>(d));
    }
    return (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
}

std::vector<int32_t> match_ngram_suffix(const std::vector<int32_t>& hist,
                                        int max_draft,
                                        int min_n,
                                        bool require_deterministic) {
    if (max_draft <= 0 || static_cast<int>(hist.size()) <= min_n) return {};
    const int L = static_cast<int>(hist.size());
    const int max_n = std::min(8, L - 1);
    const int min_start = std::max(0, L - 4096);
    for (int n = max_n; n >= min_n; --n) {
        int best_start = -1;
        int32_t det_next = -1;
        int occ_count = 0;
        bool deterministic = true;
        for (int i = L - n - 1; i >= min_start; --i) {
            bool eq = true;
            for (int j = 0; j < n; ++j) {
                if (hist[static_cast<size_t>(i + j)] != hist[static_cast<size_t>(L - n + j)]) {
                    eq = false;
                    break;
                }
            }
            if (!eq) continue;
            const int32_t nxt = hist[static_cast<size_t>(i + n)];
            ++occ_count;
            if (best_start < 0) {
                best_start = i;
                det_next = nxt;
            } else if (nxt != det_next) {
                deterministic = false;
                if (require_deterministic) break;
            }
            if (!require_deterministic) break;
        }
        const bool ok = best_start >= 0 &&
            (!require_deterministic || (deterministic && (n >= 5 || occ_count >= 2)));
        if (ok) {
            std::vector<int32_t> out;
            for (int k = 0; k < max_draft && (best_start + n + k) < L; ++k) {
                out.push_back(hist[static_cast<size_t>(best_start + n + k)]);
            }
            if (!out.empty()) return out;
        }
    }
    return {};
}

SpecMetrics run_spec_pass(VkQwen4Model& vk_model, const Tokenizer& tok,
                          const std::vector<int32_t>& ids, int spec, uint32_t max_new,
                          const std::vector<int32_t>* draft_vocab, uint32_t window,
                          bool exact_rows = false, bool use_ngram = false,
                          float spec_min_p = 0.0f, bool trace = false) {
    (void)tok;
    using clk = std::chrono::steady_clock;
    vk_model.reset_state();
    vk_model.reset_expert_cache_stats();
    vk_model.reset_mtp_profile_stats();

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
        const auto t_wu0 = clk::now();
        // Bring the MTP up to the end of the prompt over the last `window` positions.
        // All needed R rows live in the last prefill chunk.
        const uint32_t eff_window = std::min(window, 12u);
        const uint32_t chunk_start = ((p - 1) / chunk) * chunk;
        uint32_t j0 = (p > eff_window) ? (p - eff_window) : 1u;
        j0 = std::max(1u, (j0 / 4u) * 4u);
        if (j0 <= chunk_start) j0 = chunk_start + 1u;
        if (j0 < p) {
            sm.mtp_wu_toks = p - j0;
            if (!exact_rows) {
                std::vector<int32_t> wu_ids;
                std::vector<VkDeviceAddress> wu_seeds;
                wu_ids.reserve(p - j0);
                wu_seeds.reserve(p - j0);
                for (uint32_t j = j0; j < p; ++j) {
                    wu_ids.push_back(ids[j]);
                    wu_seeds.push_back(vk_model.prefill_row_addr(j - 1 - chunk_start));
                }
                vk_model.catchup_mtp_batch(wu_ids.data(), wu_seeds.data(),
                                           static_cast<uint32_t>(wu_ids.size()), false);
            } else {
                for (uint32_t j = j0; j < p; ++j) {
                    vk_model.forward_mtp_token(ids[j], vk_model.prefill_row_addr(j - 1 - chunk_start), false, nullptr);
                }
            }
        }
        sm.mtp_wu_ms = std::chrono::duration<double, std::milli>(clk::now() - t_wu0).count();
    }

    const auto t_dec0 = clk::now();
    std::vector<int32_t> history = ids;
    int32_t x = argmax_restricted(logits, nullptr);

    const bool spec_adaptive = (spec == 1) && spec_on && []() {
        const char* s = std::getenv("QWEN4_SPEC_ADAPTIVE");
        return (!s || !*s) ? true : (s[0] != '0');
    }(); // Mode A only: early-window (steps 3..8) latch-off to pure spec=0; default ON for spec=1
    sm.adaptive_enabled = spec_adaptive;
    bool latched_off = false;
    double ema_acc = 1.0;

    while (sm.tokens.size() < max_new) {
        sm.tokens.push_back(x);
        history.push_back(x);
        if (sm.tokens.size() >= max_new) break;

        if (!spec_on || latched_off) {
            VkForwardTimings t{};
            const auto ts0 = clk::now();
            vk_model.forward_token(x, true, &logits, &t);
            x = argmax_restricted(logits, nullptr);
            const double s0_ms = std::chrono::duration<double, std::milli>(clk::now() - ts0).count();
            sm.total_ms += t.total_ms;
            sm.hits += t.moe_hits;
            sm.misses += t.moe_misses;
            if (spec_on) {
                sm.adaptive_s0_ms += s0_ms;
                sm.adaptive_s0_misses += t.moe_misses;
                if (sm.adaptive_s0_steps < 16u) {
                    sm.adaptive_s0_first16_misses += t.moe_misses;
                    ++sm.adaptive_s0_first16_n;
                } else {
                    sm.adaptive_s0_rest_misses += t.moe_misses;
                    ++sm.adaptive_s0_rest_n;
                }
                ++sm.adaptive_s0_steps;
            }
            continue;
        }

        const auto t_step0 = clk::now();
        const bool fast_gpu_draft = (!exact_rows && !use_ngram);
        const bool can_use_verify_snap =
            fast_gpu_draft && vk_model.has_verify_row_snap() && (spec <= 3) && (vk_model.prefill_last_rows() > 0u);
        VkDeviceAddress seed = 0;
        int32_t pending_seed_row = -1;
        if (can_use_verify_snap) {
            const uint32_t seed_row = vk_model.prefill_last_rows() - 1u;
            seed = vk_model.prefill_row_addr(seed_row);
            pending_seed_row = static_cast<int32_t>(seed_row);
        } else {
            {
                const auto ts0 = clk::now();
                if (vk_model.prefill_last_rows() > 0u) {
                    const uint32_t seed_row = vk_model.prefill_last_rows() - 1;
                    vk_model.copy_prefill_row_to_seed(seed_row);
                    seed = (exact_rows || use_ngram) ? vk_model.mtp_seed_addr() : vk_model.prefill_row_addr(seed_row);
                } else {
                    vk_model.copy_current_R_to_seed();
                    seed = vk_model.mtp_seed_addr();
                }
                sm.copy_seed_ms += std::chrono::duration<double, std::milli>(clk::now() - ts0).count();
            }
            {
                const auto tn0 = clk::now();
                vk_model.snapshot_state();
                sm.snapshot_ms += std::chrono::duration<double, std::milli>(clk::now() - tn0).count();
            }
        }

        std::vector<int32_t> drafts;
        std::vector<float> draft_probs;
        std::vector<int32_t> draft_hist = history;
        int mtp_drafts_done = 0;
        int orig_drafts = 0;

        if (fast_gpu_draft) {
            double d_ms = 0.0;
            vk_model.draft_mtp_steps(x, seed, static_cast<uint32_t>(spec),
                                     drafts, draft_probs, &d_ms, false,
                                     pending_seed_row, can_use_verify_snap);
            sm.draft_ms += d_ms;
            sm.draft_head_ms += d_ms;
            orig_drafts = static_cast<int>(drafts.size());
            mtp_drafts_done = orig_drafts;
            if (spec_min_p > 0.0f && orig_drafts > 1) {
                int keep = orig_drafts;
                for (int k = 0; k < orig_drafts; ++k) {
                    if (draft_probs[static_cast<size_t>(k)] < spec_min_p) {
                        keep = std::max(1, k);
                        break;
                    }
                }
                drafts.resize(static_cast<size_t>(keep));
            }
            sm.drafts += static_cast<uint64_t>(drafts.size());
        } else {
            int32_t cur = x;
            for (int k = 0; k < spec; ++k) {
                VkForwardTimings t{};
                std::vector<float> mtp_logits;
                vk_model.forward_mtp_token(cur, seed, true, &mtp_logits, &t);
                ++mtp_drafts_done;
                sm.draft_ms += t.total_ms;
                ++sm.drafts;
                const int32_t d = argmax_restricted(mtp_logits, draft_vocab);
                const float p1 = top1_softmax_prob(mtp_logits, d);
                if (!exact_rows && use_ngram && p1 < 0.15f) {
                    const auto ng = match_ngram_suffix(draft_hist, spec - k, 6, /*require_deterministic=*/true);
                    if (!ng.empty()) {
                        for (int32_t tok_ng : ng) {
                            drafts.push_back(tok_ng);
                            draft_probs.push_back(1.0f);
                            draft_hist.push_back(tok_ng);
                        }
                        if (ng.size() > 1) sm.drafts += ng.size() - 1;
                        break;
                    }
                }
                drafts.push_back(d);
                draft_probs.push_back(p1);
                draft_hist.push_back(d);
                if (exact_rows) {
                    vk_model.copy_current_R_to_seed();
                    seed = vk_model.mtp_seed_addr();
                } else {
                    seed = vk_model.scratch_R_addr();
                }
                cur = d;
            }
            orig_drafts = static_cast<int>(drafts.size());
            if (spec_min_p > 0.0f && orig_drafts > 1 && !exact_rows) {
                int keep = orig_drafts;
                for (int k = 0; k < orig_drafts; ++k) {
                    if (draft_probs[static_cast<size_t>(k)] < spec_min_p) {
                        keep = std::max(1, k);
                        break;
                    }
                }
                if (keep < orig_drafts) {
                    sm.drafts -= static_cast<uint64_t>(orig_drafts - keep);
                    drafts.resize(static_cast<size_t>(keep));
                }
            }
        }

        std::vector<int32_t> verify;
        verify.push_back(x);
        for (int32_t d : drafts) verify.push_back(d);

        std::vector<std::vector<float>> row_logits;
        std::vector<float> last_logits;
        std::vector<int32_t> row_argmax;
        VkPrefillTimings vt{};
        const bool fast_argmax = !exact_rows && (verify.size() >= 2u && verify.size() <= 4u);
        const auto tv0 = clk::now();
        if (exact_rows) {
            row_logits.resize(verify.size());
            for (size_t k = 0; k < verify.size(); ++k) {
                VkForwardTimings t{};
                vk_model.forward_token(verify[k], true, &row_logits[k], &t);
                sm.verify_gpu_dense_ms += t.total_ms;
            }
            last_logits = row_logits.back();
        } else if (fast_argmax) {
            vk_model.forward_prefill_rows(verify, nullptr, nullptr, &vt, &row_argmax, trace && (sm.steps == 10));
            sm.verify_cpu_moe_ms += vt.cpu_moe_ms;
            sm.verify_gpu_moe_ms += vt.gpu_moe_ms;
            sm.verify_gpu_moe_gu_ms += vt.gpu_moe_gu_ms;
            sm.verify_gpu_moe_dn_ms += vt.gpu_moe_dn_ms;
            sm.verify_gpu_dense_ms += vt.gpu_dense_ms;
            sm.verify_hits += vt.moe_hits;
            sm.verify_misses += vt.moe_misses;
            sm.verify_unique_experts += vt.unique_experts;
        } else {
            vk_model.forward_prefill_rows(verify, &row_logits, &last_logits, &vt);
            sm.verify_cpu_moe_ms += vt.cpu_moe_ms;
            sm.verify_gpu_moe_ms += vt.gpu_moe_ms;
            sm.verify_gpu_moe_gu_ms += vt.gpu_moe_gu_ms;
            sm.verify_gpu_moe_dn_ms += vt.gpu_moe_dn_ms;
            sm.verify_gpu_dense_ms += vt.gpu_dense_ms;
            sm.verify_hits += vt.moe_hits;
            sm.verify_misses += vt.moe_misses;
            sm.verify_unique_experts += vt.unique_experts;
        }
        sm.verify_ms += std::chrono::duration<double, std::milli>(clk::now() - tv0).count();
        sm.verify_tokens += verify.size();

        const int n_drafts = static_cast<int>(drafts.size());
        int r = 0;
        const auto ta0 = clk::now();
        for (int k = 0; k < n_drafts; ++k) {
            const int32_t pred = fast_argmax ? row_argmax[k] : argmax_restricted(row_logits[k], nullptr);
            if (drafts[k] == pred) ++r;
            else break;
        }
        sm.accepted += r;
        ++sm.steps;

        bool done = false;
        for (int k = 0; k < r; ++k) {
            sm.tokens.push_back(drafts[k]);
            history.push_back(drafts[k]);
            if (sm.tokens.size() >= max_new) { done = true; break; }
        }
        if (done) {
            sm.argmax_ms += std::chrono::duration<double, std::milli>(clk::now() - ta0).count();
            break;
        }
        const int32_t bonus = fast_argmax ? row_argmax[r] : argmax_restricted(row_logits[r], nullptr);
        sm.argmax_ms += std::chrono::duration<double, std::milli>(clk::now() - ta0).count();

        if (r == n_drafts && n_drafts == mtp_drafts_done) {
            if (!fast_argmax) logits = row_logits.back();
            // the MTP is at mtp_drafts_done: catch it up on verify.back()
            const auto tc0 = clk::now();
            if (exact_rows) {
                vk_model.forward_mtp_token(verify.back(), vk_model.mtp_seed_addr(), false, nullptr);
                vk_model.copy_current_R_to_seed();
            } else {
                const VkDeviceAddress cu_seed = vk_model.prefill_row_addr(static_cast<uint32_t>(n_drafts - 1));
                vk_model.catchup_mtp_batch(&verify.back(), &cu_seed, 1u, false);
            }
            sm.catchup_ms += std::chrono::duration<double, std::milli>(clk::now() - tc0).count();
        } else if (r == n_drafts) {
            // Either n-gram extended or confidence-gating truncated keep < orig_drafts
            if (!fast_argmax) logits = row_logits.back();
            const auto tc0 = clk::now();
            if (n_drafts < mtp_drafts_done) {
                vk_model.restore_mtp_snapshot();
                if (can_use_verify_snap) {
                    if (n_drafts > 0) {
                        std::vector<VkDeviceAddress> cu_seeds(static_cast<size_t>(n_drafts));
                        for (int j = 1; j <= n_drafts; ++j) {
                            cu_seeds[static_cast<size_t>(j - 1)] = vk_model.prefill_row_addr(static_cast<uint32_t>(j - 1));
                        }
                        vk_model.catchup_mtp_batch(verify.data() + 1, cu_seeds.data(),
                                                   static_cast<uint32_t>(n_drafts), false);
                    }
                } else {
                    std::vector<VkDeviceAddress> cu_seeds(static_cast<size_t>(n_drafts + 1));
                    cu_seeds[0] = vk_model.mtp_seed_addr();
                    for (int j = 1; j <= n_drafts; ++j) {
                        cu_seeds[static_cast<size_t>(j)] = vk_model.prefill_row_addr(static_cast<uint32_t>(j - 1));
                    }
                    vk_model.catchup_mtp_batch(verify.data(), cu_seeds.data(),
                                               static_cast<uint32_t>(n_drafts + 1), false);
                }
            } else {
                for (int j = mtp_drafts_done; j <= n_drafts; ++j) {
                    const VkDeviceAddress cu_seed = (j == 0)
                        ? vk_model.mtp_seed_addr()
                        : vk_model.prefill_row_addr(static_cast<uint32_t>(j - 1));
                    vk_model.forward_mtp_token(verify[static_cast<size_t>(j)], cu_seed, false, nullptr);
                }
            }
            sm.catchup_ms += std::chrono::duration<double, std::milli>(clk::now() - tc0).count();
        } else {
            if (can_use_verify_snap && r < 3 && (r + 1) < static_cast<int>(verify.size())) {
                if (!fast_argmax) logits = row_logits[r];
                const auto tc0 = clk::now();
                if (r == 0) {
                    vk_model.restore_verify_row(0u, mtp_drafts_done > 1);
                } else {
                    std::vector<VkDeviceAddress> cu_seeds(static_cast<size_t>(r));
                    for (int k = 1; k <= r; ++k) {
                        cu_seeds[static_cast<size_t>(k - 1)] = vk_model.prefill_row_addr(static_cast<uint32_t>(k - 1));
                    }
                    vk_model.catchup_mtp_batch(verify.data() + 1, cu_seeds.data(),
                                               static_cast<uint32_t>(r), false, r);
                }
                sm.catchup_ms += std::chrono::duration<double, std::milli>(clk::now() - tc0).count();
            } else if (!exact_rows && vk_model.has_verify_row_snap() && r < 3 && (r + 1) < static_cast<int>(verify.size())) {
                if (!fast_argmax) logits = row_logits[r];
                const auto tc0 = clk::now();
                std::vector<VkDeviceAddress> cu_seeds(static_cast<size_t>(r + 1));
                cu_seeds[0] = vk_model.mtp_seed_addr();
                for (int k = 1; k <= r; ++k) {
                    cu_seeds[static_cast<size_t>(k)] = vk_model.prefill_row_addr(static_cast<uint32_t>(k - 1));
                }
                vk_model.catchup_mtp_batch(verify.data(), cu_seeds.data(),
                                           static_cast<uint32_t>(r + 1), false, r);
                sm.catchup_ms += std::chrono::duration<double, std::milli>(clk::now() - tc0).count();
            } else {
                vk_model.restore_state();
                std::vector<int32_t> replay(verify.begin(), verify.begin() + r + 1);
                std::vector<std::vector<float>> rr;
                std::vector<float> rl;
                VkPrefillTimings rt{};
                const auto tr1 = clk::now();
                if (exact_rows) {
                    for (size_t k = 0; k < replay.size(); ++k) {
                        vk_model.forward_token(replay[k], k + 1 == replay.size(), &rl, nullptr);
                    }
                } else {
                    vk_model.forward_prefill_rows(replay, &rr, &rl, &rt);
                }
                sm.replay_ms += std::chrono::duration<double, std::milli>(clk::now() - tr1).count();
                sm.replay_tokens += replay.size();
                logits = rl;
                if (!exact_rows) {
                    std::vector<VkDeviceAddress> cu_seeds(replay.size());
                    cu_seeds[0] = vk_model.mtp_seed_addr();
                    for (size_t k = 1; k < replay.size(); ++k) {
                        cu_seeds[k] = vk_model.prefill_row_addr(static_cast<uint32_t>(k - 1));
                    }
                    vk_model.catchup_mtp_batch(replay.data(), cu_seeds.data(),
                                               static_cast<uint32_t>(replay.size()), false);
                } else {
                    VkDeviceAddress rs = vk_model.mtp_seed_addr();
                    for (size_t k = 0; k < replay.size(); ++k) {
                        vk_model.forward_mtp_token(replay[k], rs, false, nullptr);
                        vk_model.copy_current_R_to_seed();
                        rs = vk_model.mtp_seed_addr();
                    }
                }
            }
        }
        x = bonus;
        if (spec_adaptive) {
            const double step_ms = std::chrono::duration<double, std::milli>(clk::now() - t_step0).count();
            sm.adaptive_s1_ms += step_ms;
            const double inst_acc = (n_drafts > 0) ? (static_cast<double>(r) / static_cast<double>(n_drafts)) : 0.0;
            ema_acc = (sm.steps == 1u) ? inst_acc : (0.65 * ema_acc + 0.35 * inst_acc);
            // Early-only latch window: check strictly during the first 8 steps (sm.steps <= 8)
            if (sm.steps >= 3u && sm.steps <= 8u && ema_acc < 0.60) {
                latched_off = true;
            }
        }
    }
    const auto t1 = clk::now();
    sm.decode_ms = std::chrono::duration<double, std::milli>(t1 - t_dec0).count();
    sm.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const auto ecs = vk_model.expert_cache_stats();
    sm.hits = ecs.hits;
    sm.misses = ecs.misses;
    sm.mtp_prof = vk_model.mtp_profile_stats();
    return sm;
}

bool verify_batch_parity(VkQwen4Model& vk_model, const std::vector<int32_t>& ids, int n) {
    // Warm up expert cache on ids once so Pass 1/Pass 2 start identically, then snapshot post-prefill state.
    vk_model.reset_state();
    std::vector<float> logits;
    vk_model.forward_prefill(ids, true, &logits, nullptr);
    if (vk_model.mtp_available()) {
        vk_model.snapshot_state();
    }

    std::vector<int32_t> toks;
    std::vector<std::vector<float>> seq_logits;  // seq_logits[i] predicts toks[i]
    for (int i = 0; i < n; ++i) {
        const int32_t t = argmax_restricted(logits, nullptr);
        toks.push_back(t);
        seq_logits.push_back(logits);
        vk_model.forward_token(t, true, &logits);
    }

    if (vk_model.mtp_available()) {
        vk_model.restore_state();
    } else {
        vk_model.reset_state();
        std::vector<float> l2;
        vk_model.forward_prefill(ids, true, &l2, nullptr);
    }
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

std::vector<int32_t> build_repo_token_stream(const Tokenizer& tok, size_t target_len) {
    namespace fs = std::filesystem;
    fs::path repo_root = fs::current_path();
    if (!fs::exists(repo_root / "include" / "qwen4" / "vk_ctx.hpp")) {
        const fs::path alt = fs::path(QWEN4_DEFAULT_SHADER_DIR).parent_path().parent_path();
        if (fs::exists(alt / "include" / "qwen4" / "vk_ctx.hpp")) {
            repo_root = alt;
        } else {
            const fs::path alt2 = "C:\\Users\\Khalid\\Documents\\Projects\\MOELocally\\qwen4-vk";
            if (fs::exists(alt2 / "include" / "qwen4" / "vk_ctx.hpp")) repo_root = alt2;
        }
    }
    const std::vector<const char*> rel_files = {
        "include/qwen4/vk_ctx.hpp",
        "include/qwen4/vk_alloc.hpp",
        "include/qwen4/vk_expert_cache.hpp",
        "include/qwen4/vk_model.hpp",
        "src/vk_ctx.cpp",
        "src/vk_alloc.cpp",
        "src/vk_expert_cache.cpp",
        "src/cpu_moe_pool.cpp",
        "src/gguf.cpp",
        "src/tokenizer.cpp",
        "SPEC_INT4_KV.md",
    };
    std::vector<int32_t> base_ids;
    for (const char* rel : rel_files) {
        std::ifstream ifs(repo_root / rel, std::ios::binary);
        if (!ifs) continue;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::string chunk = "// File: " + std::string(rel) + "\n" + ss.str() + "\n";
        const auto ids = tok.encode(chunk, base_ids.empty());
        base_ids.insert(base_ids.end(), ids.begin(), ids.end());
        if (base_ids.size() >= std::max<size_t>(target_len, 4096u)) break;
    }
    if (base_ids.empty()) {
        throw std::runtime_error("build_repo_token_stream: no local repo source files found");
    }
    std::vector<int32_t> out;
    out.reserve(target_len);
    while (out.size() < target_len) {
        const size_t need = target_len - out.size();
        const size_t take = std::min(need, base_ids.size());
        out.insert(out.end(), base_ids.begin(), base_ids.begin() + static_cast<std::ptrdiff_t>(take));
    }
    return out;
}

double dev_local_usage_mib(const VkQwen4Model& vk_model) {
    const auto s = vk_model.memory_budget();
    uint64_t dev = 0;
    for (const auto& hh : s.heaps) {
        if ((hh.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) dev += hh.usage_bytes;
    }
    return static_cast<double>(dev) / (1024.0 * 1024.0);
}

std::pair<double, uint32_t> max_abs_diff_vec(const std::vector<float>& a, const std::vector<float>& b) {
    double md = 0.0;
    uint32_t mi = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > md) { md = d; mi = static_cast<uint32_t>(i); }
    }
    return {md, mi};
}

bool run_chunk_boundary_rollback_tests(VkQwen4Model& vk_model, const Tokenizer& tok,
                                       const std::vector<int32_t>* draft_vocab, bool trace) {
    bool ok = true;
    const auto stream = build_repo_token_stream(tok, 160);
    std::cout << "\n=== Gate 2b: Chunk-Boundary (63->64->65, 127->128->129) & Rollback Stress ===\n";

    auto test_boundary = [&](uint32_t start_pos, const char* label) -> bool {
        bool bok = true;
        std::vector<int32_t> prefix(stream.begin(), stream.begin() + start_pos);
        const int32_t t0 = stream[start_pos];
        const int32_t t1 = stream[start_pos + 1];
        const int32_t t2 = stream[start_pos + 2];
        const int32_t t1_bad = (t1 + 17) % static_cast<int32_t>(vk_model.config().vocab_size);
        const int32_t t2_bad = (t2 + 31) % static_cast<int32_t>(vk_model.config().vocab_size);

        vk_model.reset_state();
        std::vector<float> l_pre;
        vk_model.forward_prefill(prefix, true, &l_pre, nullptr, false);
        const uint32_t pos_pre = vk_model.pos();
        const uint32_t comm_pre = vk_model.committed_q_len();
        vk_model.snapshot_state();

        // Baseline: sequential forward_token across boundary
        std::vector<float> base_l0, base_l1, base_l2;
        vk_model.forward_token(t0, true, &base_l0, nullptr, false);
        vk_model.forward_token(t1, true, &base_l1, nullptr, false);
        vk_model.forward_token(t2, true, &base_l2, nullptr, false);

        // Test A: Full restore_state() after multi-row verify crosses boundary
        vk_model.restore_state();
        {
            std::vector<std::vector<float>> rl;
            std::vector<float> last;
            vk_model.forward_prefill_rows({t0, t1_bad, t2_bad}, &rl, &last, nullptr, nullptr, trace);
        }
        vk_model.restore_state();
        std::vector<float> aft_l0, aft_l1, aft_l2;
        vk_model.forward_token(t0, true, &aft_l0, nullptr, false);
        vk_model.forward_token(t1, true, &aft_l1, nullptr, false);
        vk_model.forward_token(t2, true, &aft_l2, nullptr, false);
        const auto [d0, i0] = max_abs_diff_vec(base_l0, aft_l0);
        const auto [d1, i1] = max_abs_diff_vec(base_l1, aft_l1);
        const auto [d2, i2] = max_abs_diff_vec(base_l2, aft_l2);
        const bool same_top = (argmax_restricted(base_l0, nullptr) == argmax_restricted(aft_l0, nullptr)) &&
                              (argmax_restricted(base_l1, nullptr) == argmax_restricted(aft_l1, nullptr)) &&
                              (argmax_restricted(base_l2, nullptr) == argmax_restricted(aft_l2, nullptr));
        const bool ok_a = (d0 < 1e-4) && (d1 < 1e-4) && (d2 < 1e-4) && same_top;
        std::printf("  [boundary-%s] restore_state (pos=%u comm=%u): max|dlogit|=(%.3e, %.3e, %.3e) top1=%s -> %s\n",
                    label, pos_pre, comm_pre, d0, d1, d2, same_top ? "MATCH" : "DIFF", ok_a ? "PASS" : "FAIL");
        if (!ok_a) {
            std::printf("    (max idx: %u, %u, %u)\n", i0, i1, i2);
            bok = false;
        }

        // Test B: Verify row-0 rollback (restore_verify_row(0)) after batch crosses boundary
        if (vk_model.has_verify_row_snap()) {
            vk_model.restore_state();
            std::vector<std::vector<float>> rl;
            std::vector<float> last;
            vk_model.forward_prefill_rows({t0, t1_bad, t2_bad}, &rl, &last, nullptr, nullptr, false);
            const bool r_ok = vk_model.restore_verify_row(0u, false);
            std::vector<float> rb_l1, rb_l2;
            if (r_ok) {
                vk_model.forward_token(t1, true, &rb_l1, nullptr, false);
                vk_model.forward_token(t2, true, &rb_l2, nullptr, false);
            }
            const auto [rd1, ri1] = max_abs_diff_vec(base_l1, rb_l1);
            const auto [rd2, ri2] = max_abs_diff_vec(base_l2, rb_l2);
            const bool rb_top = r_ok &&
                                (argmax_restricted(base_l1, nullptr) == argmax_restricted(rb_l1, nullptr)) &&
                                (argmax_restricted(base_l2, nullptr) == argmax_restricted(rb_l2, nullptr));
            const bool ok_b = r_ok && (rd1 < 1e-4 || (rb_top && rd1 < 5e-2)) && (rd2 < 1e-4 || (rb_top && rd2 < 5e-2)) && rb_top;
            (void)ri1; (void)ri2;
            std::printf("  [boundary-%s] restore_verify_row(0): pos=%u comm=%u max|dlogit|=(%.3e, %.3e) top1=%s -> %s\n",
                        label, vk_model.pos(), vk_model.committed_q_len(), rd1, rd2, rb_top ? "MATCH" : "DIFF",
                        ok_b ? "PASS" : "FAIL");
            if (!ok_b) bok = false;
        }

        // Test C: Host checkpoint save/load across committed boundary (pos = start_pos + 2)
        vk_model.restore_state();
        vk_model.forward_token(t0, false, nullptr);
        vk_model.forward_token(t1, false, nullptr);
        VkQwen4Model::HostCheckpoint cp;
        vk_model.save_state_to_host(cp);
        std::vector<float> cp_ref;
        vk_model.forward_token(t2, true, &cp_ref);
        vk_model.forward_token(stream[start_pos + 3], false, nullptr);
        vk_model.load_state_from_host(cp);
        std::vector<float> cp_got;
        vk_model.forward_token(t2, true, &cp_got);
        const auto [cd, ci] = max_abs_diff_vec(cp_ref, cp_got);
        const bool ok_c = (cd < 1e-4) && (argmax_restricted(cp_ref, nullptr) == argmax_restricted(cp_got, nullptr));
        (void)ci;
        std::printf("  [boundary-%s] host_checkpoint (save@%u): max|dlogit|=%.3e -> %s\n",
                    label, cp.pos, cd, ok_c ? "PASS" : "FAIL");
        if (!ok_c) bok = false;

        return bok;
    };

    ok = test_boundary(63u, "63->64->65") && ok;
    ok = test_boundary(127u, "127->128->129") && ok;

    // Test D: MTP=on (spec=2) vs MTP=off (spec=0) across both 63->64->65 and 127->128->129
    if (vk_model.mtp_available()) {
        std::vector<int32_t> pr(stream.begin(), stream.begin() + 60);
        // Warm expert cache once so prefill MoE paths are identical
        vk_model.reset_state();
        vk_model.forward_prefill(pr, false, nullptr, nullptr);
        const auto base = run_spec_pass(vk_model, tok, pr, 0, 80, draft_vocab, 128, false, false, 0.0f, false);
        const auto mtp2 = run_spec_pass(vk_model, tok, pr, 2, 80, draft_vocab, 128, false, false, 0.0f, false);
        const bool same = (base.tokens == mtp2.tokens);
        std::printf("  [boundary-mtp] 60->140 tok (spec=0 vs spec=2): accepted=%llu/%llu identical=%s -> %s\n",
                    static_cast<unsigned long long>(mtp2.accepted),
                    static_cast<unsigned long long>(mtp2.drafts),
                    same ? "YES" : "NO", same ? "PASS" : "FAIL");
        if (!same) ok = false;
    } else {
        std::printf("  [boundary-mtp] SKIP (MTP disabled)\n");
    }
    // Test E (B1 regression): forward_mtp_token(..., compute_logits=true) crossing 62->63->64->65
    // must NOT flush unverified draft tokens mid-draft.
    if (vk_model.mtp_available()) {
        std::vector<int32_t> pr63(stream.begin(), stream.begin() + 63);
        vk_model.reset_state();
        vk_model.forward_prefill(pr63, true, nullptr, nullptr, false);
        std::vector<int32_t> wu_ids(stream.begin() + 1, stream.begin() + 63);
        std::vector<VkDeviceAddress> wu_seeds;
        wu_seeds.reserve(wu_ids.size());
        for (uint32_t j = 0u; j < wu_ids.size(); ++j) {
            wu_seeds.push_back(vk_model.prefill_row_addr(j));
        }
        vk_model.catchup_mtp_batch(wu_ids.data(), wu_seeds.data(), static_cast<uint32_t>(wu_ids.size()), false);
        const uint32_t mtp_pos0 = vk_model.mtp_pos();
        const uint32_t mtp_comm0 = vk_model.mtp_committed_q_len();
        vk_model.copy_prefill_row_to_seed(62u);
        vk_model.snapshot_state();

        std::vector<float> base_mtp_l, tmp_l, aft_mtp_l;
        vk_model.forward_mtp_token(stream[63], vk_model.mtp_seed_addr(), true, &base_mtp_l, nullptr);
        vk_model.restore_state();

        const int32_t vmod = static_cast<int32_t>(vk_model.config().vocab_size);
        const int32_t bad1 = (stream[64] + 17) % vmod;
        const int32_t bad2 = (stream[65] + 31) % vmod;
        bool comm_stay0 = (mtp_pos0 == 62u) && (mtp_comm0 == 0u);
        vk_model.forward_mtp_token(stream[63], vk_model.mtp_seed_addr(), true, &tmp_l, nullptr);
        comm_stay0 = comm_stay0 && (vk_model.mtp_committed_q_len() == 0u);
        vk_model.forward_mtp_token(bad1, vk_model.scratch_R_addr(), true, &tmp_l, nullptr);
        comm_stay0 = comm_stay0 && (vk_model.mtp_committed_q_len() == 0u);
        vk_model.forward_mtp_token(bad2, vk_model.scratch_R_addr(), true, &tmp_l, nullptr);
        comm_stay0 = comm_stay0 && (vk_model.mtp_committed_q_len() == 0u) && (vk_model.mtp_pos() == 65u);

        vk_model.restore_state();
        vk_model.forward_mtp_token(stream[63], vk_model.mtp_seed_addr(), true, &aft_mtp_l, nullptr);
        const auto [md, mi] = max_abs_diff_vec(base_mtp_l, aft_mtp_l);
        (void)mi;
        const bool ok_e = comm_stay0 && (md < 1e-6);
        std::printf("  [boundary-b1-mtp-draft] 62->65: mtp_comm_stay0=%s max|dlogit|=%.3e -> %s\n",
                    comm_stay0 ? "YES" : "NO", md, ok_e ? "PASS" : "FAIL");
        if (!ok_e) ok = false;
    } else {
        std::printf("  [boundary-b1-mtp-draft] SKIP (MTP disabled)\n");
    }

    // Test F (B2 regression): forward_prefill_rows fallback (B=5, row_logits==nullptr, row_argmax_out!=nullptr)
    // crossing 62->67 must keep committed_q_len==0 and populate row_argmax_out[0..4].
    {
        std::vector<int32_t> pr62(stream.begin(), stream.begin() + 62);
        vk_model.reset_state();
        vk_model.forward_prefill(pr62, true, nullptr, nullptr, false);
        const bool pre_ok = (vk_model.pos() == 62u) && (vk_model.committed_q_len() == 0u);
        vk_model.snapshot_state();

        std::vector<float> base_l0, base_l1, base_l2;
        vk_model.forward_token(stream[62], true, &base_l0, nullptr, false);
        vk_model.forward_token(stream[63], true, &base_l1, nullptr, false);
        vk_model.forward_token(stream[64], true, &base_l2, nullptr, false);

        vk_model.restore_state();
        const int32_t vmod = static_cast<int32_t>(vk_model.config().vocab_size);
        std::vector<int32_t> verify5 = {
            stream[62],
            (stream[63] + 17) % vmod,
            (stream[64] + 31) % vmod,
            (stream[65] + 47) % vmod,
            (stream[66] + 61) % vmod,
        };
        std::vector<int32_t> argmax_out;
        vk_model.forward_prefill_rows(verify5, nullptr, nullptr, nullptr, &argmax_out, false);
        const bool comm_stay0 = pre_ok && (vk_model.pos() == 67u) && (vk_model.committed_q_len() == 0u);
        const bool row0_top1 = (!argmax_out.empty()) && (argmax_out[0] == argmax_restricted(base_l0, nullptr));

        vk_model.restore_state();
        std::vector<float> aft_l0, aft_l1, aft_l2;
        vk_model.forward_token(stream[62], true, &aft_l0, nullptr, false);
        vk_model.forward_token(stream[63], true, &aft_l1, nullptr, false);
        vk_model.forward_token(stream[64], true, &aft_l2, nullptr, false);
        const auto [d0, i0] = max_abs_diff_vec(base_l0, aft_l0);
        const auto [d1, i1] = max_abs_diff_vec(base_l1, aft_l1);
        const auto [d2, i2] = max_abs_diff_vec(base_l2, aft_l2);
        (void)i0; (void)i1; (void)i2;
        const bool same_top = (argmax_restricted(base_l0, nullptr) == argmax_restricted(aft_l0, nullptr)) &&
                              (argmax_restricted(base_l1, nullptr) == argmax_restricted(aft_l1, nullptr)) &&
                              (argmax_restricted(base_l2, nullptr) == argmax_restricted(aft_l2, nullptr));
        const bool ok_f = comm_stay0 && (argmax_out.size() == 5u) && row0_top1 &&
                          (d0 < 1e-4) && (d1 < 1e-4) && (d2 < 1e-4) && same_top;
        std::printf("  [boundary-b2-pf-rows-b5] 62->67: comm_stay0=%s argmax_sz=%zu row0_top1=%s max|dlogit|=(%.3e, %.3e, %.3e) -> %s\n",
                    comm_stay0 ? "YES" : "NO", argmax_out.size(), row0_top1 ? "MATCH" : "DIFF",
                    d0, d1, d2, ok_f ? "PASS" : "FAIL");
        if (!ok_f) ok = false;
    }
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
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
        bool profile_timestamps = false;
        bool cpu_compare = true;
        bool spec_mode = false;
        int spec = 0;
        float spec_min_p = -1.0f;
        uint32_t max_new = 64;
        uint32_t mtp_window = 128;
        std::string draft_vocab_path;
        bool mtp_check = false;
        bool warmup = false;
        bool verify_parity = false;
        bool exact_rows = false;
        bool use_ngram = false;
        bool gemv_parity = false;
        bool graphics_queue = (std::getenv("QWEN4_VK_GRAPHICS_QUEUE") != nullptr);
        KvCacheMode kv_mode = KvCacheMode::Int8G8;
        if (const char* env_kv = std::getenv("QWEN4_KV_CACHE")) {
            if (*env_kv) kv_mode = parse_kv_mode(env_kv);
        }
        bool int4_kv_check = false;
        uint32_t niah_len = 0;
        std::string ppl_file;
        uint32_t ppl_tokens = 512;
        uint32_t kv_bench_len = 0;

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
            } else if (arg == "--profile-timestamps") {
                profile_timestamps = true;
            } else if (arg == "--no-cpu-compare") {
                cpu_compare = false;
            } else if (arg == "--spec" && i + 1 < argc) {
                spec = std::stoi(argv[++i]);
                spec_mode = true;
            } else if (arg == "--spec-min-p" && i + 1 < argc) {
                spec_min_p = std::stof(argv[++i]);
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
            } else if (arg == "--ngram") {
                use_ngram = true;
            } else if (arg == "--gemv-parity") {
                gemv_parity = true;
            } else if (arg == "--graphics-queue") {
                graphics_queue = true;
            } else if (arg == "--kv-cache" && i + 1 < argc) {
                kv_mode = parse_kv_mode(argv[++i]);
            } else if (arg == "--int4-kv-check") {
                int4_kv_check = true;
            } else if (arg == "--niah" && i + 1 < argc) {
                niah_len = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--ppl-file" && i + 1 < argc) {
                ppl_file = argv[++i];
            } else if (arg == "--ppl-tokens" && i + 1 < argc) {
                ppl_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--kv-bench" && i + 1 < argc) {
                kv_bench_len = static_cast<uint32_t>(std::stoul(argv[++i]));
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

        const float resolved_spec_min_p = (spec_min_p >= 0.0f) ? spec_min_p : (spec >= 3 ? 0.5f : 0.0f);
        const bool enable_mtp = (spec > 0 || mtp_check || verify_parity || int4_kv_check);

        VkContextConfig vcfg;
        vcfg.enable_validation = validation;
        vcfg.prefer_dedicated_compute = !graphics_queue;
        VkContext ctx(vcfg);

        VkQwen4Model vk_model = VkQwen4Model::load(ctx, arch, shader_dir, max_seq, cache_mib, enable_mtp, kv_mode);
        vk_model.set_moe_exec_mode(moe_mode);
        vk_model.set_profile_timestamps(profile_timestamps);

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
        std::cout << "KV Cache           : mode=" << kv_cache_mode_name(vk_model.kv_cache_mode())
                  << " offload=" << (vk_model.kv_offload_enabled() ? "ON" : "OFF")
                  << " vram_fixed=" << fmt_mib(vk_model.kv_vram_fixed_bytes())
                  << " vram_res=" << fmt_mib(vk_model.kv_reserve_bytes())
                  << " host=" << fmt_mib(vk_model.kv_host_bytes())
                  << " pages=" << vk_model.allocated_kv_pages() << "/" << vk_model.max_kv_pages() << "\n";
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

        if (int4_kv_check) {
            std::vector<int32_t> vocab;
            if (!draft_vocab_path.empty()) {
                vocab = load_draft_vocab_file(draft_vocab_path);
                vk_model.set_draft_vocab(vocab);
            }
            std::cout << "\n=== Gate 2: int4_asym KV Check (mode=" << kv_cache_mode_name(vk_model.kv_cache_mode())
                      << ", offload=" << (vk_model.kv_offload_enabled() ? "ON" : "OFF") << ") ===\n";
            bool ok = vk_model.verify_int4_kv_single_layer(trace);
            ok = run_chunk_boundary_rollback_tests(vk_model, tok, vocab.empty() ? nullptr : &vocab, trace) && ok;
            if (validation) {
                const uint64_t verr = ctx.validation_errors();
                const uint64_t vwarn = ctx.validation_warnings();
                std::printf("[validation] errors=%llu warnings=%llu\n",
                            static_cast<unsigned long long>(verr),
                            static_cast<unsigned long long>(vwarn));
                ok = ok && (verr == 0) && (vwarn == 0);
            }
            std::printf("[int4-kv-check] %s\n", ok ? "PASS" : "FAIL");
            return ok ? 0 : 1;
        }

        if (niah_len > 0) {
            const std::string needle = "7391548";
            const std::string needle_txt = "\nThe secret passkey is " + needle + ". Remember the passkey " + needle + ".\n";
            const std::string q_txt = "\nQuestion: What is the 7-digit secret passkey mentioned above?\nAnswer: The secret passkey is";
            const auto needle_ids = tok.encode(needle_txt, false);
            const auto q_ids = tok.encode(q_txt, false);
            if (niah_len <= needle_ids.size() + q_ids.size() + 16u) {
                throw std::runtime_error("--niah length too small");
            }
            const size_t hay_len = niah_len - needle_ids.size() - q_ids.size();
            const auto hay = build_repo_token_stream(tok, hay_len);
            std::vector<int32_t> prompt;
            prompt.reserve(niah_len);
            const size_t ins = hay_len / 2u;
            prompt.insert(prompt.end(), hay.begin(), hay.begin() + static_cast<std::ptrdiff_t>(ins));
            prompt.insert(prompt.end(), needle_ids.begin(), needle_ids.end());
            prompt.insert(prompt.end(), hay.begin() + static_cast<std::ptrdiff_t>(ins), hay.end());
            prompt.insert(prompt.end(), q_ids.begin(), q_ids.end());

            vk_model.reset_state();
            vk_model.reset_expert_cache_stats();
            std::vector<float> logits;
            VkPrefillTimings pft{};
            const auto tp0 = clk::now();
            vk_model.forward_prefill(prompt, true, &logits, &pft, false);
            const double pf_ms = std::chrono::duration<double, std::milli>(clk::now() - tp0).count();

            const uint32_t gen_n = (decode_tokens > 0) ? decode_tokens : 24u;
            std::string gen;
            double dec_ms = 0.0;
            uint64_t dh = 0, dm = 0;
            const auto ecs0 = vk_model.expert_cache_stats();
            vk_model.set_profile_timestamps(true);
            vk_model.reset_qsa_timing_accum();
            for (uint32_t d = 0; d < gen_n; ++d) {
                const int32_t nid = argmax_restricted(logits, nullptr);
                gen += tok.decode_token(nid);
                if (d + 1 < gen_n) {
                    VkForwardTimings ft{};
                    const auto td0 = clk::now();
                    vk_model.forward_token(nid, true, &logits, &ft, false);
                    dec_ms += std::chrono::duration<double, std::milli>(clk::now() - td0).count();
                    dh += ft.moe_hits;
                    dm += ft.moe_misses;
                }
            }
            const double qsa_us = vk_model.last_qsa_attn_us_per_layer();
            const bool found = (gen.find(needle) != std::string::npos);
            const double pf_tps = pf_ms > 0.0 ? (1000.0 * prompt.size() / pf_ms) : 0.0;
            const double dec_tps = (gen_n > 1 && dec_ms > 0.0) ? (1000.0 * (gen_n - 1) / dec_ms) : 0.0;
            const double hit_pct = (dh + dm) ? (100.0 * static_cast<double>(dh) / static_cast<double>(dh + dm)) : 0.0;
            std::printf("[niah] len=%zu kv=%s offload=%d exact_match=%s needle=%s\n",
                        prompt.size(), kv_cache_mode_name(vk_model.kv_cache_mode()),
                        vk_model.kv_offload_enabled() ? 1 : 0, found ? "PASS" : "FAIL", needle.c_str());
            std::printf("       prefill=%.1f ms (%.2f tok/s) decode=%.2f tok/s qsa_attn=%.2f us/layer "
                        "hit=%.1f%% ec_budget=%.2f MiB (%u slots/l) DEVICE_LOCAL=%.2f MiB kv_vram=%.2f MiB kv_host=%.2f MiB\n",
                        pf_ms, pf_tps, dec_tps, qsa_us, hit_pct,
                        static_cast<double>(ecs0.cache_bytes_reserved) / (1024.0 * 1024.0), ecs0.slots_per_layer,
                        dev_local_usage_mib(vk_model),
                        static_cast<double>(vk_model.kv_vram_fixed_bytes()) / (1024.0 * 1024.0),
                        static_cast<double>(vk_model.kv_host_bytes()) / (1024.0 * 1024.0));
            std::printf("       output=\"%s\"\n", escape_printable(gen).c_str());
            if (validation) {
                std::printf("[validation] errors=%llu warnings=%llu\n",
                            (unsigned long long)ctx.validation_errors(),
                            (unsigned long long)ctx.validation_warnings());
                if (ctx.validation_errors() || ctx.validation_warnings()) return 1;
            }
            return found ? 0 : 1;
        }

        if (!ppl_file.empty()) {
            std::ifstream ifs(ppl_file, std::ios::binary);
            if (!ifs) throw std::runtime_error("Failed to open --ppl-file: " + ppl_file);
            std::ostringstream ss;
            ss << ifs.rdbuf();
            auto ids = tok.encode(ss.str(), true);
            if (ids.size() < 4u) throw std::runtime_error("--ppl-file yielded < 4 tokens");
            if (ids.size() > ppl_tokens) ids.resize(ppl_tokens);

            vk_model.reset_state();
            vk_model.reset_expert_cache_stats();
            std::vector<float> logits;
            double nll_sum = 0.0;
            size_t n_pred = 0;
            double tot_ms = 0.0;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                VkForwardTimings ft{};
                vk_model.forward_token(ids[i], true, &logits, &ft, false);
                tot_ms += ft.total_ms;
                const int32_t target = ids[i + 1];
                float mx = logits[0];
                for (float v : logits) if (v > mx) mx = v;
                double ex = 0.0;
                for (float v : logits) ex += std::exp(static_cast<double>(v - mx));
                const double log_p = static_cast<double>(logits[static_cast<size_t>(target)] - mx) - std::log(ex);
                nll_sum -= log_p;
                ++n_pred;
            }
            const double mean_nll = nll_sum / static_cast<double>(n_pred);
            const double ppl = std::exp(mean_nll);
            std::string cont;
            for (int d = 0; d < 48; ++d) {
                const int32_t nid = argmax_restricted(logits, nullptr);
                cont += tok.decode_token(nid);
                if (d + 1 < 48) vk_model.forward_token(nid, true, &logits, nullptr, false);
            }
            std::printf("[ppl] file=%s tokens=%zu kv=%s mean_nll=%.6f ppl=%.4f eval_ms=%.1f\n",
                        ppl_file.c_str(), ids.size(), kv_cache_mode_name(vk_model.kv_cache_mode()),
                        mean_nll, ppl, tot_ms);
            std::printf("      cont=\"%s\"\n", escape_printable(cont).c_str());
            return 0;
        }

        if (kv_bench_len > 0) {
            std::vector<int32_t> vocab;
            if (!draft_vocab_path.empty()) {
                vocab = load_draft_vocab_file(draft_vocab_path);
                vk_model.set_draft_vocab(vocab);
            }
            const std::vector<int32_t>* vocab_p = vocab.empty() ? nullptr : &vocab;
            const uint32_t gen_n = (decode_tokens > 0) ? decode_tokens : 128u;
            const auto prompt = build_repo_token_stream(tok, kv_bench_len);

            // Warm cache lightly only on spec=0/on? Run clean single cold+prefill -> 128 tok decode matching server behavior
            if (spec == 0) {
                vk_model.reset_state();
                vk_model.reset_expert_cache_stats();
                vk_model.set_profile_timestamps(false);
                std::vector<float> logits;
                VkPrefillTimings pft{};
                const auto tp0 = clk::now();
                vk_model.forward_prefill(prompt, true, &logits, &pft, false);
                const double pf_ms = std::chrono::duration<double, std::milli>(clk::now() - tp0).count();

                std::vector<double> step_ms;
                step_ms.reserve(gen_n);
                uint64_t dh = 0, dm = 0;
                double dec_ms_tot = 0.0;
                const uint32_t prof_start = (gen_n > 8u) ? (gen_n - 8u) : 0u;
                for (uint32_t d = 0; d < gen_n; ++d) {
                    if (d == prof_start) {
                        vk_model.reset_qsa_timing_accum();
                        vk_model.set_profile_timestamps(true);
                    }
                    const int32_t nid = argmax_restricted(logits, nullptr);
                    VkForwardTimings ft{};
                    const auto td0 = clk::now();
                    vk_model.forward_token(nid, true, &logits, &ft, false);
                    const double dt = std::chrono::duration<double, std::milli>(clk::now() - td0).count();
                    if (d < prof_start) step_ms.push_back(dt);
                    dec_ms_tot += dt;
                    dh += ft.moe_hits;
                    dm += ft.moe_misses;
                }
                const double qsa_us = vk_model.last_qsa_attn_us_per_layer();
                vk_model.set_profile_timestamps(false);
                std::sort(step_ms.begin(), step_ms.end());
                const double med_ms = step_ms.empty() ? (dec_ms_tot / gen_n) : step_ms[step_ms.size() / 2u];
                const double med_tps = med_ms > 0.0 ? (1000.0 / med_ms) : 0.0;
                const double avg_tps = dec_ms_tot > 0.0 ? (1000.0 * gen_n / dec_ms_tot) : 0.0;
                const double pf_tps = pf_ms > 0.0 ? (1000.0 * prompt.size() / pf_ms) : 0.0;
                const double hit_pct = (dh + dm) ? (100.0 * static_cast<double>(dh) / static_cast<double>(dh + dm)) : 0.0;
                const auto ecs_now = vk_model.expert_cache_stats();
                std::printf("[kv-bench] len=%u kv=%s offload=%d spec=0 gen=%u pf_tok_s=%.2f pf_ms=%.1f "
                            "dec_med_tok_s=%.2f dec_avg_tok_s=%.2f qsa_attn_us=%.2f mtp_acc=n/a "
                            "ec_hit=%.2f%% ec_mib=%.2f ec_slots=%u/l "
                            "DEVICE_LOCAL=%.2f MiB kv_vram=%.2f MiB kv_host=%.2f MiB kv_pages=%u/%u\n",
                            kv_bench_len, kv_cache_mode_name(vk_model.kv_cache_mode()),
                            vk_model.kv_offload_enabled() ? 1 : 0, gen_n, pf_tps, pf_ms,
                            med_tps, avg_tps, qsa_us, hit_pct,
                            static_cast<double>(ecs_now.cache_bytes_reserved) / (1024.0 * 1024.0),
                            ecs_now.slots_per_layer,
                            dev_local_usage_mib(vk_model),
                            static_cast<double>(vk_model.kv_vram_fixed_bytes()) / (1024.0 * 1024.0),
                            static_cast<double>(vk_model.kv_host_bytes()) / (1024.0 * 1024.0),
                            vk_model.allocated_kv_pages(), vk_model.max_kv_pages());
            } else {
                vk_model.set_profile_timestamps(false);
                const auto sm = run_spec_pass(vk_model, tok, prompt, spec, gen_n, vocab_p, mtp_window,
                                              false, false, resolved_spec_min_p, false);
                const double pf_tps = sm.prefill_ms > 0.0 ? (1000.0 * prompt.size() / sm.prefill_ms) : 0.0;
                const double dec_tps = sm.decode_ms > 0.0 ? (1000.0 * sm.tokens.size() / sm.decode_ms) : 0.0;
                const double acc_pct = sm.drafts ? (100.0 * static_cast<double>(sm.accepted) / static_cast<double>(sm.drafts)) : 0.0;
                const double hit_pct = (sm.hits + sm.misses) ? (100.0 * static_cast<double>(sm.hits) / static_cast<double>(sm.hits + sm.misses)) : 0.0;
                const auto ecs_now = vk_model.expert_cache_stats();
                // Single traced forward_token after decode for QSA_Dec attention µs/layer
                vk_model.reset_qsa_timing_accum();
                vk_model.set_profile_timestamps(true);
                vk_model.forward_token(sm.tokens.back(), false, nullptr, nullptr, false);
                const double qsa_us = vk_model.last_qsa_attn_us_per_layer();
                vk_model.set_profile_timestamps(false);
                std::printf("[kv-bench] len=%u kv=%s offload=%d spec=%d gen=%zu pf_tok_s=%.2f pf_ms=%.1f "
                            "dec_med_tok_s=%.2f dec_avg_tok_s=%.2f qsa_attn_us=%.2f mtp_acc=%.2f%% (%llu/%llu) "
                            "ec_hit=%.2f%% ec_mib=%.2f ec_slots=%u/l "
                            "DEVICE_LOCAL=%.2f MiB kv_vram=%.2f MiB kv_host=%.2f MiB kv_pages=%u/%u\n",
                            kv_bench_len, kv_cache_mode_name(vk_model.kv_cache_mode()),
                            vk_model.kv_offload_enabled() ? 1 : 0, spec, sm.tokens.size(), pf_tps, sm.prefill_ms,
                            dec_tps, dec_tps, qsa_us, acc_pct,
                            static_cast<unsigned long long>(sm.accepted),
                            static_cast<unsigned long long>(sm.drafts),
                            hit_pct,
                            static_cast<double>(ecs_now.cache_bytes_reserved) / (1024.0 * 1024.0),
                            ecs_now.slots_per_layer,
                            dev_local_usage_mib(vk_model),
                            static_cast<double>(vk_model.kv_vram_fixed_bytes()) / (1024.0 * 1024.0),
                            static_cast<double>(vk_model.kv_host_bytes()) / (1024.0 * 1024.0),
                            vk_model.allocated_kv_pages(), vk_model.max_kv_pages());
            }
            if (validation) {
                std::printf("[validation] errors=%llu warnings=%llu\n",
                            (unsigned long long)ctx.validation_errors(),
                            (unsigned long long)ctx.validation_warnings());
                if (ctx.validation_errors() || ctx.validation_warnings()) return 1;
            }
            return 0;
        }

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
            const bool ok4 = verify_batch_parity(vk_model, ids, 4);
            const bool ok8 = verify_batch_parity(vk_model, ids, 8);
            return (ok4 && ok8) ? 0 : 1;
        }

        if ((spec_mode && (spec > 0 || !coding_bench)) || mtp_check) {
            if (!vk_model.mtp_available() && (spec > 0 || mtp_check)) {
                std::cerr << "MTP head not available in this GGUF\n";
                return 1;
            }
            std::vector<int32_t> vocab;
            if (!draft_vocab_path.empty()) {
                vocab = load_draft_vocab_file(draft_vocab_path);
                vk_model.set_draft_vocab(vocab);
            }
            const std::vector<int32_t>* vocab_p = vocab.empty() ? nullptr : &vocab;
            const uint32_t spec_gen_n = (coding_bench && decode_tokens > 0) ? decode_tokens : max_new;

            auto dev_local_mib = [&]() {
                const auto s = vk_model.memory_budget();
                uint64_t dev = 0;
                for (const auto& hh : s.heaps) {
                    if ((hh.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) dev += hh.usage_bytes;
                }
                return static_cast<double>(dev) / (1024.0 * 1024.0);
            };

            auto run_one = [&](const std::string& pr, int sp, bool tr = false) {
                const auto ids = tok.encode(pr, true);
                return run_spec_pass(vk_model, tok, ids, sp, spec_gen_n, vocab_p, mtp_window,
                                     exact_rows, use_ngram, resolved_spec_min_p, tr);
            };
            auto report = [&](int sp, const SpecMetrics& r) {
                const double acc = r.drafts ? 100.0 * static_cast<double>(r.accepted) / static_cast<double>(r.drafts) : 0.0;
                const double dec_ms = (r.decode_ms > 0.0) ? r.decode_ms : std::max(0.0, r.total_ms - r.prefill_ms - r.mtp_wu_ms);
                const double tps = dec_ms > 0 ? 1000.0 * static_cast<double>(r.tokens.size()) / dec_ms : 0.0;
                const double hit = (r.hits + r.misses) ? 100.0 * static_cast<double>(r.hits) / static_cast<double>(r.hits + r.misses) : 0.0;
                std::printf("[spec=%d] tokens=%zu drafts=%llu accepted=%llu (%.1f%%) tok/step=%.2f "
                            "decode_tok_s=%.2f prefill=%.1f ms mtp_wu=%.1f ms(%ut) decode=%.1f ms "
                            "(draft=%.1f verify=%.1f replay=%.1f) verify_tok=%llu replay_tok=%llu "
                            "cache_hit=%.1f%% min_p=%.2f draft_vocab=%zu DEVICE_LOCAL=%.2f MiB\n",
                            sp, r.tokens.size(),
                            static_cast<unsigned long long>(r.drafts),
                            static_cast<unsigned long long>(r.accepted), acc,
                            r.steps ? static_cast<double>(r.tokens.size()) / static_cast<double>(r.steps) : 0.0,
                            tps, r.prefill_ms, r.mtp_wu_ms, r.mtp_wu_toks, dec_ms, r.draft_ms, r.verify_ms, r.replay_ms,
                            static_cast<unsigned long long>(r.verify_tokens),
                            static_cast<unsigned long long>(r.replay_tokens),
                            hit, resolved_spec_min_p, vocab.size(), dev_local_mib());
                std::string spec_text;
                for (int32_t tid : r.tokens) spec_text += tok.decode_token(tid);
                const std::string gsha = sha256_hex(spec_text.data(), spec_text.size());
                std::printf("         verify breakdown: gpu_dense=%.1f ms gpu_moe=%.1f ms (gu=%.1f dn=%.1f) cpu_moe=%.1f ms draft_head=%.1f ms greedy_sha=%s\n",
                            r.verify_gpu_dense_ms, r.verify_gpu_moe_ms, r.verify_gpu_moe_gu_ms, r.verify_gpu_moe_dn_ms,
                            r.verify_cpu_moe_ms, r.draft_head_ms, gsha.substr(0, 16).c_str());
                if (sp > 0 && r.steps > 0) {
                    const double v_hit = (r.verify_hits + r.verify_misses)
                        ? 100.0 * static_cast<double>(r.verify_hits) / static_cast<double>(r.verify_hits + r.verify_misses) : 0.0;
                    const double uniq_per_layer = static_cast<double>(r.verify_unique_experts) / (40.0 * static_cast<double>(r.steps));
                    const double miss_per_step = static_cast<double>(r.verify_misses) / static_cast<double>(r.steps);
                    const double b40_hit = (r.mtp_prof.blk40_hits + r.mtp_prof.blk40_misses)
                        ? 100.0 * static_cast<double>(r.mtp_prof.blk40_hits) / static_cast<double>(r.mtp_prof.blk40_hits + r.mtp_prof.blk40_misses) : 0.0;
                    std::printf("         outside-verify: steps=%llu copy_seed=%.1f ms snapshot=%.1f ms catchup=%.1f ms argmax=%.1f ms | uniq_exp/layer=%.2f v_hit=%.1f%% miss/step=%.1f\n",
                                static_cast<unsigned long long>(r.steps),
                                r.copy_seed_ms, r.snapshot_ms, r.catchup_ms, r.argmax_ms,
                                uniq_per_layer, v_hit, miss_per_step);
                    const auto ecs_now = vk_model.expert_cache_stats();
                    const uint32_t b40_slots = (ecs_now.total_slots > 40u * ecs_now.slots_per_layer)
                        ? (ecs_now.total_slots - 40u * ecs_now.slots_per_layer) : 0u;
                    std::printf("         blk40 detail: slots=%u draft_tok=%llu (trunk=%.1f moe=%.1f lm=%.1f) catchup_tok=%llu (restore=%.1f trunk=%.1f moe=%.1f) b40_hit=%.1f%% (%llu/%llu)\n",
                                b40_slots,
                                static_cast<unsigned long long>(r.mtp_prof.draft_tokens),
                                r.mtp_prof.draft_trunk_ms, r.mtp_prof.draft_moe_ms, r.mtp_prof.draft_lm_ms,
                                static_cast<unsigned long long>(r.mtp_prof.catchup_tokens),
                                r.mtp_prof.catchup_restore_ms, r.mtp_prof.catchup_trunk_ms, r.mtp_prof.catchup_moe_ms,
                                b40_hit,
                                static_cast<unsigned long long>(r.mtp_prof.blk40_hits),
                                static_cast<unsigned long long>(r.mtp_prof.blk40_hits + r.mtp_prof.blk40_misses));
                    if (r.adaptive_enabled) {
                        const double avg_s1 = r.steps ? (r.adaptive_s1_ms / static_cast<double>(r.steps)) : 0.0;
                        const double avg_s0 = r.adaptive_s0_steps ? (r.adaptive_s0_ms / static_cast<double>(r.adaptive_s0_steps)) : 0.0;
                        const double avg_s0m = r.adaptive_s0_steps ? (static_cast<double>(r.adaptive_s0_misses) / static_cast<double>(r.adaptive_s0_steps)) : 0.0;
                        const double m_f16 = r.adaptive_s0_first16_n ? (static_cast<double>(r.adaptive_s0_first16_misses) / static_cast<double>(r.adaptive_s0_first16_n)) : 0.0;
                        const double m_rst = r.adaptive_s0_rest_n ? (static_cast<double>(r.adaptive_s0_rest_misses) / static_cast<double>(r.adaptive_s0_rest_n)) : 0.0;
                        std::printf("         adaptive(mode=A-early8): s1_steps=%llu s0_steps=%llu avg_s1=%.2f avg_s0=%.2f s0_miss=%.1f (first16=%.1f rest=%.1f)\n",
                                    static_cast<unsigned long long>(r.steps),
                                    static_cast<unsigned long long>(r.adaptive_s0_steps),
                                    avg_s1, avg_s0, avg_s0m, m_f16, m_rst);
                    }
                }
                std::fflush(stdout);
            };

            bool ok = true;
            if (mtp_check) {
                const std::vector<std::pair<std::string, std::string>> mtp_prompts = {
                    {"short", "The capital of France is"},
                    {"coding", default_coding_prompt()},
                };
                for (const auto& [name, pr] : mtp_prompts) {
                    // Warm expert cache once on the prompt so forward_prefill executes identical
                    // GPU/CPU MoE paths across spec=0, spec=2, and spec=3.
                    {
                        vk_model.reset_state();
                        vk_model.forward_prefill(tok.encode(pr, true), false, nullptr, nullptr);
                    }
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
                if (coding_bench) {
                    vk_model.reset_expert_cache();
                    std::printf("=== Coding Speculative Cold Pass ===\n");
                    const auto cold = run_one(default_coding_prompt(), spec);
                    report(spec, cold);
                    std::printf("=== Coding Speculative Warm Pass ===\n");
                    const auto warm = run_one(default_coding_prompt(), spec);
                    report(spec, warm);
                } else {
                    const std::string& spec_prompt = prompts.empty() ? default_coding_prompt() : prompts.back();
                    if (warmup) (void) run_one(spec_prompt, spec, false);
                    const auto r = run_one(spec_prompt, spec, trace);
                    report(spec, r);
                }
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
                need_warm_logits ? &warm_logits : nullptr, trace);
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
                          << "    Greedy Sample     : \"" << escape_printable(pm.generated_text) << "\"\n"
                          << "    Greedy SHA-256    : " << sha256_hex(pm.generated_text.data(), pm.generated_text.size()) << "\n";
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
            if (cs.slots_per_layer != 83u || cs.total_slots != 3320u) {
                std::cerr << "FAIL: Cache slots (" << cs.total_slots << ") must remain 3320 (83/layer)!\n";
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

            if (cs.slots_per_layer != 83u || cs.total_slots != 3320u) {
                std::cerr << "FAIL: Cache slots (" << cs.total_slots << ") must remain 3320 (83/layer)!\n";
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
