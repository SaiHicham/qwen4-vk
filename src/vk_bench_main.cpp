#include "qwen4/cpu_moe_pool.hpp"
#include "qwen4/gguf.hpp"
#include "qwen4/quant.hpp"
#include "qwen4/vk_alloc.hpp"
#include "qwen4/vk_ctx.hpp"
#include "qwen4/vk_iq_luts.hpp"

#include <chrono>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef QWEN4_DEFAULT_SHADER_DIR
#define QWEN4_DEFAULT_SHADER_DIR "shaders"
#endif

namespace {

using namespace qwen4;

struct GemvPushConstants {
    uint64_t a_ptr = 0;
    uint64_t x_ptr = 0;
    uint64_t y_ptr = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t flags = 0;
    uint32_t batch_m = 1;
    uint32_t in_stride = 0;
    uint32_t out_stride = 0;
};
static_assert(sizeof(GemvPushConstants) == 48, "PushConstant struct size mismatch");

struct IqMoePushConstants {
    uint64_t a_ptr = 0;
    uint64_t x_ptr = 0;
    uint64_t y_ptr = 0;
    uint64_t grid_ptr = 0;
    uint64_t signs_ptr = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t mode = 0;
    uint32_t n_experts = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(IqMoePushConstants) == 64, "IqMoePushConstants size mismatch");

struct F32ToF16PC {
    uint64_t src_ptr = 0;
    uint64_t dst_ptr = 0;
    uint32_t count = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(F32ToF16PC) == 24);

struct DequantDensePC {
    uint64_t src_ptr = 0;
    uint64_t dst_f16_ptr = 0;
    uint32_t K = 0;
    uint32_t N_tile = 0;
    uint32_t row_start = 0;
    uint32_t qtype = 0;
};
static_assert(sizeof(DequantDensePC) == 32);

struct DequantIqPC {
    uint64_t src_ptrs_ptr = 0;
    uint64_t dst_f16_ptr = 0;
    uint64_t grid_ptr = 0;
    uint64_t signs_ptr = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t qtype = 0;
    uint32_t n_experts = 0;
};
static_assert(sizeof(DequantIqPC) == 48);

struct CoopGemmPC {
    uint64_t a_ptr = 0;
    uint64_t b_ptr = 0;
    uint64_t c_ptr = 0;
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t lda = 0;
    uint32_t ldb = 0;
    uint32_t ldc = 0;
    uint32_t flags = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(CoopGemmPC) == 56);

struct BenchSpec {
    std::string tensor_name;
    GgmlType expected_type;
    float err_limit;
    bool benchmark_dp4a = false;
};

struct BenchResult {
    std::string tensor_name;
    std::string variant_label;
    std::string type_name;
    uint32_t K = 0;
    uint32_t N = 0;
    uint64_t weight_bytes = 0;
    double max_abs_err = 0.0;
    double rms_err = 0.0;
    double max_abs_err_actq = -1.0; // populated for DP4A Q8_0 vs ggml Q8_0 CPU
    double err_limit = 0.0;
    bool gate_passed = false;
    double avg_ms = 0.0;
    double min_ms = 0.0;
    double eff_gbps = 0.0;
};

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

std::string fmt_flags(VkMemoryPropertyFlags f) {
    std::vector<std::string> parts;
    if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)  parts.emplace_back("DEV_LOCAL");
    if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)  parts.emplace_back("HOST_VIS");
    if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) parts.emplace_back("HOST_COH");
    if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)   parts.emplace_back("HOST_CACHED");
    if (f & 0x40u) parts.emplace_back("DEV_COH_AMD");
    if (f & 0x80u) parts.emplace_back("DEV_UNCACHED_AMD");
    std::ostringstream oss;
    oss << "0x" << std::hex << f << std::dec << " (";
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) oss << "|";
        oss << parts[i];
    }
    oss << ")";
    return oss.str();
}

std::string fmt_qflags(uint32_t f) {
    std::vector<std::string> parts;
    if (f & VK_QUEUE_GRAPHICS_BIT)       parts.emplace_back("GRAPHICS");
    if (f & VK_QUEUE_COMPUTE_BIT)        parts.emplace_back("COMPUTE");
    if (f & VK_QUEUE_TRANSFER_BIT)       parts.emplace_back("TRANSFER");
    if (f & VK_QUEUE_SPARSE_BINDING_BIT) parts.emplace_back("SPARSE");
    std::ostringstream oss;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) oss << "|";
        oss << parts[i];
    }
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

std::string shader_stem_for_type(GgmlType t) {
    switch (t) {
        case GgmlType::F32:  return "f32_gemv";
        case GgmlType::BF16: return "bf16_gemv";
        case GgmlType::Q8_0: return "q8_0_gemv";
        case GgmlType::Q4_K: return "q4_k_gemv";
        case GgmlType::Q5_K: return "q5_k_gemv";
        case GgmlType::Q6_K: return "q6_k_gemv";
        default:
            throw std::runtime_error(std::string("Unsupported benchmark tensor type: ") + ggml_type_name(t));
    }
}

void dispatch_once_sync(
    VkContext& ctx,
    VkCommandBuffer cmd,
    const ComputePipeline& pipe,
    const GemvPushConstants& pc) {
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(verify)");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(verify)");

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    const uint32_t wg_x = (pc.N + 3u) / 4u;
    vkCmdDispatch(cmd, wg_x, 1, 1);

    ctx.cmd_barrier_compute_to_host(cmd);
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(verify)");
    ctx.submit_and_wait(cmd);
}

std::vector<double> benchmark_timed(
    VkContext& ctx,
    VkCommandBuffer cmd,
    const ComputePipeline& pipe,
    const GemvPushConstants& pc,
    uint32_t warmup_iters,
    uint32_t timed_iters) {
    const uint32_t wg_x = (pc.N + 3u) / 4u;
    constexpr uint32_t kBatchSize = 10;

    // Warmup batches (TDR-safe)
    for (uint32_t done = 0; done < warmup_iters;) {
        const uint32_t batch = std::min(kBatchSize, warmup_iters - done);
        vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(warmup)");
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(warmup)");

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        for (uint32_t j = 0; j < batch; ++j) {
            ctx.cmd_barrier_compute_to_compute(cmd);
            vkCmdDispatch(cmd, wg_x, 1, 1);
        }
        vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(warmup)");
        ctx.submit_and_wait(cmd);
        done += batch;
    }

    TimestampQueryPool tpool = ctx.create_timestamp_pool(kBatchSize * 2);
    std::vector<double> samples_ms;
    samples_ms.reserve(timed_iters);

    for (uint32_t done = 0; done < timed_iters;) {
        const uint32_t batch = std::min(kBatchSize, timed_iters - done);
        vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(bench)");
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(bench)");

        tpool.reset(cmd, 0, batch * 2);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

        for (uint32_t j = 0; j < batch; ++j) {
            ctx.cmd_barrier_compute_to_compute(cmd);
            tpool.write(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 2 * j);
            vkCmdDispatch(cmd, wg_x, 1, 1);
            tpool.write(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 2 * j + 1);
        }

        vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(bench)");
        ctx.submit_and_wait(cmd);

        const auto ticks = tpool.read_ticks(0, batch * 2);
        for (uint32_t j = 0; j < batch; ++j) {
            const uint64_t t0 = ticks[2 * j];
            const uint64_t t1 = ticks[2 * j + 1];
            const uint64_t delta = (t1 >= t0) ? (t1 - t0) : 0;
            samples_ms.push_back(tpool.ticks_to_ms(delta));
        }
        done += batch;
    }

    return samples_ms;
}

void compute_error_metrics(
    const float* got,
    const float* ref,
    uint32_t n,
    double& out_max_abs,
    double& out_rms) {
    double max_e = 0.0;
    double sq_sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (d > max_e) max_e = d;
        sq_sum += d * d;
    }
    out_max_abs = max_e;
    out_rms = std::sqrt(sq_sum / static_cast<double>(n));
}

void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --shard <path>       GGUF Shard 0 path\n"
              << "  --shader-dir <dir>   Compiled SPIR-V directory (default: " QWEN4_DEFAULT_SHADER_DIR ")\n"
              << "  --moe-kernels        Run Gate 3a/3b IQ* GPU & AVX2 MoE kernel suite\n"
              << "  --coop-gemm          Run Gate 4c VK_KHR_cooperative_matrix 16x16x16 GEMM suite\n"
              << "  --iters <N>          Timed iterations per tensor (default: 100)\n"
              << "  --warmup <W>         Warmup iterations per tensor (default: 10)\n"
              << "  --validation         Enable VK_LAYER_KHRONOS_validation\n";
}

std::string iq_shader_stem(GgmlType t) {
    switch (t) {
        case GgmlType::IQ1_M:   return "iq1_m_moe";
        case GgmlType::IQ2_XXS: return "iq2_xxs_moe";
        case GgmlType::IQ2_XS:  return "iq2_xs_moe";
        case GgmlType::IQ2_S:   return "iq2_s_moe";
        case GgmlType::IQ3_XXS: return "iq3_xxs_moe";
        case GgmlType::IQ3_S:   return "iq3_s_moe";
        default: throw std::runtime_error("Unsupported IQ type");
    }
}

int run_moe_kernel_suite(
    const std::string& shard_path,
    const std::string& shader_dir,
    uint32_t warmup,
    uint32_t iters,
    bool validation) {
    VkContextConfig ctx_cfg;
    ctx_cfg.enable_validation = validation;
    ctx_cfg.prefer_dedicated_compute = true;
    VkContext ctx(ctx_cfg);

    VkAllocatorConfig acfg;
    acfg.device_slab_bytes = 64ull * 1024ull * 1024ull;
    acfg.rebar_slab_bytes = 16ull * 1024ull * 1024ull;
    VkAllocator alloc(ctx, acfg);

    const IqLutTable luts = upload_iq_luts(alloc);
    CpuMoePool cpu_pool(0);

    const std::vector<std::string> stems = {
        "iq1_m_moe", "iq2_xxs_moe", "iq2_xs_moe", "iq2_s_moe", "iq3_xxs_moe", "iq3_s_moe"
    };
    std::unordered_map<std::string, ComputePipeline> pipes;
    for (const auto& s : stems) {
        pipes.emplace(s, ctx.create_compute_pipeline(
                             (std::filesystem::path(shader_dir) / (s + ".spv")).string(),
                             sizeof(IqMoePushConstants)));
    }

    GgufArchive gguf = GgufArchive::open({shard_path});
    VkCommandBuffer cmd = ctx.allocate_cmd_buffer();

    struct IqTestSpec {
        const char* tensor_name;
        GgmlType type;
        uint32_t expert_id;
    };
    const std::vector<IqTestSpec> specs = {
        {"blk.1.ffn_gate_exps.weight", GgmlType::IQ1_M,   0},
        {"blk.0.ffn_gate_exps.weight", GgmlType::IQ2_XXS, 0},
        {"blk.2.ffn_down_exps.weight", GgmlType::IQ2_XS,  0},
        {"blk.3.ffn_gate_exps.weight", GgmlType::IQ2_S,   0},
        {"blk.8.ffn_down_exps.weight", GgmlType::IQ3_XXS, 0},
        {"blk.0.ffn_down_exps.weight", GgmlType::IQ3_S,   0},
    };

    std::cout << "=== qwen4-vk Milestone 3 Gate 3a/3b: IQ* GPU & Zen3 AVX2 MoE Kernels ===\n";
    std::cout << "Device             : " << ctx.device_name() << " (" << ctx.driver_info() << ")\n";
    std::cout << "CPU Worker Pool    : " << cpu_pool.thread_count() << " threads (AVX2 + FMA3)\n";
    std::cout << "Validation Layer   : " << (ctx.validation_enabled() ? "ON" : "OFF") << "\n\n";

    std::cout << "Single-Expert IQ* Matvec Parity & Speed (iters=" << iters << ", warmup=" << warmup << "):\n";
    std::cout << "  Tensor                       | Format  | Shape [K x N]  | GPU max_err | AVX2 max_err | GPU avg_ms | eff_GB/s | Gate\n";
    std::cout << "  -----------------------------+---------+----------------+-------------+--------------+------------+----------+-----\n";

    bool all_passed = true;
    for (size_t idx = 0; idx < specs.size(); ++idx) {
        const auto& sp = specs[idx];
        const TensorView& tv = gguf.require_tensor(sp.tensor_name);
        if (tv.type != sp.type) {
            throw std::runtime_error(std::string("Unexpected type on ") + sp.tensor_name);
        }

        const uint32_t K = static_cast<uint32_t>(tv.ne[0]);
        const uint32_t N = static_cast<uint32_t>(tv.ne[1]);
        const uint64_t rb = tv.row_bytes();
        const uint64_t exp_bytes = rb * N;
        const uint8_t* exp_ptr = tv.data + static_cast<uint64_t>(sp.expert_id) * exp_bytes;

        const uint32_t ne_w[4] = {K, N, 1, 1};
        GpuTensor d_w = alloc.alloc(MemoryPoolKind::DeviceLocal, exp_bytes, sp.type, ne_w);
        alloc.upload_to_device(d_w, exp_ptr, exp_bytes);

        GpuTensor d_x = alloc.alloc(MemoryPoolKind::ReBar, K * sizeof(float), GgmlType::F32);
        GpuTensor d_y = alloc.alloc(MemoryPoolKind::ReBar, N * sizeof(float), GgmlType::F32);

        std::mt19937 rng(7001u + static_cast<uint32_t>(idx));
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> h_x(K), h_ref(N), h_avx2(N);
        for (uint32_t k = 0; k < K; ++k) h_x[k] = dist(rng);
        std::memcpy(d_x.mapped, h_x.data(), K * sizeof(float));

        set_ggml_act_quant(false);
        matvec_expert(tv, sp.expert_id, h_x.data(), h_ref.data());
        for (uint32_t r = 0; r < N; ++r) {
            h_avx2[r] = dot_iq_row_avx2(sp.type, exp_ptr + static_cast<uint64_t>(r) * rb, h_x.data(), K);
        }

        const ComputePipeline& pipe = pipes.at(iq_shader_stem(sp.type));
        IqMoePushConstants pc{};
        pc.a_ptr = d_w.addr;
        pc.x_ptr = d_x.addr;
        pc.y_ptr = d_y.addr;
        pc.grid_ptr = luts.grid_for(sp.type);
        pc.signs_ptr = luts.ksigns_iq2xs;
        pc.K = K;
        pc.N = N;
        pc.mode = 0u;
        pc.n_experts = 1u;

        // Verify once
        std::memset(d_y.mapped, 0, N * sizeof(float));
        vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(moe_verify)");
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(moe_verify)");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (N + 3u) / 4u, 1, 1);
        ctx.cmd_barrier_compute_to_host(cmd);
        vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(moe_verify)");
        ctx.submit_and_wait(cmd);

        double gpu_max_err = 0.0, gpu_rms = 0.0;
        double avx_max_err = 0.0, avx_rms = 0.0;
        compute_error_metrics(static_cast<const float*>(d_y.mapped), h_ref.data(), N, gpu_max_err, gpu_rms);
        compute_error_metrics(h_avx2.data(), h_ref.data(), N, avx_max_err, avx_rms);

        // Timed GPU benchmark
        constexpr uint32_t kBatch = 10;
        for (uint32_t done = 0; done < warmup;) {
            const uint32_t b = std::min(kBatch, warmup - done);
            vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(moe_w)");
            vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(moe_w)");
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            for (uint32_t j = 0; j < b; ++j) {
                ctx.cmd_barrier_compute_to_compute(cmd);
                vkCmdDispatch(cmd, (N + 3u) / 4u, 1, 1);
            }
            vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(moe_w)");
            ctx.submit_and_wait(cmd);
            done += b;
        }

        TimestampQueryPool tpool = ctx.create_timestamp_pool(kBatch * 2);
        double sum_ms = 0.0;
        for (uint32_t done = 0; done < iters;) {
            const uint32_t b = std::min(kBatch, iters - done);
            vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(moe_t)");
            vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(moe_t)");
            tpool.reset(cmd, 0, b * 2);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            for (uint32_t j = 0; j < b; ++j) {
                ctx.cmd_barrier_compute_to_compute(cmd);
                tpool.write(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 2 * j);
                vkCmdDispatch(cmd, (N + 3u) / 4u, 1, 1);
                tpool.write(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 2 * j + 1);
            }
            vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(moe_t)");
            ctx.submit_and_wait(cmd);
            const auto ticks = tpool.read_ticks(0, b * 2);
            for (uint32_t j = 0; j < b; ++j) {
                if (ticks[2 * j + 1] >= ticks[2 * j]) {
                    sum_ms += tpool.ticks_to_ms(ticks[2 * j + 1] - ticks[2 * j]);
                }
            }
            done += b;
        }
        const double avg_ms = sum_ms / static_cast<double>(iters);
        const double moved = static_cast<double>(exp_bytes) + K * 4.0 + N * 4.0;
        const double eff_gbps = (avg_ms > 0.0) ? (moved / (avg_ms * 1e-3) / 1e9) : 0.0;
        const bool ok = (gpu_max_err < 1e-4) && (avx_max_err < 1e-5) && (avg_ms > 0.0);
        if (!ok) all_passed = false;

        std::ostringstream sh;
        sh << "[" << K << " x " << N << "]";
        std::cout << "  " << std::left << std::setw(28) << sp.tensor_name
                  << " | " << std::setw(7) << ggml_type_name(sp.type)
                  << " | " << std::setw(14) << sh.str()
                  << " | " << std::right << std::scientific << std::setprecision(2) << std::setw(11) << gpu_max_err
                  << " | " << std::setw(12) << avx_max_err
                  << " | " << std::fixed << std::setprecision(4) << std::setw(10) << avg_ms
                  << " | " << std::setprecision(2) << std::setw(8) << eff_gbps
                  << " | " << (ok ? "PASS" : "FAIL") << "\n";
    }

    // Fused 8-expert Mode 1 + Mode 2 & 12-thread CpuMoePool::run_experts verification (Layers 0, 1, 7)
    std::cout << "\nFused 8-Expert MoE End-to-End Parity & Speedup (gate+up+SiLU -> down+scale+sum):\n";
    std::cout << "  Layer (Types)       | GPU 8-exp err | AVX2 8-exp err | Scalar ms | AVX2-12T ms | GPU 8-exp ms | Gate\n";
    std::cout << "  --------------------+---------------+----------------+-----------+-------------+--------------+-----\n";

    GpuTensor rb_tbl = alloc.alloc(MemoryPoolKind::ReBar, sizeof(GpuMoeTable), GgmlType::I8);
    GpuTensor rb_x = alloc.alloc(MemoryPoolKind::ReBar, 2048 * sizeof(float), GgmlType::F32);
    GpuTensor d_inter = alloc.alloc(MemoryPoolKind::DeviceLocal, 8 * 512 * sizeof(float), GgmlType::F32);
    GpuTensor rb_out = alloc.alloc(MemoryPoolKind::ReBar, 2048 * sizeof(float), GgmlType::F32);

    for (uint32_t layer : {0u, 1u, 7u}) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        const TensorView& wg = gguf.require_tensor(p + "ffn_gate_exps.weight");
        const TensorView& wu = gguf.require_tensor(p + "ffn_up_exps.weight");
        const TensorView& wd = gguf.require_tensor(p + "ffn_down_exps.weight");

        std::mt19937 rng(9100u + layer);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> h_x(2048);
        for (float& v : h_x) v = dist(rng);
        std::memcpy(rb_x.mapped, h_x.data(), 2048 * sizeof(float));

        const uint32_t eids[8] = {3, 17, 42, 88, 129, 175, 201, 250};
        const float weights[8] = {0.25f, 0.18f, 0.14f, 0.12f, 0.10f, 0.09f, 0.07f, 0.05f};

        GpuMoeTable tbl{};
        tbl.count = 8u;
        std::vector<GpuTensor> uploaded;
        const uint64_t g_bytes = wg.row_bytes() * wg.ne[1];
        const uint64_t u_bytes = wu.row_bytes() * wu.ne[1];
        const uint64_t d_bytes = wd.row_bytes() * wd.ne[1];
        for (uint32_t k = 0; k < 8u; ++k) {
            GpuTensor dg = alloc.alloc(MemoryPoolKind::DeviceLocal, g_bytes, wg.type);
            GpuTensor du = alloc.alloc(MemoryPoolKind::DeviceLocal, u_bytes, wu.type);
            GpuTensor dd = alloc.alloc(MemoryPoolKind::DeviceLocal, d_bytes, wd.type);
            alloc.upload_to_device(dg, wg.data + static_cast<uint64_t>(eids[k]) * g_bytes, g_bytes);
            alloc.upload_to_device(du, wu.data + static_cast<uint64_t>(eids[k]) * u_bytes, u_bytes);
            alloc.upload_to_device(dd, wd.data + static_cast<uint64_t>(eids[k]) * d_bytes, d_bytes);
            tbl.gate_ptrs[k] = dg.addr;
            tbl.up_ptrs[k]   = du.addr;
            tbl.down_ptrs[k] = dd.addr;
            tbl.weights[k]   = weights[k];
            uploaded.push_back(dg);
            uploaded.push_back(du);
            uploaded.push_back(dd);
        }
        std::memcpy(rb_tbl.mapped, &tbl, sizeof(tbl));

        // Scalar CPU ref
        std::vector<double> acc_ref(2048, 0.0);
        std::vector<float> h_ref(2048), h_avx(2048), eg(512), eu(512), ed(2048);
        set_ggml_act_quant(false);
        const auto ts0 = std::chrono::steady_clock::now();
        for (uint32_t k = 0; k < 8u; ++k) {
            matvec_expert(wg, eids[k], h_x.data(), eg.data());
            matvec_expert(wu, eids[k], h_x.data(), eu.data());
            for (uint32_t j = 0; j < 512u; ++j) {
                eg[j] = (eg[j] / (1.0f + std::exp(-eg[j]))) * eu[j];
            }
            matvec_expert(wd, eids[k], eg.data(), ed.data());
            for (uint32_t d = 0; d < 2048u; ++d) {
                acc_ref[d] += static_cast<double>(weights[k]) * static_cast<double>(ed[d]);
            }
        }
        const auto ts1 = std::chrono::steady_clock::now();
        const double scalar_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        for (uint32_t d = 0; d < 2048u; ++d) h_ref[d] = static_cast<float>(acc_ref[d]);

        // 12T AVX2 pool (warmup + 10x avg)
        cpu_pool.run_experts(wg, wu, wd, eids, weights, 8u, h_x.data(), h_avx.data());
        const auto ta0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 10; ++r) {
            cpu_pool.run_experts(wg, wu, wd, eids, weights, 8u, h_x.data(), h_avx.data());
        }
        const auto ta1 = std::chrono::steady_clock::now();
        const double avx_ms = std::chrono::duration<double, std::milli>(ta1 - ta0).count() / 10.0;

        // GPU fused Mode 1 + Mode 2
        const ComputePipeline& pgu = pipes.at(iq_shader_stem(wg.type));
        const ComputePipeline& pdn = pipes.at(iq_shader_stem(wd.type));
        IqMoePushConstants pc1{rb_tbl.addr, rb_x.addr, d_inter.addr, luts.grid_for(wg.type), luts.ksigns_iq2xs, 2048u, 512u, 1u, 8u, 0u, 0u};
        IqMoePushConstants pc2{rb_tbl.addr, d_inter.addr, rb_out.addr, luts.grid_for(wd.type), luts.ksigns_iq2xs, 512u, 2048u, 2u, 8u, 0u, 0u};

        TimestampQueryPool tp = ctx.create_timestamp_pool(2);
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

        double gpu_ms_sum = 0.0;
        for (int r = 0; r < 11; ++r) {
            vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(fused_moe)");
            vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(fused_moe)");
            tp.reset(cmd, 0, 2);
            tp.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pgu.pipeline);
            vkCmdPushConstants(cmd, pgu.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
            vkCmdDispatch(cmd, (512u + 3u) / 4u, 8u, 1u);
            ctx.cmd_barrier_compute_to_compute(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pdn.pipeline);
            vkCmdPushConstants(cmd, pdn.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
            vkCmdDispatch(cmd, (2048u + 3u) / 4u, 1u, 1u);
            ctx.cmd_barrier_compute_to_host(cmd);
            tp.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 1);
            vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(fused_moe)");
            ctx.submit_and_wait(cmd);
            if (r > 0) {
                const auto tk = tp.read_ticks(0, 2);
                gpu_ms_sum += tp.ticks_to_ms(tk[1] - tk[0]);
            }
        }
        const double gpu_ms = gpu_ms_sum / 10.0;

        double g_err = 0.0, g_rms = 0.0, a_err = 0.0, a_rms = 0.0;
        compute_error_metrics(static_cast<const float*>(rb_out.mapped), h_ref.data(), 2048u, g_err, g_rms);
        compute_error_metrics(h_avx.data(), h_ref.data(), 2048u, a_err, a_rms);
        const bool ok = (g_err < 1e-4) && (a_err < 1e-5);
        if (!ok) all_passed = false;

        std::string label = "L" + std::to_string(layer) + " (" + ggml_type_name(wg.type) + "/" + ggml_type_name(wd.type) + ")";
        std::cout << "  " << std::left << std::setw(19) << label
                  << " | " << std::right << std::scientific << std::setprecision(2) << std::setw(13) << g_err
                  << " | " << std::setw(14) << a_err
                  << " | " << std::fixed << std::setprecision(2) << std::setw(9) << scalar_ms
                  << " | " << std::setprecision(3) << std::setw(11) << avx_ms
                  << " | " << std::setw(12) << gpu_ms
                  << " | " << (ok ? "PASS" : "FAIL") << "\n";
    }

    ctx.free_cmd_buffer(cmd);
    for (auto& kv : pipes) ctx.destroy_pipeline(kv.second);

    const uint64_t val_errs = ctx.validation_errors();
    const uint64_t val_warns = ctx.validation_warnings();
    if (ctx.validation_enabled()) {
        std::cout << "\nValidation Summary : errors=" << val_errs << ", warnings=" << val_warns << "\n";
        if (val_errs > 0 || val_warns > 0) all_passed = false;
    }
    std::cout << "\nOverall Gate       : " << (all_passed ? "PASS" : "FAIL") << "\n";
    return all_passed ? 0 : 1;
}

int run_coop_gemm_suite(
    const std::string& shard_path,
    const std::string& shader_dir,
    uint32_t warmup,
    uint32_t iters,
    bool validation) {
    VkContextConfig ctx_cfg;
    ctx_cfg.enable_validation = validation;
    ctx_cfg.prefer_dedicated_compute = true;
    VkContext ctx(ctx_cfg);

    if (!ctx.has_cooperative_matrix()) {
        std::cerr << "FAIL: VK_KHR_cooperative_matrix 16x16x16 F16->F32 is not supported on this device.\n";
        return 1;
    }

    VkAllocatorConfig alloc_cfg;
    alloc_cfg.device_slab_bytes = 256ull * 1024ull * 1024ull;
    alloc_cfg.rebar_slab_bytes = 32ull * 1024ull * 1024ull;
    alloc_cfg.staging_ring_bytes = VkAllocator::kDefaultStagingRingBytes;
    VkAllocator alloc(ctx, alloc_cfg);

    IqLutTable luts = upload_iq_luts(alloc);

    auto spv = [&](const char* stem) -> std::string {
        return (std::filesystem::path(shader_dir) / (std::string(stem) + ".spv")).string();
    };
    ComputePipeline p_f16   = ctx.create_compute_pipeline(spv("f32_to_f16"),        sizeof(F32ToF16PC));
    ComputePipeline p_dq_d  = ctx.create_compute_pipeline(spv("dequant_dense_f16"), sizeof(DequantDensePC));
    ComputePipeline p_dq_iq = ctx.create_compute_pipeline(spv("dequant_iq_f16"),    sizeof(DequantIqPC));
    ComputePipeline p_gemm  = ctx.create_compute_pipeline(spv("coop_gemm"),         sizeof(CoopGemmPC));

    GgufArchive gguf = GgufArchive::open({shard_path});
    VkCommandBuffer cmd = ctx.allocate_cmd_buffer();
    TimestampQueryPool tp = ctx.create_timestamp_pool(4);

    // Scratch buffers covering up to M=128, K=8192, N=4096
    GpuTensor d_w_f16  = alloc.alloc(MemoryPoolKind::DeviceLocal, 16ull * 1024ull * 1024ull, GgmlType::F16);
    GpuTensor d_a_f16  = alloc.alloc(MemoryPoolKind::DeviceLocal, 128ull * 8192ull * sizeof(uint16_t), GgmlType::F16);
    GpuTensor rb_a_f32 = alloc.alloc(MemoryPoolKind::ReBar,       128ull * 8192ull * sizeof(float), GgmlType::F32);
    GpuTensor rb_c_f32 = alloc.alloc(MemoryPoolKind::ReBar,       128ull * 4096ull * sizeof(float), GgmlType::F32);
    GpuTensor rb_ptrs  = alloc.alloc(MemoryPoolKind::ReBar,       8ull * sizeof(uint64_t), GgmlType::I8);

    const uint32_t run_warmup = validation ? std::min(warmup, 2u) : warmup;
    const uint32_t run_iters  = validation ? std::min(iters, 5u) : std::min(iters, 25u);

    std::cout << "=== qwen4-vk Milestone 4 Gate 4c: VK_KHR_cooperative_matrix 16x16x16 F16->F32 GEMM ===\n";
    std::cout << "Device             : " << ctx.device_name() << " (" << ctx.driver_info() << ")\n";
    std::cout << "Subgroup Mode      : Wave32 enforced + VK_KHR_cooperative_matrix (16x16x16 F16*F16->F32)\n";
    std::cout << "Validation Layer   : " << (ctx.validation_enabled() ? "ON" : "OFF") << "\n";
    std::cout << "Timing Config      : warmup=" << run_warmup << ", iters=" << run_iters << " (limit < 5.00e-03)\n\n";

    std::cout << "  Tensor / Test                     | Format  | Shape [M x N x K]  | max_abs_err |   rms_err | gemm_ms | tot_ms | eff_TFLOPS | Gate\n";
    std::cout << "  ----------------------------------+---------+--------------------+-------------+-----------+---------+--------+------------+-----\n";

    bool all_passed = true;
    auto div_c = [](uint32_t a, uint32_t b) { return (a + b - 1u) / b; };

    // 1. Dense tensor tests (M = 5, 64, 128)
    struct DenseCase {
        const char* name;
        uint32_t n_limit;
    };
    const std::vector<DenseCase> dense_cases = {
        {"blk.0.hc_attn_down_inject.weight", 0u},
        {"blk.0.ssm_out.weight",             0u},
        {"blk.0.attn_qkv_gate.weight",       4096u},
    };
    const std::vector<uint32_t> dense_Ms = {5u, 64u, 128u};

    for (size_t c = 0; c < dense_cases.size(); ++c) {
        const auto& dc = dense_cases[c];
        const TensorView& tv = gguf.require_tensor(dc.name);
        const uint32_t K = static_cast<uint32_t>(tv.ne[0]);
        const uint32_t N = (dc.n_limit > 0 && dc.n_limit < static_cast<uint32_t>(tv.ne[1]))
                               ? dc.n_limit
                               : static_cast<uint32_t>(tv.ne[1]);
        const uint64_t upload_bytes = tv.row_bytes() * N;

        GpuTensor d_w = alloc.alloc(MemoryPoolKind::DeviceLocal, upload_bytes, tv.type);
        alloc.upload_to_device(d_w, tv.data, upload_bytes);

        for (uint32_t M : dense_Ms) {
            std::mt19937 rng(4200u + static_cast<uint32_t>(c) * 100u + M);
            std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
            std::vector<float> h_x(static_cast<size_t>(M) * K);
            for (float& v : h_x) v = dist(rng);
            std::memcpy(rb_a_f32.mapped, h_x.data(), h_x.size() * sizeof(float));

            std::vector<float> h_ref(static_cast<size_t>(M) * N, 0.0f);
            set_ggml_act_quant(false);
            for (uint32_t m = 0; m < M; ++m) {
                matvec(tv, 0, static_cast<int64_t>(N),
                       h_x.data() + static_cast<size_t>(m) * K,
                       h_ref.data() + static_cast<size_t>(m) * N);
            }

            double gemm_sum_ms = 0.0, tot_sum_ms = 0.0;
            for (uint32_t it = 0; it < run_warmup + run_iters; ++it) {
                std::memset(rb_c_f32.mapped, 0, static_cast<size_t>(M) * N * sizeof(float));
                vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(coop_dense)");
                VkCommandBufferBeginInfo cbbi{};
                cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(coop_dense)");

                tp.reset(cmd, 0, 4);
                tp.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0u);

                F32ToF16PC fpc{rb_a_f32.addr, d_a_f16.addr, M * K, 0u};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_f16.pipeline);
                vkCmdPushConstants(cmd, p_f16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                vkCmdDispatch(cmd, div_c(M * K, 128u), 1, 1);

                DequantDensePC dpc{d_w.addr, d_w_f16.addr, K, N, 0u, static_cast<uint32_t>(tv.type)};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_dq_d.pipeline);
                vkCmdPushConstants(cmd, p_dq_d.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
                vkCmdDispatch(cmd, div_c(N, 4u), 1, 1);
                ctx.cmd_barrier_compute_to_compute(cmd);

                tp.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 1u);

                CoopGemmPC cpc{d_a_f16.addr, d_w_f16.addr, rb_c_f32.addr, M, N, K, K, K, N, 0u, 0u};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemm.pipeline);
                vkCmdPushConstants(cmd, p_gemm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
                vkCmdDispatch(cmd, div_c(N, 64u), div_c(M, 32u), 1);

                ctx.cmd_barrier_compute_to_host(cmd);
                tp.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 2u);
                vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(coop_dense)");
                ctx.submit_and_wait(cmd);

                if (it >= run_warmup) {
                    const auto tk = tp.read_ticks(0, 3);
                    if (tk[2] >= tk[1]) gemm_sum_ms += tp.ticks_to_ms(tk[2] - tk[1]);
                    if (tk[2] >= tk[0]) tot_sum_ms  += tp.ticks_to_ms(tk[2] - tk[0]);
                }
            }

            double max_err = 0.0, rms_err = 0.0;
            compute_error_metrics(static_cast<const float*>(rb_c_f32.mapped), h_ref.data(), M * N, max_err, rms_err);
            const double gemm_ms = gemm_sum_ms / static_cast<double>(run_iters);
            const double tot_ms  = tot_sum_ms / static_cast<double>(run_iters);
            const double flops   = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
            const double tflops  = (gemm_ms > 0.0) ? (flops / (gemm_ms * 1e-3) / 1e12) : 0.0;
            const bool ok = (max_err < 5e-3) && (gemm_ms > 0.0);
            if (!ok) all_passed = false;

            std::string short_name = std::string(dc.name);
            if (dc.n_limit > 0) short_name += " [tile]";
            if (short_name.size() > 33) short_name = short_name.substr(0, 30) + "...";
            std::ostringstream sh;
            sh << "[" << M << "x" << N << "x" << K << "]";
            std::cout << "  " << std::left << std::setw(33) << short_name
                      << " | " << std::setw(7) << ggml_type_name(tv.type)
                      << " | " << std::setw(18) << sh.str()
                      << " | " << std::right << std::scientific << std::setprecision(2) << std::setw(11) << max_err
                      << " | " << std::setw(9) << rms_err
                      << " | " << std::fixed << std::setprecision(3) << std::setw(7) << gemm_ms
                      << " | " << std::setw(6) << tot_ms
                      << " | " << std::setprecision(2) << std::setw(10) << tflops
                      << " | " << (ok ? "PASS" : "FAIL") << "\n";
        }
    }

    // 2. IQ* Expert tensor tests (gate/down across M = 8, 64 + all 6 IQ formats at M = 64)
    struct IqCase {
        const char* name;
        std::vector<uint32_t> Ms;
    };
    const std::vector<IqCase> iq_cases = {
        {"blk.0.ffn_gate_exps.weight", {8u, 64u}},
        {"blk.0.ffn_down_exps.weight", {8u, 64u}},
        {"blk.1.ffn_gate_exps.weight", {64u}},
        {"blk.2.ffn_down_exps.weight", {64u}},
        {"blk.3.ffn_gate_exps.weight", {64u}},
        {"blk.8.ffn_down_exps.weight", {64u}},
    };

    for (size_t c = 0; c < iq_cases.size(); ++c) {
        const auto& ic = iq_cases[c];
        const TensorView& tv = gguf.require_tensor(ic.name);
        const uint32_t K = static_cast<uint32_t>(tv.ne[0]);
        const uint32_t N = static_cast<uint32_t>(tv.ne[1]);
        const uint64_t exp_bytes = tv.row_bytes() * N;

        GpuTensor d_exp = alloc.alloc(MemoryPoolKind::DeviceLocal, exp_bytes, tv.type);
        alloc.upload_to_device(d_exp, tv.data, exp_bytes);
        *static_cast<uint64_t*>(rb_ptrs.mapped) = d_exp.addr;

        for (uint32_t M : ic.Ms) {
            std::mt19937 rng(8300u + static_cast<uint32_t>(c) * 100u + M);
            std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
            std::vector<float> h_x(static_cast<size_t>(M) * K);
            for (float& v : h_x) v = dist(rng);
            std::memcpy(rb_a_f32.mapped, h_x.data(), h_x.size() * sizeof(float));

            std::vector<float> h_ref(static_cast<size_t>(M) * N, 0.0f);
            set_ggml_act_quant(false);
            for (uint32_t m = 0; m < M; ++m) {
                matvec_expert(tv, 0u,
                              h_x.data() + static_cast<size_t>(m) * K,
                              h_ref.data() + static_cast<size_t>(m) * N);
            }

            double gemm_sum_ms = 0.0, tot_sum_ms = 0.0;
            for (uint32_t it = 0; it < run_warmup + run_iters; ++it) {
                std::memset(rb_c_f32.mapped, 0, static_cast<size_t>(M) * N * sizeof(float));
                vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(coop_iq)");
                VkCommandBufferBeginInfo cbbi{};
                cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(coop_iq)");

                tp.reset(cmd, 0, 4);
                tp.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0u);

                F32ToF16PC fpc{rb_a_f32.addr, d_a_f16.addr, M * K, 0u};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_f16.pipeline);
                vkCmdPushConstants(cmd, p_f16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                vkCmdDispatch(cmd, div_c(M * K, 128u), 1, 1);

                DequantIqPC dpc{rb_ptrs.addr, d_w_f16.addr, luts.grid_for(tv.type), luts.ksigns_iq2xs,
                                K, N, static_cast<uint32_t>(tv.type), 1u};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_dq_iq.pipeline);
                vkCmdPushConstants(cmd, p_dq_iq.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
                vkCmdDispatch(cmd, div_c(N, 4u), 1, 1);
                ctx.cmd_barrier_compute_to_compute(cmd);

                tp.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 1u);

                CoopGemmPC cpc{d_a_f16.addr, d_w_f16.addr, rb_c_f32.addr, M, N, K, K, K, N, 0u, 0u};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemm.pipeline);
                vkCmdPushConstants(cmd, p_gemm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
                vkCmdDispatch(cmd, div_c(N, 64u), div_c(M, 32u), 1);

                ctx.cmd_barrier_compute_to_host(cmd);
                tp.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 2u);
                vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(coop_iq)");
                ctx.submit_and_wait(cmd);

                if (it >= run_warmup) {
                    const auto tk = tp.read_ticks(0, 3);
                    if (tk[2] >= tk[1]) gemm_sum_ms += tp.ticks_to_ms(tk[2] - tk[1]);
                    if (tk[2] >= tk[0]) tot_sum_ms  += tp.ticks_to_ms(tk[2] - tk[0]);
                }
            }

            double max_err = 0.0, rms_err = 0.0;
            compute_error_metrics(static_cast<const float*>(rb_c_f32.mapped), h_ref.data(), M * N, max_err, rms_err);
            const double gemm_ms = gemm_sum_ms / static_cast<double>(run_iters);
            const double tot_ms  = tot_sum_ms / static_cast<double>(run_iters);
            const double flops   = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
            const double tflops  = (gemm_ms > 0.0) ? (flops / (gemm_ms * 1e-3) / 1e12) : 0.0;
            const bool ok = (max_err < 5e-3) && (gemm_ms > 0.0);
            if (!ok) all_passed = false;

            std::string short_name = std::string(ic.name) + " [e0]";
            if (short_name.size() > 33) short_name = short_name.substr(0, 30) + "...";
            std::ostringstream sh;
            sh << "[" << M << "x" << N << "x" << K << "]";
            std::cout << "  " << std::left << std::setw(33) << short_name
                      << " | " << std::setw(7) << ggml_type_name(tv.type)
                      << " | " << std::setw(18) << sh.str()
                      << " | " << std::right << std::scientific << std::setprecision(2) << std::setw(11) << max_err
                      << " | " << std::setw(9) << rms_err
                      << " | " << std::fixed << std::setprecision(3) << std::setw(7) << gemm_ms
                      << " | " << std::setw(6) << tot_ms
                      << " | " << std::setprecision(2) << std::setw(10) << tflops
                      << " | " << (ok ? "PASS" : "FAIL") << "\n";
        }
    }

    ctx.free_cmd_buffer(cmd);
    ctx.destroy_pipeline(p_f16);
    ctx.destroy_pipeline(p_dq_d);
    ctx.destroy_pipeline(p_dq_iq);
    ctx.destroy_pipeline(p_gemm);

    const uint64_t val_errs = ctx.validation_errors();
    const uint64_t val_warns = ctx.validation_warnings();
    if (ctx.validation_enabled()) {
        std::cout << "\nValidation Summary : errors=" << val_errs << ", warnings=" << val_warns << "\n";
        if (val_errs > 0 || val_warns > 0) all_passed = false;
    }
    std::cout << "\nOverall Gate       : " << (all_passed ? "PASS" : "FAIL") << "\n";
    return all_passed ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string shard_path =
            "C:\\Users\\Khalid\\Documents\\Projects\\MOELocally\\models\\Qwen4-35B-A3B-GSQ-RCO-GGUF\\"
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
        std::string shader_dir = QWEN4_DEFAULT_SHADER_DIR;
        uint32_t iters = 100;
        uint32_t warmup = 10;
        bool validation = false;
        bool moe_kernels = false;
        bool coop_gemm = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--shard" && i + 1 < argc) {
                shard_path = argv[++i];
            } else if (arg == "--shader-dir" && i + 1 < argc) {
                shader_dir = argv[++i];
            } else if (arg == "--moe-kernels") {
                moe_kernels = true;
            } else if (arg == "--coop-gemm") {
                coop_gemm = true;
            } else if (arg == "--iters" && i + 1 < argc) {
                iters = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--warmup" && i + 1 < argc) {
                warmup = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--validation") {
                validation = true;
            } else if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else {
                std::cerr << "Unknown argument: " << arg << "\n";
                print_usage(argv[0]);
                return 2;
            }
        }

        if (moe_kernels) {
            return run_moe_kernel_suite(shard_path, shader_dir, warmup, iters, validation);
        }
        if (coop_gemm) {
            return run_coop_gemm_suite(shard_path, shader_dir, warmup, iters, validation);
        }

        VkContextConfig ctx_cfg;
        ctx_cfg.enable_validation = validation;
        ctx_cfg.prefer_dedicated_compute = true;
        VkContext ctx(ctx_cfg);

        // 256 MiB slabs (<= 1.5 GiB cap) ensure output.weight (397.85 MiB) triggers multi-slab BDA.
        VkAllocatorConfig alloc_cfg;
        alloc_cfg.device_slab_bytes = 256ull * 1024ull * 1024ull;
        alloc_cfg.rebar_slab_bytes = 32ull * 1024ull * 1024ull;
        alloc_cfg.staging_ring_bytes = VkAllocator::kDefaultStagingRingBytes;
        VkAllocator alloc(ctx, alloc_cfg);

        std::cout << "=== qwen4-vk Milestone 2 Step 1: Wave32 BDA GEMV Benchmark ===\n";
        std::cout << "Device             : " << ctx.device_name() << " (" << ctx.driver_info() << ")\n";
        std::cout << "Vulkan API         : "
                  << VK_API_VERSION_MAJOR(ctx.api_version()) << "."
                  << VK_API_VERSION_MINOR(ctx.api_version()) << "."
                  << VK_API_VERSION_PATCH(ctx.api_version()) << "\n";
        std::cout << "Compute Queue      : family=" << ctx.compute_queue_family()
                  << " flags=" << fmt_qflags(ctx.compute_queue_flags())
                  << " tsValidBits=" << ctx.timestamp_valid_bits()
                  << " tsPeriod=" << ctx.timestamp_period_ns() << " ns\n";
        std::cout << "Subgroup Mode      : Wave32 enforced (requiredSubgroupSize=32 + REQUIRE_FULL_SUBGROUPS, 0 LDS)\n";
        std::cout << "Push Constants Max : " << ctx.max_push_constants_size() << " B (used="
                  << sizeof(GemvPushConstants) << " B, descriptorSets=0)\n";
        std::cout << "Validation Layer   : " << (ctx.validation_enabled() ? "ON" : "OFF") << "\n";
        std::cout << "Memory Types       :\n"
                  << "  DeviceLocal : type[" << alloc.device_mem_type().memory_type_index << "] heap["
                  << alloc.device_mem_type().heap_index << "] " << fmt_flags(alloc.device_mem_type().property_flags) << "\n"
                  << "  ReBAR       : type[" << alloc.rebar_mem_type().memory_type_index << "] heap["
                  << alloc.rebar_mem_type().heap_index << "] " << fmt_flags(alloc.rebar_mem_type().property_flags) << "\n"
                  << "  StagingRing : type[" << alloc.staging_mem_type().memory_type_index << "] heap["
                  << alloc.staging_mem_type().heap_index << "] " << fmt_flags(alloc.staging_mem_type().property_flags)
                  << " (" << fmt_mib(alloc.staging_ring_bytes()) << ")\n";

        print_budget("Memory Budget (Before Upload)", alloc.query_memory_budget());

        // Load all 6 Wave32 pipelines (zero descriptor sets)
        const std::vector<std::string> stems = {
            "f32_gemv", "bf16_gemv", "q8_0_gemv", "q4_k_gemv", "q5_k_gemv", "q6_k_gemv"
        };
        std::unordered_map<std::string, ComputePipeline> pipelines;
        for (const auto& stem : stems) {
            const std::filesystem::path spv = std::filesystem::path(shader_dir) / (stem + ".spv");
            pipelines.emplace(stem, ctx.create_compute_pipeline(spv.string(), sizeof(GemvPushConstants)));
        }

        // Open GGUF Shard 0
        GgufArchive gguf = GgufArchive::open({shard_path});
        std::cout << "Loaded GGUF Shard  : " << shard_path
                  << " (" << gguf.tensors().size() << " tensors)\n";

        const std::vector<BenchSpec> specs = {
            {"blk.0.ffn_gate_inp.weight",     GgmlType::F32,  1e-4f, false},
            {"blk.1.ple_key.weight",          GgmlType::BF16, 5e-3f, false},
            {"blk.0.hc_attn_down_inject.weight", GgmlType::Q8_0, 5e-3f, true},
            {"blk.0.hc_attn_up.weight",       GgmlType::Q8_0, 5e-3f, true},
            {"blk.0.attn_qkv_gate.weight",    GgmlType::Q4_K, 5e-3f, false},
            {"blk.8.attn_qkv_gate.weight",    GgmlType::Q5_K, 5e-3f, false},
            {"output.weight",                 GgmlType::Q6_K, 5e-3f, false},
        };

        VkCommandBuffer cmd = ctx.allocate_cmd_buffer();
        std::vector<GpuTensor> uploaded_weights;
        uploaded_weights.reserve(specs.size());

        std::vector<BenchResult> primary_results;
        std::vector<BenchResult> dp4a_results;

        for (size_t idx = 0; idx < specs.size(); ++idx) {
            const auto& spec = specs[idx];
            const TensorView& tv = gguf.require_tensor(spec.tensor_name);
            if (tv.type != spec.expected_type) {
                throw std::runtime_error("Unexpected type for " + spec.tensor_name + ": got " +
                                         ggml_type_name(tv.type) + ", expected " +
                                         ggml_type_name(spec.expected_type));
            }
            if (tv.n_dims != 2) {
                throw std::runtime_error("Expected 2D tensor for " + spec.tensor_name);
            }

            const uint32_t K = static_cast<uint32_t>(tv.ne[0]);
            const uint32_t N = static_cast<uint32_t>(tv.ne[1]);

            GpuTensor d_a = alloc.upload_tensor(tv, MemoryPoolKind::DeviceLocal);
            uploaded_weights.push_back(d_a);

            const uint32_t ne_x[4] = {K, 1, 1, 1};
            const uint32_t ne_y[4] = {N, 1, 1, 1};
            GpuTensor d_x = alloc.alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(K) * sizeof(float), GgmlType::F32, ne_x);
            GpuTensor d_y = alloc.alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(N) * sizeof(float), GgmlType::F32, ne_y);

            // Deterministic PRNG input vector
            std::mt19937 rng(1337u + static_cast<uint32_t>(idx));
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> h_x(K);
            for (uint32_t k = 0; k < K; ++k) h_x[k] = dist(rng);
            alloc.upload_to_device(d_x, h_x.data(), static_cast<uint64_t>(K) * sizeof(float));

            // Exact FP32 CPU reference
            std::vector<float> h_ref(N, 0.0f);
            set_ggml_act_quant(false);
            matvec(tv, 0, static_cast<int64_t>(N), h_x.data(), h_ref.data());

            const std::string stem = shader_stem_for_type(tv.type);
            const ComputePipeline& pipe = pipelines.at(stem);

            auto run_variant = [&](uint32_t flags, const std::string& variant_label, const std::vector<float>* alt_ref) -> BenchResult {
                std::memset(d_y.mapped, 0, static_cast<size_t>(N) * sizeof(float));

                GemvPushConstants pc;
                pc.a_ptr = d_a.addr;
                pc.x_ptr = d_x.addr;
                pc.y_ptr = d_y.addr;
                pc.K = K;
                pc.N = N;
                pc.flags = flags;

                dispatch_once_sync(ctx, cmd, pipe, pc);
                const float* gpu_out = static_cast<const float*>(d_y.mapped);

                double max_abs = 0.0;
                double rms = 0.0;
                compute_error_metrics(gpu_out, h_ref.data(), N, max_abs, rms);

                double max_abs_alt = -1.0;
                if (alt_ref != nullptr) {
                    double rms_alt = 0.0;
                    compute_error_metrics(gpu_out, alt_ref->data(), N, max_abs_alt, rms_alt);
                }

                const auto times_ms = benchmark_timed(ctx, cmd, pipe, pc, warmup, iters);
                const double sum_ms = std::accumulate(times_ms.begin(), times_ms.end(), 0.0);
                const double avg_ms = sum_ms / static_cast<double>(times_ms.size());
                const double min_ms = *std::min_element(times_ms.begin(), times_ms.end());
                const double moved_bytes =
                    static_cast<double>(tv.nbytes) +
                    static_cast<double>(K) * sizeof(float) +
                    static_cast<double>(N) * sizeof(float);
                const double eff_gbps = (avg_ms > 0.0) ? (moved_bytes / (avg_ms * 1e-3) / 1e9) : 0.0;

                BenchResult br;
                br.tensor_name = spec.tensor_name;
                br.variant_label = variant_label;
                br.type_name = ggml_type_name(tv.type);
                br.K = K;
                br.N = N;
                br.weight_bytes = tv.nbytes;
                br.max_abs_err = max_abs;
                br.rms_err = rms;
                br.max_abs_err_actq = max_abs_alt;
                br.err_limit = spec.err_limit;
                br.gate_passed = (max_abs < spec.err_limit) && (avg_ms > 0.0);
                br.avg_ms = avg_ms;
                br.min_ms = min_ms;
                br.eff_gbps = eff_gbps;
                return br;
            };

            primary_results.push_back(run_variant(0u, "FP32-act", nullptr));

            if (spec.benchmark_dp4a && tv.type == GgmlType::Q8_0) {
                std::vector<float> h_ref_q8cpu(N, 0.0f);
                set_ggml_act_quant(true);
                matvec(tv, 0, static_cast<int64_t>(N), h_x.data(), h_ref_q8cpu.data());
                set_ggml_act_quant(false);

                dp4a_results.push_back(run_variant(1u, "DP4A-onfly", &h_ref_q8cpu));
            }
        }

        print_budget("Memory Budget (After Upload)", alloc.query_memory_budget());
        std::cout << "Staging Ring Chunks Used: " << alloc.staging_upload_chunks() << "\n\n";

        std::cout << "Primary Accuracy & Timing Results (iters=" << iters << ", warmup=" << warmup << "):\n";
        std::cout << "  Tensor                           | Format | Shape [K x N]    |      Bytes | max_abs_err |   rms_err |  avg_ms |  min_ms | eff_GB/s | Gate\n";
        std::cout << "  ---------------------------------+--------+------------------+------------+-------------+-----------+---------+---------+----------+-----\n";

        bool all_passed = true;
        for (const auto& r : primary_results) {
            if (!r.gate_passed) all_passed = false;
            std::ostringstream shape;
            shape << "[" << r.K << " x " << r.N << "]";
            std::cout << "  " << std::left << std::setw(32) << r.tensor_name
                      << " | " << std::setw(6) << r.type_name
                      << " | " << std::setw(16) << shape.str()
                      << " | " << std::right << std::setw(10) << fmt_mib(r.weight_bytes)
                      << " | " << std::scientific << std::setprecision(2) << std::setw(11) << r.max_abs_err
                      << " | " << std::setw(9) << r.rms_err
                      << " | " << std::fixed << std::setprecision(4) << std::setw(7) << r.avg_ms
                      << " | " << std::setw(7) << r.min_ms
                      << " | " << std::setprecision(2) << std::setw(8) << r.eff_gbps
                      << " | " << (r.gate_passed ? "PASS" : "FAIL") << "\n";
        }

        if (!dp4a_results.empty()) {
            std::cout << "\nQ8_0 DP4A (dotPacked4x8EXT on-the-fly Q8 activation quant) Comparison:\n";
            std::cout << "  Tensor                           | err vs FP32 CPU | err vs Q8_0 CPU |  avg_ms |  min_ms | eff_GB/s\n";
            std::cout << "  ---------------------------------+-----------------+-----------------+---------+---------+---------\n";
            for (const auto& r : dp4a_results) {
                std::cout << "  " << std::left << std::setw(32) << r.tensor_name
                          << " | " << std::right << std::scientific << std::setprecision(2) << std::setw(15) << r.max_abs_err
                          << " | " << std::setw(15) << r.max_abs_err_actq
                          << " | " << std::fixed << std::setprecision(4) << std::setw(7) << r.avg_ms
                          << " | " << std::setw(7) << r.min_ms
                          << " | " << std::setprecision(2) << std::setw(8) << r.eff_gbps << "\n";
            }
        }

        ctx.free_cmd_buffer(cmd);
        for (auto& kv : pipelines) {
            ctx.destroy_pipeline(kv.second);
        }

        const uint64_t val_errs = ctx.validation_errors();
        const uint64_t val_warns = ctx.validation_warnings();
        if (ctx.validation_enabled()) {
            std::cout << "\nValidation Summary : errors=" << val_errs
                      << ", warnings=" << val_warns << "\n";
            if (val_errs > 0) all_passed = false;
        }

        std::cout << "\nOverall Gate       : " << (all_passed ? "PASS" : "FAIL") << "\n";
        return all_passed ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }
}
