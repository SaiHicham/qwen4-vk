#pragma once

#include "qwen4/gguf.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace qwen4 {

struct CpuExpertWork {
    uint32_t expert_id = 0;
    uint32_t pair_offset = 0;
    uint32_t pair_count = 0;
};

// AVX2 + FMA3 quantized dot product for IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S.
// Falls back to scalar dot_quant_row for non-IQ formats.
float dot_iq_row_avx2(GgmlType type, const uint8_t* row_ptr, const float* x, int64_t n);

class CpuMoePool {
public:
    explicit CpuMoePool(uint32_t num_threads = 0);
    ~CpuMoePool();

    CpuMoePool(const CpuMoePool&) = delete;
    CpuMoePool& operator=(const CpuMoePool&) = delete;
    CpuMoePool(CpuMoePool&&) = delete;
    CpuMoePool& operator=(CpuMoePool&&) = delete;

    uint32_t thread_count() const { return num_threads_; }

    // Parallel execution across (n_experts * rows) for gate+up+SiLU -> down+scale+sum.
    // Zero heap allocations per call. `out_sum` has `n_embd` (w_down.ne[1]) floats.
    void run_experts(
        const TensorView& w_gate,
        const TensorView& w_up,
        const TensorView& w_down,
        const uint32_t* expert_ids,
        const float* weights,
        uint32_t n_experts,
        const float* x_mixed,
        float* out_sum);

    // Parallel execution across a batched chunk (up to B=128 tokens, 1024 total pairs).
    // Zeros out_batch[B * n_embd] cleanly and accumulates all listed (expert_id, tok, weight) work.
    void run_expert_batch(
        const TensorView& w_gate,
        const TensorView& w_up,
        const TensorView& w_down,
        const uint32_t* pair_expert_ids,
        const uint32_t* pair_tok_ids,
        const float* pair_weights,
        uint32_t n_pairs,
        const float* mixed_batch,
        float* out_batch,
        uint32_t B);

private:
    static constexpr uint32_t kMaxActiveExperts = 8;
    static constexpr uint32_t kMaxBatchToks = 2048;
    static constexpr uint32_t kMaxBatchPairs = 16384;
    static constexpr uint32_t kMaxFfn = 2048;
    static constexpr uint32_t kMaxEmbd = 4096;
    static constexpr uint32_t kGateChunkRows = 16;
    static constexpr uint32_t kDownChunkRows = 32;

    struct BatchExpertGroup {
        uint32_t expert_id = 0;
        uint32_t pair_start = 0;
        uint32_t pair_count = 0; // 1..4
    };

    struct JobDesc {
        uint32_t phase = 0; // 1 = gate+up+SiLU, 2 = down+scale+sum, 3 = batch gate+up+SiLU, 4 = batch down+sum
        const TensorView* w_gate = nullptr;
        const TensorView* w_up = nullptr;
        const TensorView* w_down = nullptr;
        const uint32_t* expert_ids = nullptr;
        const float* weights = nullptr;
        uint32_t n_experts = 0;
        const float* x_mixed = nullptr;
        float* out_sum = nullptr;
        const uint32_t* pair_expert_ids = nullptr;
        const uint32_t* pair_tok_ids = nullptr;
        const float* pair_weights = nullptr;
        uint32_t n_pairs = 0;
        uint32_t n_groups = 0;
        uint32_t batch_active_tok_count = 0;
        uint32_t n_ff = 0;
        uint32_t n_embd = 0;
        uint32_t chunks_per_expert = 0;
        uint32_t down_chunks = 0;
        uint32_t total_tasks = 0;
    };

    void worker_loop(uint32_t worker_idx);
    void execute_task_range(uint32_t start_task, uint32_t total_tasks);
    void run_parallel(uint32_t total_tasks);

    uint32_t num_threads_ = 1;
    std::vector<std::thread> workers_;

    std::vector<float> inter_;
    std::vector<float> batch_inter_;
    std::vector<BatchExpertGroup> batch_groups_;
    std::vector<uint32_t> batch_active_toks_;
    std::vector<uint32_t> batch_tok_counts_;
    std::vector<uint32_t> batch_tok_pairs_;
    std::vector<float> batch_tok_weights_;

    JobDesc job_;
    std::atomic<uint64_t> epoch_{0};
    std::atomic<uint32_t> next_task_{0};
    std::atomic<uint32_t> done_count_{0};
    std::atomic<bool> stop_{false};
    std::mutex cv_mu_;
    std::condition_variable cv_;
};

} // namespace qwen4
