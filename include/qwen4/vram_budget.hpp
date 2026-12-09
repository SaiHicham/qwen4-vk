#pragma once

#include "qwen4/gguf.hpp"
#include "qwen4/vk_probe.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

struct VramBucket {
    std::string name;
    uint64_t bytes = 0;
    uint32_t tensor_count = 0;
    std::string residency;
};

struct ContextBudgetEstimate {
    uint64_t context_len = 0;
    uint64_t kv_bytes_fp16 = 0;
    uint64_t kv_bytes_int8 = 0;
    uint64_t indexer_bytes = 0;
};

struct VramBudgetPlan {
    uint64_t total_vram_bytes = 0;
    uint64_t available_vram_budget_bytes = 0;
    uint64_t hot_trunk_bytes = 0;
    uint64_t gdn_state_bytes = 0;
    uint64_t scratch_and_reserve_bytes = 0;
    uint64_t routed_experts_total_bytes = 0;
    uint32_t routed_experts_total_count = 0;
    uint64_t token_embd_bytes = 0;
    uint64_t ple_table_bytes = 0;
    uint64_t mtp_blk40_bytes = 0;

    std::vector<VramBucket> buckets;
    std::vector<ContextBudgetEstimate> context_estimates;

    uint64_t remaining_for_experts(uint64_t kv_and_indexer_bytes) const;
    uint32_t estimated_cached_experts(uint64_t kv_and_indexer_bytes) const;
};

VramBudgetPlan plan_vram_budget(const GgufArchive& archive, const VkProbeResult* vk_opt = nullptr);
std::string format_vram_budget_markdown(const VramBudgetPlan& plan);

} // namespace qwen4
