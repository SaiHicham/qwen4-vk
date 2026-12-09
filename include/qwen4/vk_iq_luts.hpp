#pragma once

#include "qwen4/gguf.hpp"
#include "qwen4/vk_alloc.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>

namespace qwen4 {

struct alignas(8) GpuMoeTable {
    uint64_t gate_ptrs[8] = {};
    uint64_t up_ptrs[8] = {};
    uint64_t down_ptrs[8] = {};
    float weights[8] = {};
    uint32_t count = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(GpuMoeTable) == 232, "GpuMoeTable size must match GLSL MoeTableRef");

struct alignas(4) RouterReadback {
    uint32_t top_ids[8] = {};
    float top_weights[8] = {};
    uint32_t hit_count = 0;
    uint32_t miss_count = 0;
};
static_assert(sizeof(RouterReadback) == 72, "RouterReadback size must match GLSL RouterOutRef");

struct IqLutTable {
    GpuTensor storage;
    VkDeviceAddress iq1s_grid = 0;
    VkDeviceAddress iq2xxs_grid = 0;
    VkDeviceAddress iq2xs_grid = 0;
    VkDeviceAddress iq2s_grid = 0;
    VkDeviceAddress iq3xxs_grid = 0;
    VkDeviceAddress iq3s_grid = 0;
    VkDeviceAddress ksigns_iq2xs = 0;

    VkDeviceAddress grid_for(GgmlType type) const {
        switch (type) {
            case GgmlType::IQ1_M:   return iq1s_grid;
            case GgmlType::IQ2_XXS: return iq2xxs_grid;
            case GgmlType::IQ2_XS:  return iq2xs_grid;
            case GgmlType::IQ2_S:   return iq2s_grid;
            case GgmlType::IQ3_XXS: return iq3xxs_grid;
            case GgmlType::IQ3_S:   return iq3s_grid;
            default:                return 0;
        }
    }
};

IqLutTable upload_iq_luts(VkAllocator& alloc);

} // namespace qwen4
