#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

struct VkHeapReport {
    uint32_t index = 0;
    uint32_t flags = 0;
    uint64_t size_bytes = 0;
    uint64_t budget_bytes = 0;
    uint64_t usage_bytes = 0;
};

struct VkMemTypeReport {
    uint32_t index = 0;
    uint32_t heap_index = 0;
    uint32_t property_flags = 0;
};

struct VkCoopMatrixMode {
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    std::string a_type;
    std::string b_type;
    std::string c_type;
    std::string result_type;
    bool saturating_accum = false;
    std::string scope;
};

struct VkProbeResult {
    bool success = false;
    std::string error;

    uint32_t instance_api_version = 0;
    uint32_t device_api_version = 0;
    uint32_t driver_version = 0;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    std::string device_name;
    std::string device_type;
    std::string driver_name;
    std::string driver_info;
    std::string conformance_version;

    uint32_t default_subgroup_size = 0;
    uint32_t min_subgroup_size = 0;
    uint32_t max_subgroup_size = 0;
    bool subgroup_size_control = false;
    bool compute_full_subgroups = false;
    bool subgroup_arithmetic = false;
    bool subgroup_shuffle = false;
    bool subgroup_vote = false;
    bool subgroup_ballot = false;

    bool ext_memory_budget = false;
    bool khr_cooperative_matrix = false;
    bool coop_matrix_feature = false;
    bool coop_matrix_robust_buffer = false;
    bool shader_float16 = false;
    bool shader_int8 = false;
    bool storage_buffer_16bit = false;
    bool storage_buffer_8bit = false;
    bool int8_dot_unsigned_accel = false;
    bool int8_dot_signed_accel = false;
    bool int8_dot_mixed_accel = false;

    uint32_t max_compute_shared_memory = 0;
    uint32_t max_compute_workgroup_invocations = 0;
    uint32_t max_compute_workgroup_size[3] = {0, 0, 0};
    uint32_t max_push_constants_size = 0;
    uint64_t max_memory_allocation_size = 0;
    uint64_t max_buffer_size = 0;
    uint32_t max_storage_buffer_range = 0;

    std::vector<VkHeapReport> heaps;
    std::vector<VkMemTypeReport> memory_types;
    std::vector<VkCoopMatrixMode> coop_modes;

    bool has_rebar_device_local_host_visible() const;
    uint64_t device_local_vram_size() const;
    uint64_t device_local_vram_budget() const;
};

VkProbeResult probe_vulkan_device(int preferred_device_index = -1);
std::string format_vk_probe_summary(const VkProbeResult& res);
std::string format_vk_probe_markdown(const VkProbeResult& res);

} // namespace qwen4
