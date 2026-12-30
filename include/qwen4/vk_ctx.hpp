#pragma once

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4 {

inline void vk_check(VkResult res, const char* what) {
    if (res != VK_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed with VkResult=" +
                                 std::to_string(static_cast<int32_t>(res)));
    }
}

struct VkContextConfig {
    bool enable_validation = false;
    bool prefer_dedicated_compute = true;
};

struct ComputePipeline {
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t push_constant_size = 0;
};

struct PipelineExecStats {
    uint64_t vgprs = 0;
    uint64_t sgprs = 0;
    uint64_t lds_bytes = 0;
    uint64_t scratch_bytes = 0;
    bool valid = false;
};

class VkContext;

class TimestampQueryPool {
public:
    TimestampQueryPool() = default;
    TimestampQueryPool(VkDevice device, uint32_t count, float timestamp_period_ns);
    ~TimestampQueryPool();

    TimestampQueryPool(const TimestampQueryPool&) = delete;
    TimestampQueryPool& operator=(const TimestampQueryPool&) = delete;
    TimestampQueryPool(TimestampQueryPool&& other) noexcept;
    TimestampQueryPool& operator=(TimestampQueryPool&& other) noexcept;

    void reset(VkCommandBuffer cmd, uint32_t first, uint32_t count) const;
    void write(VkCommandBuffer cmd, VkPipelineStageFlags2 stage, uint32_t query) const;
    std::vector<uint64_t> read_ticks(uint32_t first, uint32_t count) const;

    double ticks_to_ms(uint64_t delta_ticks) const {
        return static_cast<double>(delta_ticks) * static_cast<double>(timestamp_period_ns_) * 1e-6;
    }

    uint32_t capacity() const { return count_; }
    VkQueryPool handle() const { return pool_; }

private:
    void destroy();

    VkDevice device_ = VK_NULL_HANDLE;
    VkQueryPool pool_ = VK_NULL_HANDLE;
    uint32_t count_ = 0;
    float timestamp_period_ns_ = 1.0f;
};

class VkContext {
public:
    explicit VkContext(const VkContextConfig& cfg = {});
    ~VkContext();

    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;
    VkContext(VkContext&&) = delete;
    VkContext& operator=(VkContext&&) = delete;

    VkInstance instance() const { return instance_; }
    VkPhysicalDevice physical_device() const { return physical_device_; }
    VkDevice device() const { return device_; }
    VkQueue compute_queue() const { return compute_queue_; }
    uint32_t compute_queue_family() const { return compute_queue_family_; }
    uint32_t compute_queue_flags() const { return compute_queue_flags_; }
    uint32_t timestamp_valid_bits() const { return timestamp_valid_bits_; }
    VkCommandPool command_pool() const { return command_pool_; }

    bool has_dedicated_transfer_queue() const { return has_dedicated_transfer_; }
    bool has_cooperative_matrix() const { return has_coop_matrix_; }
    bool has_external_memory_host() const { return has_ext_mem_host_; }
    bool has_pipeline_exec_props() const { return has_pipeline_exec_props_; }
    uint64_t min_imported_host_pointer_alignment() const { return min_host_ptr_align_; }
    bool import_host_buffer(const void* host_ptr, uint64_t size_bytes,
                            VkBuffer& out_buf, VkDeviceMemory& out_mem, VkDeviceAddress& out_addr) const;
    VkQueue transfer_queue() const { return transfer_queue_; }
    uint32_t transfer_queue_family() const { return transfer_queue_family_; }
    VkSemaphore compute_timeline_sem() const { return timeline_sem_; }
    VkSemaphore transfer_timeline_sem() const { return transfer_timeline_sem_; }

    const std::string& device_name() const { return device_name_; }
    const std::string& driver_info() const { return driver_info_; }
    uint32_t api_version() const { return device_api_version_; }
    float timestamp_period_ns() const { return timestamp_period_ns_; }
    uint32_t max_push_constants_size() const { return max_push_constants_size_; }
    uint64_t max_buffer_size() const { return max_buffer_size_; }

    bool validation_enabled() const { return validation_active_; }
    uint64_t validation_errors() const { return validation_errors_.load(std::memory_order_relaxed); }
    uint64_t validation_warnings() const { return validation_warnings_.load(std::memory_order_relaxed); }

    TimestampQueryPool create_timestamp_pool(uint32_t count) const;

    // Enforces Wave32 (requiredSubgroupSize = 32 + REQUIRE_FULL_SUBGROUPS) and zero descriptor sets.
    ComputePipeline create_compute_pipeline(
        const std::string& spv_path,
        uint32_t push_constant_size,
        const VkSpecializationInfo* spec_info = nullptr,
        bool capture_stats = false) const;
    PipelineExecStats query_pipeline_stats(VkPipeline pipeline) const;
    void destroy_pipeline(ComputePipeline& p) const;

    VkCommandBuffer allocate_cmd_buffer() const;
    void free_cmd_buffer(VkCommandBuffer cmd) const;
    VkCommandBuffer allocate_transfer_cmd_buffer() const;
    void free_transfer_cmd_buffer(VkCommandBuffer cmd) const;

    void submit_and_wait(VkCommandBuffer cmd);

    uint64_t submit_compute_async(
        VkCommandBuffer cmd,
        VkSemaphore extra_wait_sem = VK_NULL_HANDLE,
        uint64_t extra_wait_val = 0,
        VkPipelineStageFlags2 wait_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    void wait_compute(uint64_t value) const;

    uint64_t submit_transfer_async(VkCommandBuffer cmd);
    void wait_transfer(uint64_t value) const;
    uint64_t transfer_completed_val() const;

    static void cmd_barrier_transfer_to_compute(VkCommandBuffer cmd);
    static void cmd_barrier_transfer_to_host(VkCommandBuffer cmd);
    static void cmd_barrier_compute_to_compute(VkCommandBuffer cmd);
    static void cmd_barrier_compute_to_host(VkCommandBuffer cmd);

private:
    static VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT types,
        const VkDebugUtilsMessengerCallbackDataEXT* data,
        void* user_data);

    void cleanup();

    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue compute_queue_ = VK_NULL_HANDLE;
    VkQueue transfer_queue_ = VK_NULL_HANDLE;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkCommandPool transfer_command_pool_ = VK_NULL_HANDLE;
    VkSemaphore timeline_sem_ = VK_NULL_HANDLE;
    VkSemaphore transfer_timeline_sem_ = VK_NULL_HANDLE;
    uint64_t timeline_value_ = 0;
    uint64_t transfer_timeline_value_ = 0;

    uint32_t compute_queue_family_ = 0;
    uint32_t compute_queue_flags_ = 0;
    uint32_t transfer_queue_family_ = 0;
    bool has_dedicated_transfer_ = false;
    bool has_coop_matrix_ = false;
    bool has_ext_mem_host_ = false;
    bool has_pipeline_exec_props_ = false;
    uint64_t min_host_ptr_align_ = 4096;
    uint32_t timestamp_valid_bits_ = 0;
    uint32_t device_api_version_ = 0;
    float timestamp_period_ns_ = 1.0f;
    uint32_t max_push_constants_size_ = 0;
    uint64_t max_buffer_size_ = 0;
    std::string device_name_;
    std::string driver_info_;

    bool validation_active_ = false;
    std::atomic<uint64_t> validation_errors_{0};
    std::atomic<uint64_t> validation_warnings_{0};
};

} // namespace qwen4
