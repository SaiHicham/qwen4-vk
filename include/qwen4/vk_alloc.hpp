#pragma once

#include "qwen4/gguf.hpp"
#include "qwen4/vk_ctx.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

namespace qwen4 {

using ggml_type = GgmlType;

enum class MemoryPoolKind {
    DeviceLocal,
    ReBar,
    HostCached,
};

struct GpuTensor {
    VkDeviceAddress addr = 0;
    uint64_t bytes = 0;
    ggml_type type = GgmlType::F32;
    uint32_t ne[4] = {1, 1, 1, 1};

    MemoryPoolKind pool = MemoryPoolKind::DeviceLocal;
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t buffer_offset = 0;
    void* mapped = nullptr; // non-null for ReBar allocations
};

struct VkAllocatorConfig {
    uint64_t device_slab_bytes = 512ull * 1024ull * 1024ull; // clamped <= 1.5 GiB
    uint64_t rebar_slab_bytes = 64ull * 1024ull * 1024ull;   // clamped <= 1.5 GiB
    uint64_t staging_ring_bytes = 64ull * 1024ull * 1024ull; // 64 MiB default
};

struct SelectedMemTypeInfo {
    uint32_t memory_type_index = UINT32_MAX;
    uint32_t heap_index = UINT32_MAX;
    VkMemoryPropertyFlags property_flags = 0;
};

struct HeapBudgetInfo {
    uint32_t index = 0;
    uint32_t flags = 0;
    uint64_t size_bytes = 0;
    uint64_t budget_bytes = 0;
    uint64_t usage_bytes = 0;
};

struct MemoryBudgetSnapshot {
    std::vector<HeapBudgetInfo> heaps;
    uint32_t device_slab_count = 0;
    uint64_t device_reserved_bytes = 0;
    uint64_t device_used_bytes = 0;
    uint32_t rebar_slab_count = 0;
    uint64_t rebar_reserved_bytes = 0;
    uint64_t rebar_used_bytes = 0;
};

class VkAllocator {
public:
    static constexpr uint64_t kMaxSlabBytes = 1536ull * 1024ull * 1024ull; // 1.50 GiB (< 2.00 GiB cap)
    static constexpr uint64_t kSubAllocAlignment = 256ull;
    static constexpr uint64_t kDefaultStagingRingBytes = 64ull * 1024ull * 1024ull;

    VkAllocator(VkContext& ctx, const VkAllocatorConfig& cfg = {});
    ~VkAllocator();

    VkAllocator(const VkAllocator&) = delete;
    VkAllocator& operator=(const VkAllocator&) = delete;
    VkAllocator(VkAllocator&&) = delete;
    VkAllocator& operator=(VkAllocator&&) = delete;

    GpuTensor alloc(
        MemoryPoolKind pool,
        uint64_t bytes,
        ggml_type type = GgmlType::F32,
        const uint32_t ne[4] = nullptr);

    // Allocate an exact-sized DeviceLocal slab (cursor = capacity) for large tensors or paged KV slabs.
    GpuTensor alloc_dedicated_slab(
        uint64_t bytes,
        ggml_type type = GgmlType::F32,
        const uint32_t ne[4] = nullptr);

    // Allocate an exact-sized pinned HOST_CACHED|HOST_COHERENT slab with BDA for offloaded KV pages.
    GpuTensor alloc_dedicated_host_slab(
        uint64_t bytes,
        ggml_type type = GgmlType::F32,
        const uint32_t ne[4] = nullptr);

    void begin_upload_batch();
    void end_upload_batch();

    void upload_to_device(const GpuTensor& dst, const void* src_data, uint64_t bytes);

    GpuTensor upload_tensor(const TensorView& tv, MemoryPoolKind pool = MemoryPoolKind::DeviceLocal);

    MemoryBudgetSnapshot query_memory_budget() const;

    const SelectedMemTypeInfo& device_mem_type() const { return device_mem_info_; }
    const SelectedMemTypeInfo& rebar_mem_type() const { return rebar_mem_info_; }
    const SelectedMemTypeInfo& host_cached_mem_type() const { return host_cached_mem_info_; }
    const SelectedMemTypeInfo& staging_mem_type() const { return staging_mem_info_; }
    uint64_t staging_ring_bytes() const { return staging_ring_bytes_; }
    uint64_t staging_upload_chunks() const { return staging_upload_chunks_; }

private:
    struct Slab {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceAddress base_addr = 0;
        uint64_t capacity = 0;
        uint64_t cursor = 0;
        void* mapped = nullptr;
    };

    SelectedMemTypeInfo select_memory_type(
        uint32_t type_bits,
        VkMemoryPropertyFlags required_flags,
        VkMemoryPropertyFlags avoid_flags,
        bool require_large_heap_if_rebar) const;

    Slab create_slab(
        uint64_t size_bytes,
        VkBufferUsageFlags usage,
        const SelectedMemTypeInfo& mem_info,
        bool need_bda,
        bool map_host);

    void cleanup();
    void flush_upload_batch();

    struct PendingCopy {
        VkBuffer dst_buffer = VK_NULL_HANDLE;
        VkBufferCopy region{};
    };

    VkContext& ctx_;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    uint64_t device_slab_bytes_ = 0;
    uint64_t rebar_slab_bytes_ = 0;
    uint64_t staging_ring_bytes_ = 0;

    SelectedMemTypeInfo device_mem_info_;
    SelectedMemTypeInfo rebar_mem_info_;
    SelectedMemTypeInfo host_cached_mem_info_;
    SelectedMemTypeInfo staging_mem_info_;

    std::vector<Slab> device_slabs_;
    std::vector<Slab> rebar_slabs_;
    std::vector<Slab> host_cached_slabs_;

    VkBuffer staging_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem_ = VK_NULL_HANDLE;
    void* staging_mapped_ = nullptr;
    uint64_t ring_head_ = 0;
    uint64_t staging_upload_chunks_ = 0;
    bool upload_batch_active_ = false;
    std::vector<PendingCopy> pending_copies_;
    VkCommandBuffer upload_cmd_ = VK_NULL_HANDLE;
};

} // namespace qwen4
