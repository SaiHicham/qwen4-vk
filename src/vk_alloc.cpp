#include "qwen4/vk_alloc.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace qwen4 {
namespace {

constexpr VkMemoryPropertyFlags kAmdDeviceCoherent = 0x00000040u;
constexpr VkMemoryPropertyFlags kAmdDeviceUncached = 0x00000080u;

uint64_t align_up(uint64_t v, uint64_t alignment) {
    return (v + alignment - 1ull) & ~(alignment - 1ull);
}

constexpr VkBufferUsageFlags kSlabBufferUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
    VK_BUFFER_USAGE_TRANSFER_DST_BIT |
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

constexpr VkBufferUsageFlags kStagingBufferUsage =
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
    VK_BUFFER_USAGE_TRANSFER_DST_BIT;

} // namespace

VkAllocator::VkAllocator(VkContext& ctx, const VkAllocatorConfig& cfg)
    : ctx_(ctx),
      device_slab_bytes_(std::clamp(cfg.device_slab_bytes, kSubAllocAlignment, kMaxSlabBytes)),
      rebar_slab_bytes_(std::clamp(cfg.rebar_slab_bytes, kSubAllocAlignment, kMaxSlabBytes)),
      staging_ring_bytes_(std::clamp(cfg.staging_ring_bytes, 1024ull * 1024ull, kMaxSlabBytes)) {
    try {
        vkGetPhysicalDeviceMemoryProperties(ctx_.physical_device(), &mem_props_);

        // Query buffer memoryTypeBits using small probe buffers destroyed immediately.
        auto probe_type_bits = [&](VkBufferUsageFlags usage) -> uint32_t {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = 4096;
            bci.usage = usage;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VkBuffer tmp = VK_NULL_HANDLE;
            vk_check(vkCreateBuffer(ctx_.device(), &bci, nullptr, &tmp), "vkCreateBuffer(probe)");
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(ctx_.device(), tmp, &req);
            vkDestroyBuffer(ctx_.device(), tmp, nullptr);
            return req.memoryTypeBits;
        };

        const uint32_t slab_bits = probe_type_bits(kSlabBufferUsage);
        const uint32_t stg_bits = probe_type_bits(kStagingBufferUsage);

        device_mem_info_ = select_memory_type(
            slab_bits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            false);

        rebar_mem_info_ = select_memory_type(
            slab_bits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            0,
            true);

        host_cached_mem_info_ = select_memory_type(
            slab_bits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false);

        staging_mem_info_ = select_memory_type(
            stg_bits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false);

        // Allocate the persistent 64 MiB host-visible staging ring (no BDA required).
        Slab stg = create_slab(staging_ring_bytes_, kStagingBufferUsage, staging_mem_info_, false, true);
        staging_buf_ = stg.buffer;
        staging_mem_ = stg.memory;
        staging_mapped_ = stg.mapped;

        upload_cmd_ = ctx_.allocate_cmd_buffer();
    } catch (...) {
        cleanup();
        throw;
    }
}

VkAllocator::~VkAllocator() {
    cleanup();
}

void VkAllocator::cleanup() {
    VkDevice dev = ctx_.device();
    if (dev == VK_NULL_HANDLE) return;

    vkDeviceWaitIdle(dev);

    pending_copies_.clear();
    upload_batch_active_ = false;

    if (upload_cmd_ != VK_NULL_HANDLE) {
        ctx_.free_cmd_buffer(upload_cmd_);
        upload_cmd_ = VK_NULL_HANDLE;
    }

    if (staging_mapped_ != nullptr && staging_mem_ != VK_NULL_HANDLE) {
        vkUnmapMemory(dev, staging_mem_);
        staging_mapped_ = nullptr;
    }
    if (staging_buf_ != VK_NULL_HANDLE) {
        vkDestroyBuffer(dev, staging_buf_, nullptr);
        staging_buf_ = VK_NULL_HANDLE;
    }
    if (staging_mem_ != VK_NULL_HANDLE) {
        vkFreeMemory(dev, staging_mem_, nullptr);
        staging_mem_ = VK_NULL_HANDLE;
    }

    auto free_slabs = [&](std::vector<Slab>& slabs) {
        for (auto& s : slabs) {
            if (s.mapped != nullptr && s.memory != VK_NULL_HANDLE) {
                vkUnmapMemory(dev, s.memory);
                s.mapped = nullptr;
            }
            if (s.buffer != VK_NULL_HANDLE) {
                vkDestroyBuffer(dev, s.buffer, nullptr);
                s.buffer = VK_NULL_HANDLE;
            }
            if (s.memory != VK_NULL_HANDLE) {
                vkFreeMemory(dev, s.memory, nullptr);
                s.memory = VK_NULL_HANDLE;
            }
        }
        slabs.clear();
    };
    free_slabs(host_cached_slabs_);
    free_slabs(rebar_slabs_);
    free_slabs(device_slabs_);
}

SelectedMemTypeInfo VkAllocator::select_memory_type(
    uint32_t type_bits,
    VkMemoryPropertyFlags required_flags,
    VkMemoryPropertyFlags avoid_flags,
    bool require_large_heap_if_rebar) const {
    int best_idx = -1;
    int best_score = std::numeric_limits<int>::min();

    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) == 0) continue;

        const auto& mt = mem_props_.memoryTypes[i];
        const VkMemoryPropertyFlags flags = mt.propertyFlags;

        // Required properties must all be present.
        if ((flags & required_flags) != required_flags) continue;

        // Critical on AMD RDNA3: reject DEVICE_UNCACHED_BIT_AMD so GPU shaders stay L1/L2 cached!
        if ((flags & kAmdDeviceUncached) != 0) continue;

        const uint64_t heap_size = (mt.heapIndex < mem_props_.memoryHeapCount)
                                       ? mem_props_.memoryHeaps[mt.heapIndex].size
                                       : 0;
        if (require_large_heap_if_rebar && heap_size < (512ull << 20)) {
            continue;
        }

        int score = 0;
        if ((flags & avoid_flags) == 0) score += 1000;
        if ((flags & kAmdDeviceCoherent) == 0) score += 500;
        if (flags == required_flags) score += 100;
        // Slight preference against HOST_CACHED for DeviceLocal/ReBar unless needed,
        // and slight preference for non-uncached coherent staging.
        if ((flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) == 0) score += 10;

        if (score > best_score) {
            best_score = score;
            best_idx = static_cast<int>(i);
        }
    }

    if (best_idx < 0) {
        throw std::runtime_error("Failed to find suitable Vulkan memory type (required_flags=0x" +
                                 std::to_string(required_flags) + ")");
    }

    SelectedMemTypeInfo info;
    info.memory_type_index = static_cast<uint32_t>(best_idx);
    info.heap_index = mem_props_.memoryTypes[best_idx].heapIndex;
    info.property_flags = mem_props_.memoryTypes[best_idx].propertyFlags;
    return info;
}

VkAllocator::Slab VkAllocator::create_slab(
    uint64_t size_bytes,
    VkBufferUsageFlags usage,
    const SelectedMemTypeInfo& mem_info,
    bool need_bda,
    bool map_host) {
    if (size_bytes == 0 || size_bytes > kMaxSlabBytes) {
        throw std::runtime_error("Invalid slab size: " + std::to_string(size_bytes) +
                                 " (max " + std::to_string(kMaxSlabBytes) + ")");
    }

    Slab s;
    s.capacity = size_bytes;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size_bytes;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(ctx_.device(), &bci, nullptr, &s.buffer), "vkCreateBuffer(slab)");

    try {
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx_.device(), s.buffer, &req);
        if ((req.memoryTypeBits & (1u << mem_info.memory_type_index)) == 0) {
            throw std::runtime_error("Selected memory type incompatible with slab buffer");
        }

        VkMemoryAllocateFlagsInfo afi{};
        afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        afi.flags = need_bda ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0u;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = need_bda ? &afi : nullptr;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mem_info.memory_type_index;

        vk_check(vkAllocateMemory(ctx_.device(), &mai, nullptr, &s.memory), "vkAllocateMemory(slab)");
        vk_check(vkBindBufferMemory(ctx_.device(), s.buffer, s.memory, 0), "vkBindBufferMemory(slab)");

        if (need_bda) {
            VkBufferDeviceAddressInfo bdai{};
            bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
            bdai.buffer = s.buffer;
            s.base_addr = vkGetBufferDeviceAddress(ctx_.device(), &bdai);
            if (s.base_addr == 0 || (s.base_addr % kSubAllocAlignment) != 0) {
                throw std::runtime_error("Invalid or misaligned BDA base address from driver");
            }
        }

        if (map_host) {
            vk_check(vkMapMemory(ctx_.device(), s.memory, 0, size_bytes, 0, &s.mapped), "vkMapMemory(slab)");
        }
    } catch (...) {
        if (s.mapped != nullptr && s.memory != VK_NULL_HANDLE) {
            vkUnmapMemory(ctx_.device(), s.memory);
        }
        if (s.buffer != VK_NULL_HANDLE) vkDestroyBuffer(ctx_.device(), s.buffer, nullptr);
        if (s.memory != VK_NULL_HANDLE) vkFreeMemory(ctx_.device(), s.memory, nullptr);
        throw;
    }

    return s;
}

GpuTensor VkAllocator::alloc(
    MemoryPoolKind pool,
    uint64_t bytes,
    ggml_type type,
    const uint32_t ne[4]) {
    if (bytes > kMaxSlabBytes) {
        throw std::runtime_error("Allocation exceeds kMaxSlabBytes (1.5 GiB): " + std::to_string(bytes));
    }

    const uint64_t aligned_bytes = align_up(std::max<uint64_t>(bytes, kSubAllocAlignment), kSubAllocAlignment);

    std::vector<Slab>& slabs =
        (pool == MemoryPoolKind::DeviceLocal) ? device_slabs_
        : (pool == MemoryPoolKind::ReBar ? rebar_slabs_ : host_cached_slabs_);
    const uint64_t default_slab =
        (pool == MemoryPoolKind::DeviceLocal) ? device_slab_bytes_ : rebar_slab_bytes_;
    const SelectedMemTypeInfo& mem_info =
        (pool == MemoryPoolKind::DeviceLocal) ? device_mem_info_
        : (pool == MemoryPoolKind::ReBar ? rebar_mem_info_ : host_cached_mem_info_);
    const bool map_host = (pool != MemoryPoolKind::DeviceLocal);

    Slab* target_slab = nullptr;
    uint64_t offset = 0;

    for (auto& s : slabs) {
        const uint64_t aligned_cursor = align_up(s.cursor, kSubAllocAlignment);
        if (aligned_cursor + aligned_bytes <= s.capacity) {
            target_slab = &s;
            offset = aligned_cursor;
            break;
        }
    }

    if (target_slab == nullptr) {
        const uint64_t slab_cap = std::min(
            kMaxSlabBytes,
            std::max(default_slab, align_up(aligned_bytes, 4ull * 1024ull * 1024ull)));
        slabs.push_back(create_slab(slab_cap, kSlabBufferUsage, mem_info, true, map_host));
        target_slab = &slabs.back();
        offset = 0;
    }

    target_slab->cursor = offset + aligned_bytes;

    GpuTensor t;
    t.addr = target_slab->base_addr + offset;
    t.bytes = bytes;
    t.type = type;
    if (ne != nullptr) {
        for (int i = 0; i < 4; ++i) t.ne[i] = ne[i];
    } else {
        t.ne[0] = static_cast<uint32_t>(std::min<uint64_t>(bytes, UINT32_MAX));
        t.ne[1] = 1;
        t.ne[2] = 1;
        t.ne[3] = 1;
    }
    t.pool = pool;
    t.buffer = target_slab->buffer;
    t.buffer_offset = offset;
    t.mapped = target_slab->mapped ? static_cast<uint8_t*>(target_slab->mapped) + offset : nullptr;
    return t;
}

GpuTensor VkAllocator::alloc_dedicated_slab(
    uint64_t bytes,
    ggml_type type,
    const uint32_t ne[4]) {
    if (bytes == 0 || bytes > kMaxSlabBytes) {
        throw std::runtime_error("alloc_dedicated_slab: size out of range: " + std::to_string(bytes));
    }
    const uint64_t aligned = align_up(std::max<uint64_t>(bytes, kSubAllocAlignment), 65536ull);
    device_slabs_.push_back(create_slab(aligned, kSlabBufferUsage, device_mem_info_, true, false));
    Slab& s = device_slabs_.back();
    s.cursor = s.capacity;

    GpuTensor t;
    t.addr = s.base_addr;
    t.bytes = bytes;
    t.type = type;
    if (ne != nullptr) {
        for (int i = 0; i < 4; ++i) t.ne[i] = ne[i];
    } else {
        t.ne[0] = static_cast<uint32_t>(std::min<uint64_t>(bytes, UINT32_MAX));
        t.ne[1] = 1;
        t.ne[2] = 1;
        t.ne[3] = 1;
    }
    t.pool = MemoryPoolKind::DeviceLocal;
    t.buffer = s.buffer;
    t.buffer_offset = 0;
    t.mapped = nullptr;
    return t;
}

GpuTensor VkAllocator::alloc_dedicated_host_slab(
    uint64_t bytes,
    ggml_type type,
    const uint32_t ne[4]) {
    if (bytes == 0 || bytes > kMaxSlabBytes) {
        throw std::runtime_error("alloc_dedicated_host_slab: size out of range: " + std::to_string(bytes));
    }
    const uint64_t aligned = align_up(std::max<uint64_t>(bytes, kSubAllocAlignment), 65536ull);
    host_cached_slabs_.push_back(create_slab(aligned, kSlabBufferUsage, host_cached_mem_info_, true, true));
    Slab& s = host_cached_slabs_.back();
    s.cursor = s.capacity;

    GpuTensor t;
    t.addr = s.base_addr;
    t.bytes = bytes;
    t.type = type;
    if (ne != nullptr) {
        for (int i = 0; i < 4; ++i) t.ne[i] = ne[i];
    } else {
        t.ne[0] = static_cast<uint32_t>(std::min<uint64_t>(bytes, UINT32_MAX));
        t.ne[1] = 1;
        t.ne[2] = 1;
        t.ne[3] = 1;
    }
    t.pool = MemoryPoolKind::HostCached;
    t.buffer = s.buffer;
    t.buffer_offset = 0;
    t.mapped = s.mapped;
    return t;
}

void VkAllocator::begin_upload_batch() {
    if (!pending_copies_.empty()) {
        flush_upload_batch();
    }
    ring_head_ = 0;
    upload_batch_active_ = true;
}

void VkAllocator::end_upload_batch() {
    if (!pending_copies_.empty()) {
        flush_upload_batch();
    }
    upload_batch_active_ = false;
}

void VkAllocator::flush_upload_batch() {
    if (pending_copies_.empty()) {
        ring_head_ = 0;
        return;
    }

    vk_check(vkResetCommandBuffer(upload_cmd_, 0), "vkResetCommandBuffer(upload)");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(upload_cmd_, &cbbi), "vkBeginCommandBuffer(upload)");

    // Group copy regions by distinct destination buffer so each slab gets a single vkCmdCopyBuffer.
    std::vector<VkBuffer> unique_bufs;
    unique_bufs.reserve(16);
    for (const auto& pc : pending_copies_) {
        if (std::find(unique_bufs.begin(), unique_bufs.end(), pc.dst_buffer) == unique_bufs.end()) {
            unique_bufs.push_back(pc.dst_buffer);
        }
    }
    std::vector<VkBufferCopy> group;
    group.reserve(pending_copies_.size());
    for (VkBuffer buf : unique_bufs) {
        group.clear();
        for (const auto& pc : pending_copies_) {
            if (pc.dst_buffer == buf) {
                group.push_back(pc.region);
            }
        }
        vkCmdCopyBuffer(upload_cmd_, staging_buf_, buf, static_cast<uint32_t>(group.size()), group.data());
    }

    ctx_.cmd_barrier_transfer_to_compute(upload_cmd_);
    vk_check(vkEndCommandBuffer(upload_cmd_), "vkEndCommandBuffer(upload)");

    ctx_.submit_and_wait(upload_cmd_);
    pending_copies_.clear();
    ring_head_ = 0;
}

void VkAllocator::upload_to_device(const GpuTensor& dst, const void* src_data, uint64_t bytes) {
    if (bytes == 0) return;
    if (src_data == nullptr) {
        throw std::runtime_error("upload_to_device: src_data is null");
    }
    if (bytes > dst.bytes) {
        throw std::runtime_error("upload_to_device: source bytes exceed GpuTensor size");
    }

    if (dst.pool != MemoryPoolKind::DeviceLocal) {
        if (!dst.mapped) {
            throw std::runtime_error("Host-mapped GpuTensor has null mapped pointer");
        }
        std::memcpy(dst.mapped, src_data, static_cast<size_t>(bytes));
        return;
    }

    const uint8_t* src_bytes = static_cast<const uint8_t*>(src_data);
    uint64_t copied = 0;
    const bool auto_flush = !upload_batch_active_;

    while (copied < bytes) {
        uint64_t tail_avail = (ring_head_ < staging_ring_bytes_) ? (staging_ring_bytes_ - ring_head_) : 0ull;
        if (tail_avail < kSubAllocAlignment) {
            flush_upload_batch();
            tail_avail = staging_ring_bytes_;
        }

        const uint64_t chunk = std::min(bytes - copied, tail_avail);
        const uint64_t ring_off = ring_head_;
        std::memcpy(static_cast<uint8_t*>(staging_mapped_) + ring_off, src_bytes + copied, static_cast<size_t>(chunk));

        VkBufferCopy region{};
        region.srcOffset = ring_off;
        region.dstOffset = dst.buffer_offset + copied;
        region.size = chunk;
        pending_copies_.push_back(PendingCopy{dst.buffer, region});

        ring_head_ += align_up(chunk, kSubAllocAlignment);
        copied += chunk;
        ++staging_upload_chunks_;

        if (ring_head_ >= staging_ring_bytes_) {
            flush_upload_batch();
        }
    }

    if (auto_flush && !pending_copies_.empty()) {
        flush_upload_batch();
    }
}

GpuTensor VkAllocator::upload_tensor(const TensorView& tv, MemoryPoolKind pool) {
    if (tv.data == nullptr) {
        throw std::runtime_error("upload_tensor: TensorView has null host data: " + tv.name);
    }
    uint32_t ne32[4] = {1, 1, 1, 1};
    for (int i = 0; i < 4; ++i) {
        if (tv.ne[i] > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Tensor dim exceeds uint32_t for " + tv.name);
        }
        ne32[i] = static_cast<uint32_t>(tv.ne[i]);
    }
    GpuTensor gt = (pool == MemoryPoolKind::DeviceLocal && tv.nbytes >= (128ull << 20))
                       ? alloc_dedicated_slab(tv.nbytes, tv.type, ne32)
                       : alloc(pool, tv.nbytes, tv.type, ne32);
    upload_to_device(gt, tv.data, tv.nbytes);
    return gt;
}

MemoryBudgetSnapshot VkAllocator::query_memory_budget() const {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;

    VkPhysicalDeviceMemoryProperties2 mp2{};
    mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    mp2.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(ctx_.physical_device(), &mp2);

    MemoryBudgetSnapshot snap;
    for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; ++i) {
        HeapBudgetInfo h;
        h.index = i;
        h.flags = mp2.memoryProperties.memoryHeaps[i].flags;
        h.size_bytes = mp2.memoryProperties.memoryHeaps[i].size;
        h.budget_bytes = budget.heapBudget[i];
        h.usage_bytes = budget.heapUsage[i];
        snap.heaps.push_back(h);
    }

    snap.device_slab_count = static_cast<uint32_t>(device_slabs_.size());
    for (const auto& s : device_slabs_) {
        snap.device_reserved_bytes += s.capacity;
        snap.device_used_bytes += s.cursor;
    }

    snap.rebar_slab_count = static_cast<uint32_t>(rebar_slabs_.size());
    for (const auto& s : rebar_slabs_) {
        snap.rebar_reserved_bytes += s.capacity;
        snap.rebar_used_bytes += s.cursor;
    }

    return snap;
}

} // namespace qwen4
