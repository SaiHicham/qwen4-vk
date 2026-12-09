#include "qwen4/vk_expert_cache.hpp"
#include "qwen4/quant.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace qwen4 {
namespace {

uint64_t align_up_256(uint64_t v) {
    return (v + 255ull) & ~255ull;
}

uint64_t align_up_1mib(uint64_t v) {
    constexpr uint64_t k1M = 1024ull * 1024ull;
    return (v + k1M - 1ull) & ~(k1M - 1ull);
}

} // namespace

VkExpertCache::Slab VkExpertCache::allocate_concurrent_vram_slab(uint64_t size_bytes, uint32_t mem_type_idx) const {
    Slab s;
    s.capacity = size_bytes;

    uint32_t qfs[2] = {ctx_->compute_queue_family(), ctx_->transfer_queue_family()};
    const bool concurrent = ctx_->has_dedicated_transfer_queue() && (qfs[0] != qfs[1]);

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size_bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = concurrent ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    bci.queueFamilyIndexCount = concurrent ? 2u : 0u;
    bci.pQueueFamilyIndices = concurrent ? qfs : nullptr;

    vk_check(vkCreateBuffer(ctx_->device(), &bci, nullptr, &s.buffer), "vkCreateBuffer(expert_cache_slab)");

    try {
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx_->device(), s.buffer, &req);
        if ((req.memoryTypeBits & (1u << mem_type_idx)) == 0) {
            throw std::runtime_error("DeviceLocal memory type incompatible with concurrent cache slab");
        }

        VkMemoryAllocateFlagsInfo afi{};
        afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &afi;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mem_type_idx;

        vk_check(vkAllocateMemory(ctx_->device(), &mai, nullptr, &s.memory), "vkAllocateMemory(expert_cache_slab)");
        vk_check(vkBindBufferMemory(ctx_->device(), s.buffer, s.memory, 0), "vkBindBufferMemory(expert_cache_slab)");

        VkBufferDeviceAddressInfo bdai{};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = s.buffer;
        s.base_addr = vkGetBufferDeviceAddress(ctx_->device(), &bdai);
    } catch (...) {
        if (s.buffer != VK_NULL_HANDLE) vkDestroyBuffer(ctx_->device(), s.buffer, nullptr);
        if (s.memory != VK_NULL_HANDLE) vkFreeMemory(ctx_->device(), s.memory, nullptr);
        throw;
    }

    return s;
}

VkExpertCache VkExpertCache::create(
    VkContext& ctx,
    VkAllocator& alloc,
    const std::vector<const TensorView*>& gate_exps,
    const std::vector<const TensorView*>& up_exps,
    const std::vector<const TensorView*>& down_exps,
    uint64_t requested_cache_mib) {
    const size_t n_layers = gate_exps.size();
    if (n_layers == 0 || up_exps.size() != n_layers || down_exps.size() != n_layers) {
        throw std::runtime_error("VkExpertCache: mismatched expert layer vector lengths");
    }

    VkExpertCache cache;
    cache.ctx_ = &ctx;

    try {
        // Determine WDDM-safe VRAM headroom
        const auto budget_snap = alloc.query_memory_budget();
        const uint32_t dev_heap = alloc.device_mem_type().heap_index;
        uint64_t live_budget = 7350ull << 20;
        uint64_t cur_usage = 0;
        if (dev_heap < budget_snap.heaps.size()) {
            live_budget = budget_snap.heaps[dev_heap].budget_bytes;
            cur_usage = budget_snap.heaps[dev_heap].usage_bytes;
        }

        constexpr uint64_t kWddmHardCap = 6550ull << 20;      // strictly <= 6,550 MiB (< 6.6 GiB)
        constexpr uint64_t kSafetyReserve = 800ull << 20;     // >= 800 MiB below live budget
        constexpr uint64_t kForceScratchBytes = 24ull << 20;  // 2 x 12 MiB ping-pong scratch
        constexpr uint64_t kDefaultTargetCache = 4100ull << 20; // ~90 slots/layer = 3,600 slots, ~220 MiB WDDM slack below 6.3 GiB budget

        const uint64_t live_safe = (live_budget > kSafetyReserve) ? (live_budget - kSafetyReserve) : 0;
        const uint64_t ceiling = std::min(kWddmHardCap, live_safe);
        const uint64_t headroom = (ceiling > cur_usage + kForceScratchBytes)
                                      ? (ceiling - cur_usage - kForceScratchBytes)
                                      : 0;

        uint64_t cache_budget = 0;
        if (requested_cache_mib == 0) {
            cache_budget = std::min(headroom, kDefaultTargetCache);
        } else if (requested_cache_mib == 1) {
            cache_budget = 0; // explicit 0-slot mode (pure CPU miss or scratch streaming)
        } else {
            cache_budget = std::min(headroom, requested_cache_mib << 20);
        }

        // Compute per-layer slot byte requirements
        cache.layers_.resize(n_layers);
        uint64_t slice_bytes = 0;
        for (size_t l = 0; l < n_layers; ++l) {
            LayerPool& lp = cache.layers_[l];
            lp.gate_bytes = gate_exps[l]->row_bytes() * gate_exps[l]->ne[1];
            lp.up_bytes   = up_exps[l]->row_bytes()   * up_exps[l]->ne[1];
            lp.down_bytes = down_exps[l]->row_bytes() * down_exps[l]->ne[1];
            lp.gate_stride = align_up_256(lp.gate_bytes);
            lp.up_stride   = align_up_256(lp.up_bytes);
            lp.down_stride = align_up_256(lp.down_bytes);
            lp.slot_stride = lp.gate_stride + lp.up_stride + lp.down_stride;
            slice_bytes += lp.slot_stride;
        }

        cache.slots_per_layer_ = (slice_bytes > 0)
                                     ? std::min<uint32_t>(256u, static_cast<uint32_t>(cache_budget / slice_bytes))
                                     : 0u;

        // Allocate 12 MiB ForceGpuStream scratch slab in DeviceLocal
        cache.scratch_slab_ = cache.allocate_concurrent_vram_slab(
            kForceScratchBytes, alloc.device_mem_type().memory_type_index);

        // Allocate 48 MiB (4 * 12 MiB) HOST_VISIBLE staging ring
        {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = kRingSlots * kRingSlotBytes;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            vk_check(vkCreateBuffer(ctx.device(), &bci, nullptr, &cache.staging_buf_),
                     "vkCreateBuffer(cache_staging_ring)");

            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(ctx.device(), cache.staging_buf_, &req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = alloc.staging_mem_type().memory_type_index;
            vk_check(vkAllocateMemory(ctx.device(), &mai, nullptr, &cache.staging_mem_),
                     "vkAllocateMemory(cache_staging_ring)");
            vk_check(vkBindBufferMemory(ctx.device(), cache.staging_buf_, cache.staging_mem_, 0),
                     "vkBindBufferMemory(cache_staging_ring)");
            void* mapped = nullptr;
            vk_check(vkMapMemory(ctx.device(), cache.staging_mem_, 0, kRingSlots * kRingSlotBytes, 0, &mapped),
                     "vkMapMemory(cache_staging_ring)");
            cache.staging_mapped_ = static_cast<uint8_t*>(mapped);

            for (uint32_t r = 0; r < kRingSlots; ++r) {
                cache.transfer_cmds_[r] = ctx.allocate_transfer_cmd_buffer();
            }
        }

        if (cache.slots_per_layer_ > 0) {
            // Group layer pools into <= 1.25 GiB slabs so no layer pool straddles a slab boundary.
            constexpr uint64_t kTargetSlabBytes = 1280ull * 1024ull * 1024ull; // 1.25 GiB < 2.00 GiB cap
            struct LayerSpan {
                size_t l_begin = 0;
                size_t l_end = 0;
                uint64_t total_bytes = 0;
            };
            std::vector<LayerSpan> spans;
            LayerSpan cur_span{0, 0, 0};
            for (size_t l = 0; l < n_layers; ++l) {
                const uint64_t lb = static_cast<uint64_t>(cache.slots_per_layer_) * cache.layers_[l].slot_stride;
                if (cur_span.l_end > cur_span.l_begin && cur_span.total_bytes + lb > kTargetSlabBytes) {
                    spans.push_back(cur_span);
                    cur_span = {l, l, 0};
                }
                cur_span.l_end = l + 1;
                cur_span.total_bytes += lb;
            }
            if (cur_span.l_end > cur_span.l_begin) {
                spans.push_back(cur_span);
            }

            const uint32_t mem_idx = alloc.device_mem_type().memory_type_index;
            for (const auto& sp : spans) {
                const uint64_t alloc_bytes = align_up_1mib(sp.total_bytes);
                Slab s = cache.allocate_concurrent_vram_slab(alloc_bytes, mem_idx);
                uint64_t off = 0;
                for (size_t l = sp.l_begin; l < sp.l_end; ++l) {
                    LayerPool& lp = cache.layers_[l];
                    lp.buffer = s.buffer;
                    lp.base_addr = s.base_addr + off;
                    lp.buffer_offset = off;
                    off += static_cast<uint64_t>(cache.slots_per_layer_) * lp.slot_stride;
                }
                cache.reserved_bytes_ += alloc_bytes;
                cache.cache_slabs_.push_back(s);
            }
        }

        cache.reset_cache();
        return cache;
    } catch (...) {
        cache.cleanup();
        throw;
    }
}

VkExpertCache::VkExpertCache(VkExpertCache&& other) noexcept
    : ctx_(other.ctx_),
      slots_per_layer_(other.slots_per_layer_),
      reserved_bytes_(other.reserved_bytes_),
      global_tick_(other.global_tick_),
      gpu_cache_map_(other.gpu_cache_map_),
      cache_slabs_(std::move(other.cache_slabs_)),
      layers_(std::move(other.layers_)),
      scratch_slab_(other.scratch_slab_),
      scratch_gate_stride_(other.scratch_gate_stride_),
      staging_buf_(other.staging_buf_),
      staging_mem_(other.staging_mem_),
      staging_mapped_(other.staging_mapped_),
      ring_idx_(other.ring_idx_),
      lookups_(other.lookups_),
      hits_(other.hits_),
      misses_(other.misses_),
      promotions_(other.promotions_),
      evictions_(other.evictions_) {
    for (uint32_t r = 0; r < kRingSlots; ++r) {
        transfer_cmds_[r] = other.transfer_cmds_[r];
        ring_done_vals_[r] = other.ring_done_vals_[r];
        other.transfer_cmds_[r] = VK_NULL_HANDLE;
        other.ring_done_vals_[r] = 0;
    }
    other.ctx_ = nullptr;
    other.gpu_cache_map_ = nullptr;
    other.scratch_slab_ = {};
    other.staging_buf_ = VK_NULL_HANDLE;
    other.staging_mem_ = VK_NULL_HANDLE;
    other.staging_mapped_ = nullptr;
}

VkExpertCache::~VkExpertCache() {
    cleanup();
}

void VkExpertCache::cleanup() {
    if (ctx_ == nullptr || ctx_->device() == VK_NULL_HANDLE) return;

    for (uint32_t r = 0; r < kRingSlots; ++r) {
        if (ring_done_vals_[r] > 0) {
            ctx_->wait_transfer(ring_done_vals_[r]);
            ring_done_vals_[r] = 0;
        }
        if (transfer_cmds_[r] != VK_NULL_HANDLE) {
            ctx_->free_transfer_cmd_buffer(transfer_cmds_[r]);
            transfer_cmds_[r] = VK_NULL_HANDLE;
        }
    }

    if (staging_mapped_ != nullptr && staging_mem_ != VK_NULL_HANDLE) {
        vkUnmapMemory(ctx_->device(), staging_mem_);
        staging_mapped_ = nullptr;
    }
    if (staging_buf_ != VK_NULL_HANDLE) {
        vkDestroyBuffer(ctx_->device(), staging_buf_, nullptr);
        staging_buf_ = VK_NULL_HANDLE;
    }
    if (staging_mem_ != VK_NULL_HANDLE) {
        vkFreeMemory(ctx_->device(), staging_mem_, nullptr);
        staging_mem_ = VK_NULL_HANDLE;
    }

    if (scratch_slab_.buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(ctx_->device(), scratch_slab_.buffer, nullptr);
        scratch_slab_.buffer = VK_NULL_HANDLE;
    }
    if (scratch_slab_.memory != VK_NULL_HANDLE) {
        vkFreeMemory(ctx_->device(), scratch_slab_.memory, nullptr);
        scratch_slab_.memory = VK_NULL_HANDLE;
    }

    for (auto& s : cache_slabs_) {
        if (s.buffer != VK_NULL_HANDLE) vkDestroyBuffer(ctx_->device(), s.buffer, nullptr);
        if (s.memory != VK_NULL_HANDLE) vkFreeMemory(ctx_->device(), s.memory, nullptr);
    }
    cache_slabs_.clear();
    layers_.clear();
    ctx_ = nullptr;
}

void VkExpertCache::reset_stats() {
    lookups_ = 0;
    hits_ = 0;
    misses_ = 0;
    promotions_ = 0;
    evictions_ = 0;
}

void VkExpertCache::attach_gpu_map(int32_t* mapped_cache_map) {
    gpu_cache_map_ = mapped_cache_map;
    if (gpu_cache_map_ != nullptr) {
        for (size_t l = 0; l < layers_.size(); ++l) {
            std::memcpy(gpu_cache_map_ + l * 256u, layers_[l].expert_to_slot, 256u * sizeof(int32_t));
        }
    }
}

LayerCacheMeta VkExpertCache::layer_meta(uint32_t layer) const {
    const LayerPool& lp = layers_.at(layer);
    LayerCacheMeta m;
    m.base_addr = lp.base_addr;
    m.gate_stride = lp.gate_stride;
    m.up_stride = lp.up_stride;
    m.slot_stride = lp.slot_stride;
    return m;
}

void VkExpertCache::reset_cache() {
    for (uint32_t r = 0; r < kRingSlots; ++r) {
        if (ring_done_vals_[r] > 0) {
            ctx_->wait_transfer(ring_done_vals_[r]);
            ring_done_vals_[r] = 0;
        }
    }
    for (size_t l = 0; l < layers_.size(); ++l) {
        auto& lp = layers_[l];
        std::fill(std::begin(lp.expert_to_slot), std::end(lp.expert_to_slot), -1);
        std::fill(std::begin(lp.freq), std::end(lp.freq), 0u);
        lp.access_counter = 0;
        lp.slot_expert.assign(slots_per_layer_, -1);
        lp.slot_last_tick.assign(slots_per_layer_, 0ull);
        lp.slot_ready_val.assign(slots_per_layer_, 0ull);
        lp.slot_compute_val.assign(slots_per_layer_, 0ull);
        if (gpu_cache_map_ != nullptr) {
            std::fill_n(gpu_cache_map_ + l * 256u, 256u, -1);
        }
    }
    global_tick_ = 0;
    reset_stats();
}

ExpertCacheStats VkExpertCache::stats() const {
    ExpertCacheStats st;
    st.cache_bytes_reserved = reserved_bytes_;
    st.slots_per_layer = slots_per_layer_;
    st.total_slots = static_cast<uint32_t>(layers_.size()) * slots_per_layer_;
    uint32_t occ = 0;
    for (const auto& lp : layers_) {
        for (int32_t eid : lp.slot_expert) {
            if (eid >= 0) ++occ;
        }
    }
    st.resident_slots = occ;
    st.lookups = lookups_;
    st.hits = hits_;
    st.misses = misses_;
    st.promotions = promotions_;
    st.evictions = evictions_;
    return st;
}

ExpertLookupPlan VkExpertCache::lookup_and_plan(
    uint32_t layer,
    const uint32_t top_ids[8],
    const float top_weights[8],
    bool allow_promotions) {
    ExpertLookupPlan plan{};
    LayerPool& lp = layers_[layer];

    ++global_tick_;
    ++lp.access_counter;
    if ((lp.access_counter & 63u) == 0u) {
        for (uint32_t& f : lp.freq) {
            f >>= 1u;
        }
    }

    bool pinned_slot[256] = {};

    // First pass: update LFU frequency and classify hits vs misses, pinning all hit slots.
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t eid = top_ids[k];
        lp.freq[eid] = std::min<uint32_t>(lp.freq[eid] + 2u, 65535u);
        ++lookups_;

        const int32_t slot = (slots_per_layer_ > 0) ? lp.expert_to_slot[eid] : -1;
        if (slot >= 0) {
            const uint32_t us = static_cast<uint32_t>(slot);
            pinned_slot[us] = true;
            lp.slot_last_tick[us] = global_tick_;

            const uint64_t off = static_cast<uint64_t>(us) * lp.slot_stride;
            CachedExpertSlot& cs = plan.hits[plan.hit_count++];
            cs.expert_id = eid;
            cs.weight = top_weights[k];
            cs.gate_addr = lp.base_addr + off;
            cs.up_addr   = lp.base_addr + off + lp.gate_stride;
            cs.down_addr = lp.base_addr + off + lp.gate_stride + lp.up_stride;
            cs.ready_transfer_val = lp.slot_ready_val[us];
            cs.cache_slot = us;
            if (cs.ready_transfer_val > plan.max_ready_transfer_val) {
                plan.max_ready_transfer_val = cs.ready_transfer_val;
            }
            ++hits_;
        } else {
            MissedExpertItem& mi = plan.misses[plan.miss_count++];
            mi.expert_id = eid;
            mi.weight = top_weights[k];
            mi.promo_slot = -1;
            ++misses_;
        }
    }

    if (!allow_promotions || slots_per_layer_ == 0 || plan.miss_count == 0) {
        return plan;
    }

    // Second pass: allocate free slots first; otherwise apply 2Q admission (freq >= 4) + LFU victim eviction.
    for (uint32_t m = 0; m < plan.miss_count; ++m) {
        const uint32_t eid = plan.misses[m].expert_id;
        int32_t chosen_slot = -1;

        for (uint32_t s = 0; s < slots_per_layer_; ++s) {
            if (!pinned_slot[s] && lp.slot_expert[s] < 0) {
                chosen_slot = static_cast<int32_t>(s);
                break;
            }
        }

        if (chosen_slot < 0 && lp.freq[eid] >= 4u) {
            uint32_t best_freq = std::numeric_limits<uint32_t>::max();
            uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
            for (uint32_t s = 0; s < slots_per_layer_; ++s) {
                if (pinned_slot[s]) continue;
                const int32_t veid = lp.slot_expert[s];
                const uint32_t vf = lp.freq[static_cast<uint32_t>(veid)];
                const uint64_t vt = lp.slot_last_tick[s];
                if (vf < best_freq || (vf == best_freq && vt < oldest_tick)) {
                    best_freq = vf;
                    oldest_tick = vt;
                    chosen_slot = static_cast<int32_t>(s);
                }
            }
            if (chosen_slot >= 0 && lp.freq[eid] <= best_freq) {
                chosen_slot = -1; // 2Q protection: do not evict hotter resident experts
            }
        }

        if (chosen_slot >= 0) {
            const uint32_t us = static_cast<uint32_t>(chosen_slot);
            pinned_slot[us] = true; // prevent duplicate assignment in same layer
            if (lp.slot_expert[us] >= 0) {
                const int32_t old_eid = lp.slot_expert[us];
                lp.expert_to_slot[static_cast<uint32_t>(old_eid)] = -1;
                if (gpu_cache_map_ != nullptr) {
                    gpu_cache_map_[static_cast<size_t>(layer) * 256u + static_cast<uint32_t>(old_eid)] = -1;
                }
                ++evictions_;
            }
            lp.slot_expert[us] = static_cast<int32_t>(eid);
            lp.expert_to_slot[eid] = chosen_slot;
            if (gpu_cache_map_ != nullptr) {
                gpu_cache_map_[static_cast<size_t>(layer) * 256u + eid] = chosen_slot;
            }
            lp.slot_last_tick[us] = global_tick_;
            plan.misses[m].promo_slot = chosen_slot;
            ++promotions_;
        }
    }

    return plan;
}

void VkExpertCache::promote_planned_async(
    uint32_t layer,
    const ExpertLookupPlan& plan,
    const TensorView& w_gate,
    const TensorView& w_up,
    const TensorView& w_down) {
    bool any = false;
    for (uint32_t m = 0; m < plan.miss_count; ++m) {
        if (plan.misses[m].promo_slot >= 0) {
            any = true;
            break;
        }
    }
    if (!any) return;

    LayerPool& lp = layers_[layer];

    // Before overwriting an evicted slot on SDMA queue, guarantee compute is done reading it.
    for (uint32_t m = 0; m < plan.miss_count; ++m) {
        const int32_t slot = plan.misses[m].promo_slot;
        if (slot < 0) continue;
        const uint64_t cval = lp.slot_compute_val[static_cast<uint32_t>(slot)];
        if (cval > 0) {
            ctx_->wait_compute(cval);
            lp.slot_compute_val[static_cast<uint32_t>(slot)] = 0;
        }
    }

    const uint32_t r = ring_idx_;
    ring_idx_ = (ring_idx_ + 1u) % kRingSlots;
    if (ring_done_vals_[r] > 0) {
        ctx_->wait_transfer(ring_done_vals_[r]);
        ring_done_vals_[r] = 0;
    }

    const uint64_t ring_base_off = static_cast<uint64_t>(r) * kRingSlotBytes;
    uint8_t* stage_ptr = staging_mapped_ + ring_base_off;
    uint64_t stage_cur = 0;

    VkCommandBuffer cmd = transfer_cmds_[r];
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(promote)");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(promote)");

    VkBufferCopy copies[24] = {};
    uint32_t n_copies = 0;

    for (uint32_t m = 0; m < plan.miss_count; ++m) {
        const int32_t slot = plan.misses[m].promo_slot;
        if (slot < 0) continue;
        const uint32_t us = static_cast<uint32_t>(slot);
        const uint32_t eid = plan.misses[m].expert_id;

        if (stage_cur + lp.slot_stride > kRingSlotBytes) {
            break; // safety guard
        }

        const uint8_t* src_g = w_gate.data + static_cast<uint64_t>(eid) * lp.gate_bytes;
        const uint8_t* src_u = w_up.data   + static_cast<uint64_t>(eid) * lp.up_bytes;
        const uint8_t* src_d = w_down.data + static_cast<uint64_t>(eid) * lp.down_bytes;

        const uint64_t s_off_g = stage_cur;
        std::memcpy(stage_ptr + s_off_g, src_g, lp.gate_bytes);
        const uint64_t s_off_u = stage_cur + lp.gate_stride;
        std::memcpy(stage_ptr + s_off_u, src_u, lp.up_bytes);
        const uint64_t s_off_d = s_off_u + lp.up_stride;
        std::memcpy(stage_ptr + s_off_d, src_d, lp.down_bytes);
        stage_cur += lp.slot_stride;

        const uint64_t dst_slot_off = lp.buffer_offset + static_cast<uint64_t>(us) * lp.slot_stride;
        copies[n_copies++] = {ring_base_off + s_off_g, dst_slot_off, lp.gate_bytes};
        copies[n_copies++] = {ring_base_off + s_off_u, dst_slot_off + lp.gate_stride, lp.up_bytes};
        copies[n_copies++] = {ring_base_off + s_off_d, dst_slot_off + lp.gate_stride + lp.up_stride, lp.down_bytes};
    }

    if (n_copies > 0) {
        vkCmdCopyBuffer(cmd, staging_buf_, lp.buffer, n_copies, copies);
        vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(promote)");
        const uint64_t tval = ctx_->submit_transfer_async(cmd);
        ring_done_vals_[r] = tval;
        for (uint32_t m = 0; m < plan.miss_count; ++m) {
            const int32_t slot = plan.misses[m].promo_slot;
            if (slot >= 0) {
                lp.slot_ready_val[static_cast<uint32_t>(slot)] = tval;
            }
        }
    } else {
        vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(promote_empty)");
    }
}

void VkExpertCache::mark_hits_compute_fence(
    uint32_t layer,
    const ExpertLookupPlan& plan,
    uint64_t compute_val) {
    LayerPool& lp = layers_[layer];
    for (uint32_t i = 0; i < plan.hit_count; ++i) {
        lp.slot_compute_val[plan.hits[i].cache_slot] = compute_val;
    }
}

uint64_t VkExpertCache::stream_experts_to_scratch_half(
    uint32_t layer,
    const TensorView& w_gate,
    const TensorView& w_up,
    const TensorView& w_down,
    const uint32_t* expert_ids,
    uint32_t count,
    uint32_t half_idx,
    uint64_t wait_compute_val,
    VkDeviceAddress* gate_addrs_out,
    VkDeviceAddress* up_addrs_out,
    VkDeviceAddress* down_addrs_out) {
    if (count == 0) return 0;
    if (count > 8u || half_idx >= 2u) {
        throw std::runtime_error("VkExpertCache::stream_experts_to_scratch_half invalid args");
    }
    if (wait_compute_val > 0) {
        ctx_->wait_compute(wait_compute_val);
    }

    const uint32_t r = ring_idx_;
    ring_idx_ = (ring_idx_ + 1u) % kRingSlots;
    if (ring_done_vals_[r] > 0) {
        ctx_->wait_transfer(ring_done_vals_[r]);
        ring_done_vals_[r] = 0;
    }

    const LayerPool& lp = layers_[layer];
    const uint64_t half_base_off = static_cast<uint64_t>(half_idx) * (12ull * 1024ull * 1024ull);
    const uint64_t ring_base_off = static_cast<uint64_t>(r) * kRingSlotBytes;
    uint8_t* stage_ptr = staging_mapped_ + ring_base_off;

    VkBufferCopy copies[24] = {};
    uint32_t n_copies = 0;
    uint64_t cur_off = 0;

    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t eid = expert_ids[k];
        if (cur_off + lp.slot_stride > 12ull * 1024ull * 1024ull) {
            throw std::runtime_error("Scratch half payload exceeds 12 MiB ping-pong half");
        }

        const uint8_t* src_g = w_gate.data + static_cast<uint64_t>(eid) * lp.gate_bytes;
        const uint8_t* src_u = w_up.data   + static_cast<uint64_t>(eid) * lp.up_bytes;
        const uint8_t* src_d = w_down.data + static_cast<uint64_t>(eid) * lp.down_bytes;

        const uint64_t off_g = cur_off;
        const uint64_t off_u = cur_off + lp.gate_stride;
        const uint64_t off_d = off_u + lp.up_stride;

        std::memcpy(stage_ptr + off_g, src_g, lp.gate_bytes);
        std::memcpy(stage_ptr + off_u, src_u, lp.up_bytes);
        std::memcpy(stage_ptr + off_d, src_d, lp.down_bytes);

        copies[n_copies++] = {ring_base_off + off_g, half_base_off + off_g, lp.gate_bytes};
        copies[n_copies++] = {ring_base_off + off_u, half_base_off + off_u, lp.up_bytes};
        copies[n_copies++] = {ring_base_off + off_d, half_base_off + off_d, lp.down_bytes};

        gate_addrs_out[k] = scratch_slab_.base_addr + half_base_off + off_g;
        up_addrs_out[k]   = scratch_slab_.base_addr + half_base_off + off_u;
        down_addrs_out[k] = scratch_slab_.base_addr + half_base_off + off_d;
        cur_off += lp.slot_stride;
    }

    VkCommandBuffer cmd = transfer_cmds_[r];
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(scratch_stream)");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(scratch_stream)");

    vkCmdCopyBuffer(cmd, staging_buf_, scratch_slab_.buffer, n_copies, copies);
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(scratch_stream)");

    const uint64_t tval = ctx_->submit_transfer_async(cmd);
    ring_done_vals_[r] = tval;
    return tval;
}

ExpertLookupPlan VkExpertCache::stream_all_to_scratch_async(
    uint32_t layer,
    const TensorView& w_gate,
    const TensorView& w_up,
    const TensorView& w_down,
    const uint32_t top_ids[8],
    const float top_weights[8],
    uint64_t last_scratch_compute_val) {
    VkDeviceAddress gates[8] = {};
    VkDeviceAddress ups[8] = {};
    VkDeviceAddress downs[8] = {};
    const uint64_t tval = stream_experts_to_scratch_half(
        layer, w_gate, w_up, w_down, top_ids, 8u, 0u, last_scratch_compute_val, gates, ups, downs);

    ExpertLookupPlan plan{};
    plan.hit_count = 8u;
    plan.max_ready_transfer_val = tval;
    for (uint32_t k = 0; k < 8u; ++k) {
        CachedExpertSlot& cs = plan.hits[k];
        cs.expert_id = top_ids[k];
        cs.weight = top_weights[k];
        cs.gate_addr = gates[k];
        cs.up_addr   = ups[k];
        cs.down_addr = downs[k];
        cs.ready_transfer_val = tval;
    }
    lookups_ += 8u;
    misses_ += 8u;
    return plan;
}

PrefillExpertPlan VkExpertCache::plan_prefill_access(uint32_t layer, const uint32_t counts[256]) {
    PrefillExpertPlan plan;
    LayerPool& lp = layers_[layer];

    ++global_tick_;
    ++lp.access_counter;
    if ((lp.access_counter & 15u) == 0u) {
        for (uint32_t& f : lp.freq) {
            f >>= 1u;
        }
    }

    for (uint32_t eid = 0; eid < 256u; ++eid) {
        const uint32_t c = counts[eid];
        if (c == 0u) continue;
        lp.freq[eid] = std::min<uint32_t>(lp.freq[eid] + 2u * c, 65535u);
        lookups_ += c;

        const int32_t slot = (slots_per_layer_ > 0) ? lp.expert_to_slot[eid] : -1;
        if (slot >= 0) {
            const uint32_t us = static_cast<uint32_t>(slot);
            lp.slot_last_tick[us] = global_tick_;
            const uint64_t off = static_cast<uint64_t>(us) * lp.slot_stride;
            PrefillHitExpert ph;
            ph.expert_id = eid;
            ph.cache_slot = us;
            ph.token_count = c;
            ph.gate_addr = lp.base_addr + off;
            ph.up_addr   = lp.base_addr + off + lp.gate_stride;
            ph.down_addr = lp.base_addr + off + lp.gate_stride + lp.up_stride;
            ph.ready_transfer_val = lp.slot_ready_val[us];
            if (ph.ready_transfer_val > plan.max_hit_ready_transfer_val) {
                plan.max_hit_ready_transfer_val = ph.ready_transfer_val;
            }
            plan.hits.push_back(ph);
            hits_ += c;
        } else {
            plan.misses.push_back({eid, c});
            misses_ += c;
        }
    }
    return plan;
}

void VkExpertCache::mark_slots_compute_fence(
    uint32_t layer,
    const uint32_t* slots,
    uint32_t count,
    uint64_t compute_val) {
    LayerPool& lp = layers_[layer];
    for (uint32_t i = 0; i < count; ++i) {
        lp.slot_compute_val[slots[i]] = compute_val;
    }
}

uint32_t VkExpertCache::promote_prefill_misses_async(
    uint32_t layer,
    const PrefillExpertPlan& plan,
    const TensorView& w_gate,
    const TensorView& w_up,
    const TensorView& w_down) {
    if (slots_per_layer_ == 0 || plan.misses.empty()) return 0;

    LayerPool& lp = layers_[layer];
    bool pinned_slot[256] = {};
    for (const auto& h : plan.hits) {
        pinned_slot[h.cache_slot] = true;
    }

    std::vector<std::pair<uint32_t, uint32_t>> cand;
    cand.reserve(plan.misses.size());
    for (const auto& m : plan.misses) {
        cand.emplace_back(m.expert_id, lp.freq[m.expert_id] + m.token_count * 4u);
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });

    const uint32_t max_promo_per_call = static_cast<uint32_t>(kRingSlotBytes / lp.slot_stride);
    std::vector<MissedExpertItem> chosen;
    chosen.reserve(max_promo_per_call);

    for (const auto& [eid, score] : cand) {
        if (chosen.size() >= max_promo_per_call) break;
        (void)score;

        int32_t chosen_slot = -1;
        for (uint32_t s = 0; s < slots_per_layer_; ++s) {
            if (!pinned_slot[s] && lp.slot_expert[s] < 0) {
                chosen_slot = static_cast<int32_t>(s);
                break;
            }
        }
        if (chosen_slot < 0 && lp.freq[eid] >= 4u) {
            uint32_t best_freq = std::numeric_limits<uint32_t>::max();
            uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
            for (uint32_t s = 0; s < slots_per_layer_; ++s) {
                if (pinned_slot[s]) continue;
                const int32_t veid = lp.slot_expert[s];
                const uint32_t vf = lp.freq[static_cast<uint32_t>(veid)];
                const uint64_t vt = lp.slot_last_tick[s];
                if (vf < best_freq || (vf == best_freq && vt < oldest_tick)) {
                    best_freq = vf;
                    oldest_tick = vt;
                    chosen_slot = static_cast<int32_t>(s);
                }
            }
            if (chosen_slot >= 0 && lp.freq[eid] <= best_freq) {
                chosen_slot = -1;
            }
        }
        if (chosen_slot < 0) continue;

        const uint32_t us = static_cast<uint32_t>(chosen_slot);
        pinned_slot[us] = true;
        if (lp.slot_expert[us] >= 0) {
            const int32_t old_eid = lp.slot_expert[us];
            lp.expert_to_slot[static_cast<uint32_t>(old_eid)] = -1;
            if (gpu_cache_map_ != nullptr) {
                gpu_cache_map_[static_cast<size_t>(layer) * 256u + static_cast<uint32_t>(old_eid)] = -1;
            }
            ++evictions_;
        }
        lp.slot_expert[us] = static_cast<int32_t>(eid);
        lp.expert_to_slot[eid] = chosen_slot;
        if (gpu_cache_map_ != nullptr) {
            gpu_cache_map_[static_cast<size_t>(layer) * 256u + eid] = chosen_slot;
        }
        lp.slot_last_tick[us] = global_tick_;
        chosen.push_back({eid, 0.0f, chosen_slot});
        ++promotions_;
    }

    if (chosen.empty()) return 0;

    for (const auto& item : chosen) {
        const uint32_t us = static_cast<uint32_t>(item.promo_slot);
        if (lp.slot_compute_val[us] > 0) {
            ctx_->wait_compute(lp.slot_compute_val[us]);
            lp.slot_compute_val[us] = 0;
        }
    }

    const uint32_t r = ring_idx_;
    ring_idx_ = (ring_idx_ + 1u) % kRingSlots;
    if (ring_done_vals_[r] > 0) {
        ctx_->wait_transfer(ring_done_vals_[r]);
        ring_done_vals_[r] = 0;
    }

    const uint64_t ring_base_off = static_cast<uint64_t>(r) * kRingSlotBytes;
    uint8_t* stage_ptr = staging_mapped_ + ring_base_off;
    uint64_t stage_cur = 0;

    VkCommandBuffer cmd = transfer_cmds_[r];
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(promote_prefill)");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(promote_prefill)");

    std::vector<VkBufferCopy> copies;
    copies.reserve(chosen.size() * 3u);
    for (const auto& item : chosen) {
        const uint32_t us = static_cast<uint32_t>(item.promo_slot);
        const uint32_t eid = item.expert_id;
        const uint8_t* src_g = w_gate.data + static_cast<uint64_t>(eid) * lp.gate_bytes;
        const uint8_t* src_u = w_up.data   + static_cast<uint64_t>(eid) * lp.up_bytes;
        const uint8_t* src_d = w_down.data + static_cast<uint64_t>(eid) * lp.down_bytes;

        const uint64_t s_off_g = stage_cur;
        std::memcpy(stage_ptr + s_off_g, src_g, lp.gate_bytes);
        const uint64_t s_off_u = stage_cur + lp.gate_stride;
        std::memcpy(stage_ptr + s_off_u, src_u, lp.up_bytes);
        const uint64_t s_off_d = s_off_u + lp.up_stride;
        std::memcpy(stage_ptr + s_off_d, src_d, lp.down_bytes);
        stage_cur += lp.slot_stride;

        const uint64_t dst_slot_off = lp.buffer_offset + static_cast<uint64_t>(us) * lp.slot_stride;
        copies.push_back({ring_base_off + s_off_g, dst_slot_off, lp.gate_bytes});
        copies.push_back({ring_base_off + s_off_u, dst_slot_off + lp.gate_stride, lp.up_bytes});
        copies.push_back({ring_base_off + s_off_d, dst_slot_off + lp.gate_stride + lp.up_stride, lp.down_bytes});
    }

    vkCmdCopyBuffer(cmd, staging_buf_, lp.buffer, static_cast<uint32_t>(copies.size()), copies.data());
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(promote_prefill)");
    const uint64_t tval = ctx_->submit_transfer_async(cmd);
    ring_done_vals_[r] = tval;
    for (const auto& item : chosen) {
        lp.slot_ready_val[static_cast<uint32_t>(item.promo_slot)] = tval;
    }
    return static_cast<uint32_t>(chosen.size());
}

} // namespace qwen4
