#include "qwen4/vk_expert_cache.hpp"
#include "qwen4/quant.hpp"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>

namespace qwen4 {
namespace {

uint32_t env_u32_cache(const char* name, uint32_t default_val) {
    const char* s = std::getenv(name);
    if (!s || !*s) return default_val;
    return static_cast<uint32_t>(std::strtoul(s, nullptr, 10));
}

float env_f32_cache(const char* name, float default_val) {
    const char* s = std::getenv(name);
    if (!s || !*s) return default_val;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || !std::isfinite(v)) return default_val;
    return v;
}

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
    uint64_t requested_cache_mib,
    uint32_t mtp_layer_idx,
    uint32_t mtp_slot_floor,
    uint64_t extra_vram_reserve_bytes) {
    const size_t n_layers = gate_exps.size();
    if (n_layers == 0 || up_exps.size() != n_layers || down_exps.size() != n_layers) {
        throw std::runtime_error("VkExpertCache: mismatched expert layer vector lengths");
    }

    VkExpertCache cache;
    cache.ctx_ = &ctx;
    cache.pf_decay_ = std::clamp(env_f32_cache("QWEN4_EC_PF_DECAY", 0.5f), 0.01f, 1.0f);
    cache.init_scale_ = std::max(0.0f, env_f32_cache("QWEN4_EC_INIT_SCALE", 4.0f));
    cache.dec_decay_ = std::clamp(env_f32_cache("QWEN4_EC_DEC_DECAY", 0.999f), 0.5f, 1.0f);
    cache.min_hits_ = env_u32_cache("QWEN4_EC_MIN_HITS", 2u);
    cache.guard_ratio_ = std::max(0.0f, env_f32_cache("QWEN4_EC_GUARD_RATIO", 1.0f));
    cache.max_promos_step_ = env_u32_cache("QWEN4_EC_MAX_PROMOS_STEP", 12u);
    cache.reset_seen_on_evict_ = (env_u32_cache("QWEN4_EC_RESET_SEEN_ON_EVICT", 1u) != 0u);
    cache.norm_min_toks_ = env_u32_cache("QWEN4_EC_NORM_MIN_TOKS", 2048u);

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

        const bool has_mtp_pool = (mtp_layer_idx < n_layers);
        constexpr uint64_t kWddmHardCap = 6550ull << 20;      // strictly <= 6,550 MiB (< 6.6 GiB)
        const uint64_t kSafetyReserve = (has_mtp_pool ? 1200ull : 850ull) << 20; // stay below ~5.80 GiB Windows physical thrashing cliff + lazy prefill/verify snap
        constexpr uint64_t kForceScratchBytes = 48ull << 20;  // 4 x 12 MiB quad-buffered scratch ring
        const uint64_t kDefaultTargetCacheRaw = (has_mtp_pool ? 3495ull : 3600ull) << 20;
        const uint64_t kDefaultTargetCache = (kDefaultTargetCacheRaw > extra_vram_reserve_bytes)
                                                 ? (kDefaultTargetCacheRaw - extra_vram_reserve_bytes)
                                                 : 0ull;

        const uint64_t live_safe = (live_budget > kSafetyReserve) ? (live_budget - kSafetyReserve) : 0;
        const uint64_t cap_after_kv = (kWddmHardCap > extra_vram_reserve_bytes)
                                          ? (kWddmHardCap - extra_vram_reserve_bytes)
                                          : 0ull;
        const uint64_t ceiling = std::min(cap_after_kv, live_safe);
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
        uint64_t trunk_slice_bytes = 0;
        for (size_t l = 0; l < n_layers; ++l) {
            LayerPool& lp = cache.layers_[l];
            lp.gate_bytes = gate_exps[l]->row_bytes() * gate_exps[l]->ne[1];
            lp.up_bytes   = up_exps[l]->row_bytes()   * up_exps[l]->ne[1];
            lp.down_bytes = down_exps[l]->row_bytes() * down_exps[l]->ne[1];
            lp.gate_stride = align_up_256(lp.gate_bytes);
            lp.up_stride   = align_up_256(lp.up_bytes);
            lp.down_stride = align_up_256(lp.down_bytes);
            lp.slot_stride = lp.gate_stride + lp.up_stride + lp.down_stride;
            if (l != static_cast<size_t>(mtp_layer_idx)) {
                trunk_slice_bytes += lp.slot_stride;
            }
        }

        uint32_t mtp_slots = 0u;
        uint64_t trunk_budget = cache_budget;
        if (has_mtp_pool && requested_cache_mib != 1) {
            const uint64_t mtp_stride = std::max<uint64_t>(1ull, cache.layers_[mtp_layer_idx].slot_stride);
            mtp_slots = std::min<uint32_t>(256u, std::min<uint32_t>(mtp_slot_floor, static_cast<uint32_t>(cache_budget / mtp_stride)));
            const uint64_t mtp_bytes = static_cast<uint64_t>(mtp_slots) * mtp_stride;
            trunk_budget = (cache_budget > mtp_bytes) ? (cache_budget - mtp_bytes) : 0ull;
        }

        cache.slots_per_layer_ = (trunk_slice_bytes > 0)
                                     ? std::min<uint32_t>(256u, static_cast<uint32_t>(trunk_budget / trunk_slice_bytes))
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

        while (cache.slots_per_layer_ > 0 || mtp_slots > 0) {
            uint32_t base_idx = 0u;
            for (size_t l = 0; l < n_layers; ++l) {
                const uint32_t sc = (l == static_cast<size_t>(mtp_layer_idx)) ? mtp_slots : cache.slots_per_layer_;
                cache.layers_[l].slot_count = sc;
                cache.layers_[l].slot_base_idx = base_idx;
                base_idx += sc;
            }
            cache.total_slots_ = base_idx;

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
                const uint64_t lb = static_cast<uint64_t>(cache.layers_[l].slot_count) * cache.layers_[l].slot_stride;
                if (lb == 0) continue;
                if (cur_span.l_end > cur_span.l_begin && cur_span.total_bytes + lb > kTargetSlabBytes) {
                    spans.push_back(cur_span);
                    cur_span = {l, l, 0};
                }
                if (cur_span.l_end == cur_span.l_begin) cur_span.l_begin = l;
                cur_span.l_end = l + 1;
                cur_span.total_bytes += lb;
            }
            if (cur_span.l_end > cur_span.l_begin && cur_span.total_bytes > 0) {
                spans.push_back(cur_span);
            }

            try {
                const uint32_t mem_idx = alloc.device_mem_type().memory_type_index;
                for (const auto& sp : spans) {
                    const uint64_t alloc_bytes = align_up_1mib(sp.total_bytes);
                    Slab s = cache.allocate_concurrent_vram_slab(alloc_bytes, mem_idx);
                    uint64_t off = 0;
                    for (size_t l = sp.l_begin; l < sp.l_end; ++l) {
                        LayerPool& lp = cache.layers_[l];
                        if (lp.slot_count == 0) continue;
                        lp.buffer = s.buffer;
                        lp.base_addr = s.base_addr + off;
                        lp.buffer_offset = off;
                        off += static_cast<uint64_t>(lp.slot_count) * lp.slot_stride;
                    }
                    cache.reserved_bytes_ += alloc_bytes;
                    cache.cache_slabs_.push_back(s);
                }
                break;
            } catch (const std::exception&) {
                for (auto& s : cache.cache_slabs_) {
                    if (s.buffer != VK_NULL_HANDLE) vkDestroyBuffer(ctx.device(), s.buffer, nullptr);
                    if (s.memory != VK_NULL_HANDLE) vkFreeMemory(ctx.device(), s.memory, nullptr);
                }
                cache.cache_slabs_.clear();
                cache.reserved_bytes_ = 0;
                for (auto& lp : cache.layers_) {
                    lp.buffer = VK_NULL_HANDLE;
                    lp.base_addr = 0;
                    lp.buffer_offset = 0;
                }
                if (cache.slots_per_layer_ <= 4u) {
                    cache.slots_per_layer_ = 0u;
                    if (mtp_slots <= 4u) {
                        mtp_slots = 0u;
                        for (auto& lp : cache.layers_) { lp.slot_count = 0u; lp.slot_base_idx = 0u; }
                        cache.total_slots_ = 0u;
                        break;
                    }
                    mtp_slots = (mtp_slots * 80u) / 100u;
                } else {
                    cache.slots_per_layer_ = std::max<uint32_t>(0u, (cache.slots_per_layer_ * 91u) / 100u - 1u);
                }
            }
        }

        cache.reset_cache();

        if (ctx.has_external_memory_host() && requested_cache_mib != 1) {
            constexpr uint64_t kTargetHostSlabBytes = 1024ull * 1024ull * 1024ull; // 1 GiB (< 2 GiB maxBufferSize)
            struct LayerHostLayout {
                size_t slab_idx = 0;
                uint64_t slab_off = 0;
                uint64_t g_off = 0;
                uint64_t u_off = 0;
                uint64_t d_off = 0;
                uint64_t g_bytes = 0;
                uint64_t u_bytes = 0;
                uint64_t d_bytes = 0;
            };
            std::vector<LayerHostLayout> layouts(n_layers);
            std::vector<uint64_t> slab_sizes;

            uint64_t cur_size = 0;
            for (size_t l = 0; l < n_layers; ++l) {
                const LayerPool& lp = cache.layers_[l];
                const uint64_t g_tot = 256ull * lp.gate_bytes;
                const uint64_t u_tot = 256ull * lp.up_bytes;
                const uint64_t d_tot = 256ull * lp.down_bytes;
                const uint64_t g_blk = align_up_256(g_tot);
                const uint64_t u_blk = align_up_256(u_tot);
                const uint64_t d_blk = align_up_256(d_tot);
                const uint64_t l_tot = g_blk + u_blk + d_blk;

                if (cur_size > 0 && cur_size + l_tot > kTargetHostSlabBytes) {
                    slab_sizes.push_back((cur_size + 4095ull) & ~4095ull);
                    cur_size = 0;
                }
                const size_t sidx = slab_sizes.size();
                layouts[l] = {
                    sidx, cur_size,
                    0ull, g_blk, g_blk + u_blk,
                    g_tot, u_tot, d_tot
                };
                cur_size += l_tot;
            }
            if (cur_size > 0) {
                slab_sizes.push_back((cur_size + 4095ull) & ~4095ull);
            }

            bool host_ok = !slab_sizes.empty();
            cache.host_slabs_.resize(slab_sizes.size());
            for (size_t i = 0; i < slab_sizes.size() && host_ok; ++i) {
                HostSlab& hs = cache.host_slabs_[i];
                hs.capacity = slab_sizes[i];
                hs.host_ptr = VirtualAlloc(nullptr, static_cast<SIZE_T>(hs.capacity),
                                           MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if (!hs.host_ptr) {
                    host_ok = false;
                    break;
                }
            }

            if (host_ok) {
                std::atomic<size_t> next_layer{0};
                const size_t n_threads = std::min<size_t>(
                    6u, std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency() / 2u)));
                std::vector<std::thread> workers;
                workers.reserve(n_threads);
                for (size_t t = 0; t < n_threads; ++t) {
                    workers.emplace_back([&]() {
                        for (;;) {
                            const size_t l = next_layer.fetch_add(1u, std::memory_order_relaxed);
                            if (l >= n_layers) break;
                            const auto& lo = layouts[l];
                            uint8_t* dst = static_cast<uint8_t*>(cache.host_slabs_[lo.slab_idx].host_ptr) + lo.slab_off;
                            std::memcpy(dst + lo.g_off, gate_exps[l]->data, static_cast<size_t>(lo.g_bytes));
                            std::memcpy(dst + lo.u_off, up_exps[l]->data,   static_cast<size_t>(lo.u_bytes));
                            std::memcpy(dst + lo.d_off, down_exps[l]->data, static_cast<size_t>(lo.d_bytes));
                        }
                    });
                }
                for (auto& w : workers) w.join();

                for (size_t i = 0; i < cache.host_slabs_.size(); ++i) {
                    HostSlab& hs = cache.host_slabs_[i];
                    if (!ctx.import_host_buffer(hs.host_ptr, hs.capacity, hs.buffer, hs.memory, hs.base_addr)) {
                        host_ok = false;
                        break;
                    }
                }
            }

            if (host_ok) {
                cache.host_expert_bda_.resize(n_layers * 256u);
                for (size_t l = 0; l < n_layers; ++l) {
                    LayerPool& lp = cache.layers_[l];
                    const auto& lo = layouts[l];
                    lp.host_buf = cache.host_slabs_[lo.slab_idx].buffer;
                    lp.host_cpu_base = static_cast<const uint8_t*>(cache.host_slabs_[lo.slab_idx].host_ptr);
                    lp.host_g_off = lo.slab_off + lo.g_off;
                    lp.host_u_off = lo.slab_off + lo.u_off;
                    lp.host_d_off = lo.slab_off + lo.d_off;
                    const uint64_t lbase = cache.host_slabs_[lo.slab_idx].base_addr + lo.slab_off;
                    const uint64_t gbase = lbase + lo.g_off;
                    const uint64_t ubase = lbase + lo.u_off;
                    const uint64_t dbase = lbase + lo.d_off;
                    for (uint32_t e = 0; e < 256u; ++e) {
                        cache.host_expert_bda_[l * 256u + e] = {
                            gbase + static_cast<uint64_t>(e) * lp.gate_bytes,
                            ubase + static_cast<uint64_t>(e) * lp.up_bytes,
                            dbase + static_cast<uint64_t>(e) * lp.down_bytes
                        };
                    }
                }
                cache.has_host_bda_ = true;
            } else {
                for (auto& hs : cache.host_slabs_) {
                    if (hs.buffer != VK_NULL_HANDLE) vkDestroyBuffer(ctx.device(), hs.buffer, nullptr);
                    if (hs.memory != VK_NULL_HANDLE) vkFreeMemory(ctx.device(), hs.memory, nullptr);
                    if (hs.host_ptr != nullptr) VirtualFree(hs.host_ptr, 0, MEM_RELEASE);
                }
                cache.host_slabs_.clear();
                cache.host_expert_bda_.clear();
                cache.has_host_bda_ = false;
            }
        }
        return cache;
    } catch (...) {
        cache.cleanup();
        throw;
    }
}

VkExpertCache::VkExpertCache(VkExpertCache&& other) noexcept
    : ctx_(other.ctx_),
      slots_per_layer_(other.slots_per_layer_),
      total_slots_(other.total_slots_),
      reserved_bytes_(other.reserved_bytes_),
      global_tick_(other.global_tick_),
      gpu_cache_map_(other.gpu_cache_map_),
      gpu_slot_bda_table_(other.gpu_slot_bda_table_),
      has_host_bda_(other.has_host_bda_),
      cache_slabs_(std::move(other.cache_slabs_)),
      host_slabs_(std::move(other.host_slabs_)),
      host_expert_bda_(std::move(other.host_expert_bda_)),
      pending_pubs_(std::move(other.pending_pubs_)),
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
      evictions_(other.evictions_),
      prefill_complete_calls_(other.prefill_complete_calls_),
      prefill_normalize_calls_(other.prefill_normalize_calls_),
      pf_decay_(other.pf_decay_),
      init_scale_(other.init_scale_),
      dec_decay_(other.dec_decay_),
      min_hits_(other.min_hits_),
      guard_ratio_(other.guard_ratio_),
      max_promos_step_(other.max_promos_step_),
      reset_seen_on_evict_(other.reset_seen_on_evict_),
      norm_min_toks_(other.norm_min_toks_) {
    for (uint32_t r = 0; r < kRingSlots; ++r) {
        transfer_cmds_[r] = other.transfer_cmds_[r];
        ring_done_vals_[r] = other.ring_done_vals_[r];
        other.transfer_cmds_[r] = VK_NULL_HANDLE;
        other.ring_done_vals_[r] = 0;
    }
    other.ctx_ = nullptr;
    other.gpu_cache_map_ = nullptr;
    other.gpu_slot_bda_table_ = nullptr;
    other.has_host_bda_ = false;
    other.scratch_slab_ = {};
    other.staging_buf_ = VK_NULL_HANDLE;
    other.staging_mem_ = VK_NULL_HANDLE;
    other.staging_mapped_ = nullptr;
}

VkExpertCache::~VkExpertCache() {
    cleanup();
}

bool VkExpertCache::host_expert_cpu_ptrs(
    uint32_t layer,
    const uint8_t*& gate_out,
    const uint8_t*& up_out,
    const uint8_t*& down_out) const {
    if (!has_host_bda_ || layer >= layers_.size()) return false;
    const LayerPool& lp = layers_[layer];
    if (lp.host_cpu_base == nullptr) return false;
    gate_out = lp.host_cpu_base + lp.host_g_off;
    up_out   = lp.host_cpu_base + lp.host_u_off;
    down_out = lp.host_cpu_base + lp.host_d_off;
    return true;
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

    for (auto& hs : host_slabs_) {
        if (hs.buffer != VK_NULL_HANDLE) vkDestroyBuffer(ctx_->device(), hs.buffer, nullptr);
        if (hs.memory != VK_NULL_HANDLE) vkFreeMemory(ctx_->device(), hs.memory, nullptr);
        if (hs.host_ptr != nullptr) VirtualFree(hs.host_ptr, 0, MEM_RELEASE);
    }
    host_slabs_.clear();
    host_expert_bda_.clear();
    pending_pubs_.clear();
    has_host_bda_ = false;
    gpu_slot_bda_table_ = nullptr;

    layers_.clear();
    ctx_ = nullptr;
}

void VkExpertCache::reset_stats() {
    lookups_ = 0;
    hits_ = 0;
    misses_ = 0;
    promotions_ = 0;
    evictions_ = 0;
    prefill_complete_calls_ = 0;
    prefill_normalize_calls_ = 0;
}

void VkExpertCache::attach_gpu_map(int32_t* mapped_cache_map) {
    gpu_cache_map_ = mapped_cache_map;
    if (gpu_cache_map_ != nullptr) {
        for (size_t l = 0; l < layers_.size(); ++l) {
            std::memcpy(gpu_cache_map_ + l * 256u, layers_[l].expert_to_slot, 256u * sizeof(int32_t));
        }
    }
}

void VkExpertCache::attach_slot_bda_table(uint64_t* mapped_slot_bda_table) {
    gpu_slot_bda_table_ = mapped_slot_bda_table;
    if (gpu_slot_bda_table_ != nullptr && total_slots_ > 0) {
        for (size_t l = 0; l < layers_.size(); ++l) {
            const LayerPool& lp = layers_[l];
            uint64_t* dst = gpu_slot_bda_table_ + lp.slot_base_idx;
            for (uint32_t s = 0; s < lp.slot_count; ++s) {
                dst[s] = lp.base_addr + static_cast<uint64_t>(s) * lp.slot_stride;
            }
        }
    }
}

uint64_t VkExpertCache::max_pending_transfer_val() const {
    uint64_t m = 0;
    for (uint32_t r = 0; r < kRingSlots; ++r) {
        if (ring_done_vals_[r] > m) m = ring_done_vals_[r];
    }
    return m;
}

uint64_t VkExpertCache::publish_completed_transfers() {
    if (ctx_ == nullptr) return 0ull;
    if (pending_pubs_.empty()) {
        bool any_ring = false;
        for (uint32_t r = 0; r < kRingSlots; ++r) {
            if (ring_done_vals_[r] > 0) { any_ring = true; break; }
        }
        if (!any_ring) return 0ull;
    }
    const uint64_t done_t = ctx_->transfer_completed_val();
    for (uint32_t r = 0; r < kRingSlots; ++r) {
        if (ring_done_vals_[r] > 0 && ring_done_vals_[r] <= done_t) {
            ring_done_vals_[r] = 0;
        }
    }
    uint64_t max_pub = 0ull;
    size_t write_idx = 0;
    for (size_t i = 0; i < pending_pubs_.size(); ++i) {
        const PendingPub& pp = pending_pubs_[i];
        if (pp.ready_val <= done_t) {
            LayerPool& lp = layers_[pp.layer];
            lp.slot_promoting[pp.slot] = 0;
            if (gpu_cache_map_ != nullptr &&
                lp.slot_expert[pp.slot] == static_cast<int32_t>(pp.eid)) {
                gpu_cache_map_[static_cast<size_t>(pp.layer) * 256u + pp.eid] =
                    static_cast<int32_t>(pp.slot);
                if (pp.ready_val > max_pub) max_pub = pp.ready_val;
            }
        } else {
            pending_pubs_[write_idx++] = pp;
        }
    }
    pending_pubs_.resize(write_idx);
    return max_pub;
}

void VkExpertCache::flush_pending_promotions() {
    for (uint32_t r = 0; r < kRingSlots; ++r) {
        if (ring_done_vals_[r] > 0) {
            ctx_->wait_transfer(ring_done_vals_[r]);
            ring_done_vals_[r] = 0;
        }
    }
    publish_completed_transfers();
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
    pending_pubs_.clear();
    for (size_t l = 0; l < layers_.size(); ++l) {
        auto& lp = layers_[l];
        std::fill(std::begin(lp.expert_to_slot), std::end(lp.expert_to_slot), -1);
        std::fill(std::begin(lp.score), std::end(lp.score), 0.0f);
        std::fill(std::begin(lp.decode_seen), std::end(lp.decode_seen), static_cast<uint8_t>(0u));
        lp.prefill_chunks = 0;
        lp.prefill_tokens_since_decode = 0;
        lp.decode_steps = 0;
        lp.prefill_dirty = false;
        lp.slot_expert.assign(lp.slot_count, -1);
        lp.slot_last_tick.assign(lp.slot_count, 0ull);
        lp.slot_ready_val.assign(lp.slot_count, 0ull);
        lp.slot_compute_val.assign(lp.slot_count, 0ull);
        lp.slot_promoting.assign(lp.slot_count, 0);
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
    st.total_slots = total_slots_;
    uint32_t occ = 0;
    uint32_t nz_seen = 0;
    float max_res_score = 0.0f;
    bool any_dirty = false;
    for (const auto& lp : layers_) {
        if (lp.prefill_dirty) any_dirty = true;
        for (uint8_t ds : lp.decode_seen) {
            if (ds != 0u) ++nz_seen;
        }
        for (int32_t eid : lp.slot_expert) {
            if (eid >= 0) {
                ++occ;
                max_res_score = std::max(max_res_score, lp.score[static_cast<uint32_t>(eid)]);
            }
        }
    }
    st.resident_slots = occ;
    st.lookups = lookups_;
    st.hits = hits_;
    st.misses = misses_;
    st.promotions = promotions_;
    st.evictions = evictions_;
    st.prefill_complete_calls = prefill_complete_calls_;
    st.prefill_normalize_calls = prefill_normalize_calls_;
    st.nonzero_decode_seen_total = nz_seen;
    st.max_resident_score = max_res_score;
    st.any_prefill_dirty = any_dirty;
    return st;
}

ExpertLookupPlan VkExpertCache::lookup_and_plan(
    uint32_t layer,
    const uint32_t top_ids[8],
    const float top_weights[8],
    bool allow_promotions) {
    ExpertLookupPlan plan{};
    publish_completed_transfers();
    if (layers_[layer].prefill_dirty) {
        on_prefill_complete();
    }
    LayerPool& lp = layers_[layer];

    if (layer == 0u || global_tick_ == 0ull) {
        ++global_tick_;
    }
    ++lp.decode_steps;
    for (float& sc : lp.score) {
        sc *= dec_decay_;
    }

    bool pinned_slot[256] = {};

    // First pass: update continuous decayed-LFU score and classify hits vs misses, pinning all hit slots.
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t eid = top_ids[k];
        lp.score[eid] += 1.0f;
        if (lp.decode_seen[eid] < 255u) {
            ++lp.decode_seen[eid];
        }
        ++lookups_;

        const int32_t slot = (lp.slot_count > 0) ? lp.expert_to_slot[eid] : -1;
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

    if (!allow_promotions || lp.slot_count == 0 || plan.miss_count == 0) {
        return plan;
    }

    // Second pass: allocate free slots first; otherwise apply min_hits admission + guarded decayed-LFU victim eviction.
    for (uint32_t m = 0; m < plan.miss_count; ++m) {
        const uint32_t eid = plan.misses[m].expert_id;
        int32_t chosen_slot = -1;

        for (uint32_t s = 0; s < lp.slot_count; ++s) {
            if (!pinned_slot[s] && lp.slot_promoting[s] == 0 && lp.slot_expert[s] < 0) {
                chosen_slot = static_cast<int32_t>(s);
                break;
            }
        }

        if (chosen_slot < 0 && lp.decode_seen[eid] >= min_hits_) {
            float best_score = std::numeric_limits<float>::infinity();
            uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
            for (uint32_t s = 0; s < lp.slot_count; ++s) {
                if (pinned_slot[s] || lp.slot_promoting[s] != 0) continue;
                const int32_t veid = lp.slot_expert[s];
                if (veid < 0) continue;
                const float vs = lp.score[static_cast<uint32_t>(veid)];
                const uint64_t vt = lp.slot_last_tick[s];
                if (vs < best_score || (vs == best_score && vt < oldest_tick)) {
                    best_score = vs;
                    oldest_tick = vt;
                    chosen_slot = static_cast<int32_t>(s);
                }
            }
            if (chosen_slot >= 0 && lp.score[eid] <= best_score * guard_ratio_) {
                chosen_slot = -1;
            }
        }

        if (chosen_slot >= 0) {
            const uint32_t us = static_cast<uint32_t>(chosen_slot);
            pinned_slot[us] = true; // prevent duplicate assignment in same layer
            if (lp.slot_expert[us] >= 0) {
                const int32_t old_eid = lp.slot_expert[us];
                lp.expert_to_slot[static_cast<uint32_t>(old_eid)] = -1;
                if (reset_seen_on_evict_) {
                    lp.decode_seen[static_cast<uint32_t>(old_eid)] = 0u;
                }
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
    if (count > 8u || half_idx >= 4u) {
        throw std::runtime_error("VkExpertCache::stream_experts_to_scratch_half invalid args");
    }
    static const bool prof_sp = []() -> bool {
        const char* s = std::getenv("QWEN4_PREFILL_PROFILE");
        return (s && *s && std::atoi(s) != 0);
    }();
    using sp_clk = std::chrono::steady_clock;
    auto sp_ms = [](sp_clk::time_point a, sp_clk::time_point b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    sp_clk::time_point t0{};
    if (prof_sp) { ++stream_prep_prof_.calls; t0 = sp_clk::now(); }
    if (wait_compute_val > 0) {
        ctx_->wait_compute(wait_compute_val);
    }
    sp_clk::time_point t1{};
    if (prof_sp) { t1 = sp_clk::now(); stream_prep_prof_.wait_compute_ms += sp_ms(t0, t1); }

    const uint32_t r = ring_idx_;
    ring_idx_ = (ring_idx_ + 1u) % kRingSlots;
    if (ring_done_vals_[r] > 0) {
        ctx_->wait_transfer(ring_done_vals_[r]);
        ring_done_vals_[r] = 0;
    }
    sp_clk::time_point t2{};
    if (prof_sp) { t2 = sp_clk::now(); stream_prep_prof_.wait_transfer_ms += sp_ms(t1, t2); }

    const LayerPool& lp = layers_[layer];
    const uint64_t half_base_off = static_cast<uint64_t>(half_idx) * (12ull * 1024ull * 1024ull);
    const uint64_t ring_base_off = static_cast<uint64_t>(r) * kRingSlotBytes;
    uint8_t* stage_ptr = staging_mapped_ + ring_base_off;

    VkBufferCopy copies[24] = {};
    uint32_t n_copies = 0;
    uint64_t cur_off = 0;

    static const bool use_host_sdma = []() -> bool {
        const char* s = std::getenv("QWEN4_HOST_SDMA");
        return (!s || !*s || std::atoi(s) != 0);
    }();
    const bool direct_host_src = use_host_sdma && has_host_bda_ && (lp.host_buf != VK_NULL_HANDLE);

    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t eid = expert_ids[k];
        if (cur_off + lp.slot_stride > 12ull * 1024ull * 1024ull) {
            throw std::runtime_error("Scratch half payload exceeds 12 MiB ping-pong half");
        }

        const uint64_t off_g = cur_off;
        const uint64_t off_u = cur_off + lp.gate_stride;
        const uint64_t off_d = off_u + lp.up_stride;

        if (direct_host_src) {
            const uint64_t src_g = lp.host_g_off + static_cast<uint64_t>(eid) * lp.gate_bytes;
            const uint64_t src_u = lp.host_u_off + static_cast<uint64_t>(eid) * lp.up_bytes;
            const uint64_t src_d = lp.host_d_off + static_cast<uint64_t>(eid) * lp.down_bytes;
            copies[n_copies++] = {src_g, half_base_off + off_g, lp.gate_bytes};
            copies[n_copies++] = {src_u, half_base_off + off_u, lp.up_bytes};
            copies[n_copies++] = {src_d, half_base_off + off_d, lp.down_bytes};
        } else {
            const uint8_t* src_g = w_gate.data + static_cast<uint64_t>(eid) * lp.gate_bytes;
            const uint8_t* src_u = w_up.data   + static_cast<uint64_t>(eid) * lp.up_bytes;
            const uint8_t* src_d = w_down.data + static_cast<uint64_t>(eid) * lp.down_bytes;

            std::memcpy(stage_ptr + off_g, src_g, lp.gate_bytes);
            std::memcpy(stage_ptr + off_u, src_u, lp.up_bytes);
            std::memcpy(stage_ptr + off_d, src_d, lp.down_bytes);

            copies[n_copies++] = {ring_base_off + off_g, half_base_off + off_g, lp.gate_bytes};
            copies[n_copies++] = {ring_base_off + off_u, half_base_off + off_u, lp.up_bytes};
            copies[n_copies++] = {ring_base_off + off_d, half_base_off + off_d, lp.down_bytes};
        }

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

    vkCmdCopyBuffer(cmd, direct_host_src ? lp.host_buf : staging_buf_, scratch_slab_.buffer, n_copies, copies);
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(scratch_stream)");
    sp_clk::time_point t3{};
    if (prof_sp) {
        t3 = sp_clk::now();
        stream_prep_prof_.cmd_record_ms += sp_ms(t2, t3);
        stream_prep_prof_.copies += n_copies;
    }

    const uint64_t tval = ctx_->submit_transfer_async(cmd);
    if (prof_sp) {
        stream_prep_prof_.submit_ms += sp_ms(t3, sp_clk::now());
    }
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

PrefillExpertPlan VkExpertCache::plan_prefill_access(
    uint32_t layer,
    const uint32_t counts[256],
    uint32_t chunk_tokens,
    bool mark_prefill) {
    if (layer == 0u) publish_completed_transfers();
    PrefillExpertPlan plan;
    LayerPool& lp = layers_[layer];

    if (layer == 0u || global_tick_ == 0ull) {
        ++global_tick_;
    }
    ++lp.prefill_chunks;
    if (mark_prefill) {
        lp.prefill_dirty = true;
        lp.prefill_tokens_since_decode += chunk_tokens;
    }

    const float decay = (chunk_tokens > 0u)
        ? std::pow(pf_decay_, static_cast<float>(chunk_tokens) / 2048.0f)
        : 1.0f;
    for (float& sc : lp.score) {
        sc *= decay;
    }

    for (uint32_t eid = 0; eid < 256u; ++eid) {
        const uint32_t c = counts[eid];
        if (c == 0u) continue;
        lp.score[eid] += static_cast<float>(c);
        lookups_ += c;

        const int32_t slot = (lp.slot_count > 0) ? lp.expert_to_slot[eid] : -1;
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

void VkExpertCache::on_prefill_complete() {
    bool any_dirty = false;
    for (const auto& lp : layers_) {
        if (lp.prefill_dirty) {
            any_dirty = true;
            break;
        }
    }
    if (!any_dirty) return;

    ++prefill_complete_calls_;
    flush_pending_promotions();

    bool any_normalized = false;
    for (auto& lp : layers_) {
        if (!lp.prefill_dirty) continue;
        if (lp.prefill_tokens_since_decode >= norm_min_toks_) {
            float max_res = 0.0f;
            for (uint32_t s = 0; s < lp.slot_count; ++s) {
                const int32_t eid = lp.slot_expert[s];
                if (eid >= 0) {
                    max_res = std::max(max_res, lp.score[static_cast<uint32_t>(eid)]);
                }
            }
            float new_score[256] = {};
            if (max_res > 0.0f) {
                for (uint32_t s = 0; s < lp.slot_count; ++s) {
                    const int32_t eid = lp.slot_expert[s];
                    if (eid >= 0) {
                        const uint32_t ue = static_cast<uint32_t>(eid);
                        const float norm = std::clamp(lp.score[ue] / max_res, 0.0f, 1.0f);
                        new_score[ue] = init_scale_ * (0.5f + 0.5f * norm);
                    }
                }
            }
            std::copy(std::begin(new_score), std::end(new_score), std::begin(lp.score));
            std::fill(std::begin(lp.decode_seen), std::end(lp.decode_seen), static_cast<uint8_t>(0u));
            any_normalized = true;
        }
        lp.prefill_dirty = false;
        lp.prefill_tokens_since_decode = 0u;
    }
    if (any_normalized) {
        ++prefill_normalize_calls_;
    }
}

void VkExpertCache::on_session_reset() {
    flush_pending_promotions();
    for (auto& lp : layers_) {
        lp.prefill_dirty = false;
        lp.prefill_tokens_since_decode = 0u;
        std::fill(std::begin(lp.decode_seen), std::end(lp.decode_seen), static_cast<uint8_t>(0u));
        std::fill(std::begin(lp.score), std::end(lp.score), 0.0f);
        // Tiny tie-break prior for already-resident weights without letting old session scores dominate new prompts.
        for (uint32_t s = 0; s < lp.slot_count; ++s) {
            const int32_t eid = lp.slot_expert[s];
            if (eid >= 0) {
                lp.score[static_cast<uint32_t>(eid)] = 0.25f;
            }
        }
    }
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
    LayerPool& lp = layers_[layer];
    if (lp.slot_count == 0 || plan.misses.empty()) return 0;

    // Do NOT pin plan.hits slots: vk_model.cpp already waited for last_moe_val compute completion,
    // and we also wait on slot_compute_val[us] below before overwriting any evicted slot.
    // pinned_slot only guards against assigning two misses to the same slot inside this call.
    bool pinned_slot[256] = {};

    std::vector<std::pair<uint32_t, float>> cand;
    cand.reserve(plan.misses.size());
    for (const auto& m : plan.misses) {
        cand.emplace_back(m.expert_id, lp.score[m.expert_id]);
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
        for (uint32_t s = 0; s < lp.slot_count; ++s) {
            if (!pinned_slot[s] && lp.slot_promoting[s] == 0 && lp.slot_expert[s] < 0) {
                chosen_slot = static_cast<int32_t>(s);
                break;
            }
        }
        if (chosen_slot < 0) {
            float best_score = std::numeric_limits<float>::infinity();
            uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
            for (uint32_t s = 0; s < lp.slot_count; ++s) {
                if (pinned_slot[s] || lp.slot_promoting[s] != 0) continue;
                const int32_t veid = lp.slot_expert[s];
                const float vs = lp.score[static_cast<uint32_t>(veid)];
                const uint64_t vt = lp.slot_last_tick[s];
                if (vs < best_score || (vs == best_score && vt < oldest_tick)) {
                    best_score = vs;
                    oldest_tick = vt;
                    chosen_slot = static_cast<int32_t>(s);
                }
            }
            if (chosen_slot >= 0 && lp.score[eid] <= best_score) {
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
        lp.slot_promoting[us] = 1;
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

    static const bool use_host_sdma = []() -> bool {
        const char* s = std::getenv("QWEN4_HOST_SDMA");
        return (!s || !*s || std::atoi(s) != 0);
    }();
    const bool direct_host_src = use_host_sdma && has_host_bda_ && (lp.host_buf != VK_NULL_HANDLE);

    std::vector<VkBufferCopy> copies;
    copies.reserve(chosen.size() * 3u);
    for (const auto& item : chosen) {
        const uint32_t us = static_cast<uint32_t>(item.promo_slot);
        const uint32_t eid = item.expert_id;
        const uint64_t dst_slot_off = lp.buffer_offset + static_cast<uint64_t>(us) * lp.slot_stride;

        if (direct_host_src) {
            const uint64_t src_g = lp.host_g_off + static_cast<uint64_t>(eid) * lp.gate_bytes;
            const uint64_t src_u = lp.host_u_off + static_cast<uint64_t>(eid) * lp.up_bytes;
            const uint64_t src_d = lp.host_d_off + static_cast<uint64_t>(eid) * lp.down_bytes;
            copies.push_back({src_g, dst_slot_off, lp.gate_bytes});
            copies.push_back({src_u, dst_slot_off + lp.gate_stride, lp.up_bytes});
            copies.push_back({src_d, dst_slot_off + lp.gate_stride + lp.up_stride, lp.down_bytes});
        } else {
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

            copies.push_back({ring_base_off + s_off_g, dst_slot_off, lp.gate_bytes});
            copies.push_back({ring_base_off + s_off_u, dst_slot_off + lp.gate_stride, lp.up_bytes});
            copies.push_back({ring_base_off + s_off_d, dst_slot_off + lp.gate_stride + lp.up_stride, lp.down_bytes});
        }
    }

    vkCmdCopyBuffer(cmd, direct_host_src ? lp.host_buf : staging_buf_, lp.buffer, static_cast<uint32_t>(copies.size()), copies.data());
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(promote_prefill)");
    const uint64_t tval = ctx_->submit_transfer_async(cmd);
    ring_done_vals_[r] = tval;
    for (const auto& item : chosen) {
        const uint32_t us = static_cast<uint32_t>(item.promo_slot);
        lp.slot_ready_val[us] = tval;
        pending_pubs_.push_back({layer, item.expert_id, us, tval});
    }
    publish_completed_transfers();
    return static_cast<uint32_t>(chosen.size());
}

TokenExpertStats VkExpertCache::record_token_batch_and_promote(
    const uint32_t* chosen_ids_per_layer,
    uint32_t n_layers,
    uint64_t compute_done_val,
    const std::vector<const TensorView*>& gate_exps,
    const std::vector<const TensorView*>& up_exps,
    const std::vector<const TensorView*>& down_exps) {
    std::vector<uint32_t> idxs(n_layers);
    for (uint32_t i = 0; i < n_layers; ++i) idxs[i] = i;
    return record_layers_batch_and_promote(idxs.data(), chosen_ids_per_layer, n_layers,
                                           compute_done_val, gate_exps, up_exps, down_exps);
}

TokenExpertStats VkExpertCache::record_layers_batch_and_promote(
    const uint32_t* layer_indices,
    const uint32_t* chosen_ids_flat,
    uint32_t count,
    uint64_t compute_done_val,
    const std::vector<const TensorView*>& gate_exps,
    const std::vector<const TensorView*>& up_exps,
    const std::vector<const TensorView*>& down_exps) {
    publish_completed_transfers();

    TokenExpertStats out{};
    if (count == 0u) return out;

    for (uint32_t idx = 0; idx < count; ++idx) {
        if (layers_[layer_indices[idx]].prefill_dirty) {
            on_prefill_complete();
            break;
        }
    }

    struct CandPromo {
        uint32_t layer;
        uint32_t eid;
        uint32_t slot;
        float margin;
        uint64_t victim_tick;
        bool is_free;
    };
    struct PromoItem {
        uint32_t layer;
        uint32_t eid;
        uint32_t slot;
    };

    struct StepMisses {
        uint32_t eids[8] = {};
        uint32_t count = 0;
    };

    const size_t n_layers = layers_.size();
    const size_t mask_sz = n_layers * 256u;
    std::vector<uint8_t> slot_pinned(mask_sz, 0u);
    std::vector<uint8_t> slot_reserved(mask_sz, 0u);
    std::vector<uint8_t> eid_queued(mask_sz, 0u);
    std::vector<StepMisses> step_misses(count);
    std::vector<uint32_t> layer_occ(n_layers, 0u);
    std::vector<CandPromo> cands;
    cands.reserve(64);

    // Increment global_tick_ once per call so equal-age slots across L0..L39 share identical timestamps.
    ++global_tick_;
    uint32_t batch_tokens = 1u;

    // Phase 1a: decay scores, accumulate routed counts/stats, and pin ALL hit slots across the entire batch.
    for (uint32_t idx = 0; idx < count; ++idx) {
        const uint32_t l = layer_indices[idx];
        const size_t l_off = static_cast<size_t>(l) * 256u;
        LayerPool& lp = layers_[l];
        const uint32_t* top_ids = chosen_ids_flat + static_cast<size_t>(idx) * 8u;

        const uint32_t occ = ++layer_occ[l];
        if (occ > batch_tokens) batch_tokens = occ;

        ++lp.decode_steps;
        for (float& sc : lp.score) {
            sc *= dec_decay_;
        }

        StepMisses& sm = step_misses[idx];
        for (uint32_t k = 0; k < 8u; ++k) {
            const uint32_t eid = top_ids[k];
            lp.score[eid] += 1.0f;
            if (lp.decode_seen[eid] < 255u) {
                ++lp.decode_seen[eid];
            }
            ++lookups_;

            const int32_t slot = (lp.slot_count > 0) ? lp.expert_to_slot[eid] : -1;
            if (slot >= 0) {
                const uint32_t us = static_cast<uint32_t>(slot);
                slot_pinned[l_off + us] = 1u;
                lp.slot_last_tick[us] = global_tick_;
                if (lp.slot_promoting[us] == 0) {
                    ++hits_;
                    ++out.hits;
                } else {
                    // Still transferring in background; token used host BDA, do not re-enqueue.
                    ++misses_;
                    ++out.misses;
                }
            } else {
                sm.eids[sm.count++] = eid;
                ++misses_;
                ++out.misses;
            }
        }
    }

    // Phase 1b: gather miss candidates against the COMPLETE slot_pinned bitmap (prevents repeated-layer eviction of later hits).
    for (uint32_t idx = 0; idx < count; ++idx) {
        const uint32_t l = layer_indices[idx];
        const size_t l_off = static_cast<size_t>(l) * 256u;
        LayerPool& lp = layers_[l];
        StepMisses& sm = step_misses[idx];

        if (lp.slot_count == 0 || sm.count == 0) {
            continue;
        }

        std::sort(sm.eids, sm.eids + sm.count, [&lp](uint32_t a, uint32_t b) {
            if (lp.score[a] != lp.score[b]) return lp.score[a] > lp.score[b];
            return a < b;
        });

        for (uint32_t m = 0; m < sm.count; ++m) {
            const uint32_t eid = sm.eids[m];
            if (eid_queued[l_off + eid] != 0u) continue;

            int32_t chosen_slot = -1;
            bool is_free = false;
            float margin = 0.0f;
            uint64_t victim_tick = 0ull;

            for (uint32_t s = 0; s < lp.slot_count; ++s) {
                if (slot_pinned[l_off + s] == 0u &&
                    slot_reserved[l_off + s] == 0u &&
                    lp.slot_promoting[s] == 0 &&
                    lp.slot_expert[s] < 0) {
                    chosen_slot = static_cast<int32_t>(s);
                    is_free = true;
                    margin = lp.score[eid]; // is_free is compared first; no 1e9f offset (preserves float32 precision)
                    break;
                }
            }

            if (chosen_slot < 0 && lp.decode_seen[eid] >= min_hits_) {
                float best_score = std::numeric_limits<float>::infinity();
                uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
                for (uint32_t s = 0; s < lp.slot_count; ++s) {
                    if (slot_pinned[l_off + s] != 0u ||
                        slot_reserved[l_off + s] != 0u ||
                        lp.slot_promoting[s] != 0) {
                        continue;
                    }
                    const int32_t veid = lp.slot_expert[s];
                    if (veid < 0) continue;
                    const float vs = lp.score[static_cast<uint32_t>(veid)];
                    const uint64_t vt = lp.slot_last_tick[s];
                    if (vs < best_score || (vs == best_score && vt < oldest_tick)) {
                        best_score = vs;
                        oldest_tick = vt;
                        chosen_slot = static_cast<int32_t>(s);
                    }
                }
                if (chosen_slot >= 0 && lp.score[eid] > best_score * guard_ratio_) {
                    margin = lp.score[eid] - best_score;
                    victim_tick = oldest_tick;
                } else {
                    chosen_slot = -1;
                }
            }

            if (chosen_slot >= 0) {
                const uint32_t us = static_cast<uint32_t>(chosen_slot);
                slot_reserved[l_off + us] = 1u;
                eid_queued[l_off + eid] = 1u;
                cands.push_back({l, eid, us, margin, victim_tick, is_free});
            }
        }
    }

    // Phase 2: apply global per-step SDMA contention cap (scaled by batch_tokens for batched same-layer MTP calls)
    // with a rotating layer tie-break cursor, then commit winning promotions.
    const uint32_t eff_max_promos = (max_promos_step_ > 0u) ? (max_promos_step_ * batch_tokens) : 0u;
    if (eff_max_promos > 0u && cands.size() > eff_max_promos) {
        const uint32_t n_layers_u = std::max<uint32_t>(1u, static_cast<uint32_t>(n_layers));
        const uint32_t tie_cursor = static_cast<uint32_t>(global_tick_);
        std::partial_sort(
            cands.begin(),
            cands.begin() + static_cast<std::ptrdiff_t>(eff_max_promos),
            cands.end(),
            [n_layers_u, tie_cursor](const CandPromo& a, const CandPromo& b) {
                if (a.is_free != b.is_free) return a.is_free > b.is_free;
                if (a.margin != b.margin) return a.margin > b.margin;
                if (a.victim_tick != b.victim_tick) return a.victim_tick < b.victim_tick;
                const uint32_t ra = (a.layer + tie_cursor) % n_layers_u;
                const uint32_t rb = (b.layer + tie_cursor) % n_layers_u;
                if (ra != rb) return ra < rb;
                return a.eid < b.eid;
            });
        cands.resize(eff_max_promos);
    }

    std::vector<PromoItem> promos;
    promos.reserve(cands.size());
    for (const CandPromo& c : cands) {
        LayerPool& lp = layers_[c.layer];
        if (lp.slot_expert[c.slot] >= 0) {
            const uint32_t old_eid = static_cast<uint32_t>(lp.slot_expert[c.slot]);
            lp.expert_to_slot[old_eid] = -1;
            if (reset_seen_on_evict_) {
                lp.decode_seen[old_eid] = 0u;
            }
            if (gpu_cache_map_ != nullptr) {
                gpu_cache_map_[static_cast<size_t>(c.layer) * 256u + old_eid] = -1;
            }
            ++evictions_;
        }
        lp.slot_expert[c.slot] = static_cast<int32_t>(c.eid);
        lp.expert_to_slot[c.eid] = static_cast<int32_t>(c.slot);
        lp.slot_promoting[c.slot] = 1; // Async-publish: GPU continues via host BDA until SDMA completes
        lp.slot_last_tick[c.slot] = global_tick_;
        ++promotions_;
        promos.push_back({c.layer, c.eid, c.slot});
    }
    out.promotions = static_cast<uint32_t>(promos.size());
    if (promos.empty()) {
        return out;
    }

    // Zero-copy SDMA directly from VirtualAlloc host_buf slabs to VRAM expert cache slabs.
    const uint32_t r = ring_idx_;
    ring_idx_ = (ring_idx_ + 1u) % kRingSlots;
    if (ring_done_vals_[r] > 0) {
        ctx_->wait_transfer(ring_done_vals_[r]);
        ring_done_vals_[r] = 0;
    }

    struct ZeroCopyRec {
        VkBuffer src_buf;
        VkBuffer dst_buf;
        VkBufferCopy copy;
    };
    std::vector<ZeroCopyRec> all_copies;
    all_copies.reserve(promos.size() * 3u);

    for (const PromoItem& p : promos) {
        LayerPool& lp = layers_[p.layer];
        if (lp.slot_compute_val[p.slot] > compute_done_val) {
            ctx_->wait_compute(lp.slot_compute_val[p.slot]);
        }
        lp.slot_compute_val[p.slot] = 0;

        const uint64_t src_g = lp.host_g_off + static_cast<uint64_t>(p.eid) * lp.gate_bytes;
        const uint64_t src_u = lp.host_u_off + static_cast<uint64_t>(p.eid) * lp.up_bytes;
        const uint64_t src_d = lp.host_d_off + static_cast<uint64_t>(p.eid) * lp.down_bytes;
        const uint64_t dst_slot_off = lp.buffer_offset + static_cast<uint64_t>(p.slot) * lp.slot_stride;

        all_copies.push_back({lp.host_buf, lp.buffer, {src_g, dst_slot_off, lp.gate_bytes}});
        all_copies.push_back({lp.host_buf, lp.buffer, {src_u, dst_slot_off + lp.gate_stride, lp.up_bytes}});
        all_copies.push_back({lp.host_buf, lp.buffer, {src_d, dst_slot_off + lp.gate_stride + lp.up_stride, lp.down_bytes}});
    }

    VkCommandBuffer cmd = transfer_cmds_[r];
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(promote_batch_zc)");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(promote_batch_zc)");

    // Group vkCmdCopyBuffer per unique (src_buf, dst_buf) pair.
    std::vector<std::pair<VkBuffer, VkBuffer>> pairs;
    for (const auto& rec : all_copies) {
        std::pair<VkBuffer, VkBuffer> key{rec.src_buf, rec.dst_buf};
        if (std::find(pairs.begin(), pairs.end(), key) == pairs.end()) {
            pairs.push_back(key);
        }
    }
    std::vector<VkBufferCopy> grouped;
    grouped.reserve(all_copies.size());
    for (const auto& key : pairs) {
        grouped.clear();
        for (const auto& rec : all_copies) {
            if (rec.src_buf == key.first && rec.dst_buf == key.second) {
                grouped.push_back(rec.copy);
            }
        }
        vkCmdCopyBuffer(cmd, key.first, key.second, static_cast<uint32_t>(grouped.size()), grouped.data());
    }

    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(promote_batch_zc)");
    const uint64_t tval = ctx_->submit_transfer_async(cmd);
    ring_done_vals_[r] = tval;
    for (const PromoItem& pj : promos) {
        layers_[pj.layer].slot_ready_val[pj.slot] = tval;
        pending_pubs_.push_back({pj.layer, pj.eid, pj.slot, tval});
    }

    (void)gate_exps;
    (void)up_exps;
    (void)down_exps;
    return out;
}

} // namespace qwen4
