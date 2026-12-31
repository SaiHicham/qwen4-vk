#pragma once

#include "qwen4/gguf.hpp"
#include "qwen4/vk_alloc.hpp"
#include "qwen4/vk_ctx.hpp"

#include <cstdint>
#include <vector>

namespace qwen4 {

struct alignas(8) LayerCacheMeta {
    uint64_t base_addr = 0;
    uint64_t gate_stride = 0;
    uint64_t up_stride = 0;
    uint64_t slot_stride = 0;
};
static_assert(sizeof(LayerCacheMeta) == 32, "LayerCacheMeta size must match GLSL LayerCacheMetaRef");

struct alignas(8) HostExpertBda {
    uint64_t gate = 0;
    uint64_t up = 0;
    uint64_t down = 0;
};
static_assert(sizeof(HostExpertBda) == 24, "HostExpertBda size must match GLSL HostBdaRef");

struct TokenExpertStats {
    uint32_t hits = 0;
    uint32_t misses = 0;
    uint32_t promotions = 0;
};

struct CachedExpertSlot {
    uint32_t expert_id = 0;
    float weight = 0.0f;
    VkDeviceAddress gate_addr = 0;
    VkDeviceAddress up_addr = 0;
    VkDeviceAddress down_addr = 0;
    uint64_t ready_transfer_val = 0;
    uint32_t cache_slot = 0;
};

struct MissedExpertItem {
    uint32_t expert_id = 0;
    float weight = 0.0f;
    int32_t promo_slot = -1; // >= 0 if selected for background SDMA promotion
};

struct ExpertLookupPlan {
    uint32_t hit_count = 0;
    CachedExpertSlot hits[8];
    uint64_t max_ready_transfer_val = 0;

    uint32_t miss_count = 0;
    MissedExpertItem misses[8];
};

struct PrefillHitExpert {
    uint32_t expert_id = 0;
    uint32_t cache_slot = 0;
    uint32_t token_count = 0;
    VkDeviceAddress gate_addr = 0;
    VkDeviceAddress up_addr = 0;
    VkDeviceAddress down_addr = 0;
    uint64_t ready_transfer_val = 0;
};

struct PrefillMissExpert {
    uint32_t expert_id = 0;
    uint32_t token_count = 0;
};

struct PrefillExpertPlan {
    std::vector<PrefillHitExpert> hits;
    std::vector<PrefillMissExpert> misses;
    uint64_t max_hit_ready_transfer_val = 0;
};

struct ExpertCacheStats {
    uint64_t cache_bytes_reserved = 0;
    uint32_t slots_per_layer = 0;
    uint32_t total_slots = 0;
    uint32_t resident_slots = 0;

    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t promotions = 0;
    uint64_t evictions = 0;

    uint64_t prefill_complete_calls = 0;
    uint64_t prefill_normalize_calls = 0;
    uint32_t nonzero_decode_seen_total = 0;
    float max_resident_score = 0.0f;
    bool any_prefill_dirty = false;

    double hit_rate_pct() const {
        return lookups ? (100.0 * static_cast<double>(hits) / static_cast<double>(lookups)) : 0.0;
    }
};

class VkExpertCache {
public:
    static VkExpertCache create(
        VkContext& ctx,
        VkAllocator& alloc,
        const std::vector<const TensorView*>& gate_exps,
        const std::vector<const TensorView*>& up_exps,
        const std::vector<const TensorView*>& down_exps,
        uint64_t requested_cache_mib = 0,
        uint32_t mtp_layer_idx = 0xffffffffu,
        uint32_t mtp_slot_floor = 20u,
        uint64_t extra_vram_reserve_bytes = 0);

    ~VkExpertCache();

    VkExpertCache(const VkExpertCache&) = delete;
    VkExpertCache& operator=(const VkExpertCache&) = delete;
    VkExpertCache(VkExpertCache&& other) noexcept;
    VkExpertCache& operator=(VkExpertCache&&) = delete;

    // Split active 8 experts into VRAM hits vs CPU misses and choose LFU+2Q promotions.
    ExpertLookupPlan lookup_and_plan(
        uint32_t layer,
        const uint32_t top_ids[8],
        const float top_weights[8],
        bool allow_promotions = true);

    // Queue background SDMA copy on dedicated transfer queue for planned promotions.
    void promote_planned_async(
        uint32_t layer,
        const ExpertLookupPlan& plan,
        const TensorView& w_gate,
        const TensorView& w_up,
        const TensorView& w_down);

    // Notify cache which compute timeline value last read a layer's active hit slots.
    void mark_hits_compute_fence(uint32_t layer, const ExpertLookupPlan& plan, uint64_t compute_val);

    // For ForceGpuStream mode: copies all 8 experts into 12 MiB VRAM scratch half via SDMA
    // and returns a full-hit ExpertLookupPlan (blocking on transfer_val via timeline wait on compute).
    ExpertLookupPlan stream_all_to_scratch_async(
        uint32_t layer,
        const TensorView& w_gate,
        const TensorView& w_up,
        const TensorView& w_down,
        const uint32_t top_ids[8],
        const float top_weights[8],
        uint64_t last_scratch_compute_val);

    // Prefill batched planning: updates exponential tail-weighted score and classifies hits vs misses.
    PrefillExpertPlan plan_prefill_access(
        uint32_t layer,
        const uint32_t counts[256],
        uint32_t chunk_tokens = 2048u,
        bool mark_prefill = true);

    // Mark arbitrary array of cache slots as last read by `compute_val`.
    void mark_slots_compute_fence(uint32_t layer, const uint32_t* slots, uint32_t count, uint64_t compute_val);

    // Stream <= 8 experts into ping-pong scratch half (0 or 1, 12 MiB each) via SDMA.
    uint64_t stream_experts_to_scratch_half(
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
        VkDeviceAddress* down_addrs_out);

    // Admit hottest missed experts from prefill chunk into free/LFU slots via background SDMA.
    uint32_t promote_prefill_misses_async(
        uint32_t layer,
        const PrefillExpertPlan& plan,
        const TensorView& w_gate,
        const TensorView& w_up,
        const TensorView& w_down);

    // Prefill -> decode handoff: flush tail SDMA promotions and normalize resident scores to [0.5*init_scale .. init_scale]
    // only when accumulated prefill tokens since last decode >= QWEN4_EC_NORM_MIN_TOKS (default 2048).
    void on_prefill_complete();

    // Reset score/decode_seen/prefill-phase state for a new unrelated session while keeping VRAM weights resident.
    void on_session_reset();

    void reset_stats();
    void reset_cache();

    // Optional GPU-visible [n_layers * 256] cache map mirror stored in ReBAR (-1 = miss, >= 0 = slot)
    void attach_gpu_map(int32_t* mapped_cache_map);
    // Optional GPU-visible [n_layers * slots_per_layer] VRAM slot base BDA table stored in ReBAR
    void attach_slot_bda_table(uint64_t* mapped_slot_bda_table);
    LayerCacheMeta layer_meta(uint32_t layer) const;

    bool has_host_bda() const { return has_host_bda_; }
    const std::vector<HostExpertBda>& host_expert_bda() const { return host_expert_bda_; }
    bool host_expert_cpu_ptrs(uint32_t layer,
                              const uint8_t*& gate_out,
                              const uint8_t*& up_out,
                              const uint8_t*& down_out) const;
    uint64_t max_pending_transfer_val() const;
    uint64_t publish_completed_transfers();
    void flush_pending_promotions();

    // End-of-token batched LRU/LFU update + SDMA promotion across trunk layers or explicit layer list.
    TokenExpertStats record_token_batch_and_promote(
        const uint32_t* chosen_ids_per_layer,
        uint32_t n_layers,
        uint64_t compute_done_val,
        const std::vector<const TensorView*>& gate_exps,
        const std::vector<const TensorView*>& up_exps,
        const std::vector<const TensorView*>& down_exps);

    TokenExpertStats record_layers_batch_and_promote(
        const uint32_t* layer_indices,
        const uint32_t* chosen_ids_flat,
        uint32_t count,
        uint64_t compute_done_val,
        const std::vector<const TensorView*>& gate_exps,
        const std::vector<const TensorView*>& up_exps,
        const std::vector<const TensorView*>& down_exps);

    ExpertCacheStats stats() const;
    uint32_t slots_per_layer() const { return slots_per_layer_; }
    uint32_t layer_slots(uint32_t layer) const { return layers_.at(layer).slot_count; }
    uint32_t layer_slot_base(uint32_t layer) const { return layers_.at(layer).slot_base_idx; }
    uint32_t total_slots() const { return total_slots_; }
    uint64_t reserved_bytes() const { return reserved_bytes_; }

    struct StreamPrepProf {
        double wait_compute_ms = 0.0;
        double wait_transfer_ms = 0.0;
        double cmd_record_ms = 0.0;
        double submit_ms = 0.0;
        uint64_t calls = 0;
        uint64_t copies = 0;
    };
    void reset_stream_prep_prof() const { stream_prep_prof_ = StreamPrepProf{}; }
    const StreamPrepProf& stream_prep_prof() const { return stream_prep_prof_; }

private:
    mutable StreamPrepProf stream_prep_prof_{};
    struct Slab {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceAddress base_addr = 0;
        uint64_t capacity = 0;
    };

    struct HostSlab {
        void* host_ptr = nullptr;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceAddress base_addr = 0;
        uint64_t capacity = 0;
    };

    struct LayerPool {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceAddress base_addr = 0;
        uint64_t buffer_offset = 0;

        VkBuffer host_buf = VK_NULL_HANDLE;
        const uint8_t* host_cpu_base = nullptr;
        uint64_t host_g_off = 0;
        uint64_t host_u_off = 0;
        uint64_t host_d_off = 0;

        uint64_t gate_bytes = 0;
        uint64_t up_bytes = 0;
        uint64_t down_bytes = 0;
        uint64_t gate_stride = 0; // aligned 256
        uint64_t up_stride = 0;   // aligned 256
        uint64_t down_stride = 0; // aligned 256
        uint64_t slot_stride = 0;
        uint32_t slot_count = 0;
        uint32_t slot_base_idx = 0;

        int32_t expert_to_slot[256] = {};
        float score[256] = {};
        uint8_t decode_seen[256] = {};
        uint32_t prefill_chunks = 0;
        uint32_t prefill_tokens_since_decode = 0;
        uint32_t decode_steps = 0;
        bool prefill_dirty = false;

        std::vector<int32_t> slot_expert;
        std::vector<uint64_t> slot_last_tick;
        std::vector<uint64_t> slot_ready_val;
        std::vector<uint64_t> slot_compute_val;
        std::vector<uint8_t> slot_promoting;
    };

    struct PendingPub {
        uint32_t layer = 0;
        uint32_t eid = 0;
        uint32_t slot = 0;
        uint64_t ready_val = 0;
    };

    VkExpertCache() = default;
    void cleanup();
    Slab allocate_concurrent_vram_slab(uint64_t size_bytes, uint32_t mem_type_idx) const;

    static constexpr uint32_t kRingSlots = 4;
    static constexpr uint64_t kRingSlotBytes = 16ull * 1024ull * 1024ull; // 16 MiB * 4 = 64 MiB HOST RAM

    VkContext* ctx_ = nullptr;
    uint32_t slots_per_layer_ = 0;
    uint32_t total_slots_ = 0;
    uint64_t reserved_bytes_ = 0;
    uint64_t global_tick_ = 0;
    int32_t* gpu_cache_map_ = nullptr;
    uint64_t* gpu_slot_bda_table_ = nullptr;
    bool has_host_bda_ = false;

    std::vector<Slab> cache_slabs_;
    std::vector<HostSlab> host_slabs_;
    std::vector<HostExpertBda> host_expert_bda_;
    std::vector<PendingPub> pending_pubs_;
    std::vector<LayerPool> layers_;

    // ForceGpuStream scratch (12 MiB DeviceLocal, concurrent)
    Slab scratch_slab_;
    uint64_t scratch_gate_stride_ = 0;

    // Async SDMA staging ring (48 MiB HOST_VISIBLE)
    VkBuffer staging_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem_ = VK_NULL_HANDLE;
    uint8_t* staging_mapped_ = nullptr;
    VkCommandBuffer transfer_cmds_[kRingSlots] = {};
    uint64_t ring_done_vals_[kRingSlots] = {};
    uint32_t ring_idx_ = 0;

    uint64_t lookups_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t promotions_ = 0;
    uint64_t evictions_ = 0;
    uint64_t prefill_complete_calls_ = 0;
    uint64_t prefill_normalize_calls_ = 0;

    // Continuous decayed-LFU + tail-warm prefill policy knobs (env-overridable at create()).
    float pf_decay_ = 0.5f;
    float init_scale_ = 4.0f;
    float dec_decay_ = 0.999f;
    uint32_t min_hits_ = 2u;
    float guard_ratio_ = 1.0f;
    uint32_t max_promos_step_ = 12u;
    bool reset_seen_on_evict_ = true;
    uint32_t norm_min_toks_ = 2048u;
};

} // namespace qwen4
