#pragma once

#include "qwen4/cpu_moe_pool.hpp"
#include "qwen4/gguf.hpp"
#include "qwen4/model.hpp"
#include "qwen4/vk_alloc.hpp"
#include "qwen4/vk_ctx.hpp"
#include "qwen4/vk_expert_cache.hpp"
#include "qwen4/vk_iq_luts.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {

enum class MoeExecMode {
    HybridSplitCache,
    ForceGpuStream,
    CpuAvx2Only,
};

enum class KvCacheMode {
    Int8G8,
    Int4C64,
    Int4Kc64Vc32,
};

inline const char* kv_cache_mode_name(KvCacheMode m) {
    switch (m) {
        case KvCacheMode::Int8G8:       return "int8";
        case KvCacheMode::Int4C64:      return "int4_c64";
        case KvCacheMode::Int4Kc64Vc32: return "int4_kc64_vc32";
    }
    return "int8";
}

struct VkForwardTimings {
    double host_embed_ple_ms = 0.0;
    double gpu_dense_ms = 0.0;
    double gpu_moe_ms = 0.0;
    double gpu_moe_gu_ms = 0.0;
    double gpu_moe_dn_ms = 0.0;
    double cpu_moe_ms = 0.0;
    double moe_wall_ms = 0.0;
    double sync_overhead_ms = 0.0;
    double gpu_wall_ms = 0.0;
    double total_ms = 0.0;
    uint32_t moe_hits = 0;
    uint32_t moe_misses = 0;
    uint32_t moe_promotions = 0;
};

struct VkPrefillTimings {
    double host_embed_ple_ms = 0.0;
    double gpu_dense_ms = 0.0;
    double gpu_moe_ms = 0.0;
    double gpu_moe_gu_ms = 0.0;
    double gpu_moe_dn_ms = 0.0;
    double cpu_moe_ms = 0.0;
    double moe_wall_ms = 0.0;
    double sync_overhead_ms = 0.0;
    double total_ms = 0.0;
    uint32_t tokens = 0;
    uint32_t chunks = 0;
    uint32_t moe_hits = 0;
    uint32_t moe_misses = 0;
    uint32_t gpu_stream_experts = 0;
    uint32_t cpu_miss_experts = 0;
    uint32_t moe_promotions = 0;
    uint32_t unique_experts = 0;
};

struct alignas(8) KvPageTable {
    uint64_t k_q[32] = {};
    uint64_t v_q[32] = {};
    uint64_t k_s[32] = {};
    uint64_t v_s[32] = {};
    uint64_t idx_p[32] = {};
};
static_assert(sizeof(KvPageTable) == 1280, "KvPageTable size must match GLSL KvPageTableRef");

struct alignas(8) KvHotDesc {
    uint64_t hot_k_q = 0;
    uint64_t hot_v_q = 0;
    uint64_t hot_k_s = 0;
    uint64_t hot_v_s = 0;
    uint64_t block_slot_ptr = 0;    // uint16_t[max_blocks], 0xFFFF = not cached
    uint64_t slot_block_ptr = 0;    // uint32_t[kKvHotBlocks], 0xFFFFFFFF = free
    uint64_t slot_last_gen_ptr = 0; // uint32_t[kKvHotBlocks]
    uint64_t meta_ptr = 0;          // uint32_t[4]: [0]=cursor, [1]=gen, [2]=hits, [3]=misses
};
static_assert(sizeof(KvHotDesc) == 64, "KvHotDesc size must match GLSL KvHotDescRef");

struct alignas(8) KvInt4HotDesc {
    uint64_t hot_k_q = 0;
    uint64_t hot_v_q = 0;
    uint64_t hot_k_s = 0;
    uint64_t hot_v_s = 0;
    uint64_t block_slot_ptr = 0;
    uint64_t slot_block_ptr = 0;
    uint64_t slot_last_gen_ptr = 0;
    uint64_t meta_ptr = 0;
    uint64_t chunk_slot_ptr = 0;
    uint64_t cslot_chunk_ptr = 0;
    uint64_t cslot_last_gen_ptr = 0;
    uint64_t cmeta_ptr = 0;
};
static_assert(sizeof(KvInt4HotDesc) == 96, "KvInt4HotDesc size must match GLSL KvInt4HotDescRef");

class VkQwen4Model {
public:
    static constexpr uint32_t kKvPageTokens = 4096u;
    static constexpr uint32_t kKvMaxPages = 32u;
    static constexpr uint32_t kKvQ8Group = 8u;
    static constexpr uint32_t kKvHotBlocks = 2048u;
    static constexpr uint32_t kKvHotChunks = 1024u;
    static constexpr uint32_t kInt4ChunkTokens = 64u;
    static constexpr uint32_t kInt4TailCap = 128u;
    static constexpr uint32_t kMaxSparseBlocks = 512u;
    static constexpr uint32_t kPrefillChunk = 2048u;
    static constexpr uint32_t kMaxPrefillMicroBatches = 48u;

    static VkQwen4Model load(
        VkContext& ctx,
        const GgufArchive& archive,
        const std::string& shader_dir,
        uint32_t max_seq_len = 32768,
        uint64_t requested_cache_mib = 0,
        bool enable_mtp = true,
        KvCacheMode kv_mode = KvCacheMode::Int8G8);

    ~VkQwen4Model();
    VkQwen4Model(const VkQwen4Model&) = delete;
    VkQwen4Model& operator=(const VkQwen4Model&) = delete;
    VkQwen4Model(VkQwen4Model&& other) noexcept;
    VkQwen4Model& operator=(VkQwen4Model&&) = delete;

    const Qwen4Config& config() const { return cfg_; }
    uint32_t max_seq_len() const { return max_seq_len_; }
    uint64_t dense_weight_bytes() const { return dense_weight_bytes_; }
    uint32_t dense_tensor_count() const { return dense_tensor_count_; }
    uint64_t state_bytes() const { return state_bytes_; }
    double weight_upload_ms() const { return weight_upload_ms_; }
    uint32_t cpu_worker_threads() const { return cpu_pool_ ? cpu_pool_->thread_count() : 1u; }

    void set_moe_exec_mode(MoeExecMode mode) { moe_mode_ = mode; }
    MoeExecMode moe_exec_mode() const { return moe_mode_; }
    void set_profile_timestamps(bool enable) { profile_timestamps_ = enable; }
    bool profile_timestamps() const { return profile_timestamps_; }

    MemoryBudgetSnapshot memory_budget() const;
    ExpertCacheStats expert_cache_stats() const;
    void reset_expert_cache();
    void reset_expert_cache_stats();

    void reset_state();
    void ensure_kv_capacity(uint32_t required_tokens);

    void forward_token(
        int32_t token_id,
        bool compute_logits,
        std::vector<float>* logits_out,
        VkForwardTimings* timings_out = nullptr,
        bool trace = false);

    // Cooperative-matrix batched prefill (chunk_size = kPrefillChunk = 256)
    void forward_prefill(
        const std::vector<int32_t>& token_ids,
        bool compute_last_logits,
        std::vector<float>* logits_out,
        VkPrefillTimings* timings_out = nullptr,
        bool trace = false,
        std::vector<std::vector<float>>* row_logits = nullptr,
        bool tentative_rows = false);

    // Speculative verify helper: same as forward_prefill, but with row_logits != nullptr
    // every row's LM-head logits are returned (requires token_ids.size() <= kSpecMaxRows).
    void forward_prefill_rows(
        const std::vector<int32_t>& token_ids,
        std::vector<std::vector<float>>* row_logits,
        std::vector<float>* logits_out,
        VkPrefillTimings* timings_out = nullptr,
        std::vector<int32_t>* row_argmax_out = nullptr,
        bool trace = false);

    // ---- MTP (NextN) drafter -------------------------------------------------
    static constexpr uint32_t kSpecMaxRows = 8;
    static constexpr uint32_t kNoMtpLayer = 0xffffffffu;

    bool mtp_available() const { return mtp_layer_index_ != kNoMtpLayer; }
    uint32_t mtp_layer_index() const { return mtp_layer_index_; }
    uint32_t pos() const { return pos_; }
    void set_pos(uint32_t p) { pos_ = p; }
    int32_t prev_token(int i) const { return prev_tokens_[i]; }
    void set_prev_tokens(int32_t a, int32_t b) { prev_tokens_[0] = a; prev_tokens_[1] = b; }
    VkDeviceAddress prefill_row_addr(uint32_t row) const {
        return pf_R_addr_ + static_cast<uint64_t>(row) * cfg_.hc_dim * sizeof(float);
    }
    VkDeviceAddress mtp_seed_addr() const { return rb_mtp_seed_.addr; }
    void* mtp_seed_mapped() const { return rb_mtp_seed_.mapped; }
    uint32_t prefill_last_rows() const { return pf_last_rows_; }
    void copy_prefill_row_to_seed(uint32_t row);
    void copy_current_R_to_seed();
    VkDeviceAddress scratch_R_addr() const { return d_R_.addr; }

    // Runs the blk.<n_trunk> NextN block for one token at the MTP's own relative position
    // (mtp_pos(), advanced by 1 per call). The origin is set when the drafter starts being fed,
    // so a long prompt only needs its last window in the MTP history.
    // seed_addr points at the trunk's 4-stream residual [hc_dim] F32 for the previous token.
    void set_draft_vocab(const std::vector<int32_t>& token_ids);
    uint32_t draft_vocab_size() const { return draft_vocab_count_; }
    void forward_mtp_token(int32_t token_id, VkDeviceAddress seed_addr, bool compute_logits,
                           std::vector<float>* logits_out, VkForwardTimings* timings_out = nullptr);
    void draft_mtp_steps(int32_t first_token_id, VkDeviceAddress first_seed_addr, uint32_t K,
                         std::vector<int32_t>& draft_ids_out, std::vector<float>& draft_probs_out,
                         double* draft_head_ms_out = nullptr, bool force_cpu_fallback = false,
                         int32_t copy_seed_prefill_row = -1, bool snapshot_mtp_only = false);
    void catchup_mtp_batch(const int32_t* token_ids, const VkDeviceAddress* seed_addrs,
                           uint32_t count, bool force_cpu_fallback = false,
                           int32_t restore_verify_row_idx = -1);
    uint32_t mtp_pos() const { return mtp_pos_; }
    void set_mtp_pos(uint32_t p) { mtp_pos_ = p; }
    bool has_verify_row_snap() const { return d_verify_row_snap_.buffer != VK_NULL_HANDLE; }

    struct MtpProfileStats {
        uint64_t draft_tokens = 0;
        uint64_t catchup_tokens = 0;
        uint64_t blk40_hits = 0;
        uint64_t blk40_misses = 0;
        double draft_trunk_ms = 0.0;
        double draft_moe_ms = 0.0;
        double draft_lm_ms = 0.0;
        double catchup_restore_ms = 0.0;
        double catchup_trunk_ms = 0.0;
        double catchup_moe_ms = 0.0;
    };
    void reset_mtp_profile_stats() { mtp_prof_ = MtpProfileStats{}; }
    const MtpProfileStats& mtp_profile_stats() const { return mtp_prof_; }

    // Rollback snapshots (GDN S/conv, PLE history, QSA indexer tails) + host scalars.
    void snapshot_state();
    void snapshot_mtp_state();
    void restore_state();
    void restore_mtp_snapshot();
    bool restore_verify_row(uint32_t row_idx, bool restore_mtp = true);
    void reset_mtp_state();

    // Host-RAM prefix-reuse checkpoints (copies snap_regions_ via one HostCached staging buffer;
    // QSA KV pages are append-only by position and never need copying in a single-session cache).
    struct HostCheckpoint {
        std::vector<uint8_t> data;
        std::vector<uint8_t> int4_tail_data;
        uint32_t pos = 0;
        uint32_t mtp_pos = 0;
        uint32_t committed_q_len = 0;
        uint32_t mtp_committed_q_len = 0;
        int32_t prev_tokens[2] = {-1, -1};
        bool valid() const { return !data.empty(); }
    };
    uint64_t host_checkpoint_bytes() const { return snap_total_bytes_ + int4_tail_total_bytes_; }
    uint64_t kv_page_bytes() const { return kv_page_bytes_; }
    uint32_t max_kv_pages() const { return max_kv_pages_; }
    uint32_t allocated_kv_pages() const { return allocated_kv_pages_; }
    uint64_t kv_reserve_bytes() const { return kv_reserve_bytes_; }
    uint64_t kv_host_bytes() const;
    uint64_t kv_vram_fixed_bytes() const { return kv_vram_fixed_bytes_; }
    bool kv_offload_enabled() const { return kv_offload_; }
    KvCacheMode kv_cache_mode() const { return kv_mode_; }
    uint32_t committed_q_len() const { return committed_q_len_; }
    uint32_t mtp_committed_q_len() const { return mtp_committed_q_len_; }
    void int4_decode_pipeline_stats(PipelineExecStats& dense, PipelineExecStats& sparse) const;
    // Releases read-only GGUF shard mappings whose tensors are fully resident in VRAM or private
    // host slabs (host_slabs_ + host_embd_ptr_). Never releases ple_table_'s shard.
    // Call only when no external consumer (e.g. CPU reference model) still reads `archive`.
    uint64_t release_redundant_shard_mappings(GgufArchive& archive);
    void kv_hot_stats(uint64_t& hits, uint64_t& misses) const;
    void reset_kv_hot_stats();
    void save_state_to_host(HostCheckpoint& out);
    void load_state_from_host(const HostCheckpoint& cp);

    // GEMV multi-row self-test: compares batch_m = 1..4 against separate single-row calls
    // on real weights of every dense type present in the model. Returns true if all match.
    bool verify_multrow_gemv(bool trace = false);

    // Synthetic 8192-token sparse QSA parity & multi-step execution self-test (Gate 4b)
    bool verify_synthetic_8k_qsa(bool trace = false);

    // Gate 2 int4_asym KV self-test: pipeline stats (VGPR/scratch), single-layer parity at S=4096 & 32768
    // vs exact FP64 oracle and int8-g8 comparison, plus chunk-boundary (63->64->65, 127->128->129) checks.
    bool verify_int4_kv_single_layer(bool trace = false);
    void flush_committed_int4_chunks_sync(bool flush_trunk = true, bool flush_mtp = true);
    void reset_qsa_timing_accum();
    double last_qsa_attn_us_per_layer() const;

private:
    struct VkLayerWeights {
        bool is_recurrent = true;
        bool has_ple = false;

        GpuTensor hc_attn_norm;
        GpuTensor hc_attn_down_inject;
        GpuTensor hc_attn_up;
        GpuTensor hc_ffn_norm;
        GpuTensor hc_ffn_down_inject;
        GpuTensor hc_ffn_up;

        // Layer-1 PLE
        GpuTensor ple_key;
        GpuTensor ple_value;
        GpuTensor ple_norm_key;
        GpuTensor ple_norm_query;
        GpuTensor ple_norm_conv;
        GpuTensor ple_conv1d;

        // GDN (30 layers)
        GpuTensor attn_qkv_gate;
        GpuTensor ssm_beta_alpha;
        GpuTensor ssm_conv1d;
        GpuTensor ssm_a;
        GpuTensor ssm_dt_bias;
        GpuTensor ssm_norm;
        GpuTensor ssm_out;

        // QSA + sparse indexer (10 layers)
        GpuTensor attn_q;
        GpuTensor attn_k;
        GpuTensor attn_v;
        GpuTensor attn_output;
        GpuTensor attn_q_norm;
        GpuTensor attn_k_norm;
        GpuTensor indexer_q_proj;
        GpuTensor indexer_k_proj;
        GpuTensor indexer_q_norm;
        GpuTensor indexer_k_norm;

        // MoE router + shared expert on GPU
        GpuTensor ffn_gate_inp;
        GpuTensor ffn_gate_inp_shexp;
        GpuTensor ffn_gate_shexp;
        GpuTensor ffn_up_shexp;
        GpuTensor ffn_down_shexp;

        // Routed experts on host mmap (cached selectively in VkExpertCache)
        const TensorView* ffn_gate_exps = nullptr;
        const TensorView* ffn_up_exps = nullptr;
        const TensorView* ffn_down_exps = nullptr;
    };

    struct VkLayerState {
        GpuTensor gdn_S;
        GpuTensor gdn_conv;
        GpuTensor rb_kv_page_table; // [1] KvPageTable (ReBAR)
        GpuTensor qsa_idx_tail;      // [3, 128] F32 (DeviceLocal)
        GpuTensor qsa_idx_dead;      // [128] F32 (DeviceLocal)
        GpuTensor kv_hot_slab;       // [2048 blocks * 5 KiB] (DeviceLocal, when kv_offload_)
        GpuTensor kv_block_slot;     // [max_blocks] uint16_t (DeviceLocal)
        GpuTensor kv_slot_block;     // [2048] uint32_t (DeviceLocal)
        GpuTensor kv_slot_last_gen;  // [2048] uint32_t (DeviceLocal)
        GpuTensor rb_kv_hot_meta;    // [4] uint32_t (ReBAR: cursor, gen, hits, misses)
        GpuTensor rb_kv_hot_desc;    // [1] KvHotDesc (ReBAR)
        GpuTensor k_tail;            // [128][2][256] F16 (DeviceLocal, int4 modes)
        GpuTensor v_tail;            // [128][2][256] F16 (DeviceLocal, int4 modes)
        GpuTensor kv_chunk_slot;     // [max_chunks] uint16_t (DeviceLocal, int4+offload)
        GpuTensor kv_cslot_chunk;    // [hot_chunks] uint32_t (DeviceLocal, int4+offload)
        GpuTensor kv_cslot_last_gen; // [hot_chunks] uint32_t (DeviceLocal, int4+offload)
        GpuTensor rb_kv_hot_cmeta;   // [4] uint32_t (ReBAR, int4+offload)
        GpuTensor rb_kv_int4_hot_desc; // [1] KvInt4HotDesc (ReBAR, int4+offload)
        uint64_t  snap_S_off = 0;
        uint64_t  snap_conv_off = 0;
        uint64_t  snap_idx_tail_off = 0;
    };

    struct Pipelines {
        ComputePipeline f32_gemv;
        ComputePipeline bf16_gemv;
        ComputePipeline q8_0_gemv;
        ComputePipeline q4_k_gemv;
        ComputePipeline q5_k_gemv;
        ComputePipeline q6_k_gemv;
        ComputePipeline iq4_xs_gemv;

        ComputePipeline q4_k_gemv_m2;
        ComputePipeline q5_k_gemv_m2;
        ComputePipeline q6_k_gemv_m2;
        ComputePipeline iq4_xs_gemv_m2;

        ComputePipeline q4_k_gemv_m3;
        ComputePipeline q5_k_gemv_m3;
        ComputePipeline q6_k_gemv_m3;
        ComputePipeline iq4_xs_gemv_m3;

        ComputePipeline q4_k_gemv_m4;
        ComputePipeline q5_k_gemv_m4;
        ComputePipeline q6_k_gemv_m4;
        ComputePipeline iq4_xs_gemv_m4;

        ComputePipeline f32_gemv_multi;
        ComputePipeline bf16_gemv_multi;
        ComputePipeline q8_0_gemv_multi;
        ComputePipeline q4_k_gemv_multi;
        ComputePipeline q5_k_gemv_multi;
        ComputePipeline q6_k_gemv_multi;
        ComputePipeline iq4_xs_gemv_multi;

        ComputePipeline bf16_gemv_pack4;
        ComputePipeline bf16_gemv_pack4_m2;
        ComputePipeline bf16_gemv_pack4_m3;
        ComputePipeline bf16_gemv_pack4_m4;
        ComputePipeline bf16_gemv_pack4_multi;
        ComputePipeline f32_gemv_pack2;
        ComputePipeline f32_gemv_pack2_m2;
        ComputePipeline f32_gemv_pack2_m3;
        ComputePipeline f32_gemv_pack2_m4;
        ComputePipeline f32_gemv_pack2_multi;
        ComputePipeline q8_0_gate_up_silu;
        ComputePipeline q8_0_gate_up_silu_m2;
        ComputePipeline q8_0_gate_up_silu_m3;
        ComputePipeline q8_0_gate_up_silu_m4;
        ComputePipeline q8_0_gate_up_silu_multi;

        ComputePipeline iq1_m_moe;
        ComputePipeline iq2_xxs_moe;
        ComputePipeline iq2_xs_moe;
        ComputePipeline iq2_s_moe;
        ComputePipeline iq3_xxs_moe;
        ComputePipeline iq3_s_moe;
        ComputePipeline q4_k_moe;

        ComputePipeline iq1_m_moe_multi;
        ComputePipeline iq2_xxs_moe_multi;
        ComputePipeline iq2_xs_moe_multi;
        ComputePipeline iq2_s_moe_multi;
        ComputePipeline iq3_xxs_moe_multi;
        ComputePipeline iq3_s_moe_multi;
        ComputePipeline verify_moe_group;

        ComputePipeline rms_norm;
        ComputePipeline hc_mix_gate;
        ComputePipeline hc_write;
        ComputePipeline hc_write_rms_norm;
        ComputePipeline hc_down_silu;
        ComputePipeline hc_down_silu_m2;
        ComputePipeline hc_down_silu_m3;
        ComputePipeline hc_down_silu_m4;
        ComputePipeline hc_down_silu_multi;
        ComputePipeline hc_up_mix;
        ComputePipeline hc_up_mix_m2;
        ComputePipeline hc_up_mix_m3;
        ComputePipeline hc_up_mix_m4;
        ComputePipeline hc_up_mix_multi;
        ComputePipeline ple_layer1;
        ComputePipeline silu_mul;
        ComputePipeline softmax_topk8;
        ComputePipeline argmax_f32;
        ComputePipeline emb_lookup_bf16;
        ComputePipeline gdn_step;
        ComputePipeline qsa_decode;
        ComputePipeline qsa_index;
        ComputePipeline kv_promote;
        ComputePipeline kv_int4_asym_encode;
        ComputePipeline qsa_decode_int4_aux;
        ComputePipeline qsa_decode_int4_dense;
        ComputePipeline qsa_decode_int4_sparse;
        ComputePipeline qsa_prefill_int4;
        ComputePipeline qsa_prefill_fa_int4;
        ComputePipeline kv_promote_int4;

        ComputePipeline f32_to_f16;
        ComputePipeline dequant_dense_f16;
        ComputePipeline dequant_iq_f16;
        ComputePipeline coop_gemm;
        ComputePipeline coop_gemm_f32;
        ComputePipeline coop_gemm_bf16;
        ComputePipeline coop_gemm_q8_0;
        ComputePipeline coop_gemm_q4_k;
        ComputePipeline coop_gemm_q5_k;
        ComputePipeline coop_gemm_q6_k;
        ComputePipeline coop_gemm_iq4_xs;
        ComputePipeline coop_gemm_iq2_xxs;
        ComputePipeline coop_gemm_iq2_xs;
        ComputePipeline coop_gemm_iq2_s;
        ComputePipeline coop_gemm_iq3_xxs;
        ComputePipeline coop_gemm_iq3_s;
        ComputePipeline coop_gemm_iq1_m;
        ComputePipeline coop_gemm_iq2_s_nolut;
        ComputePipeline coop_gemm_iq1_m_nolut;
        ComputePipeline coop_gemm_f32_bm64;
        ComputePipeline coop_gemm_bf16_bm64;
        ComputePipeline coop_gemm_q8_0_bm64;
        ComputePipeline coop_gemm_q4_k_bm64;
        ComputePipeline coop_gemm_q5_k_bm64;
        ComputePipeline coop_gemm_q6_k_bm64;
        ComputePipeline coop_gemm_iq4_xs_bm64;
        ComputePipeline coop_gemm_dense_bm128[7];
        ComputePipeline coop_gemm_dense_bm128_bn128[7];
        ComputePipeline coop_gemm_dense_bm64_bn128[7];
        ComputePipeline coop_gemm_iq2_xxs_bm64;
        ComputePipeline coop_gemm_iq2_xs_bm64;
        ComputePipeline coop_gemm_iq2_s_nolut_bm64;
        ComputePipeline coop_gemm_iq3_xxs_bm64;
        ComputePipeline coop_gemm_iq3_s_bm64;
        ComputePipeline coop_gemm_iq1_m_nolut_bm64;
        ComputePipeline coop_gemm_iq2_xxs_bm128;
        ComputePipeline coop_gemm_iq2_xs_bm128;
        ComputePipeline coop_gemm_iq2_s_nolut_bm128;
        ComputePipeline coop_gemm_iq3_xxs_bm128;
        ComputePipeline coop_gemm_iq3_s_bm128;
        ComputePipeline coop_gemm_iq1_m_nolut_bm128;
        ComputePipeline moe_batch_ops;
        ComputePipeline gdn_prefill;
        ComputePipeline gdn_prefill_zbar_c4;
        ComputePipeline hc_prefill_ops;
        ComputePipeline qsa_prefill;
        ComputePipeline qsa_prefill_fa;
        ComputePipeline emb_bcast;

        void destroy(const VkContext& ctx);
    };

    VkQwen4Model(
        VkContext& ctx,
        const GgufArchive& archive,
        const std::string& shader_dir,
        uint32_t max_seq_len,
        uint64_t requested_cache_mib,
        bool enable_mtp,
        KvCacheMode kv_mode);

    const ComputePipeline& gemv_pipeline_for(GgmlType type) const;
    const ComputePipeline& gemv_pipeline_multi_for(GgmlType type, uint32_t batch_m = 4u) const;
    const ComputePipeline& moe_pipeline_for(GgmlType type) const;
    const ComputePipeline& moe_pipeline_multi_for(GgmlType type) const;

    void cmd_gemv(VkCommandBuffer cmd, const GpuTensor& w, uint32_t K, uint32_t N,
                  VkDeviceAddress x_addr, VkDeviceAddress y_addr,
                  VkDeviceAddress row_ids_bda = 0ull) const;
    void cmd_gemv_multi(VkCommandBuffer cmd, const GpuTensor& w, uint32_t K, uint32_t N,
                        VkDeviceAddress x_addr, VkDeviceAddress y_addr,
                        uint32_t batch_m, uint32_t in_stride, uint32_t out_stride) const;
    void cmd_rms_norm(VkCommandBuffer cmd, VkDeviceAddress x_addr, VkDeviceAddress w_addr,
                      VkDeviceAddress y_addr, uint32_t cols, uint32_t groups,
                      bool shared_weight) const;
    void cmd_hc_read(VkCommandBuffer cmd, VkDeviceAddress r_addr,
                     const GpuTensor& w_norm, const GpuTensor& w_down, const GpuTensor& w_up,
                     bool has_inject, VkDeviceAddress mixed_out, bool skip_rms_norm = false) const;
    void cmd_hc_write(VkCommandBuffer cmd, VkDeviceAddress r_addr,
                      VkDeviceAddress block_out, VkDeviceAddress inject_addr) const;
    void cmd_hc_write_rms_norm(VkCommandBuffer cmd, VkDeviceAddress r_addr,
                               VkDeviceAddress block_out, VkDeviceAddress inject_addr,
                               VkDeviceAddress w_norm_addr, VkDeviceAddress y_addr,
                               uint32_t inject_stride = 0u) const;
    void cmd_split_moe_merge(VkCommandBuffer cmd, bool has_gpu, bool has_cpu) const;

    void ensure_prefill_buffers();
    void cmd_f32_to_f16(VkCommandBuffer cmd, VkDeviceAddress src_f32, VkDeviceAddress dst_f16, uint32_t count) const;
    void cmd_coop_proj(VkCommandBuffer cmd, const GpuTensor& w, VkDeviceAddress a_f16,
                       uint32_t M, uint32_t K, uint32_t N, VkDeviceAddress c_f32,
                       bool emit_barrier = true, bool out_f16 = false) const;
    const ComputePipeline* coop_gemm_dense_for(GgmlType t, bool use_bm64) const;
    const ComputePipeline* coop_gemm_iq_for(GgmlType t, bool use_bm64) const;
    void record_qsa_block(VkCommandBuffer cmd, const VkLayerWeights& lw, const VkLayerState& st,
                          int64_t pos, bool is_mtp = false, bool allow_int4_flush = false);
    void cmd_invalidate_int4_hot(VkCommandBuffer cmd, const VkLayerState& st, uint32_t min_block) const;
    void cmd_encode_int4_chunks(VkCommandBuffer cmd, const VkLayerState& st,
                                uint32_t chunk_start, uint32_t n_chunks,
                                uint32_t pos_batch = 0u, uint32_t batch_len = 0u,
                                VkDeviceAddress k_batch = 0ull, VkDeviceAddress v_batch = 0ull) const;
    void assert_int4_tail_bound(uint32_t pos0, uint32_t committed, uint32_t B, const char* where) const;
    void prepare_mtp_scratch();
    uint64_t rebuild_snap_regions();
    void cmd_hc_read_batch(VkCommandBuffer cmd, uint32_t B, VkDeviceAddress r_addr,
                           const GpuTensor& w_norm, const GpuTensor& w_down, const GpuTensor& w_up,
                           bool has_inject, VkDeviceAddress mixed_out_f32, VkDeviceAddress mixed_out_f16,
                           int prof_slot_base = 0, bool skip_norm = false) const;
    void cmd_hc_write_read_norm_batch(VkCommandBuffer cmd, uint32_t B, VkDeviceAddress r_addr,
                                      VkDeviceAddress block_out, VkDeviceAddress inject_addr,
                                      VkDeviceAddress w_norm_addr,
                                      VkDeviceAddress xn_out_f32, VkDeviceAddress xn_out_f16,
                                      uint32_t inject_stride, int prof_slot_base = 0) const;
    void cmd_hc_read_batch_gemv(VkCommandBuffer cmd, uint32_t B, VkDeviceAddress r_addr,
                                const GpuTensor& w_norm, const GpuTensor& w_down, const GpuTensor& w_up,
                                bool has_inject, VkDeviceAddress mixed_out_f32,
                                bool skip_rms_norm = false) const;
    void forward_verify(const std::vector<int32_t>& token_ids,
                        std::vector<std::vector<float>>* row_logits,
                        std::vector<float>* logits_out,
                        VkPrefillTimings* timings_out,
                        std::vector<int32_t>* row_argmax_out = nullptr,
                        bool trace = false);
    void cmd_hc_write_batch(VkCommandBuffer cmd, uint32_t B, VkDeviceAddress r_addr,
                            VkDeviceAddress block_out, VkDeviceAddress inject_addr, uint32_t inject_stride) const;
    void cmd_hc_write_rms_norm_batch(VkCommandBuffer cmd, uint32_t B, VkDeviceAddress r_addr,
                                     VkDeviceAddress block_out, VkDeviceAddress inject_addr,
                                     VkDeviceAddress w_norm_addr, VkDeviceAddress y_addr,
                                     uint32_t inject_stride) const;
    void cmd_split_moe_merge_batch(VkCommandBuffer cmd, uint32_t B, bool has_gpu, bool has_cpu) const;

    VkContext* ctx_ = nullptr;
    std::unique_ptr<VkAllocator> alloc_;
    Qwen4Config cfg_;
    uint32_t max_seq_len_ = 1024;
    MoeExecMode moe_mode_ = MoeExecMode::HybridSplitCache;

    Pipelines pipes_;
    IqLutTable iq_luts_;
    std::unique_ptr<CpuMoePool> cpu_pool_;
    std::unique_ptr<VkExpertCache> expert_cache_;

    const TensorView* token_embd_ = nullptr;
    const TensorView* ple_table_ = nullptr;

    GpuTensor output_hc_norm_;
    GpuTensor output_hc_down_;
    GpuTensor output_hc_up_;
    GpuTensor output_;

    std::vector<VkLayerWeights> layers_;
    std::vector<VkLayerState> states_;
    GpuTensor d_ple_hist_;
    GpuTensor d_rope_inv_freq_;

    // DeviceLocal activation scratch
    GpuTensor d_R_;
    GpuTensor d_xn_;
    GpuTensor d_hc_down_out_;
    GpuTensor d_hc_lo_;
    GpuTensor d_hc_gate_raw_;
    GpuTensor d_mixed_dev_;
    GpuTensor d_block_out_;

    // PLE Layer-1 scratch
    GpuTensor d_ple_key_raw_;
    GpuTensor d_ple_key_;
    GpuTensor d_ple_query_;
    GpuTensor d_ple_value_;
    GpuTensor d_ple_gated_;
    GpuTensor d_ple_normed_;

    // GDN scratch
    GpuTensor d_gdn_qkv_z_;
    GpuTensor d_gdn_beta_alpha_;
    GpuTensor d_gdn_h_;
    GpuTensor d_gdn_y_;

    // QSA & Indexer scratch
    GpuTensor d_qsa_q_full_;
    GpuTensor d_qsa_k_cur_;
    GpuTensor d_qsa_v_cur_;
    GpuTensor d_qsa_q_cur_;
    GpuTensor d_qsa_attn_out_;
    GpuTensor d_idx_q_raw_;
    GpuTensor d_idx_k_raw_;
    GpuTensor d_idx_q_cur_;
    GpuTensor d_idx_scores_;
    GpuTensor d_idx_sel_blocks_;

    uint32_t allocated_kv_pages_ = 0;
    uint32_t max_kv_pages_ = 0;
    bool kv_offload_ = false;
    KvCacheMode kv_mode_ = KvCacheMode::Int8G8;
    uint32_t kv_hot_blocks_ = kKvHotBlocks;
    uint32_t kv_hot_chunks_ = kKvHotChunks;
    uint32_t kv_promote_wgs_ = 128u;
    uint32_t qsa_dec_splits_ = 16u;
    uint32_t kv_hot_max_blocks_ = 0;
    uint32_t kv_hot_max_chunks_ = 0;
    uint32_t committed_q_len_ = 0;
    uint32_t mtp_committed_q_len_ = 0;
    uint32_t snap_committed_q_len_ = 0;
    uint32_t snap_mtp_committed_q_len_ = 0;
    uint64_t kv_vram_fixed_bytes_ = 0;
    uint64_t int4_tail_total_bytes_ = 0;
    GpuTensor d_kv_miss_list_;
    GpuTensor d_kv_cmiss_list_;
    GpuTensor d_qsa_split_scratch_;
    std::vector<GpuTensor> kv_page_slabs_;
    std::vector<GpuTensor> kv_host_page_slabs_;
    GpuTensor rb_pf_stage_pt_; // [1] KvPageTable pointing at pf_xn_ 160 MiB staging region
    mutable double qsa_attn_ms_accum_ = 0.0;
    mutable uint64_t qsa_attn_layer_calls_ = 0;

    // MoE + shared expert scratch
    GpuTensor d_router_logits_;
    GpuTensor d_sh_gate_;
    GpuTensor d_sh_up_;
    GpuTensor d_sh_out_;
    GpuTensor d_sh_scalar_logit_;
    GpuTensor d_moe_inter_;   // [8 * 512] F32
    GpuTensor d_gpu_moe_sum_; // [2048] F32
    GpuTensor d_moe_table_;   // [40] GpuMoeTable (DeviceLocal, GPU-populated)
    GpuTensor d_host_expert_bda_; // [40 * 256] HostExpertBda (DeviceLocal)
    GpuTensor d_final_hidden_;
    GpuTensor d_logits_;

    // ReBAR host/device sync & write-combined pools
    GpuTensor rb_init_R_;
    GpuTensor rb_ple_emb_;
    GpuTensor rb_moe_table_;
    GpuTensor rb_routed_sum_;
    GpuTensor rb_cache_map_;        // [40 * 256] int32_t cache slot map
    GpuTensor rb_layer_cache_meta_; // [40] LayerCacheMeta
    GpuTensor rb_slot_bda_table_;   // [40 * slots_per_layer] uint64_t VRAM slot BDA table

    // HostCached pools for fast CPU reads (GPU -> HostCached RAM)
    GpuTensor hc_router_out_; // [1] RouterReadback (72 B)
    GpuTensor hc_chosen_experts_; // [40 * 8] uint32_t chosen expert IDs per layer
    GpuTensor hc_mixed_;
    GpuTensor hc_logits_;
    GpuTensor hc_row_logits_; // [kSpecMaxRows][vocab] verify readback

    // Lazy prefill scratch & batch sync buffers (allocated once on first forward_prefill())
    bool prefill_ready_ = false;
    GpuTensor pf_slab_;
    VkDeviceAddress pf_w_f16_addr_ = 0;
    VkDeviceAddress pf_R_addr_ = 0;
    VkDeviceAddress pf_xn_addr_ = 0;
    VkDeviceAddress pf_xn_f16_addr_ = 0;
    VkDeviceAddress pf_hc_gate_raw_addr_ = 0;
    VkDeviceAddress pf_hc_down_addr_ = 0;
    VkDeviceAddress pf_hc_lo_addr_ = 0;
    VkDeviceAddress pf_hc_lo_f16_addr_ = 0;
    VkDeviceAddress pf_mixed_addr_ = 0;
    VkDeviceAddress pf_mixed_f16_addr_ = 0;
    VkDeviceAddress pf_block_out_addr_ = 0;
    VkDeviceAddress pf_work_pool_addr_ = 0;
    VkBuffer        pf_R_buf_ = VK_NULL_HANDLE;
    uint64_t        pf_R_buf_off_ = 0;

    GpuTensor rb_pf_init_R_;
    GpuTensor rb_pf_ple_emb_;
    GpuTensor rb_pf_cpu_out_;
    GpuTensor rb_pf_mb_ptrs_;
    GpuTensor rb_pf_mb_toks_;
    GpuTensor rb_pf_mb_scatter_;
    GpuTensor hc_pf_router_;
    GpuTensor hc_pf_mixed_;
    GpuTensor d_verify_moe_table_;
    GpuTensor d_verify_moe_inter_;
    GpuTensor d_verify_router_out_;
    GpuTensor hc_verify_chosen_;
    uint64_t  pf_half_compute_val_[4] = {};
    uint32_t  pf_last_rows_ = 0;

    std::vector<float> h_emb_;
    std::vector<float> h_ple_emb_;
    std::vector<float> h_mixed_;
    std::vector<float> h_routed_sum_;
    std::vector<const TensorView*> expert_gate_views_;
    std::vector<const TensorView*> expert_up_views_;
    std::vector<const TensorView*> expert_down_views_;
    std::vector<TensorView> expert_gate_host_views_;
    std::vector<TensorView> expert_up_host_views_;
    std::vector<TensorView> expert_down_host_views_;
    bool has_host_expert_views_ = false;
    TensorView token_embd_host_view_{};
    uint32_t token_embd_shard_ = UINT32_MAX;
    uint32_t ple_table_shard_ = UINT32_MAX;

    struct CmdState;
    struct CmdDeleter { void operator()(CmdState* p) const; };
    std::unique_ptr<CmdState, CmdDeleter> cmd_state_;

    struct DenseProfiler;
    mutable DenseProfiler* active_prof_ = nullptr;

    uint64_t dense_weight_bytes_ = 0;
    uint32_t dense_tensor_count_ = 0;
    uint64_t state_bytes_ = 0;
    double weight_upload_ms_ = 0.0;
    uint64_t last_scratch_compute_val_ = 0;

    int32_t prev_tokens_[2] = {-1, -1};
    uint32_t pos_ = 0;

    // ---- MTP (NextN) drafter -------------------------------------------------
    uint32_t mtp_layer_index_ = kNoMtpLayer;

    // blk.<n_trunk>.nextn.* weights
    GpuTensor mtp_eh_proj_;
    GpuTensor mtp_enorm_;
    GpuTensor mtp_hnorm_;
    GpuTensor mtp_hc_head_norm_;
    GpuTensor mtp_hc_head_down_;
    GpuTensor mtp_hc_head_up_;

    // MTP scratch (DeviceLocal unless noted)
    bool enable_mtp_ = true;
    bool profile_timestamps_ = false;
    GpuTensor d_mtp_x_;     // [N]    embedding copy
    GpuTensor d_mtp_en_;    // [N]    enorm(embedding)
    GpuTensor d_mtp_cat_;   // [2N]   eh_proj input
    GpuTensor rb_mtp_seed_; // [D]    ReBAR staging for external seeds
    GpuTensor d_draft_out_;       // [kSpecMaxRows] DraftStepResult { uint32_t token_id; float prob; }
    GpuTensor hc_draft_out_;      // [kSpecMaxRows] HostCached readback
    GpuTensor d_draft_chosen_;    // [kSpecMaxRows * 8] uint32_t chosen experts for blk.40
    GpuTensor hc_draft_chosen_;   // [kSpecMaxRows * 8] HostCached readback
    GpuTensor d_draft_vocab_ids_; // [draft_vocab_count_] uint32_t mapped row IDs for Q6_K draft LM head
    std::vector<uint32_t> draft_vocab_host_;
    uint32_t  draft_vocab_count_ = 0;
    MtpProfileStats mtp_prof_;

    // Host-mapped BF16 token_embd slab for single-CB on-device draft embedding lookup (0 MiB VRAM)
    void*           host_embd_ptr_  = nullptr;
    VkBuffer        host_embd_buf_  = VK_NULL_HANDLE;
    VkDeviceMemory  host_embd_mem_  = VK_NULL_HANDLE;
    VkDeviceAddress host_embd_addr_ = 0;

    void record_mtp_step_body(VkCommandBuffer cmd, uint32_t step_idx,
                              VkDeviceAddress tok_id_ptr, uint32_t fixed_tok_id,
                              VkDeviceAddress seed_addr, bool compute_logits,
                              bool use_draft_vocab, bool gpu_moe,
                              uint32_t chosen_slot,
                              TimestampQueryPool* tpool = nullptr,
                              uint32_t* q_cur_io = nullptr,
                              uint32_t* out_q_trunk0 = nullptr,
                              uint32_t* out_q_moe0 = nullptr,
                              uint32_t* out_q_moe1 = nullptr,
                              uint32_t* out_q_lm0 = nullptr,
                              uint32_t* out_q_end = nullptr);

    // Rollback snapshot
    struct SnapRegion {
        GpuTensor* src = nullptr;
        uint64_t offset = 0;
        uint64_t bytes = 0;
        bool is_mtp = false;
    };
    std::vector<SnapRegion> snap_regions_;
    GpuTensor d_snap_;
    GpuTensor hc_host_snap_;
    uint64_t snap_total_bytes_ = 0;
    uint64_t kv_page_bytes_ = 0;
    uint64_t kv_reserve_bytes_ = 0;
    GpuTensor d_verify_row_snap_; // [3 * verify_snap_stride_] per-row verify snapshots
    uint64_t verify_snap_stride_ = 0;
    uint64_t ple_hist_snap_off_ = 0;
    uint32_t verify_last_B_ = 0;
    int32_t verify_prev_tokens_[3][2] = {{-1, -1}, {-1, -1}, {-1, -1}};
    uint32_t snap_pos_ = 0;
    int32_t snap_prev_tokens_[2] = {-1, -1};
    uint32_t mtp_pos_ = 0;
    uint32_t snap_mtp_pos_ = 0;
};

} // namespace qwen4
