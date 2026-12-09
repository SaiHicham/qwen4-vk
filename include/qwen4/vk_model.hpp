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

struct VkForwardTimings {
    double host_embed_ple_ms = 0.0;
    double gpu_dense_ms = 0.0;
    double gpu_moe_ms = 0.0;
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
};

struct alignas(8) KvPageTable {
    uint64_t k_q[8] = {};
    uint64_t v_q[8] = {};
    uint64_t k_s[8] = {};
    uint64_t v_s[8] = {};
    uint64_t idx_p[8] = {};
};
static_assert(sizeof(KvPageTable) == 320, "KvPageTable size must match GLSL KvPageTableRef");

class VkQwen4Model {
public:
    static constexpr uint32_t kKvPageTokens = 4096u;
    static constexpr uint32_t kKvMaxPages = 8u;
    static constexpr uint32_t kKvQ8Group = 8u;
    static constexpr uint32_t kMaxSparseBlocks = 512u;
    static constexpr uint32_t kPrefillChunk = 256u;
    static constexpr uint32_t kMaxPrefillMicroBatches = 48u;

    static VkQwen4Model load(
        VkContext& ctx,
        const GgufArchive& archive,
        const std::string& shader_dir,
        uint32_t max_seq_len = 32768,
        uint64_t requested_cache_mib = 0);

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
        std::vector<std::vector<float>>* row_logits = nullptr);

    // Speculative verify helper: same as forward_prefill, but with row_logits != nullptr
    // every row's LM-head logits are returned (requires token_ids.size() <= kSpecMaxRows).
    void forward_prefill_rows(
        const std::vector<int32_t>& token_ids,
        std::vector<std::vector<float>>* row_logits,
        std::vector<float>* logits_out,
        VkPrefillTimings* timings_out = nullptr);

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
    void forward_mtp_token(int32_t token_id, VkDeviceAddress seed_addr, bool compute_logits,
                           std::vector<float>* logits_out, VkForwardTimings* timings_out = nullptr);
    uint32_t mtp_pos() const { return mtp_pos_; }
    void set_mtp_pos(uint32_t p) { mtp_pos_ = p; }

    // Rollback snapshots (GDN S/conv, PLE history, QSA indexer tails) + host scalars.
    void snapshot_state();
    void restore_state();

    // GEMV multi-row self-test: compares batch_m = 1..4 against separate single-row calls
    // on real weights of every dense type present in the model. Returns true if all match.
    bool verify_multrow_gemv(bool trace = false);

    // Synthetic 8192-token sparse QSA parity & multi-step execution self-test (Gate 4b)
    bool verify_synthetic_8k_qsa(bool trace = false);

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
    };

    struct Pipelines {
        ComputePipeline f32_gemv;
        ComputePipeline bf16_gemv;
        ComputePipeline q8_0_gemv;
        ComputePipeline q4_k_gemv;
        ComputePipeline q5_k_gemv;
        ComputePipeline q6_k_gemv;
        ComputePipeline iq4_xs_gemv;

        ComputePipeline iq1_m_moe;
        ComputePipeline iq2_xxs_moe;
        ComputePipeline iq2_xs_moe;
        ComputePipeline iq2_s_moe;
        ComputePipeline iq3_xxs_moe;
        ComputePipeline iq3_s_moe;

        ComputePipeline rms_norm;
        ComputePipeline hc_mix_gate;
        ComputePipeline hc_write;
        ComputePipeline ple_layer1;
        ComputePipeline silu_mul;
        ComputePipeline softmax_topk8;
        ComputePipeline gdn_step;
        ComputePipeline qsa_decode;
        ComputePipeline qsa_index;

        ComputePipeline f32_to_f16;
        ComputePipeline dequant_dense_f16;
        ComputePipeline dequant_iq_f16;
        ComputePipeline coop_gemm;
        ComputePipeline moe_batch_ops;
        ComputePipeline gdn_prefill;
        ComputePipeline qsa_prefill;

        void destroy(const VkContext& ctx);
    };

    VkQwen4Model(
        VkContext& ctx,
        const GgufArchive& archive,
        const std::string& shader_dir,
        uint32_t max_seq_len,
        uint64_t requested_cache_mib);

    const ComputePipeline& gemv_pipeline_for(GgmlType type) const;
    const ComputePipeline& moe_pipeline_for(GgmlType type) const;

    void cmd_gemv(VkCommandBuffer cmd, const GpuTensor& w, uint32_t K, uint32_t N,
                  VkDeviceAddress x_addr, VkDeviceAddress y_addr) const;
    void cmd_gemv_multi(VkCommandBuffer cmd, const GpuTensor& w, uint32_t K, uint32_t N,
                        VkDeviceAddress x_addr, VkDeviceAddress y_addr,
                        uint32_t batch_m, uint32_t in_stride, uint32_t out_stride) const;
    void cmd_rms_norm(VkCommandBuffer cmd, VkDeviceAddress x_addr, VkDeviceAddress w_addr,
                      VkDeviceAddress y_addr, uint32_t cols, uint32_t groups,
                      bool shared_weight) const;
    void cmd_hc_read(VkCommandBuffer cmd, VkDeviceAddress r_addr,
                     const GpuTensor& w_norm, const GpuTensor& w_down, const GpuTensor& w_up,
                     bool has_inject, VkDeviceAddress mixed_out) const;
    void cmd_hc_write(VkCommandBuffer cmd, VkDeviceAddress r_addr,
                      VkDeviceAddress block_out, VkDeviceAddress inject_addr) const;
    void cmd_split_moe_merge(VkCommandBuffer cmd, bool has_gpu, bool has_cpu) const;

    void ensure_prefill_buffers();
    void cmd_f32_to_f16(VkCommandBuffer cmd, VkDeviceAddress src_f32, VkDeviceAddress dst_f16, uint32_t count) const;
    void cmd_coop_proj(VkCommandBuffer cmd, const GpuTensor& w, VkDeviceAddress a_f16,
                       uint32_t M, uint32_t K, uint32_t N, VkDeviceAddress c_f32) const;
    void record_qsa_block(VkCommandBuffer cmd, const VkLayerWeights& lw, const VkLayerState& st, int64_t pos);
    void prepare_mtp_scratch();
    void rebuild_snap_regions();
    void cmd_hc_read_batch(VkCommandBuffer cmd, uint32_t B, VkDeviceAddress r_addr,
                           const GpuTensor& w_norm, const GpuTensor& w_down, const GpuTensor& w_up,
                           bool has_inject, VkDeviceAddress mixed_out_f32, VkDeviceAddress mixed_out_f16) const;
    void cmd_hc_write_batch(VkCommandBuffer cmd, uint32_t B, VkDeviceAddress r_addr,
                            VkDeviceAddress block_out, VkDeviceAddress inject_addr, uint32_t inject_stride) const;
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
    std::vector<GpuTensor> kv_page_slabs_;

    // MoE + shared expert scratch
    GpuTensor d_router_logits_;
    GpuTensor d_sh_gate_;
    GpuTensor d_sh_up_;
    GpuTensor d_sh_out_;
    GpuTensor d_sh_scalar_logit_;
    GpuTensor d_moe_inter_;   // [8 * 512] F32
    GpuTensor d_gpu_moe_sum_; // [2048] F32
    GpuTensor d_moe_table_;   // [1] GpuMoeTable (DeviceLocal, GPU-populated)
    GpuTensor d_final_hidden_;
    GpuTensor d_logits_;

    // ReBAR host/device sync & write-combined pools
    GpuTensor rb_init_R_;
    GpuTensor rb_ple_emb_;
    GpuTensor rb_moe_table_;
    GpuTensor rb_routed_sum_;
    GpuTensor rb_cache_map_;        // [40 * 256] int32_t cache slot map
    GpuTensor rb_layer_cache_meta_; // [40] LayerCacheMeta

    // HostCached pools for fast CPU reads (GPU -> HostCached RAM)
    GpuTensor hc_router_out_; // [1] RouterReadback (72 B)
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
    uint64_t  pf_half_compute_val_[2] = {};
    uint32_t  pf_last_rows_ = 0;

    std::vector<float> h_emb_;
    std::vector<float> h_ple_emb_;
    std::vector<float> h_mixed_;
    std::vector<float> h_routed_sum_;

    struct CmdState;
    struct CmdDeleter { void operator()(CmdState* p) const; };
    std::unique_ptr<CmdState, CmdDeleter> cmd_state_;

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
    GpuTensor d_mtp_x_;     // [N]    embedding copy
    GpuTensor d_mtp_en_;    // [N]    enorm(embedding)
    GpuTensor d_mtp_cat_;   // [2N]   eh_proj input
    GpuTensor rb_mtp_seed_; // [D]    ReBAR staging for external seeds

    // Rollback snapshot
    struct SnapRegion {
        GpuTensor* src = nullptr;
        uint64_t offset = 0;
        uint64_t bytes = 0;
    };
    std::vector<SnapRegion> snap_regions_;
    GpuTensor d_snap_;
    uint32_t snap_pos_ = 0;
    int32_t snap_prev_tokens_[2] = {-1, -1};
    uint32_t mtp_pos_ = 0;
    uint32_t snap_mtp_pos_ = 0;
};

} // namespace qwen4
