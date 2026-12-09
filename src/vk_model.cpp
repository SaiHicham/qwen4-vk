#include "qwen4/vk_model.hpp"
#include "qwen4/quant.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace qwen4 {
namespace {

struct GemvPC {
    uint64_t a_ptr = 0;
    uint64_t x_ptr = 0;
    uint64_t y_ptr = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t flags = 0;
    uint32_t batch_m = 1;
    uint32_t in_stride = 0;
    uint32_t out_stride = 0;
};
static_assert(sizeof(GemvPC) == 48);

struct IqMoePC {
    uint64_t a_ptr = 0;
    uint64_t x_ptr = 0;
    uint64_t y_ptr = 0;
    uint64_t grid_ptr = 0;
    uint64_t signs_ptr = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t mode = 0;
    uint32_t n_experts = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(IqMoePC) == 64);

struct RmsNormPC {
    uint64_t x_ptr = 0;
    uint64_t w_ptr = 0;
    uint64_t y_ptr = 0;
    uint32_t cols = 0;
    uint32_t groups = 0;
    float eps = 1e-6f;
    uint32_t shared_weight = 0;
};
static_assert(sizeof(RmsNormPC) == 40);

struct HcMixGatePC {
    uint64_t a_ptr = 0;
    uint64_t b_ptr = 0;
    uint64_t out_ptr = 0;
    uint32_t N = 0;
    uint32_t HC = 0;
    uint32_t mode = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(HcMixGatePC) == 40);

struct HcWritePC {
    uint64_t r_ptr = 0;
    uint64_t block_out_ptr = 0;
    uint64_t inject_ptr = 0;
    uint32_t N = 0;
    uint32_t HC = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(HcWritePC) == 40);

struct PleLayer1PC {
    uint64_t p0 = 0;
    uint64_t p1 = 0;
    uint64_t p2 = 0;
    uint64_t p3 = 0;
    uint64_t p4 = 0;
    uint32_t N = 0;
    uint32_t HC = 0;
    uint32_t mode = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(PleLayer1PC) == 56);

struct SiluMulPC {
    uint64_t a_ptr = 0;
    uint64_t b_ptr = 0;
    uint64_t c_ptr = 0;
    uint64_t d_ptr = 0;
    uint64_t out_ptr = 0;
    uint32_t N = 0;
    uint32_t mode = 0;
};
static_assert(sizeof(SiluMulPC) == 48);

struct SoftmaxTopK8PC {
    uint64_t logits_ptr = 0;
    uint64_t router_out_ptr = 0;
    uint64_t cache_map_ptr = 0;
    uint64_t layer_meta_ptr = 0;
    uint64_t moe_table_ptr = 0;
    uint64_t mixed_dev_ptr = 0;
    uint64_t mixed_hc_ptr = 0;
    uint32_t n_expert = 0;
    uint32_t k_used = 0;
    uint32_t hidden_n = 0;
    uint32_t flags = 0;
};
static_assert(sizeof(SoftmaxTopK8PC) == 72);

struct GdnStepPC {
    uint64_t qkv_z_ptr = 0;
    uint64_t conv_w_ptr = 0;
    uint64_t conv_state_ptr = 0;
    uint64_t h_ptr = 0;
    uint64_t beta_alpha_ptr = 0;
    uint64_t ssm_dt_bias_ptr = 0;
    uint64_t ssm_a_ptr = 0;
    uint64_t ssm_norm_ptr = 0;
    uint64_t S_ptr = 0;
    uint64_t y_out_ptr = 0;
    uint32_t mode = 0;
    float eps = 1e-6f;
};
static_assert(sizeof(GdnStepPC) == 88);

struct QsaDecodePC {
    uint64_t q_full_ptr = 0;
    uint64_t k_cur_ptr = 0;
    uint64_t v_cur_ptr = 0;
    uint64_t q_norm_ptr = 0;
    uint64_t k_norm_ptr = 0;
    uint64_t q_cur_ptr = 0;
    uint64_t page_table_ptr = 0;
    uint64_t rope_inv_freq_ptr = 0;
    uint64_t sel_blocks_ptr = 0;
    uint64_t attn_out_ptr = 0;
    uint32_t pos = 0;
    uint32_t mode = 0;
    float eps = 1e-6f;
    uint32_t use_sparse = 0;
};
static_assert(sizeof(QsaDecodePC) == 96);

struct QsaIndexPC {
    uint64_t q_raw_ptr = 0;
    uint64_t k_raw_ptr = 0;
    uint64_t q_norm_ptr = 0;
    uint64_t k_norm_ptr = 0;
    uint64_t q_cur_ptr = 0;
    uint64_t tail_ptr = 0;
    uint64_t dead_ptr = 0;
    uint64_t page_table_ptr = 0;
    uint64_t rope_inv_freq_ptr = 0;
    uint64_t scores_ptr = 0;
    uint64_t sel_blocks_ptr = 0;
    uint32_t pos = 0;
    uint32_t n_tok = 1;
    uint32_t max_blocks = 0;
    uint32_t mode = 0;
    float eps = 1e-6f;
    uint32_t pad = 0;
};
static_assert(sizeof(QsaIndexPC) == 112);

struct F32ToF16PC {
    uint64_t src_ptr = 0;
    uint64_t dst_ptr = 0;
    uint32_t count = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(F32ToF16PC) == 24);

struct DequantDensePC {
    uint64_t src_ptr = 0;
    uint64_t dst_f16_ptr = 0;
    uint32_t K = 0;
    uint32_t N_tile = 0;
    uint32_t row_start = 0;
    uint32_t qtype = 0;
};
static_assert(sizeof(DequantDensePC) == 32);

struct DequantIqPC {
    uint64_t src_ptrs_ptr = 0;
    uint64_t dst_f16_ptr = 0;
    uint64_t grid_ptr = 0;
    uint64_t signs_ptr = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t qtype = 0;
    uint32_t n_experts = 0;
};
static_assert(sizeof(DequantIqPC) == 48);

struct CoopGemmPC {
    uint64_t a_ptr = 0;
    uint64_t b_ptr = 0;
    uint64_t c_ptr = 0;
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t lda = 0;
    uint32_t ldb = 0;
    uint32_t ldc = 0;
    uint32_t flags = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(CoopGemmPC) == 56);

struct MoeBatchOpsPC {
    uint64_t a_ptr = 0;
    uint64_t b_ptr = 0;
    uint64_t out_ptr = 0;
    uint32_t N = 0;
    uint32_t count = 0;
    uint32_t mode = 0;
    uint32_t flags = 0;
};
static_assert(sizeof(MoeBatchOpsPC) == 40);

struct alignas(4) TokScatterEntry {
    uint32_t count = 0;
    uint32_t pair_idx[8] = {};
    float weights[8] = {};
    uint32_t _pad = 0;
};
static_assert(sizeof(TokScatterEntry) == 72);

struct GdnPrefillPC {
    uint64_t qkv_z_ptr = 0;
    uint64_t conv_w_ptr = 0;
    uint64_t conv_state_ptr = 0;
    uint64_t h_ptr = 0;
    uint64_t beta_alpha_ptr = 0;
    uint64_t ssm_dt_bias_ptr = 0;
    uint64_t ssm_a_ptr = 0;
    uint64_t ssm_norm_ptr = 0;
    uint64_t S_ptr = 0;
    uint64_t y_raw_ptr = 0;
    uint64_t y_out_ptr = 0;
    uint32_t B = 0;
    uint32_t mode = 0;
    float eps = 1e-6f;
    uint32_t pad = 0;
};
static_assert(sizeof(GdnPrefillPC) == 104);

struct QsaPrefillPC {
    uint64_t q_full_ptr = 0;
    uint64_t k_cur_ptr = 0;
    uint64_t v_cur_ptr = 0;
    uint64_t q_norm_ptr = 0;
    uint64_t k_norm_ptr = 0;
    uint64_t q_cur_ptr = 0;
    uint64_t page_table_ptr = 0;
    uint64_t rope_inv_freq_ptr = 0;
    uint64_t sel_blocks_ptr = 0;
    uint64_t attn_out_ptr = 0;
    uint32_t pos = 0;
    uint32_t n_tok = 0;
    uint32_t mode = 0;
    float eps = 1e-6f;
    uint32_t use_sparse = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(QsaPrefillPC) == 104);

uint64_t align_up_256_u64(uint64_t v) {
    return (v + 255ull) & ~255ull;
}

constexpr uint64_t kPfKiB = 1024ull;
constexpr uint64_t kPfMiB = 1024ull * 1024ull;
constexpr uint64_t kPfWorkPoolBytes = 30ull * kPfMiB + 512ull * kPfKiB;
constexpr uint64_t kPfShGateOff     = 0ull;
constexpr uint64_t kPfShUpOff       = 512ull * kPfKiB;
constexpr uint64_t kPfShGateF16Off  = 1024ull * kPfKiB;
constexpr uint64_t kPfShOutOff      = 1280ull * kPfKiB;
constexpr uint64_t kPfShScalarOff   = 3328ull * kPfKiB;
constexpr uint64_t kPfRouterOff     = 3328ull * kPfKiB + 1024ull;
constexpr uint64_t kPfGpuMoeSumOff  = 4ull * kPfMiB;
constexpr uint64_t kPfMoeDownOff    = 6ull * kPfMiB;

struct AsyncCpuRunner {
    struct Job {
        CpuMoePool* pool = nullptr;
        const TensorView* w_gate = nullptr;
        const TensorView* w_up = nullptr;
        const TensorView* w_down = nullptr;
        const uint32_t* exp_ids = nullptr;
        const uint32_t* tok_ids = nullptr;
        const float* weights = nullptr;
        uint32_t n_pairs = 0;
        const float* mixed_hc = nullptr;
        float* h_out = nullptr;
        void* rb_out = nullptr;
        uint32_t B = 0;
        uint32_t N = 0;
    };

    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    bool stop = false;
    bool busy = false;
    double last_ms = 0.0;
    std::exception_ptr ep = nullptr;
    Job job{};
    std::thread worker;

    AsyncCpuRunner() {
        worker = std::thread([this]() {
            using clk = std::chrono::steady_clock;
            std::unique_lock<std::mutex> lk(mu);
            while (true) {
                cv_start.wait(lk, [this]() { return busy || stop; });
                if (stop) break;
                const Job cur = job;
                lk.unlock();

                double elapsed = 0.0;
                std::exception_ptr err = nullptr;
                try {
                    const auto t0 = clk::now();
                    cur.pool->run_expert_batch(
                        *cur.w_gate, *cur.w_up, *cur.w_down,
                        cur.exp_ids, cur.tok_ids, cur.weights,
                        cur.n_pairs, cur.mixed_hc, cur.h_out, cur.B);
                    std::memcpy(cur.rb_out, cur.h_out,
                                static_cast<size_t>(cur.B) * cur.N * sizeof(float));
                    const auto t1 = clk::now();
                    elapsed = std::chrono::duration<double, std::milli>(t1 - t0).count();
                } catch (...) {
                    err = std::current_exception();
                }

                lk.lock();
                last_ms = elapsed;
                ep = err;
                busy = false;
                cv_done.notify_one();
            }
        });
    }

    ~AsyncCpuRunner() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_start.notify_one();
        if (worker.joinable()) worker.join();
    }

    void launch(const Job& j) {
        {
            std::lock_guard<std::mutex> lk(mu);
            job = j;
            ep = nullptr;
            busy = true;
        }
        cv_start.notify_one();
    }

    double wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [this]() { return !busy; });
        if (ep) {
            std::exception_ptr e = ep;
            ep = nullptr;
            std::rethrow_exception(e);
        }
        return last_ms;
    }
};

void compute_ngram_rows_vk(int32_t token_id, const int32_t prev[2], const Qwen4Config& cfg, uint32_t* rows_out) {
    const int32_t N = static_cast<int32_t>(cfg.ple_ngram_size);
    const int32_t n_prev = N - 1;
    int64_t ctx[3] = {token_id, 0, 0};
    bool cut = false;
    for (int32_t s = 1; s < N; ++s) {
        const int32_t t = cut ? -1 : prev[n_prev - s];
        cut = cut || t < 0 || t == cfg.ple_eos_token_id;
        ctx[s] = cut ? cfg.ple_eos_token_id : t;
    }

    for (uint32_t n = 2; n <= cfg.ple_ngram_size; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.ple_multipliers[0];
        for (uint32_t j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.ple_multipliers[j];
        }
        const uint32_t base = (n - 2) * cfg.ple_heads_per_ngram;
        for (uint32_t g = 0; g < cfg.ple_heads_per_ngram; ++g) {
            const uint32_t h = base + g;
            rows_out[h] = static_cast<uint32_t>(mixed % cfg.ple_head_vocab_sizes[h] + cfg.ple_head_offsets[h]);
        }
    }
}

uint32_t div_ceil(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

} // namespace

struct VkQwen4Model::CmdState {
    VkCommandBuffer cmd_a = VK_NULL_HANDLE;
    VkCommandBuffer cmd_b = VK_NULL_HANDLE;
    TimestampQueryPool tpool;
};

void VkQwen4Model::CmdDeleter::operator()(CmdState* p) const {
    delete p;
}

void VkQwen4Model::Pipelines::destroy(const VkContext& ctx) {
    ctx.destroy_pipeline(f32_gemv);
    ctx.destroy_pipeline(bf16_gemv);
    ctx.destroy_pipeline(q8_0_gemv);
    ctx.destroy_pipeline(q4_k_gemv);
    ctx.destroy_pipeline(q5_k_gemv);
    ctx.destroy_pipeline(q6_k_gemv);
    ctx.destroy_pipeline(iq4_xs_gemv);

    ctx.destroy_pipeline(iq1_m_moe);
    ctx.destroy_pipeline(iq2_xxs_moe);
    ctx.destroy_pipeline(iq2_xs_moe);
    ctx.destroy_pipeline(iq2_s_moe);
    ctx.destroy_pipeline(iq3_xxs_moe);
    ctx.destroy_pipeline(iq3_s_moe);

    ctx.destroy_pipeline(rms_norm);
    ctx.destroy_pipeline(hc_mix_gate);
    ctx.destroy_pipeline(hc_write);
    ctx.destroy_pipeline(ple_layer1);
    ctx.destroy_pipeline(silu_mul);
    ctx.destroy_pipeline(softmax_topk8);
    ctx.destroy_pipeline(gdn_step);
    ctx.destroy_pipeline(qsa_decode);
    ctx.destroy_pipeline(qsa_index);

    ctx.destroy_pipeline(f32_to_f16);
    ctx.destroy_pipeline(dequant_dense_f16);
    ctx.destroy_pipeline(dequant_iq_f16);
    ctx.destroy_pipeline(coop_gemm);
    ctx.destroy_pipeline(moe_batch_ops);
    ctx.destroy_pipeline(gdn_prefill);
    ctx.destroy_pipeline(qsa_prefill);
}

VkQwen4Model VkQwen4Model::load(
    VkContext& ctx,
    const GgufArchive& archive,
    const std::string& shader_dir,
    uint32_t max_seq_len,
    uint64_t requested_cache_mib) {
    return VkQwen4Model(ctx, archive, shader_dir, max_seq_len, requested_cache_mib);
}

VkQwen4Model::VkQwen4Model(
    VkContext& ctx,
    const GgufArchive& archive,
    const std::string& shader_dir,
    uint32_t max_seq_len,
    uint64_t requested_cache_mib)
    : ctx_(&ctx),
      cfg_(Qwen4Config::from_gguf(archive)),
      max_seq_len_(std::min<uint32_t>(std::max<uint32_t>(1u, max_seq_len), kKvMaxPages * kKvPageTokens)),
      max_kv_pages_(std::min<uint32_t>(kKvMaxPages, div_ceil(max_seq_len_, kKvPageTokens))) {
    try {
        VkAllocatorConfig acfg;
        acfg.device_slab_bytes = 256ull * 1024ull * 1024ull;
        acfg.rebar_slab_bytes = 4ull * 1024ull * 1024ull;
        acfg.staging_ring_bytes = VkAllocator::kDefaultStagingRingBytes;
        alloc_ = std::make_unique<VkAllocator>(*ctx_, acfg);

        auto spv = [&](const char* stem) -> std::string {
            return (std::filesystem::path(shader_dir) / (std::string(stem) + ".spv")).string();
        };

        pipes_.f32_gemv     = ctx_->create_compute_pipeline(spv("f32_gemv"),     sizeof(GemvPC));
        pipes_.bf16_gemv    = ctx_->create_compute_pipeline(spv("bf16_gemv"),    sizeof(GemvPC));
        pipes_.q8_0_gemv    = ctx_->create_compute_pipeline(spv("q8_0_gemv"),    sizeof(GemvPC));
        pipes_.q4_k_gemv    = ctx_->create_compute_pipeline(spv("q4_k_gemv"),    sizeof(GemvPC));
        pipes_.q5_k_gemv    = ctx_->create_compute_pipeline(spv("q5_k_gemv"),    sizeof(GemvPC));
        pipes_.q6_k_gemv    = ctx_->create_compute_pipeline(spv("q6_k_gemv"),    sizeof(GemvPC));
        pipes_.iq4_xs_gemv  = ctx_->create_compute_pipeline(spv("iq4_xs_gemv"),  sizeof(GemvPC));

        pipes_.iq1_m_moe    = ctx_->create_compute_pipeline(spv("iq1_m_moe"),    sizeof(IqMoePC));
        pipes_.iq2_xxs_moe  = ctx_->create_compute_pipeline(spv("iq2_xxs_moe"),  sizeof(IqMoePC));
        pipes_.iq2_xs_moe   = ctx_->create_compute_pipeline(spv("iq2_xs_moe"),   sizeof(IqMoePC));
        pipes_.iq2_s_moe    = ctx_->create_compute_pipeline(spv("iq2_s_moe"),    sizeof(IqMoePC));
        pipes_.iq3_xxs_moe  = ctx_->create_compute_pipeline(spv("iq3_xxs_moe"),  sizeof(IqMoePC));
        pipes_.iq3_s_moe    = ctx_->create_compute_pipeline(spv("iq3_s_moe"),    sizeof(IqMoePC));

        pipes_.rms_norm      = ctx_->create_compute_pipeline(spv("rms_norm"),      sizeof(RmsNormPC));
        pipes_.hc_mix_gate   = ctx_->create_compute_pipeline(spv("hc_mix_gate"),   sizeof(HcMixGatePC));
        pipes_.hc_write      = ctx_->create_compute_pipeline(spv("hc_write"),      sizeof(HcWritePC));
        pipes_.ple_layer1    = ctx_->create_compute_pipeline(spv("ple_layer1"),    sizeof(PleLayer1PC));
        pipes_.silu_mul      = ctx_->create_compute_pipeline(spv("silu_mul"),      sizeof(SiluMulPC));
        pipes_.softmax_topk8 = ctx_->create_compute_pipeline(spv("softmax_topk8"), sizeof(SoftmaxTopK8PC));
        pipes_.gdn_step      = ctx_->create_compute_pipeline(spv("gdn_step"),      sizeof(GdnStepPC));
        pipes_.qsa_decode    = ctx_->create_compute_pipeline(spv("qsa_decode"),    sizeof(QsaDecodePC));
        pipes_.qsa_index     = ctx_->create_compute_pipeline(spv("qsa_index"),     sizeof(QsaIndexPC));

        pipes_.f32_to_f16        = ctx_->create_compute_pipeline(spv("f32_to_f16"),        sizeof(F32ToF16PC));
        pipes_.dequant_dense_f16 = ctx_->create_compute_pipeline(spv("dequant_dense_f16"), sizeof(DequantDensePC));
        pipes_.dequant_iq_f16    = ctx_->create_compute_pipeline(spv("dequant_iq_f16"),    sizeof(DequantIqPC));
        pipes_.moe_batch_ops     = ctx_->create_compute_pipeline(spv("moe_batch_ops"),     sizeof(MoeBatchOpsPC));
        pipes_.gdn_prefill       = ctx_->create_compute_pipeline(spv("gdn_prefill"),       sizeof(GdnPrefillPC));
        pipes_.qsa_prefill       = ctx_->create_compute_pipeline(spv("qsa_prefill"),       sizeof(QsaPrefillPC));
        if (ctx_->has_cooperative_matrix()) {
            pipes_.coop_gemm     = ctx_->create_compute_pipeline(spv("coop_gemm"),         sizeof(CoopGemmPC));
        }

        token_embd_ = &archive.require_tensor("token_embd.weight");
        ple_table_  = &archive.require_tensor("per_layer_token_embd.weight");

        const auto t_up0 = std::chrono::steady_clock::now();

        iq_luts_ = upload_iq_luts(*alloc_);

        auto upload_req = [&](const std::string& name) -> GpuTensor {
            const TensorView& tv = archive.require_tensor(name);
            dense_weight_bytes_ += tv.nbytes;
            ++dense_tensor_count_;
            return alloc_->upload_tensor(tv, MemoryPoolKind::DeviceLocal);
        };
        auto require_type = [&](const GpuTensor& t, GgmlType expected, const char* what) {
            if (t.type != expected) {
                throw std::runtime_error(std::string("Unexpected weight type for ") + what +
                                         ": got " + ggml_type_name(t.type) + ", expected " +
                                         ggml_type_name(expected));
            }
        };

        output_hc_norm_ = upload_req("output_hc_norm.weight");
        require_type(output_hc_norm_, GgmlType::F32, "output_hc_norm.weight");
        output_hc_down_ = upload_req("output_hc_down.weight");
        output_hc_up_   = upload_req("output_hc_up.weight");
        output_         = upload_req("output.weight");

        layers_.resize(cfg_.n_trunk_layers + cfg_.n_mtp_layers);
        states_.resize(cfg_.n_trunk_layers + cfg_.n_mtp_layers);
        if (cfg_.n_mtp_layers > 0) mtp_layer_index_ = cfg_.n_trunk_layers;

        const uint64_t gdn_S_bytes = static_cast<uint64_t>(cfg_.ssm_v_heads) *
                                     cfg_.ssm_state_size * cfg_.ssm_state_size * sizeof(float);
        const uint64_t gdn_conv_bytes = static_cast<uint64_t>(cfg_.ssm_conv_channels) *
                                        (cfg_.ssm_conv_k - 1) * sizeof(float);

        std::vector<const TensorView*> gate_views;
        std::vector<const TensorView*> up_views;
        std::vector<const TensorView*> down_views;
        gate_views.reserve(cfg_.n_trunk_layers);
        up_views.reserve(cfg_.n_trunk_layers);
        down_views.reserve(cfg_.n_trunk_layers);

        for (uint32_t l = 0; l < cfg_.n_trunk_layers + cfg_.n_mtp_layers; ++l) {
            VkLayerWeights& lw = layers_[l];
            VkLayerState& st = states_[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            const bool is_mtp = (l >= cfg_.n_trunk_layers);

            lw.is_recurrent = is_mtp ? false : cfg_.recurrent_layers[l];
            lw.has_ple = !is_mtp &&
                         std::find(cfg_.ple_layers.begin(), cfg_.ple_layers.end(), l) != cfg_.ple_layers.end();

            lw.hc_attn_norm        = upload_req(p + "hc_attn_norm.weight");
            require_type(lw.hc_attn_norm, GgmlType::F32, "hc_attn_norm");
            lw.hc_attn_down_inject = upload_req(p + "hc_attn_down_inject.weight");
            lw.hc_attn_up          = upload_req(p + "hc_attn_up.weight");
            lw.hc_ffn_norm         = upload_req(p + "hc_ffn_norm.weight");
            require_type(lw.hc_ffn_norm, GgmlType::F32, "hc_ffn_norm");
            lw.hc_ffn_down_inject  = upload_req(p + "hc_ffn_down_inject.weight");
            lw.hc_ffn_up           = upload_req(p + "hc_ffn_up.weight");

            if (lw.has_ple) {
                lw.ple_key        = upload_req(p + "ple_key.weight");
                lw.ple_value      = upload_req(p + "ple_value.weight");
                lw.ple_norm_key   = upload_req(p + "ple_norm_key.weight");
                require_type(lw.ple_norm_key, GgmlType::F32, "ple_norm_key");
                lw.ple_norm_query = upload_req(p + "ple_norm_query.weight");
                require_type(lw.ple_norm_query, GgmlType::F32, "ple_norm_query");
                lw.ple_norm_conv  = upload_req(p + "ple_norm_conv.weight");
                require_type(lw.ple_norm_conv, GgmlType::F32, "ple_norm_conv");
                lw.ple_conv1d     = upload_req(p + "ple_conv1d.weight");
                require_type(lw.ple_conv1d, GgmlType::BF16, "ple_conv1d");
            }

            if (lw.is_recurrent) {
                lw.attn_qkv_gate  = upload_req(p + "attn_qkv_gate.weight");
                lw.ssm_beta_alpha = upload_req(p + "ssm_beta_alpha.weight");
                lw.ssm_conv1d     = upload_req(p + "ssm_conv1d.weight");
                require_type(lw.ssm_conv1d, GgmlType::F32, "ssm_conv1d");
                lw.ssm_a          = upload_req(p + "ssm_a");
                require_type(lw.ssm_a, GgmlType::F32, "ssm_a");
                lw.ssm_dt_bias    = upload_req(p + "ssm_dt.bias");
                require_type(lw.ssm_dt_bias, GgmlType::F32, "ssm_dt.bias");
                lw.ssm_norm       = upload_req(p + "ssm_norm.weight");
                require_type(lw.ssm_norm, GgmlType::F32, "ssm_norm");
                lw.ssm_out        = upload_req(p + "ssm_out.weight");

                const uint32_t s_ne[4] = {cfg_.ssm_state_size, cfg_.ssm_state_size, cfg_.ssm_v_heads, 1};
                const uint32_t c_ne[4] = {cfg_.ssm_conv_k - 1, cfg_.ssm_conv_channels, 1, 1};
                st.gdn_S = alloc_->alloc(MemoryPoolKind::DeviceLocal, gdn_S_bytes, GgmlType::F32, s_ne);
                st.gdn_conv = alloc_->alloc(MemoryPoolKind::DeviceLocal, gdn_conv_bytes, GgmlType::F32, c_ne);
                state_bytes_ += gdn_S_bytes + gdn_conv_bytes;
            } else {
                lw.attn_q         = upload_req(p + "attn_q.weight");
                lw.attn_k         = upload_req(p + "attn_k.weight");
                lw.attn_v         = upload_req(p + "attn_v.weight");
                lw.attn_output    = upload_req(p + "attn_output.weight");
                lw.attn_q_norm    = upload_req(p + "attn_q_norm.weight");
                require_type(lw.attn_q_norm, GgmlType::F32, "attn_q_norm");
                lw.attn_k_norm    = upload_req(p + "attn_k_norm.weight");
                require_type(lw.attn_k_norm, GgmlType::F32, "attn_k_norm");
                lw.indexer_q_proj = upload_req(p + "indexer.q_proj.weight");
                lw.indexer_k_proj = upload_req(p + "indexer.k_proj.weight");
                lw.indexer_q_norm = upload_req(p + "indexer.q_norm.weight");
                require_type(lw.indexer_q_norm, GgmlType::F32, "indexer.q_norm");
                lw.indexer_k_norm = upload_req(p + "indexer.k_norm.weight");
                require_type(lw.indexer_k_norm, GgmlType::F32, "indexer.k_norm");

                st.rb_kv_page_table = alloc_->alloc(MemoryPoolKind::ReBar, sizeof(KvPageTable), GgmlType::I8);
                std::memset(st.rb_kv_page_table.mapped, 0, sizeof(KvPageTable));
                const uint64_t tail_bytes = static_cast<uint64_t>(cfg_.idx_block - 1u) * cfg_.idx_dim * sizeof(float);
                const uint64_t dead_bytes = static_cast<uint64_t>(cfg_.idx_dim) * sizeof(float);
                st.qsa_idx_tail = alloc_->alloc(MemoryPoolKind::DeviceLocal, tail_bytes, GgmlType::F32);
                st.qsa_idx_dead = alloc_->alloc(MemoryPoolKind::DeviceLocal, dead_bytes, GgmlType::F32);
                state_bytes_ += tail_bytes + dead_bytes;
            }

            lw.ffn_gate_inp       = upload_req(p + "ffn_gate_inp.weight");
            lw.ffn_gate_inp_shexp = upload_req(p + "ffn_gate_inp_shexp.weight");
            lw.ffn_gate_shexp     = upload_req(p + "ffn_gate_shexp.weight");
            lw.ffn_up_shexp       = upload_req(p + "ffn_up_shexp.weight");
            lw.ffn_down_shexp     = upload_req(p + "ffn_down_shexp.weight");

            lw.ffn_gate_exps = &archive.require_tensor(p + "ffn_gate_exps.weight");
            lw.ffn_up_exps   = &archive.require_tensor(p + "ffn_up_exps.weight");
            lw.ffn_down_exps = &archive.require_tensor(p + "ffn_down_exps.weight");
            if (lw.ffn_gate_exps->type != lw.ffn_up_exps->type) {
                throw std::runtime_error("Mismatched gate/up expert quant type in layer " + std::to_string(l));
            }
            if (!is_mtp) {
                gate_views.push_back(lw.ffn_gate_exps);
                up_views.push_back(lw.ffn_up_exps);
                down_views.push_back(lw.ffn_down_exps);
            }
        }

        // NextN MTP head extras (blk.<n_trunk>.nextn.*)
        if (mtp_layer_index_ != kNoMtpLayer) {
            const std::string mp = "blk." + std::to_string(mtp_layer_index_) + ".";
            mtp_eh_proj_      = upload_req(mp + "nextn.eh_proj.weight");
            mtp_enorm_        = upload_req(mp + "nextn.enorm.weight");
            require_type(mtp_enorm_, GgmlType::F32, "nextn.enorm");
            mtp_hnorm_        = upload_req(mp + "nextn.hnorm.weight");
            require_type(mtp_hnorm_, GgmlType::F32, "nextn.hnorm");
            mtp_hc_head_norm_ = upload_req(mp + "nextn.hc_head_norm.weight");
            require_type(mtp_hc_head_norm_, GgmlType::F32, "nextn.hc_head_norm");
            mtp_hc_head_down_ = upload_req(mp + "nextn.hc_head_down.weight");
            mtp_hc_head_up_   = upload_req(mp + "nextn.hc_head_up.weight");
        }

        const uint64_t ple_hist_bytes = static_cast<uint64_t>(cfg_.hc_dim) * cfg_.ple_hist_rows * sizeof(float);
        d_ple_hist_ = alloc_->alloc(MemoryPoolKind::DeviceLocal, ple_hist_bytes, GgmlType::F32);
        state_bytes_ += ple_hist_bytes;

        const uint32_t half_rot = cfg_.n_rot / 2u;
        std::vector<float> h_inv_freq(half_rot);
        for (uint32_t i = 0; i < half_rot; ++i) {
            h_inv_freq[i] = static_cast<float>(
                1.0 / std::pow(cfg_.rope_freq_base, static_cast<double>(2u * i) / static_cast<double>(cfg_.n_rot)));
        }
        d_rope_inv_freq_ = alloc_->alloc(MemoryPoolKind::DeviceLocal, half_rot * sizeof(float), GgmlType::F32);
        alloc_->upload_to_device(d_rope_inv_freq_, h_inv_freq.data(), half_rot * sizeof(float));

        const auto t_up1 = std::chrono::steady_clock::now();
        weight_upload_ms_ = std::chrono::duration<double, std::milli>(t_up1 - t_up0).count();

        // Activation scratch in DeviceLocal
        const uint32_t N = cfg_.n_embd;
        const uint32_t D = cfg_.hc_dim;
        const uint32_t LR = cfg_.hc_lr;
        const uint32_t HC = cfg_.hc;

        auto alloc_f32_dev = [&](uint64_t count) -> GpuTensor {
            return alloc_->alloc(MemoryPoolKind::DeviceLocal, count * sizeof(float), GgmlType::F32);
        };
        auto alloc_bytes_rb = [&](uint64_t bytes, GgmlType t = GgmlType::F32) -> GpuTensor {
            return alloc_->alloc(MemoryPoolKind::ReBar, bytes, t);
        };
        auto alloc_bytes_hc = [&](uint64_t bytes, GgmlType t = GgmlType::F32) -> GpuTensor {
            return alloc_->alloc(MemoryPoolKind::HostCached, bytes, t);
        };

        d_R_           = alloc_f32_dev(D);
        d_xn_          = alloc_f32_dev(D);
        d_hc_down_out_ = alloc_f32_dev(LR + HC);
        d_hc_lo_       = alloc_f32_dev(LR);
        d_hc_gate_raw_ = alloc_f32_dev(D);
        d_mixed_dev_   = alloc_f32_dev(N);
        d_block_out_   = alloc_f32_dev(N);

        d_ple_key_raw_ = alloc_f32_dev(D);
        d_ple_key_     = alloc_f32_dev(D);
        d_ple_query_   = alloc_f32_dev(D);
        d_ple_value_   = alloc_f32_dev(N);
        d_ple_gated_   = alloc_f32_dev(D);
        d_ple_normed_  = alloc_f32_dev(D);

        d_gdn_qkv_z_      = alloc_f32_dev(cfg_.ssm_conv_channels + cfg_.ssm_inner);
        d_gdn_beta_alpha_ = alloc_f32_dev(2ull * cfg_.ssm_v_heads);
        d_gdn_h_          = alloc_f32_dev(cfg_.ssm_conv_channels);
        d_gdn_y_          = alloc_f32_dev(cfg_.ssm_inner);

        d_qsa_q_full_     = alloc_f32_dev(static_cast<uint64_t>(cfg_.n_head) * 2ull * cfg_.head_dim);
        d_qsa_k_cur_      = alloc_f32_dev(static_cast<uint64_t>(cfg_.n_head_kv) * cfg_.head_dim);
        d_qsa_v_cur_      = alloc_f32_dev(static_cast<uint64_t>(cfg_.n_head_kv) * cfg_.v_head_dim);
        d_qsa_q_cur_      = alloc_f32_dev(static_cast<uint64_t>(cfg_.n_head) * cfg_.head_dim);
        d_qsa_attn_out_   = alloc_f32_dev(static_cast<uint64_t>(cfg_.n_head) * cfg_.v_head_dim);
        d_idx_q_raw_      = alloc_f32_dev(static_cast<uint64_t>(cfg_.idx_n_head) * cfg_.idx_dim);
        d_idx_k_raw_      = alloc_f32_dev(cfg_.idx_dim);
        d_idx_q_cur_      = alloc_f32_dev(static_cast<uint64_t>(cfg_.idx_n_head) * cfg_.idx_dim);
        d_idx_scores_     = alloc_f32_dev(div_ceil(max_seq_len_, cfg_.idx_block));
        d_idx_sel_blocks_ = alloc_->alloc(MemoryPoolKind::DeviceLocal, kMaxSparseBlocks * sizeof(uint32_t), GgmlType::I32);

        // Allocate Page 0 (4,096 tokens) of paged int8 QSA KV + pooled indexer keys upfront (< 140 MiB total state)
        ensure_kv_capacity(std::min(max_seq_len_, kKvPageTokens));

        d_router_logits_   = alloc_f32_dev(cfg_.n_expert);
        d_sh_gate_         = alloc_f32_dev(cfg_.n_ff_shexp);
        d_sh_up_           = alloc_f32_dev(cfg_.n_ff_shexp);
        d_sh_out_          = alloc_f32_dev(N);
        d_sh_scalar_logit_ = alloc_f32_dev(1);
        d_moe_inter_       = alloc_f32_dev(static_cast<uint64_t>(cfg_.n_expert_used) * cfg_.n_ff);
        d_gpu_moe_sum_     = alloc_f32_dev(N);
        d_moe_table_       = alloc_->alloc(MemoryPoolKind::DeviceLocal, sizeof(GpuMoeTable), GgmlType::I8);
        d_final_hidden_    = alloc_f32_dev(N);
        d_logits_          = alloc_f32_dev(cfg_.vocab_size);

        rb_init_R_           = alloc_bytes_rb(static_cast<uint64_t>(D) * sizeof(float));
        rb_ple_emb_          = alloc_bytes_rb(static_cast<uint64_t>(N) * sizeof(float));
        rb_moe_table_        = alloc_bytes_rb(sizeof(GpuMoeTable), GgmlType::I8);
        rb_routed_sum_       = alloc_bytes_rb(static_cast<uint64_t>(N) * sizeof(float));
        rb_cache_map_        = alloc_bytes_rb(static_cast<uint64_t>(cfg_.n_trunk_layers) * 256ull * sizeof(int32_t), GgmlType::I32);
        rb_layer_cache_meta_ = alloc_bytes_rb(static_cast<uint64_t>(cfg_.n_trunk_layers) * sizeof(LayerCacheMeta), GgmlType::I8);

        hc_router_out_       = alloc_bytes_hc(sizeof(RouterReadback), GgmlType::I8);
        hc_mixed_            = alloc_bytes_hc(static_cast<uint64_t>(N) * sizeof(float));
        hc_logits_           = alloc_bytes_hc(static_cast<uint64_t>(cfg_.vocab_size) * sizeof(float));

        if (mtp_layer_index_ != kNoMtpLayer) {
            d_mtp_x_     = alloc_f32_dev(N);
            d_mtp_en_    = alloc_f32_dev(N);
            d_mtp_cat_   = alloc_f32_dev(static_cast<uint64_t>(2) * N);
            rb_mtp_seed_ = alloc_bytes_rb(static_cast<uint64_t>(D) * sizeof(float));
            hc_row_logits_ = alloc_bytes_hc(static_cast<uint64_t>(kSpecMaxRows) * cfg_.vocab_size * sizeof(float));

            // Rollback snapshot: GDN S/conv, PLE history and indexer tails of every layer.
            rebuild_snap_regions();
            uint64_t snap_total = 0;
            for (auto& r : snap_regions_) { r.offset = snap_total; snap_total += r.bytes; }
            d_snap_ = alloc_->alloc(MemoryPoolKind::DeviceLocal, snap_total, GgmlType::I8);
        }

        h_emb_.resize(N);
        h_ple_emb_.resize(N);
        h_mixed_.resize(N);
        h_routed_sum_.resize(N);

        cpu_pool_ = std::make_unique<CpuMoePool>(0);
        expert_cache_ = std::make_unique<VkExpertCache>(
            VkExpertCache::create(*ctx_, *alloc_, gate_views, up_views, down_views, requested_cache_mib));

        expert_cache_->attach_gpu_map(static_cast<int32_t*>(rb_cache_map_.mapped));
        auto* meta_dst = static_cast<LayerCacheMeta*>(rb_layer_cache_meta_.mapped);
        for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
            meta_dst[l] = expert_cache_->layer_meta(l);
        }

        cmd_state_.reset(new CmdState{
            ctx_->allocate_cmd_buffer(),
            ctx_->allocate_cmd_buffer(),
            ctx_->create_timestamp_pool(512)
        });
        reset_state();
    } catch (...) {
        if (ctx_ != nullptr) {
            if (cmd_state_) {
                if (cmd_state_->cmd_a != VK_NULL_HANDLE) ctx_->free_cmd_buffer(cmd_state_->cmd_a);
                if (cmd_state_->cmd_b != VK_NULL_HANDLE) ctx_->free_cmd_buffer(cmd_state_->cmd_b);
                cmd_state_.reset();
            }
            expert_cache_.reset();
            cpu_pool_.reset();
            pipes_.destroy(*ctx_);
            alloc_.reset();
        }
        throw;
    }
}

VkQwen4Model::VkQwen4Model(VkQwen4Model&& other) noexcept
    : ctx_(other.ctx_),
      alloc_(std::move(other.alloc_)),
      cfg_(std::move(other.cfg_)),
      max_seq_len_(other.max_seq_len_),
      moe_mode_(other.moe_mode_),
      pipes_(other.pipes_),
      iq_luts_(other.iq_luts_),
      cpu_pool_(std::move(other.cpu_pool_)),
      expert_cache_(std::move(other.expert_cache_)),
      token_embd_(other.token_embd_),
      ple_table_(other.ple_table_),
      output_hc_norm_(other.output_hc_norm_),
      output_hc_down_(other.output_hc_down_),
      output_hc_up_(other.output_hc_up_),
      output_(other.output_),
      layers_(std::move(other.layers_)),
      states_(std::move(other.states_)),
      d_ple_hist_(other.d_ple_hist_),
      d_rope_inv_freq_(other.d_rope_inv_freq_),
      d_R_(other.d_R_),
      d_xn_(other.d_xn_),
      d_hc_down_out_(other.d_hc_down_out_),
      d_hc_lo_(other.d_hc_lo_),
      d_hc_gate_raw_(other.d_hc_gate_raw_),
      d_mixed_dev_(other.d_mixed_dev_),
      d_block_out_(other.d_block_out_),
      d_ple_key_raw_(other.d_ple_key_raw_),
      d_ple_key_(other.d_ple_key_),
      d_ple_query_(other.d_ple_query_),
      d_ple_value_(other.d_ple_value_),
      d_ple_gated_(other.d_ple_gated_),
      d_ple_normed_(other.d_ple_normed_),
      d_gdn_qkv_z_(other.d_gdn_qkv_z_),
      d_gdn_beta_alpha_(other.d_gdn_beta_alpha_),
      d_gdn_h_(other.d_gdn_h_),
      d_gdn_y_(other.d_gdn_y_),
      d_qsa_q_full_(other.d_qsa_q_full_),
      d_qsa_k_cur_(other.d_qsa_k_cur_),
      d_qsa_v_cur_(other.d_qsa_v_cur_),
      d_qsa_q_cur_(other.d_qsa_q_cur_),
      d_qsa_attn_out_(other.d_qsa_attn_out_),
      d_idx_q_raw_(other.d_idx_q_raw_),
      d_idx_k_raw_(other.d_idx_k_raw_),
      d_idx_q_cur_(other.d_idx_q_cur_),
      d_idx_scores_(other.d_idx_scores_),
      d_idx_sel_blocks_(other.d_idx_sel_blocks_),
      allocated_kv_pages_(other.allocated_kv_pages_),
      max_kv_pages_(other.max_kv_pages_),
      kv_page_slabs_(std::move(other.kv_page_slabs_)),
      d_router_logits_(other.d_router_logits_),
      d_sh_gate_(other.d_sh_gate_),
      d_sh_up_(other.d_sh_up_),
      d_sh_out_(other.d_sh_out_),
      d_sh_scalar_logit_(other.d_sh_scalar_logit_),
      d_moe_inter_(other.d_moe_inter_),
      d_gpu_moe_sum_(other.d_gpu_moe_sum_),
      d_moe_table_(other.d_moe_table_),
      d_final_hidden_(other.d_final_hidden_),
      d_logits_(other.d_logits_),
      rb_init_R_(other.rb_init_R_),
      rb_ple_emb_(other.rb_ple_emb_),
      rb_moe_table_(other.rb_moe_table_),
      rb_routed_sum_(other.rb_routed_sum_),
      rb_cache_map_(other.rb_cache_map_),
      rb_layer_cache_meta_(other.rb_layer_cache_meta_),
      hc_router_out_(other.hc_router_out_),
      hc_mixed_(other.hc_mixed_),
      hc_logits_(other.hc_logits_),
      prefill_ready_(other.prefill_ready_),
      pf_slab_(other.pf_slab_),
      pf_w_f16_addr_(other.pf_w_f16_addr_),
      pf_R_addr_(other.pf_R_addr_),
      pf_xn_addr_(other.pf_xn_addr_),
      pf_xn_f16_addr_(other.pf_xn_f16_addr_),
      pf_hc_gate_raw_addr_(other.pf_hc_gate_raw_addr_),
      pf_hc_down_addr_(other.pf_hc_down_addr_),
      pf_hc_lo_addr_(other.pf_hc_lo_addr_),
      pf_hc_lo_f16_addr_(other.pf_hc_lo_f16_addr_),
      pf_mixed_addr_(other.pf_mixed_addr_),
      pf_mixed_f16_addr_(other.pf_mixed_f16_addr_),
      pf_block_out_addr_(other.pf_block_out_addr_),
      pf_work_pool_addr_(other.pf_work_pool_addr_),
      pf_R_buf_(other.pf_R_buf_),
      pf_R_buf_off_(other.pf_R_buf_off_),
      rb_pf_init_R_(other.rb_pf_init_R_),
      rb_pf_ple_emb_(other.rb_pf_ple_emb_),
      rb_pf_cpu_out_(other.rb_pf_cpu_out_),
      rb_pf_mb_ptrs_(other.rb_pf_mb_ptrs_),
      rb_pf_mb_toks_(other.rb_pf_mb_toks_),
      rb_pf_mb_scatter_(other.rb_pf_mb_scatter_),
      hc_pf_router_(other.hc_pf_router_),
      hc_pf_mixed_(other.hc_pf_mixed_),
      pf_half_compute_val_{other.pf_half_compute_val_[0], other.pf_half_compute_val_[1]},
      h_emb_(std::move(other.h_emb_)),
      h_ple_emb_(std::move(other.h_ple_emb_)),
      h_mixed_(std::move(other.h_mixed_)),
      h_routed_sum_(std::move(other.h_routed_sum_)),
      cmd_state_(std::move(other.cmd_state_)),
      dense_weight_bytes_(other.dense_weight_bytes_),
      dense_tensor_count_(other.dense_tensor_count_),
      state_bytes_(other.state_bytes_),
      weight_upload_ms_(other.weight_upload_ms_),
      last_scratch_compute_val_(other.last_scratch_compute_val_),
      prev_tokens_{other.prev_tokens_[0], other.prev_tokens_[1]},
      pos_(other.pos_),
      mtp_layer_index_(other.mtp_layer_index_),
      mtp_eh_proj_(other.mtp_eh_proj_),
      mtp_enorm_(other.mtp_enorm_),
      mtp_hnorm_(other.mtp_hnorm_),
      mtp_hc_head_norm_(other.mtp_hc_head_norm_),
      mtp_hc_head_down_(other.mtp_hc_head_down_),
      mtp_hc_head_up_(other.mtp_hc_head_up_),
      d_mtp_x_(other.d_mtp_x_),
      d_mtp_en_(other.d_mtp_en_),
      d_mtp_cat_(other.d_mtp_cat_),
      rb_mtp_seed_(other.rb_mtp_seed_),
      hc_row_logits_(other.hc_row_logits_),
      snap_regions_(std::move(other.snap_regions_)),
      d_snap_(other.d_snap_),
      snap_pos_(other.snap_pos_),
      snap_prev_tokens_{other.snap_prev_tokens_[0], other.snap_prev_tokens_[1]},
      mtp_pos_(other.mtp_pos_),
      snap_mtp_pos_(other.snap_mtp_pos_) {
    other.ctx_ = nullptr;
    other.pipes_ = {};
    other.prefill_ready_ = false;
    other.pf_R_buf_ = VK_NULL_HANDLE;
    // snap_regions_ holds pointers into members that moved: rebuild them against this object.
    rebuild_snap_regions();
}

void VkQwen4Model::rebuild_snap_regions() {
    snap_regions_.clear();
    auto add_region = [&](GpuTensor* t) {
        if (t->buffer == VK_NULL_HANDLE) return;
        snap_regions_.push_back(SnapRegion{t, 0, t->bytes});
    };
    for (auto& st : states_) {
        add_region(&st.gdn_S);
        add_region(&st.gdn_conv);
        add_region(&st.qsa_idx_tail);
        add_region(&st.qsa_idx_dead);
    }
    add_region(&d_ple_hist_);
}

VkQwen4Model::~VkQwen4Model() {
    if (ctx_ != nullptr) {
        const uint64_t max_pending = std::max(
            last_scratch_compute_val_,
            std::max(pf_half_compute_val_[0], pf_half_compute_val_[1]));
        if (max_pending > 0) {
            ctx_->wait_compute(max_pending);
        }
        if (cmd_state_) {
            if (cmd_state_->cmd_a != VK_NULL_HANDLE) ctx_->free_cmd_buffer(cmd_state_->cmd_a);
            if (cmd_state_->cmd_b != VK_NULL_HANDLE) ctx_->free_cmd_buffer(cmd_state_->cmd_b);
            cmd_state_.reset();
        }
        expert_cache_.reset();
        cpu_pool_.reset();
        pipes_.destroy(*ctx_);
        alloc_.reset();
    }
}

MemoryBudgetSnapshot VkQwen4Model::memory_budget() const {
    return alloc_->query_memory_budget();
}

ExpertCacheStats VkQwen4Model::expert_cache_stats() const {
    return expert_cache_ ? expert_cache_->stats() : ExpertCacheStats{};
}

void VkQwen4Model::reset_expert_cache() {
    if (expert_cache_) expert_cache_->reset_cache();
}

void VkQwen4Model::reset_expert_cache_stats() {
    if (expert_cache_) expert_cache_->reset_stats();
}

const ComputePipeline& VkQwen4Model::gemv_pipeline_for(GgmlType type) const {
    switch (type) {
        case GgmlType::F32:    return pipes_.f32_gemv;
        case GgmlType::BF16:   return pipes_.bf16_gemv;
        case GgmlType::Q8_0:   return pipes_.q8_0_gemv;
        case GgmlType::Q4_K:   return pipes_.q4_k_gemv;
        case GgmlType::Q5_K:   return pipes_.q5_k_gemv;
        case GgmlType::Q6_K:   return pipes_.q6_k_gemv;
        case GgmlType::IQ4_XS: return pipes_.iq4_xs_gemv;
        default:
            throw std::runtime_error(std::string("Unsupported dense GPU weight quant type: ") + ggml_type_name(type));
    }
}

const ComputePipeline& VkQwen4Model::moe_pipeline_for(GgmlType type) const {
    switch (type) {
        case GgmlType::IQ1_M:   return pipes_.iq1_m_moe;
        case GgmlType::IQ2_XXS: return pipes_.iq2_xxs_moe;
        case GgmlType::IQ2_XS:  return pipes_.iq2_xs_moe;
        case GgmlType::IQ2_S:   return pipes_.iq2_s_moe;
        case GgmlType::IQ3_XXS: return pipes_.iq3_xxs_moe;
        case GgmlType::IQ3_S:   return pipes_.iq3_s_moe;
        default:
            throw std::runtime_error(std::string("Unsupported routed expert quant type: ") + ggml_type_name(type));
    }
}

void VkQwen4Model::cmd_gemv(
    VkCommandBuffer cmd,
    const GpuTensor& w,
    uint32_t K,
    uint32_t N,
    VkDeviceAddress x_addr,
    VkDeviceAddress y_addr) const {
    const ComputePipeline& pipe = gemv_pipeline_for(w.type);
    GemvPC pc;
    pc.a_ptr = w.addr;
    pc.x_ptr = x_addr;
    pc.y_ptr = y_addr;
    pc.K = K;
    pc.N = N;
    pc.flags = 0u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, div_ceil(N, 4u), 1, 1);
}

void VkQwen4Model::cmd_rms_norm(
    VkCommandBuffer cmd,
    VkDeviceAddress x_addr,
    VkDeviceAddress w_addr,
    VkDeviceAddress y_addr,
    uint32_t cols,
    uint32_t groups,
    bool shared_weight) const {
    RmsNormPC pc;
    pc.x_ptr = x_addr;
    pc.w_ptr = w_addr;
    pc.y_ptr = y_addr;
    pc.cols = cols;
    pc.groups = groups;
    pc.eps = cfg_.rms_eps;
    pc.shared_weight = shared_weight ? 1u : 0u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.rms_norm.pipeline);
    vkCmdPushConstants(cmd, pipes_.rms_norm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, groups, 1, 1);
}

void VkQwen4Model::cmd_hc_read(
    VkCommandBuffer cmd,
    VkDeviceAddress r_addr,
    const GpuTensor& w_norm,
    const GpuTensor& w_down,
    const GpuTensor& w_up,
    bool has_inject,
    VkDeviceAddress mixed_out) const {
    const uint32_t N = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const uint32_t LR = cfg_.hc_lr;
    const uint32_t D = cfg_.hc_dim;

    cmd_rms_norm(cmd, r_addr, w_norm.addr, d_xn_.addr, N, HC, false);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    cmd_gemv(cmd, w_down, D, has_inject ? (LR + HC) : LR, d_xn_.addr, d_hc_down_out_.addr);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    HcMixGatePC pc0;
    pc0.a_ptr = d_hc_down_out_.addr;
    pc0.b_ptr = 0;
    pc0.out_ptr = d_hc_lo_.addr;
    pc0.N = LR;
    pc0.HC = HC;
    pc0.mode = 0u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_mix_gate.pipeline);
    vkCmdPushConstants(cmd, pipes_.hc_mix_gate.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc0), &pc0);
    vkCmdDispatch(cmd, div_ceil(LR, 128u), 1, 1);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    cmd_gemv(cmd, w_up, LR, D, d_hc_lo_.addr, d_hc_gate_raw_.addr);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    HcMixGatePC pc1;
    pc1.a_ptr = d_xn_.addr;
    pc1.b_ptr = d_hc_gate_raw_.addr;
    pc1.out_ptr = mixed_out;
    pc1.N = N;
    pc1.HC = HC;
    pc1.mode = 1u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_mix_gate.pipeline);
    vkCmdPushConstants(cmd, pipes_.hc_mix_gate.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
    vkCmdDispatch(cmd, div_ceil(N, 128u), 1, 1);
}

void VkQwen4Model::cmd_hc_write(
    VkCommandBuffer cmd,
    VkDeviceAddress r_addr,
    VkDeviceAddress block_out,
    VkDeviceAddress inject_addr) const {
    HcWritePC pc;
    pc.r_ptr = r_addr;
    pc.block_out_ptr = block_out;
    pc.inject_ptr = inject_addr;
    pc.N = cfg_.n_embd;
    pc.HC = cfg_.hc;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_write.pipeline);
    vkCmdPushConstants(cmd, pipes_.hc_write.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, div_ceil(cfg_.n_embd, 128u), 1, 1);
}

void VkQwen4Model::cmd_split_moe_merge(VkCommandBuffer cmd, bool has_gpu, bool has_cpu) const {
    SiluMulPC pc;
    pc.a_ptr = d_gpu_moe_sum_.addr;
    pc.b_ptr = rb_routed_sum_.addr;
    pc.c_ptr = d_sh_out_.addr;
    pc.d_ptr = d_sh_scalar_logit_.addr;
    pc.out_ptr = d_block_out_.addr;
    pc.N = cfg_.n_embd;
    pc.mode = 2u | (has_gpu ? 0x10u : 0u) | (has_cpu ? 0x20u : 0u);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.silu_mul.pipeline);
    vkCmdPushConstants(cmd, pipes_.silu_mul.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, div_ceil(cfg_.n_embd, 128u), 1, 1);
}

void VkQwen4Model::ensure_kv_capacity(uint32_t required_tokens) {
    if (required_tokens > max_seq_len_) {
        throw std::runtime_error("VkQwen4Model: required sequence (" + std::to_string(required_tokens) +
                                 ") exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    const uint32_t needed_pages = std::min<uint32_t>(
        max_kv_pages_, div_ceil(std::max<uint32_t>(1u, required_tokens), kKvPageTokens));
    if (allocated_kv_pages_ >= needed_pages) return;

    uint32_t n_qsa = 0;
    for (size_t l = 0; l < layers_.size(); ++l) {
        if (!layers_[l].is_recurrent) ++n_qsa;
    }

    const uint64_t kq_bytes  = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv * cfg_.head_dim;
    const uint64_t vq_bytes  = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv * cfg_.v_head_dim;
    const uint64_t ks_bytes  = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv *
                               (cfg_.head_dim / kKvQ8Group) * sizeof(uint16_t);
    const uint64_t vs_bytes  = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv *
                               (cfg_.v_head_dim / kKvQ8Group) * sizeof(uint16_t);
    const uint64_t idx_bytes = static_cast<uint64_t>(kKvPageTokens / cfg_.idx_block) *
                               cfg_.idx_dim * sizeof(float);
    const uint64_t per_layer = kq_bytes + vq_bytes + ks_bytes + vs_bytes + idx_bytes;

    while (allocated_kv_pages_ < needed_pages) {
        const uint32_t pg = allocated_kv_pages_;
        GpuTensor page_slab = alloc_->alloc_dedicated_slab(static_cast<uint64_t>(n_qsa) * per_layer, GgmlType::I8);
        kv_page_slabs_.push_back(page_slab);
        state_bytes_ += page_slab.bytes;

        uint64_t off = 0;
        for (size_t l = 0; l < layers_.size(); ++l) {
            if (layers_[l].is_recurrent) continue;
            auto* pt = static_cast<KvPageTable*>(states_[l].rb_kv_page_table.mapped);
            pt->k_q[pg]   = page_slab.addr + off; off += kq_bytes;
            pt->v_q[pg]   = page_slab.addr + off; off += vq_bytes;
            pt->k_s[pg]   = page_slab.addr + off; off += ks_bytes;
            pt->v_s[pg]   = page_slab.addr + off; off += vs_bytes;
            pt->idx_p[pg] = page_slab.addr + off; off += idx_bytes;
        }
        ++allocated_kv_pages_;
    }
}

void VkQwen4Model::reset_state() {
    VkCommandBuffer cmd = cmd_state_->cmd_a;
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(reset_state)");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(reset_state)");

    for (const auto& st : states_) {
        if (st.gdn_S.buffer != VK_NULL_HANDLE) {
            vkCmdFillBuffer(cmd, st.gdn_S.buffer, st.gdn_S.buffer_offset, st.gdn_S.bytes, 0);
        }
        if (st.gdn_conv.buffer != VK_NULL_HANDLE) {
            vkCmdFillBuffer(cmd, st.gdn_conv.buffer, st.gdn_conv.buffer_offset, st.gdn_conv.bytes, 0);
        }
        if (st.qsa_idx_tail.buffer != VK_NULL_HANDLE) {
            vkCmdFillBuffer(cmd, st.qsa_idx_tail.buffer, st.qsa_idx_tail.buffer_offset, st.qsa_idx_tail.bytes, 0);
        }
        if (st.qsa_idx_dead.buffer != VK_NULL_HANDLE) {
            vkCmdFillBuffer(cmd, st.qsa_idx_dead.buffer, st.qsa_idx_dead.buffer_offset, st.qsa_idx_dead.bytes, 0);
        }
    }
    vkCmdFillBuffer(cmd, d_ple_hist_.buffer, d_ple_hist_.buffer_offset, d_ple_hist_.bytes, 0);

    ctx_->cmd_barrier_transfer_to_compute(cmd);
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(reset_state)");
    ctx_->submit_and_wait(cmd);

    prev_tokens_[0] = -1;
    prev_tokens_[1] = -1;
    pos_ = 0;
    mtp_pos_ = 0;
}

void VkQwen4Model::record_qsa_block(VkCommandBuffer cmd, const VkLayerWeights& lw,
                                    const VkLayerState& st, int64_t pos) {
    const uint32_t N = cfg_.n_embd;
        cmd_gemv(cmd, lw.attn_q, N, cfg_.n_head * 2u * cfg_.head_dim, d_mixed_dev_.addr, d_qsa_q_full_.addr);
        cmd_gemv(cmd, lw.attn_k, N, cfg_.n_head_kv * cfg_.head_dim, d_mixed_dev_.addr, d_qsa_k_cur_.addr);
        cmd_gemv(cmd, lw.attn_v, N, cfg_.n_head_kv * cfg_.v_head_dim, d_mixed_dev_.addr, d_qsa_v_cur_.addr);
        cmd_gemv(cmd, lw.indexer_q_proj, N, cfg_.idx_n_head * cfg_.idx_dim, d_mixed_dev_.addr, d_idx_q_raw_.addr);
        cmd_gemv(cmd, lw.indexer_k_proj, N, cfg_.idx_dim, d_mixed_dev_.addr, d_idx_k_raw_.addr);
        ctx_->cmd_barrier_compute_to_compute(cmd);

        QsaDecodePC qp{};
        qp.q_full_ptr        = d_qsa_q_full_.addr;
        qp.k_cur_ptr         = d_qsa_k_cur_.addr;
        qp.v_cur_ptr         = d_qsa_v_cur_.addr;
        qp.q_norm_ptr        = lw.attn_q_norm.addr;
        qp.k_norm_ptr        = lw.attn_k_norm.addr;
        qp.q_cur_ptr         = d_qsa_q_cur_.addr;
        qp.page_table_ptr    = st.rb_kv_page_table.addr;
        qp.rope_inv_freq_ptr = d_rope_inv_freq_.addr;
        qp.sel_blocks_ptr    = d_idx_sel_blocks_.addr;
        qp.attn_out_ptr      = d_qsa_attn_out_.addr;
        qp.pos               = pos;
        qp.mode              = 0u;
        qp.eps               = cfg_.rms_eps;
        qp.use_sparse        = 0u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_decode.pipeline);
        vkCmdPushConstants(cmd, pipes_.qsa_decode.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp), &qp);
        vkCmdDispatch(cmd, cfg_.n_head + cfg_.n_head_kv, 1, 1);

        QsaIndexPC ip{};
        ip.q_raw_ptr         = d_idx_q_raw_.addr;
        ip.k_raw_ptr         = d_idx_k_raw_.addr;
        ip.q_norm_ptr        = lw.indexer_q_norm.addr;
        ip.k_norm_ptr        = lw.indexer_k_norm.addr;
        ip.q_cur_ptr         = d_idx_q_cur_.addr;
        ip.tail_ptr          = st.qsa_idx_tail.addr;
        ip.dead_ptr          = st.qsa_idx_dead.addr;
        ip.page_table_ptr    = st.rb_kv_page_table.addr;
        ip.rope_inv_freq_ptr = d_rope_inv_freq_.addr;
        ip.scores_ptr        = d_idx_scores_.addr;
        ip.sel_blocks_ptr    = d_idx_sel_blocks_.addr;
        ip.pos               = pos;
        ip.n_tok             = 1u;
        ip.max_blocks        = static_cast<uint32_t>(d_idx_scores_.bytes / sizeof(float));
        ip.mode              = 0u;
        ip.eps               = cfg_.rms_eps;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_index.pipeline);
        vkCmdPushConstants(cmd, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
        vkCmdDispatch(cmd, cfg_.idx_n_head + 1u, 1, 1);
        ctx_->cmd_barrier_compute_to_compute(cmd);

        const uint32_t n_bid = (pos + 1u) >> 2u;
        const bool use_sparse = (n_bid > kMaxSparseBlocks);
        if (use_sparse) {
            ip.mode = 1u;
            vkCmdPushConstants(cmd, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
            vkCmdDispatch(cmd, div_ceil(n_bid, 4u), 1, 1);
            ctx_->cmd_barrier_compute_to_compute(cmd);

            ip.mode = 2u;
            vkCmdPushConstants(cmd, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
            vkCmdDispatch(cmd, 1, 1, 1);
            ctx_->cmd_barrier_compute_to_compute(cmd);
        }

        qp.mode = 1u;
        qp.use_sparse = use_sparse ? 1u : 0u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_decode.pipeline);
        vkCmdPushConstants(cmd, pipes_.qsa_decode.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp), &qp);
        vkCmdDispatch(cmd, cfg_.n_head, 1, 1);
        ctx_->cmd_barrier_compute_to_compute(cmd);

        cmd_gemv(cmd, lw.attn_output, cfg_.n_head * cfg_.v_head_dim, N, d_qsa_attn_out_.addr, d_block_out_.addr);
}

void VkQwen4Model::forward_token(
    int32_t token_id,
    bool compute_logits,
    std::vector<float>* logits_out,
    VkForwardTimings* timings_out,
    bool trace) {
    if (pos_ >= max_seq_len_) {
        throw std::runtime_error("VkQwen4Model pos (" + std::to_string(pos_) +
                                 ") reached max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    ensure_kv_capacity(pos_ + 1u);

    using clk = std::chrono::steady_clock;
    const auto t_total0 = clk::now();

    const uint32_t N = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const uint32_t D = cfg_.hc_dim;
    const VkDeviceAddress inject_addr = d_hc_down_out_.addr + static_cast<uint64_t>(cfg_.hc_lr) * sizeof(float);

    // Host Step 1: Embedding lookup -> rb_init_R_ (ReBAR) + PLE gather -> rb_ple_emb_ (ReBAR)
    dequantize_row(token_embd_->type, token_embd_->row_ptr(static_cast<uint64_t>(token_id)), h_emb_.data(), N);
    float* init_r_mapped = static_cast<float*>(rb_init_R_.mapped);
    for (uint32_t c = 0; c < HC; ++c) {
        std::memcpy(init_r_mapped + static_cast<size_t>(c) * N, h_emb_.data(), N * sizeof(float));
    }

    uint32_t ple_rows[32] = {};
    compute_ngram_rows_vk(token_id, prev_tokens_, cfg_, ple_rows);
    for (uint32_t h = 0; h < cfg_.ple_n_heads; ++h) {
        dequantize_row(
            ple_table_->type,
            ple_table_->row_ptr(ple_rows[h]),
            h_ple_emb_.data() + static_cast<size_t>(h) * cfg_.ple_head_dim,
            cfg_.ple_head_dim);
    }
    std::memcpy(rb_ple_emb_.mapped, h_ple_emb_.data(), N * sizeof(float));

    prev_tokens_[0] = prev_tokens_[1];
    prev_tokens_[1] = token_id;

    const auto t_host1 = clk::now();
    const double host_embed_ms = std::chrono::duration<double, std::milli>(t_host1 - t_total0).count();

    double gpu_dense_ms = 0.0;
    double gpu_moe_ms = 0.0;
    double gpu_wall_ms = 0.0;
    double cpu_moe_ms = 0.0;
    uint32_t tok_hits = 0;
    uint32_t tok_misses = 0;
    uint32_t tok_promos = 0;

    VkCommandBuffer cmd_a = cmd_state_->cmd_a;
    VkCommandBuffer cmd_b = cmd_state_->cmd_b;
    TimestampQueryPool& tpool = cmd_state_->tpool;

    struct QuerySpan {
        uint32_t q0 = 0;
        uint32_t q1 = 0;
        bool is_moe = false;
    };
    QuerySpan q_spans[96];
    uint32_t n_spans = 0;
    uint32_t q_cur = 0;

    auto record_iq_moe = [&](VkCommandBuffer cmd, uint32_t layer_idx, VkDeviceAddress table_addr, uint32_t n_exp) {
        const VkLayerWeights& mlw = layers_[layer_idx];
        const ComputePipeline& pipe_gu = moe_pipeline_for(mlw.ffn_gate_exps->type);
        IqMoePC pc1{};
        pc1.a_ptr     = table_addr;
        pc1.x_ptr     = d_mixed_dev_.addr;
        pc1.y_ptr     = d_moe_inter_.addr;
        pc1.grid_ptr  = iq_luts_.grid_for(mlw.ffn_gate_exps->type);
        pc1.signs_ptr = iq_luts_.ksigns_iq2xs;
        pc1.K         = N;
        pc1.N         = cfg_.n_ff;
        pc1.mode      = 1u;
        pc1.n_experts = n_exp;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gu.pipeline);
        vkCmdPushConstants(cmd, pipe_gu.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
        vkCmdDispatch(cmd, div_ceil(cfg_.n_ff, 4u), n_exp, 1u);

        ctx_->cmd_barrier_compute_to_compute(cmd);

        const ComputePipeline& pipe_dn = moe_pipeline_for(mlw.ffn_down_exps->type);
        IqMoePC pc2{};
        pc2.a_ptr     = table_addr;
        pc2.x_ptr     = d_moe_inter_.addr;
        pc2.y_ptr     = d_gpu_moe_sum_.addr;
        pc2.grid_ptr  = iq_luts_.grid_for(mlw.ffn_down_exps->type);
        pc2.signs_ptr = iq_luts_.ksigns_iq2xs;
        pc2.K         = cfg_.n_ff;
        pc2.N         = N;
        pc2.mode      = 2u;
        pc2.n_experts = n_exp;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_dn.pipeline);
        vkCmdPushConstants(cmd, pipe_dn.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
        vkCmdDispatch(cmd, div_ceil(N, 4u), 1u, 1u);
    };

    bool prev_has_gpu = false;
    bool prev_has_cpu = false;
    bool pending_gpu_moe = false;
    uint32_t pending_moe_layer = 0;
    ExpertLookupPlan pending_moe_plan{};
    uint64_t pending_transfer_wait = 0;
    uint64_t active_cmd_b_val = 0;

    for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
        const VkLayerWeights& lw = layers_[l];
        const VkLayerState& st = states_[l];

        vk_check(vkResetCommandBuffer(cmd_a, 0), "vkResetCommandBuffer(batch_a)");
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd_a, &cbbi), "vkBeginCommandBuffer(batch_a)");

        if (l == 0) {
            tpool.reset(cmd_a, 0, 176);
        }

        if (pending_gpu_moe) {
            const uint32_t mq0 = q_cur++;
            tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq0);
            record_iq_moe(cmd_a, pending_moe_layer, d_moe_table_.addr, pending_moe_plan.hit_count);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
            const uint32_t mq1 = q_cur++;
            tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq1);
            q_spans[n_spans++] = {mq0, mq1, true};
        }

        const uint32_t dq0 = q_cur++;
        tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dq0);

        if (l == 0) {
            VkBufferCopy copy_r{};
            copy_r.srcOffset = rb_init_R_.buffer_offset;
            copy_r.dstOffset = d_R_.buffer_offset;
            copy_r.size = static_cast<uint64_t>(D) * sizeof(float);
            vkCmdCopyBuffer(cmd_a, rb_init_R_.buffer, d_R_.buffer, 1, &copy_r);
            ctx_->cmd_barrier_transfer_to_compute(cmd_a);
        } else {
            if (!pending_gpu_moe) {
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
            }
            cmd_split_moe_merge(cmd_a, prev_has_gpu, prev_has_cpu);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            cmd_hc_write(cmd_a, d_R_.addr, d_block_out_.addr, inject_addr);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
        }

        if (lw.has_ple) {
            cmd_gemv(cmd_a, lw.ple_key, N, D, rb_ple_emb_.addr, d_ple_key_raw_.addr);
            cmd_gemv(cmd_a, lw.ple_value, N, N, rb_ple_emb_.addr, d_ple_value_.addr);
            cmd_rms_norm(cmd_a, d_R_.addr, lw.ple_norm_query.addr, d_ple_query_.addr, N, HC, false);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            cmd_rms_norm(cmd_a, d_ple_key_raw_.addr, lw.ple_norm_key.addr, d_ple_key_.addr, N, HC, false);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            PleLayer1PC p0{};
            p0.p0 = d_ple_key_.addr;
            p0.p1 = d_ple_query_.addr;
            p0.p2 = d_ple_value_.addr;
            p0.p3 = d_ple_gated_.addr;
            p0.N = N;
            p0.HC = HC;
            p0.mode = 0u;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.ple_layer1.pipeline);
            vkCmdPushConstants(cmd_a, pipes_.ple_layer1.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p0), &p0);
            vkCmdDispatch(cmd_a, HC, 1, 1);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            cmd_rms_norm(cmd_a, d_ple_gated_.addr, lw.ple_norm_conv.addr, d_ple_normed_.addr, N, HC, false);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            PleLayer1PC p1{};
            p1.p0 = d_ple_normed_.addr;
            p1.p1 = d_ple_gated_.addr;
            p1.p2 = lw.ple_conv1d.addr;
            p1.p3 = d_ple_hist_.addr;
            p1.p4 = d_R_.addr;
            p1.N = D;
            p1.HC = HC;
            p1.mode = 1u;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.ple_layer1.pipeline);
            vkCmdPushConstants(cmd_a, pipes_.ple_layer1.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p1), &p1);
            vkCmdDispatch(cmd_a, div_ceil(D, 128u), 1, 1);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
        }

        cmd_hc_read(cmd_a, d_R_.addr, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, true, d_mixed_dev_.addr);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        if (lw.is_recurrent) {
            cmd_gemv(cmd_a, lw.attn_qkv_gate, N, cfg_.ssm_conv_channels + cfg_.ssm_inner,
                     d_mixed_dev_.addr, d_gdn_qkv_z_.addr);
            cmd_gemv(cmd_a, lw.ssm_beta_alpha, N, 2u * cfg_.ssm_v_heads,
                     d_mixed_dev_.addr, d_gdn_beta_alpha_.addr);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            GdnStepPC gp{};
            gp.qkv_z_ptr       = d_gdn_qkv_z_.addr;
            gp.conv_w_ptr      = lw.ssm_conv1d.addr;
            gp.conv_state_ptr  = st.gdn_conv.addr;
            gp.h_ptr           = d_gdn_h_.addr;
            gp.beta_alpha_ptr  = d_gdn_beta_alpha_.addr;
            gp.ssm_dt_bias_ptr = lw.ssm_dt_bias.addr;
            gp.ssm_a_ptr       = lw.ssm_a.addr;
            gp.ssm_norm_ptr    = lw.ssm_norm.addr;
            gp.S_ptr           = st.gdn_S.addr;
            gp.y_out_ptr       = d_gdn_y_.addr;
            gp.mode            = 0u;
            gp.eps             = cfg_.rms_eps;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.gdn_step.pipeline);
            vkCmdPushConstants(cmd_a, pipes_.gdn_step.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
            vkCmdDispatch(cmd_a, cfg_.ssm_conv_channels / 128u, 1, 1);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            gp.mode = 1u;
            vkCmdPushConstants(cmd_a, pipes_.gdn_step.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
            vkCmdDispatch(cmd_a, cfg_.ssm_v_heads, 1, 1);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            cmd_gemv(cmd_a, lw.ssm_out, cfg_.ssm_inner, N, d_gdn_y_.addr, d_block_out_.addr);
        } else {
            record_qsa_block(cmd_a, lw, st, static_cast<int64_t>(pos_));
        }

        ctx_->cmd_barrier_compute_to_compute(cmd_a);
        cmd_hc_write(cmd_a, d_R_.addr, d_block_out_.addr, inject_addr);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        cmd_hc_read(cmd_a, d_R_.addr, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up, true, d_mixed_dev_.addr);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        cmd_gemv(cmd_a, lw.ffn_gate_inp, N, cfg_.n_expert, d_mixed_dev_.addr, d_router_logits_.addr);
        cmd_gemv(cmd_a, lw.ffn_gate_shexp, N, cfg_.n_ff_shexp, d_mixed_dev_.addr, d_sh_gate_.addr);
        cmd_gemv(cmd_a, lw.ffn_up_shexp, N, cfg_.n_ff_shexp, d_mixed_dev_.addr, d_sh_up_.addr);
        cmd_gemv(cmd_a, lw.ffn_gate_inp_shexp, N, 1u, d_mixed_dev_.addr, d_sh_scalar_logit_.addr);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        SoftmaxTopK8PC stpc{};
        stpc.logits_ptr     = d_router_logits_.addr;
        stpc.router_out_ptr = hc_router_out_.addr;
        if (moe_mode_ == MoeExecMode::HybridSplitCache) {
            stpc.cache_map_ptr  = rb_cache_map_.addr + static_cast<uint64_t>(l) * 256ull * sizeof(int32_t);
            stpc.layer_meta_ptr = rb_layer_cache_meta_.addr + static_cast<uint64_t>(l) * sizeof(LayerCacheMeta);
            stpc.moe_table_ptr  = d_moe_table_.addr;
            stpc.mixed_hc_ptr   = hc_mixed_.addr;
            stpc.flags          = 0u;
        } else if (moe_mode_ == MoeExecMode::CpuAvx2Only) {
            stpc.cache_map_ptr  = 0;
            stpc.layer_meta_ptr = 0;
            stpc.moe_table_ptr  = 0;
            stpc.mixed_hc_ptr   = hc_mixed_.addr;
            stpc.flags          = 2u;
        } else {
            stpc.cache_map_ptr  = 0;
            stpc.layer_meta_ptr = 0;
            stpc.moe_table_ptr  = 0;
            stpc.mixed_hc_ptr   = 0;
            stpc.flags          = 0u;
        }
        stpc.mixed_dev_ptr = d_mixed_dev_.addr;
        stpc.n_expert      = cfg_.n_expert;
        stpc.k_used        = cfg_.n_expert_used;
        stpc.hidden_n      = N;
        vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.softmax_topk8.pipeline);
        vkCmdPushConstants(cmd_a, pipes_.softmax_topk8.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(stpc), &stpc);
        vkCmdDispatch(cmd_a, 1, 1, 1);

        SiluMulPC sm0{};
        sm0.a_ptr   = d_sh_gate_.addr;
        sm0.b_ptr   = d_sh_up_.addr;
        sm0.c_ptr   = 0;
        sm0.d_ptr   = 0;
        sm0.out_ptr = d_sh_gate_.addr;
        sm0.N       = cfg_.n_ff_shexp;
        sm0.mode    = 0u;
        vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.silu_mul.pipeline);
        vkCmdPushConstants(cmd_a, pipes_.silu_mul.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sm0), &sm0);
        vkCmdDispatch(cmd_a, div_ceil(cfg_.n_ff_shexp, 128u), 1, 1);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        cmd_gemv(cmd_a, lw.ffn_down_shexp, cfg_.n_ff_shexp, N, d_sh_gate_.addr, d_sh_out_.addr);
        ctx_->cmd_barrier_compute_to_host(cmd_a);

        const uint32_t dq1 = q_cur++;
        tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dq1);
        q_spans[n_spans++] = {dq0, dq1, false};

        vk_check(vkEndCommandBuffer(cmd_a), "vkEndCommandBuffer(batch_a)");
        const auto tw0 = clk::now();
        const uint64_t wait_tval = pending_gpu_moe ? pending_transfer_wait : 0ull;
        const uint64_t done_a = ctx_->submit_compute_async(
            cmd_a,
            ctx_->transfer_timeline_sem(),
            wait_tval,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        ctx_->wait_compute(done_a);
        const auto tw1 = clk::now();
        gpu_wall_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        if (pending_gpu_moe) {
            expert_cache_->mark_hits_compute_fence(pending_moe_layer, pending_moe_plan, done_a);
            pending_gpu_moe = false;
            pending_transfer_wait = 0;
        }
        if (active_cmd_b_val > 0) {
            ctx_->wait_compute(active_cmd_b_val);
            active_cmd_b_val = 0;
        }

        // Read RouterReadback from HostCached RAM
        RouterReadback rb{};
        std::memcpy(&rb, hc_router_out_.mapped, sizeof(rb));

        // Plan GPU hits vs CPU misses according to active MoeExecMode
        ExpertLookupPlan plan{};
        if (moe_mode_ == MoeExecMode::ForceGpuStream) {
            plan = expert_cache_->stream_all_to_scratch_async(
                l, *lw.ffn_gate_exps, *lw.ffn_up_exps, *lw.ffn_down_exps,
                rb.top_ids, rb.top_weights, last_scratch_compute_val_);
        } else if (moe_mode_ == MoeExecMode::CpuAvx2Only) {
            plan.miss_count = cfg_.n_expert_used;
            for (uint32_t k = 0; k < cfg_.n_expert_used; ++k) {
                plan.misses[k] = {rb.top_ids[k], rb.top_weights[k], -1};
            }
        } else {
            plan = expert_cache_->lookup_and_plan(l, rb.top_ids, rb.top_weights, true);
            if (plan.hit_count != rb.hit_count || plan.miss_count != rb.miss_count) {
                throw std::runtime_error("VkQwen4Model: GPU cache map mismatch on layer " + std::to_string(l));
            }
        }

        tok_hits += plan.hit_count;
        tok_misses += plan.miss_count;
        for (uint32_t m = 0; m < plan.miss_count; ++m) {
            if (plan.misses[m].promo_slot >= 0) ++tok_promos;
        }

        if (moe_mode_ == MoeExecMode::HybridSplitCache && plan.miss_count == 0) {
            // Defer zero-miss GPU MoE to fuse into the start of Layer l+1 cmd_a (or final batch)
            pending_gpu_moe = true;
            pending_moe_layer = l;
            pending_moe_plan = plan;
            pending_transfer_wait = plan.max_ready_transfer_val;
            prev_has_gpu = true;
            prev_has_cpu = false;
        } else {
            if (plan.hit_count > 0) {
                VkDeviceAddress table_addr = d_moe_table_.addr;
                if (moe_mode_ == MoeExecMode::ForceGpuStream) {
                    GpuMoeTable tbl{};
                    tbl.count = plan.hit_count;
                    for (uint32_t h = 0; h < plan.hit_count; ++h) {
                        tbl.gate_ptrs[h] = plan.hits[h].gate_addr;
                        tbl.up_ptrs[h]   = plan.hits[h].up_addr;
                        tbl.down_ptrs[h] = plan.hits[h].down_addr;
                        tbl.weights[h]   = plan.hits[h].weight;
                    }
                    std::memcpy(rb_moe_table_.mapped, &tbl, sizeof(tbl));
                    table_addr = rb_moe_table_.addr;
                }

                vk_check(vkResetCommandBuffer(cmd_b, 0), "vkResetCommandBuffer(batch_b)");
                VkCommandBufferBeginInfo cbbi_b{};
                cbbi_b.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                cbbi_b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vk_check(vkBeginCommandBuffer(cmd_b, &cbbi_b), "vkBeginCommandBuffer(batch_b)");

                const uint32_t mq0 = q_cur++;
                tpool.write(cmd_b, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq0);
                record_iq_moe(cmd_b, l, table_addr, plan.hit_count);
                ctx_->cmd_barrier_compute_to_compute(cmd_b);
                const uint32_t mq1 = q_cur++;
                tpool.write(cmd_b, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq1);
                q_spans[n_spans++] = {mq0, mq1, true};

                vk_check(vkEndCommandBuffer(cmd_b), "vkEndCommandBuffer(batch_b)");

                const uint64_t done_b = ctx_->submit_compute_async(
                    cmd_b,
                    ctx_->transfer_timeline_sem(),
                    plan.max_ready_transfer_val,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
                active_cmd_b_val = done_b;

                if (moe_mode_ == MoeExecMode::ForceGpuStream) {
                    last_scratch_compute_val_ = done_b;
                } else {
                    expert_cache_->mark_hits_compute_fence(l, plan, done_b);
                }
            }

            if (plan.miss_count > 0) {
                const auto tm0 = clk::now();
                uint32_t miss_ids[8] = {};
                float miss_weights[8] = {};
                for (uint32_t m = 0; m < plan.miss_count; ++m) {
                    miss_ids[m] = plan.misses[m].expert_id;
                    miss_weights[m] = plan.misses[m].weight;
                }
                cpu_pool_->run_experts(
                    *lw.ffn_gate_exps, *lw.ffn_up_exps, *lw.ffn_down_exps,
                    miss_ids, miss_weights, plan.miss_count,
                    static_cast<const float*>(hc_mixed_.mapped),
                    h_routed_sum_.data());
                std::memcpy(rb_routed_sum_.mapped, h_routed_sum_.data(), N * sizeof(float));
                const auto tm1 = clk::now();
                cpu_moe_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            }

            if (moe_mode_ == MoeExecMode::HybridSplitCache) {
                expert_cache_->promote_planned_async(
                    l, plan, *lw.ffn_gate_exps, *lw.ffn_up_exps, *lw.ffn_down_exps);
            }

            prev_has_gpu = (plan.hit_count > 0);
            prev_has_cpu = (plan.miss_count > 0);
        }

        if (trace && (l == 0 || l == 1 || l == 3 || l == cfg_.n_trunk_layers - 1)) {
            std::printf("[vk-trace pos=%u L=%u (%s)] hits=%u misses=%u top0=%u(%.4f)\n",
                        pos_, l, lw.is_recurrent ? "GDN" : "QSA",
                        plan.hit_count, plan.miss_count, rb.top_ids[0], rb.top_weights[0]);
        }
    }

    // Final batch: optional Layer 39 zero-miss MoE + post-MoE merge + optional output_hc + output.weight
    vk_check(vkResetCommandBuffer(cmd_a, 0), "vkResetCommandBuffer(final_batch)");
    {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd_a, &cbbi), "vkBeginCommandBuffer(final_batch)");

        if (pending_gpu_moe) {
            const uint32_t mq0 = q_cur++;
            tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq0);
            record_iq_moe(cmd_a, pending_moe_layer, d_moe_table_.addr, pending_moe_plan.hit_count);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
            const uint32_t mq1 = q_cur++;
            tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq1);
            q_spans[n_spans++] = {mq0, mq1, true};
        }

        const uint32_t dq0 = q_cur++;
        tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dq0);

        if (!pending_gpu_moe) {
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
        }
        cmd_split_moe_merge(cmd_a, prev_has_gpu, prev_has_cpu);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        cmd_hc_write(cmd_a, d_R_.addr, d_block_out_.addr, inject_addr);

        if (compute_logits && logits_out != nullptr) {
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
            cmd_hc_read(cmd_a, d_R_.addr, output_hc_norm_, output_hc_down_, output_hc_up_,
                        false, d_final_hidden_.addr);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
            cmd_gemv(cmd_a, output_, N, cfg_.vocab_size, d_final_hidden_.addr, d_logits_.addr);
            {
                VkMemoryBarrier2 mb{};
                mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
                mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                VkDependencyInfo dep{};
                dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(cmd_a, &dep);
            }
            {
                VkBufferCopy copy_lg{};
                copy_lg.srcOffset = d_logits_.buffer_offset;
                copy_lg.dstOffset = hc_logits_.buffer_offset;
                copy_lg.size = static_cast<uint64_t>(cfg_.vocab_size) * sizeof(float);
                vkCmdCopyBuffer(cmd_a, d_logits_.buffer, hc_logits_.buffer, 1, &copy_lg);
            }
            ctx_->cmd_barrier_transfer_to_host(cmd_a);
        } else {
            ctx_->cmd_barrier_compute_to_host(cmd_a);
        }

        const uint32_t dq1 = q_cur++;
        tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dq1);
        q_spans[n_spans++] = {dq0, dq1, false};

        vk_check(vkEndCommandBuffer(cmd_a), "vkEndCommandBuffer(final_batch)");
    }

    {
        const auto tw0 = clk::now();
        const uint64_t wait_tval = pending_gpu_moe ? pending_transfer_wait : 0ull;
        const uint64_t done_a = ctx_->submit_compute_async(
            cmd_a,
            ctx_->transfer_timeline_sem(),
            wait_tval,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        ctx_->wait_compute(done_a);
        const auto tw1 = clk::now();
        gpu_wall_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        if (pending_gpu_moe) {
            expert_cache_->mark_hits_compute_fence(pending_moe_layer, pending_moe_plan, done_a);
        }
        if (active_cmd_b_val > 0) {
            ctx_->wait_compute(active_cmd_b_val);
            active_cmd_b_val = 0;
        }
    }

    if (q_cur > 0) {
        const auto ticks = tpool.read_ticks(0, q_cur);
        for (uint32_t s = 0; s < n_spans; ++s) {
            const uint64_t t0 = ticks[q_spans[s].q0];
            const uint64_t t1 = ticks[q_spans[s].q1];
            if (t1 >= t0) {
                const double ms = tpool.ticks_to_ms(t1 - t0);
                if (q_spans[s].is_moe) gpu_moe_ms += ms;
                else gpu_dense_ms += ms;
            }
        }
    }

    if (compute_logits && logits_out != nullptr) {
        logits_out->resize(cfg_.vocab_size);
        std::memcpy(logits_out->data(), hc_logits_.mapped,
                    static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }

    pos_ += 1;

    if (timings_out != nullptr) {
        const auto t_total1 = clk::now();
        const double total_ms = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();
        timings_out->host_embed_ple_ms = host_embed_ms;
        timings_out->gpu_dense_ms      = gpu_dense_ms;
        timings_out->gpu_moe_ms        = gpu_moe_ms;
        timings_out->cpu_moe_ms        = cpu_moe_ms;
        timings_out->sync_overhead_ms  = std::max(0.0, total_ms - host_embed_ms - gpu_dense_ms - gpu_moe_ms - cpu_moe_ms);
        timings_out->gpu_wall_ms       = gpu_wall_ms;
        timings_out->total_ms          = total_ms;
        timings_out->moe_hits          = tok_hits;
        timings_out->moe_misses        = tok_misses;
        timings_out->moe_promotions    = tok_promos;
    }
}

bool VkQwen4Model::verify_synthetic_8k_qsa(bool trace) {
    if (max_seq_len_ < 8196u) {
        throw std::runtime_error("verify_synthetic_8k_qsa requires max_seq_len >= 8196");
    }

    reset_state();
    ensure_kv_capacity(8196u);

    const uint32_t NKV = cfg_.n_head_kv;
    const uint32_t NH  = cfg_.n_head;
    const uint32_t HD  = cfg_.head_dim;
    const uint32_t VD  = cfg_.v_head_dim;
    const uint32_t IDH = cfg_.idx_n_head;
    const uint32_t IDD = cfg_.idx_dim;
    const uint32_t NG  = HD / kKvQ8Group;

    const uint64_t page_q_elems = static_cast<uint64_t>(kKvPageTokens) * NKV * HD;
    const uint64_t page_s_elems = static_cast<uint64_t>(kKvPageTokens) * NKV * NG;
    const uint64_t page_i_elems = static_cast<uint64_t>(kKvPageTokens / cfg_.idx_block) * IDD;

    // Generate 2 full pages + 4 tokens of Page 2 deterministic int8 K/V + FP16 scales + idx_pooled
    auto fill_pattern = [](uint32_t seed_init, uint32_t count, std::vector<int8_t>& kq, std::vector<int8_t>& vq,
                           std::vector<uint16_t>& ks, std::vector<uint16_t>& vs, std::vector<float>& idx_p,
                           uint32_t n_idx_blocks) {
        uint32_t rng = seed_init;
        auto next_u32 = [&]() -> uint32_t {
            rng ^= rng << 13u;
            rng ^= rng >> 17u;
            rng ^= rng << 5u;
            return rng;
        };
        for (size_t i = 0; i < kq.size(); ++i) {
            kq[i] = static_cast<int8_t>(static_cast<int32_t>(next_u32() % 201u) - 100);
            vq[i] = static_cast<int8_t>(static_cast<int32_t>(next_u32() % 201u) - 100);
        }
        for (size_t i = 0; i < ks.size(); ++i) {
            ks[i] = static_cast<uint16_t>(0x3400u + (next_u32() & 0x03FFu)); // positive FP16 amax values
            vs[i] = static_cast<uint16_t>(0x3400u + (next_u32() & 0x03FFu));
        }
        (void)count;
        for (uint32_t b = 0; b < n_idx_blocks; ++b) {
            for (uint32_t d = 0; d < 128u; ++d) {
                const float val = (static_cast<int32_t>(next_u32() % 2001u) - 1000) * 0.0001f;
                idx_p[static_cast<size_t>(b) * 128u + d] = val;
            }
        }
    };

    std::vector<std::vector<int8_t>> h_kq(3), h_vq(3);
    std::vector<std::vector<uint16_t>> h_ks(3), h_vs(3);
    std::vector<std::vector<float>> h_ip(3);
    for (uint32_t pg = 0; pg < 3u; ++pg) {
        h_kq[pg].resize(page_q_elems);
        h_vq[pg].resize(page_q_elems);
        h_ks[pg].resize(page_s_elems);
        h_vs[pg].resize(page_s_elems);
        h_ip[pg].resize(page_i_elems);
        fill_pattern(0x13572468u + pg * 777u, kKvPageTokens, h_kq[pg], h_vq[pg], h_ks[pg], h_vs[pg], h_ip[pg],
                     kKvPageTokens / cfg_.idx_block);
    }

    // Upload synthetic pages into every QSA layer
    const uint64_t kq_bytes  = page_q_elems;
    const uint64_t vq_bytes  = page_q_elems;
    const uint64_t ks_bytes  = page_s_elems * sizeof(uint16_t);
    const uint64_t vs_bytes  = page_s_elems * sizeof(uint16_t);
    const uint64_t idx_bytes = page_i_elems * sizeof(float);
    const uint64_t per_layer = kq_bytes + vq_bytes + ks_bytes + vs_bytes + idx_bytes;

    uint32_t ref_qsa_layer = UINT32_MAX;
    uint32_t qsa_idx = 0;
    for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
        if (layers_[l].is_recurrent) continue;
        if (ref_qsa_layer == UINT32_MAX) ref_qsa_layer = l;

        for (uint32_t pg = 0; pg < 3u; ++pg) {
            const GpuTensor& slab = kv_page_slabs_[pg];
            uint64_t off = static_cast<uint64_t>(qsa_idx) * per_layer;
            auto make_view = [&](uint64_t bytes) {
                GpuTensor v;
                v.addr = slab.addr + off;
                v.bytes = bytes;
                v.buffer = slab.buffer;
                v.buffer_offset = off;
                v.pool = MemoryPoolKind::DeviceLocal;
                off += bytes;
                return v;
            };
            GpuTensor tkq = make_view(kq_bytes);
            GpuTensor tvq = make_view(vq_bytes);
            GpuTensor tks = make_view(ks_bytes);
            GpuTensor tvs = make_view(vs_bytes);
            GpuTensor tip = make_view(idx_bytes);

            alloc_->upload_to_device(tkq, h_kq[pg].data(), kq_bytes);
            alloc_->upload_to_device(tvq, h_vq[pg].data(), vq_bytes);
            alloc_->upload_to_device(tks, h_ks[pg].data(), ks_bytes);
            alloc_->upload_to_device(tvs, h_vs[pg].data(), vs_bytes);
            alloc_->upload_to_device(tip, h_ip[pg].data(), idx_bytes);
        }
        ++qsa_idx;
    }

    // Build deterministic queries for Layer `ref_qsa_layer`
    std::vector<float> q_idx_cur(static_cast<size_t>(IDH) * IDD);
    std::vector<float> q_cur(static_cast<size_t>(NH) * HD);
    std::vector<float> q_full(static_cast<size_t>(NH) * 2u * HD, 0.0f);
    for (size_t i = 0; i < q_idx_cur.size(); ++i) q_idx_cur[i] = 0.08f * std::sin(static_cast<float>(i) * 0.13f + 1.0f);
    for (size_t i = 0; i < q_cur.size(); ++i)     q_cur[i]     = 0.05f * std::cos(static_cast<float>(i) * 0.07f + 0.5f);
    for (uint32_t h = 0; h < NH; ++h) {
        for (uint32_t d = 0; d < HD; ++d) {
            q_full[static_cast<size_t>(h) * 2u * HD + HD + d] =
                0.2f * std::sin(static_cast<float>(h * 31u + d) * 0.05f);
        }
    }
    alloc_->upload_to_device(d_idx_q_cur_, q_idx_cur.data(), q_idx_cur.size() * sizeof(float));
    alloc_->upload_to_device(d_qsa_q_cur_, q_cur.data(), q_cur.size() * sizeof(float));
    alloc_->upload_to_device(d_qsa_q_full_, q_full.data(), q_full.size() * sizeof(float));

    auto run_sparse_oracle_at_pos = [&](uint32_t test_pos) -> bool {
        const VkLayerWeights& lw = layers_[ref_qsa_layer];
        const VkLayerState& st = states_[ref_qsa_layer];
        const uint32_t n_bid = (test_pos + 1u) >> 2u;

        VkCommandBuffer cmd = cmd_state_->cmd_a;
        vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(smoke8k_oracle)");
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(smoke8k_oracle)");

        QsaIndexPC ip{};
        ip.q_raw_ptr         = d_idx_q_raw_.addr;
        ip.k_raw_ptr         = d_idx_k_raw_.addr;
        ip.q_norm_ptr        = lw.indexer_q_norm.addr;
        ip.k_norm_ptr        = lw.indexer_k_norm.addr;
        ip.q_cur_ptr         = d_idx_q_cur_.addr;
        ip.tail_ptr          = st.qsa_idx_tail.addr;
        ip.dead_ptr          = st.qsa_idx_dead.addr;
        ip.page_table_ptr    = st.rb_kv_page_table.addr;
        ip.rope_inv_freq_ptr = d_rope_inv_freq_.addr;
        ip.scores_ptr        = d_idx_scores_.addr;
        ip.sel_blocks_ptr    = d_idx_sel_blocks_.addr;
        ip.pos               = test_pos;
        ip.n_tok             = 1u;
        ip.max_blocks        = static_cast<uint32_t>(d_idx_scores_.bytes / sizeof(float));
        ip.mode              = 1u;
        ip.eps               = cfg_.rms_eps;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_index.pipeline);
        vkCmdPushConstants(cmd, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
        vkCmdDispatch(cmd, div_ceil(n_bid, 4u), 1, 1);
        ctx_->cmd_barrier_compute_to_compute(cmd);

        ip.mode = 2u;
        vkCmdPushConstants(cmd, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
        vkCmdDispatch(cmd, 1, 1, 1);
        ctx_->cmd_barrier_compute_to_compute(cmd);

        QsaDecodePC qp{};
        qp.q_full_ptr        = d_qsa_q_full_.addr;
        qp.k_cur_ptr         = d_qsa_k_cur_.addr;
        qp.v_cur_ptr         = d_qsa_v_cur_.addr;
        qp.q_norm_ptr        = lw.attn_q_norm.addr;
        qp.k_norm_ptr        = lw.attn_k_norm.addr;
        qp.q_cur_ptr         = d_qsa_q_cur_.addr;
        qp.page_table_ptr    = st.rb_kv_page_table.addr;
        qp.rope_inv_freq_ptr = d_rope_inv_freq_.addr;
        qp.sel_blocks_ptr    = d_idx_sel_blocks_.addr;
        qp.attn_out_ptr      = d_qsa_attn_out_.addr;
        qp.pos               = test_pos;
        qp.mode              = 1u;
        qp.eps               = cfg_.rms_eps;
        qp.use_sparse        = 1u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_decode.pipeline);
        vkCmdPushConstants(cmd, pipes_.qsa_decode.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp), &qp);
        vkCmdDispatch(cmd, NH, 1, 1);

        {
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);
        }
        VkBufferCopy c_sel{d_idx_sel_blocks_.buffer_offset, hc_logits_.buffer_offset, kMaxSparseBlocks * sizeof(uint32_t)};
        vkCmdCopyBuffer(cmd, d_idx_sel_blocks_.buffer, hc_logits_.buffer, 1, &c_sel);
        VkBufferCopy c_att{d_qsa_attn_out_.buffer_offset, hc_logits_.buffer_offset + 4096ull,
                           static_cast<uint64_t>(NH) * VD * sizeof(float)};
        vkCmdCopyBuffer(cmd, d_qsa_attn_out_.buffer, hc_logits_.buffer, 1, &c_att);
        ctx_->cmd_barrier_transfer_to_host(cmd);
        vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(smoke8k_oracle)");
        ctx_->submit_and_wait(cmd);

        const uint32_t* gpu_blocks = static_cast<const uint32_t*>(hc_logits_.mapped);
        const float* gpu_attn = reinterpret_cast<const float*>(static_cast<const uint8_t*>(hc_logits_.mapped) + 4096);

        // CPU oracle for top-512 block selection
        std::vector<std::pair<float, uint32_t>> bscores(n_bid);
        for (uint32_t b = 0; b < n_bid; ++b) {
            const uint32_t pg = b >> 10u;
            const uint32_t bi = b & 1023u;
            const float* kp = h_ip[pg].data() + static_cast<size_t>(bi) * IDD;
            float sc = 0.0f;
            for (uint32_t h = 0; h < IDH; ++h) {
                const float* qp_h = q_idx_cur.data() + static_cast<size_t>(h) * IDD;
                float d = 0.0f;
                for (uint32_t i = 0; i < IDD; ++i) d += kp[i] * qp_h[i];
                if (d > 0.0f) sc += d;
            }
            bscores[b] = {sc, b};
        }
        std::partial_sort(bscores.begin(), bscores.begin() + kMaxSparseBlocks, bscores.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        std::vector<uint32_t> cpu_blocks(kMaxSparseBlocks);
        for (uint32_t i = 0; i < kMaxSparseBlocks; ++i) cpu_blocks[i] = bscores[i].second;
        std::sort(cpu_blocks.begin(), cpu_blocks.end());

        uint32_t exact_matches = 0;
        for (uint32_t i = 0; i < kMaxSparseBlocks; ++i) {
            if (gpu_blocks[i] == cpu_blocks[i]) ++exact_matches;
        }

        // CPU oracle for sparse int8 GQA attention
        std::vector<uint32_t> sel_toks;
        sel_toks.reserve(kMaxSparseBlocks * 4u + 3u);
        for (uint32_t b : cpu_blocks) {
            for (uint32_t sub = 0; sub < 4u; ++sub) sel_toks.push_back(b * 4u + sub);
        }
        for (uint32_t t = n_bid * 4u; t <= test_pos; ++t) sel_toks.push_back(t);

        float max_attn_err = 0.0f;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        for (uint32_t qh = 0; qh < NH; ++qh) {
            const uint32_t kh = qh >> 3u;
            const float* qv = q_cur.data() + static_cast<size_t>(qh) * HD;
            std::vector<double> sc(sel_toks.size());
            double max_s = -1e38;
            for (size_t si = 0; si < sel_toks.size(); ++si) {
                const uint32_t t = sel_toks[si];
                const uint32_t pg = t >> 12u;
                const uint32_t pi = t & 4095u;
                const uint64_t q_off = (static_cast<uint64_t>(pi) * NKV + kh) * HD;
                const uint64_t s_off = (static_cast<uint64_t>(pi) * NKV + kh) * NG;
                double dot = 0.0;
                for (uint32_t d = 0; d < HD; ++d) {
                    const float ks = fp16_to_fp32(h_ks[pg][s_off + (d / kKvQ8Group)]) * (1.0f / 127.0f);
                    const float kv = static_cast<float>(h_kq[pg][q_off + d]) * ks;
                    dot += static_cast<double>(qv[d]) * static_cast<double>(kv);
                }
                sc[si] = dot * static_cast<double>(attn_scale);
                if (sc[si] > max_s) max_s = sc[si];
            }
            double sum_e = 0.0;
            for (size_t si = 0; si < sel_toks.size(); ++si) {
                sc[si] = std::exp(sc[si] - max_s);
                sum_e += sc[si];
            }
            std::vector<double> acc(VD, 0.0);
            for (size_t si = 0; si < sel_toks.size(); ++si) {
                const double w = sc[si] / sum_e;
                const uint32_t t = sel_toks[si];
                const uint32_t pg = t >> 12u;
                const uint32_t pi = t & 4095u;
                const uint64_t q_off = (static_cast<uint64_t>(pi) * NKV + kh) * VD;
                const uint64_t s_off = (static_cast<uint64_t>(pi) * NKV + kh) * NG;
                for (uint32_t d = 0; d < VD; ++d) {
                    const float vs = fp16_to_fp32(h_vs[pg][s_off + (d / kKvQ8Group)]) * (1.0f / 127.0f);
                    const float vv = static_cast<float>(h_vq[pg][q_off + d]) * vs;
                    acc[d] += w * static_cast<double>(vv);
                }
            }
            for (uint32_t d = 0; d < VD; ++d) {
                const float g = 1.0f / (1.0f + std::exp(-q_full[static_cast<size_t>(qh) * 2u * HD + HD + d]));
                const float cpu_o = static_cast<float>(acc[d]) * g;
                const float err = std::fabs(gpu_attn[static_cast<size_t>(qh) * VD + d] - cpu_o);
                if (err > max_attn_err) max_attn_err = err;
            }
        }

        const bool ok = (exact_matches == kMaxSparseBlocks) && (max_attn_err < 1e-4f);
        std::printf("  [8K-QSA Oracle pos=%u n_bid=%u tail=%u] top512_match=%u/512 | sparse_gqa max_err=%.2e -> %s\n",
                    test_pos, n_bid, (test_pos + 1u) & 3u, exact_matches, max_attn_err, ok ? "PASS" : "FAIL");
        return ok;
    };

    const bool ok0 = run_sparse_oracle_at_pos(8191u);
    const bool ok1 = run_sparse_oracle_at_pos(8193u);

    // Run 4 full 40-layer forward steps across the 8K page boundary (pos = 8191 -> 8192 -> 8193 -> 8194)
    pos_ = 8191u;
    prev_tokens_[0] = 760;
    prev_tokens_[1] = 6511;
    std::vector<float> logits;
    const int32_t step_toks[4] = {314, 9338, 369, 11751};
    double step_ms_sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        VkForwardTimings t{};
        forward_token(step_toks[i], (i == 3), (i == 3) ? &logits : nullptr, &t, trace && (i == 0));
        step_ms_sum += t.total_ms;
    }

    bool finite_ok = (logits.size() == cfg_.vocab_size);
    float max_abs_logit = 0.0f;
    for (float v : logits) {
        if (!std::isfinite(v)) {
            finite_ok = false;
            break;
        }
        max_abs_logit = std::max(max_abs_logit, std::fabs(v));
    }
    const bool nonzero_ok = (max_abs_logit > 0.1f);
    std::printf("  [8K-QSA 40-Layer Steps pos=8191..8194] avg=%.2f ms/tok | kv_pages=%u | logits_finite=%s max_abs=%.2f -> %s\n",
                step_ms_sum / 4.0, allocated_kv_pages_, finite_ok ? "YES" : "NO", max_abs_logit,
                (finite_ok && nonzero_ok) ? "PASS" : "FAIL");

    reset_state();
    return ok0 && ok1 && finite_ok && nonzero_ok;
}

void VkQwen4Model::ensure_prefill_buffers() {
    if (prefill_ready_) return;
    if (!ctx_->has_cooperative_matrix() || pipes_.coop_gemm.pipeline == VK_NULL_HANDLE) {
        throw std::runtime_error("VkQwen4Model::forward_prefill requires VK_KHR_cooperative_matrix (16x16x16 F16->F32)");
    }

    const uint32_t N = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const uint32_t LR = cfg_.hc_lr;
    const uint32_t D = cfg_.hc_dim;
    constexpr uint64_t kMiB = 1024ull * 1024ull;

    uint64_t cur = 0;
    auto sub = [&](uint64_t bytes) -> uint64_t {
        const uint64_t off = cur;
        cur += align_up_256_u64(bytes);
        return off;
    };

    const uint64_t off_w_f16       = sub(16ull * kMiB);
    const uint64_t off_R           = sub(static_cast<uint64_t>(kPrefillChunk) * D * sizeof(float));
    const uint64_t off_xn          = sub(static_cast<uint64_t>(kPrefillChunk) * D * sizeof(float));
    const uint64_t off_xn_f16      = sub(static_cast<uint64_t>(kPrefillChunk) * D * sizeof(uint16_t));
    const uint64_t off_hc_gate_raw = sub(static_cast<uint64_t>(kPrefillChunk) * D * sizeof(float));
    const uint64_t off_hc_down     = sub(static_cast<uint64_t>(kPrefillChunk) * (LR + HC) * sizeof(float));
    const uint64_t off_hc_lo       = sub(static_cast<uint64_t>(kPrefillChunk) * LR * sizeof(float));
    const uint64_t off_hc_lo_f16   = sub(static_cast<uint64_t>(kPrefillChunk) * LR * sizeof(uint16_t));
    const uint64_t off_mixed       = sub(static_cast<uint64_t>(kPrefillChunk) * N * sizeof(float));
    const uint64_t off_mixed_f16   = sub(static_cast<uint64_t>(kPrefillChunk) * N * sizeof(uint16_t));
    const uint64_t off_block_out   = sub(static_cast<uint64_t>(kPrefillChunk) * N * sizeof(float));
    const uint64_t off_work_pool   = sub(kPfWorkPoolBytes);

    pf_slab_ = alloc_->alloc_dedicated_slab(cur, GgmlType::I8);
    const VkDeviceAddress base = pf_slab_.addr;

    pf_w_f16_addr_       = base + off_w_f16;
    pf_R_addr_           = base + off_R;
    pf_xn_addr_          = base + off_xn;
    pf_xn_f16_addr_      = base + off_xn_f16;
    pf_hc_gate_raw_addr_ = base + off_hc_gate_raw;
    pf_hc_down_addr_     = base + off_hc_down;
    pf_hc_lo_addr_       = base + off_hc_lo;
    pf_hc_lo_f16_addr_   = base + off_hc_lo_f16;
    pf_mixed_addr_       = base + off_mixed;
    pf_mixed_f16_addr_   = base + off_mixed_f16;
    pf_block_out_addr_   = base + off_block_out;
    pf_work_pool_addr_   = base + off_work_pool;
    pf_R_buf_            = pf_slab_.buffer;
    pf_R_buf_off_        = pf_slab_.buffer_offset + off_R;

    const uint64_t scatter_stride = align_up_256_u64(static_cast<uint64_t>(kPrefillChunk) * sizeof(TokScatterEntry));
    rb_pf_init_R_      = alloc_->alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(kPrefillChunk) * D * sizeof(float), GgmlType::F32);
    rb_pf_ple_emb_     = alloc_->alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(kPrefillChunk) * N * sizeof(float), GgmlType::F32);
    rb_pf_cpu_out_     = alloc_->alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(kPrefillChunk) * N * sizeof(float), GgmlType::F32);
    rb_pf_mb_ptrs_     = alloc_->alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(kMaxPrefillMicroBatches) * 256ull, GgmlType::I8);
    rb_pf_mb_toks_     = alloc_->alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(kPrefillChunk) * 8ull * sizeof(uint32_t), GgmlType::I32);
    rb_pf_mb_scatter_  = alloc_->alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(kMaxPrefillMicroBatches) * scatter_stride, GgmlType::I8);
    hc_pf_router_      = alloc_->alloc(MemoryPoolKind::HostCached, static_cast<uint64_t>(kPrefillChunk) * sizeof(RouterReadback), GgmlType::I8);
    hc_pf_mixed_       = alloc_->alloc(MemoryPoolKind::HostCached, static_cast<uint64_t>(kPrefillChunk) * N * sizeof(float), GgmlType::F32);

    prefill_ready_ = true;
}

void VkQwen4Model::cmd_f32_to_f16(
    VkCommandBuffer cmd,
    VkDeviceAddress src_f32,
    VkDeviceAddress dst_f16,
    uint32_t count) const {
    if (count == 0) return;
    F32ToF16PC pc{};
    pc.src_ptr = src_f32;
    pc.dst_ptr = dst_f16;
    pc.count   = count;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.f32_to_f16.pipeline);
    vkCmdPushConstants(cmd, pipes_.f32_to_f16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, div_ceil(count, 128u), 1, 1);
}

void VkQwen4Model::cmd_coop_proj(
    VkCommandBuffer cmd,
    const GpuTensor& w,
    VkDeviceAddress a_f16,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    VkDeviceAddress c_f32) const {
    const uint32_t raw_rows = static_cast<uint32_t>((16ull * 1024ull * 1024ull) / (static_cast<uint64_t>(K) * 2ull));
    const uint32_t tile_rows = std::max<uint32_t>(64u, raw_rows & ~63u);

    for (uint32_t row_start = 0; row_start < N; row_start += tile_rows) {
        const uint32_t n_tile = std::min(tile_rows, N - row_start);

        DequantDensePC dpc{};
        dpc.src_ptr     = w.addr;
        dpc.dst_f16_ptr = pf_w_f16_addr_;
        dpc.K           = K;
        dpc.N_tile      = n_tile;
        dpc.row_start   = row_start;
        dpc.qtype       = static_cast<uint32_t>(w.type);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.dequant_dense_f16.pipeline);
        vkCmdPushConstants(cmd, pipes_.dequant_dense_f16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
        vkCmdDispatch(cmd, div_ceil(n_tile, 4u), 1, 1);
        ctx_->cmd_barrier_compute_to_compute(cmd);

        CoopGemmPC cpc{};
        cpc.a_ptr = a_f16;
        cpc.b_ptr = pf_w_f16_addr_;
        cpc.c_ptr = c_f32 + static_cast<uint64_t>(row_start) * sizeof(float);
        cpc.M     = M;
        cpc.N     = n_tile;
        cpc.K     = K;
        cpc.lda   = K;
        cpc.ldb   = K;
        cpc.ldc   = N;
        cpc.flags = 0u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.coop_gemm.pipeline);
        vkCmdPushConstants(cmd, pipes_.coop_gemm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
        vkCmdDispatch(cmd, div_ceil(n_tile, 64u), div_ceil(M, 32u), 1);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    }
}

void VkQwen4Model::cmd_hc_read_batch(
    VkCommandBuffer cmd,
    uint32_t B,
    VkDeviceAddress r_addr,
    const GpuTensor& w_norm,
    const GpuTensor& w_down,
    const GpuTensor& w_up,
    bool has_inject,
    VkDeviceAddress mixed_out_f32,
    VkDeviceAddress mixed_out_f16) const {
    const uint32_t N = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const uint32_t LR = cfg_.hc_lr;
    const uint32_t D = cfg_.hc_dim;

    RmsNormPC rnpc{};
    rnpc.x_ptr = r_addr;
    rnpc.w_ptr = w_norm.addr;
    rnpc.y_ptr = pf_xn_addr_;
    rnpc.cols = N;
    rnpc.groups = HC;
    rnpc.eps = cfg_.rms_eps;
    rnpc.shared_weight = 0u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.rms_norm.pipeline);
    vkCmdPushConstants(cmd, pipes_.rms_norm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rnpc), &rnpc);
    vkCmdDispatch(cmd, HC, B, 1);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    cmd_f32_to_f16(cmd, pf_xn_addr_, pf_xn_f16_addr_, B * D);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    const uint32_t down_n = has_inject ? (LR + HC) : LR;
    cmd_coop_proj(cmd, w_down, pf_xn_f16_addr_, B, D, down_n, pf_hc_down_addr_);

    HcMixGatePC pc0{};
    pc0.a_ptr   = pf_hc_down_addr_;
    pc0.b_ptr   = 0;
    pc0.out_ptr = pf_hc_lo_addr_;
    pc0.N       = LR;
    pc0.HC      = HC;
    pc0.mode    = 0u;
    pc0.pad     = down_n;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_mix_gate.pipeline);
    vkCmdPushConstants(cmd, pipes_.hc_mix_gate.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc0), &pc0);
    vkCmdDispatch(cmd, div_ceil(LR, 128u), B, 1);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    cmd_f32_to_f16(cmd, pf_hc_lo_addr_, pf_hc_lo_f16_addr_, B * LR);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    cmd_coop_proj(cmd, w_up, pf_hc_lo_f16_addr_, B, LR, D, pf_hc_gate_raw_addr_);

    HcMixGatePC pc1{};
    pc1.a_ptr   = pf_xn_addr_;
    pc1.b_ptr   = pf_hc_gate_raw_addr_;
    pc1.out_ptr = mixed_out_f32;
    pc1.N       = N;
    pc1.HC      = HC;
    pc1.mode    = 1u;
    pc1.pad     = 0u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_mix_gate.pipeline);
    vkCmdPushConstants(cmd, pipes_.hc_mix_gate.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
    vkCmdDispatch(cmd, div_ceil(N, 128u), B, 1);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    if (mixed_out_f16 != 0) {
        cmd_f32_to_f16(cmd, mixed_out_f32, mixed_out_f16, B * N);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    }
}

void VkQwen4Model::cmd_hc_write_batch(
    VkCommandBuffer cmd,
    uint32_t B,
    VkDeviceAddress r_addr,
    VkDeviceAddress block_out,
    VkDeviceAddress inject_addr,
    uint32_t inject_stride) const {
    HcWritePC pc{};
    pc.r_ptr         = r_addr;
    pc.block_out_ptr = block_out;
    pc.inject_ptr    = inject_addr;
    pc.N             = cfg_.n_embd;
    pc.HC            = cfg_.hc;
    pc.pad0          = inject_stride;
    pc.pad1          = 0u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_write.pipeline);
    vkCmdPushConstants(cmd, pipes_.hc_write.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, div_ceil(cfg_.n_embd, 128u), B, 1);
}

void VkQwen4Model::cmd_split_moe_merge_batch(
    VkCommandBuffer cmd,
    uint32_t B,
    bool has_gpu,
    bool has_cpu) const {
    const VkDeviceAddress pf_sh_out      = pf_work_pool_addr_ + kPfShOutOff;
    const VkDeviceAddress pf_sh_scalar   = pf_work_pool_addr_ + kPfShScalarOff;
    const VkDeviceAddress pf_gpu_moe_sum = pf_work_pool_addr_ + kPfGpuMoeSumOff;

    SiluMulPC pc{};
    pc.a_ptr   = pf_gpu_moe_sum;
    pc.b_ptr   = rb_pf_cpu_out_.addr;
    pc.c_ptr   = pf_sh_out;
    pc.d_ptr   = pf_sh_scalar;
    pc.out_ptr = pf_block_out_addr_;
    pc.N       = cfg_.n_embd;
    pc.mode    = 2u | (has_gpu ? 0x10u : 0u) | (has_cpu ? 0x20u : 0u);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.silu_mul.pipeline);
    vkCmdPushConstants(cmd, pipes_.silu_mul.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, div_ceil(cfg_.n_embd, 128u), B, 1);
}

void VkQwen4Model::forward_prefill(
    const std::vector<int32_t>& token_ids,
    bool compute_last_logits,
    std::vector<float>* logits_out,
    VkPrefillTimings* timings_out,
    bool trace,
    std::vector<std::vector<float>>* row_logits) {
    if (timings_out != nullptr) *timings_out = VkPrefillTimings{};
    if (token_ids.empty()) return;

    if (token_ids.size() == 1u) {
        VkForwardTimings ft{};
        forward_token(token_ids[0], compute_last_logits, logits_out, &ft, trace);
        if (timings_out != nullptr) {
            timings_out->host_embed_ple_ms = ft.host_embed_ple_ms;
            timings_out->gpu_dense_ms      = ft.gpu_dense_ms;
            timings_out->gpu_moe_ms        = ft.gpu_moe_ms;
            timings_out->cpu_moe_ms        = ft.cpu_moe_ms;
            timings_out->sync_overhead_ms  = ft.sync_overhead_ms;
            timings_out->total_ms          = ft.total_ms;
            timings_out->tokens            = 1u;
            timings_out->chunks            = 1u;
            timings_out->moe_hits          = ft.moe_hits;
            timings_out->moe_misses        = ft.moe_misses;
            timings_out->moe_promotions    = ft.moe_promotions;
        }
        return;
    }

    using clk = std::chrono::steady_clock;
    const auto t_all0 = clk::now();

    const uint32_t total_toks = static_cast<uint32_t>(token_ids.size());
    if (pos_ + total_toks > max_seq_len_) {
        throw std::runtime_error("VkQwen4Model::forward_prefill exceeds max_seq_len");
    }

    ensure_prefill_buffers();
    ensure_kv_capacity(pos_ + total_toks);

    const uint32_t N  = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const uint32_t LR = cfg_.hc_lr;
    const uint32_t D  = cfg_.hc_dim;
    const uint32_t FFN = cfg_.n_ff;

    constexpr uint64_t kKiB = 1024ull;
    constexpr uint64_t kMiB = 1024ull * 1024ull;

    // Work pool overlay offsets (strictly <= 30.50 MiB for B = 256)
    const VkDeviceAddress ple_key_raw = pf_work_pool_addr_ + 0ull;
    const VkDeviceAddress ple_gated   = pf_work_pool_addr_ + 8ull * kMiB;
    const VkDeviceAddress ple_normed  = pf_work_pool_addr_ + 16ull * kMiB;

    const VkDeviceAddress gdn_qkv_z = pf_work_pool_addr_ + 0ull;
    const VkDeviceAddress gdn_h     = pf_work_pool_addr_ + 12ull * kMiB;
    const VkDeviceAddress gdn_y_raw = pf_work_pool_addr_ + 20ull * kMiB;
    const VkDeviceAddress gdn_y_out = pf_work_pool_addr_ + 24ull * kMiB;
    const VkDeviceAddress gdn_y_f16 = pf_work_pool_addr_ + 28ull * kMiB;
    const VkDeviceAddress gdn_ba    = pf_work_pool_addr_ + 30ull * kMiB;

    const VkDeviceAddress qsa_q_full     = pf_work_pool_addr_ + 0ull;
    const VkDeviceAddress qsa_k_cur      = pf_work_pool_addr_ + 8ull * kMiB;
    const VkDeviceAddress qsa_v_cur      = pf_work_pool_addr_ + 8ull * kMiB + 512ull * kKiB;
    const VkDeviceAddress qsa_q_cur      = pf_work_pool_addr_ + 9ull * kMiB;
    const VkDeviceAddress qsa_attn_out   = pf_work_pool_addr_ + 13ull * kMiB;
    const VkDeviceAddress qsa_attn_f16   = pf_work_pool_addr_ + 17ull * kMiB;
    const VkDeviceAddress qsa_idx_q_raw  = pf_work_pool_addr_ + 19ull * kMiB;
    const VkDeviceAddress qsa_idx_k_raw  = pf_work_pool_addr_ + 19ull * kMiB + 512ull * kKiB;
    const VkDeviceAddress qsa_idx_q_cur  = pf_work_pool_addr_ + 19ull * kMiB + 640ull * kKiB;
    const VkDeviceAddress qsa_idx_sel    = pf_work_pool_addr_ + 20ull * kMiB + 128ull * kKiB;
    const VkDeviceAddress qsa_idx_scores = pf_work_pool_addr_ + 20ull * kMiB + 640ull * kKiB; // 8 MiB ([256, 8192])

    const VkDeviceAddress pf_sh_gate       = pf_work_pool_addr_ + kPfShGateOff;
    const VkDeviceAddress pf_sh_up         = pf_work_pool_addr_ + kPfShUpOff;
    const VkDeviceAddress pf_sh_gate_f16   = pf_work_pool_addr_ + kPfShGateF16Off;
    const VkDeviceAddress pf_sh_out        = pf_work_pool_addr_ + kPfShOutOff;
    const VkDeviceAddress pf_sh_scalar     = pf_work_pool_addr_ + kPfShScalarOff;
    const VkDeviceAddress pf_router_logits = pf_work_pool_addr_ + kPfRouterOff;
    const VkDeviceAddress pf_gpu_moe_sum   = pf_work_pool_addr_ + kPfGpuMoeSumOff;
    const VkDeviceAddress pf_moe_down      = pf_work_pool_addr_ + kPfMoeDownOff;

    // MoE GEMM scratch aliases (reusing dead HC buffers during MoE execution)
    const VkDeviceAddress pf_moe_x_f16     = pf_xn_addr_;                          // 8 MiB ([2048, 2048] FP16)
    const VkDeviceAddress pf_moe_inter_f16 = pf_xn_f16_addr_;                      // 4 MiB ([2048, 512] FP16 = 2 MiB)
    const VkDeviceAddress pf_moe_gate      = pf_hc_gate_raw_addr_;                 // 4 MiB ([2048, 512] FP32)
    const VkDeviceAddress pf_moe_up        = pf_hc_gate_raw_addr_ + 4ull * kMiB;   // 4 MiB ([2048, 512] FP32)

    const VkDeviceAddress pf_inject_addr = pf_hc_down_addr_ + static_cast<uint64_t>(LR) * sizeof(float);
    const uint64_t scatter_stride = align_up_256_u64(static_cast<uint64_t>(kPrefillChunk) * sizeof(TokScatterEntry));

    VkCommandBuffer cmd_a = cmd_state_->cmd_a;
    VkCommandBuffer cmd_b = cmd_state_->cmd_b;
    TimestampQueryPool& tpool = cmd_state_->tpool;

    std::vector<float> h_pf_cpu_out(static_cast<size_t>(kPrefillChunk) * N);
    std::vector<float> h_mb_init_R(static_cast<size_t>(kPrefillChunk) * D);
    std::vector<float> h_mb_ple_emb(static_cast<size_t>(kPrefillChunk) * N);
    AsyncCpuRunner cpu_runner;

    double host_embed_ms = 0.0;
    double gpu_dense_ms  = 0.0;
    double gpu_moe_ms    = 0.0;
    double cpu_moe_ms    = 0.0;
    double moe_wall_ms   = 0.0;
    uint32_t n_chunks        = 0;
    uint32_t total_hits      = 0;
    uint32_t total_misses    = 0;
    uint32_t total_stream    = 0;
    uint32_t total_cpu_miss  = 0;
    uint32_t total_promos    = 0;

    struct TokWeight {
        uint32_t tok;
        float weight;
    };
    struct MbExpertSpec {
        uint32_t expert_id = 0;
        VkDeviceAddress gate_addr = 0;
        VkDeviceAddress up_addr   = 0;
        VkDeviceAddress down_addr = 0;
        uint32_t pair_off   = 0;
        uint32_t pair_count = 0;
    };
    struct MicroBatch {
        std::vector<MbExpertSpec> experts;
        uint32_t total_pairs = 0;
        uint32_t tok_cursor_base = 0;
    };

    for (uint32_t chunk_start = 0; chunk_start < total_toks; chunk_start += kPrefillChunk) {
        const uint32_t B = std::min(kPrefillChunk, total_toks - chunk_start);
        const uint32_t pos0 = pos_;
        const bool is_last_chunk = (chunk_start + B == total_toks);
        ++n_chunks;

        // 1. Host embed + PLE lookup into host staging, then bulk copy to ReBAR
        {
            const auto th0 = clk::now();
            for (uint32_t t = 0; t < B; ++t) {
                const int32_t tok_id = token_ids[chunk_start + t];
                dequantize_row(token_embd_->type, token_embd_->row_ptr(static_cast<uint64_t>(tok_id)), h_emb_.data(), N);
                float* r_dst = h_mb_init_R.data() + static_cast<size_t>(t) * D;
                for (uint32_t c = 0; c < HC; ++c) {
                    std::memcpy(r_dst + static_cast<size_t>(c) * N, h_emb_.data(), N * sizeof(float));
                }

                uint32_t ple_rows[32] = {};
                compute_ngram_rows_vk(tok_id, prev_tokens_, cfg_, ple_rows);
                float* p_dst = h_mb_ple_emb.data() + static_cast<size_t>(t) * N;
                for (uint32_t h = 0; h < cfg_.ple_n_heads; ++h) {
                    dequantize_row(
                        ple_table_->type,
                        ple_table_->row_ptr(ple_rows[h]),
                        p_dst + static_cast<size_t>(h) * cfg_.ple_head_dim,
                        cfg_.ple_head_dim);
                }
                prev_tokens_[0] = prev_tokens_[1];
                prev_tokens_[1] = tok_id;
            }
            std::memcpy(rb_pf_init_R_.mapped, h_mb_init_R.data(), static_cast<size_t>(B) * D * sizeof(float));
            std::memcpy(rb_pf_ple_emb_.mapped, h_mb_ple_emb.data(), static_cast<size_t>(B) * N * sizeof(float));
            const auto th1 = clk::now();
            host_embed_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
        }

        bool prev_has_gpu = false;
        bool prev_has_cpu = false;

        for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
            const VkLayerWeights& lw = layers_[l];
            const VkLayerState& st   = states_[l];

            // Record cmd_a (optional prev-layer MoE merge/hc_write + current layer dense trunk + shared + router)
            vk_check(vkResetCommandBuffer(cmd_a, 0), "vkResetCommandBuffer(pf_cmd_a)");
            VkCommandBufferBeginInfo cbbi{};
            cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cmd_a, &cbbi), "vkBeginCommandBuffer(pf_cmd_a)");

            tpool.reset(cmd_a, 0, 128);
            tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0u);

            if (l == 0) {
                VkBufferCopy copy_r{};
                copy_r.srcOffset = rb_pf_init_R_.buffer_offset;
                copy_r.dstOffset = pf_R_buf_off_;
                copy_r.size      = static_cast<uint64_t>(B) * D * sizeof(float);
                vkCmdCopyBuffer(cmd_a, rb_pf_init_R_.buffer, pf_R_buf_, 1, &copy_r);
                ctx_->cmd_barrier_transfer_to_compute(cmd_a);
            } else {
                cmd_split_moe_merge_batch(cmd_a, B, prev_has_gpu, prev_has_cpu);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                cmd_hc_write_batch(cmd_a, B, pf_R_addr_, pf_block_out_addr_, pf_inject_addr, LR + HC);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
            }

            if (lw.has_ple) {
                cmd_f32_to_f16(cmd_a, rb_pf_ple_emb_.addr, pf_mixed_f16_addr_, B * N);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                cmd_coop_proj(cmd_a, lw.ple_key,   pf_mixed_f16_addr_, B, N, D, ple_key_raw);
                cmd_coop_proj(cmd_a, lw.ple_value, pf_mixed_f16_addr_, B, N, N, pf_mixed_addr_);

                RmsNormPC rnq{};
                rnq.x_ptr = pf_R_addr_;
                rnq.w_ptr = lw.ple_norm_query.addr;
                rnq.y_ptr = pf_hc_gate_raw_addr_;
                rnq.cols = N;
                rnq.groups = HC;
                rnq.eps = cfg_.rms_eps;
                rnq.shared_weight = 0u;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.rms_norm.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.rms_norm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rnq), &rnq);
                vkCmdDispatch(cmd_a, HC, B, 1);

                RmsNormPC rnk{};
                rnk.x_ptr = ple_key_raw;
                rnk.w_ptr = lw.ple_norm_key.addr;
                rnk.y_ptr = pf_xn_addr_;
                rnk.cols = N;
                rnk.groups = HC;
                rnk.eps = cfg_.rms_eps;
                rnk.shared_weight = 0u;
                vkCmdPushConstants(cmd_a, pipes_.rms_norm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rnk), &rnk);
                vkCmdDispatch(cmd_a, HC, B, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                PleLayer1PC p0{};
                p0.p0   = pf_xn_addr_;
                p0.p1   = pf_hc_gate_raw_addr_;
                p0.p2   = pf_mixed_addr_;
                p0.p3   = ple_gated;
                p0.N    = N;
                p0.HC   = HC;
                p0.mode = 0u;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.ple_layer1.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.ple_layer1.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p0), &p0);
                vkCmdDispatch(cmd_a, HC, B, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                RmsNormPC rnc{};
                rnc.x_ptr = ple_gated;
                rnc.w_ptr = lw.ple_norm_conv.addr;
                rnc.y_ptr = ple_normed;
                rnc.cols = N;
                rnc.groups = HC;
                rnc.eps = cfg_.rms_eps;
                rnc.shared_weight = 0u;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.rms_norm.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.rms_norm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rnc), &rnc);
                vkCmdDispatch(cmd_a, HC, B, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                PleLayer1PC p1{};
                p1.p0   = ple_normed;
                p1.p1   = ple_gated;
                p1.p2   = lw.ple_conv1d.addr;
                p1.p3   = d_ple_hist_.addr;
                p1.p4   = pf_R_addr_;
                p1.N    = D;
                p1.HC   = HC;
                p1.mode = 1u;
                p1.pad  = B;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.ple_layer1.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.ple_layer1.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p1), &p1);
                vkCmdDispatch(cmd_a, div_ceil(D, 128u), 1, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
            }

            cmd_hc_read_batch(cmd_a, B, pf_R_addr_, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                              true, pf_mixed_addr_, pf_mixed_f16_addr_);

            if (lw.is_recurrent) {
                cmd_coop_proj(cmd_a, lw.attn_qkv_gate, pf_mixed_f16_addr_, B, N,
                              cfg_.ssm_conv_channels + cfg_.ssm_inner, gdn_qkv_z);
                cmd_coop_proj(cmd_a, lw.ssm_beta_alpha, pf_mixed_f16_addr_, B, N,
                              2u * cfg_.ssm_v_heads, gdn_ba);

                GdnPrefillPC gp{};
                gp.qkv_z_ptr       = gdn_qkv_z;
                gp.conv_w_ptr      = lw.ssm_conv1d.addr;
                gp.conv_state_ptr  = st.gdn_conv.addr;
                gp.h_ptr           = gdn_h;
                gp.beta_alpha_ptr  = gdn_ba;
                gp.ssm_dt_bias_ptr = lw.ssm_dt_bias.addr;
                gp.ssm_a_ptr       = lw.ssm_a.addr;
                gp.ssm_norm_ptr    = lw.ssm_norm.addr;
                gp.S_ptr           = st.gdn_S.addr;
                gp.y_raw_ptr       = gdn_y_raw;
                gp.y_out_ptr       = gdn_y_out;
                gp.B               = B;
                gp.mode            = 0u;
                gp.eps             = cfg_.rms_eps;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.gdn_prefill.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.gdn_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
                vkCmdDispatch(cmd_a, cfg_.ssm_conv_channels / 128u, B, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                gp.mode = 2u;
                vkCmdPushConstants(cmd_a, pipes_.gdn_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
                vkCmdDispatch(cmd_a, cfg_.ssm_conv_channels / 128u, 1, 1);

                gp.mode = 1u;
                vkCmdPushConstants(cmd_a, pipes_.gdn_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
                vkCmdDispatch(cmd_a, cfg_.ssm_v_heads, 4, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                gp.mode = 3u;
                vkCmdPushConstants(cmd_a, pipes_.gdn_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
                vkCmdDispatch(cmd_a, cfg_.ssm_v_heads, B, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                cmd_f32_to_f16(cmd_a, gdn_y_out, gdn_y_f16, B * cfg_.ssm_inner);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                cmd_coop_proj(cmd_a, lw.ssm_out, gdn_y_f16, B, cfg_.ssm_inner, N, pf_block_out_addr_);
            } else {
                cmd_coop_proj(cmd_a, lw.attn_q,         pf_mixed_f16_addr_, B, N, cfg_.n_head * 2u * cfg_.head_dim,   qsa_q_full);
                cmd_coop_proj(cmd_a, lw.attn_k,         pf_mixed_f16_addr_, B, N, cfg_.n_head_kv * cfg_.head_dim,     qsa_k_cur);
                cmd_coop_proj(cmd_a, lw.attn_v,         pf_mixed_f16_addr_, B, N, cfg_.n_head_kv * cfg_.v_head_dim,   qsa_v_cur);
                cmd_coop_proj(cmd_a, lw.indexer_q_proj, pf_mixed_f16_addr_, B, N, cfg_.idx_n_head * cfg_.idx_dim,     qsa_idx_q_raw);
                cmd_coop_proj(cmd_a, lw.indexer_k_proj, pf_mixed_f16_addr_, B, N, cfg_.idx_dim,                       qsa_idx_k_raw);

                QsaPrefillPC qp{};
                qp.q_full_ptr        = qsa_q_full;
                qp.k_cur_ptr         = qsa_k_cur;
                qp.v_cur_ptr         = qsa_v_cur;
                qp.q_norm_ptr        = lw.attn_q_norm.addr;
                qp.k_norm_ptr        = lw.attn_k_norm.addr;
                qp.q_cur_ptr         = qsa_q_cur;
                qp.page_table_ptr    = st.rb_kv_page_table.addr;
                qp.rope_inv_freq_ptr = d_rope_inv_freq_.addr;
                qp.sel_blocks_ptr    = qsa_idx_sel;
                qp.attn_out_ptr      = qsa_attn_out;
                qp.pos               = pos0;
                qp.n_tok             = B;
                qp.mode              = 0u;
                qp.eps               = cfg_.rms_eps;
                qp.use_sparse        = 0u;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_prefill.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.qsa_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp), &qp);
                vkCmdDispatch(cmd_a, cfg_.n_head + cfg_.n_head_kv, B, 1);

                QsaIndexPC ip{};
                ip.q_raw_ptr         = qsa_idx_q_raw;
                ip.k_raw_ptr         = qsa_idx_k_raw;
                ip.q_norm_ptr        = lw.indexer_q_norm.addr;
                ip.k_norm_ptr        = lw.indexer_k_norm.addr;
                ip.q_cur_ptr         = qsa_idx_q_cur;
                ip.tail_ptr          = st.qsa_idx_tail.addr;
                ip.dead_ptr          = st.qsa_idx_dead.addr;
                ip.page_table_ptr    = st.rb_kv_page_table.addr;
                ip.rope_inv_freq_ptr = d_rope_inv_freq_.addr;
                ip.scores_ptr        = qsa_idx_scores;
                ip.sel_blocks_ptr    = qsa_idx_sel;
                ip.pos               = pos0;
                ip.n_tok             = B;
                ip.max_blocks        = 8192u;
                ip.mode              = 3u;
                ip.eps               = cfg_.rms_eps;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_index.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                vkCmdDispatch(cmd_a, cfg_.idx_n_head, B, 1);

                ip.mode = 4u;
                vkCmdPushConstants(cmd_a, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                vkCmdDispatch(cmd_a, 1, 1, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                const uint32_t max_n_bid = (pos0 + B) >> 2u;
                const bool use_sparse = (max_n_bid > kMaxSparseBlocks);
                if (use_sparse) {
                    ip.mode = 1u;
                    vkCmdPushConstants(cmd_a, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                    vkCmdDispatch(cmd_a, div_ceil(max_n_bid, 4u), B, 1);
                    ctx_->cmd_barrier_compute_to_compute(cmd_a);

                    ip.mode = 2u;
                    vkCmdPushConstants(cmd_a, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                    vkCmdDispatch(cmd_a, B, 1, 1);
                    ctx_->cmd_barrier_compute_to_compute(cmd_a);
                }

                qp.mode = 1u;
                qp.use_sparse = use_sparse ? 1u : 0u;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_prefill.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.qsa_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp), &qp);
                vkCmdDispatch(cmd_a, cfg_.n_head, B, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                cmd_f32_to_f16(cmd_a, qsa_attn_out, qsa_attn_f16, B * cfg_.n_head * cfg_.v_head_dim);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                cmd_coop_proj(cmd_a, lw.attn_output, qsa_attn_f16, B,
                              cfg_.n_head * cfg_.v_head_dim, N, pf_block_out_addr_);
            }

            cmd_hc_write_batch(cmd_a, B, pf_R_addr_, pf_block_out_addr_, pf_inject_addr, LR + HC);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            cmd_hc_read_batch(cmd_a, B, pf_R_addr_, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                              true, pf_mixed_addr_, pf_mixed_f16_addr_);

            cmd_coop_proj(cmd_a, lw.ffn_gate_inp,       pf_mixed_f16_addr_, B, N, cfg_.n_expert,   pf_router_logits);
            cmd_coop_proj(cmd_a, lw.ffn_gate_shexp,     pf_mixed_f16_addr_, B, N, cfg_.n_ff_shexp, pf_sh_gate);
            cmd_coop_proj(cmd_a, lw.ffn_up_shexp,       pf_mixed_f16_addr_, B, N, cfg_.n_ff_shexp, pf_sh_up);
            cmd_coop_proj(cmd_a, lw.ffn_gate_inp_shexp, pf_mixed_f16_addr_, B, N, 1u,              pf_sh_scalar);

            SoftmaxTopK8PC stpc{};
            stpc.logits_ptr     = pf_router_logits;
            stpc.router_out_ptr = hc_pf_router_.addr;
            if (moe_mode_ == MoeExecMode::HybridSplitCache) {
                stpc.cache_map_ptr  = rb_cache_map_.addr + static_cast<uint64_t>(l) * 256ull * sizeof(int32_t);
                stpc.layer_meta_ptr = rb_layer_cache_meta_.addr + static_cast<uint64_t>(l) * sizeof(LayerCacheMeta);
                stpc.moe_table_ptr  = 0;
                stpc.mixed_hc_ptr   = hc_pf_mixed_.addr;
                stpc.flags          = 1u;
            } else if (moe_mode_ == MoeExecMode::CpuAvx2Only) {
                stpc.cache_map_ptr  = 0;
                stpc.layer_meta_ptr = 0;
                stpc.moe_table_ptr  = 0;
                stpc.mixed_hc_ptr   = hc_pf_mixed_.addr;
                stpc.flags          = 3u;
            } else {
                stpc.cache_map_ptr  = 0;
                stpc.layer_meta_ptr = 0;
                stpc.moe_table_ptr  = 0;
                stpc.mixed_hc_ptr   = 0;
                stpc.flags          = 1u;
            }
            stpc.mixed_dev_ptr = pf_mixed_addr_;
            stpc.n_expert      = cfg_.n_expert;
            stpc.k_used        = cfg_.n_expert_used;
            stpc.hidden_n      = N;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.softmax_topk8.pipeline);
            vkCmdPushConstants(cmd_a, pipes_.softmax_topk8.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(stpc), &stpc);
            vkCmdDispatch(cmd_a, B, 1, 1);

            SiluMulPC sm0{};
            sm0.a_ptr   = pf_sh_gate;
            sm0.b_ptr   = pf_sh_up;
            sm0.out_ptr = pf_sh_gate;
            sm0.N       = cfg_.n_ff_shexp;
            sm0.mode    = 0u;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.silu_mul.pipeline);
            vkCmdPushConstants(cmd_a, pipes_.silu_mul.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sm0), &sm0);
            vkCmdDispatch(cmd_a, div_ceil(cfg_.n_ff_shexp, 128u), B, 1);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            cmd_f32_to_f16(cmd_a, pf_sh_gate, pf_sh_gate_f16, B * cfg_.n_ff_shexp);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            cmd_coop_proj(cmd_a, lw.ffn_down_shexp, pf_sh_gate_f16, B, cfg_.n_ff_shexp, N, pf_sh_out);
            ctx_->cmd_barrier_compute_to_host(cmd_a);

            tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 1u);
            vk_check(vkEndCommandBuffer(cmd_a), "vkEndCommandBuffer(pf_cmd_a)");

            const uint64_t done_a = ctx_->submit_compute_async(cmd_a);
            ctx_->wait_compute(done_a);

            const auto dticks = tpool.read_ticks(0, 2);
            if (dticks[1] >= dticks[0]) {
                gpu_dense_ms += tpool.ticks_to_ms(dticks[1] - dticks[0]);
            }

            // Read B RouterReadback entries and group tokens by routed expert
            const auto* rbs = static_cast<const RouterReadback*>(hc_pf_router_.mapped);
            uint32_t counts[256] = {};
            std::vector<TokWeight> exp_toks[256];
            for (uint32_t t = 0; t < B; ++t) {
                const RouterReadback& r = rbs[t];
                for (uint32_t k = 0; k < cfg_.n_expert_used; ++k) {
                    const uint32_t eid = r.top_ids[k];
                    counts[eid] += 1u;
                    exp_toks[eid].push_back({t, r.top_weights[k]});
                }
            }

            PrefillExpertPlan plan{};
            std::vector<MicroBatch> hit_mbs;
            std::vector<MicroBatch> stream_mbs;
            std::vector<uint32_t> hit_slots;
            std::vector<uint32_t> cpu_exp_ids;
            std::vector<uint32_t> cpu_tok_ids;
            std::vector<float>    cpu_weights;

            const uint64_t row_bytes_g = lw.ffn_gate_exps->row_bytes() * lw.ffn_gate_exps->ne[1];
            const uint64_t row_bytes_u = lw.ffn_up_exps->row_bytes() * lw.ffn_up_exps->ne[1];
            const uint64_t row_bytes_d = lw.ffn_down_exps->row_bytes() * lw.ffn_down_exps->ne[1];

            uint32_t mb_tok_cursor = 0;
            auto append_mb = [&](std::vector<MicroBatch>& list, const std::vector<MbExpertSpec>& items) {
                for (size_t i = 0; i < items.size(); i += 8u) {
                    MicroBatch mb;
                    mb.tok_cursor_base = mb_tok_cursor;
                    const size_t end = std::min(items.size(), i + 8u);
                    uint32_t local_off = 0;
                    for (size_t j = i; j < end; ++j) {
                        MbExpertSpec sp = items[j];
                        sp.pair_off = local_off;
                        local_off += sp.pair_count;
                        mb.experts.push_back(sp);
                    }
                    mb.total_pairs = local_off;
                    mb_tok_cursor += local_off;
                    list.push_back(std::move(mb));
                }
            };

            if (moe_mode_ == MoeExecMode::HybridSplitCache) {
                plan = expert_cache_->plan_prefill_access(l, counts);
                hit_slots.reserve(plan.hits.size());

                std::vector<MbExpertSpec> hit_specs;
                hit_specs.reserve(plan.hits.size());
                for (const auto& h : plan.hits) {
                    total_hits += h.token_count;
                    hit_slots.push_back(h.cache_slot);
                    hit_specs.push_back({h.expert_id, h.gate_addr, h.up_addr, h.down_addr, 0u, h.token_count});
                }
                append_mb(hit_mbs, hit_specs);

                std::vector<PrefillMissExpert> misses_sorted = plan.misses;
                std::sort(misses_sorted.begin(), misses_sorted.end(), [](const auto& a, const auto& b) {
                    if (a.token_count != b.token_count) return a.token_count > b.token_count;
                    return a.expert_id < b.expert_id;
                });

                std::vector<MbExpertSpec> stream_specs;
                for (const auto& m : misses_sorted) {
                    total_misses += m.token_count;
                    if (m.token_count >= 3u) {
                        ++total_stream;
                        stream_specs.push_back({m.expert_id, 0, 0, 0, 0u, m.token_count});
                    } else {
                        ++total_cpu_miss;
                        for (const auto& tw : exp_toks[m.expert_id]) {
                            cpu_exp_ids.push_back(m.expert_id);
                            cpu_tok_ids.push_back(tw.tok);
                            cpu_weights.push_back(tw.weight);
                        }
                    }
                }
                append_mb(stream_mbs, stream_specs);
            } else if (moe_mode_ == MoeExecMode::ForceGpuStream) {
                std::vector<MbExpertSpec> stream_specs;
                for (uint32_t eid = 0; eid < cfg_.n_expert; ++eid) {
                    if (counts[eid] == 0u) continue;
                    total_misses += counts[eid];
                    ++total_stream;
                    stream_specs.push_back({eid, 0, 0, 0, 0u, counts[eid]});
                }
                append_mb(stream_mbs, stream_specs);
            } else {
                for (uint32_t eid = 0; eid < cfg_.n_expert; ++eid) {
                    if (counts[eid] == 0u) continue;
                    total_misses += counts[eid];
                    ++total_cpu_miss;
                    for (const auto& tw : exp_toks[eid]) {
                        cpu_exp_ids.push_back(eid);
                        cpu_tok_ids.push_back(tw.tok);
                        cpu_weights.push_back(tw.weight);
                    }
                }
            }

            if (hit_mbs.size() + stream_mbs.size() > kMaxPrefillMicroBatches) {
                throw std::runtime_error("Prefill micro-batch count exceeds kMaxPrefillMicroBatches");
            }

            auto fill_mb_rebar = [&](uint32_t mb_idx, MicroBatch& mb) {
                auto* ptrs_u64 = reinterpret_cast<uint64_t*>(
                    static_cast<uint8_t*>(rb_pf_mb_ptrs_.mapped) + static_cast<size_t>(mb_idx) * 256ull);
                uint32_t* toks_u32 = static_cast<uint32_t*>(rb_pf_mb_toks_.mapped) + mb.tok_cursor_base;
                auto* scatter_ent = reinterpret_cast<TokScatterEntry*>(
                    static_cast<uint8_t*>(rb_pf_mb_scatter_.mapped) + static_cast<size_t>(mb_idx) * scatter_stride);

                for (uint32_t t = 0; t < B; ++t) {
                    scatter_ent[t].count = 0u;
                }

                uint32_t local_p = 0;
                for (size_t e = 0; e < mb.experts.size(); ++e) {
                    const MbExpertSpec& sp = mb.experts[e];
                    ptrs_u64[e]       = sp.gate_addr;
                    ptrs_u64[8u + e]  = sp.up_addr;
                    ptrs_u64[16u + e] = sp.down_addr;

                    for (const auto& tw : exp_toks[sp.expert_id]) {
                        toks_u32[local_p] = tw.tok;
                        TokScatterEntry& se = scatter_ent[tw.tok];
                        se.pair_idx[se.count] = local_p;
                        se.weights[se.count]  = tw.weight;
                        ++se.count;
                        ++local_p;
                    }
                }
            };

            auto record_mb_gpu = [&](VkCommandBuffer cmd, uint32_t mb_idx, uint32_t mb_global_idx, const MicroBatch& mb) {
                if (mb_global_idx > 0) {
                    ctx_->cmd_barrier_compute_to_compute(cmd);
                }

                const VkDeviceAddress ptrs_base    = rb_pf_mb_ptrs_.addr + static_cast<uint64_t>(mb_idx) * 256ull;
                const VkDeviceAddress toks_base    = rb_pf_mb_toks_.addr + static_cast<uint64_t>(mb.tok_cursor_base) * sizeof(uint32_t);
                const VkDeviceAddress scatter_base = rb_pf_mb_scatter_.addr + static_cast<uint64_t>(mb_idx) * scatter_stride;
                const uint32_t n_e = static_cast<uint32_t>(mb.experts.size());

                // 1. Gather mixed[tok] -> F16 + Dequant IQ gate weights
                MoeBatchOpsPC gp0{};
                gp0.a_ptr   = pf_mixed_addr_;
                gp0.b_ptr   = toks_base;
                gp0.out_ptr = pf_moe_x_f16;
                gp0.N       = N;
                gp0.count   = mb.total_pairs;
                gp0.mode    = 0u;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.moe_batch_ops.pipeline);
                vkCmdPushConstants(cmd, pipes_.moe_batch_ops.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp0), &gp0);
                vkCmdDispatch(cmd, div_ceil(N, 128u), mb.total_pairs, 1);

                DequantIqPC dq_g{};
                dq_g.src_ptrs_ptr = ptrs_base + 0ull;
                dq_g.dst_f16_ptr  = pf_w_f16_addr_;
                dq_g.grid_ptr     = iq_luts_.grid_for(lw.ffn_gate_exps->type);
                dq_g.signs_ptr    = iq_luts_.ksigns_iq2xs;
                dq_g.K            = N;
                dq_g.N            = FFN;
                dq_g.qtype        = static_cast<uint32_t>(lw.ffn_gate_exps->type);
                dq_g.n_experts    = n_e;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.dequant_iq_f16.pipeline);
                vkCmdPushConstants(cmd, pipes_.dequant_iq_f16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dq_g), &dq_g);
                vkCmdDispatch(cmd, div_ceil(FFN, 4u), n_e, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd);

                // 2. CoopMatrix gate GEMMs
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.coop_gemm.pipeline);
                for (uint32_t e = 0; e < n_e; ++e) {
                    const MbExpertSpec& sp = mb.experts[e];
                    CoopGemmPC cpc{};
                    cpc.a_ptr = pf_moe_x_f16 + static_cast<uint64_t>(sp.pair_off) * N * sizeof(uint16_t);
                    cpc.b_ptr = pf_w_f16_addr_ + static_cast<uint64_t>(e) * FFN * N * sizeof(uint16_t);
                    cpc.c_ptr = pf_moe_gate + static_cast<uint64_t>(sp.pair_off) * FFN * sizeof(float);
                    cpc.M     = sp.pair_count;
                    cpc.N     = FFN;
                    cpc.K     = N;
                    cpc.lda   = N;
                    cpc.ldb   = N;
                    cpc.ldc   = FFN;
                    vkCmdPushConstants(cmd, pipes_.coop_gemm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
                    vkCmdDispatch(cmd, div_ceil(FFN, 64u), div_ceil(sp.pair_count, 32u), 1);
                }
                ctx_->cmd_barrier_compute_to_compute(cmd);

                // 3. Dequant IQ up weights
                DequantIqPC dq_u{};
                dq_u.src_ptrs_ptr = ptrs_base + 64ull;
                dq_u.dst_f16_ptr  = pf_w_f16_addr_;
                dq_u.grid_ptr     = iq_luts_.grid_for(lw.ffn_up_exps->type);
                dq_u.signs_ptr    = iq_luts_.ksigns_iq2xs;
                dq_u.K            = N;
                dq_u.N            = FFN;
                dq_u.qtype        = static_cast<uint32_t>(lw.ffn_up_exps->type);
                dq_u.n_experts    = n_e;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.dequant_iq_f16.pipeline);
                vkCmdPushConstants(cmd, pipes_.dequant_iq_f16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dq_u), &dq_u);
                vkCmdDispatch(cmd, div_ceil(FFN, 4u), n_e, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd);

                // 4. CoopMatrix up GEMMs
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.coop_gemm.pipeline);
                for (uint32_t e = 0; e < n_e; ++e) {
                    const MbExpertSpec& sp = mb.experts[e];
                    CoopGemmPC cpc{};
                    cpc.a_ptr = pf_moe_x_f16 + static_cast<uint64_t>(sp.pair_off) * N * sizeof(uint16_t);
                    cpc.b_ptr = pf_w_f16_addr_ + static_cast<uint64_t>(e) * FFN * N * sizeof(uint16_t);
                    cpc.c_ptr = pf_moe_up + static_cast<uint64_t>(sp.pair_off) * FFN * sizeof(float);
                    cpc.M     = sp.pair_count;
                    cpc.N     = FFN;
                    cpc.K     = N;
                    cpc.lda   = N;
                    cpc.ldb   = N;
                    cpc.ldc   = FFN;
                    vkCmdPushConstants(cmd, pipes_.coop_gemm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
                    vkCmdDispatch(cmd, div_ceil(FFN, 64u), div_ceil(sp.pair_count, 32u), 1);
                }
                ctx_->cmd_barrier_compute_to_compute(cmd);

                // 5. SiLU(gate)*up -> F16 + Dequant IQ down weights
                MoeBatchOpsPC sm1{};
                sm1.a_ptr   = pf_moe_gate;
                sm1.b_ptr   = pf_moe_up;
                sm1.out_ptr = pf_moe_inter_f16;
                sm1.N       = FFN;
                sm1.count   = mb.total_pairs * FFN;
                sm1.mode    = 1u;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.moe_batch_ops.pipeline);
                vkCmdPushConstants(cmd, pipes_.moe_batch_ops.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sm1), &sm1);
                vkCmdDispatch(cmd, div_ceil(mb.total_pairs * FFN, 128u), 1, 1);

                DequantIqPC dq_d{};
                dq_d.src_ptrs_ptr = ptrs_base + 128ull;
                dq_d.dst_f16_ptr  = pf_w_f16_addr_;
                dq_d.grid_ptr     = iq_luts_.grid_for(lw.ffn_down_exps->type);
                dq_d.signs_ptr    = iq_luts_.ksigns_iq2xs;
                dq_d.K            = FFN;
                dq_d.N            = N;
                dq_d.qtype        = static_cast<uint32_t>(lw.ffn_down_exps->type);
                dq_d.n_experts    = n_e;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.dequant_iq_f16.pipeline);
                vkCmdPushConstants(cmd, pipes_.dequant_iq_f16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dq_d), &dq_d);
                vkCmdDispatch(cmd, div_ceil(N, 4u), n_e, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd);

                // 6. CoopMatrix down GEMMs
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.coop_gemm.pipeline);
                for (uint32_t e = 0; e < n_e; ++e) {
                    const MbExpertSpec& sp = mb.experts[e];
                    CoopGemmPC cpc{};
                    cpc.a_ptr = pf_moe_inter_f16 + static_cast<uint64_t>(sp.pair_off) * FFN * sizeof(uint16_t);
                    cpc.b_ptr = pf_w_f16_addr_ + static_cast<uint64_t>(e) * N * FFN * sizeof(uint16_t);
                    cpc.c_ptr = pf_moe_down + static_cast<uint64_t>(sp.pair_off) * N * sizeof(float);
                    cpc.M     = sp.pair_count;
                    cpc.N     = N;
                    cpc.K     = FFN;
                    cpc.lda   = FFN;
                    cpc.ldb   = FFN;
                    cpc.ldc   = N;
                    vkCmdPushConstants(cmd, pipes_.coop_gemm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
                    vkCmdDispatch(cmd, div_ceil(N, 64u), div_ceil(sp.pair_count, 32u), 1);
                }
                ctx_->cmd_barrier_compute_to_compute(cmd);

                // 7. Weighted scatter-add by token into pf_gpu_moe_sum
                MoeBatchOpsPC sc2{};
                sc2.a_ptr   = pf_moe_down;
                sc2.b_ptr   = scatter_base;
                sc2.out_ptr = pf_gpu_moe_sum;
                sc2.N       = N;
                sc2.count   = B;
                sc2.mode    = 2u;
                sc2.flags   = (mb_global_idx == 0u) ? 0u : 1u;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.moe_batch_ops.pipeline);
                vkCmdPushConstants(cmd, pipes_.moe_batch_ops.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sc2), &sc2);
                vkCmdDispatch(cmd, div_ceil(N, 128u), B, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd);
            };

            uint32_t mb_global = 0;
            uint32_t q_moe_cursor = 2u;
            std::vector<std::pair<uint32_t, uint32_t>> moe_qspans;

            const auto t_moe0 = clk::now();

            // Submit all VRAM-hit micro-batches in one cmd_b submission
            uint64_t busy_a_val = 0;
            uint64_t busy_b_val = 0;
            uint64_t last_moe_val = 0;

            if (!hit_mbs.empty()) {
                for (size_t h = 0; h < hit_mbs.size(); ++h) {
                    fill_mb_rebar(static_cast<uint32_t>(h), hit_mbs[h]);
                }

                vk_check(vkResetCommandBuffer(cmd_b, 0), "vkResetCommandBuffer(pf_hits)");
                VkCommandBufferBeginInfo cbbi_b{};
                cbbi_b.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                cbbi_b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vk_check(vkBeginCommandBuffer(cmd_b, &cbbi_b), "vkBeginCommandBuffer(pf_hits)");

                const uint32_t hq0 = q_moe_cursor++;
                tpool.write(cmd_b, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, hq0);
                for (size_t h = 0; h < hit_mbs.size(); ++h) {
                    record_mb_gpu(cmd_b, static_cast<uint32_t>(h), mb_global++, hit_mbs[h]);
                }
                const uint32_t hq1 = q_moe_cursor++;
                tpool.write(cmd_b, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, hq1);
                moe_qspans.emplace_back(hq0, hq1);

                vk_check(vkEndCommandBuffer(cmd_b), "vkEndCommandBuffer(pf_hits)");
                const uint64_t done_hits = ctx_->submit_compute_async(
                    cmd_b,
                    ctx_->transfer_timeline_sem(),
                    plan.max_hit_ready_transfer_val,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
                busy_b_val = done_hits;
                last_moe_val = done_hits;
                if (moe_mode_ == MoeExecMode::HybridSplitCache && !hit_slots.empty()) {
                    expert_cache_->mark_slots_compute_fence(
                        l, hit_slots.data(), static_cast<uint32_t>(hit_slots.size()), done_hits);
                }
            }

            // Pre-queue SDMA transfer for stream_mbs[0] (half 0) so it overlaps with hits + CPU misses
            auto queue_stream_half = [&](MicroBatch& mb, uint32_t mb_idx, uint32_t half_idx) -> uint64_t {
                uint32_t eids[8] = {};
                VkDeviceAddress g[8] = {}, u[8] = {}, d[8] = {};
                const uint32_t ne = static_cast<uint32_t>(mb.experts.size());
                for (uint32_t e = 0; e < ne; ++e) eids[e] = mb.experts[e].expert_id;
                const uint64_t wait_cv = std::max(pf_half_compute_val_[half_idx], last_scratch_compute_val_);
                const uint64_t tval = expert_cache_->stream_experts_to_scratch_half(
                    l, *lw.ffn_gate_exps, *lw.ffn_up_exps, *lw.ffn_down_exps,
                    eids, ne, half_idx, wait_cv, g, u, d);
                last_scratch_compute_val_ = 0;
                for (uint32_t e = 0; e < ne; ++e) {
                    mb.experts[e].gate_addr = g[e];
                    mb.experts[e].up_addr   = u[e];
                    mb.experts[e].down_addr = d[e];
                }
                fill_mb_rebar(mb_idx, mb);
                return tval;
            };

            uint64_t next_tval = 0;
            const uint32_t stream_mb_base_idx = static_cast<uint32_t>(hit_mbs.size());
            if (!stream_mbs.empty()) {
                next_tval = queue_stream_half(stream_mbs[0], stream_mb_base_idx, 0u);
            }

            // Launch 12T AVX2 CPU execution asynchronously on persistent worker thread while GPU runs hits + stream
            const bool has_cpu_work = !cpu_exp_ids.empty();
            if (has_cpu_work) {
                AsyncCpuRunner::Job cj{};
                cj.pool     = cpu_pool_.get();
                cj.w_gate   = lw.ffn_gate_exps;
                cj.w_up     = lw.ffn_up_exps;
                cj.w_down   = lw.ffn_down_exps;
                cj.exp_ids  = cpu_exp_ids.data();
                cj.tok_ids  = cpu_tok_ids.data();
                cj.weights  = cpu_weights.data();
                cj.n_pairs  = static_cast<uint32_t>(cpu_exp_ids.size());
                cj.mixed_hc = static_cast<const float*>(hc_pf_mixed_.mapped);
                cj.h_out    = h_pf_cpu_out.data();
                cj.rb_out   = rb_pf_cpu_out_.mapped;
                cj.B        = B;
                cj.N        = N;
                cpu_runner.launch(cj);
            }

            // Ping-pong streamed GPU micro-batches across halves 0 & 1 and cmd_a & cmd_b concurrently with CPU
            for (size_t s = 0; s < stream_mbs.size(); ++s) {
                const uint32_t cur_half = static_cast<uint32_t>(s & 1u);
                const uint64_t cur_tval = next_tval;
                const uint32_t mb_idx = stream_mb_base_idx + static_cast<uint32_t>(s);

                const bool use_a = ((s & 1u) == 0u);
                VkCommandBuffer cmd_s = use_a ? cmd_a : cmd_b;
                uint64_t& busy_ref = use_a ? busy_a_val : busy_b_val;
                if (busy_ref > 0) {
                    ctx_->wait_compute(busy_ref);
                    busy_ref = 0;
                }

                vk_check(vkResetCommandBuffer(cmd_s, 0), "vkResetCommandBuffer(pf_stream)");
                VkCommandBufferBeginInfo cbbi_s{};
                cbbi_s.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                cbbi_s.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vk_check(vkBeginCommandBuffer(cmd_s, &cbbi_s), "vkBeginCommandBuffer(pf_stream)");

                const uint32_t sq0 = q_moe_cursor++;
                tpool.write(cmd_s, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, sq0);
                record_mb_gpu(cmd_s, mb_idx, mb_global++, stream_mbs[s]);
                const uint32_t sq1 = q_moe_cursor++;
                tpool.write(cmd_s, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, sq1);
                moe_qspans.emplace_back(sq0, sq1);

                vk_check(vkEndCommandBuffer(cmd_s), "vkEndCommandBuffer(pf_stream)");
                const uint64_t done_s = ctx_->submit_compute_async(
                    cmd_s,
                    ctx_->transfer_timeline_sem(),
                    cur_tval,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
                busy_ref = done_s;
                last_moe_val = done_s;
                pf_half_compute_val_[cur_half] = done_s;

                if (s + 1u < stream_mbs.size()) {
                    next_tval = queue_stream_half(stream_mbs[s + 1u], stream_mb_base_idx + static_cast<uint32_t>(s + 1u), 1u - cur_half);
                }
            }

            if (last_moe_val > 0) {
                ctx_->wait_compute(last_moe_val);
                if (busy_a_val > 0 && busy_a_val != last_moe_val) ctx_->wait_compute(busy_a_val);
                if (busy_b_val > 0 && busy_b_val != last_moe_val) ctx_->wait_compute(busy_b_val);
                const auto mticks = tpool.read_ticks(2u, q_moe_cursor - 2u);
                for (const auto& sp : moe_qspans) {
                    const uint64_t t0 = mticks[sp.first - 2u];
                    const uint64_t t1 = mticks[sp.second - 2u];
                    if (t1 >= t0) {
                        gpu_moe_ms += tpool.ticks_to_ms(t1 - t0);
                    }
                }
            }
            if (has_cpu_work) {
                cpu_moe_ms += cpu_runner.wait();
            }
            moe_wall_ms += std::chrono::duration<double, std::milli>(clk::now() - t_moe0).count();

            if (moe_mode_ == MoeExecMode::HybridSplitCache && !plan.misses.empty()) {
                total_promos += expert_cache_->promote_prefill_misses_async(
                    l, plan, *lw.ffn_gate_exps, *lw.ffn_up_exps, *lw.ffn_down_exps);
            }

            prev_has_gpu = (!hit_mbs.empty() || !stream_mbs.empty());
            prev_has_cpu = !cpu_exp_ids.empty();
        }

        // Layer 39 epilogue: merge + hc_write + optional last-token LM head logits
        vk_check(vkResetCommandBuffer(cmd_a, 0), "vkResetCommandBuffer(pf_final)");
        {
            VkCommandBufferBeginInfo cbbi{};
            cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cmd_a, &cbbi), "vkBeginCommandBuffer(pf_final)");

            tpool.reset(cmd_a, 0, 2);
            tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0u);

            cmd_split_moe_merge_batch(cmd_a, B, prev_has_gpu, prev_has_cpu);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            cmd_hc_write_batch(cmd_a, B, pf_R_addr_, pf_block_out_addr_, pf_inject_addr, LR + HC);

            if (is_last_chunk && row_logits != nullptr) {
                for (uint32_t rr = 0; rr < B; ++rr) {
                    ctx_->cmd_barrier_compute_to_compute(cmd_a);
                    const VkDeviceAddress row_r_addr = pf_R_addr_ + static_cast<uint64_t>(rr) * D * sizeof(float);
                    cmd_hc_read(cmd_a, row_r_addr, output_hc_norm_, output_hc_down_, output_hc_up_,
                                false, d_final_hidden_.addr);
                    ctx_->cmd_barrier_compute_to_compute(cmd_a);
                    cmd_gemv(cmd_a, output_, N, cfg_.vocab_size, d_final_hidden_.addr, d_logits_.addr);
                    {
                        VkMemoryBarrier2 mb{};
                        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                        mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
                        mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                        mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                        VkDependencyInfo dep{};
                        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                        dep.memoryBarrierCount = 1;
                        dep.pMemoryBarriers = &mb;
                        vkCmdPipelineBarrier2(cmd_a, &dep);
                    }
                    {
                        VkBufferCopy copy_lg{};
                        copy_lg.srcOffset = d_logits_.buffer_offset;
                        copy_lg.dstOffset = hc_row_logits_.buffer_offset +
                                            static_cast<uint64_t>(rr) * cfg_.vocab_size * sizeof(float);
                        copy_lg.size = static_cast<uint64_t>(cfg_.vocab_size) * sizeof(float);
                        vkCmdCopyBuffer(cmd_a, d_logits_.buffer, hc_row_logits_.buffer, 1, &copy_lg);
                    }
                }
                ctx_->cmd_barrier_transfer_to_host(cmd_a);
            } else if (is_last_chunk && compute_last_logits && logits_out != nullptr) {
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
                const VkDeviceAddress last_r_addr = pf_R_addr_ + static_cast<uint64_t>(B - 1u) * D * sizeof(float);
                cmd_hc_read(cmd_a, last_r_addr, output_hc_norm_, output_hc_down_, output_hc_up_,
                            false, d_final_hidden_.addr);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
                cmd_gemv(cmd_a, output_, N, cfg_.vocab_size, d_final_hidden_.addr, d_logits_.addr);
                {
                    VkMemoryBarrier2 mb{};
                    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
                    mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                    mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                    VkDependencyInfo dep{};
                    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                    dep.memoryBarrierCount = 1;
                    dep.pMemoryBarriers = &mb;
                    vkCmdPipelineBarrier2(cmd_a, &dep);
                }
                {
                    VkBufferCopy copy_lg{};
                    copy_lg.srcOffset = d_logits_.buffer_offset;
                    copy_lg.dstOffset = hc_logits_.buffer_offset;
                    copy_lg.size = static_cast<uint64_t>(cfg_.vocab_size) * sizeof(float);
                    vkCmdCopyBuffer(cmd_a, d_logits_.buffer, hc_logits_.buffer, 1, &copy_lg);
                }
                ctx_->cmd_barrier_transfer_to_host(cmd_a);
            } else {
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
            }

            tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 1u);
            vk_check(vkEndCommandBuffer(cmd_a), "vkEndCommandBuffer(pf_final)");
        }

        const uint64_t done_final = ctx_->submit_compute_async(cmd_a);
        ctx_->wait_compute(done_final);

        const auto fticks = tpool.read_ticks(0, 2);
        if (fticks[1] >= fticks[0]) {
            gpu_dense_ms += tpool.ticks_to_ms(fticks[1] - fticks[0]);
        }

        if (is_last_chunk && row_logits != nullptr) {
            row_logits->resize(B);
            const float* base = static_cast<const float*>(hc_row_logits_.mapped);
            for (uint32_t rr = 0; rr < B; ++rr) {
                (*row_logits)[rr].assign(base + static_cast<size_t>(rr) * cfg_.vocab_size,
                                         base + static_cast<size_t>(rr + 1) * cfg_.vocab_size);
            }
            if (compute_last_logits && logits_out != nullptr) *logits_out = row_logits->back();
        } else if (is_last_chunk && compute_last_logits && logits_out != nullptr) {
            logits_out->resize(cfg_.vocab_size);
            std::memcpy(logits_out->data(), hc_logits_.mapped,
                        static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
        }

        pos_ += B;
        pf_last_rows_ = B;
    }

    last_scratch_compute_val_ = std::max(last_scratch_compute_val_,
                                         std::max(pf_half_compute_val_[0], pf_half_compute_val_[1]));

    if (timings_out != nullptr) {
        const auto t_all1 = clk::now();
        const double total_ms = std::chrono::duration<double, std::milli>(t_all1 - t_all0).count();
        timings_out->host_embed_ple_ms  = host_embed_ms;
        timings_out->gpu_dense_ms       = gpu_dense_ms;
        timings_out->gpu_moe_ms         = gpu_moe_ms;
        timings_out->cpu_moe_ms         = cpu_moe_ms;
        timings_out->moe_wall_ms        = moe_wall_ms;
        timings_out->sync_overhead_ms   = std::max(0.0, total_ms - host_embed_ms - gpu_dense_ms - moe_wall_ms);
        timings_out->total_ms           = total_ms;
        timings_out->tokens             = total_toks;
        timings_out->chunks             = n_chunks;
        timings_out->moe_hits           = total_hits;
        timings_out->moe_misses         = total_misses;
        timings_out->gpu_stream_experts = total_stream;
        timings_out->cpu_miss_experts   = total_cpu_miss;
        timings_out->moe_promotions     = total_promos;
    }
}

void VkQwen4Model::forward_prefill_rows(const std::vector<int32_t>& token_ids,
                                        std::vector<std::vector<float>>* row_logits,
                                        std::vector<float>* logits_out,
                                        VkPrefillTimings* timings_out) {
    if (token_ids.size() > kSpecMaxRows) {
        throw std::runtime_error("forward_prefill_rows: at most " + std::to_string(kSpecMaxRows) + " rows");
    }
    forward_prefill(token_ids, true, logits_out, timings_out, false, row_logits);
}

void VkQwen4Model::forward_mtp_token(int32_t token_id, VkDeviceAddress seed_addr,
                                    bool compute_logits, std::vector<float>* logits_out,
                                    VkForwardTimings* timings_out) {
    if (!mtp_available()) throw std::runtime_error("VkQwen4Model: MTP head is not loaded");
    using clk = std::chrono::steady_clock;
    const auto t_total0 = clk::now();

    const uint32_t N = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const uint32_t D = cfg_.hc_dim;
    const uint32_t LR = cfg_.hc_lr;
    const VkLayerWeights& lw = layers_[mtp_layer_index_];
    const VkLayerState& st = states_[mtp_layer_index_];
    const int64_t pos = static_cast<int64_t>(mtp_pos_);
    const VkDeviceAddress inject_addr = d_hc_down_out_.addr + static_cast<uint64_t>(LR) * sizeof(float);

    dequantize_row(token_embd_->type, token_embd_->row_ptr(static_cast<uint64_t>(token_id)),
                   h_emb_.data(), N);

    VkCommandBuffer cmd = cmd_state_->cmd_a;

    // ---- pass 1: fusion + MTP layer dense + router
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(mtp_a)");
    {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(mtp_a)");
    }

    std::memcpy(rb_init_R_.mapped, h_emb_.data(), N * sizeof(float));
    {
        VkBufferCopy c{};
        c.srcOffset = rb_init_R_.buffer_offset;
        c.dstOffset = d_mtp_x_.buffer_offset;
        c.size = static_cast<uint64_t>(N) * sizeof(float);
        vkCmdCopyBuffer(cmd, rb_init_R_.buffer, d_mtp_x_.buffer, 1, &c);
        ctx_->cmd_barrier_transfer_to_compute(cmd);
    }

    cmd_rms_norm(cmd, d_mtp_x_.addr, mtp_enorm_.addr, d_mtp_en_.addr, N, 1u, false);
    cmd_rms_norm(cmd, seed_addr, mtp_hnorm_.addr, d_xn_.addr, N, HC, false);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    for (uint32_t c = 0; c < HC; ++c) {
        const uint64_t cat_off = static_cast<uint64_t>(c) * 2u * N * sizeof(float);
        VkBufferCopy c0{};
        c0.srcOffset = d_mtp_en_.buffer_offset;
        c0.dstOffset = d_mtp_cat_.buffer_offset + cat_off;
        c0.size = static_cast<uint64_t>(N) * sizeof(float);
        vkCmdCopyBuffer(cmd, d_mtp_en_.buffer, d_mtp_cat_.buffer, 1, &c0);
        VkBufferCopy c1{};
        c1.srcOffset = d_xn_.buffer_offset + static_cast<uint64_t>(c) * N * sizeof(float);
        c1.dstOffset = d_mtp_cat_.buffer_offset + cat_off + static_cast<uint64_t>(N) * sizeof(float);
        c1.size = static_cast<uint64_t>(N) * sizeof(float);
        vkCmdCopyBuffer(cmd, d_xn_.buffer, d_mtp_cat_.buffer, 1, &c1);
    }
    ctx_->cmd_barrier_transfer_to_compute(cmd);
    for (uint32_t c = 0; c < HC; ++c) {
        cmd_gemv(cmd, mtp_eh_proj_, 2u * N, N,
                 d_mtp_cat_.addr + static_cast<uint64_t>(c) * 2u * N * sizeof(float),
                 d_R_.addr + static_cast<uint64_t>(c) * N * sizeof(float));
    }
    ctx_->cmd_barrier_compute_to_compute(cmd);

    cmd_hc_read(cmd, d_R_.addr, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                true, d_mixed_dev_.addr);
    ctx_->cmd_barrier_compute_to_compute(cmd);
    record_qsa_block(cmd, lw, st, pos);
    ctx_->cmd_barrier_compute_to_compute(cmd);
    cmd_hc_write(cmd, d_R_.addr, d_block_out_.addr, inject_addr);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    cmd_hc_read(cmd, d_R_.addr, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                true, d_mixed_dev_.addr);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    cmd_gemv(cmd, lw.ffn_gate_inp, N, cfg_.n_expert, d_mixed_dev_.addr, d_router_logits_.addr);
    cmd_gemv(cmd, lw.ffn_gate_shexp, N, cfg_.n_ff_shexp, d_mixed_dev_.addr, d_sh_gate_.addr);
    cmd_gemv(cmd, lw.ffn_up_shexp, N, cfg_.n_ff_shexp, d_mixed_dev_.addr, d_sh_up_.addr);
    cmd_gemv(cmd, lw.ffn_gate_inp_shexp, N, 1u, d_mixed_dev_.addr, d_sh_scalar_logit_.addr);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    SoftmaxTopK8PC stpc{};
    stpc.logits_ptr     = d_router_logits_.addr;
    stpc.router_out_ptr = hc_router_out_.addr;
    stpc.cache_map_ptr  = 0;
    stpc.layer_meta_ptr = 0;
    stpc.moe_table_ptr  = 0;
    stpc.mixed_hc_ptr   = hc_mixed_.addr;
    stpc.mixed_dev_ptr  = d_mixed_dev_.addr;
    stpc.n_expert      = cfg_.n_expert;
    stpc.k_used        = cfg_.n_expert_used;
    stpc.hidden_n      = N;
    stpc.flags         = 2u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.softmax_topk8.pipeline);
    vkCmdPushConstants(cmd, pipes_.softmax_topk8.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(stpc), &stpc);
    vkCmdDispatch(cmd, 1, 1, 1);

    {
        SiluMulPC sm0{};
        sm0.a_ptr   = d_sh_gate_.addr;
        sm0.b_ptr   = d_sh_up_.addr;
        sm0.c_ptr   = 0;
        sm0.d_ptr   = 0;
        sm0.out_ptr = d_sh_gate_.addr;
        sm0.N       = cfg_.n_ff_shexp;
        sm0.mode    = 0u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.silu_mul.pipeline);
        vkCmdPushConstants(cmd, pipes_.silu_mul.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sm0), &sm0);
        vkCmdDispatch(cmd, div_ceil(cfg_.n_ff_shexp, 128u), 1, 1);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    }
    cmd_gemv(cmd, lw.ffn_down_shexp, cfg_.n_ff_shexp, N, d_sh_gate_.addr, d_sh_out_.addr);
    ctx_->cmd_barrier_compute_to_host(cmd);

    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(mtp_a)");
    {
        const uint64_t done = ctx_->submit_compute_async(cmd);
        ctx_->wait_compute(done);
    }

    // routed experts on the CPU pool (the MTP is one token)
    RouterReadback rb{};
    std::memcpy(&rb, hc_router_out_.mapped, sizeof(rb));
    cpu_pool_->run_experts(*lw.ffn_gate_exps, *lw.ffn_up_exps, *lw.ffn_down_exps,
                           rb.top_ids, rb.top_weights, cfg_.n_expert_used,
                           static_cast<const float*>(hc_mixed_.mapped), h_routed_sum_.data());
    std::memcpy(rb_routed_sum_.mapped, h_routed_sum_.data(), N * sizeof(float));

    // ---- pass 2: merge + hc_write + MTP head
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(mtp_b)");
    {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(mtp_b)");
    }
    ctx_->cmd_barrier_compute_to_compute(cmd);
    cmd_split_moe_merge(cmd, false, true);
    ctx_->cmd_barrier_compute_to_compute(cmd);
    cmd_hc_write(cmd, d_R_.addr, d_block_out_.addr, inject_addr);

    if (compute_logits && logits_out != nullptr) {
        ctx_->cmd_barrier_compute_to_compute(cmd);
        cmd_hc_read(cmd, d_R_.addr, mtp_hc_head_norm_, mtp_hc_head_down_, mtp_hc_head_up_,
                    false, d_final_hidden_.addr);
        ctx_->cmd_barrier_compute_to_compute(cmd);
        cmd_gemv(cmd, output_, N, cfg_.vocab_size, d_final_hidden_.addr, d_logits_.addr);
        {
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);
        }
        {
            VkBufferCopy copy_lg{};
            copy_lg.srcOffset = d_logits_.buffer_offset;
            copy_lg.dstOffset = hc_logits_.buffer_offset;
            copy_lg.size = static_cast<uint64_t>(cfg_.vocab_size) * sizeof(float);
            vkCmdCopyBuffer(cmd, d_logits_.buffer, hc_logits_.buffer, 1, &copy_lg);
        }
        ctx_->cmd_barrier_transfer_to_host(cmd);
    } else {
        ctx_->cmd_barrier_compute_to_host(cmd);
    }

    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(mtp_b)");
    {
        const uint64_t done = ctx_->submit_compute_async(cmd);
        ctx_->wait_compute(done);
    }

    if (compute_logits && logits_out != nullptr) {
        logits_out->resize(cfg_.vocab_size);
        std::memcpy(logits_out->data(), hc_logits_.mapped,
                    static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }

    if (timings_out != nullptr) {
        const auto t1 = clk::now();
        *timings_out = VkForwardTimings{};
        timings_out->total_ms = std::chrono::duration<double, std::milli>(t1 - t_total0).count();
        timings_out->gpu_wall_ms = timings_out->total_ms;
    }
    ++mtp_pos_;
}

void VkQwen4Model::copy_prefill_row_to_seed(uint32_t row) {
    VkCommandBuffer cmd = cmd_state_->cmd_a;
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(seed_copy)");
    {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(seed_copy)");
    }
    VkBufferCopy c{};
    c.srcOffset = pf_R_buf_off_ + static_cast<uint64_t>(row) * cfg_.hc_dim * sizeof(float);
    c.dstOffset = rb_mtp_seed_.buffer_offset;
    c.size = static_cast<uint64_t>(cfg_.hc_dim) * sizeof(float);
    vkCmdCopyBuffer(cmd, pf_R_buf_, rb_mtp_seed_.buffer, 1, &c);
    ctx_->cmd_barrier_transfer_to_compute(cmd);
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(seed_copy)");
    ctx_->submit_and_wait(cmd);
}

void VkQwen4Model::copy_current_R_to_seed() {
    VkCommandBuffer cmd = cmd_state_->cmd_a;
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(seed_copy2)");
    {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(seed_copy2)");
    }
    VkBufferCopy c{};
    c.srcOffset = d_R_.buffer_offset;
    c.dstOffset = rb_mtp_seed_.buffer_offset;
    c.size = static_cast<uint64_t>(cfg_.hc_dim) * sizeof(float);
    vkCmdCopyBuffer(cmd, d_R_.buffer, rb_mtp_seed_.buffer, 1, &c);
    ctx_->cmd_barrier_transfer_to_compute(cmd);
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(seed_copy2)");
    ctx_->submit_and_wait(cmd);
}

void VkQwen4Model::cmd_gemv_multi(
    VkCommandBuffer cmd,
    const GpuTensor& w,
    uint32_t K,
    uint32_t N,
    VkDeviceAddress x_addr,
    VkDeviceAddress y_addr,
    uint32_t batch_m,
    uint32_t in_stride,
    uint32_t out_stride) const {
    const ComputePipeline& pipe = gemv_pipeline_for(w.type);
    GemvPC pc;
    pc.a_ptr = w.addr;
    pc.x_ptr = x_addr;
    pc.y_ptr = y_addr;
    pc.K = K;
    pc.N = N;
    pc.flags = 0u;
    pc.batch_m = batch_m;
    pc.in_stride = in_stride;
    pc.out_stride = out_stride;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, div_ceil(N, 4u), 1, 1);
}

bool VkQwen4Model::verify_multrow_gemv(bool trace) {
    struct Case {
        const GpuTensor* w;
        const char* label;
        uint32_t K, N;
    };
    std::vector<Case> cases;
    auto consider = [&](const GpuTensor& t, const char* label) {
        if (t.buffer == VK_NULL_HANDLE || t.ne[0] < 4 || t.ne[1] == 0) return;
        for (const auto& c : cases) {
            if (c.w->type == t.type) return;
        }
        cases.push_back(Case{&t, label, t.ne[0], t.ne[1]});
    };
    for (const auto& lw : layers_) {
        consider(lw.attn_q, "attn_q");
        consider(lw.attn_k, "attn_k");
        consider(lw.attn_v, "attn_v");
        consider(lw.attn_output, "attn_output");
        consider(lw.indexer_q_proj, "indexer_q_proj");
        consider(lw.indexer_k_proj, "indexer_k_proj");
        consider(lw.ffn_gate_inp, "ffn_gate_inp");
        consider(lw.ffn_gate_shexp, "ffn_gate_shexp");
        consider(lw.ffn_up_shexp, "ffn_up_shexp");
        consider(lw.ffn_down_shexp, "ffn_down_shexp");
        consider(lw.hc_attn_down_inject, "hc_attn_down_inject");
        consider(lw.hc_attn_up, "hc_attn_up");
        if (lw.ssm_out.buffer != VK_NULL_HANDLE) consider(lw.ssm_out, "ssm_out");
        if (lw.attn_qkv_gate.buffer != VK_NULL_HANDLE) consider(lw.attn_qkv_gate, "attn_qkv_gate");
        if (lw.ple_conv1d.buffer != VK_NULL_HANDLE) consider(lw.ple_conv1d, "ple_conv1d");
    }
    consider(output_, "output");

    bool all_ok = true;
    const uint32_t max_rows = 4;
    for (const auto& c : cases) {
        const uint32_t K = c.K, N = c.N;
        GpuTensor x = alloc_->alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(max_rows) * K * sizeof(float), GgmlType::F32);
        GpuTensor y1 = alloc_->alloc(MemoryPoolKind::DeviceLocal, static_cast<uint64_t>(max_rows) * N * sizeof(float), GgmlType::F32);
        GpuTensor y2 = alloc_->alloc(MemoryPoolKind::DeviceLocal, static_cast<uint64_t>(max_rows) * max_rows * N * sizeof(float), GgmlType::F32);
        GpuTensor h1 = alloc_->alloc(MemoryPoolKind::HostCached, static_cast<uint64_t>(max_rows) * N * sizeof(float), GgmlType::F32);
        GpuTensor h2 = alloc_->alloc(MemoryPoolKind::HostCached, static_cast<uint64_t>(max_rows) * max_rows * N * sizeof(float), GgmlType::F32);

        float* xm = static_cast<float*>(x.mapped);
        uint32_t rng = 12345u;
        for (uint64_t i = 0; i < static_cast<uint64_t>(max_rows) * K; ++i) {
            rng = rng * 1664525u + 1013904223u;
            xm[i] = (static_cast<float>(rng >> 8) / 16777216.0f - 0.5f) * 2.0f;
        }

        auto record = [&](VkCommandBuffer cmd) {
            for (uint32_t m = 0; m < max_rows; ++m) {
                cmd_gemv(cmd, *c.w, K, N, x.addr + static_cast<uint64_t>(m) * K * sizeof(float),
                         y1.addr + static_cast<uint64_t>(m) * N * sizeof(float));
                ctx_->cmd_barrier_compute_to_compute(cmd);
            }
            for (uint32_t m = 1; m <= max_rows; ++m) {
                cmd_gemv_multi(cmd, *c.w, K, N, x.addr,
                               y2.addr + static_cast<uint64_t>(m - 1) * max_rows * N * sizeof(float),
                               m, K, N);
                ctx_->cmd_barrier_compute_to_compute(cmd);
            }
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);
            VkBufferCopy c1{};
            c1.srcOffset = y1.buffer_offset;
            c1.dstOffset = h1.buffer_offset;
            c1.size = static_cast<uint64_t>(max_rows) * N * sizeof(float);
            vkCmdCopyBuffer(cmd, y1.buffer, h1.buffer, 1, &c1);
            VkBufferCopy c2{};
            c2.srcOffset = y2.buffer_offset;
            c2.dstOffset = h2.buffer_offset;
            c2.size = static_cast<uint64_t>(max_rows) * max_rows * N * sizeof(float);
            vkCmdCopyBuffer(cmd, y2.buffer, h2.buffer, 1, &c2);
            ctx_->cmd_barrier_transfer_to_host(cmd);
        };

        VkCommandBuffer cmd = cmd_state_->cmd_a;
        vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(gemv_parity)");
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(gemv_parity)");
        record(cmd);
        vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(gemv_parity)");
        ctx_->submit_and_wait(cmd);

        const float* p1 = static_cast<const float*>(h1.mapped);
        const float* p2 = static_cast<const float*>(h2.mapped);
        for (uint32_t m = 1; m <= max_rows; ++m) {
            float maxd = 0.0f;
            uint32_t worst = 0;
            for (uint32_t r = 0; r < m; ++r) {
                for (uint32_t i = 0; i < N; ++i) {
                    const float a = p1[static_cast<size_t>(r) * N + i];
                    const float b = p2[static_cast<size_t>(m - 1) * max_rows * N + static_cast<size_t>(r) * N + i];
                    const float dd = std::fabs(a - b);
                    if (dd > maxd) { maxd = dd; worst = i; }
                }
            }
            const bool ok = maxd < 1e-4f;
            all_ok = all_ok && ok;
            if (trace) {
                std::printf("[gemv-parity] %-20s type=%-7s K=%-5u N=%-7u M=%u max|d|=%.3e %s\n",
                            c.label, ggml_type_name(c.w->type), K, N, m, maxd, ok ? "PASS" : "FAIL");
            }
        }
    }
    return all_ok;
}

void VkQwen4Model::snapshot_state() {
    if (snap_regions_.empty()) return;
    VkCommandBuffer cmd = cmd_state_->cmd_a;
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(snapshot)");
    {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(snapshot)");
    }
    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &dep);
    }
    for (const auto& r : snap_regions_) {
        VkBufferCopy c{};
        c.srcOffset = r.src->buffer_offset;
        c.dstOffset = d_snap_.buffer_offset + r.offset;
        c.size = r.bytes;
        vkCmdCopyBuffer(cmd, r.src->buffer, d_snap_.buffer, 1, &c);
    }
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(snapshot)");
    ctx_->submit_and_wait(cmd);
    snap_pos_ = pos_;
    snap_prev_tokens_[0] = prev_tokens_[0];
    snap_prev_tokens_[1] = prev_tokens_[1];
    snap_mtp_pos_ = mtp_pos_;
}

void VkQwen4Model::restore_state() {
    if (snap_regions_.empty()) return;
    VkCommandBuffer cmd = cmd_state_->cmd_a;
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(restore)");
    {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(restore)");
    }
    for (const auto& r : snap_regions_) {
        VkBufferCopy c{};
        c.srcOffset = d_snap_.buffer_offset + r.offset;
        c.dstOffset = r.src->buffer_offset;
        c.size = r.bytes;
        vkCmdCopyBuffer(cmd, d_snap_.buffer, r.src->buffer, 1, &c);
    }
    ctx_->cmd_barrier_transfer_to_compute(cmd);
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(restore)");
    ctx_->submit_and_wait(cmd);
    pos_ = snap_pos_;
    prev_tokens_[0] = snap_prev_tokens_[0];
    prev_tokens_[1] = snap_prev_tokens_[1];
    mtp_pos_ = snap_mtp_pos_;
}

} // namespace qwen4
