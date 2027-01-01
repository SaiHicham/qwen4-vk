#include "qwen4/vk_model.hpp"
#include "qwen4/vk_greedy.hpp"
#include "qwen4/quant.hpp"

#include <windows.h>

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

struct Q6KGemvPC {
    uint64_t a_ptr = 0;
    uint64_t x_ptr = 0;
    uint64_t y_ptr = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t flags = 0;
    uint32_t batch_m = 1;
    uint32_t in_stride = 0;
    uint32_t out_stride = 0;
    uint64_t row_ids_bda = 0;
};
static_assert(sizeof(Q6KGemvPC) == 56);

struct DraftStepResult {
    uint32_t token_id = 0;
    float prob = 0.0f;
};
static_assert(sizeof(DraftStepResult) == 8);

struct ArgmaxF32PC {
    uint64_t logits_ptr = 0;
    uint64_t row_ids_bda = 0;
    uint64_t out_ptr = 0;
    uint64_t scratch_ptr = 0;
    uint32_t N = 0;
    uint32_t step_idx = 0;
};
static_assert(sizeof(ArgmaxF32PC) == 40);

struct GreedyArgmaxHook {
    uint32_t token_id = 0;
};
thread_local GreedyArgmaxHook* g_greedy_hook = nullptr;

struct EmbLookupBf16PC {
    uint64_t embd_ptr = 0;
    uint64_t out_ptr = 0;
    uint64_t tok_id_ptr = 0;
    uint32_t N = 0;
    uint32_t fixed_tok_id = 0;
};
static_assert(sizeof(EmbLookupBf16PC) == 32);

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

struct HcWriteRmsNormPC {
    uint64_t r_ptr = 0;
    uint64_t block_out_ptr = 0;
    uint64_t inject_ptr = 0;
    uint64_t w_ptr = 0;
    uint64_t y_ptr = 0;
    uint64_t cpu_moe_ptr = 0;
    uint64_t sh_out_ptr = 0;
    uint64_t sh_logit_ptr = 0;
    uint32_t cols = 0;
    uint32_t groups = 0;
    float eps = 1e-6f;
    uint32_t inject_stride = 0;
    uint32_t flags = 0;
    uint32_t _pad = 0;
};
static_assert(sizeof(HcWriteRmsNormPC) == 88);

struct Bf16GemvPack4PC {
    uint64_t a0_ptr = 0;
    uint64_t a1_ptr = 0;
    uint64_t a2_ptr = 0;
    uint64_t a3_ptr = 0;
    uint64_t y0_ptr = 0;
    uint64_t y1_ptr = 0;
    uint64_t y2_ptr = 0;
    uint64_t y3_ptr = 0;
    uint64_t x_ptr = 0;
    uint32_t K = 0;
    uint32_t N0 = 0;
    uint32_t N1 = 0;
    uint32_t N2 = 0;
    uint32_t N3 = 0;
    uint32_t batch_m = 1;
    uint32_t in_stride = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(Bf16GemvPack4PC) == 104);

struct F32GemvPack2PC {
    uint64_t a0_ptr = 0;
    uint64_t a1_ptr = 0;
    uint64_t y0_ptr = 0;
    uint64_t y1_ptr = 0;
    uint64_t x_ptr = 0;
    uint32_t K = 0;
    uint32_t N0 = 0;
    uint32_t N1 = 0;
    uint32_t batch_m = 1;
    uint32_t in_stride = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(F32GemvPack2PC) == 64);

struct Q8GateUpSiluPC {
    uint64_t a_gate_ptr = 0;
    uint64_t a_up_ptr = 0;
    uint64_t x_ptr = 0;
    uint64_t y_ptr = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t batch_m = 1;
    uint32_t in_stride = 0;
    uint32_t out_stride = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(Q8GateUpSiluPC) == 56);

struct HcDownSiluPC {
    uint64_t a_ptr = 0;
    uint64_t x_ptr = 0;
    uint64_t lo_ptr = 0;
    uint64_t raw_ptr = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t LR = 0;
    uint32_t HC = 0;
    uint32_t batch_m = 0;
    uint32_t in_stride = 0;
    uint32_t lo_stride = 0;
    uint32_t raw_stride = 0;
};
static_assert(sizeof(HcDownSiluPC) == 64);

struct HcUpMixPC {
    uint64_t a_ptr = 0;
    uint64_t hc_lo_ptr = 0;
    uint64_t xn_ptr = 0;
    uint64_t out_ptr = 0;
    uint32_t K = 0;
    uint32_t N_embd = 0;
    uint32_t HC = 0;
    uint32_t batch_m = 0;
    uint32_t lo_stride = 0;
    uint32_t xn_stride = 0;
    uint32_t out_stride = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(HcUpMixPC) == 64);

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
    uint64_t hist_snap_ptr = 0;
    uint64_t hist_snap_stride = 0;
};
static_assert(sizeof(PleLayer1PC) == 72);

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
    uint64_t slot_bda_ptr = 0;
    uint64_t host_bda_ptr = 0;
    uint64_t chosen_out_ptr = 0;
    uint32_t n_expert = 0;
    uint32_t k_used = 0;
    uint32_t hidden_n = 0;
    uint32_t flags = 0;
    uint32_t slot_base_idx = 0;
    uint32_t gate_stride_u32 = 0;
    uint32_t up_stride_u32 = 0;
    uint32_t _pad1 = 0;
};
static_assert(sizeof(SoftmaxTopK8PC) == 112);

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
    uint64_t hot_ptr = 0;
    uint32_t hot_max_blocks = 0;
    uint32_t n_splits = 1;
    uint64_t split_scratch_ptr = 0;
};
static_assert(sizeof(QsaDecodePC) == 120);

struct KvPromotePC {
    uint64_t page_table_ptr = 0;
    uint64_t hot_desc_ptr = 0;
    uint64_t sel_blocks_ptr = 0;
    uint64_t miss_list_ptr = 0;
    uint32_t n_sel = 0;
    uint32_t max_blocks = 0;
    uint32_t min_block = 0;
    uint32_t mode = 0;
    uint32_t hot_blocks = 0;
    uint32_t _pad = 0;
};
static_assert(sizeof(KvPromotePC) == 56);

struct KvInt4EncodePC {
    uint64_t k_tail_ptr = 0;
    uint64_t v_tail_ptr = 0;
    uint64_t k_batch_ptr = 0;
    uint64_t v_batch_ptr = 0;
    uint64_t page_table_ptr = 0;
    uint32_t chunk_start = 0;
    uint32_t n_chunks = 0;
    uint32_t pos_batch = 0;
    uint32_t batch_len = 0;
    uint32_t v_chunk_size = 64u;
    uint32_t _pad = 0u;
};
static_assert(sizeof(KvInt4EncodePC) == 64);

struct QsaDecodeInt4AuxPC {
    uint64_t q_full_ptr = 0;
    uint64_t k_cur_ptr = 0;
    uint64_t v_cur_ptr = 0;
    uint64_t q_norm_ptr = 0;
    uint64_t k_norm_ptr = 0;
    uint64_t q_cur_ptr = 0;
    uint64_t k_tail_ptr = 0;
    uint64_t v_tail_ptr = 0;
    uint64_t rope_inv_freq_ptr = 0;
    uint64_t attn_out_ptr = 0;
    uint64_t split_scratch_ptr = 0;
    uint32_t pos = 0;
    uint32_t mode = 0;
    uint32_t n_splits = 1u;
    float    eps = 1e-6f;
};
static_assert(sizeof(QsaDecodeInt4AuxPC) == 104);

struct QsaDecodeInt4PC {
    uint64_t q_full_ptr = 0;
    uint64_t q_cur_ptr = 0;
    uint64_t page_table_ptr = 0;
    uint64_t k_tail_ptr = 0;
    uint64_t v_tail_ptr = 0;
    uint64_t sel_blocks_ptr = 0;
    uint64_t attn_out_ptr = 0;
    uint64_t hot_ptr = 0;
    uint64_t split_scratch_ptr = 0;
    uint32_t pos = 0;
    uint32_t committed_q_len = 0;
    uint32_t hot_max_blocks = 0;
    uint32_t hot_max_chunks = 0;
    uint32_t n_splits = 1u;
    uint32_t _pad = 0u;
};
static_assert(sizeof(QsaDecodeInt4PC) == 96);

struct QsaPrefillInt4PC {
    uint64_t q_full_ptr = 0;
    uint64_t k_cur_ptr = 0;
    uint64_t v_cur_ptr = 0;
    uint64_t q_norm_ptr = 0;
    uint64_t k_norm_ptr = 0;
    uint64_t q_cur_ptr = 0;
    uint64_t page_table_ptr = 0;
    uint64_t k_tail_ptr = 0;
    uint64_t v_tail_ptr = 0;
    uint64_t rope_inv_freq_ptr = 0;
    uint64_t sel_blocks_ptr = 0;
    uint64_t attn_out_ptr = 0;
    uint32_t pos = 0;
    uint32_t n_tok = 0;
    uint32_t committed_q_len = 0;
    uint32_t mode = 0;
    uint32_t use_sparse = 0;
    uint32_t v_chunk_size = 64u;
    uint32_t write_tail_start = 0xFFFFFFFFu;
    float    eps = 1e-6f;
};
static_assert(sizeof(QsaPrefillInt4PC) == 128);

struct KvPromoteInt4PC {
    uint64_t page_table_ptr = 0;
    uint64_t hot_desc_ptr = 0;
    uint64_t sel_blocks_ptr = 0;
    uint64_t b_miss_list_ptr = 0;
    uint64_t c_miss_list_ptr = 0;
    uint32_t n_sel = 0;
    uint32_t committed_blocks = 0;
    uint32_t max_blocks = 0;
    uint32_t max_chunks = 0;
    uint32_t min_block = 0;
    uint32_t mode = 0;
    uint32_t hot_blocks = 0;
    uint32_t hot_chunks = 0;
    uint32_t v_chunk_size = 64u;
    uint32_t _pad = 0u;
};
static_assert(sizeof(KvPromoteInt4PC) == 80);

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
    uint64_t tail_snap_ptr = 0;
    uint64_t tail_snap_stride = 0;
};
static_assert(sizeof(QsaIndexPC) == 128);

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

struct CoopGemmDensePC {
    uint64_t a_ptr = 0;
    uint64_t b_ptr = 0;
    uint64_t c_ptr = 0;
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t lda = 0;
    uint32_t ldc = 0;
    uint32_t flags = 0;
};
static_assert(sizeof(CoopGemmDensePC) == 48);

struct CoopGemmIqPC {
    uint64_t a_ptr = 0;
    uint64_t b_ptr = 0;
    uint64_t c_ptr = 0;
    uint64_t grid_ptr = 0;
    uint64_t signs_ptr = 0;
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t lda = 0;
    uint32_t ldc = 0;
    uint32_t flags = 0;
};
static_assert(sizeof(CoopGemmIqPC) == 64);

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

struct alignas(8) VerifyMoeEntry {
    uint64_t gate_ptr = 0;
    uint64_t up_ptr = 0;
    uint64_t down_ptr = 0;
    float    weights[4] = {};
    uint32_t tok_mask = 0;
    uint32_t _pad = 0;
};
static_assert(sizeof(VerifyMoeEntry) == 48);

struct alignas(8) VerifyMoeTable {
    VerifyMoeEntry entries[32];
    uint32_t count = 0;
    uint32_t batch_m = 0;
    uint32_t k_used = 0;
    uint32_t _pad = 0;
    uint32_t tok_idx[32] = {};
    float    tok_w[32] = {};
};
static_assert(sizeof(VerifyMoeTable) == 1808);

struct VerifyGroupPC {
    uint64_t router_out_ptr = 0;
    uint64_t cache_map_ptr = 0;
    uint64_t slot_bda_ptr = 0;
    uint64_t host_bda_ptr = 0;
    uint64_t layer_meta_ptr = 0;
    uint64_t verify_table_ptr = 0;
    uint64_t chosen_out_ptr = 0;
    uint32_t B = 0;
    uint32_t k_used = 0;
    uint32_t slot_base_idx = 0;
    uint32_t chosen_tok_stride = 0;
};
static_assert(sizeof(VerifyGroupPC) == 72);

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
    uint64_t snap_ptr = 0;
    uint64_t snap_stride = 0;
};
static_assert(sizeof(GdnPrefillPC) == 120);

struct EmbBcastPC {
    uint64_t src_ptr = 0;
    uint64_t dst_ptr = 0;
    uint32_t N = 0;
    uint32_t HC = 0;
    uint32_t B = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(EmbBcastPC) == 32);

struct HcPrefillOpsPC {
    uint64_t a_ptr = 0;
    uint64_t b_ptr = 0;
    uint64_t out0_ptr = 0;
    uint64_t out1_ptr = 0;
    uint32_t N = 0;
    uint32_t HC = 0;
    uint32_t mode = 0;
    uint32_t stride_a = 0;
    float eps = 1e-6f;
    uint32_t pad = 0;
    uint64_t c_ptr = 0;
    uint64_t d_ptr = 0;
};
static_assert(sizeof(HcPrefillOpsPC) == 72);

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
constexpr uint64_t kPfChunkScale    = VkQwen4Model::kPrefillChunk / 256u;
constexpr uint64_t kPfWorkPoolBytes = kPfChunkScale * (30ull * kPfMiB + 512ull * kPfKiB);
constexpr uint64_t kPfShGateOff     = 0ull;
constexpr uint64_t kPfShUpOff       = kPfChunkScale * 512ull * kPfKiB;
constexpr uint64_t kPfShGateF16Off  = kPfChunkScale * 1024ull * kPfKiB;
constexpr uint64_t kPfShOutOff      = kPfChunkScale * 1280ull * kPfKiB;
constexpr uint64_t kPfShScalarOff   = kPfChunkScale * 3328ull * kPfKiB;
constexpr uint64_t kPfRouterOff     = kPfChunkScale * 3328ull * kPfKiB + kPfChunkScale * 1024ull;
constexpr uint64_t kPfGpuMoeSumOff  = kPfChunkScale * 4ull * kPfMiB;
constexpr uint64_t kPfMoeDownOff    = kPfChunkScale * 6ull * kPfMiB;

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
    GpuTensor d_idx_topk_scratch; // <= 0.26 MiB @ 128K, reused across all 10 QSA layers
    GpuTensor d_argmax_scratch;   // 8 KiB (up to 8 rows x 1 KiB/row, max 64 WGs/row)
    GpuTensor d_argmax_out;       // 64 B DeviceLocal scalar output
    GpuTensor hc_argmax_out;      // 64 B HostCached scalar readback
};

enum class DenseProfKind : uint8_t {
    F32 = 0, BF16, Q8_0, Q4_K, Q5_K, Q6_K_Trunk, Q6_K_Head, IQ4_XS,
    RMSNorm, HC, HC_WriteRN, HC_Down, HC_Up, PLE, GDN, GDN_Scan, GDN_Norm, QSA,
    QSA_Idx1, QSA_Idx2, KV_P12, KV_P3, QSA_Dec,
    RouterSiLU, Transfer, Count
};

struct VkQwen4Model::DenseProfiler {
    TimestampQueryPool* tpool = nullptr;
    uint32_t next_q = 200;
    struct Span { uint32_t q0; uint32_t q1; DenseProfKind kind; };
    std::vector<Span> spans;

    uint32_t mark(VkCommandBuffer cmd) {
        if (next_q >= 2048u) return 2047u;
        const uint32_t q = next_q++;
        tpool->write(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, q);
        return q;
    }
    void add(uint32_t q0, uint32_t q1, DenseProfKind k) {
        if (q1 > q0 && q1 < 2048u) spans.push_back({q0, q1, k});
    }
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

    ctx.destroy_pipeline(f32_gemv_multi);
    ctx.destroy_pipeline(bf16_gemv_multi);
    ctx.destroy_pipeline(q8_0_gemv_multi);
    ctx.destroy_pipeline(q4_k_gemv_multi);
    ctx.destroy_pipeline(q5_k_gemv_multi);
    ctx.destroy_pipeline(q6_k_gemv_multi);
    ctx.destroy_pipeline(q4_k_gemv_m2);
    ctx.destroy_pipeline(q5_k_gemv_m2);
    ctx.destroy_pipeline(q6_k_gemv_m2);
    ctx.destroy_pipeline(iq4_xs_gemv_m2);
    ctx.destroy_pipeline(q4_k_gemv_m3);
    ctx.destroy_pipeline(q5_k_gemv_m3);
    ctx.destroy_pipeline(q6_k_gemv_m3);
    ctx.destroy_pipeline(iq4_xs_gemv_m3);
    ctx.destroy_pipeline(q4_k_gemv_m4);
    ctx.destroy_pipeline(q5_k_gemv_m4);
    ctx.destroy_pipeline(q6_k_gemv_m4);
    ctx.destroy_pipeline(iq4_xs_gemv_m4);

    ctx.destroy_pipeline(iq4_xs_gemv_multi);

    ctx.destroy_pipeline(bf16_gemv_pack4);
    ctx.destroy_pipeline(bf16_gemv_pack4_m2);
    ctx.destroy_pipeline(bf16_gemv_pack4_m3);
    ctx.destroy_pipeline(bf16_gemv_pack4_m4);
    ctx.destroy_pipeline(bf16_gemv_pack4_multi);
    ctx.destroy_pipeline(f32_gemv_pack2);
    ctx.destroy_pipeline(f32_gemv_pack2_m2);
    ctx.destroy_pipeline(f32_gemv_pack2_m3);
    ctx.destroy_pipeline(f32_gemv_pack2_m4);
    ctx.destroy_pipeline(f32_gemv_pack2_multi);
    ctx.destroy_pipeline(q8_0_gate_up_silu);
    ctx.destroy_pipeline(q8_0_gate_up_silu_m2);
    ctx.destroy_pipeline(q8_0_gate_up_silu_m3);
    ctx.destroy_pipeline(q8_0_gate_up_silu_m4);
    ctx.destroy_pipeline(q8_0_gate_up_silu_multi);

    ctx.destroy_pipeline(iq1_m_moe);
    ctx.destroy_pipeline(iq2_xxs_moe);
    ctx.destroy_pipeline(iq2_xs_moe);
    ctx.destroy_pipeline(iq2_s_moe);
    ctx.destroy_pipeline(iq3_xxs_moe);
    ctx.destroy_pipeline(iq3_s_moe);
    ctx.destroy_pipeline(q4_k_moe);

    ctx.destroy_pipeline(iq1_m_moe_multi);
    ctx.destroy_pipeline(iq2_xxs_moe_multi);
    ctx.destroy_pipeline(iq2_xs_moe_multi);
    ctx.destroy_pipeline(iq2_s_moe_multi);
    ctx.destroy_pipeline(iq3_xxs_moe_multi);
    ctx.destroy_pipeline(iq3_s_moe_multi);
    ctx.destroy_pipeline(verify_moe_group);

    ctx.destroy_pipeline(rms_norm);
    ctx.destroy_pipeline(hc_mix_gate);
    ctx.destroy_pipeline(hc_write);
    ctx.destroy_pipeline(hc_write_rms_norm);
    ctx.destroy_pipeline(hc_down_silu);
    ctx.destroy_pipeline(hc_down_silu_m2);
    ctx.destroy_pipeline(hc_down_silu_m3);
    ctx.destroy_pipeline(hc_down_silu_m4);
    ctx.destroy_pipeline(hc_down_silu_multi);
    ctx.destroy_pipeline(hc_up_mix);
    ctx.destroy_pipeline(hc_up_mix_m2);
    ctx.destroy_pipeline(hc_up_mix_m3);
    ctx.destroy_pipeline(hc_up_mix_m4);
    ctx.destroy_pipeline(hc_up_mix_multi);
    ctx.destroy_pipeline(ple_layer1);
    ctx.destroy_pipeline(silu_mul);
    ctx.destroy_pipeline(softmax_topk8);
    ctx.destroy_pipeline(argmax_f32);
    ctx.destroy_pipeline(emb_lookup_bf16);
    ctx.destroy_pipeline(gdn_step);
    ctx.destroy_pipeline(qsa_decode);
    ctx.destroy_pipeline(qsa_index);
    ctx.destroy_pipeline(kv_promote);
    ctx.destroy_pipeline(kv_int4_asym_encode);
    ctx.destroy_pipeline(qsa_decode_int4_aux);
    ctx.destroy_pipeline(qsa_decode_int4_dense);
    ctx.destroy_pipeline(qsa_decode_int4_sparse);
    ctx.destroy_pipeline(qsa_prefill_int4);
    ctx.destroy_pipeline(qsa_prefill_fa_int4);
    ctx.destroy_pipeline(kv_promote_int4);

    ctx.destroy_pipeline(f32_to_f16);
    ctx.destroy_pipeline(dequant_dense_f16);
    ctx.destroy_pipeline(dequant_iq_f16);
    ctx.destroy_pipeline(coop_gemm);
    ctx.destroy_pipeline(coop_gemm_f32);
    ctx.destroy_pipeline(coop_gemm_bf16);
    ctx.destroy_pipeline(coop_gemm_q8_0);
    ctx.destroy_pipeline(coop_gemm_q4_k);
    ctx.destroy_pipeline(coop_gemm_q5_k);
    ctx.destroy_pipeline(coop_gemm_q6_k);
    ctx.destroy_pipeline(coop_gemm_iq4_xs);
    ctx.destroy_pipeline(coop_gemm_iq2_xxs);
    ctx.destroy_pipeline(coop_gemm_iq2_xs);
    ctx.destroy_pipeline(coop_gemm_iq2_s);
    ctx.destroy_pipeline(coop_gemm_iq3_xxs);
    ctx.destroy_pipeline(coop_gemm_iq3_s);
    ctx.destroy_pipeline(coop_gemm_iq1_m);
    ctx.destroy_pipeline(coop_gemm_iq2_s_nolut);
    ctx.destroy_pipeline(coop_gemm_iq1_m_nolut);
    ctx.destroy_pipeline(coop_gemm_f32_bm64);
    ctx.destroy_pipeline(coop_gemm_bf16_bm64);
    ctx.destroy_pipeline(coop_gemm_q8_0_bm64);
    ctx.destroy_pipeline(coop_gemm_q4_k_bm64);
    ctx.destroy_pipeline(coop_gemm_q5_k_bm64);
    ctx.destroy_pipeline(coop_gemm_q6_k_bm64);
    ctx.destroy_pipeline(coop_gemm_iq4_xs_bm64);
    for (int i = 0; i < 7; ++i) {
        ctx.destroy_pipeline(coop_gemm_dense_bm128[i]);
        ctx.destroy_pipeline(coop_gemm_dense_bm128_bn128[i]);
        ctx.destroy_pipeline(coop_gemm_dense_bm64_bn128[i]);
    }
    ctx.destroy_pipeline(coop_gemm_iq2_xxs_bm64);
    ctx.destroy_pipeline(coop_gemm_iq2_xs_bm64);
    ctx.destroy_pipeline(coop_gemm_iq2_s_nolut_bm64);
    ctx.destroy_pipeline(coop_gemm_iq3_xxs_bm64);
    ctx.destroy_pipeline(coop_gemm_iq3_s_bm64);
    ctx.destroy_pipeline(coop_gemm_iq1_m_nolut_bm64);
    ctx.destroy_pipeline(coop_gemm_iq2_xxs_bm128);
    ctx.destroy_pipeline(coop_gemm_iq2_xs_bm128);
    ctx.destroy_pipeline(coop_gemm_iq2_s_nolut_bm128);
    ctx.destroy_pipeline(coop_gemm_iq3_xxs_bm128);
    ctx.destroy_pipeline(coop_gemm_iq3_s_bm128);
    ctx.destroy_pipeline(coop_gemm_iq1_m_nolut_bm128);
    ctx.destroy_pipeline(moe_batch_ops);
    ctx.destroy_pipeline(gdn_prefill);
    ctx.destroy_pipeline(gdn_prefill_zbar_c4);
    ctx.destroy_pipeline(hc_prefill_ops);
    ctx.destroy_pipeline(qsa_prefill);
    ctx.destroy_pipeline(qsa_prefill_fa);
    ctx.destroy_pipeline(emb_bcast);
}

VkQwen4Model VkQwen4Model::load(
    VkContext& ctx,
    const GgufArchive& archive,
    const std::string& shader_dir,
    uint32_t max_seq_len,
    uint64_t requested_cache_mib,
    bool enable_mtp,
    KvCacheMode kv_mode) {
    return VkQwen4Model(ctx, archive, shader_dir, max_seq_len, requested_cache_mib, enable_mtp, kv_mode);
}

VkQwen4Model::VkQwen4Model(
    VkContext& ctx,
    const GgufArchive& archive,
    const std::string& shader_dir,
    uint32_t max_seq_len,
    uint64_t requested_cache_mib,
    bool enable_mtp,
    KvCacheMode kv_mode)
    : ctx_(&ctx),
      cfg_(Qwen4Config::from_gguf(archive)),
      max_seq_len_(std::min<uint32_t>(std::max<uint32_t>(1u, max_seq_len), kKvMaxPages * kKvPageTokens)),
      max_kv_pages_(std::min<uint32_t>(kKvMaxPages, div_ceil(max_seq_len_, kKvPageTokens))),
      kv_offload_([]() {
          const char* s = std::getenv("QWEN4_KV_OFFLOAD");
          return (s == nullptr || s[0] == '\0') ? true : (std::strcmp(s, "0") != 0);
      }()),
      kv_mode_(kv_mode),
      kv_hot_blocks_([]() -> uint32_t {
          const char* s = std::getenv("QWEN4_KV_HOT_BLOCKS");
          if (s == nullptr || s[0] == '\0') return kKvHotBlocks;
          const long v = std::strtol(s, nullptr, 10);
          if (v >= 2048 && v <= 4096 && (v & (v - 1)) == 0) return static_cast<uint32_t>(v);
          return kKvHotBlocks;
      }()),
      kv_promote_wgs_([]() -> uint32_t {
          const char* s = std::getenv("QWEN4_KV_PROMOTE_WGS");
          if (s == nullptr || s[0] == '\0') return 128u;
          const long v = std::strtol(s, nullptr, 10);
          if (v >= 1 && v <= 512) return static_cast<uint32_t>(v);
          return 128u;
      }()),
      qsa_dec_splits_([]() -> uint32_t {
          const char* s = std::getenv("QWEN4_QSA_DEC_SPLITS");
          if (s == nullptr || s[0] == '\0') return 16u;
          const long v = std::strtol(s, nullptr, 10);
          if (v >= 1 && v <= 32) return static_cast<uint32_t>(v);
          return 16u;
      }()),
      enable_mtp_(enable_mtp) {
    static_assert(kKvHotBlocks <= 4096u && kKvHotChunks <= 2048u,
                  "kv_promote_int4_c64 LDS pin bitmaps support at most 4096 block slots and 2048 chunk slots");
    if (kv_hot_blocks_ > 4096u) kv_hot_blocks_ = 4096u;
    if (kv_hot_chunks_ > 2048u) kv_hot_chunks_ = 2048u;
    try {
        VkAllocatorConfig acfg;
        acfg.device_slab_bytes = 256ull * 1024ull * 1024ull;
        acfg.rebar_slab_bytes = 4ull * 1024ull * 1024ull;
        acfg.staging_ring_bytes = VkAllocator::kDefaultStagingRingBytes;
        alloc_ = std::make_unique<VkAllocator>(*ctx_, acfg);

        auto spv = [&](const char* stem) -> std::string {
            return (std::filesystem::path(shader_dir) / (std::string(stem) + ".spv")).string();
        };

        const uint32_t spec_m1 = 0u;
        const uint32_t spec_mm = 1u;
        const uint32_t spec_m2 = 2u;
        const uint32_t spec_m3 = 3u;
        const uint32_t spec_m4 = 4u;
        VkSpecializationMapEntry spec_entry{};
        spec_entry.constantID = 0;
        spec_entry.offset = 0;
        spec_entry.size = sizeof(uint32_t);
        VkSpecializationInfo spec_info_m1{1, &spec_entry, sizeof(uint32_t), &spec_m1};
        VkSpecializationInfo spec_info_mm{1, &spec_entry, sizeof(uint32_t), &spec_mm};
        VkSpecializationInfo spec_info_m2{1, &spec_entry, sizeof(uint32_t), &spec_m2};
        VkSpecializationInfo spec_info_m3{1, &spec_entry, sizeof(uint32_t), &spec_m3};
        VkSpecializationInfo spec_info_m4{1, &spec_entry, sizeof(uint32_t), &spec_m4};

        pipes_.f32_gemv     = ctx_->create_compute_pipeline(spv("f32_gemv"),     sizeof(GemvPC), &spec_info_m1);
        pipes_.bf16_gemv    = ctx_->create_compute_pipeline(spv("bf16_gemv"),    sizeof(GemvPC), &spec_info_m1);
        pipes_.q8_0_gemv    = ctx_->create_compute_pipeline(spv("q8_0_gemv"),    sizeof(GemvPC), &spec_info_m1);
        pipes_.q4_k_gemv    = ctx_->create_compute_pipeline(spv("q4_k_gemv"),    sizeof(GemvPC), &spec_info_m1);
        pipes_.q5_k_gemv    = ctx_->create_compute_pipeline(spv("q5_k_gemv"),    sizeof(GemvPC), &spec_info_m1);
        pipes_.q6_k_gemv    = ctx_->create_compute_pipeline(spv("q6_k_gemv"),    sizeof(Q6KGemvPC), &spec_info_m1);
        pipes_.iq4_xs_gemv  = ctx_->create_compute_pipeline(spv("iq4_xs_gemv"),  sizeof(GemvPC), &spec_info_m1);

        pipes_.q4_k_gemv_m2    = ctx_->create_compute_pipeline(spv("q4_k_gemv"),    sizeof(GemvPC), &spec_info_m2);
        pipes_.q5_k_gemv_m2    = ctx_->create_compute_pipeline(spv("q5_k_gemv"),    sizeof(GemvPC), &spec_info_m2);
        pipes_.q6_k_gemv_m2    = ctx_->create_compute_pipeline(spv("q6_k_gemv"),    sizeof(Q6KGemvPC), &spec_info_m2);
        pipes_.iq4_xs_gemv_m2  = ctx_->create_compute_pipeline(spv("iq4_xs_gemv"),  sizeof(GemvPC), &spec_info_m2);

        pipes_.q4_k_gemv_m3    = ctx_->create_compute_pipeline(spv("q4_k_gemv"),    sizeof(GemvPC), &spec_info_m3);
        pipes_.q5_k_gemv_m3    = ctx_->create_compute_pipeline(spv("q5_k_gemv"),    sizeof(GemvPC), &spec_info_m3);
        pipes_.q6_k_gemv_m3    = ctx_->create_compute_pipeline(spv("q6_k_gemv"),    sizeof(Q6KGemvPC), &spec_info_m3);
        pipes_.iq4_xs_gemv_m3  = ctx_->create_compute_pipeline(spv("iq4_xs_gemv"),  sizeof(GemvPC), &spec_info_m3);

        pipes_.q4_k_gemv_m4    = ctx_->create_compute_pipeline(spv("q4_k_gemv"),    sizeof(GemvPC), &spec_info_m4);
        pipes_.q5_k_gemv_m4    = ctx_->create_compute_pipeline(spv("q5_k_gemv"),    sizeof(GemvPC), &spec_info_m4);
        pipes_.q6_k_gemv_m4    = ctx_->create_compute_pipeline(spv("q6_k_gemv"),    sizeof(Q6KGemvPC), &spec_info_m4);
        pipes_.iq4_xs_gemv_m4  = ctx_->create_compute_pipeline(spv("iq4_xs_gemv"),  sizeof(GemvPC), &spec_info_m4);

        pipes_.f32_gemv_multi     = ctx_->create_compute_pipeline(spv("f32_gemv"),     sizeof(GemvPC), &spec_info_mm);
        pipes_.bf16_gemv_multi    = ctx_->create_compute_pipeline(spv("bf16_gemv"),    sizeof(GemvPC), &spec_info_mm);
        pipes_.q8_0_gemv_multi    = ctx_->create_compute_pipeline(spv("q8_0_gemv"),    sizeof(GemvPC), &spec_info_mm);
        pipes_.q4_k_gemv_multi    = ctx_->create_compute_pipeline(spv("q4_k_gemv"),    sizeof(GemvPC), &spec_info_mm);
        pipes_.q5_k_gemv_multi    = ctx_->create_compute_pipeline(spv("q5_k_gemv"),    sizeof(GemvPC), &spec_info_mm);
        pipes_.q6_k_gemv_multi    = ctx_->create_compute_pipeline(spv("q6_k_gemv"),    sizeof(Q6KGemvPC), &spec_info_mm);
        pipes_.iq4_xs_gemv_multi  = ctx_->create_compute_pipeline(spv("iq4_xs_gemv"),  sizeof(GemvPC), &spec_info_mm);

        pipes_.bf16_gemv_pack4       = ctx_->create_compute_pipeline(spv("bf16_gemv_pack4"),   sizeof(Bf16GemvPack4PC), &spec_info_m1);
        pipes_.bf16_gemv_pack4_m2    = ctx_->create_compute_pipeline(spv("bf16_gemv_pack4"),   sizeof(Bf16GemvPack4PC), &spec_info_m2);
        pipes_.bf16_gemv_pack4_m3    = ctx_->create_compute_pipeline(spv("bf16_gemv_pack4"),   sizeof(Bf16GemvPack4PC), &spec_info_m3);
        pipes_.bf16_gemv_pack4_m4    = ctx_->create_compute_pipeline(spv("bf16_gemv_pack4"),   sizeof(Bf16GemvPack4PC), &spec_info_m4);
        pipes_.bf16_gemv_pack4_multi = ctx_->create_compute_pipeline(spv("bf16_gemv_pack4"),   sizeof(Bf16GemvPack4PC), &spec_info_mm);
        pipes_.f32_gemv_pack2        = ctx_->create_compute_pipeline(spv("f32_gemv_pack2"),    sizeof(F32GemvPack2PC),  &spec_info_m1);
        pipes_.f32_gemv_pack2_m2     = ctx_->create_compute_pipeline(spv("f32_gemv_pack2"),    sizeof(F32GemvPack2PC),  &spec_info_m2);
        pipes_.f32_gemv_pack2_m3     = ctx_->create_compute_pipeline(spv("f32_gemv_pack2"),    sizeof(F32GemvPack2PC),  &spec_info_m3);
        pipes_.f32_gemv_pack2_m4     = ctx_->create_compute_pipeline(spv("f32_gemv_pack2"),    sizeof(F32GemvPack2PC),  &spec_info_m4);
        pipes_.f32_gemv_pack2_multi  = ctx_->create_compute_pipeline(spv("f32_gemv_pack2"),    sizeof(F32GemvPack2PC),  &spec_info_mm);
        pipes_.q8_0_gate_up_silu       = ctx_->create_compute_pipeline(spv("q8_0_gate_up_silu"), sizeof(Q8GateUpSiluPC), &spec_info_m1);
        pipes_.q8_0_gate_up_silu_m2    = ctx_->create_compute_pipeline(spv("q8_0_gate_up_silu"), sizeof(Q8GateUpSiluPC), &spec_info_m2);
        pipes_.q8_0_gate_up_silu_m3    = ctx_->create_compute_pipeline(spv("q8_0_gate_up_silu"), sizeof(Q8GateUpSiluPC), &spec_info_m3);
        pipes_.q8_0_gate_up_silu_m4    = ctx_->create_compute_pipeline(spv("q8_0_gate_up_silu"), sizeof(Q8GateUpSiluPC), &spec_info_m4);
        pipes_.q8_0_gate_up_silu_multi = ctx_->create_compute_pipeline(spv("q8_0_gate_up_silu"), sizeof(Q8GateUpSiluPC), &spec_info_mm);

        pipes_.iq1_m_moe    = ctx_->create_compute_pipeline(spv("iq1_m_moe"),    sizeof(IqMoePC), &spec_info_m1);
        pipes_.iq2_xxs_moe  = ctx_->create_compute_pipeline(spv("iq2_xxs_moe"),  sizeof(IqMoePC), &spec_info_m1);
        pipes_.iq2_xs_moe   = ctx_->create_compute_pipeline(spv("iq2_xs_moe"),   sizeof(IqMoePC), &spec_info_m1);
        pipes_.iq2_s_moe    = ctx_->create_compute_pipeline(spv("iq2_s_moe"),    sizeof(IqMoePC), &spec_info_m1);
        pipes_.iq3_xxs_moe  = ctx_->create_compute_pipeline(spv("iq3_xxs_moe"),  sizeof(IqMoePC), &spec_info_m1);
        pipes_.iq3_s_moe    = ctx_->create_compute_pipeline(spv("iq3_s_moe"),    sizeof(IqMoePC), &spec_info_m1);
        pipes_.q4_k_moe     = ctx_->create_compute_pipeline(spv("q4_k_moe"),     sizeof(IqMoePC), &spec_info_m1);

        pipes_.iq1_m_moe_multi    = ctx_->create_compute_pipeline(spv("iq1_m_moe"),    sizeof(IqMoePC), &spec_info_mm);
        pipes_.iq2_xxs_moe_multi  = ctx_->create_compute_pipeline(spv("iq2_xxs_moe"),  sizeof(IqMoePC), &spec_info_mm);
        pipes_.iq2_xs_moe_multi   = ctx_->create_compute_pipeline(spv("iq2_xs_moe"),   sizeof(IqMoePC), &spec_info_mm);
        pipes_.iq2_s_moe_multi    = ctx_->create_compute_pipeline(spv("iq2_s_moe"),    sizeof(IqMoePC), &spec_info_mm);
        pipes_.iq3_xxs_moe_multi  = ctx_->create_compute_pipeline(spv("iq3_xxs_moe"),  sizeof(IqMoePC), &spec_info_mm);
        pipes_.iq3_s_moe_multi    = ctx_->create_compute_pipeline(spv("iq3_s_moe"),    sizeof(IqMoePC), &spec_info_mm);
        pipes_.verify_moe_group   = ctx_->create_compute_pipeline(spv("verify_moe_group"), sizeof(VerifyGroupPC));

        pipes_.rms_norm      = ctx_->create_compute_pipeline(spv("rms_norm"),      sizeof(RmsNormPC));
        pipes_.hc_mix_gate   = ctx_->create_compute_pipeline(spv("hc_mix_gate"),   sizeof(HcMixGatePC));
        pipes_.hc_write      = ctx_->create_compute_pipeline(spv("hc_write"),      sizeof(HcWritePC));
        pipes_.hc_write_rms_norm = ctx_->create_compute_pipeline(spv("hc_write_rms_norm"), sizeof(HcWriteRmsNormPC));
        pipes_.hc_down_silu       = ctx_->create_compute_pipeline(spv("hc_down_silu"), sizeof(HcDownSiluPC), &spec_info_m1);
        pipes_.hc_down_silu_m2    = ctx_->create_compute_pipeline(spv("hc_down_silu"), sizeof(HcDownSiluPC), &spec_info_m2);
        pipes_.hc_down_silu_m3    = ctx_->create_compute_pipeline(spv("hc_down_silu"), sizeof(HcDownSiluPC), &spec_info_m3);
        pipes_.hc_down_silu_m4    = ctx_->create_compute_pipeline(spv("hc_down_silu"), sizeof(HcDownSiluPC), &spec_info_m4);
        pipes_.hc_down_silu_multi = ctx_->create_compute_pipeline(spv("hc_down_silu"), sizeof(HcDownSiluPC), &spec_info_mm);
        pipes_.hc_up_mix          = ctx_->create_compute_pipeline(spv("hc_up_mix"),    sizeof(HcUpMixPC),    &spec_info_m1);
        pipes_.hc_up_mix_m2       = ctx_->create_compute_pipeline(spv("hc_up_mix"),    sizeof(HcUpMixPC),    &spec_info_m2);
        pipes_.hc_up_mix_m3       = ctx_->create_compute_pipeline(spv("hc_up_mix"),    sizeof(HcUpMixPC),    &spec_info_m3);
        pipes_.hc_up_mix_m4       = ctx_->create_compute_pipeline(spv("hc_up_mix"),    sizeof(HcUpMixPC),    &spec_info_m4);
        pipes_.hc_up_mix_multi    = ctx_->create_compute_pipeline(spv("hc_up_mix"),    sizeof(HcUpMixPC),    &spec_info_mm);
        pipes_.ple_layer1    = ctx_->create_compute_pipeline(spv("ple_layer1"),    sizeof(PleLayer1PC));
        pipes_.silu_mul        = ctx_->create_compute_pipeline(spv("silu_mul"),        sizeof(SiluMulPC));
        pipes_.softmax_topk8   = ctx_->create_compute_pipeline(spv("softmax_topk8"),   sizeof(SoftmaxTopK8PC));
        pipes_.argmax_f32      = ctx_->create_compute_pipeline(spv("argmax_f32"),      sizeof(ArgmaxF32PC));
        pipes_.emb_lookup_bf16 = ctx_->create_compute_pipeline(spv("emb_lookup_bf16"), sizeof(EmbLookupBf16PC));
        pipes_.gdn_step        = ctx_->create_compute_pipeline(spv("gdn_step"),        sizeof(GdnStepPC));
        pipes_.qsa_decode    = ctx_->create_compute_pipeline(spv("qsa_decode"),    sizeof(QsaDecodePC));
        pipes_.qsa_index     = ctx_->create_compute_pipeline(spv("qsa_index"),     sizeof(QsaIndexPC));
        pipes_.kv_promote    = ctx_->create_compute_pipeline(spv("kv_promote"),    sizeof(KvPromotePC));
        if (kv_mode_ != KvCacheMode::Int8G8) {
            const uint32_t v_csz = (kv_mode_ == KvCacheMode::Int4Kc64Vc32) ? 32u : 64u;
            const uint32_t spec_dense[2]  = {0u, v_csz};
            const uint32_t spec_sparse[2] = {1u, v_csz};
            const VkSpecializationMapEntry sents[2] = {
                {0u, 0u, sizeof(uint32_t)},
                {1u, sizeof(uint32_t), sizeof(uint32_t)},
            };
            VkSpecializationInfo si_dense{2u, sents, sizeof(spec_dense), spec_dense};
            VkSpecializationInfo si_sparse{2u, sents, sizeof(spec_sparse), spec_sparse};
            pipes_.kv_int4_asym_encode   = ctx_->create_compute_pipeline(spv("kv_int4_asym_encode"),    sizeof(KvInt4EncodePC));
            pipes_.qsa_decode_int4_aux   = ctx_->create_compute_pipeline(spv("qsa_decode_int4_aux"),    sizeof(QsaDecodeInt4AuxPC));
            pipes_.qsa_decode_int4_dense = ctx_->create_compute_pipeline(spv("qsa_decode_int4_c64"),    sizeof(QsaDecodeInt4PC), &si_dense, true);
            pipes_.qsa_decode_int4_sparse= ctx_->create_compute_pipeline(spv("qsa_decode_int4_c64"),    sizeof(QsaDecodeInt4PC), &si_sparse, true);
            pipes_.qsa_prefill_int4      = ctx_->create_compute_pipeline(spv("qsa_prefill_int4_c64"),   sizeof(QsaPrefillInt4PC));
            if (ctx_->has_cooperative_matrix()) {
                pipes_.qsa_prefill_fa_int4 = ctx_->create_compute_pipeline(spv("qsa_prefill_fa_int4_c64"), sizeof(QsaPrefillInt4PC));
            }
            pipes_.kv_promote_int4       = ctx_->create_compute_pipeline(spv("kv_promote_int4_c64"),    sizeof(KvPromoteInt4PC));
        }

        pipes_.f32_to_f16        = ctx_->create_compute_pipeline(spv("f32_to_f16"),        sizeof(F32ToF16PC));
        pipes_.dequant_dense_f16 = ctx_->create_compute_pipeline(spv("dequant_dense_f16"), sizeof(DequantDensePC));
        pipes_.dequant_iq_f16    = ctx_->create_compute_pipeline(spv("dequant_iq_f16"),    sizeof(DequantIqPC));
        pipes_.moe_batch_ops     = ctx_->create_compute_pipeline(spv("moe_batch_ops"),     sizeof(MoeBatchOpsPC));
        pipes_.gdn_prefill         = ctx_->create_compute_pipeline(spv("gdn_prefill"),         sizeof(GdnPrefillPC));
        pipes_.gdn_prefill_zbar_c4 = ctx_->create_compute_pipeline(spv("gdn_prefill_zbar_c4"), sizeof(GdnPrefillPC));
        pipes_.hc_prefill_ops      = ctx_->create_compute_pipeline(spv("hc_prefill_ops"),      sizeof(HcPrefillOpsPC));
        pipes_.qsa_prefill       = ctx_->create_compute_pipeline(spv("qsa_prefill"),       sizeof(QsaPrefillPC));
        if (ctx_->has_cooperative_matrix()) {
            pipes_.qsa_prefill_fa = ctx_->create_compute_pipeline(spv("qsa_prefill_fa"), sizeof(QsaPrefillPC));
        }
        pipes_.emb_bcast = ctx_->create_compute_pipeline(spv("emb_bcast"), sizeof(EmbBcastPC));
        if (ctx_->has_cooperative_matrix()) {
            pipes_.coop_gemm = ctx_->create_compute_pipeline(spv("coop_gemm"), sizeof(CoopGemmPC));
            auto make_dense_coop = [&](uint32_t qtype_val) -> ComputePipeline {
                VkSpecializationMapEntry se{0, 0, sizeof(uint32_t)};
                VkSpecializationInfo si{1, &se, sizeof(uint32_t), &qtype_val};
                return ctx_->create_compute_pipeline(spv("coop_gemm_dense"), sizeof(CoopGemmDensePC), &si);
            };
            pipes_.coop_gemm_f32    = make_dense_coop(0u);
            pipes_.coop_gemm_bf16   = make_dense_coop(30u);
            pipes_.coop_gemm_q8_0   = make_dense_coop(8u);
            pipes_.coop_gemm_q4_k   = make_dense_coop(12u);
            pipes_.coop_gemm_q5_k   = make_dense_coop(13u);
            pipes_.coop_gemm_q6_k   = make_dense_coop(14u);
            pipes_.coop_gemm_iq4_xs = make_dense_coop(23u);

            auto make_iq_coop = [&](const char* stem, uint32_t qtype_val, uint32_t lds_lut) -> ComputePipeline {
                const uint32_t data[2] = {qtype_val, lds_lut};
                const VkSpecializationMapEntry entries[2] = {
                    {0, 0, sizeof(uint32_t)},
                    {1, sizeof(uint32_t), sizeof(uint32_t)},
                };
                VkSpecializationInfo si{2, entries, sizeof(data), data};
                return ctx_->create_compute_pipeline(spv(stem), sizeof(CoopGemmIqPC), &si);
            };
            pipes_.coop_gemm_iq2_xxs     = make_iq_coop("coop_gemm_iq2_xxs", 16u, 1u);
            pipes_.coop_gemm_iq2_xs      = make_iq_coop("coop_gemm_iq2_xs",  17u, 1u);
            pipes_.coop_gemm_iq2_s       = make_iq_coop("coop_gemm_iq2_s",   22u, 1u);
            pipes_.coop_gemm_iq3_xxs     = make_iq_coop("coop_gemm_iq3_xxs", 18u, 1u);
            pipes_.coop_gemm_iq3_s       = make_iq_coop("coop_gemm_iq3_s",   21u, 1u);
            pipes_.coop_gemm_iq1_m       = make_iq_coop("coop_gemm_iq1_m",   29u, 1u);
            pipes_.coop_gemm_iq2_s_nolut = make_iq_coop("coop_gemm_iq2_s",   22u, 0u);
            pipes_.coop_gemm_iq1_m_nolut = make_iq_coop("coop_gemm_iq1_m",   29u, 0u);

            auto make_dense_coop_bm64 = [&](uint32_t qtype_val) -> ComputePipeline {
                VkSpecializationMapEntry se{0, 0, sizeof(uint32_t)};
                VkSpecializationInfo si{1, &se, sizeof(uint32_t), &qtype_val};
                return ctx_->create_compute_pipeline(spv("coop_gemm_dense_bm64"), sizeof(CoopGemmDensePC), &si);
            };
            pipes_.coop_gemm_f32_bm64    = make_dense_coop_bm64(0u);
            pipes_.coop_gemm_bf16_bm64   = make_dense_coop_bm64(30u);
            pipes_.coop_gemm_q8_0_bm64   = make_dense_coop_bm64(8u);
            pipes_.coop_gemm_q4_k_bm64   = make_dense_coop_bm64(12u);
            pipes_.coop_gemm_q5_k_bm64   = make_dense_coop_bm64(13u);
            pipes_.coop_gemm_q6_k_bm64   = make_dense_coop_bm64(14u);
            pipes_.coop_gemm_iq4_xs_bm64 = make_dense_coop_bm64(23u);
            static constexpr uint32_t kDenseQtypes[7] = {0u, 30u, 8u, 12u, 13u, 14u, 23u};
            auto make_dense_variant = [&](const char* stem, uint32_t qtype_val) -> ComputePipeline {
                VkSpecializationMapEntry se{0, 0, sizeof(uint32_t)};
                VkSpecializationInfo si{1, &se, sizeof(uint32_t), &qtype_val};
                return ctx_->create_compute_pipeline(spv(stem), sizeof(CoopGemmDensePC), &si);
            };
            for (int i = 0; i < 7; ++i) {
                pipes_.coop_gemm_dense_bm128[i]       = make_dense_variant("coop_gemm_dense_bm128",       kDenseQtypes[i]);
                pipes_.coop_gemm_dense_bm128_bn128[i] = make_dense_variant("coop_gemm_dense_bm128_bn128", kDenseQtypes[i]);
                pipes_.coop_gemm_dense_bm64_bn128[i] = make_dense_variant("coop_gemm_dense_bm64_bn128", kDenseQtypes[i]);
            }

            pipes_.coop_gemm_iq2_xxs_bm64     = make_iq_coop("coop_gemm_iq2_xxs_bm64", 16u, 1u);
            pipes_.coop_gemm_iq2_xs_bm64      = make_iq_coop("coop_gemm_iq2_xs_bm64",  17u, 1u);
            pipes_.coop_gemm_iq2_s_nolut_bm64 = make_iq_coop("coop_gemm_iq2_s_bm64",   22u, 0u);
            pipes_.coop_gemm_iq3_xxs_bm64     = make_iq_coop("coop_gemm_iq3_xxs_bm64", 18u, 1u);
            pipes_.coop_gemm_iq3_s_bm64       = make_iq_coop("coop_gemm_iq3_s_bm64",   21u, 1u);
            pipes_.coop_gemm_iq1_m_nolut_bm64 = make_iq_coop("coop_gemm_iq1_m_bm64",   29u, 0u);
            pipes_.coop_gemm_iq2_xxs_bm128     = make_iq_coop("coop_gemm_iq2_xxs_bm128", 16u, 1u);
            pipes_.coop_gemm_iq2_xs_bm128      = make_iq_coop("coop_gemm_iq2_xs_bm128",  17u, 1u);
            pipes_.coop_gemm_iq2_s_nolut_bm128 = make_iq_coop("coop_gemm_iq2_s_bm128",   22u, 0u);
            pipes_.coop_gemm_iq3_xxs_bm128     = make_iq_coop("coop_gemm_iq3_xxs_bm128", 18u, 1u);
            pipes_.coop_gemm_iq3_s_bm128       = make_iq_coop("coop_gemm_iq3_s_bm128",   21u, 1u);
            pipes_.coop_gemm_iq1_m_nolut_bm128 = make_iq_coop("coop_gemm_iq1_m_bm128",   29u, 0u);
        }

        token_embd_ = &archive.require_tensor("token_embd.weight");
        ple_table_  = &archive.require_tensor("per_layer_token_embd.weight");
        token_embd_shard_ = token_embd_->shard_index;
        ple_table_shard_  = ple_table_->shard_index;

        const auto t_up0 = std::chrono::steady_clock::now();
        alloc_->begin_upload_batch();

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

        const bool has_mtp = enable_mtp_ && (cfg_.n_mtp_layers > 0);
        const uint32_t total_model_layers = cfg_.n_trunk_layers + (has_mtp ? cfg_.n_mtp_layers : 0u);
        layers_.resize(total_model_layers);
        states_.resize(total_model_layers);
        if (has_mtp) mtp_layer_index_ = cfg_.n_trunk_layers;
        if (kv_offload_) {
            d_kv_miss_list_ = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                            1025ull * sizeof(uint32_t), GgmlType::I32);
            if (kv_mode_ != KvCacheMode::Int8G8) {
                d_kv_cmiss_list_ = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                                 1025ull * sizeof(uint32_t), GgmlType::I32);
            }
        }
        d_qsa_split_scratch_ = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                             (16ull * 32ull * 256ull + 16ull * 32ull * 2ull) * sizeof(float),
                                             GgmlType::F32);

        const uint64_t gdn_S_bytes = static_cast<uint64_t>(cfg_.ssm_v_heads) *
                                     cfg_.ssm_state_size * cfg_.ssm_state_size * sizeof(float);
        const uint64_t gdn_conv_bytes = static_cast<uint64_t>(cfg_.ssm_conv_channels) *
                                        (cfg_.ssm_conv_k - 1) * sizeof(float);

        std::vector<const TensorView*> gate_views;
        std::vector<const TensorView*> up_views;
        std::vector<const TensorView*> down_views;
        gate_views.reserve(total_model_layers);
        up_views.reserve(total_model_layers);
        down_views.reserve(total_model_layers);

        for (uint32_t l = 0; l < total_model_layers; ++l) {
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
                if (kv_mode_ != KvCacheMode::Int8G8) {
                    const uint64_t t_bytes = static_cast<uint64_t>(kInt4TailCap) * cfg_.n_head_kv *
                                             cfg_.head_dim * sizeof(uint16_t);
                    st.k_tail = alloc_->alloc(MemoryPoolKind::DeviceLocal, t_bytes, GgmlType::F16);
                    st.v_tail = alloc_->alloc(MemoryPoolKind::DeviceLocal, t_bytes, GgmlType::F16);
                    state_bytes_ += 2ull * t_bytes;
                    int4_tail_total_bytes_ += 2ull * t_bytes;
                    kv_vram_fixed_bytes_ += 2ull * t_bytes;
                }
                if (kv_offload_) {
                    const uint32_t max_blk = std::min<uint32_t>(
                        kKvMaxPages * (kKvPageTokens / cfg_.idx_block),
                        div_ceil(max_seq_len_, cfg_.idx_block));
                    kv_hot_max_blocks_ = max_blk;
                    if (kv_mode_ == KvCacheMode::Int8G8) {
                        // 4 tokens x 2 KV heads: k_q(2048B) + v_q(2048B) + k_s(512B) + v_s(512B) = 5120 B/block
                        const uint64_t hq_b = static_cast<uint64_t>(kv_hot_blocks_) * 2048ull;
                        const uint64_t hs_b = static_cast<uint64_t>(kv_hot_blocks_) * 512ull;
                        const uint64_t hot_bytes = 2ull * hq_b + 2ull * hs_b;
                        st.kv_hot_slab = alloc_->alloc(MemoryPoolKind::DeviceLocal, hot_bytes, GgmlType::I8);
                        const uint64_t bs_bytes = static_cast<uint64_t>(max_blk) * sizeof(uint16_t);
                        st.kv_block_slot = alloc_->alloc(MemoryPoolKind::DeviceLocal, bs_bytes, GgmlType::I16);
                        st.kv_slot_block = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                                         static_cast<uint64_t>(kv_hot_blocks_) * sizeof(uint32_t), GgmlType::I32);
                        st.kv_slot_last_gen = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                                            static_cast<uint64_t>(kv_hot_blocks_) * sizeof(uint32_t), GgmlType::I32);
                        st.rb_kv_hot_meta = alloc_->alloc(MemoryPoolKind::ReBar, 4ull * sizeof(uint32_t), GgmlType::I32);
                        std::memset(st.rb_kv_hot_meta.mapped, 0, 4ull * sizeof(uint32_t));
                        st.rb_kv_hot_desc = alloc_->alloc(MemoryPoolKind::ReBar, sizeof(KvHotDesc), GgmlType::I8);
                        auto* hd = static_cast<KvHotDesc*>(st.rb_kv_hot_desc.mapped);
                        hd->hot_k_q           = st.kv_hot_slab.addr;
                        hd->hot_v_q           = st.kv_hot_slab.addr + hq_b;
                        hd->hot_k_s           = st.kv_hot_slab.addr + 2ull * hq_b;
                        hd->hot_v_s           = st.kv_hot_slab.addr + 2ull * hq_b + hs_b;
                        hd->block_slot_ptr    = st.kv_block_slot.addr;
                        hd->slot_block_ptr    = st.kv_slot_block.addr;
                        hd->slot_last_gen_ptr = st.kv_slot_last_gen.addr;
                        hd->meta_ptr          = st.rb_kv_hot_meta.addr;
                        const uint64_t fixed_add = hot_bytes + bs_bytes + 2ull * kv_hot_blocks_ * sizeof(uint32_t);
                        state_bytes_ += fixed_add;
                        kv_vram_fixed_bytes_ += fixed_add;
                    } else {
                        const bool vc32 = (kv_mode_ == KvCacheMode::Int4Kc64Vc32);
                        const uint32_t max_ch = std::min<uint32_t>(
                            kKvMaxPages * (kKvPageTokens / kInt4ChunkTokens),
                            div_ceil(max_seq_len_, kInt4ChunkTokens));
                        kv_hot_max_chunks_ = max_ch;
                        const uint64_t hq_b = static_cast<uint64_t>(kv_hot_blocks_) * 1024ull; // 4 tok * 2 h * 256 * 2B
                        const uint64_t hk_b = static_cast<uint64_t>(kv_hot_chunks_) * 2048ull; // 1 chunk * 2 h * 256 * 4B
                        const uint64_t hv_b = static_cast<uint64_t>(kv_hot_chunks_) * (vc32 ? 4096ull : 2048ull);
                        const uint64_t hot_bytes = 2ull * hq_b + hk_b + hv_b;
                        st.kv_hot_slab = alloc_->alloc(MemoryPoolKind::DeviceLocal, hot_bytes, GgmlType::I8);
                        const uint64_t bs_bytes = static_cast<uint64_t>(max_blk) * sizeof(uint16_t);
                        const uint64_t cs_bytes = static_cast<uint64_t>(max_ch) * sizeof(uint16_t);
                        st.kv_block_slot = alloc_->alloc(MemoryPoolKind::DeviceLocal, bs_bytes, GgmlType::I16);
                        st.kv_slot_block = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                                         static_cast<uint64_t>(kv_hot_blocks_) * sizeof(uint32_t), GgmlType::I32);
                        st.kv_slot_last_gen = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                                            static_cast<uint64_t>(kv_hot_blocks_) * sizeof(uint32_t), GgmlType::I32);
                        st.kv_chunk_slot = alloc_->alloc(MemoryPoolKind::DeviceLocal, cs_bytes, GgmlType::I16);
                        st.kv_cslot_chunk = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                                          static_cast<uint64_t>(kv_hot_chunks_) * sizeof(uint32_t), GgmlType::I32);
                        st.kv_cslot_last_gen = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                                             static_cast<uint64_t>(kv_hot_chunks_) * sizeof(uint32_t), GgmlType::I32);
                        st.rb_kv_hot_meta = alloc_->alloc(MemoryPoolKind::ReBar, 4ull * sizeof(uint32_t), GgmlType::I32);
                        std::memset(st.rb_kv_hot_meta.mapped, 0, 4ull * sizeof(uint32_t));
                        st.rb_kv_hot_cmeta = alloc_->alloc(MemoryPoolKind::ReBar, 4ull * sizeof(uint32_t), GgmlType::I32);
                        std::memset(st.rb_kv_hot_cmeta.mapped, 0, 4ull * sizeof(uint32_t));
                        st.rb_kv_int4_hot_desc = alloc_->alloc(MemoryPoolKind::ReBar, sizeof(KvInt4HotDesc), GgmlType::I8);
                        auto* hd = static_cast<KvInt4HotDesc*>(st.rb_kv_int4_hot_desc.mapped);
                        hd->hot_k_q            = st.kv_hot_slab.addr;
                        hd->hot_v_q            = st.kv_hot_slab.addr + hq_b;
                        hd->hot_k_s            = st.kv_hot_slab.addr + 2ull * hq_b;
                        hd->hot_v_s            = st.kv_hot_slab.addr + 2ull * hq_b + hk_b;
                        hd->block_slot_ptr     = st.kv_block_slot.addr;
                        hd->slot_block_ptr     = st.kv_slot_block.addr;
                        hd->slot_last_gen_ptr  = st.kv_slot_last_gen.addr;
                        hd->meta_ptr           = st.rb_kv_hot_meta.addr;
                        hd->chunk_slot_ptr     = st.kv_chunk_slot.addr;
                        hd->cslot_chunk_ptr    = st.kv_cslot_chunk.addr;
                        hd->cslot_last_gen_ptr = st.kv_cslot_last_gen.addr;
                        hd->cmeta_ptr          = st.rb_kv_hot_cmeta.addr;
                        const uint64_t fixed_add = hot_bytes + bs_bytes + cs_bytes +
                                                   2ull * (kv_hot_blocks_ + kv_hot_chunks_) * sizeof(uint32_t);
                        state_bytes_ += fixed_add;
                        kv_vram_fixed_bytes_ += fixed_add;
                    }
                }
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
            gate_views.push_back(lw.ffn_gate_exps);
            up_views.push_back(lw.ffn_up_exps);
            down_views.push_back(lw.ffn_down_exps);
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

        alloc_->end_upload_batch();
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
        const uint64_t idx_max_blocks_alloc = d_idx_scores_.bytes / sizeof(float);
        GpuTensor idx_topk_scratch = alloc_->alloc(
            MemoryPoolKind::DeviceLocal,
            10256ull + idx_max_blocks_alloc * 2ull * sizeof(uint32_t),
            GgmlType::I32);
        GpuTensor argmax_scratch = alloc_->alloc(MemoryPoolKind::DeviceLocal, 8192ull, GgmlType::I32);
        GpuTensor argmax_out     = alloc_->alloc(MemoryPoolKind::DeviceLocal, 64ull, GgmlType::I8);
        GpuTensor hc_argmax_out  = alloc_->alloc(MemoryPoolKind::HostCached, 64ull, GgmlType::I8);

        // Allocate Page 0 (4,096 tokens) of paged int8 QSA KV + pooled indexer keys upfront (< 140 MiB total state)
        ensure_kv_capacity(std::min(max_seq_len_, kKvPageTokens));

        d_router_logits_   = alloc_f32_dev(cfg_.n_expert);
        d_sh_gate_         = alloc_f32_dev(cfg_.n_ff_shexp);
        d_sh_up_           = alloc_f32_dev(cfg_.n_ff_shexp);
        d_sh_out_          = alloc_f32_dev(N);
        d_sh_scalar_logit_ = alloc_f32_dev(1);
        d_moe_inter_       = alloc_f32_dev(static_cast<uint64_t>(cfg_.n_expert_used) * cfg_.n_ff);
        d_gpu_moe_sum_     = alloc_f32_dev(N);
        const uint32_t n_exp_layers = static_cast<uint32_t>(gate_views.size());
        d_moe_table_       = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                           static_cast<uint64_t>(n_exp_layers) * sizeof(GpuMoeTable), GgmlType::I8);
        d_final_hidden_    = alloc_f32_dev(N);
        d_logits_          = alloc_f32_dev(cfg_.vocab_size);

        rb_init_R_           = alloc_bytes_rb(static_cast<uint64_t>(D) * sizeof(float));
        rb_ple_emb_          = alloc_bytes_rb(static_cast<uint64_t>(N) * sizeof(float));
        rb_moe_table_        = alloc_bytes_rb(sizeof(GpuMoeTable), GgmlType::I8);
        rb_routed_sum_       = alloc_bytes_rb(static_cast<uint64_t>(N) * sizeof(float));
        rb_cache_map_        = alloc_bytes_rb(static_cast<uint64_t>(n_exp_layers) * 256ull * sizeof(int32_t), GgmlType::I32);
        rb_layer_cache_meta_ = alloc_bytes_rb(static_cast<uint64_t>(n_exp_layers) * sizeof(LayerCacheMeta), GgmlType::I8);

        hc_router_out_       = alloc_bytes_hc(sizeof(RouterReadback), GgmlType::I8);
        hc_chosen_experts_   = alloc_bytes_hc(static_cast<uint64_t>(n_exp_layers) * 8ull * sizeof(uint32_t), GgmlType::I32);
        hc_mixed_            = alloc_bytes_hc(static_cast<uint64_t>(N) * sizeof(float));
        hc_logits_           = alloc_bytes_hc(static_cast<uint64_t>(cfg_.vocab_size) * sizeof(float));

        if (mtp_layer_index_ != kNoMtpLayer) {
            d_mtp_x_         = alloc_f32_dev(N);
            d_mtp_en_        = alloc_f32_dev(N);
            d_mtp_cat_       = alloc_f32_dev(static_cast<uint64_t>(2) * HC * N);
            rb_mtp_seed_     = alloc_bytes_rb(static_cast<uint64_t>(D) * sizeof(float));
            d_draft_out_     = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                             static_cast<uint64_t>(kSpecMaxRows) * sizeof(DraftStepResult), GgmlType::I8);
            hc_draft_out_    = alloc_bytes_hc(static_cast<uint64_t>(kSpecMaxRows) * sizeof(DraftStepResult), GgmlType::I8);
            d_draft_chosen_  = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                             static_cast<uint64_t>(kSpecMaxRows) * 8ull * sizeof(uint32_t), GgmlType::I32);
            hc_draft_chosen_ = alloc_bytes_hc(static_cast<uint64_t>(kSpecMaxRows) * 8ull * sizeof(uint32_t), GgmlType::I32);
            hc_row_logits_   = alloc_bytes_hc(static_cast<uint64_t>(kSpecMaxRows) * cfg_.vocab_size * sizeof(float));

            if (ctx_->has_external_memory_host() && token_embd_->type == GgmlType::BF16 &&
                requested_cache_mib != 1) {
                const uint64_t eb_cap = (token_embd_->nbytes + 4095ull) & ~4095ull;
                host_embd_ptr_ = VirtualAlloc(nullptr, static_cast<SIZE_T>(eb_cap),
                                              MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if (host_embd_ptr_ != nullptr) {
                    std::memcpy(host_embd_ptr_, token_embd_->data, static_cast<size_t>(token_embd_->nbytes));
                    if (!ctx_->import_host_buffer(host_embd_ptr_, eb_cap, host_embd_buf_, host_embd_mem_, host_embd_addr_)) {
                        VirtualFree(host_embd_ptr_, 0, MEM_RELEASE);
                        host_embd_ptr_ = nullptr;
                        host_embd_buf_ = VK_NULL_HANDLE;
                        host_embd_mem_ = VK_NULL_HANDLE;
                        host_embd_addr_ = 0;
                    }
                }
            }

            // Rollback snapshot: GDN S/conv, PLE history and indexer tails of every layer.
            const uint64_t snap_total = rebuild_snap_regions();
            snap_total_bytes_ = snap_total;
            d_snap_ = alloc_->alloc(MemoryPoolKind::DeviceLocal, snap_total, GgmlType::I8);
            verify_snap_stride_ = align_up_256_u64(snap_total);
        } else {
            // Still build snap_regions_ so Host-RAM prefix reuse works identically under --spec 0.
            snap_total_bytes_ = rebuild_snap_regions();
        }

        // Copy token_embd_ into private RAM when not already copied above (enables releasing
        // shard 0's redundant 14.47 GiB mmap on both --spec 0 and --spec 1).
        if (host_embd_ptr_ == nullptr && requested_cache_mib != 1 && token_embd_ != nullptr && token_embd_->data != nullptr) {
            const uint64_t eb_cap = (token_embd_->nbytes + 4095ull) & ~4095ull;
            host_embd_ptr_ = VirtualAlloc(nullptr, static_cast<SIZE_T>(eb_cap),
                                          MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (host_embd_ptr_ != nullptr) {
                std::memcpy(host_embd_ptr_, token_embd_->data, static_cast<size_t>(token_embd_->nbytes));
            }
        }
        if (host_embd_ptr_ != nullptr && token_embd_ != nullptr) {
            token_embd_host_view_ = *token_embd_;
            token_embd_host_view_.data = static_cast<const uint8_t*>(host_embd_ptr_);
            token_embd_ = &token_embd_host_view_;
        }

        h_emb_.resize(N);
        h_ple_emb_.resize(N);
        h_mixed_.resize(N);
        h_routed_sum_.resize(N);

        expert_gate_views_ = gate_views;
        expert_up_views_   = up_views;
        expert_down_views_ = down_views;

        // Compute exact lazy QSA KV page size and reserve pages 1..max_kv_pages_-1 from expert cache
        // so full max_seq_len_ stays cleanly below the WDDM hard cap (6,550-6,600 MiB).
        {
            uint32_t n_qsa_layers = 0;
            for (const auto& lw_i : layers_) {
                if (!lw_i.is_recurrent) ++n_qsa_layers;
            }
            uint64_t kq_b = 0, vq_b = 0, ks_b = 0, vs_b = 0;
            if (kv_mode_ == KvCacheMode::Int8G8) {
                kq_b = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv * cfg_.head_dim;
                vq_b = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv * cfg_.v_head_dim;
                ks_b = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv *
                       (cfg_.head_dim / kKvQ8Group) * sizeof(uint16_t);
                vs_b = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv *
                       (cfg_.v_head_dim / kKvQ8Group) * sizeof(uint16_t);
            } else {
                const uint32_t v_csz = (kv_mode_ == KvCacheMode::Int4Kc64Vc32) ? 32u : 64u;
                kq_b = static_cast<uint64_t>(kKvPageTokens / 4u) * cfg_.n_head_kv * cfg_.head_dim * sizeof(uint16_t);
                vq_b = static_cast<uint64_t>(kKvPageTokens / 4u) * cfg_.n_head_kv * cfg_.v_head_dim * sizeof(uint16_t);
                ks_b = static_cast<uint64_t>(kKvPageTokens / 64u) * cfg_.n_head_kv * cfg_.head_dim * 4ull;
                vs_b = static_cast<uint64_t>(kKvPageTokens / v_csz) * cfg_.n_head_kv * cfg_.v_head_dim * 4ull;
            }
            const uint64_t idx_b = static_cast<uint64_t>(kKvPageTokens / cfg_.idx_block) *
                                   cfg_.idx_dim * sizeof(uint16_t);
            kv_page_bytes_ = kv_offload_
                                 ? (static_cast<uint64_t>(n_qsa_layers) * idx_b)
                                 : (static_cast<uint64_t>(n_qsa_layers) * (kq_b + vq_b + ks_b + vs_b + idx_b));
            kv_reserve_bytes_ = (max_kv_pages_ > 1u)
                                    ? static_cast<uint64_t>(max_kv_pages_ - 1u) * kv_page_bytes_
                                    : 0ull;
        }

        cpu_pool_ = std::make_unique<CpuMoePool>(0);
        expert_cache_ = std::make_unique<VkExpertCache>(
            VkExpertCache::create(*ctx_, *alloc_, gate_views, up_views, down_views,
                                  requested_cache_mib, mtp_layer_index_,
                                  mtp_available() ? 96u : 0u,
                                  kv_reserve_bytes_));

        expert_cache_->attach_gpu_map(static_cast<int32_t*>(rb_cache_map_.mapped));
        if (expert_cache_->total_slots() > 0) {
            rb_slot_bda_table_ = alloc_bytes_rb(
                static_cast<uint64_t>(expert_cache_->total_slots()) * sizeof(uint64_t));
            expert_cache_->attach_slot_bda_table(static_cast<uint64_t*>(rb_slot_bda_table_.mapped));
        }
        if (expert_cache_->has_host_bda()) {
            const uint64_t hb_bytes =
                static_cast<uint64_t>(expert_cache_->host_expert_bda().size()) * sizeof(HostExpertBda);
            d_host_expert_bda_ = alloc_->alloc(MemoryPoolKind::DeviceLocal, hb_bytes, GgmlType::I8);
            alloc_->upload_to_device(d_host_expert_bda_, expert_cache_->host_expert_bda().data(), hb_bytes);

            // Redirect CPU MoE pool views directly at host_slabs_ so shard 0 mmap is no longer read.
            expert_gate_host_views_.resize(n_exp_layers);
            expert_up_host_views_.resize(n_exp_layers);
            expert_down_host_views_.resize(n_exp_layers);
            bool all_ok = true;
            for (uint32_t l = 0; l < n_exp_layers; ++l) {
                const uint8_t* gp = nullptr;
                const uint8_t* up = nullptr;
                const uint8_t* dp = nullptr;
                if (!expert_cache_->host_expert_cpu_ptrs(l, gp, up, dp)) {
                    all_ok = false;
                    break;
                }
                expert_gate_host_views_[l] = *gate_views[l];
                expert_gate_host_views_[l].data = gp;
                expert_up_host_views_[l] = *up_views[l];
                expert_up_host_views_[l].data = up;
                expert_down_host_views_[l] = *down_views[l];
                expert_down_host_views_[l].data = dp;
            }
            if (all_ok) {
                for (uint32_t l = 0; l < n_exp_layers; ++l) {
                    expert_gate_views_[l] = &expert_gate_host_views_[l];
                    expert_up_views_[l]   = &expert_up_host_views_[l];
                    expert_down_views_[l] = &expert_down_host_views_[l];
                    layers_[l].ffn_gate_exps = &expert_gate_host_views_[l];
                    layers_[l].ffn_up_exps   = &expert_up_host_views_[l];
                    layers_[l].ffn_down_exps = &expert_down_host_views_[l];
                }
                has_host_expert_views_ = true;
            } else {
                expert_gate_host_views_.clear();
                expert_up_host_views_.clear();
                expert_down_host_views_.clear();
            }
        }
        auto* meta_dst = static_cast<LayerCacheMeta*>(rb_layer_cache_meta_.mapped);
        for (uint32_t l = 0; l < n_exp_layers; ++l) {
            meta_dst[l] = expert_cache_->layer_meta(l);
        }

        cmd_state_.reset(new CmdState{
            ctx_->allocate_cmd_buffer(),
            ctx_->allocate_cmd_buffer(),
            ctx_->create_timestamp_pool(2048),
            idx_topk_scratch,
            argmax_scratch,
            argmax_out,
            hc_argmax_out
        });
        reset_state();
    } catch (...) {
        if (ctx_ != nullptr) {
            if (cmd_state_) {
                if (cmd_state_->cmd_a != VK_NULL_HANDLE) ctx_->free_cmd_buffer(cmd_state_->cmd_a);
                if (cmd_state_->cmd_b != VK_NULL_HANDLE) ctx_->free_cmd_buffer(cmd_state_->cmd_b);
                cmd_state_.reset();
            }
            if (host_embd_buf_ != VK_NULL_HANDLE) vkDestroyBuffer(ctx_->device(), host_embd_buf_, nullptr);
            if (host_embd_mem_ != VK_NULL_HANDLE) vkFreeMemory(ctx_->device(), host_embd_mem_, nullptr);
            if (host_embd_ptr_ != nullptr) VirtualFree(host_embd_ptr_, 0, MEM_RELEASE);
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
      profile_timestamps_(other.profile_timestamps_),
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
      kv_offload_(other.kv_offload_),
      kv_mode_(other.kv_mode_),
      kv_hot_blocks_(other.kv_hot_blocks_),
      kv_hot_chunks_(other.kv_hot_chunks_),
      kv_promote_wgs_(other.kv_promote_wgs_),
      qsa_dec_splits_(other.qsa_dec_splits_),
      kv_hot_max_blocks_(other.kv_hot_max_blocks_),
      kv_hot_max_chunks_(other.kv_hot_max_chunks_),
      committed_q_len_(other.committed_q_len_),
      mtp_committed_q_len_(other.mtp_committed_q_len_),
      snap_committed_q_len_(other.snap_committed_q_len_),
      snap_mtp_committed_q_len_(other.snap_mtp_committed_q_len_),
      kv_vram_fixed_bytes_(other.kv_vram_fixed_bytes_),
      int4_tail_total_bytes_(other.int4_tail_total_bytes_),
      d_kv_miss_list_(other.d_kv_miss_list_),
      d_kv_cmiss_list_(other.d_kv_cmiss_list_),
      d_qsa_split_scratch_(other.d_qsa_split_scratch_),
      kv_page_slabs_(std::move(other.kv_page_slabs_)),
      kv_host_page_slabs_(std::move(other.kv_host_page_slabs_)),
      rb_pf_stage_pt_(other.rb_pf_stage_pt_),
      qsa_attn_ms_accum_(other.qsa_attn_ms_accum_),
      qsa_attn_layer_calls_(other.qsa_attn_layer_calls_),
      d_router_logits_(other.d_router_logits_),
      d_sh_gate_(other.d_sh_gate_),
      d_sh_up_(other.d_sh_up_),
      d_sh_out_(other.d_sh_out_),
      d_sh_scalar_logit_(other.d_sh_scalar_logit_),
      d_moe_inter_(other.d_moe_inter_),
      d_gpu_moe_sum_(other.d_gpu_moe_sum_),
      d_moe_table_(other.d_moe_table_),
      d_host_expert_bda_(other.d_host_expert_bda_),
      d_final_hidden_(other.d_final_hidden_),
      d_logits_(other.d_logits_),
      rb_init_R_(other.rb_init_R_),
      rb_ple_emb_(other.rb_ple_emb_),
      rb_moe_table_(other.rb_moe_table_),
      rb_routed_sum_(other.rb_routed_sum_),
      rb_cache_map_(other.rb_cache_map_),
      rb_layer_cache_meta_(other.rb_layer_cache_meta_),
      rb_slot_bda_table_(other.rb_slot_bda_table_),
      hc_router_out_(other.hc_router_out_),
      hc_chosen_experts_(other.hc_chosen_experts_),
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
      d_verify_moe_table_(other.d_verify_moe_table_),
      d_verify_moe_inter_(other.d_verify_moe_inter_),
      d_verify_router_out_(other.d_verify_router_out_),
      hc_verify_chosen_(other.hc_verify_chosen_),
      pf_half_compute_val_{other.pf_half_compute_val_[0], other.pf_half_compute_val_[1],
                           other.pf_half_compute_val_[2], other.pf_half_compute_val_[3]},
      h_emb_(std::move(other.h_emb_)),
      h_ple_emb_(std::move(other.h_ple_emb_)),
      h_mixed_(std::move(other.h_mixed_)),
      h_routed_sum_(std::move(other.h_routed_sum_)),
      expert_gate_views_(std::move(other.expert_gate_views_)),
      expert_up_views_(std::move(other.expert_up_views_)),
      expert_down_views_(std::move(other.expert_down_views_)),
      expert_gate_host_views_(std::move(other.expert_gate_host_views_)),
      expert_up_host_views_(std::move(other.expert_up_host_views_)),
      expert_down_host_views_(std::move(other.expert_down_host_views_)),
      has_host_expert_views_(other.has_host_expert_views_),
      token_embd_host_view_(std::move(other.token_embd_host_view_)),
      token_embd_shard_(other.token_embd_shard_),
      ple_table_shard_(other.ple_table_shard_),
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
      enable_mtp_(other.enable_mtp_),
      d_draft_out_(other.d_draft_out_),
      hc_draft_out_(other.hc_draft_out_),
      d_draft_chosen_(other.d_draft_chosen_),
      hc_draft_chosen_(other.hc_draft_chosen_),
      d_draft_vocab_ids_(other.d_draft_vocab_ids_),
      draft_vocab_count_(other.draft_vocab_count_),
      host_embd_ptr_(other.host_embd_ptr_),
      host_embd_buf_(other.host_embd_buf_),
      host_embd_mem_(other.host_embd_mem_),
      host_embd_addr_(other.host_embd_addr_),
      hc_row_logits_(other.hc_row_logits_),
      snap_regions_(std::move(other.snap_regions_)),
      d_snap_(other.d_snap_),
      hc_host_snap_(other.hc_host_snap_),
      snap_total_bytes_(other.snap_total_bytes_),
      kv_page_bytes_(other.kv_page_bytes_),
      kv_reserve_bytes_(other.kv_reserve_bytes_),
      d_verify_row_snap_(other.d_verify_row_snap_),
      verify_snap_stride_(other.verify_snap_stride_),
      ple_hist_snap_off_(other.ple_hist_snap_off_),
      verify_last_B_(other.verify_last_B_),
      verify_prev_tokens_{
          {other.verify_prev_tokens_[0][0], other.verify_prev_tokens_[0][1]},
          {other.verify_prev_tokens_[1][0], other.verify_prev_tokens_[1][1]},
          {other.verify_prev_tokens_[2][0], other.verify_prev_tokens_[2][1]}},
      snap_pos_(other.snap_pos_),
      snap_prev_tokens_{other.snap_prev_tokens_[0], other.snap_prev_tokens_[1]},
      mtp_pos_(other.mtp_pos_),
      snap_mtp_pos_(other.snap_mtp_pos_) {
    other.ctx_ = nullptr;
    other.pipes_ = {};
    other.prefill_ready_ = false;
    other.pf_R_buf_ = VK_NULL_HANDLE;
    other.host_embd_ptr_ = nullptr;
    other.host_embd_buf_ = VK_NULL_HANDLE;
    other.host_embd_mem_ = VK_NULL_HANDLE;
    other.host_embd_addr_ = 0;
    // snap_regions_ holds pointers into members that moved: rebuild them against this object.
    rebuild_snap_regions();
    if (host_embd_ptr_ != nullptr) {
        token_embd_ = &token_embd_host_view_;
    }
}

uint64_t VkQwen4Model::rebuild_snap_regions() {
    snap_regions_.clear();
    uint64_t total = 0;
    auto add_region = [&](GpuTensor* t, bool is_mtp, uint64_t* out_off) {
        if (t->buffer == VK_NULL_HANDLE) return;
        if (out_off != nullptr) *out_off = total;
        snap_regions_.push_back(SnapRegion{t, total, t->bytes, is_mtp});
        total += t->bytes;
    };
    for (size_t l = 0; l < states_.size(); ++l) {
        const bool is_mtp = (l >= cfg_.n_trunk_layers);
        auto& st = states_[l];
        add_region(&st.gdn_S, is_mtp, &st.snap_S_off);
        add_region(&st.gdn_conv, is_mtp, &st.snap_conv_off);
        add_region(&st.qsa_idx_tail, is_mtp, &st.snap_idx_tail_off);
        add_region(&st.qsa_idx_dead, is_mtp, nullptr);
    }
    add_region(&d_ple_hist_, false, &ple_hist_snap_off_);
    return total;
}

VkQwen4Model::~VkQwen4Model() {
    if (ctx_ != nullptr) {
        const uint64_t max_pending = std::max(
            last_scratch_compute_val_,
            std::max(std::max(pf_half_compute_val_[0], pf_half_compute_val_[1]),
                     std::max(pf_half_compute_val_[2], pf_half_compute_val_[3])));
        if (max_pending > 0) {
            ctx_->wait_compute(max_pending);
        }
        if (cmd_state_) {
            if (cmd_state_->cmd_a != VK_NULL_HANDLE) ctx_->free_cmd_buffer(cmd_state_->cmd_a);
            if (cmd_state_->cmd_b != VK_NULL_HANDLE) ctx_->free_cmd_buffer(cmd_state_->cmd_b);
            cmd_state_.reset();
        }
        if (host_embd_buf_ != VK_NULL_HANDLE) {
            vkDestroyBuffer(ctx_->device(), host_embd_buf_, nullptr);
            host_embd_buf_ = VK_NULL_HANDLE;
        }
        if (host_embd_mem_ != VK_NULL_HANDLE) {
            vkFreeMemory(ctx_->device(), host_embd_mem_, nullptr);
            host_embd_mem_ = VK_NULL_HANDLE;
        }
        if (host_embd_ptr_ != nullptr) {
            VirtualFree(host_embd_ptr_, 0, MEM_RELEASE);
            host_embd_ptr_ = nullptr;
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

const ComputePipeline& VkQwen4Model::gemv_pipeline_multi_for(GgmlType type, uint32_t batch_m) const {
    switch (type) {
        case GgmlType::F32:    return pipes_.f32_gemv_multi;
        case GgmlType::BF16:   return pipes_.bf16_gemv_multi;
        case GgmlType::Q8_0:   return pipes_.q8_0_gemv_multi;
        case GgmlType::Q4_K:   return (batch_m == 2u) ? pipes_.q4_k_gemv_m2 : ((batch_m == 3u) ? pipes_.q4_k_gemv_m3 : ((batch_m == 4u) ? pipes_.q4_k_gemv_m4 : pipes_.q4_k_gemv_multi));
        case GgmlType::Q5_K:   return (batch_m == 2u) ? pipes_.q5_k_gemv_m2 : ((batch_m == 3u) ? pipes_.q5_k_gemv_m3 : ((batch_m == 4u) ? pipes_.q5_k_gemv_m4 : pipes_.q5_k_gemv_multi));
        case GgmlType::Q6_K:   return (batch_m == 2u) ? pipes_.q6_k_gemv_m2 : ((batch_m == 3u) ? pipes_.q6_k_gemv_m3 : ((batch_m == 4u) ? pipes_.q6_k_gemv_m4 : pipes_.q6_k_gemv_multi));
        case GgmlType::IQ4_XS: return (batch_m == 2u) ? pipes_.iq4_xs_gemv_m2 : ((batch_m == 3u) ? pipes_.iq4_xs_gemv_m3 : ((batch_m == 4u) ? pipes_.iq4_xs_gemv_m4 : pipes_.iq4_xs_gemv_multi));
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
        case GgmlType::Q4_K:    return pipes_.q4_k_moe;
        default:
            throw std::runtime_error(std::string("Unsupported routed expert quant type: ") + ggml_type_name(type));
    }
}

const ComputePipeline& VkQwen4Model::moe_pipeline_multi_for(GgmlType type) const {
    switch (type) {
        case GgmlType::IQ1_M:   return pipes_.iq1_m_moe_multi;
        case GgmlType::IQ2_XXS: return pipes_.iq2_xxs_moe_multi;
        case GgmlType::IQ2_XS:  return pipes_.iq2_xs_moe_multi;
        case GgmlType::IQ2_S:   return pipes_.iq2_s_moe_multi;
        case GgmlType::IQ3_XXS: return pipes_.iq3_xxs_moe_multi;
        case GgmlType::IQ3_S:   return pipes_.iq3_s_moe_multi;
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
    VkDeviceAddress y_addr,
    VkDeviceAddress row_ids_bda) const {
    const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
    const ComputePipeline& pipe = gemv_pipeline_for(w.type);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    if (w.type == GgmlType::Q6_K) {
        Q6KGemvPC pc{};
        pc.a_ptr = w.addr;
        pc.x_ptr = x_addr;
        pc.y_ptr = y_addr;
        pc.K = K;
        pc.N = N;
        pc.flags = 0u;
        pc.row_ids_bda = row_ids_bda;
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    } else {
        GemvPC pc{};
        pc.a_ptr = w.addr;
        pc.x_ptr = x_addr;
        pc.y_ptr = y_addr;
        pc.K = K;
        pc.N = N;
        pc.flags = 0u;
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    }
    vkCmdDispatch(cmd, div_ceil(N, 4u), 1, 1);
    if (active_prof_) {
        const uint32_t pq1 = active_prof_->mark(cmd);
        DenseProfKind k = DenseProfKind::F32;
        switch (w.type) {
            case GgmlType::F32:    k = DenseProfKind::F32; break;
            case GgmlType::BF16:   k = DenseProfKind::BF16; break;
            case GgmlType::Q8_0:   k = DenseProfKind::Q8_0; break;
            case GgmlType::Q4_K:   k = DenseProfKind::Q4_K; break;
            case GgmlType::Q5_K:   k = DenseProfKind::Q5_K; break;
            case GgmlType::Q6_K:   k = (w.addr == output_.addr) ? DenseProfKind::Q6_K_Head : DenseProfKind::Q6_K_Trunk; break;
            case GgmlType::IQ4_XS: k = DenseProfKind::IQ4_XS; break;
            default: break;
        }
        active_prof_->add(pq0, pq1, k);
    }
}

void VkQwen4Model::cmd_rms_norm(
    VkCommandBuffer cmd,
    VkDeviceAddress x_addr,
    VkDeviceAddress w_addr,
    VkDeviceAddress y_addr,
    uint32_t cols,
    uint32_t groups,
    bool shared_weight) const {
    const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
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
    if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd), DenseProfKind::RMSNorm);
}

void VkQwen4Model::cmd_hc_read(
    VkCommandBuffer cmd,
    VkDeviceAddress r_addr,
    const GpuTensor& w_norm,
    const GpuTensor& w_down,
    const GpuTensor& w_up,
    bool has_inject,
    VkDeviceAddress mixed_out,
    bool skip_rms_norm) const {
    const uint32_t N = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const uint32_t LR = cfg_.hc_lr;
    const uint32_t D = cfg_.hc_dim;

    if (!skip_rms_norm) {
        cmd_rms_norm(cmd, r_addr, w_norm.addr, d_xn_.addr, N, HC, false);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    }

    const uint32_t down_n = has_inject ? (LR + HC) : LR;
    if (w_down.type == GgmlType::Q8_0 && (D & 31u) == 0u) {
        const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
        HcDownSiluPC pc{};
        pc.a_ptr = w_down.addr;
        pc.x_ptr = d_xn_.addr;
        pc.lo_ptr = d_hc_lo_.addr;
        pc.raw_ptr = has_inject ? d_hc_down_out_.addr : 0ull;
        pc.K = D;
        pc.N = down_n;
        pc.LR = LR;
        pc.HC = HC;
        pc.batch_m = 1u;
        pc.in_stride = D;
        pc.lo_stride = LR;
        pc.raw_stride = down_n;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_down_silu.pipeline);
        vkCmdPushConstants(cmd, pipes_.hc_down_silu.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, div_ceil(down_n, 2u), 1, 1);
        if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd), DenseProfKind::HC_Down);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    } else {
        cmd_gemv(cmd, w_down, D, down_n, d_xn_.addr, d_hc_down_out_.addr);
        ctx_->cmd_barrier_compute_to_compute(cmd);

        HcMixGatePC pc0;
        pc0.a_ptr = d_hc_down_out_.addr;
        pc0.b_ptr = 0;
        pc0.out_ptr = d_hc_lo_.addr;
        pc0.N = LR;
        pc0.HC = HC;
        pc0.mode = 0u;
        const uint32_t pq_hc0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_mix_gate.pipeline);
        vkCmdPushConstants(cmd, pipes_.hc_mix_gate.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc0), &pc0);
        vkCmdDispatch(cmd, div_ceil(LR, 128u), 1, 1);
        if (active_prof_) active_prof_->add(pq_hc0, active_prof_->mark(cmd), DenseProfKind::HC);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    }

    if (w_up.type == GgmlType::Q8_0 && (LR & 31u) == 0u) {
        const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
        HcUpMixPC pc{};
        pc.a_ptr = w_up.addr;
        pc.hc_lo_ptr = d_hc_lo_.addr;
        pc.xn_ptr = d_xn_.addr;
        pc.out_ptr = mixed_out;
        pc.K = LR;
        pc.N_embd = N;
        pc.HC = HC;
        pc.batch_m = 1u;
        pc.lo_stride = LR;
        pc.xn_stride = D;
        pc.out_stride = N;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_up_mix.pipeline);
        vkCmdPushConstants(cmd, pipes_.hc_up_mix.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, div_ceil(N, 16u), 1, 1);
        if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd), DenseProfKind::HC_Up);
    } else {
        cmd_gemv(cmd, w_up, LR, D, d_hc_lo_.addr, d_hc_gate_raw_.addr);
        ctx_->cmd_barrier_compute_to_compute(cmd);

        HcMixGatePC pc1;
        pc1.a_ptr = d_xn_.addr;
        pc1.b_ptr = d_hc_gate_raw_.addr;
        pc1.out_ptr = mixed_out;
        pc1.N = N;
        pc1.HC = HC;
        pc1.mode = 1u;
        const uint32_t pq_hc1 = active_prof_ ? active_prof_->mark(cmd) : 0u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_mix_gate.pipeline);
        vkCmdPushConstants(cmd, pipes_.hc_mix_gate.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
        vkCmdDispatch(cmd, div_ceil(N, 128u), 1, 1);
        if (active_prof_) active_prof_->add(pq_hc1, active_prof_->mark(cmd), DenseProfKind::HC);
    }
}

void VkQwen4Model::cmd_hc_write(
    VkCommandBuffer cmd,
    VkDeviceAddress r_addr,
    VkDeviceAddress block_out,
    VkDeviceAddress inject_addr) const {
    const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
    HcWritePC pc;
    pc.r_ptr = r_addr;
    pc.block_out_ptr = block_out;
    pc.inject_ptr = inject_addr;
    pc.N = cfg_.n_embd;
    pc.HC = cfg_.hc;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_write.pipeline);
    vkCmdPushConstants(cmd, pipes_.hc_write.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, ((cfg_.n_embd & 3u) == 0u) ? div_ceil(cfg_.n_embd, 512u) : div_ceil(cfg_.n_embd, 128u), 1, 1);
    if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd), DenseProfKind::HC);
}

void VkQwen4Model::cmd_hc_write_rms_norm(
    VkCommandBuffer cmd,
    VkDeviceAddress r_addr,
    VkDeviceAddress block_out,
    VkDeviceAddress inject_addr,
    VkDeviceAddress w_norm_addr,
    VkDeviceAddress y_addr,
    uint32_t inject_stride) const {
    const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
    HcWriteRmsNormPC pc{};
    pc.r_ptr          = r_addr;
    pc.block_out_ptr  = block_out;
    pc.inject_ptr     = inject_addr;
    pc.w_ptr          = w_norm_addr;
    pc.y_ptr          = y_addr;
    pc.cols           = cfg_.n_embd;
    pc.groups         = cfg_.hc;
    pc.eps            = cfg_.rms_eps;
    pc.inject_stride  = inject_stride;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_write_rms_norm.pipeline);
    vkCmdPushConstants(cmd, pipes_.hc_write_rms_norm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, cfg_.hc, 1u, 1u);
    if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd), DenseProfKind::HC_WriteRN);
}

void VkQwen4Model::cmd_split_moe_merge(VkCommandBuffer cmd, bool has_gpu, bool has_cpu) const {
    const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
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
    if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd), DenseProfKind::RouterSiLU);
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

    uint64_t kq_bytes = 0, vq_bytes = 0, ks_bytes = 0, vs_bytes = 0;
    if (kv_mode_ == KvCacheMode::Int8G8) {
        kq_bytes = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv * cfg_.head_dim;
        vq_bytes = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv * cfg_.v_head_dim;
        ks_bytes = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv *
                   (cfg_.head_dim / kKvQ8Group) * sizeof(uint16_t);
        vs_bytes = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv *
                   (cfg_.v_head_dim / kKvQ8Group) * sizeof(uint16_t);
    } else {
        const uint32_t v_csz = (kv_mode_ == KvCacheMode::Int4Kc64Vc32) ? 32u : 64u;
        kq_bytes = static_cast<uint64_t>(kKvPageTokens / 4u) * cfg_.n_head_kv * cfg_.head_dim * sizeof(uint16_t);
        vq_bytes = static_cast<uint64_t>(kKvPageTokens / 4u) * cfg_.n_head_kv * cfg_.v_head_dim * sizeof(uint16_t);
        ks_bytes = static_cast<uint64_t>(kKvPageTokens / 64u) * cfg_.n_head_kv * cfg_.head_dim * 4ull;
        vs_bytes = static_cast<uint64_t>(kKvPageTokens / v_csz) * cfg_.n_head_kv * cfg_.v_head_dim * 4ull;
    }
    const uint64_t idx_bytes = static_cast<uint64_t>(kKvPageTokens / cfg_.idx_block) *
                               cfg_.idx_dim * sizeof(uint16_t);
    const uint64_t per_layer = kq_bytes + vq_bytes + ks_bytes + vs_bytes + idx_bytes;

    while (allocated_kv_pages_ < needed_pages) {
        const uint32_t pg = allocated_kv_pages_;
        if (kv_offload_) {
            const uint64_t host_per_layer = kq_bytes + vq_bytes + ks_bytes + vs_bytes;
            GpuTensor host_slab = alloc_->alloc_dedicated_host_slab(
                static_cast<uint64_t>(n_qsa) * host_per_layer, GgmlType::I8);
            GpuTensor idx_slab = alloc_->alloc_dedicated_slab(
                static_cast<uint64_t>(n_qsa) * idx_bytes, GgmlType::F16);
            kv_host_page_slabs_.push_back(host_slab);
            kv_page_slabs_.push_back(idx_slab);
            state_bytes_ += idx_slab.bytes;

            uint64_t hoff = 0;
            uint64_t ioff = 0;
            for (size_t l = 0; l < layers_.size(); ++l) {
                if (layers_[l].is_recurrent) continue;
                auto* pt = static_cast<KvPageTable*>(states_[l].rb_kv_page_table.mapped);
                pt->k_q[pg]   = host_slab.addr + hoff; hoff += kq_bytes;
                pt->v_q[pg]   = host_slab.addr + hoff; hoff += vq_bytes;
                pt->k_s[pg]   = host_slab.addr + hoff; hoff += ks_bytes;
                pt->v_s[pg]   = host_slab.addr + hoff; hoff += vs_bytes;
                pt->idx_p[pg] = idx_slab.addr  + ioff; ioff += idx_bytes;
            }
        } else {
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
        }
        ++allocated_kv_pages_;
    }
}

uint64_t VkQwen4Model::release_redundant_shard_mappings(GgufArchive& archive) {
    if (!has_host_expert_views_) return 0;
    uint64_t released = 0;
    const size_t n_shards = archive.shards().size();
    for (size_t s = 0; s < n_shards; ++s) {
        // Never unmap the shard holding the demand-paged ngram PLE table.
        if (s == static_cast<size_t>(ple_table_shard_)) continue;
        // Never unmap token_embd_'s shard unless copied into private host_embd_ptr_.
        if (s == static_cast<size_t>(token_embd_shard_) && host_embd_ptr_ == nullptr) continue;
        released += archive.release_shard_mapping(s);
    }
    return released;
}

void VkQwen4Model::kv_hot_stats(uint64_t& hits, uint64_t& misses) const {
    hits = 0;
    misses = 0;
    if (!kv_offload_) return;
    for (const auto& st : states_) {
        if (st.rb_kv_hot_meta.mapped != nullptr) {
            const auto* m = static_cast<const uint32_t*>(st.rb_kv_hot_meta.mapped);
            hits   += m[2];
            misses += m[3];
        }
    }
}

void VkQwen4Model::reset_kv_hot_stats() {
    if (!kv_offload_) return;
    for (auto& st : states_) {
        if (st.rb_kv_hot_meta.mapped != nullptr) {
            auto* m = static_cast<uint32_t*>(st.rb_kv_hot_meta.mapped);
            m[2] = 0u;
            m[3] = 0u;
        }
        if (st.rb_kv_hot_cmeta.mapped != nullptr) {
            auto* cm = static_cast<uint32_t*>(st.rb_kv_hot_cmeta.mapped);
            cm[2] = 0u;
            cm[3] = 0u;
        }
    }
}

uint64_t VkQwen4Model::kv_host_bytes() const {
    uint64_t total = 0;
    for (const auto& s : kv_host_page_slabs_) total += s.bytes;
    return total;
}

void VkQwen4Model::int4_decode_pipeline_stats(PipelineExecStats& dense, PipelineExecStats& sparse) const {
    dense = ctx_->query_pipeline_stats(pipes_.qsa_decode_int4_dense.pipeline);
    sparse = ctx_->query_pipeline_stats(pipes_.qsa_decode_int4_sparse.pipeline);
}

void VkQwen4Model::reset_qsa_timing_accum() {
    qsa_attn_ms_accum_ = 0.0;
    qsa_attn_layer_calls_ = 0;
}

double VkQwen4Model::last_qsa_attn_us_per_layer() const {
    return qsa_attn_layer_calls_ ? (qsa_attn_ms_accum_ * 1000.0 / static_cast<double>(qsa_attn_layer_calls_)) : 0.0;
}

void VkQwen4Model::assert_int4_tail_bound(uint32_t pos0, uint32_t committed, uint32_t B, const char* where) const {
    if (kv_mode_ == KvCacheMode::Int8G8) return;
    if (pos0 < committed || (pos0 - committed) + B > kInt4TailCap) {
        throw std::runtime_error(std::string("int4_asym tail ring overflow in ") + where +
                                 ": pos0=" + std::to_string(pos0) +
                                 " committed=" + std::to_string(committed) +
                                 " B=" + std::to_string(B));
    }
}

void VkQwen4Model::cmd_invalidate_int4_hot(VkCommandBuffer cmd, const VkLayerState& st, uint32_t min_block) const {
    if (!kv_offload_ || kv_mode_ == KvCacheMode::Int8G8 || st.rb_kv_int4_hot_desc.addr == 0ull) return;
    KvPromoteInt4PC pp{};
    pp.hot_desc_ptr = st.rb_kv_int4_hot_desc.addr;
    pp.max_blocks   = kv_hot_max_blocks_;
    pp.max_chunks   = kv_hot_max_chunks_;
    pp.min_block    = min_block;
    pp.mode         = 1u;
    pp.hot_blocks   = kv_hot_blocks_;
    pp.hot_chunks   = kv_hot_chunks_;
    pp.v_chunk_size = (kv_mode_ == KvCacheMode::Int4Kc64Vc32) ? 32u : 64u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.kv_promote_int4.pipeline);
    vkCmdPushConstants(cmd, pipes_.kv_promote_int4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
    vkCmdDispatch(cmd, 1u, 1u, 1u);
}

void VkQwen4Model::cmd_encode_int4_chunks(
    VkCommandBuffer cmd, const VkLayerState& st,
    uint32_t chunk_start, uint32_t n_chunks,
    uint32_t pos_batch, uint32_t batch_len,
    VkDeviceAddress k_batch, VkDeviceAddress v_batch) const {
    if (kv_mode_ == KvCacheMode::Int8G8 || n_chunks == 0u) return;
    KvInt4EncodePC ep{};
    ep.k_tail_ptr     = st.k_tail.addr;
    ep.v_tail_ptr     = st.v_tail.addr;
    ep.k_batch_ptr    = k_batch;
    ep.v_batch_ptr    = v_batch;
    ep.page_table_ptr = st.rb_kv_page_table.addr;
    ep.chunk_start    = chunk_start;
    ep.n_chunks       = n_chunks;
    ep.pos_batch      = pos_batch;
    ep.batch_len      = batch_len;
    ep.v_chunk_size   = (kv_mode_ == KvCacheMode::Int4Kc64Vc32) ? 32u : 64u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.kv_int4_asym_encode.pipeline);
    vkCmdPushConstants(cmd, pipes_.kv_int4_asym_encode.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ep), &ep);
    vkCmdDispatch(cmd, cfg_.n_head_kv, n_chunks, div_ceil(cfg_.head_dim, 64u));
    ctx_->cmd_barrier_compute_to_compute(cmd);
    if (kv_offload_) {
        cmd_invalidate_int4_hot(cmd, st, chunk_start << 4u);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    }
}

void VkQwen4Model::flush_committed_int4_chunks_sync(bool flush_trunk, bool flush_mtp) {
    if (kv_mode_ == KvCacheMode::Int8G8) return;
    const uint32_t trunk_n = (flush_trunk && pos_ >= committed_q_len_ + kInt4ChunkTokens)
                                 ? ((pos_ - committed_q_len_) / kInt4ChunkTokens) : 0u;
    const uint32_t mtp_n = (flush_mtp && mtp_available() && mtp_pos_ >= mtp_committed_q_len_ + kInt4ChunkTokens)
                               ? ((mtp_pos_ - mtp_committed_q_len_) / kInt4ChunkTokens) : 0u;
    if (trunk_n == 0u && mtp_n == 0u) return;

    VkCommandBuffer cmd = cmd_state_->cmd_a;
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(flush_int4)");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(flush_int4)");

    if (trunk_n > 0u) {
        const uint32_t ch0 = committed_q_len_ / kInt4ChunkTokens;
        for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
            if (!layers_[l].is_recurrent) {
                cmd_encode_int4_chunks(cmd, states_[l], ch0, trunk_n);
            }
        }
    }
    if (mtp_n > 0u) {
        const uint32_t ch0 = mtp_committed_q_len_ / kInt4ChunkTokens;
        cmd_encode_int4_chunks(cmd, states_[mtp_layer_index_], ch0, mtp_n);
    }

    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(flush_int4)");
    ctx_->submit_and_wait(cmd);
    if (trunk_n > 0u) committed_q_len_ += trunk_n * kInt4ChunkTokens;
    if (mtp_n > 0u) mtp_committed_q_len_ += mtp_n * kInt4ChunkTokens;
}

void VkQwen4Model::reset_state() {
    VkCommandBuffer cmd = cmd_state_->cmd_a;
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(reset_state)");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(reset_state)");

    if (cmd_state_->d_idx_topk_scratch.buffer != VK_NULL_HANDLE) {
        vkCmdFillBuffer(cmd, cmd_state_->d_idx_topk_scratch.buffer,
                        cmd_state_->d_idx_topk_scratch.buffer_offset,
                        cmd_state_->d_idx_topk_scratch.bytes, 0u);
    }
    if (cmd_state_->d_argmax_scratch.buffer != VK_NULL_HANDLE) {
        vkCmdFillBuffer(cmd, cmd_state_->d_argmax_scratch.buffer,
                        cmd_state_->d_argmax_scratch.buffer_offset,
                        cmd_state_->d_argmax_scratch.bytes, 0u);
    }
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
        if (st.k_tail.buffer != VK_NULL_HANDLE) {
            vkCmdFillBuffer(cmd, st.k_tail.buffer, st.k_tail.buffer_offset, st.k_tail.bytes, 0);
        }
        if (st.v_tail.buffer != VK_NULL_HANDLE) {
            vkCmdFillBuffer(cmd, st.v_tail.buffer, st.v_tail.buffer_offset, st.v_tail.bytes, 0);
        }
        if (kv_offload_ && st.kv_block_slot.buffer != VK_NULL_HANDLE) {
            vkCmdFillBuffer(cmd, st.kv_block_slot.buffer, st.kv_block_slot.buffer_offset, st.kv_block_slot.bytes, 0xFFFFFFFFu);
            vkCmdFillBuffer(cmd, st.kv_slot_block.buffer, st.kv_slot_block.buffer_offset, st.kv_slot_block.bytes, 0xFFFFFFFFu);
            vkCmdFillBuffer(cmd, st.kv_slot_last_gen.buffer, st.kv_slot_last_gen.buffer_offset, st.kv_slot_last_gen.bytes, 0u);
            if (st.rb_kv_hot_meta.mapped != nullptr) {
                std::memset(st.rb_kv_hot_meta.mapped, 0, 4ull * sizeof(uint32_t));
            }
            if (st.kv_chunk_slot.buffer != VK_NULL_HANDLE) {
                vkCmdFillBuffer(cmd, st.kv_chunk_slot.buffer, st.kv_chunk_slot.buffer_offset, st.kv_chunk_slot.bytes, 0xFFFFFFFFu);
                vkCmdFillBuffer(cmd, st.kv_cslot_chunk.buffer, st.kv_cslot_chunk.buffer_offset, st.kv_cslot_chunk.bytes, 0xFFFFFFFFu);
                vkCmdFillBuffer(cmd, st.kv_cslot_last_gen.buffer, st.kv_cslot_last_gen.buffer_offset, st.kv_cslot_last_gen.bytes, 0u);
                if (st.rb_kv_hot_cmeta.mapped != nullptr) {
                    std::memset(st.rb_kv_hot_cmeta.mapped, 0, 4ull * sizeof(uint32_t));
                }
            }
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
    committed_q_len_ = 0;
    mtp_committed_q_len_ = 0;
    if (expert_cache_) {
        expert_cache_->on_session_reset();
    }
}

void VkQwen4Model::record_qsa_block(VkCommandBuffer cmd, const VkLayerWeights& lw,
                                    const VkLayerState& st, int64_t pos,
                                    bool is_mtp, bool allow_int4_flush) {
    const uint32_t N = cfg_.n_embd;
        cmd_gemv(cmd, lw.attn_q, N, cfg_.n_head * 2u * cfg_.head_dim, d_mixed_dev_.addr, d_qsa_q_full_.addr);
        if (lw.attn_k.type == GgmlType::BF16 && lw.attn_v.type == GgmlType::BF16 &&
            lw.indexer_q_proj.type == GgmlType::BF16 && lw.indexer_k_proj.type == GgmlType::BF16) {
            const uint32_t n0 = cfg_.n_head_kv * cfg_.head_dim;
            const uint32_t n1 = cfg_.n_head_kv * cfg_.v_head_dim;
            const uint32_t n2 = cfg_.idx_n_head * cfg_.idx_dim;
            const uint32_t n3 = cfg_.idx_dim;
            const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
            Bf16GemvPack4PC bpc{};
            bpc.a0_ptr = lw.attn_k.addr;
            bpc.a1_ptr = lw.attn_v.addr;
            bpc.a2_ptr = lw.indexer_q_proj.addr;
            bpc.a3_ptr = lw.indexer_k_proj.addr;
            bpc.y0_ptr = d_qsa_k_cur_.addr;
            bpc.y1_ptr = d_qsa_v_cur_.addr;
            bpc.y2_ptr = d_idx_q_raw_.addr;
            bpc.y3_ptr = d_idx_k_raw_.addr;
            bpc.x_ptr  = d_mixed_dev_.addr;
            bpc.K = N;
            bpc.N0 = n0;
            bpc.N1 = n1;
            bpc.N2 = n2;
            bpc.N3 = n3;
            bpc.batch_m = 1u;
            bpc.in_stride = N;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.bf16_gemv_pack4.pipeline);
            vkCmdPushConstants(cmd, pipes_.bf16_gemv_pack4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
            vkCmdDispatch(cmd, div_ceil(n0 + n1 + n2 + n3, 4u), 1, 1);
            if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd), DenseProfKind::BF16);
        } else {
            cmd_gemv(cmd, lw.attn_k, N, cfg_.n_head_kv * cfg_.head_dim, d_mixed_dev_.addr, d_qsa_k_cur_.addr);
            cmd_gemv(cmd, lw.attn_v, N, cfg_.n_head_kv * cfg_.v_head_dim, d_mixed_dev_.addr, d_qsa_v_cur_.addr);
            cmd_gemv(cmd, lw.indexer_q_proj, N, cfg_.idx_n_head * cfg_.idx_dim, d_mixed_dev_.addr, d_idx_q_raw_.addr);
            cmd_gemv(cmd, lw.indexer_k_proj, N, cfg_.idx_dim, d_mixed_dev_.addr, d_idx_k_raw_.addr);
        }
        ctx_->cmd_barrier_compute_to_compute(cmd);

        const uint32_t pq_qsa0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
        const bool is_int4 = (kv_mode_ != KvCacheMode::Int8G8);
        const uint32_t cur_committed = is_mtp ? mtp_committed_q_len_ : committed_q_len_;
        if (!is_int4) {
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
            qp.pos               = static_cast<uint32_t>(pos);
            qp.mode              = 0u;
            qp.eps               = cfg_.rms_eps;
            qp.use_sparse        = 0u;
            qp.hot_ptr           = kv_offload_ ? st.rb_kv_hot_desc.addr : 0ull;
            qp.hot_max_blocks    = kv_offload_ ? kv_hot_max_blocks_ : 0u;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_decode.pipeline);
            vkCmdPushConstants(cmd, pipes_.qsa_decode.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp), &qp);
            vkCmdDispatch(cmd, cfg_.n_head + cfg_.n_head_kv, 1, 1);
        } else {
            QsaDecodeInt4AuxPC ap{};
            ap.q_full_ptr        = d_qsa_q_full_.addr;
            ap.k_cur_ptr         = d_qsa_k_cur_.addr;
            ap.v_cur_ptr         = d_qsa_v_cur_.addr;
            ap.q_norm_ptr        = lw.attn_q_norm.addr;
            ap.k_norm_ptr        = lw.attn_k_norm.addr;
            ap.q_cur_ptr         = d_qsa_q_cur_.addr;
            ap.k_tail_ptr        = st.k_tail.addr;
            ap.v_tail_ptr        = st.v_tail.addr;
            ap.rope_inv_freq_ptr = d_rope_inv_freq_.addr;
            ap.attn_out_ptr      = d_qsa_attn_out_.addr;
            ap.split_scratch_ptr = d_qsa_split_scratch_.addr;
            ap.pos               = static_cast<uint32_t>(pos);
            ap.mode              = 0u;
            ap.n_splits          = 1u;
            ap.eps               = cfg_.rms_eps;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_decode_int4_aux.pipeline);
            vkCmdPushConstants(cmd, pipes_.qsa_decode_int4_aux.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ap), &ap);
            vkCmdDispatch(cmd, cfg_.n_head + cfg_.n_head_kv, 1, 1);
        }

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
            const uint32_t pq_i1 = active_prof_ ? active_prof_->mark(cmd) : 0u;
            ip.mode = 1u;
            vkCmdPushConstants(cmd, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
            vkCmdDispatch(cmd, div_ceil(n_bid, 32u), 1, 1);
            if (active_prof_) active_prof_->add(pq_i1, active_prof_->mark(cmd), DenseProfKind::QSA_Idx1);
            ctx_->cmd_barrier_compute_to_compute(cmd);

            const uint32_t pq_i2 = active_prof_ ? active_prof_->mark(cmd) : 0u;
            if (n_bid <= 2048u || cmd_state_->d_idx_topk_scratch.addr == 0ull) {
                ip.mode = 2u;
                vkCmdPushConstants(cmd, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                vkCmdDispatch(cmd, 1, 1, 1);
            } else {
                const uint32_t wg_g = std::min<uint32_t>(64u, div_ceil(n_bid, 256u));
                ip.tail_snap_ptr = cmd_state_->d_idx_topk_scratch.addr;
                ip.mode = 5u;
                vkCmdPushConstants(cmd, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                vkCmdDispatch(cmd, wg_g, 1, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd);

                ip.mode = 6u;
                vkCmdPushConstants(cmd, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                vkCmdDispatch(cmd, wg_g, 1, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd);

                ip.mode = 7u;
                vkCmdPushConstants(cmd, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                vkCmdDispatch(cmd, 1, 1, 1);
                ip.tail_snap_ptr = 0ull;
            }
            if (active_prof_) active_prof_->add(pq_i2, active_prof_->mark(cmd), DenseProfKind::QSA_Idx2);
            ctx_->cmd_barrier_compute_to_compute(cmd);

            if (kv_offload_) {
                if (!is_int4) {
                    KvPromotePC pp{};
                    pp.page_table_ptr = st.rb_kv_page_table.addr;
                    pp.hot_desc_ptr   = st.rb_kv_hot_desc.addr;
                    pp.sel_blocks_ptr = d_idx_sel_blocks_.addr;
                    pp.miss_list_ptr  = d_kv_miss_list_.addr;
                    pp.n_sel          = kMaxSparseBlocks;
                    pp.max_blocks     = kv_hot_max_blocks_;
                    pp.min_block      = 0u;
                    pp.mode           = 0u;
                    pp.hot_blocks     = kv_hot_blocks_;
                    const uint32_t pq_kp12 = active_prof_ ? active_prof_->mark(cmd) : 0u;
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.kv_promote.pipeline);
                    vkCmdPushConstants(cmd, pipes_.kv_promote.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
                    vkCmdDispatch(cmd, 1, 1, 1);
                    if (active_prof_) active_prof_->add(pq_kp12, active_prof_->mark(cmd), DenseProfKind::KV_P12);
                    ctx_->cmd_barrier_compute_to_compute(cmd);

                    pp.mode = 2u;
                    const uint32_t pq_kp3 = active_prof_ ? active_prof_->mark(cmd) : 0u;
                    vkCmdPushConstants(cmd, pipes_.kv_promote.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
                    vkCmdDispatch(cmd, kv_promote_wgs_, 1, 1);
                    if (active_prof_) active_prof_->add(pq_kp3, active_prof_->mark(cmd), DenseProfKind::KV_P3);
                    ctx_->cmd_barrier_compute_to_compute(cmd);
                } else {
                    KvPromoteInt4PC pp{};
                    pp.page_table_ptr   = st.rb_kv_page_table.addr;
                    pp.hot_desc_ptr     = st.rb_kv_int4_hot_desc.addr;
                    pp.sel_blocks_ptr   = d_idx_sel_blocks_.addr;
                    pp.b_miss_list_ptr  = d_kv_miss_list_.addr;
                    pp.c_miss_list_ptr  = d_kv_cmiss_list_.addr;
                    pp.n_sel            = kMaxSparseBlocks;
                    pp.committed_blocks = cur_committed >> 2u;
                    pp.max_blocks       = kv_hot_max_blocks_;
                    pp.max_chunks       = kv_hot_max_chunks_;
                    pp.min_block        = 0u;
                    pp.mode             = 0u;
                    pp.hot_blocks       = kv_hot_blocks_;
                    pp.hot_chunks       = kv_hot_chunks_;
                    pp.v_chunk_size     = (kv_mode_ == KvCacheMode::Int4Kc64Vc32) ? 32u : 64u;
                    const uint32_t pq_kp12 = active_prof_ ? active_prof_->mark(cmd) : 0u;
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.kv_promote_int4.pipeline);
                    vkCmdPushConstants(cmd, pipes_.kv_promote_int4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
                    vkCmdDispatch(cmd, 1, 1, 1);
                    if (active_prof_) active_prof_->add(pq_kp12, active_prof_->mark(cmd), DenseProfKind::KV_P12);
                    ctx_->cmd_barrier_compute_to_compute(cmd);

                    pp.mode = 2u;
                    const uint32_t pq_kp3 = active_prof_ ? active_prof_->mark(cmd) : 0u;
                    vkCmdPushConstants(cmd, pipes_.kv_promote_int4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
                    vkCmdDispatch(cmd, kv_promote_wgs_, 1, 1);
                    if (active_prof_) active_prof_->add(pq_kp3, active_prof_->mark(cmd), DenseProfKind::KV_P3);
                    ctx_->cmd_barrier_compute_to_compute(cmd);
                }
            }
        }

        const uint32_t pq_qd = active_prof_ ? active_prof_->mark(cmd) : 0u;
        if (!is_int4) {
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
            qp.pos               = static_cast<uint32_t>(pos);
            qp.mode              = 1u;
            qp.eps               = cfg_.rms_eps;
            qp.use_sparse        = use_sparse ? 1u : 0u;
            qp.hot_ptr           = kv_offload_ ? st.rb_kv_hot_desc.addr : 0ull;
            qp.hot_max_blocks    = kv_offload_ ? kv_hot_max_blocks_ : 0u;
            qp.n_splits          = use_sparse ? qsa_dec_splits_ : 1u;
            qp.split_scratch_ptr = d_qsa_split_scratch_.addr;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_decode.pipeline);
            vkCmdPushConstants(cmd, pipes_.qsa_decode.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp), &qp);
            if (use_sparse) {
                vkCmdDispatch(cmd, cfg_.n_head / 4u, qsa_dec_splits_, 1);
                if (qsa_dec_splits_ > 1u) {
                    ctx_->cmd_barrier_compute_to_compute(cmd);
                    qp.mode = 2u;
                    vkCmdPushConstants(cmd, pipes_.qsa_decode.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp), &qp);
                    vkCmdDispatch(cmd, cfg_.n_head, 1, 1);
                }
            } else {
                vkCmdDispatch(cmd, cfg_.n_head, 1, 1);
            }
        } else {
            const uint32_t dense_tiles = cur_committed >> 4u;
            const uint32_t n_splits = use_sparse
                ? std::min<uint32_t>(qsa_dec_splits_, 32u)
                : ((dense_tiles < 16u) ? 1u : std::min<uint32_t>(qsa_dec_splits_, dense_tiles));
            QsaDecodeInt4PC dp{};
            dp.q_full_ptr        = d_qsa_q_full_.addr;
            dp.q_cur_ptr         = d_qsa_q_cur_.addr;
            dp.page_table_ptr    = st.rb_kv_page_table.addr;
            dp.k_tail_ptr        = st.k_tail.addr;
            dp.v_tail_ptr        = st.v_tail.addr;
            dp.sel_blocks_ptr    = d_idx_sel_blocks_.addr;
            dp.attn_out_ptr      = d_qsa_attn_out_.addr;
            dp.hot_ptr           = (use_sparse && kv_offload_) ? st.rb_kv_int4_hot_desc.addr : 0ull;
            dp.split_scratch_ptr = d_qsa_split_scratch_.addr;
            dp.pos               = static_cast<uint32_t>(pos);
            dp.committed_q_len   = cur_committed;
            dp.hot_max_blocks    = kv_offload_ ? kv_hot_max_blocks_ : 0u;
            dp.hot_max_chunks    = kv_offload_ ? kv_hot_max_chunks_ : 0u;
            dp.n_splits          = n_splits;
            const ComputePipeline& dpipe = use_sparse ? pipes_.qsa_decode_int4_sparse : pipes_.qsa_decode_int4_dense;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dpipe.pipeline);
            vkCmdPushConstants(cmd, dpipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dp), &dp);
            vkCmdDispatch(cmd, cfg_.n_head_kv, n_splits, 1u);
            if (n_splits > 1u) {
                ctx_->cmd_barrier_compute_to_compute(cmd);
                QsaDecodeInt4AuxPC ap{};
                ap.q_full_ptr        = d_qsa_q_full_.addr;
                ap.attn_out_ptr      = d_qsa_attn_out_.addr;
                ap.split_scratch_ptr = d_qsa_split_scratch_.addr;
                ap.pos               = static_cast<uint32_t>(pos);
                ap.mode              = 2u;
                ap.n_splits          = n_splits;
                ap.eps               = cfg_.rms_eps;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_decode_int4_aux.pipeline);
                vkCmdPushConstants(cmd, pipes_.qsa_decode_int4_aux.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ap), &ap);
                vkCmdDispatch(cmd, cfg_.n_head, 1u, 1u);
            }
        }
        if (active_prof_) {
            const uint32_t pq_end = active_prof_->mark(cmd);
            active_prof_->add(pq_qd, pq_end, DenseProfKind::QSA_Dec);
            active_prof_->add(pq_qsa0, pq_end, DenseProfKind::QSA);
        }
        ctx_->cmd_barrier_compute_to_compute(cmd);

        if (is_int4 && allow_int4_flush && ((static_cast<uint32_t>(pos) + 1u) & (kInt4ChunkTokens - 1u)) == 0u) {
            const uint32_t ch = ((static_cast<uint32_t>(pos) + 1u) / kInt4ChunkTokens) - 1u;
            cmd_encode_int4_chunks(cmd, st, ch, 1u);
        }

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
    if (kv_mode_ != KvCacheMode::Int8G8) {
        if (pos_ >= committed_q_len_ + kInt4ChunkTokens) {
            flush_committed_int4_chunks_sync(true, false);
        }
        assert_int4_tail_bound(pos_, committed_q_len_, 1u, "forward_token");
    }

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

    const bool emit_ts = (profile_timestamps_ || trace);
    DenseProfiler prof{};
    if (emit_ts) {
        prof.tpool = &tpool;
        prof.spans.reserve(1024);
        active_prof_ = &prof;
    }

    auto record_layer_trunk = [&](uint32_t l, const SoftmaxTopK8PC& stpc, bool skip_first_rms_norm) {
        const VkLayerWeights& lw = layers_[l];
        const VkLayerState& st = states_[l];

        if (lw.has_ple) {
            cmd_gemv(cmd_a, lw.ple_key, N, D, rb_ple_emb_.addr, d_ple_key_raw_.addr);
            cmd_gemv(cmd_a, lw.ple_value, N, N, rb_ple_emb_.addr, d_ple_value_.addr);
            if (!skip_first_rms_norm) {
                cmd_rms_norm(cmd_a, d_R_.addr, lw.ple_norm_query.addr, d_ple_query_.addr, N, HC, false);
            }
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

        cmd_hc_read(cmd_a, d_R_.addr, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, true, d_mixed_dev_.addr,
                    lw.has_ple ? false : skip_first_rms_norm);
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
            const uint32_t pq_gdn0 = active_prof_ ? active_prof_->mark(cmd_a) : 0u;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.gdn_step.pipeline);
            vkCmdPushConstants(cmd_a, pipes_.gdn_step.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
            vkCmdDispatch(cmd_a, cfg_.ssm_conv_channels / 128u, 1, 1);
            if (active_prof_) active_prof_->add(pq_gdn0, active_prof_->mark(cmd_a), DenseProfKind::GDN);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            const uint32_t pq_gdn1 = active_prof_ ? active_prof_->mark(cmd_a) : 0u;
            gp.mode = 1u;
            vkCmdPushConstants(cmd_a, pipes_.gdn_step.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
            vkCmdDispatch(cmd_a, cfg_.ssm_v_heads, 1, 1);
            if (active_prof_) active_prof_->add(pq_gdn1, active_prof_->mark(cmd_a), DenseProfKind::GDN_Scan);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            cmd_gemv(cmd_a, lw.ssm_out, cfg_.ssm_inner, N, d_gdn_y_.addr, d_block_out_.addr);
        } else {
            record_qsa_block(cmd_a, lw, st, static_cast<int64_t>(pos_), false, true);
        }

        ctx_->cmd_barrier_compute_to_compute(cmd_a);
        cmd_hc_write_rms_norm(cmd_a, d_R_.addr, d_block_out_.addr, inject_addr,
                              lw.hc_ffn_norm.addr, d_xn_.addr, 0u);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        cmd_hc_read(cmd_a, d_R_.addr, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up, true, d_mixed_dev_.addr, true);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        if (lw.ffn_gate_inp.type == GgmlType::F32 && lw.ffn_gate_inp_shexp.type == GgmlType::F32) {
            const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd_a) : 0u;
            F32GemvPack2PC fpc{};
            fpc.a0_ptr = lw.ffn_gate_inp.addr;
            fpc.a1_ptr = lw.ffn_gate_inp_shexp.addr;
            fpc.y0_ptr = d_router_logits_.addr;
            fpc.y1_ptr = d_sh_scalar_logit_.addr;
            fpc.x_ptr  = d_mixed_dev_.addr;
            fpc.K = N;
            fpc.N0 = cfg_.n_expert;
            fpc.N1 = 1u;
            fpc.batch_m = 1u;
            fpc.in_stride = N;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.f32_gemv_pack2.pipeline);
            vkCmdPushConstants(cmd_a, pipes_.f32_gemv_pack2.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            vkCmdDispatch(cmd_a, div_ceil(cfg_.n_expert + 1u, 4u), 1, 1);
            if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd_a), DenseProfKind::F32);
        } else {
            cmd_gemv(cmd_a, lw.ffn_gate_inp, N, cfg_.n_expert, d_mixed_dev_.addr, d_router_logits_.addr);
            cmd_gemv(cmd_a, lw.ffn_gate_inp_shexp, N, 1u, d_mixed_dev_.addr, d_sh_scalar_logit_.addr);
        }
        const bool fused_shexp =
            (lw.ffn_gate_shexp.type == GgmlType::Q8_0 && lw.ffn_up_shexp.type == GgmlType::Q8_0 && (N & 31u) == 0u);
        if (fused_shexp) {
            const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd_a) : 0u;
            Q8GateUpSiluPC qpc{};
            qpc.a_gate_ptr = lw.ffn_gate_shexp.addr;
            qpc.a_up_ptr   = lw.ffn_up_shexp.addr;
            qpc.x_ptr      = d_mixed_dev_.addr;
            qpc.y_ptr      = d_sh_gate_.addr;
            qpc.K          = N;
            qpc.N          = cfg_.n_ff_shexp;
            qpc.batch_m    = 1u;
            qpc.in_stride  = N;
            qpc.out_stride = cfg_.n_ff_shexp;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.q8_0_gate_up_silu.pipeline);
            vkCmdPushConstants(cmd_a, pipes_.q8_0_gate_up_silu.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
            vkCmdDispatch(cmd_a, div_ceil(cfg_.n_ff_shexp, 4u), 1, 1);
            if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd_a), DenseProfKind::Q8_0);
        } else {
            cmd_gemv(cmd_a, lw.ffn_gate_shexp, N, cfg_.n_ff_shexp, d_mixed_dev_.addr, d_sh_gate_.addr);
            cmd_gemv(cmd_a, lw.ffn_up_shexp, N, cfg_.n_ff_shexp, d_mixed_dev_.addr, d_sh_up_.addr);
        }
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        const uint32_t pq_rs0 = active_prof_ ? active_prof_->mark(cmd_a) : 0u;
        vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.softmax_topk8.pipeline);
        vkCmdPushConstants(cmd_a, pipes_.softmax_topk8.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(stpc), &stpc);
        vkCmdDispatch(cmd_a, 1, 1, 1);

        if (!fused_shexp) {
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
        }
        if (active_prof_) active_prof_->add(pq_rs0, active_prof_->mark(cmd_a), DenseProfKind::RouterSiLU);

        cmd_gemv(cmd_a, lw.ffn_down_shexp, cfg_.n_ff_shexp, N, d_sh_gate_.addr, d_sh_out_.addr);
    };

    auto record_hc_write_rms_norm_moe = [&](VkCommandBuffer cmd,
                                            VkDeviceAddress r_addr,
                                            VkDeviceAddress inj_addr,
                                            VkDeviceAddress w_norm_addr,
                                            VkDeviceAddress y_addr,
                                            bool has_gpu,
                                            bool has_cpu,
                                            uint32_t inject_stride) {
        const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
        HcWriteRmsNormPC pc{};
        pc.r_ptr          = r_addr;
        pc.block_out_ptr  = d_gpu_moe_sum_.addr;
        pc.inject_ptr     = inj_addr;
        pc.w_ptr          = w_norm_addr;
        pc.y_ptr          = y_addr;
        pc.cpu_moe_ptr    = rb_routed_sum_.addr;
        pc.sh_out_ptr     = d_sh_out_.addr;
        pc.sh_logit_ptr   = d_sh_scalar_logit_.addr;
        pc.cols           = cfg_.n_embd;
        pc.groups         = cfg_.hc;
        pc.eps            = cfg_.rms_eps;
        pc.inject_stride  = inject_stride;
        pc.flags          = 1u | (has_gpu ? 2u : 0u) | (has_cpu ? 4u : 0u);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_write_rms_norm.pipeline);
        vkCmdPushConstants(cmd, pipes_.hc_write_rms_norm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, cfg_.hc, 1u, 1u);
        if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd), DenseProfKind::HC_WriteRN);
    };

    const bool want_argmax = compute_logits && (g_greedy_hook != nullptr) &&
                             (cmd_state_->d_argmax_out.buffer != VK_NULL_HANDLE) &&
                             (cmd_state_->hc_argmax_out.buffer != VK_NULL_HANDLE);
    const bool want_logits = compute_logits && (logits_out != nullptr);

    auto record_final_head = [&](bool flush_compute_with_logits, bool moe_has_gpu, bool moe_has_cpu) {
        if (want_logits || want_argmax) {
            record_hc_write_rms_norm_moe(cmd_a, d_R_.addr, inject_addr,
                                         output_hc_norm_.addr, d_xn_.addr,
                                         moe_has_gpu, moe_has_cpu, 0u);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
            cmd_hc_read(cmd_a, d_R_.addr, output_hc_norm_, output_hc_down_, output_hc_up_,
                        false, d_final_hidden_.addr, true);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
            cmd_gemv(cmd_a, output_, N, cfg_.vocab_size, d_final_hidden_.addr, d_logits_.addr);
            if (want_argmax) {
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
                ArgmaxF32PC apc{};
                apc.logits_ptr  = d_logits_.addr;
                apc.row_ids_bda = 0ull;
                apc.out_ptr     = cmd_state_->d_argmax_out.addr;
                apc.scratch_ptr = cmd_state_->d_argmax_scratch.addr;
                apc.N           = cfg_.vocab_size | 0x80000000u;
                apc.step_idx    = 0u;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.argmax_f32.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.argmax_f32.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(apc), &apc);
                vkCmdDispatch(cmd_a, 32u, 1u, 1u);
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
                vkCmdPipelineBarrier2(cmd_a, &dep);
            }
            if (want_logits) {
                VkBufferCopy copy_lg{};
                copy_lg.srcOffset = d_logits_.buffer_offset;
                copy_lg.dstOffset = hc_logits_.buffer_offset;
                copy_lg.size = static_cast<uint64_t>(cfg_.vocab_size) * sizeof(float);
                vkCmdCopyBuffer(cmd_a, d_logits_.buffer, hc_logits_.buffer, 1, &copy_lg);
            }
            if (want_argmax) {
                VkBufferCopy copy_am4{};
                copy_am4.srcOffset = cmd_state_->d_argmax_out.buffer_offset;
                copy_am4.dstOffset = cmd_state_->hc_argmax_out.buffer_offset;
                copy_am4.size = sizeof(uint32_t);
                vkCmdCopyBuffer(cmd_a, cmd_state_->d_argmax_out.buffer, cmd_state_->hc_argmax_out.buffer, 1, &copy_am4);
            }
            ctx_->cmd_barrier_transfer_to_host(cmd_a);
            if (flush_compute_with_logits) {
                ctx_->cmd_barrier_compute_to_host(cmd_a);
            }
        } else {
            cmd_split_moe_merge(cmd_a, moe_has_gpu, moe_has_cpu);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
            cmd_hc_write(cmd_a, d_R_.addr, d_block_out_.addr, inject_addr);
            ctx_->cmd_barrier_compute_to_host(cmd_a);
        }
    };

    const bool use_single_cb = (moe_mode_ == MoeExecMode::HybridSplitCache) && expert_cache_->has_host_bda();
    if (use_single_cb) {
        const uint64_t pub_val = expert_cache_->publish_completed_transfers();
        vk_check(vkResetCommandBuffer(cmd_a, 0), "vkResetCommandBuffer(single_cb)");
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd_a, &cbbi), "vkBeginCommandBuffer(single_cb)");

        if (emit_ts) {
            tpool.reset(cmd_a, 0, emit_ts ? 2048u : 88u);

            uint32_t prev_q = q_cur++;
            tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, prev_q);

            for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
                const uint32_t l_slots = expert_cache_->layer_slots(l);
                if (l == 0) {
                    VkBufferCopy copy_r{};
                    copy_r.srcOffset = rb_init_R_.buffer_offset;
                    copy_r.dstOffset = d_R_.buffer_offset;
                    copy_r.size = static_cast<uint64_t>(D) * sizeof(float);
                    vkCmdCopyBuffer(cmd_a, rb_init_R_.buffer, d_R_.buffer, 1, &copy_r);
                    ctx_->cmd_barrier_transfer_to_compute(cmd_a);
                } else {
                    const VkDeviceAddress next_norm =
                        layers_[l].has_ple ? layers_[l].ple_norm_query.addr : layers_[l].hc_attn_norm.addr;
                    const VkDeviceAddress next_y =
                        layers_[l].has_ple ? d_ple_query_.addr : d_xn_.addr;
                    record_hc_write_rms_norm_moe(cmd_a, d_R_.addr, inject_addr, next_norm, next_y, true, false, 0u);
                    ctx_->cmd_barrier_compute_to_compute(cmd_a);
                }

                const VkDeviceAddress tbl_addr = d_moe_table_.addr + static_cast<uint64_t>(l) * sizeof(GpuMoeTable);
                SoftmaxTopK8PC stpc{};
                stpc.logits_ptr     = d_router_logits_.addr;
                stpc.router_out_ptr = 0;
                stpc.cache_map_ptr  = (l_slots > 0)
                                          ? (rb_cache_map_.addr + static_cast<uint64_t>(l) * 256ull * sizeof(int32_t))
                                          : 0ull;
                stpc.layer_meta_ptr = rb_layer_cache_meta_.addr + static_cast<uint64_t>(l) * sizeof(LayerCacheMeta);
                stpc.moe_table_ptr  = tbl_addr;
                stpc.mixed_dev_ptr  = d_mixed_dev_.addr;
                stpc.mixed_hc_ptr   = 0;
                stpc.slot_bda_ptr   = (l_slots > 0) ? rb_slot_bda_table_.addr : 0ull;
                stpc.host_bda_ptr   = d_host_expert_bda_.addr + static_cast<uint64_t>(l) * 256ull * sizeof(HostExpertBda);
                stpc.chosen_out_ptr = hc_chosen_experts_.addr + static_cast<uint64_t>(l) * 8ull * sizeof(uint32_t);
                stpc.n_expert       = cfg_.n_expert;
                stpc.k_used         = cfg_.n_expert_used;
                stpc.hidden_n       = N;
                const LayerCacheMeta lmeta = expert_cache_->layer_meta(l);
                stpc.flags           = 4u;
                stpc.slot_base_idx   = expert_cache_->layer_slot_base(l);
                stpc.gate_stride_u32 = static_cast<uint32_t>(lmeta.gate_stride);
                stpc.up_stride_u32   = static_cast<uint32_t>(lmeta.up_stride);

                record_layer_trunk(l, stpc, l > 0u);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                const uint32_t dq1 = q_cur++;
                tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dq1);
                q_spans[n_spans++] = {prev_q, dq1, false};

                record_iq_moe(cmd_a, l, tbl_addr, cfg_.n_expert_used);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
                const uint32_t mq1 = q_cur++;
                tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq1);
                q_spans[n_spans++] = {dq1, mq1, true};
                prev_q = mq1;
            }

            record_final_head(true, true, false);

            const uint32_t dq1 = q_cur++;
            tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dq1);
            q_spans[n_spans++] = {prev_q, dq1, false};
        } else {
            for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
                const uint32_t l_slots = expert_cache_->layer_slots(l);
                if (l == 0) {
                    VkBufferCopy copy_r{};
                    copy_r.srcOffset = rb_init_R_.buffer_offset;
                    copy_r.dstOffset = d_R_.buffer_offset;
                    copy_r.size = static_cast<uint64_t>(D) * sizeof(float);
                    vkCmdCopyBuffer(cmd_a, rb_init_R_.buffer, d_R_.buffer, 1, &copy_r);
                    ctx_->cmd_barrier_transfer_to_compute(cmd_a);
                } else {
                    const VkDeviceAddress next_norm =
                        layers_[l].has_ple ? layers_[l].ple_norm_query.addr : layers_[l].hc_attn_norm.addr;
                    const VkDeviceAddress next_y =
                        layers_[l].has_ple ? d_ple_query_.addr : d_xn_.addr;
                    record_hc_write_rms_norm_moe(cmd_a, d_R_.addr, inject_addr, next_norm, next_y, true, false, 0u);
                    ctx_->cmd_barrier_compute_to_compute(cmd_a);
                }

                const VkDeviceAddress tbl_addr = d_moe_table_.addr + static_cast<uint64_t>(l) * sizeof(GpuMoeTable);
                SoftmaxTopK8PC stpc{};
                stpc.logits_ptr     = d_router_logits_.addr;
                stpc.router_out_ptr = 0;
                stpc.cache_map_ptr  = (l_slots > 0)
                                          ? (rb_cache_map_.addr + static_cast<uint64_t>(l) * 256ull * sizeof(int32_t))
                                          : 0ull;
                stpc.layer_meta_ptr = rb_layer_cache_meta_.addr + static_cast<uint64_t>(l) * sizeof(LayerCacheMeta);
                stpc.moe_table_ptr  = tbl_addr;
                stpc.mixed_dev_ptr  = d_mixed_dev_.addr;
                stpc.mixed_hc_ptr   = 0;
                stpc.slot_bda_ptr   = (l_slots > 0) ? rb_slot_bda_table_.addr : 0ull;
                stpc.host_bda_ptr   = d_host_expert_bda_.addr + static_cast<uint64_t>(l) * 256ull * sizeof(HostExpertBda);
                stpc.chosen_out_ptr = hc_chosen_experts_.addr + static_cast<uint64_t>(l) * 8ull * sizeof(uint32_t);
                stpc.n_expert       = cfg_.n_expert;
                stpc.k_used         = cfg_.n_expert_used;
                stpc.hidden_n       = N;
                const LayerCacheMeta lmeta = expert_cache_->layer_meta(l);
                stpc.flags           = 4u;
                stpc.slot_base_idx   = expert_cache_->layer_slot_base(l);
                stpc.gate_stride_u32 = static_cast<uint32_t>(lmeta.gate_stride);
                stpc.up_stride_u32   = static_cast<uint32_t>(lmeta.up_stride);

                record_layer_trunk(l, stpc, l > 0u);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
                record_iq_moe(cmd_a, l, tbl_addr, cfg_.n_expert_used);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
            }

            record_final_head(true, true, false);
        }

        vk_check(vkEndCommandBuffer(cmd_a), "vkEndCommandBuffer(single_cb)");

        const auto tw0 = clk::now();
        const uint64_t done_a = ctx_->submit_compute_async(
            cmd_a,
            (pub_val > 0) ? ctx_->transfer_timeline_sem() : VK_NULL_HANDLE,
            pub_val,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        ctx_->wait_compute(done_a);
        const auto tw1 = clk::now();
        gpu_wall_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        const auto* chosen_ptr = static_cast<const uint32_t*>(hc_chosen_experts_.mapped);
        const TokenExpertStats es = expert_cache_->record_token_batch_and_promote(
            chosen_ptr, cfg_.n_trunk_layers, done_a,
            expert_gate_views_, expert_up_views_, expert_down_views_);
        tok_hits   = es.hits;
        tok_misses = es.misses;
        tok_promos = es.promotions;
        if (trace) {
            std::printf("[vk-trace pos=%u single-cb] hits=%u misses=%u promos=%u l0_top0=%u\n",
                        pos_, tok_hits, tok_misses, tok_promos, chosen_ptr[0]);
        }
    } else {
        if (expert_cache_) {
            expert_cache_->flush_pending_promotions();
        }
        for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
            const VkLayerWeights& lw = layers_[l];

            vk_check(vkResetCommandBuffer(cmd_a, 0), "vkResetCommandBuffer(batch_a)");
            VkCommandBufferBeginInfo cbbi{};
            cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cmd_a, &cbbi), "vkBeginCommandBuffer(batch_a)");

            if (emit_ts && l == 0) {
                tpool.reset(cmd_a, 0, emit_ts ? 2048u : 176u);
            }

            if (pending_gpu_moe) {
                const uint32_t mq0 = emit_ts ? q_cur++ : 0u;
                if (emit_ts) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq0);
                record_iq_moe(cmd_a, pending_moe_layer, d_moe_table_.addr, pending_moe_plan.hit_count);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
                if (emit_ts) {
                    const uint32_t mq1 = q_cur++;
                    tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq1);
                    q_spans[n_spans++] = {mq0, mq1, true};
                }
            }

            const uint32_t dq0 = emit_ts ? q_cur++ : 0u;
            if (emit_ts) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dq0);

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
                const VkDeviceAddress next_norm =
                    lw.has_ple ? lw.ple_norm_query.addr : lw.hc_attn_norm.addr;
                const VkDeviceAddress next_y =
                    lw.has_ple ? d_ple_query_.addr : d_xn_.addr;
                record_hc_write_rms_norm_moe(cmd_a, d_R_.addr, inject_addr, next_norm, next_y, prev_has_gpu, prev_has_cpu, 0u);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
            }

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

            record_layer_trunk(l, stpc, l > 0u);
            ctx_->cmd_barrier_compute_to_host(cmd_a);

            if (emit_ts) {
                const uint32_t dq1 = q_cur++;
                tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dq1);
                q_spans[n_spans++] = {dq0, dq1, false};
            }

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

            RouterReadback rb{};
            std::memcpy(&rb, hc_router_out_.mapped, sizeof(rb));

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

                    const uint32_t mq0 = emit_ts ? q_cur++ : 0u;
                    if (emit_ts) tpool.write(cmd_b, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq0);
                    record_iq_moe(cmd_b, l, table_addr, plan.hit_count);
                    ctx_->cmd_barrier_compute_to_compute(cmd_b);
                    if (emit_ts) {
                        const uint32_t mq1 = q_cur++;
                        tpool.write(cmd_b, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq1);
                        q_spans[n_spans++] = {mq0, mq1, true};
                    }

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
                const uint32_t mq0 = emit_ts ? q_cur++ : 0u;
                if (emit_ts) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq0);
                record_iq_moe(cmd_a, pending_moe_layer, d_moe_table_.addr, pending_moe_plan.hit_count);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
                if (emit_ts) {
                    const uint32_t mq1 = q_cur++;
                    tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq1);
                    q_spans[n_spans++] = {mq0, mq1, true};
                }
            }

            const uint32_t dq0 = emit_ts ? q_cur++ : 0u;
            if (emit_ts) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dq0);

            if (!pending_gpu_moe) {
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
            }
            record_final_head(false, prev_has_gpu, prev_has_cpu);

            if (emit_ts) {
                const uint32_t dq1 = q_cur++;
                tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dq1);
                q_spans[n_spans++] = {dq0, dq1, false};
            }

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

    active_prof_ = nullptr;
    if (emit_ts && !prof.spans.empty()) {
        const auto pticks = tpool.read_ticks(200, prof.next_q - 200u);
        double totals[static_cast<size_t>(DenseProfKind::Count)] = {};
        uint32_t counts[static_cast<size_t>(DenseProfKind::Count)] = {};
        for (const auto& sp : prof.spans) {
            const uint64_t t0 = pticks[sp.q0 - 200u];
            const uint64_t t1 = pticks[sp.q1 - 200u];
            if (t1 >= t0) {
                const size_t idx = static_cast<size_t>(sp.kind);
                const double ms = tpool.ticks_to_ms(t1 - t0);
                totals[idx] += ms;
                ++counts[idx];
                if (sp.kind == DenseProfKind::QSA_Dec) {
                    qsa_attn_ms_accum_ += ms;
                    ++qsa_attn_layer_calls_;
                }
            }
        }
        if (trace) {
            auto show = [&](DenseProfKind k, const char* lbl) {
                const size_t i = static_cast<size_t>(k);
                if (counts[i] > 0) std::printf(" %s=%.2f(%u)", lbl, totals[i], counts[i]);
            };
            std::printf("[dense-profile pos=%u compute_logits=%d total=%.2f ms]", pos_, compute_logits ? 1 : 0, gpu_dense_ms);
            show(DenseProfKind::Q4_K, "Q4_K");
            show(DenseProfKind::Q5_K, "Q5_K");
            show(DenseProfKind::Q6_K_Trunk, "Q6_K_trunk");
            show(DenseProfKind::Q6_K_Head, "Q6_K_head");
            show(DenseProfKind::Q8_0, "Q8_0");
            show(DenseProfKind::BF16, "BF16");
            show(DenseProfKind::F32, "F32");
            show(DenseProfKind::IQ4_XS, "IQ4_XS");
            show(DenseProfKind::GDN, "GDN");
            show(DenseProfKind::GDN_Scan, "GDN_s");
            show(DenseProfKind::GDN_Norm, "GDN_n");
            show(DenseProfKind::QSA, "QSA");
            show(DenseProfKind::QSA_Idx1, "QSA_i1");
            show(DenseProfKind::QSA_Idx2, "QSA_i2");
            show(DenseProfKind::KV_P12, "KV_p12");
            show(DenseProfKind::KV_P3, "KV_p3");
            show(DenseProfKind::QSA_Dec, "QSA_dec");
            show(DenseProfKind::RMSNorm, "RMSNorm");
            show(DenseProfKind::HC, "HC");
            show(DenseProfKind::HC_WriteRN, "HC_wrn");
            show(DenseProfKind::HC_Down, "HC_dn");
            show(DenseProfKind::HC_Up, "HC_up");
            show(DenseProfKind::RouterSiLU, "RouterSiLU");
            std::printf("\n");
        }
    }

    if (compute_logits && logits_out != nullptr) {
        logits_out->resize(cfg_.vocab_size);
        std::memcpy(logits_out->data(), hc_logits_.mapped,
                    static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }
    if (want_argmax) {
        uint32_t tid = 0u;
        std::memcpy(&tid, cmd_state_->hc_argmax_out.mapped, sizeof(uint32_t));
        g_greedy_hook->token_id = tid;
    }

    pos_ += 1;
    if (kv_mode_ != KvCacheMode::Int8G8 && (pos_ & (kInt4ChunkTokens - 1u)) == 0u) {
        committed_q_len_ = pos_;
    }
    pf_last_rows_ = 0;

    if (timings_out != nullptr) {
        const auto t_total1 = clk::now();
        const double total_ms = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();
        timings_out->host_embed_ple_ms = host_embed_ms;
        timings_out->gpu_dense_ms      = gpu_dense_ms;
        timings_out->gpu_moe_ms        = gpu_moe_ms;
        timings_out->cpu_moe_ms        = cpu_moe_ms;
        timings_out->sync_overhead_ms  = emit_ts
                                             ? std::max(0.0, total_ms - host_embed_ms - gpu_dense_ms - gpu_moe_ms - cpu_moe_ms)
                                             : std::max(0.0, total_ms - host_embed_ms - gpu_wall_ms - cpu_moe_ms);
        timings_out->gpu_wall_ms       = gpu_wall_ms;
        timings_out->total_ms          = total_ms;
        timings_out->moe_hits          = tok_hits;
        timings_out->moe_misses        = tok_misses;
        timings_out->moe_promotions    = tok_promos;
    }
}

int32_t vk_forward_token_greedy(VkQwen4Model& model,
                                int32_t token_id,
                                VkForwardTimings* timings_out,
                                bool trace,
                                std::vector<float>* verify_logits_out) {
    GreedyArgmaxHook hook{};
    GreedyArgmaxHook* prev = g_greedy_hook;
    g_greedy_hook = &hook;
    try {
        model.forward_token(token_id, true, verify_logits_out, timings_out, trace);
    } catch (...) {
        g_greedy_hook = prev;
        throw;
    }
    g_greedy_hook = prev;
    return static_cast<int32_t>(hook.token_id);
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
    const uint64_t idx_bytes = page_i_elems * sizeof(uint16_t);
    const uint64_t per_layer = kq_bytes + vq_bytes + ks_bytes + vs_bytes + idx_bytes;

    uint32_t ref_qsa_layer = UINT32_MAX;
    uint32_t qsa_idx = 0;
    for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
        if (layers_[l].is_recurrent) continue;
        if (ref_qsa_layer == UINT32_MAX) ref_qsa_layer = l;

        for (uint32_t pg = 0; pg < 3u; ++pg) {
            std::vector<uint16_t> h_ip16(page_i_elems);
            for (size_t i = 0; i < page_i_elems; ++i) h_ip16[i] = fp32_to_fp16(h_ip[pg][i]);
            if (kv_offload_) {
                const uint64_t host_per_layer = kq_bytes + vq_bytes + ks_bytes + vs_bytes;
                auto* dst = static_cast<uint8_t*>(kv_host_page_slabs_[pg].mapped) +
                            static_cast<uint64_t>(qsa_idx) * host_per_layer;
                std::memcpy(dst, h_kq[pg].data(), kq_bytes); dst += kq_bytes;
                std::memcpy(dst, h_vq[pg].data(), vq_bytes); dst += vq_bytes;
                std::memcpy(dst, h_ks[pg].data(), ks_bytes); dst += ks_bytes;
                std::memcpy(dst, h_vs[pg].data(), vs_bytes);
                const GpuTensor& islab = kv_page_slabs_[pg];
                const uint64_t ioff = static_cast<uint64_t>(qsa_idx) * idx_bytes;
                GpuTensor tip{};
                tip.addr = islab.addr + ioff;
                tip.bytes = idx_bytes;
                tip.buffer = islab.buffer;
                tip.buffer_offset = ioff;
                tip.pool = MemoryPoolKind::DeviceLocal;
                alloc_->upload_to_device(tip, h_ip16.data(), idx_bytes);
            } else {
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
                alloc_->upload_to_device(tip, h_ip16.data(), idx_bytes);
            }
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
        vkCmdDispatch(cmd, div_ceil(n_bid, 32u), 1, 1);
        ctx_->cmd_barrier_compute_to_compute(cmd);

        ip.mode = 2u;
        vkCmdPushConstants(cmd, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
        vkCmdDispatch(cmd, 1, 1, 1);
        ctx_->cmd_barrier_compute_to_compute(cmd);

        if (kv_offload_) {
            KvPromotePC pp{};
            pp.page_table_ptr = st.rb_kv_page_table.addr;
            pp.hot_desc_ptr   = st.rb_kv_hot_desc.addr;
            pp.sel_blocks_ptr = d_idx_sel_blocks_.addr;
            pp.miss_list_ptr  = d_kv_miss_list_.addr;
            pp.n_sel          = kMaxSparseBlocks;
            pp.max_blocks     = kv_hot_max_blocks_;
            pp.min_block      = 0u;
            pp.mode           = 0u;
            pp.hot_blocks     = kv_hot_blocks_;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.kv_promote.pipeline);
            vkCmdPushConstants(cmd, pipes_.kv_promote.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
            vkCmdDispatch(cmd, 1, 1, 1);
            ctx_->cmd_barrier_compute_to_compute(cmd);

            pp.mode = 2u;
            vkCmdPushConstants(cmd, pipes_.kv_promote.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
            vkCmdDispatch(cmd, kv_promote_wgs_, 1, 1);
            ctx_->cmd_barrier_compute_to_compute(cmd);
        }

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
        qp.hot_ptr           = kv_offload_ ? st.rb_kv_hot_desc.addr : 0ull;
        qp.hot_max_blocks    = kv_offload_ ? kv_hot_max_blocks_ : 0u;
        qp.n_splits          = qsa_dec_splits_;
        qp.split_scratch_ptr = d_qsa_split_scratch_.addr;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_decode.pipeline);
        vkCmdPushConstants(cmd, pipes_.qsa_decode.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp), &qp);
        vkCmdDispatch(cmd, NH / 4u, qsa_dec_splits_, 1);
        if (qsa_dec_splits_ > 1u) {
            ctx_->cmd_barrier_compute_to_compute(cmd);
            qp.mode = 2u;
            vkCmdPushConstants(cmd, pipes_.qsa_decode.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp), &qp);
            vkCmdDispatch(cmd, NH, 1, 1);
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
    if (kv_offload_ && rb_pf_stage_pt_.buffer == VK_NULL_HANDLE) {
        // Alias the 160 MiB contiguous dead region [pf_xn_, pf_xn_f16_, pf_hc_gate_raw_]
        // (64 + 32 + 64 = 160 MiB >= 32 pages x 5.0 MiB int8 or 2.25/2.375 MiB int4) during qsa_prefill_fa.
        rb_pf_stage_pt_ = alloc_->alloc(MemoryPoolKind::ReBar, sizeof(KvPageTable), GgmlType::I8);
        auto* spt = static_cast<KvPageTable*>(rb_pf_stage_pt_.mapped);
        std::memset(spt, 0, sizeof(KvPageTable));
        uint64_t kq_b = 0, vq_b = 0, ks_b = 0, vs_b = 0;
        if (kv_mode_ == KvCacheMode::Int8G8) {
            kq_b = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv * cfg_.head_dim;
            vq_b = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv * cfg_.v_head_dim;
            ks_b = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv *
                   (cfg_.head_dim / kKvQ8Group) * sizeof(uint16_t);
            vs_b = static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv *
                   (cfg_.v_head_dim / kKvQ8Group) * sizeof(uint16_t);
        } else {
            const uint32_t v_csz = (kv_mode_ == KvCacheMode::Int4Kc64Vc32) ? 32u : 64u;
            kq_b = static_cast<uint64_t>(kKvPageTokens / 4u) * cfg_.n_head_kv * cfg_.head_dim * sizeof(uint16_t);
            vq_b = static_cast<uint64_t>(kKvPageTokens / 4u) * cfg_.n_head_kv * cfg_.v_head_dim * sizeof(uint16_t);
            ks_b = static_cast<uint64_t>(kKvPageTokens / 64u) * cfg_.n_head_kv * cfg_.head_dim * 4ull;
            vs_b = static_cast<uint64_t>(kKvPageTokens / v_csz) * cfg_.n_head_kv * cfg_.v_head_dim * 4ull;
        }
        const uint64_t pg_b = kq_b + vq_b + ks_b + vs_b;
        for (uint32_t pg = 0; pg < kKvMaxPages; ++pg) {
            const uint64_t pbase = pf_xn_addr_ + static_cast<uint64_t>(pg) * pg_b;
            spt->k_q[pg] = pbase;
            spt->v_q[pg] = pbase + kq_b;
            spt->k_s[pg] = pbase + kq_b + vq_b;
            spt->v_s[pg] = pbase + kq_b + vq_b + ks_b;
        }
    }

    const uint64_t scatter_stride = align_up_256_u64(static_cast<uint64_t>(kPrefillChunk) * sizeof(TokScatterEntry));
    rb_pf_init_R_      = alloc_->alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(kPrefillChunk) * D * sizeof(float), GgmlType::F32);
    rb_pf_ple_emb_     = alloc_->alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(kPrefillChunk) * N * sizeof(float), GgmlType::F32);
    rb_pf_cpu_out_     = alloc_->alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(kPrefillChunk) * N * sizeof(float), GgmlType::F32);
    rb_pf_mb_ptrs_     = alloc_->alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(kMaxPrefillMicroBatches) * 256ull, GgmlType::I8);
    rb_pf_mb_toks_     = alloc_->alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(kPrefillChunk) * 8ull * sizeof(uint32_t), GgmlType::I32);
    rb_pf_mb_scatter_  = alloc_->alloc(MemoryPoolKind::ReBar, static_cast<uint64_t>(kMaxPrefillMicroBatches) * scatter_stride, GgmlType::I8);
    hc_pf_router_      = alloc_->alloc(MemoryPoolKind::HostCached, static_cast<uint64_t>(kPrefillChunk) * sizeof(RouterReadback), GgmlType::I8);
    hc_pf_mixed_       = alloc_->alloc(MemoryPoolKind::HostCached, static_cast<uint64_t>(kPrefillChunk) * N * sizeof(float), GgmlType::F32);
    d_verify_moe_table_  = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                         static_cast<uint64_t>(cfg_.n_trunk_layers) * sizeof(VerifyMoeTable), GgmlType::I8);
    d_verify_moe_inter_  = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                         32ull * 4ull * cfg_.n_ff * sizeof(float), GgmlType::F32);
    d_verify_router_out_ = alloc_->alloc(MemoryPoolKind::DeviceLocal, 4ull * sizeof(RouterReadback), GgmlType::I8);
    hc_verify_chosen_    = alloc_->alloc(MemoryPoolKind::HostCached,
                                         4ull * cfg_.n_trunk_layers * 8ull * sizeof(uint32_t), GgmlType::I32);
    if (verify_snap_stride_ > 0ull) {
        d_verify_row_snap_ = alloc_->alloc(MemoryPoolKind::DeviceLocal,
                                           3ull * verify_snap_stride_, GgmlType::I8);
    }
    if (hc_row_logits_.buffer == VK_NULL_HANDLE) {
        hc_row_logits_ = alloc_->alloc(MemoryPoolKind::HostCached,
                                       static_cast<uint64_t>(kSpecMaxRows) * cfg_.vocab_size * sizeof(float),
                                       GgmlType::F32);
    }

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

static uint32_t env_u32_hex_or_dec(const char* name, uint32_t default_val) {
    const char* s = std::getenv(name);
    if (!s || !*s) return default_val;
    return static_cast<uint32_t>(std::strtoul(s, nullptr, 0));
}

const ComputePipeline* VkQwen4Model::coop_gemm_dense_for(GgmlType t, bool use_bm64) const {
    // Bitmask bits: 0=F32, 1=BF16, 2=Q8_0, 3=Q4_K, 4=Q5_K, 5=Q6_K, 6=IQ4_XS (default all enabled: 0x7F)
    static const uint32_t mask = env_u32_hex_or_dec("QWEN4_FUSED_DENSE_COOP", 0x7Fu);
    switch (t) {
        case GgmlType::F32:    return (mask & (1u << 0)) ? (use_bm64 ? &pipes_.coop_gemm_f32_bm64    : &pipes_.coop_gemm_f32)    : nullptr;
        case GgmlType::BF16:   return (mask & (1u << 1)) ? (use_bm64 ? &pipes_.coop_gemm_bf16_bm64   : &pipes_.coop_gemm_bf16)   : nullptr;
        case GgmlType::Q8_0:   return (mask & (1u << 2)) ? (use_bm64 ? &pipes_.coop_gemm_q8_0_bm64   : &pipes_.coop_gemm_q8_0)   : nullptr;
        case GgmlType::Q4_K:   return (mask & (1u << 3)) ? (use_bm64 ? &pipes_.coop_gemm_q4_k_bm64   : &pipes_.coop_gemm_q4_k)   : nullptr;
        case GgmlType::Q5_K:   return (mask & (1u << 4)) ? (use_bm64 ? &pipes_.coop_gemm_q5_k_bm64   : &pipes_.coop_gemm_q5_k)   : nullptr;
        case GgmlType::Q6_K:   return (mask & (1u << 5)) ? (use_bm64 ? &pipes_.coop_gemm_q6_k_bm64   : &pipes_.coop_gemm_q6_k)   : nullptr;
        case GgmlType::IQ4_XS: return (mask & (1u << 6)) ? (use_bm64 ? &pipes_.coop_gemm_iq4_xs_bm64 : &pipes_.coop_gemm_iq4_xs) : nullptr;
        default:               return nullptr;
    }
}

const ComputePipeline* VkQwen4Model::coop_gemm_iq_for(GgmlType t, bool use_bm64) const {
    // Bitmask bits: 0=IQ3_S, 1=IQ3_XXS, 2=IQ2_XXS, 3=IQ2_XS, 4=IQ2_S, 5=IQ1_M (default all enabled: 0x3F)
    static const uint32_t mask = env_u32_hex_or_dec("QWEN4_FUSED_IQ_COOP", 0x3Fu);
    static const uint32_t lds_mask = env_u32_hex_or_dec("QWEN4_IQ_LDS_LUT", 0x0Fu);
    switch (t) {
        case GgmlType::IQ3_S:   return (mask & (1u << 0)) ? (use_bm64 ? &pipes_.coop_gemm_iq3_s_bm64   : &pipes_.coop_gemm_iq3_s)   : nullptr;
        case GgmlType::IQ3_XXS: return (mask & (1u << 1)) ? (use_bm64 ? &pipes_.coop_gemm_iq3_xxs_bm64 : &pipes_.coop_gemm_iq3_xxs) : nullptr;
        case GgmlType::IQ2_XXS: return (mask & (1u << 2)) ? (use_bm64 ? &pipes_.coop_gemm_iq2_xxs_bm64 : &pipes_.coop_gemm_iq2_xxs) : nullptr;
        case GgmlType::IQ2_XS:  return (mask & (1u << 3)) ? (use_bm64 ? &pipes_.coop_gemm_iq2_xs_bm64  : &pipes_.coop_gemm_iq2_xs)  : nullptr;
        case GgmlType::IQ2_S:
            if (!(mask & (1u << 4))) return nullptr;
            if (use_bm64) return &pipes_.coop_gemm_iq2_s_nolut_bm64;
            return (lds_mask & (1u << 4)) ? &pipes_.coop_gemm_iq2_s : &pipes_.coop_gemm_iq2_s_nolut;
        case GgmlType::IQ1_M:
            if (!(mask & (1u << 5))) return nullptr;
            if (use_bm64) return &pipes_.coop_gemm_iq1_m_nolut_bm64;
            return (lds_mask & (1u << 5)) ? &pipes_.coop_gemm_iq1_m : &pipes_.coop_gemm_iq1_m_nolut;
        default: return nullptr;
    }
}

void VkQwen4Model::cmd_coop_proj(
    VkCommandBuffer cmd,
    const GpuTensor& w,
    VkDeviceAddress a_f16,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    VkDeviceAddress c_f32,
    bool emit_barrier,
    bool out_f16) const {
    static const bool allow_bm64 = (env_u32_hex_or_dec("QWEN4_COOP_BM64", 1u) != 0u);
    static const uint32_t coop_variant = env_u32_hex_or_dec("QWEN4_COOP_VARIANT", 6u); // 0=bm64, 2=bm128, 5=bm128_bn128, 6=auto(128x128 for N>=4096 else 128x64)
    const uint32_t wgs_bm64 = div_ceil(N, 64u) * div_ceil(M, 64u);
    const uint32_t wgs_bm128 = div_ceil(N, 64u) * div_ceil(M, 128u);
    const uint32_t wgs_128x128 = div_ceil(N, 128u) * div_ceil(M, 128u);
    static const uint32_t hc_down_bn128 = env_u32_hex_or_dec("QWEN4_HC_DOWN_BN128", 3u); // 0=bm128, 1=bm128_bn128, 2=bm64, 3=bm64_bn128
    const bool is_hc_down = (K >= 8192u) && (N <= 512u);
    const bool small_n_hc_down = (hc_down_bn128 == 1u) && is_hc_down;
    const bool use_64x128 = allow_bm64 && is_hc_down && (hc_down_bn128 == 3u) && (M > 32u) && (N >= 128u);
    bool use_128x128 = allow_bm64 && !use_64x128 && (coop_variant == 5u || (coop_variant == 6u && (N >= 4096u || small_n_hc_down))) && (M > 64u) && (N >= 128u) && (wgs_128x128 >= 32u);
    bool use_bm128 = allow_bm64 && !use_64x128 && !use_128x128 && (coop_variant >= 2u) && (M > 64u) && (wgs_bm128 >= 32u);
    bool use_bm64 = allow_bm64 && !use_64x128 && !use_128x128 && !use_bm128 && (M > 32u) && (wgs_bm64 >= 32u);
    if (is_hc_down && hc_down_bn128 == 2u && M > 32u && wgs_bm64 >= 32u) {
        use_128x128 = false; use_bm128 = false; use_bm64 = true;
    }
    auto dense_idx = [](GgmlType t) -> int {
        switch (t) {
            case GgmlType::F32:    return 0;
            case GgmlType::BF16:   return 1;
            case GgmlType::Q8_0:   return 2;
            case GgmlType::Q4_K:   return 3;
            case GgmlType::Q5_K:   return 4;
            case GgmlType::Q6_K:   return 5;
            case GgmlType::IQ4_XS: return 6;
            default:               return -1;
        }
    };
    const ComputePipeline* fused = nullptr;
    static const uint32_t mask = env_u32_hex_or_dec("QWEN4_FUSED_DENSE_COOP", 0x7Fu);
    const int di = dense_idx(w.type);
    if (use_64x128 && di >= 0 && (mask & (1u << di))) {
        fused = &pipes_.coop_gemm_dense_bm64_bn128[di];
    } else if (use_128x128 && di >= 0 && (mask & (1u << di))) {
        fused = &pipes_.coop_gemm_dense_bm128_bn128[di];
    } else if (use_bm128 && di >= 0 && (mask & (1u << di))) {
        fused = &pipes_.coop_gemm_dense_bm128[di];
    } else {
        fused = coop_gemm_dense_for(w.type, use_bm64);
    }
    if (fused != nullptr && fused->pipeline != VK_NULL_HANDLE) {
        CoopGemmDensePC fpc{};
        fpc.a_ptr = a_f16;
        fpc.b_ptr = w.addr;
        fpc.c_ptr = c_f32;
        fpc.M     = M;
        fpc.N     = N;
        fpc.K     = K;
        fpc.lda   = K;
        fpc.ldc   = N;
        fpc.flags = out_f16 ? 2u : 0u;
        const uint32_t tile_m = (use_bm128 || use_128x128) ? 128u : ((use_bm64 || use_64x128) ? 64u : 32u);
        const uint32_t tile_n = (use_128x128 || use_64x128) ? 128u : 64u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fused->pipeline);
        vkCmdPushConstants(cmd, fused->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
        vkCmdDispatch(cmd, div_ceil(N, tile_n), div_ceil(M, tile_m), 1);
        if (emit_barrier) {
            ctx_->cmd_barrier_compute_to_compute(cmd);
        }
        return;
    }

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
    VkDeviceAddress mixed_out_f16,
    int prof_slot_base,
    bool skip_norm) const {
    const uint32_t N = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const uint32_t LR = cfg_.hc_lr;
    const uint32_t D = cfg_.hc_dim;
    const bool do_prof = (prof_slot_base > 0 && cmd_state_ != nullptr);
    auto prof_mark = [&](uint32_t idx) {
        if (do_prof) {
            cmd_state_->tpool.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    static_cast<uint32_t>(prof_slot_base) + idx);
        }
    };
    if (!skip_norm) prof_mark(0u);

    static const uint32_t mask = env_u32_hex_or_dec("QWEN4_HC_FUSED_PF", 7u);
    const uint32_t down_n = has_inject ? (LR + HC) : LR;
    const bool use_fused = ((N & 3u) == 0u) && (pipes_.hc_prefill_ops.pipeline != VK_NULL_HANDLE);
    if (skip_norm) {
        // Fused write+RMSNorm already produced pf_xn_addr_ / pf_xn_f16_addr_.
    } else if (use_fused && (mask & 1u) != 0u) {
        HcPrefillOpsPC hp0{};
        hp0.a_ptr    = r_addr;
        hp0.b_ptr    = w_norm.addr;
        hp0.out0_ptr = pf_xn_addr_;
        hp0.out1_ptr = pf_xn_f16_addr_;
        hp0.N        = N;
        hp0.HC       = HC;
        hp0.mode     = 0u;
        hp0.eps      = cfg_.rms_eps;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_prefill_ops.pipeline);
        vkCmdPushConstants(cmd, pipes_.hc_prefill_ops.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hp0), &hp0);
        vkCmdDispatch(cmd, HC, B, 1);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    } else {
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
    }
    if (!skip_norm) prof_mark(1u);

    cmd_coop_proj(cmd, w_down, pf_xn_f16_addr_, B, D, down_n, pf_hc_down_addr_);
    prof_mark(2u);

    if (use_fused && (mask & 2u) != 0u) {
        HcPrefillOpsPC hp1{};
        hp1.a_ptr    = pf_hc_down_addr_;
        hp1.out0_ptr = pf_hc_lo_f16_addr_;
        hp1.N        = LR;
        hp1.HC       = HC;
        hp1.mode     = 1u;
        hp1.stride_a = down_n;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_prefill_ops.pipeline);
        vkCmdPushConstants(cmd, pipes_.hc_prefill_ops.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hp1), &hp1);
        vkCmdDispatch(cmd, div_ceil(LR, 128u), B, 1);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    } else {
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
    }
    prof_mark(3u);

    static const bool hc_gate_f16_env = (env_u32_hex_or_dec("QWEN4_HC_GATE_F16", 1u) != 0u);
    const bool hc_gate_f16 = hc_gate_f16_env && use_fused && ((mask & 4u) != 0u) && (B >= 16u);
    cmd_coop_proj(cmd, w_up, pf_hc_lo_f16_addr_, B, LR, D, pf_hc_gate_raw_addr_, true, hc_gate_f16);
    prof_mark(4u);

    if (use_fused && (mask & 4u) != 0u) {
        HcPrefillOpsPC hp2{};
        hp2.a_ptr    = pf_xn_addr_;
        hp2.b_ptr    = pf_hc_gate_raw_addr_;
        hp2.out0_ptr = mixed_out_f32;
        hp2.out1_ptr = mixed_out_f16;
        hp2.N        = N;
        hp2.HC       = HC;
        hp2.mode     = 2u;
        hp2.pad      = hc_gate_f16 ? 1u : 0u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_prefill_ops.pipeline);
        vkCmdPushConstants(cmd, pipes_.hc_prefill_ops.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hp2), &hp2);
        vkCmdDispatch(cmd, div_ceil(N, 512u), B, 1);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    } else {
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
    prof_mark(5u);
}

void VkQwen4Model::cmd_hc_write_read_norm_batch(
    VkCommandBuffer cmd,
    uint32_t B,
    VkDeviceAddress r_addr,
    VkDeviceAddress block_out_addr,
    VkDeviceAddress inject_addr,
    VkDeviceAddress w_norm_addr,
    VkDeviceAddress xn_out_f32,
    VkDeviceAddress xn_out_f16,
    uint32_t inject_stride,
    int prof_slot_base) const {
    const uint32_t N = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const bool do_prof = (prof_slot_base > 0 && cmd_state_ != nullptr);
    auto prof_mark = [&](uint32_t idx) {
        if (do_prof) {
            cmd_state_->tpool.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    static_cast<uint32_t>(prof_slot_base) + idx);
        }
    };
    prof_mark(0u);
    HcPrefillOpsPC hp{};
    hp.a_ptr     = r_addr;
    hp.b_ptr     = block_out_addr;
    hp.out0_ptr  = xn_out_f32;
    hp.out1_ptr  = xn_out_f16;
    hp.N         = N;
    hp.HC        = HC;
    hp.mode      = 3u;
    hp.stride_a  = inject_stride;
    hp.eps       = cfg_.rms_eps;
    hp.c_ptr     = inject_addr;
    hp.d_ptr     = w_norm_addr;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_prefill_ops.pipeline);
    vkCmdPushConstants(cmd, pipes_.hc_prefill_ops.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hp), &hp);
    vkCmdDispatch(cmd, HC, B, 1);
    ctx_->cmd_barrier_compute_to_compute(cmd);
    prof_mark(1u);
}

void VkQwen4Model::cmd_hc_read_batch_gemv(
    VkCommandBuffer cmd,
    uint32_t B,
    VkDeviceAddress r_addr,
    const GpuTensor& w_norm,
    const GpuTensor& w_down,
    const GpuTensor& w_up,
    bool has_inject,
    VkDeviceAddress mixed_out_f32,
    bool skip_rms_norm) const {
    const uint32_t N = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const uint32_t LR = cfg_.hc_lr;
    const uint32_t D = cfg_.hc_dim;

    if (!skip_rms_norm) {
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
    }

    const uint32_t down_n = has_inject ? (LR + HC) : LR;
    if (w_down.type == GgmlType::Q8_0 && (D & 31u) == 0u && B <= 4u) {
        const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
        HcDownSiluPC pc{};
        pc.a_ptr = w_down.addr;
        pc.x_ptr = pf_xn_addr_;
        pc.lo_ptr = pf_hc_lo_addr_;
        pc.raw_ptr = has_inject ? pf_hc_down_addr_ : 0ull;
        pc.K = D;
        pc.N = down_n;
        pc.LR = LR;
        pc.HC = HC;
        pc.batch_m = B;
        pc.in_stride = D;
        pc.lo_stride = LR;
        pc.raw_stride = down_n;
        const ComputePipeline& pipe =
            (B <= 1u) ? pipes_.hc_down_silu :
            (B == 2u) ? pipes_.hc_down_silu_m2 :
            (B == 3u) ? pipes_.hc_down_silu_m3 :
            (B == 4u) ? pipes_.hc_down_silu_m4 :
                        pipes_.hc_down_silu_multi;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (B <= 1u) ? div_ceil(down_n, 2u) : down_n, 1, 1);
        if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd), DenseProfKind::HC_Down);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    } else {
        cmd_gemv_multi(cmd, w_down, D, down_n, pf_xn_addr_, pf_hc_down_addr_, B, D, down_n);
        ctx_->cmd_barrier_compute_to_compute(cmd);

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
    }

    if (w_up.type == GgmlType::Q8_0 && (LR & 31u) == 0u && B <= 4u) {
        const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
        HcUpMixPC pc{};
        pc.a_ptr = w_up.addr;
        pc.hc_lo_ptr = pf_hc_lo_addr_;
        pc.xn_ptr = pf_xn_addr_;
        pc.out_ptr = mixed_out_f32;
        pc.K = LR;
        pc.N_embd = N;
        pc.HC = HC;
        pc.batch_m = B;
        pc.lo_stride = LR;
        pc.xn_stride = D;
        pc.out_stride = N;
        const ComputePipeline& pipe =
            (B <= 1u) ? pipes_.hc_up_mix :
            (B == 2u) ? pipes_.hc_up_mix_m2 :
            (B == 3u) ? pipes_.hc_up_mix_m3 :
            (B == 4u) ? pipes_.hc_up_mix_m4 :
                        pipes_.hc_up_mix_multi;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (B <= 1u) ? div_ceil(N, 16u) : div_ceil(N, 4u), 1, 1);
        if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd), DenseProfKind::HC_Up);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    } else {
        cmd_gemv_multi(cmd, w_up, LR, D, pf_hc_lo_addr_, pf_hc_gate_raw_addr_, B, LR, D);
        ctx_->cmd_barrier_compute_to_compute(cmd);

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
    vkCmdDispatch(cmd, ((cfg_.n_embd & 3u) == 0u) ? div_ceil(cfg_.n_embd, 512u) : div_ceil(cfg_.n_embd, 128u), B, 1);
}

void VkQwen4Model::cmd_hc_write_rms_norm_batch(
    VkCommandBuffer cmd,
    uint32_t B,
    VkDeviceAddress r_addr,
    VkDeviceAddress block_out,
    VkDeviceAddress inject_addr,
    VkDeviceAddress w_norm_addr,
    VkDeviceAddress y_addr,
    uint32_t inject_stride) const {
    const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
    HcWriteRmsNormPC pc{};
    pc.r_ptr          = r_addr;
    pc.block_out_ptr  = block_out;
    pc.inject_ptr     = inject_addr;
    pc.w_ptr          = w_norm_addr;
    pc.y_ptr          = y_addr;
    pc.cols           = cfg_.n_embd;
    pc.groups         = cfg_.hc;
    pc.eps            = cfg_.rms_eps;
    pc.inject_stride  = inject_stride;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.hc_write_rms_norm.pipeline);
    vkCmdPushConstants(cmd, pipes_.hc_write_rms_norm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, cfg_.hc, B, 1u);
    if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd), DenseProfKind::HC_WriteRN);
}

void VkQwen4Model::cmd_split_moe_merge_batch(
    VkCommandBuffer cmd,
    uint32_t B,
    bool has_gpu,
    bool has_cpu) const {
    const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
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
    if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd), DenseProfKind::RouterSiLU);
}

void VkQwen4Model::forward_prefill(
    const std::vector<int32_t>& token_ids,
    bool compute_last_logits,
    std::vector<float>* logits_out,
    VkPrefillTimings* timings_out,
    bool trace,
    std::vector<std::vector<float>>* row_logits,
    bool tentative_rows) {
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

    double pf_gap_ensure_ms = 0.0;
    const auto t_ensure0 = clk::now();
    ensure_prefill_buffers();
    ensure_kv_capacity(pos_ + total_toks);
    const bool pf_is_int4 = (kv_mode_ != KvCacheMode::Int8G8);
    const bool pf_tentative_rows = tentative_rows || (row_logits != nullptr);
    if (pf_is_int4) {
        if (pos_ >= committed_q_len_ + kInt4ChunkTokens) {
            flush_committed_int4_chunks_sync(true, false);
        }
        if (pf_tentative_rows) {
            assert_int4_tail_bound(pos_, committed_q_len_, total_toks, "forward_prefill_rows");
        }
    }
    if (expert_cache_) {
        expert_cache_->flush_pending_promotions();
    }
    pf_gap_ensure_ms += std::chrono::duration<double, std::milli>(clk::now() - t_ensure0).count();

    const uint32_t N  = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const uint32_t LR = cfg_.hc_lr;
    const uint32_t D  = cfg_.hc_dim;
    const uint32_t FFN = cfg_.n_ff;

    constexpr uint64_t kKiB = 1024ull;
    constexpr uint64_t kMiB = 1024ull * 1024ull;

    // Work pool overlay offsets (scaled by kPfChunkScale = kPrefillChunk / 256)
    const VkDeviceAddress ple_key_raw = pf_work_pool_addr_ + 0ull;
    const VkDeviceAddress ple_gated   = pf_work_pool_addr_ + kPfChunkScale * 8ull * kMiB;
    const VkDeviceAddress ple_normed  = pf_work_pool_addr_ + kPfChunkScale * 16ull * kMiB;

    const VkDeviceAddress gdn_qkv_z = pf_work_pool_addr_ + 0ull;
    const VkDeviceAddress gdn_h     = pf_work_pool_addr_ + kPfChunkScale * 12ull * kMiB;
    const VkDeviceAddress gdn_y_raw = pf_work_pool_addr_ + kPfChunkScale * 20ull * kMiB;
    const VkDeviceAddress gdn_y_out = pf_work_pool_addr_ + kPfChunkScale * 24ull * kMiB;
    const VkDeviceAddress gdn_y_f16 = pf_work_pool_addr_ + kPfChunkScale * 28ull * kMiB;
    const VkDeviceAddress gdn_ba    = pf_work_pool_addr_ + kPfChunkScale * 30ull * kMiB;

    const VkDeviceAddress qsa_q_full     = pf_work_pool_addr_ + 0ull;
    const VkDeviceAddress qsa_k_cur      = pf_work_pool_addr_ + kPfChunkScale * 8ull * kMiB;
    const VkDeviceAddress qsa_v_cur      = pf_work_pool_addr_ + kPfChunkScale * (8ull * kMiB + 512ull * kKiB);
    const VkDeviceAddress qsa_q_cur      = pf_work_pool_addr_ + kPfChunkScale * 9ull * kMiB;
    const VkDeviceAddress qsa_attn_out   = pf_work_pool_addr_ + kPfChunkScale * 13ull * kMiB;
    const VkDeviceAddress qsa_attn_f16   = pf_work_pool_addr_ + kPfChunkScale * 17ull * kMiB;
    const VkDeviceAddress qsa_idx_q_raw  = pf_work_pool_addr_ + kPfChunkScale * 19ull * kMiB;
    const VkDeviceAddress qsa_idx_k_raw  = pf_work_pool_addr_ + kPfChunkScale * (19ull * kMiB + 512ull * kKiB);
    const VkDeviceAddress qsa_idx_q_cur  = pf_work_pool_addr_ + kPfChunkScale * (19ull * kMiB + 640ull * kKiB);
    const VkDeviceAddress qsa_idx_sel    = pf_work_pool_addr_ + kPfChunkScale * (20ull * kMiB + 128ull * kKiB);
    const VkDeviceAddress qsa_idx_scores = pf_work_pool_addr_ + kPfChunkScale * (20ull * kMiB + 640ull * kKiB);

    const VkDeviceAddress pf_sh_gate       = pf_work_pool_addr_ + kPfShGateOff;
    const VkDeviceAddress pf_sh_up         = pf_work_pool_addr_ + kPfShUpOff;
    const VkDeviceAddress pf_sh_gate_f16   = pf_work_pool_addr_ + kPfShGateF16Off;
    const VkDeviceAddress pf_sh_out        = pf_work_pool_addr_ + kPfShOutOff;
    const VkDeviceAddress pf_sh_scalar     = pf_work_pool_addr_ + kPfShScalarOff;
    const VkDeviceAddress pf_router_logits = pf_work_pool_addr_ + kPfRouterOff;
    const VkDeviceAddress pf_gpu_moe_sum   = pf_work_pool_addr_ + kPfGpuMoeSumOff;
    const VkDeviceAddress pf_moe_down      = pf_work_pool_addr_ + kPfMoeDownOff;

    // MoE GEMM scratch aliases (reusing dead HC buffers during MoE execution)
    const VkDeviceAddress pf_moe_x_f16     = pf_xn_addr_;
    const VkDeviceAddress pf_moe_inter_f16 = pf_xn_f16_addr_;
    const VkDeviceAddress pf_moe_gate      = pf_hc_gate_raw_addr_;
    const VkDeviceAddress pf_moe_up        = pf_hc_gate_raw_addr_ + kPfChunkScale * 4ull * kMiB;

    const VkDeviceAddress pf_inject_addr = pf_hc_down_addr_ + static_cast<uint64_t>(LR) * sizeof(float);
    const uint64_t scatter_stride = align_up_256_u64(static_cast<uint64_t>(kPrefillChunk) * sizeof(TokScatterEntry));

    VkCommandBuffer cmd_a = cmd_state_->cmd_a;
    VkCommandBuffer cmd_b = cmd_state_->cmd_b;
    TimestampQueryPool& tpool = cmd_state_->tpool;

    static std::vector<float> h_pf_cpu_out;
    h_pf_cpu_out.resize(static_cast<size_t>(kPrefillChunk) * N);
    static const uint32_t pf_host_threads =
        std::max(1u, std::min(12u, env_u32_hex_or_dec("QWEN4_PF_HOST_THREADS", 8u)));
    AsyncCpuRunner cpu_runner;

    double host_embed_ms = 0.0;
    double gpu_dense_ms  = 0.0;
    double gpu_moe_ms    = 0.0;
    double cpu_moe_ms    = 0.0;
    double moe_wall_ms   = 0.0;
    double pf_gap_post_a_ms = 0.0;
    double pf_gap_d2h_setup_ms = 0.0;
    double pf_hc_ms[10] = {};
    uint32_t n_chunks        = 0;
    uint32_t total_hits      = 0;
    uint32_t total_misses    = 0;
    uint32_t total_stream    = 0;
    uint32_t total_cpu_miss  = 0;
    uint32_t total_promos    = 0;

    const bool do_moe_lstats = (env_u32_hex_or_dec("QWEN4_MOE_LAYER_STATS", 0u) != 0u);
    struct MoeLayerStat {
        uint32_t layer = 0;
        uint32_t chunk = 0;
        double wall_ms = 0.0;
        double hit_ms = 0.0;
        double stream_ms = 0.0;
        double cpu_ms = 0.0;
        double cpu_wait_ms = 0.0;
        double stream_gib = 0.0;
        uint32_t stream_exp = 0;
    };
    std::vector<MoeLayerStat> moe_lstats;
    if (do_moe_lstats) moe_lstats.reserve(128);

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

    double pf_sec_ms[10] = {};
    double pf_sub_ms[8] = {}; // 0=gdn_m0, 1=gdn_m1, 2=gdn_m3+f16, 3=qsa_m0+idx34, 4=qsa_idx1, 5=qsa_idx2, 6=qsa_fa, 7=qsa_f16
    double pf_aud_ms[10] = {}; // 0=moe_merge, 1=hc_w_prev, 2=ple_l1, 3=hc_w_mid, 4=hc_r_mid, 5=r_gemm, 6=sh_gu_sc, 7=topk, 8=silu_f16, 9=sh_dn
    uint64_t pf_hit_p_hist[5] = {}; // <=32, 33..64, 65..128, 129..256, >256
    uint64_t pf_str_p_hist[5] = {};
    double pf_hit_gpu_ms = 0.0, pf_stream_gpu_ms = 0.0;
    double pf_stream_prep_ms = 0.0, pf_busy_ref_ms = 0.0, pf_plan_ms = 0.0, pf_fill_ms = 0.0;
    double pf_final_gpu_wait_ms = 0.0, pf_cpu_wait_ms = 0.0;
    double pf_promo_ms = 0.0;
    std::vector<TokScatterEntry> h_scatter(kPrefillChunk);
    VkCommandBuffer cmd_ring[4] = {
        ctx_->allocate_cmd_buffer(),
        ctx_->allocate_cmd_buffer(),
        ctx_->allocate_cmd_buffer(),
        ctx_->allocate_cmd_buffer(),
    };
    VkCommandBuffer cmd_d2h = ctx_->allocate_transfer_cmd_buffer();
    struct CmdRingGuard {
        VkContext* ctx;
        VkCommandBuffer* cmds;
        VkCommandBuffer d2h;
        ~CmdRingGuard() {
            for (int i = 0; i < 4; ++i) {
                if (cmds[i] != VK_NULL_HANDLE) ctx->free_cmd_buffer(cmds[i]);
            }
            if (d2h != VK_NULL_HANDLE) ctx->free_transfer_cmd_buffer(d2h);
        }
    } cmd_ring_guard{ctx_, cmd_ring, cmd_d2h};
    uint64_t pf_hit_exp_cnt = 0, pf_hit_bytes = 0, pf_stream_bytes = 0, pf_cpu_exp_bytes = 0;
    uint64_t pf_d2h_toks = 0, pf_d2h_regions = 0;
    double pf_d2h_wait_ms = 0.0;
    static const bool pf_prof = (env_u32_hex_or_dec("QWEN4_PREFILL_PROFILE", 0u) != 0u);
    static const uint32_t pf_chunk_sz = std::max(1u, std::min(kPrefillChunk, env_u32_hex_or_dec("QWEN4_PF_CHUNK", kPrefillChunk)));
    static const uint32_t pf_stream_min_env = env_u32_hex_or_dec("QWEN4_PF_STREAM_MIN_TOK", 0u);
    const uint32_t pf_stream_min_tok = (pf_stream_min_env != 0u)
        ? pf_stream_min_env
        : ((pf_chunk_sz >= 2048u) ? ((total_toks >= 1024u) ? 5u : 4u) : 3u);
    static const uint32_t pf_host_bda_mode = env_u32_hex_or_dec("QWEN4_PF_HOST_BDA", 0u);
    static const bool pf_overlap_sh = (env_u32_hex_or_dec("QWEN4_PF_OVERLAP_SH", 1u) != 0u);
    static const bool pf_async_mixed = (env_u32_hex_or_dec("QWEN4_PF_ASYNC_MIXED", 1u) != 0u);
    const bool do_pf_prof = pf_prof && (total_toks >= 512u);
    if (do_pf_prof && expert_cache_) expert_cache_->reset_stream_prep_prof();

    for (uint32_t chunk_start = 0; chunk_start < total_toks; chunk_start += pf_chunk_sz) {
        const uint32_t B = std::min(pf_chunk_sz, total_toks - chunk_start);
        const uint32_t pos0 = pos_;
        const bool is_last_chunk = (chunk_start + B == total_toks);
        ++n_chunks;

        // 1. Host embed + PLE lookup directly into ReBAR staging (parallel dequant, no host mirror)
        {
            const auto th0 = clk::now();
            float* init_r_dst = static_cast<float*>(rb_pf_init_R_.mapped);
            float* ple_dst_base = static_cast<float*>(rb_pf_ple_emb_.mapped);
            static std::vector<int32_t> h_tok_ids;
            static std::vector<uint32_t> h_ple_rows;
            h_tok_ids.resize(B);
            h_ple_rows.resize(static_cast<size_t>(B) * 32u);
            for (uint32_t t = 0; t < B; ++t) {
                const int32_t tok_id = token_ids[chunk_start + t];
                h_tok_ids[t] = tok_id;
                uint32_t* row = h_ple_rows.data() + static_cast<size_t>(t) * 32u;
                std::fill(row, row + 32u, 0u);
                compute_ngram_rows_vk(tok_id, prev_tokens_, cfg_, row);
                prev_tokens_[0] = prev_tokens_[1];
                prev_tokens_[1] = tok_id;
            }
            auto embed_one = [&](uint32_t t, float* tmp_emb) {
                const int32_t tok_id = h_tok_ids[t];
                dequantize_row(token_embd_->type,
                               token_embd_->row_ptr(static_cast<uint64_t>(tok_id)),
                               tmp_emb, N);
                float* r_dst = init_r_dst + static_cast<size_t>(t) * N;
                std::memcpy(r_dst, tmp_emb, N * sizeof(float));
                const uint32_t* rows = h_ple_rows.data() + static_cast<size_t>(t) * 32u;
                float* p_dst = ple_dst_base + static_cast<size_t>(t) * N;
                for (uint32_t h = 0; h < cfg_.ple_n_heads; ++h) {
                    dequantize_row(
                        ple_table_->type,
                        ple_table_->row_ptr(rows[h]),
                        p_dst + static_cast<size_t>(h) * cfg_.ple_head_dim,
                        cfg_.ple_head_dim);
                }
            };
            if (pf_host_threads > 1u && B >= 16u) {
                const uint32_t nt = std::min<uint32_t>(pf_host_threads, B);
                std::atomic<uint32_t> next_tok{0};
                std::vector<std::thread> workers;
                workers.reserve(nt - 1u);
                for (uint32_t w = 0; w < nt; ++w) {
                    auto fn = [&]() {
                        std::vector<float> tmp_emb(N);
                        for (;;) {
                            const uint32_t t = next_tok.fetch_add(1u, std::memory_order_relaxed);
                            if (t >= B) break;
                            embed_one(t, tmp_emb.data());
                        }
                    };
                    if (w + 1u < nt) workers.emplace_back(fn);
                    else fn();
                }
                for (auto& th : workers) th.join();
            } else {
                for (uint32_t t = 0; t < B; ++t) embed_one(t, h_emb_.data());
            }
            const auto th1 = clk::now();
            host_embed_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
        }

        bool prev_has_gpu = false;
        bool prev_has_cpu = false;
        std::vector<TokWeight> exp_toks[256];
        static const bool use_fused_wn =
            (env_u32_hex_or_dec("QWEN4_HC_FUSE_WN", 1u) != 0u) &&
            ((cfg_.n_embd & 3u) == 0u) &&
            (pipes_.hc_prefill_ops.pipeline != VK_NULL_HANDLE);

        for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
            const VkLayerWeights& lw = layers_[l];
            const VkLayerState& st   = states_[l];

            // Record cmd_a (optional prev-layer MoE merge/hc_write + current layer dense trunk + shared + router)
            vk_check(vkResetCommandBuffer(cmd_a, 0), "vkResetCommandBuffer(pf_cmd_a)");
            VkCommandBufferBeginInfo cbbi{};
            cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cmd_a, &cbbi), "vkBeginCommandBuffer(pf_cmd_a)");

            const bool emit_ts = (profile_timestamps_ || trace || do_pf_prof);
            if (emit_ts) {
                tpool.reset(cmd_a, 0, 128);
                tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0u);
            }

            bool attn_norm_done = false;
            if (l == 0) {
                EmbBcastPC epc{};
                epc.src_ptr = rb_pf_init_R_.addr;
                epc.dst_ptr = pf_R_addr_;
                epc.N = N;
                epc.HC = HC;
                epc.B = B;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.emb_bcast.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.emb_bcast.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(epc), &epc);
                vkCmdDispatch(cmd_a, div_ceil(N >> 2u, 128u), B, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
                if (do_pf_prof) {
                    tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 20u);
                    tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 21u);
                }
            } else {
                cmd_split_moe_merge_batch(cmd_a, B, prev_has_gpu, prev_has_cpu);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 20u);

                if (use_fused_wn && !lw.has_ple) {
                    cmd_hc_write_read_norm_batch(
                        cmd_a, B, pf_R_addr_, pf_block_out_addr_, pf_inject_addr,
                        lw.hc_attn_norm.addr, pf_xn_addr_, pf_xn_f16_addr_, LR + HC,
                        do_pf_prof ? 30 : 0);
                    attn_norm_done = true;
                } else {
                    cmd_hc_write_batch(cmd_a, B, pf_R_addr_, pf_block_out_addr_, pf_inject_addr, LR + HC);
                    ctx_->cmd_barrier_compute_to_compute(cmd_a);
                }
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 21u);
            }

            if (lw.has_ple) {
                cmd_f32_to_f16(cmd_a, rb_pf_ple_emb_.addr, pf_mixed_f16_addr_, B * N);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                cmd_coop_proj(cmd_a, lw.ple_key,   pf_mixed_f16_addr_, B, N, D, ple_key_raw, false);
                cmd_coop_proj(cmd_a, lw.ple_value, pf_mixed_f16_addr_, B, N, N, pf_mixed_addr_, true);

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

            if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 10u);
            cmd_hc_read_batch(cmd_a, B, pf_R_addr_, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                              true, 0ull, pf_mixed_f16_addr_, do_pf_prof ? 30 : 0, attn_norm_done);
            if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 11u);

            if (lw.is_recurrent) {
                cmd_coop_proj(cmd_a, lw.attn_qkv_gate, pf_mixed_f16_addr_, B, N,
                              cfg_.ssm_conv_channels + cfg_.ssm_inner, gdn_qkv_z, false);
                cmd_coop_proj(cmd_a, lw.ssm_beta_alpha, pf_mixed_f16_addr_, B, N,
                              2u * cfg_.ssm_v_heads, gdn_ba, true);
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 12u);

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
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 16u);

                gp.mode = 2u;
                vkCmdPushConstants(cmd_a, pipes_.gdn_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
                vkCmdDispatch(cmd_a, cfg_.ssm_conv_channels / 128u, 1, 1);

                static const uint32_t gdn_zbar = env_u32_hex_or_dec("QWEN4_GDN_ZBAR", 2u); // 0=orig, !=0=c4 zero-barrier
                if (gdn_zbar != 0u && B >= 4u) {
                    gp.mode = 1u;
                    vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.gdn_prefill_zbar_c4.pipeline);
                    vkCmdPushConstants(cmd_a, pipes_.gdn_prefill_zbar_c4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
                    vkCmdDispatch(cmd_a, cfg_.ssm_v_heads, 8u, 1);
                    ctx_->cmd_barrier_compute_to_compute(cmd_a);
                    vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.gdn_prefill.pipeline);
                } else {
                    gp.mode = 1u;
                    vkCmdPushConstants(cmd_a, pipes_.gdn_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
                    vkCmdDispatch(cmd_a, cfg_.ssm_v_heads, 4, 1);
                    ctx_->cmd_barrier_compute_to_compute(cmd_a);
                }
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 17u);

                gp.mode = 4u;
                gp.y_out_ptr = gdn_y_f16;
                vkCmdPushConstants(cmd_a, pipes_.gdn_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
                vkCmdDispatch(cmd_a, cfg_.ssm_v_heads, B, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 13u);

                cmd_coop_proj(cmd_a, lw.ssm_out, gdn_y_f16, B, cfg_.ssm_inner, N, pf_block_out_addr_);
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 14u);
            } else {
                cmd_coop_proj(cmd_a, lw.attn_q,         pf_mixed_f16_addr_, B, N, cfg_.n_head * 2u * cfg_.head_dim,   qsa_q_full,    false);
                cmd_coop_proj(cmd_a, lw.attn_k,         pf_mixed_f16_addr_, B, N, cfg_.n_head_kv * cfg_.head_dim,     qsa_k_cur,     false);
                cmd_coop_proj(cmd_a, lw.attn_v,         pf_mixed_f16_addr_, B, N, cfg_.n_head_kv * cfg_.v_head_dim,   qsa_v_cur,     false);
                cmd_coop_proj(cmd_a, lw.indexer_q_proj, pf_mixed_f16_addr_, B, N, cfg_.idx_n_head * cfg_.idx_dim,     qsa_idx_q_raw, false);
                cmd_coop_proj(cmd_a, lw.indexer_k_proj, pf_mixed_f16_addr_, B, N, cfg_.idx_dim,                       qsa_idx_k_raw, true);
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 12u);

                const uint32_t prev_committed = committed_q_len_;
                const uint32_t new_committed = pf_tentative_rows
                    ? prev_committed
                    : ((pos0 + B) & ~(kInt4ChunkTokens - 1u));
                const uint32_t n_new_chunks = (pf_is_int4 && new_committed > prev_committed)
                    ? ((new_committed - prev_committed) / kInt4ChunkTokens) : 0u;
                const uint32_t new_rem = (pos0 + B) - new_committed;
                const uint32_t v_csz = (kv_mode_ == KvCacheMode::Int4Kc64Vc32) ? 32u : 64u;
                QsaPrefillInt4PC qp4{};
                if (!pf_is_int4) {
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
                } else {
                    if (n_new_chunks == 0u) {
                        assert_int4_tail_bound(pos0, prev_committed, B, "forward_prefill_inline_tail");
                    }
                    qp4.q_full_ptr        = qsa_q_full;
                    qp4.k_cur_ptr         = qsa_k_cur;
                    qp4.v_cur_ptr         = qsa_v_cur;
                    qp4.q_norm_ptr        = lw.attn_q_norm.addr;
                    qp4.k_norm_ptr        = lw.attn_k_norm.addr;
                    qp4.q_cur_ptr         = qsa_q_cur;
                    qp4.page_table_ptr    = st.rb_kv_page_table.addr;
                    qp4.k_tail_ptr        = st.k_tail.addr;
                    qp4.v_tail_ptr        = st.v_tail.addr;
                    qp4.rope_inv_freq_ptr = d_rope_inv_freq_.addr;
                    qp4.sel_blocks_ptr    = qsa_idx_sel;
                    qp4.attn_out_ptr      = qsa_attn_out;
                    qp4.pos               = pos0;
                    qp4.n_tok             = B;
                    qp4.committed_q_len   = new_committed;
                    qp4.mode              = 0u;
                    qp4.use_sparse        = 0u;
                    qp4.v_chunk_size      = v_csz;
                    qp4.write_tail_start  = (n_new_chunks == 0u) ? pos0 : 0xFFFFFFFFu;
                    qp4.eps               = cfg_.rms_eps;
                    vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_prefill_int4.pipeline);
                    vkCmdPushConstants(cmd_a, pipes_.qsa_prefill_int4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp4), &qp4);
                    vkCmdDispatch(cmd_a, cfg_.n_head + cfg_.n_head_kv, B, 1);
                    if (n_new_chunks > 0u) {
                        ctx_->cmd_barrier_compute_to_compute(cmd_a);
                        cmd_encode_int4_chunks(cmd_a, st, prev_committed / kInt4ChunkTokens, n_new_chunks,
                                               pos0, B, qsa_k_cur, qsa_v_cur);
                        if (new_rem > 0u) {
                            qp4.mode = 3u;
                            qp4.write_tail_start = new_committed;
                            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_prefill_int4.pipeline);
                            vkCmdPushConstants(cmd_a, pipes_.qsa_prefill_int4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp4), &qp4);
                            vkCmdDispatch(cmd_a, cfg_.n_head_kv, new_rem, 1);
                        }
                    }
                }

                const uint32_t idx_max_blocks = std::min<uint32_t>(
                    kKvMaxPages * (kKvPageTokens / cfg_.idx_block),
                    div_ceil(max_seq_len_, cfg_.idx_block));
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
                ip.max_blocks        = idx_max_blocks;
                ip.mode              = 3u;
                ip.eps               = cfg_.rms_eps;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_index.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                vkCmdDispatch(cmd_a, cfg_.idx_n_head, B, 1);

                ip.mode = 4u;
                vkCmdPushConstants(cmd_a, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                vkCmdDispatch(cmd_a, 1, 1, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 16u);

                const uint32_t max_n_bid = (pos0 + B) >> 2u;
                const bool use_sparse = (max_n_bid > kMaxSparseBlocks);
                if (use_sparse) {
                    // Keep qsa_idx_scores strictly inside its existing 64 MiB (kPfChunkScale * 8 MiB) slice
                    // in pf_work_pool_: sub-batch rows when max_blocks > 8192 (0 extra VRAM up to 128K).
                    constexpr uint64_t kQsaIdxScoresBytes = kPfChunkScale * 8ull * kMiB;
                    const uint32_t score_rows = std::max<uint32_t>(
                        1u,
                        static_cast<uint32_t>(kQsaIdxScoresBytes / (static_cast<uint64_t>(idx_max_blocks) * sizeof(float))));
                    for (uint32_t t0 = 0u; t0 < B; t0 += score_rows) {
                        const uint32_t sub_n = std::min<uint32_t>(score_rows, B - t0);
                        const uint32_t sub_max_n_bid = std::min<uint32_t>((pos0 + t0 + sub_n) >> 2u, idx_max_blocks);
                        if (sub_max_n_bid <= kMaxSparseBlocks) continue;
                        ip.q_cur_ptr      = qsa_idx_q_cur + static_cast<uint64_t>(t0) * 2048ull;
                        ip.sel_blocks_ptr = qsa_idx_sel + static_cast<uint64_t>(t0) * 2048ull;
                        ip.pos            = pos0 + t0;
                        ip.n_tok          = sub_n;
                        ip.mode           = 1u;
                        vkCmdPushConstants(cmd_a, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                        vkCmdDispatch(cmd_a, div_ceil(sub_max_n_bid, 32u), sub_n, 1);
                        ctx_->cmd_barrier_compute_to_compute(cmd_a);

                        ip.mode = 2u;
                        vkCmdPushConstants(cmd_a, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                        vkCmdDispatch(cmd_a, sub_n, 1, 1);
                        ctx_->cmd_barrier_compute_to_compute(cmd_a);
                    }
                    ip.q_cur_ptr      = qsa_idx_q_cur;
                    ip.sel_blocks_ptr = qsa_idx_sel;
                    ip.pos            = pos0;
                    ip.n_tok          = B;
                    if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 17u);
                    if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 18u);
                } else if (do_pf_prof) {
                    tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 17u);
                    tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 18u);
                }

                static const bool qsa_gqa8 = (env_u32_hex_or_dec("QWEN4_QSA_GQA8", 1u) != 0u);
                static const bool qsa_fa = (env_u32_hex_or_dec("QWEN4_QSA_FA", 1u) != 0u);
                const bool use_fa = !pf_is_int4
                    ? (qsa_fa && (B >= 8u) && (pipes_.qsa_prefill_fa.pipeline != VK_NULL_HANDLE))
                    : (qsa_fa && !pf_tentative_rows && (B >= 8u) && (pipes_.qsa_prefill_fa_int4.pipeline != VK_NULL_HANDLE));
                VkDeviceAddress active_pt = st.rb_kv_page_table.addr;
                // Stage this QSA layer's host-RAM K/V pages into the dead 160 MiB [pf_xn_..pf_hc_gate_raw_]
                // VRAM scratch region via sequential DMA so qsa_prefill_fa reads at full VRAM bandwidth.
                const uint64_t pg_b = pf_is_int4
                    ? (static_cast<uint64_t>(kKvPageTokens / 4u) * cfg_.n_head_kv * (cfg_.head_dim + cfg_.v_head_dim) * sizeof(uint16_t) +
                       static_cast<uint64_t>(kKvPageTokens / 64u) * cfg_.n_head_kv * cfg_.head_dim * 4ull +
                       static_cast<uint64_t>(kKvPageTokens / v_csz) * cfg_.n_head_kv * cfg_.v_head_dim * 4ull)
                    : (static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv * (cfg_.head_dim + cfg_.v_head_dim) +
                       static_cast<uint64_t>(kKvPageTokens) * cfg_.n_head_kv * ((cfg_.head_dim + cfg_.v_head_dim) / kKvQ8Group) * sizeof(uint16_t));
                if (kv_offload_ && use_fa && (B >= 8u) && rb_pf_stage_pt_.buffer != VK_NULL_HANDLE &&
                    (pf_hc_down_addr_ - pf_xn_addr_) >= (static_cast<uint64_t>(kKvMaxPages) * pg_b)) {
                    uint32_t qsa_layer_ord = 0u;
                    for (uint32_t li = 0u; li < l; ++li) {
                        if (!layers_[li].is_recurrent) ++qsa_layer_ord;
                    }
                    const uint32_t active_pages = std::min<uint32_t>(
                        allocated_kv_pages_,
                        pf_is_int4
                            ? ((new_committed > 0u) ? div_ceil(new_committed, kKvPageTokens) : 0u)
                            : div_ceil(pos0 + B, kKvPageTokens));
                    if (active_pages > 0u) {
                        const uint64_t src_off = static_cast<uint64_t>(qsa_layer_ord) * pg_b;
                        const uint64_t dst_base = (pf_xn_addr_ - pf_slab_.addr) + pf_slab_.buffer_offset;
                        {
                            VkMemoryBarrier2 mb{};
                            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                            mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
                            mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                            mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
                            VkDependencyInfo dep{};
                            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                            dep.memoryBarrierCount = 1;
                            dep.pMemoryBarriers = &mb;
                            vkCmdPipelineBarrier2(cmd_a, &dep);
                        }
                        for (uint32_t pg = 0u; pg < active_pages; ++pg) {
                            VkBufferCopy cp{};
                            cp.srcOffset = kv_host_page_slabs_[pg].buffer_offset + src_off;
                            cp.dstOffset = dst_base + static_cast<uint64_t>(pg) * pg_b;
                            cp.size = pg_b;
                            vkCmdCopyBuffer(cmd_a, kv_host_page_slabs_[pg].buffer, pf_slab_.buffer, 1, &cp);
                        }
                        ctx_->cmd_barrier_transfer_to_compute(cmd_a);
                        active_pt = rb_pf_stage_pt_.addr;
                    }
                }
                if (!pf_is_int4) {
                    QsaPrefillPC qp{};
                    qp.q_full_ptr        = qsa_q_full;
                    qp.k_cur_ptr         = qsa_k_cur;
                    qp.v_cur_ptr         = qsa_v_cur;
                    qp.q_norm_ptr        = lw.attn_q_norm.addr;
                    qp.k_norm_ptr        = lw.attn_k_norm.addr;
                    qp.q_cur_ptr         = qsa_q_cur;
                    qp.page_table_ptr    = active_pt;
                    qp.rope_inv_freq_ptr = d_rope_inv_freq_.addr;
                    qp.sel_blocks_ptr    = qsa_idx_sel;
                    qp.attn_out_ptr      = qsa_attn_out;
                    qp.pos               = pos0;
                    qp.n_tok             = B;
                    qp.eps               = cfg_.rms_eps;
                    if (use_fa) {
                        qp.mode = 0u;
                        qp.use_sparse = use_sparse ? 1u : 0u;
                        vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_prefill_fa.pipeline);
                        vkCmdPushConstants(cmd_a, pipes_.qsa_prefill_fa.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp), &qp);
                        vkCmdDispatch(cmd_a, cfg_.n_head_kv, use_sparse ? B : div_ceil(B, 2u), 1);
                    } else {
                        const bool use_gqa8 = qsa_gqa8 && (B >= 8u);
                        qp.mode = use_gqa8 ? 2u : 1u;
                        qp.use_sparse = use_sparse ? 1u : 0u;
                        vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_prefill.pipeline);
                        vkCmdPushConstants(cmd_a, pipes_.qsa_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp), &qp);
                        vkCmdDispatch(cmd_a, use_gqa8 ? cfg_.n_head_kv : cfg_.n_head, B, 1);
                    }
                } else {
                    qp4.page_table_ptr  = active_pt;
                    qp4.committed_q_len = new_committed;
                    qp4.use_sparse      = use_sparse ? 1u : 0u;
                    if (use_fa) {
                        qp4.mode = 0u;
                        vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_prefill_fa_int4.pipeline);
                        vkCmdPushConstants(cmd_a, pipes_.qsa_prefill_fa_int4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp4), &qp4);
                        vkCmdDispatch(cmd_a, cfg_.n_head_kv, use_sparse ? B : div_ceil(B, 2u), 1);
                    } else {
                        qp4.mode = 1u;
                        vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_prefill_int4.pipeline);
                        vkCmdPushConstants(cmd_a, pipes_.qsa_prefill_int4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp4), &qp4);
                        vkCmdDispatch(cmd_a, cfg_.n_head, B, 1);
                    }
                }
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 19u);

                cmd_f32_to_f16(cmd_a, qsa_attn_out, qsa_attn_f16, B * cfg_.n_head * cfg_.v_head_dim);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 13u);

                cmd_coop_proj(cmd_a, lw.attn_output, qsa_attn_f16, B,
                              cfg_.n_head * cfg_.v_head_dim, N, pf_block_out_addr_);
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 14u);
            }

            bool ffn_norm_done = false;
            if (use_fused_wn) {
                cmd_hc_write_read_norm_batch(
                    cmd_a, B, pf_R_addr_, pf_block_out_addr_, pf_inject_addr,
                    lw.hc_ffn_norm.addr, pf_xn_addr_, pf_xn_f16_addr_, LR + HC,
                    do_pf_prof ? 40 : 0);
                ffn_norm_done = true;
            } else {
                cmd_hc_write_batch(cmd_a, B, pf_R_addr_, pf_block_out_addr_, pf_inject_addr, LR + HC);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
            }
            if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 22u);

            cmd_hc_read_batch(cmd_a, B, pf_R_addr_, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                              true, pf_mixed_addr_, pf_mixed_f16_addr_, do_pf_prof ? 40 : 0, ffn_norm_done);
            if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 15u);

            auto record_shared_expert = [&](VkCommandBuffer cmd, bool emit_aud) {
                cmd_coop_proj(cmd, lw.ffn_gate_shexp,     pf_mixed_f16_addr_, B, N, cfg_.n_ff_shexp, pf_sh_gate,   false);
                cmd_coop_proj(cmd, lw.ffn_up_shexp,       pf_mixed_f16_addr_, B, N, cfg_.n_ff_shexp, pf_sh_up,     false);
                cmd_coop_proj(cmd, lw.ffn_gate_inp_shexp, pf_mixed_f16_addr_, B, N, 1u,              pf_sh_scalar, true);
                if (emit_aud) tpool.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 24u);

                SiluMulPC sm0{};
                sm0.a_ptr   = pf_sh_gate;
                sm0.b_ptr   = pf_sh_up;
                sm0.out_ptr = pf_sh_gate;
                sm0.N       = cfg_.n_ff_shexp;
                sm0.mode    = 0u;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.silu_mul.pipeline);
                vkCmdPushConstants(cmd, pipes_.silu_mul.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sm0), &sm0);
                vkCmdDispatch(cmd, div_ceil(cfg_.n_ff_shexp, 128u), B, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd);

                cmd_f32_to_f16(cmd, pf_sh_gate, pf_sh_gate_f16, B * cfg_.n_ff_shexp);
                ctx_->cmd_barrier_compute_to_compute(cmd);
                if (emit_aud) tpool.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 26u);

                cmd_coop_proj(cmd, lw.ffn_down_shexp, pf_sh_gate_f16, B, cfg_.n_ff_shexp, N, pf_sh_out, false);
            };

            cmd_coop_proj(cmd_a, lw.ffn_gate_inp, pf_mixed_f16_addr_, B, N, cfg_.n_expert, pf_router_logits, true);
            if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 23u);
            if (!pf_overlap_sh) {
                cmd_coop_proj(cmd_a, lw.ffn_gate_shexp,     pf_mixed_f16_addr_, B, N, cfg_.n_ff_shexp, pf_sh_gate,   false);
                cmd_coop_proj(cmd_a, lw.ffn_up_shexp,       pf_mixed_f16_addr_, B, N, cfg_.n_ff_shexp, pf_sh_up,     false);
                cmd_coop_proj(cmd_a, lw.ffn_gate_inp_shexp, pf_mixed_f16_addr_, B, N, 1u,              pf_sh_scalar, true);
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 24u);
            } else if (do_pf_prof) {
                tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 24u);
            }

            SoftmaxTopK8PC stpc{};
            stpc.logits_ptr     = pf_router_logits;
            stpc.router_out_ptr = hc_pf_router_.addr;
            if (moe_mode_ == MoeExecMode::HybridSplitCache) {
                stpc.cache_map_ptr  = rb_cache_map_.addr + static_cast<uint64_t>(l) * 256ull * sizeof(int32_t);
                stpc.layer_meta_ptr = rb_layer_cache_meta_.addr + static_cast<uint64_t>(l) * sizeof(LayerCacheMeta);
                stpc.moe_table_ptr  = 0;
                stpc.mixed_hc_ptr   = pf_async_mixed ? 0ull : hc_pf_mixed_.addr;
                stpc.flags          = 1u;
            } else if (moe_mode_ == MoeExecMode::CpuAvx2Only) {
                stpc.cache_map_ptr  = 0;
                stpc.layer_meta_ptr = 0;
                stpc.moe_table_ptr  = 0;
                stpc.mixed_hc_ptr   = pf_async_mixed ? 0ull : hc_pf_mixed_.addr;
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
            if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 25u);

            if (!pf_overlap_sh) {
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
                if (do_pf_prof) tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 26u);

                cmd_coop_proj(cmd_a, lw.ffn_down_shexp, pf_sh_gate_f16, B, cfg_.n_ff_shexp, N, pf_sh_out);
            } else if (do_pf_prof) {
                tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 26u);
            }
            ctx_->cmd_barrier_compute_to_host(cmd_a);

            if (emit_ts) {
                tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 1u);
            }
            vk_check(vkEndCommandBuffer(cmd_a), "vkEndCommandBuffer(pf_cmd_a)");

            const uint64_t done_a = ctx_->submit_compute_async(cmd_a);
            ctx_->wait_compute(done_a);
            const auto t_post_a0 = clk::now();

            if (profile_timestamps_ || trace || do_pf_prof) {
                const auto dticks = tpool.read_ticks(0, 2);
                if (dticks[1] >= dticks[0]) {
                    gpu_dense_ms += tpool.ticks_to_ms(dticks[1] - dticks[0]);
                }
            }
            if (do_pf_prof) {
                const auto st = tpool.read_ticks(10, 6);
                const auto hca = tpool.read_ticks(30, 6);
                const auto hcf = tpool.read_ticks(40, 6);
                auto add_hc_span = [&](int idx, uint64_t a, uint64_t b) {
                    if (b >= a) pf_hc_ms[idx] += tpool.ticks_to_ms(b - a);
                };
                add_hc_span(0, hca[0], hca[1]);
                add_hc_span(1, hca[1], hca[2]);
                add_hc_span(2, hca[2], hca[3]);
                add_hc_span(3, hca[3], hca[4]);
                add_hc_span(4, hca[4], hca[5]);
                add_hc_span(5, hcf[0], hcf[1]);
                add_hc_span(6, hcf[1], hcf[2]);
                add_hc_span(7, hcf[2], hcf[3]);
                add_hc_span(8, hcf[3], hcf[4]);
                add_hc_span(9, hcf[4], hcf[5]);
                const auto dt0 = tpool.read_ticks(0, 2);
                auto add_ms = [&](int idx, uint64_t a, uint64_t b) {
                    if (b >= a) pf_sec_ms[idx] += tpool.ticks_to_ms(b - a);
                };
                add_ms(0, dt0[0], st[0]);
                add_ms(1, st[0], st[1]);
                if (lw.is_recurrent) {
                    add_ms(2, st[1], st[2]);
                    add_ms(3, st[2], st[3]);
                    add_ms(4, st[3], st[4]);
                    const auto sb = tpool.read_ticks(16, 2);
                    if (sb[0] >= st[2]) pf_sub_ms[0] += tpool.ticks_to_ms(sb[0] - st[2]);
                    if (sb[1] >= sb[0]) pf_sub_ms[1] += tpool.ticks_to_ms(sb[1] - sb[0]);
                    if (st[3] >= sb[1]) pf_sub_ms[2] += tpool.ticks_to_ms(st[3] - sb[1]);
                } else {
                    add_ms(5, st[1], st[2]);
                    add_ms(6, st[2], st[3]);
                    add_ms(7, st[3], st[4]);
                    const auto sb = tpool.read_ticks(16, 4);
                    if (sb[0] >= st[2]) pf_sub_ms[3] += tpool.ticks_to_ms(sb[0] - st[2]);
                    if (sb[1] >= sb[0]) pf_sub_ms[4] += tpool.ticks_to_ms(sb[1] - sb[0]);
                    if (sb[2] >= sb[1]) pf_sub_ms[5] += tpool.ticks_to_ms(sb[2] - sb[1]);
                    if (sb[3] >= sb[2]) pf_sub_ms[6] += tpool.ticks_to_ms(sb[3] - sb[2]);
                    if (st[3] >= sb[3]) pf_sub_ms[7] += tpool.ticks_to_ms(st[3] - sb[3]);
                }
                add_ms(8, st[4], st[5]);
                add_ms(9, st[5], dt0[1]);
                const auto au = tpool.read_ticks(20, 7);
                if (au[0] >= dt0[0]) pf_aud_ms[0] += tpool.ticks_to_ms(au[0] - dt0[0]);
                if (au[1] >= au[0])  pf_aud_ms[1] += tpool.ticks_to_ms(au[1] - au[0]);
                if (st[0] >= au[1])  pf_aud_ms[2] += tpool.ticks_to_ms(st[0] - au[1]);
                if (au[2] >= st[4])  pf_aud_ms[3] += tpool.ticks_to_ms(au[2] - st[4]);
                if (st[5] >= au[2])  pf_aud_ms[4] += tpool.ticks_to_ms(st[5] - au[2]);
                if (au[3] >= st[5])  pf_aud_ms[5] += tpool.ticks_to_ms(au[3] - st[5]);
                if (au[4] >= au[3])  pf_aud_ms[6] += tpool.ticks_to_ms(au[4] - au[3]);
                if (au[5] >= au[4])  pf_aud_ms[7] += tpool.ticks_to_ms(au[5] - au[4]);
                if (au[6] >= au[5])  pf_aud_ms[8] += tpool.ticks_to_ms(au[6] - au[5]);
                if (dt0[1] >= au[6]) pf_aud_ms[9] += tpool.ticks_to_ms(dt0[1] - au[6]);
            }

            const auto t_plan0 = clk::now();
            pf_gap_post_a_ms += std::chrono::duration<double, std::milli>(t_plan0 - t_post_a0).count();
            // Read B RouterReadback entries and group tokens by routed expert
            const auto* rbs = static_cast<const RouterReadback*>(hc_pf_router_.mapped);
            static std::vector<RouterReadback> h_rbs;
            h_rbs.resize(B);
            std::memcpy(h_rbs.data(), rbs, static_cast<size_t>(B) * sizeof(RouterReadback));
            uint32_t counts[256] = {};
            for (auto& v : exp_toks) v.clear();
            for (uint32_t t = 0; t < B; ++t) {
                const RouterReadback& r = h_rbs[t];
                for (uint32_t k = 0; k < cfg_.n_expert_used; ++k) {
                    const uint32_t eid = r.top_ids[k];
                    counts[eid] += 1u;
                    exp_toks[eid].push_back({t, r.top_weights[k]});
                }
            }

            PrefillExpertPlan plan{};
            static std::vector<MicroBatch> hit_mbs;
            static std::vector<MicroBatch> stream_mbs;
            static std::vector<uint32_t> hit_slots;
            static std::vector<uint32_t> cpu_exp_ids;
            static std::vector<uint32_t> cpu_tok_ids;
            static std::vector<float>    cpu_weights;
            hit_mbs.clear();
            stream_mbs.clear();
            hit_slots.clear();
            cpu_exp_ids.clear();
            cpu_tok_ids.clear();
            cpu_weights.clear();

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
                plan = expert_cache_->plan_prefill_access(l, counts, B, !pf_tentative_rows);
                hit_slots.reserve(plan.hits.size());
                const uint64_t exp_bytes_l = row_bytes_g + row_bytes_u + row_bytes_d;

                static std::vector<MbExpertSpec> hit_specs;
                hit_specs.clear();
                hit_specs.reserve(plan.hits.size());
                for (const auto& h : plan.hits) {
                    total_hits += h.token_count;
                    hit_slots.push_back(h.cache_slot);
                    hit_specs.push_back({h.expert_id, h.gate_addr, h.up_addr, h.down_addr, 0u, h.token_count});
                    if (do_pf_prof) { ++pf_hit_exp_cnt; pf_hit_bytes += exp_bytes_l; }
                }
                append_mb(hit_mbs, hit_specs);

                static std::vector<PrefillMissExpert> misses_sorted;
                misses_sorted = plan.misses;
                std::sort(misses_sorted.begin(), misses_sorted.end(), [](const auto& a, const auto& b) {
                    if (a.token_count != b.token_count) return a.token_count > b.token_count;
                    return a.expert_id < b.expert_id;
                });

                static std::vector<MbExpertSpec> stream_specs;
                stream_specs.clear();
                for (const auto& m : misses_sorted) {
                    total_misses += m.token_count;
                    if (m.token_count >= pf_stream_min_tok) {
                        ++total_stream;
                        stream_specs.push_back({m.expert_id, 0, 0, 0, 0u, m.token_count});
                        if (do_pf_prof) pf_stream_bytes += exp_bytes_l;
                    } else {
                        ++total_cpu_miss;
                        if (do_pf_prof) pf_cpu_exp_bytes += exp_bytes_l;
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

            if (do_pf_prof) {
                auto bucket = [](uint32_t c) -> int {
                    return (c <= 32u) ? 0 : (c <= 64u) ? 1 : (c <= 128u) ? 2 : (c <= 256u) ? 3 : 4;
                };
                for (const auto& mb : hit_mbs) {
                    for (const auto& sp : mb.experts) ++pf_hit_p_hist[bucket(sp.pair_count)];
                }
                for (const auto& mb : stream_mbs) {
                    for (const auto& sp : mb.experts) ++pf_str_p_hist[bucket(sp.pair_count)];
                }
            }

            if (hit_mbs.size() + stream_mbs.size() > kMaxPrefillMicroBatches) {
                throw std::runtime_error("Prefill micro-batch count exceeds kMaxPrefillMicroBatches");
            }

            auto fill_mb_rebar = [&](uint32_t mb_idx, MicroBatch& mb) {
                const auto tf0 = do_pf_prof ? clk::now() : clk::time_point{};
                auto* ptrs_u64 = reinterpret_cast<uint64_t*>(
                    static_cast<uint8_t*>(rb_pf_mb_ptrs_.mapped) + static_cast<size_t>(mb_idx) * 256ull);
                uint32_t* toks_u32 = static_cast<uint32_t*>(rb_pf_mb_toks_.mapped) + mb.tok_cursor_base;
                auto* scatter_ent = reinterpret_cast<TokScatterEntry*>(
                    static_cast<uint8_t*>(rb_pf_mb_scatter_.mapped) + static_cast<size_t>(mb_idx) * scatter_stride);

                for (uint32_t t = 0; t < B; ++t) {
                    h_scatter[t].count = 0u;
                }

                uint32_t local_p = 0;
                for (size_t e = 0; e < mb.experts.size(); ++e) {
                    const MbExpertSpec& sp = mb.experts[e];
                    ptrs_u64[e]       = sp.gate_addr;
                    ptrs_u64[8u + e]  = sp.up_addr;
                    ptrs_u64[16u + e] = sp.down_addr;

                    for (const auto& tw : exp_toks[sp.expert_id]) {
                        toks_u32[local_p] = tw.tok;
                        TokScatterEntry& se = h_scatter[tw.tok];
                        se.pair_idx[se.count] = local_p;
                        se.weights[se.count]  = tw.weight;
                        ++se.count;
                        ++local_p;
                    }
                }
                std::memcpy(scatter_ent, h_scatter.data(), static_cast<size_t>(B) * sizeof(TokScatterEntry));
                if (do_pf_prof) pf_fill_ms += std::chrono::duration<double, std::milli>(clk::now() - tf0).count();
            };

            auto record_mb_gpu = [&](VkCommandBuffer cmd, uint32_t mb_idx, uint32_t mb_global_idx, const MicroBatch& mb) {
                if (mb_global_idx > 0) {
                    ctx_->cmd_barrier_compute_to_compute(cmd);
                }

                const VkDeviceAddress ptrs_base    = rb_pf_mb_ptrs_.addr + static_cast<uint64_t>(mb_idx) * 256ull;
                const VkDeviceAddress toks_base    = rb_pf_mb_toks_.addr + static_cast<uint64_t>(mb.tok_cursor_base) * sizeof(uint32_t);
                const VkDeviceAddress scatter_base = rb_pf_mb_scatter_.addr + static_cast<uint64_t>(mb_idx) * scatter_stride;
                const uint32_t n_e = static_cast<uint32_t>(mb.experts.size());

                // 1. Gather mixed[tok] -> F16 (+ optional legacy IQ dequant)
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

                static const bool allow_bm64_iq = (env_u32_hex_or_dec("QWEN4_COOP_BM64_IQ", 1u) != 0u);
                static const bool allow_bm128_iq = (env_u32_hex_or_dec("QWEN4_COOP_BM128_IQ", 1u) != 0u);
                auto iq_bm128_for = [&](GgmlType t) -> const ComputePipeline* {
                    switch (t) {
                        case GgmlType::IQ3_S:   return &pipes_.coop_gemm_iq3_s_bm128;
                        case GgmlType::IQ3_XXS: return &pipes_.coop_gemm_iq3_xxs_bm128;
                        case GgmlType::IQ2_XXS: return &pipes_.coop_gemm_iq2_xxs_bm128;
                        case GgmlType::IQ2_XS:  return &pipes_.coop_gemm_iq2_xs_bm128;
                        case GgmlType::IQ2_S:   return &pipes_.coop_gemm_iq2_s_nolut_bm128;
                        case GgmlType::IQ1_M:   return &pipes_.coop_gemm_iq1_m_nolut_bm128;
                        default: return nullptr;
                    }
                };
                const ComputePipeline* fused_gu32  = coop_gemm_iq_for(lw.ffn_gate_exps->type, false);
                const ComputePipeline* fused_gu64  = coop_gemm_iq_for(lw.ffn_gate_exps->type, true);
                const ComputePipeline* fused_gu128 = allow_bm128_iq ? iq_bm128_for(lw.ffn_gate_exps->type) : nullptr;
                const ComputePipeline* fused_dn32  = coop_gemm_iq_for(lw.ffn_down_exps->type, false);
                const ComputePipeline* fused_dn64  = coop_gemm_iq_for(lw.ffn_down_exps->type, true);
                const ComputePipeline* fused_dn128 = allow_bm128_iq ? iq_bm128_for(lw.ffn_down_exps->type) : nullptr;
                const bool use_fused_gu = (fused_gu32 != nullptr && fused_gu32->pipeline != VK_NULL_HANDLE);
                const bool use_fused_dn = (fused_dn32 != nullptr && fused_dn32->pipeline != VK_NULL_HANDLE);

                if (use_fused_gu) {
                    // Wait only for gather -> pf_moe_x_f16, then launch Gate AND Up back-to-back with no barrier!
                    ctx_->cmd_barrier_compute_to_compute(cmd);
                    const VkDeviceAddress grid_gu = iq_luts_.grid_for(lw.ffn_gate_exps->type);
                    VkPipeline cur_pipe = VK_NULL_HANDLE;
                    for (uint32_t e = 0; e < n_e; ++e) {
                        const MbExpertSpec& sp = mb.experts[e];
                        const bool use128 = fused_gu128 && (fused_gu128->pipeline != VK_NULL_HANDLE) && (sp.pair_count > 64u);
                        const bool use64 = !use128 && allow_bm64_iq && (sp.pair_count > 32u);
                        const ComputePipeline* p_gu = use128 ? fused_gu128 : (use64 ? fused_gu64 : fused_gu32);
                        if (p_gu->pipeline != cur_pipe) {
                            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gu->pipeline);
                            cur_pipe = p_gu->pipeline;
                        }
                        const uint32_t grid_y = div_ceil(sp.pair_count, use128 ? 128u : (use64 ? 64u : 32u));
                        CoopGemmIqPC cpc{};
                        cpc.a_ptr     = pf_moe_x_f16 + static_cast<uint64_t>(sp.pair_off) * N * sizeof(uint16_t);
                        cpc.b_ptr     = sp.gate_addr;
                        cpc.c_ptr     = pf_moe_gate + static_cast<uint64_t>(sp.pair_off) * FFN * sizeof(float);
                        cpc.grid_ptr  = grid_gu;
                        cpc.signs_ptr = iq_luts_.ksigns_iq2xs;
                        cpc.M         = sp.pair_count;
                        cpc.N         = FFN;
                        cpc.K         = N;
                        cpc.lda       = N;
                        cpc.ldc       = FFN;
                        vkCmdPushConstants(cmd, p_gu->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
                        vkCmdDispatch(cmd, div_ceil(FFN, 64u), grid_y, 1);

                        cpc.b_ptr = sp.up_addr;
                        cpc.c_ptr = pf_moe_up + static_cast<uint64_t>(sp.pair_off) * FFN * sizeof(float);
                        vkCmdPushConstants(cmd, p_gu->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
                        vkCmdDispatch(cmd, div_ceil(FFN, 64u), grid_y, 1);
                    }
                    ctx_->cmd_barrier_compute_to_compute(cmd);
                } else {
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
                }

                // 5. SiLU(gate)*up -> F16 (+ optional legacy IQ down dequant)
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

                if (use_fused_dn) {
                    ctx_->cmd_barrier_compute_to_compute(cmd);
                    const VkDeviceAddress grid_dn = iq_luts_.grid_for(lw.ffn_down_exps->type);
                    VkPipeline cur_pipe = VK_NULL_HANDLE;
                    for (uint32_t e = 0; e < n_e; ++e) {
                        const MbExpertSpec& sp = mb.experts[e];
                        const bool use128 = fused_dn128 && (fused_dn128->pipeline != VK_NULL_HANDLE) && (sp.pair_count > 64u);
                        const bool use64 = !use128 && allow_bm64_iq && (sp.pair_count > 32u);
                        const ComputePipeline* p_dn = use128 ? fused_dn128 : (use64 ? fused_dn64 : fused_dn32);
                        if (p_dn->pipeline != cur_pipe) {
                            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_dn->pipeline);
                            cur_pipe = p_dn->pipeline;
                        }
                        const uint32_t grid_y = div_ceil(sp.pair_count, use128 ? 128u : (use64 ? 64u : 32u));
                        CoopGemmIqPC cpc{};
                        cpc.a_ptr     = pf_moe_inter_f16 + static_cast<uint64_t>(sp.pair_off) * FFN * sizeof(uint16_t);
                        cpc.b_ptr     = sp.down_addr;
                        cpc.c_ptr     = pf_moe_down + static_cast<uint64_t>(sp.pair_off) * N * sizeof(float);
                        cpc.grid_ptr  = grid_dn;
                        cpc.signs_ptr = iq_luts_.ksigns_iq2xs;
                        cpc.M         = sp.pair_count;
                        cpc.N         = N;
                        cpc.K         = FFN;
                        cpc.lda       = FFN;
                        cpc.ldc       = N;
                        vkCmdPushConstants(cmd, p_dn->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
                        vkCmdDispatch(cmd, div_ceil(N, 64u), grid_y, 1);
                    }
                    ctx_->cmd_barrier_compute_to_compute(cmd);
                } else {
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
                }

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
            std::vector<uint8_t> moe_qspan_is_hit;

            const auto t_moe0 = clk::now();
            const bool do_tl = (env_u32_hex_or_dec("QWEN4_MOE_TIMELINE", 0u) != 0u) && (l == 20u) && (pos0 == 0u);
            auto tl_ms = [&]() -> double {
                return std::chrono::duration<double, std::milli>(clk::now() - t_moe0).count();
            };
            const double l_hit0 = pf_hit_gpu_ms;
            const double l_str0 = pf_stream_gpu_ms;
            const double l_cpu0 = cpu_moe_ms;
            const double l_cw0  = pf_cpu_wait_ms;
            const double l_sb0  = static_cast<double>(pf_stream_bytes);
            const uint32_t l_se0 = total_stream;
            if (do_pf_prof) {
                pf_plan_ms += std::chrono::duration<double, std::milli>(t_moe0 - t_plan0).count();
            }

            const bool use_host_bda_stream =
                (pf_host_bda_mode != 0u) && expert_cache_ && expert_cache_->has_host_bda() && !stream_mbs.empty();
            const bool pf_interleave_hits = (env_u32_hex_or_dec("QWEN4_PF_INTERLEAVE_HITS", 1u) != 0u) &&
                                            !use_host_bda_stream && !stream_mbs.empty() && !hit_mbs.empty();
            const bool pf_interleave_back = (env_u32_hex_or_dec("QWEN4_PF_INTERLEAVE_BACK", 0u) != 0u);
            const size_t pf_interleave_cmd_b = static_cast<size_t>(env_u32_hex_or_dec("QWEN4_PF_INTERLEAVE_CMD_B", 0u));
            const size_t hit_mbs_in_cmd_b = pf_interleave_hits
                ? std::min(hit_mbs.size(), std::max(pf_interleave_cmd_b,
                    hit_mbs.size() > stream_mbs.size() ? (hit_mbs.size() - stream_mbs.size()) : 0u))
                : hit_mbs.size();

            // Submit all VRAM-hit micro-batches (plus zero-copy host_bda stream_mbs when enabled) in one cmd_b submission
            uint64_t busy_a_val = 0;
            uint64_t busy_b_val = 0;
            uint64_t last_moe_val = 0;

            // Optional async D2H of only CPU-needed mixed rows on dedicated SDMA engine
            uint64_t d2h_val = 0;
            const bool has_cpu_work = !cpu_exp_ids.empty();
            if (pf_async_mixed && has_cpu_work && cmd_d2h != VK_NULL_HANDLE) {
                std::vector<uint8_t> tok_need(B, 0u);
                for (uint32_t tid : cpu_tok_ids) tok_need[tid] = 1u;
                const uint64_t src_base = pf_slab_.buffer_offset + (pf_mixed_addr_ - pf_slab_.addr);
                const uint64_t dst_base = hc_pf_mixed_.buffer_offset;
                const uint64_t row_bytes = static_cast<uint64_t>(N) * sizeof(float);
                std::vector<VkBufferCopy> copies;
                copies.reserve(64);
                const auto td2h_setup0 = clk::now();
                uint32_t t = 0;
                while (t < B) {
                    while (t < B && tok_need[t] == 0u) ++t;
                    if (t >= B) break;
                    const uint32_t s = t;
                    while (t < B && tok_need[t] != 0u) ++t;
                    copies.push_back({src_base + s * row_bytes, dst_base + s * row_bytes, (t - s) * row_bytes});
                    if (do_pf_prof) pf_d2h_toks += (t - s);
                }
                if (do_pf_prof) pf_d2h_regions += copies.size();
                if (!copies.empty()) {
                    vk_check(vkResetCommandBuffer(cmd_d2h, 0), "vkResetCommandBuffer(pf_d2h)");
                    VkCommandBufferBeginInfo cbbi_d{};
                    cbbi_d.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    cbbi_d.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    vk_check(vkBeginCommandBuffer(cmd_d2h, &cbbi_d), "vkBeginCommandBuffer(pf_d2h)");
                    vkCmdCopyBuffer(cmd_d2h, pf_slab_.buffer, hc_pf_mixed_.buffer,
                                    static_cast<uint32_t>(copies.size()), copies.data());
                    ctx_->cmd_barrier_transfer_to_host(cmd_d2h);
                    vk_check(vkEndCommandBuffer(cmd_d2h), "vkEndCommandBuffer(pf_d2h)");
                    d2h_val = ctx_->submit_transfer_async(cmd_d2h);
                }
                pf_gap_d2h_setup_ms += std::chrono::duration<double, std::milli>(clk::now() - td2h_setup0).count();
            }

            if (!hit_mbs.empty()) {
                for (size_t h = 0; h < hit_mbs.size(); ++h) {
                    fill_mb_rebar(static_cast<uint32_t>(h), hit_mbs[h]);
                }
            }
            if (do_tl) std::printf("[TL l=20] after_fill_hits=%.2f ms (hit_mbs=%zu stream_mbs=%zu cpu_pairs=%zu)\n",
                                   tl_ms(), hit_mbs.size(), stream_mbs.size(), cpu_exp_ids.size());
            if (pf_overlap_sh || hit_mbs_in_cmd_b > 0u || use_host_bda_stream) {
                const uint32_t stream_mb_base_idx0 = static_cast<uint32_t>(hit_mbs.size());
                if (use_host_bda_stream) {
                    const auto& hbda = expert_cache_->host_expert_bda();
                    for (size_t s = 0; s < stream_mbs.size(); ++s) {
                        MicroBatch& mb = stream_mbs[s];
                        for (auto& sp : mb.experts) {
                            const HostExpertBda& hb = hbda[static_cast<size_t>(l) * 256u + sp.expert_id];
                            sp.gate_addr = hb.gate;
                            sp.up_addr   = hb.up;
                            sp.down_addr = hb.down;
                        }
                        fill_mb_rebar(stream_mb_base_idx0 + static_cast<uint32_t>(s), mb);
                    }
                }

                vk_check(vkResetCommandBuffer(cmd_b, 0), "vkResetCommandBuffer(pf_hits)");
                VkCommandBufferBeginInfo cbbi_b{};
                cbbi_b.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                cbbi_b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vk_check(vkBeginCommandBuffer(cmd_b, &cbbi_b), "vkBeginCommandBuffer(pf_hits)");

                if (pf_overlap_sh) {
                    record_shared_expert(cmd_b, false);
                }
                const bool emit_ts_b = (profile_timestamps_ || trace || do_pf_prof);
                if (hit_mbs_in_cmd_b > 0u) {
                    const uint32_t hq0 = emit_ts_b ? q_moe_cursor++ : 0u;
                    if (emit_ts_b) tpool.write(cmd_b, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, hq0);
                    for (size_t h = 0; h < hit_mbs_in_cmd_b; ++h) {
                        record_mb_gpu(cmd_b, static_cast<uint32_t>(h), mb_global++, hit_mbs[h]);
                    }
                    if (emit_ts_b) {
                        const uint32_t hq1 = q_moe_cursor++;
                        tpool.write(cmd_b, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, hq1);
                        moe_qspans.emplace_back(hq0, hq1);
                        moe_qspan_is_hit.push_back(1u);
                    }
                }
                if (use_host_bda_stream) {
                    const uint32_t sq0 = emit_ts_b ? q_moe_cursor++ : 0u;
                    if (emit_ts_b) tpool.write(cmd_b, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, sq0);
                    for (size_t s = 0; s < stream_mbs.size(); ++s) {
                        record_mb_gpu(cmd_b, stream_mb_base_idx0 + static_cast<uint32_t>(s), mb_global++, stream_mbs[s]);
                    }
                    if (emit_ts_b) {
                        const uint32_t sq1 = q_moe_cursor++;
                        tpool.write(cmd_b, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, sq1);
                        moe_qspans.emplace_back(sq0, sq1);
                        moe_qspan_is_hit.push_back(0u);
                    }
                }

                vk_check(vkEndCommandBuffer(cmd_b), "vkEndCommandBuffer(pf_hits)");
                const uint64_t done_hits = ctx_->submit_compute_async(
                    cmd_b,
                    ctx_->transfer_timeline_sem(),
                    plan.max_hit_ready_transfer_val,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
                busy_b_val = done_hits;
                last_moe_val = done_hits;
                if (moe_mode_ == MoeExecMode::HybridSplitCache && hit_mbs_in_cmd_b > 0u && !hit_slots.empty()) {
                    const uint32_t cmd_b_slot_cnt = static_cast<uint32_t>(
                        std::min(hit_slots.size(), hit_mbs_in_cmd_b * 8u));
                    expert_cache_->mark_slots_compute_fence(l, hit_slots.data(), cmd_b_slot_cnt, done_hits);
                }
                if (do_tl) std::printf("[TL l=20] after_cmd_b_submit=%.2f ms\n", tl_ms());
            }

            // Pre-queue SDMA transfer for stream_mbs[0] (half 0) so it overlaps with hits + CPU misses
            auto queue_stream_half = [&](MicroBatch& mb, uint32_t mb_idx, uint32_t half_idx) -> uint64_t {
                uint32_t eids[8] = {};
                VkDeviceAddress g[8] = {}, u[8] = {}, d[8] = {};
                const uint32_t ne = static_cast<uint32_t>(mb.experts.size());
                for (uint32_t e = 0; e < ne; ++e) eids[e] = mb.experts[e].expert_id;
                const uint64_t wait_cv = std::max(pf_half_compute_val_[half_idx], last_scratch_compute_val_);
                const auto tsp0 = clk::now();
                const uint64_t tval = expert_cache_->stream_experts_to_scratch_half(
                    l, *lw.ffn_gate_exps, *lw.ffn_up_exps, *lw.ffn_down_exps,
                    eids, ne, half_idx, wait_cv, g, u, d);
                if (do_pf_prof) pf_stream_prep_ms += std::chrono::duration<double, std::milli>(clk::now() - tsp0).count();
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
            if (!use_host_bda_stream && !stream_mbs.empty()) {
                next_tval = queue_stream_half(stream_mbs[0], stream_mb_base_idx, 0u);
                if (do_tl) std::printf("[TL l=20] after_q0_sdma=%.2f ms\n", tl_ms());
            }

            // Launch 12T AVX2 CPU execution asynchronously on persistent worker thread while GPU runs hits + stream
            if (d2h_val > 0) {
                const auto td0 = clk::now();
                ctx_->wait_transfer(d2h_val);
                if (do_pf_prof) pf_d2h_wait_ms += std::chrono::duration<double, std::milli>(clk::now() - td0).count();
            }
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

            // Ping-pong streamed GPU micro-batches across 4 scratch quarters and 4 cmd buffers concurrently with CPU
            uint64_t busy_ring_val[4] = {};
            for (size_t s = 0; !use_host_bda_stream && s < stream_mbs.size(); ++s) {
                const uint32_t cur_half = static_cast<uint32_t>(s & 3u);
                const uint64_t cur_tval = next_tval;
                const uint32_t mb_idx = stream_mb_base_idx + static_cast<uint32_t>(s);

                VkCommandBuffer cmd_s = cmd_ring[cur_half];
                uint64_t& busy_ref = busy_ring_val[cur_half];
                if (busy_ref > 0) {
                    const auto tbr0 = clk::now();
                    ctx_->wait_compute(busy_ref);
                    if (do_pf_prof) pf_busy_ref_ms += std::chrono::duration<double, std::milli>(clk::now() - tbr0).count();
                    busy_ref = 0;
                }

                vk_check(vkResetCommandBuffer(cmd_s, 0), "vkResetCommandBuffer(pf_stream)");
                VkCommandBufferBeginInfo cbbi_s{};
                cbbi_s.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                cbbi_s.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vk_check(vkBeginCommandBuffer(cmd_s, &cbbi_s), "vkBeginCommandBuffer(pf_stream)");

                const bool emit_ts = (profile_timestamps_ || trace);
                const uint32_t sq0 = emit_ts ? q_moe_cursor++ : 0u;
                if (emit_ts) tpool.write(cmd_s, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, sq0);
                record_mb_gpu(cmd_s, mb_idx, mb_global++, stream_mbs[s]);
                if (emit_ts) {
                    const uint32_t sq1 = q_moe_cursor++;
                    tpool.write(cmd_s, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, sq1);
                    moe_qspans.emplace_back(sq0, sq1);
                    moe_qspan_is_hit.push_back(0u);
                }
                int64_t interleaved_h = -1;
                if (pf_interleave_hits) {
                    const size_t rem_hits = hit_mbs.size() - hit_mbs_in_cmd_b;
                    const size_t start_s = pf_interleave_back ? (stream_mbs.size() - rem_hits) : 0u;
                    if (s >= start_s && (s - start_s) < rem_hits) {
                        const size_t h = hit_mbs_in_cmd_b + (s - start_s);
                        interleaved_h = static_cast<int64_t>(h);
                        const uint32_t hq0 = emit_ts ? q_moe_cursor++ : 0u;
                        if (emit_ts) tpool.write(cmd_s, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, hq0);
                        record_mb_gpu(cmd_s, static_cast<uint32_t>(h), mb_global++, hit_mbs[h]);
                        if (emit_ts) {
                            const uint32_t hq1 = q_moe_cursor++;
                            tpool.write(cmd_s, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, hq1);
                            moe_qspans.emplace_back(hq0, hq1);
                            moe_qspan_is_hit.push_back(1u);
                        }
                    }
                }

                vk_check(vkEndCommandBuffer(cmd_s), "vkEndCommandBuffer(pf_stream)");
                const uint64_t done_s = ctx_->submit_compute_async(
                    cmd_s,
                    ctx_->transfer_timeline_sem(),
                    cur_tval,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
                busy_ref = done_s;
                last_moe_val = done_s;
                pf_half_compute_val_[cur_half] = done_s;
                if (moe_mode_ == MoeExecMode::HybridSplitCache && interleaved_h >= 0 && !hit_slots.empty()) {
                    const size_t s0 = static_cast<size_t>(interleaved_h) * 8u;
                    if (s0 < hit_slots.size()) {
                        const uint32_t sc = static_cast<uint32_t>(std::min<size_t>(8u, hit_slots.size() - s0));
                        expert_cache_->mark_slots_compute_fence(l, hit_slots.data() + s0, sc, done_s);
                    }
                }

                if (s + 1u < stream_mbs.size()) {
                    const uint32_t next_half = static_cast<uint32_t>((s + 1u) & 3u);
                    const double t_sub_s = tl_ms();
                    next_tval = queue_stream_half(stream_mbs[s + 1u], stream_mb_base_idx + static_cast<uint32_t>(s + 1u), next_half);
                    if (do_tl) std::printf("[TL l=20] s=%zu sub=%.2f ms -> after_q_next(%u)=%.2f ms\n", s, t_sub_s, next_half, tl_ms());
                } else if (do_tl) {
                    std::printf("[TL l=20] s=%zu (last) sub=%.2f ms\n", s, tl_ms());
                }
            }

            if (last_moe_val > 0) {
                const auto twg0 = clk::now();
                ctx_->wait_compute(last_moe_val);
                if (busy_a_val > 0 && busy_a_val != last_moe_val) ctx_->wait_compute(busy_a_val);
                if (busy_b_val > 0 && busy_b_val != last_moe_val) ctx_->wait_compute(busy_b_val);
                for (int r = 0; r < 4; ++r) {
                    if (busy_ring_val[r] > 0 && busy_ring_val[r] != last_moe_val) ctx_->wait_compute(busy_ring_val[r]);
                }
                const double fgw = std::chrono::duration<double, std::milli>(clk::now() - twg0).count();
                if (do_pf_prof) pf_final_gpu_wait_ms += fgw;
                if (do_tl) std::printf("[TL l=20] final_gpu_wait=%.2f ms (end=%.2f ms)\n", fgw, tl_ms());
                if ((profile_timestamps_ || trace || do_pf_prof) && q_moe_cursor > 2u) {
                    const auto mticks = tpool.read_ticks(2u, q_moe_cursor - 2u);
                    for (size_t qi = 0; qi < moe_qspans.size(); ++qi) {
                        const auto& sp = moe_qspans[qi];
                        const uint64_t t0 = mticks[sp.first - 2u];
                        const uint64_t t1 = mticks[sp.second - 2u];
                        if (t1 >= t0) {
                            const double ms = tpool.ticks_to_ms(t1 - t0);
                            if (profile_timestamps_ || trace) gpu_moe_ms += ms;
                            if (do_pf_prof) {
                                const bool is_hit = (qi < moe_qspan_is_hit.size()) && (moe_qspan_is_hit[qi] != 0u);
                                if (is_hit) pf_hit_gpu_ms += ms;
                                else pf_stream_gpu_ms += ms;
                            }
                        }
                    }
                }
            }
            if (has_cpu_work) {
                const auto twc0 = clk::now();
                cpu_moe_ms += cpu_runner.wait();
                if (do_pf_prof) pf_cpu_wait_ms += std::chrono::duration<double, std::milli>(clk::now() - twc0).count();
            }
            const double l_wall_ms = std::chrono::duration<double, std::milli>(clk::now() - t_moe0).count();
            moe_wall_ms += l_wall_ms;
            if (do_tl) std::printf("[TL l=20] total_wall=%.2f ms (hit_gpu=%.2f stream_gpu=%.2f)\n",
                                   l_wall_ms, pf_hit_gpu_ms - l_hit0, pf_stream_gpu_ms - l_str0);
            if (do_moe_lstats) {
                MoeLayerStat ms{};
                ms.layer = l;
                ms.chunk = pos0;
                ms.wall_ms = l_wall_ms;
                ms.hit_ms = pf_hit_gpu_ms - l_hit0;
                ms.stream_ms = pf_stream_gpu_ms - l_str0;
                ms.cpu_ms = cpu_moe_ms - l_cpu0;
                ms.cpu_wait_ms = pf_cpu_wait_ms - l_cw0;
                ms.stream_gib = (pf_stream_bytes - l_sb0) / (1024.0 * 1024.0 * 1024.0);
                ms.stream_exp = total_stream - l_se0;
                moe_lstats.push_back(ms);
            }

            if (moe_mode_ == MoeExecMode::HybridSplitCache && !plan.misses.empty()) {
                const auto tpr0 = clk::now();
                total_promos += expert_cache_->promote_prefill_misses_async(
                    l, plan, *lw.ffn_gate_exps, *lw.ffn_up_exps, *lw.ffn_down_exps);
                if (do_pf_prof) pf_promo_ms += std::chrono::duration<double, std::milli>(clk::now() - tpr0).count();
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

            if (profile_timestamps_ || trace) {
                tpool.reset(cmd_a, 0, 2);
                tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0u);
            }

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

            if (profile_timestamps_ || trace) {
                tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 1u);
            }
            vk_check(vkEndCommandBuffer(cmd_a), "vkEndCommandBuffer(pf_final)");
        }

        const uint64_t done_final = ctx_->submit_compute_async(cmd_a);
        ctx_->wait_compute(done_final);

        if (profile_timestamps_ || trace || do_pf_prof) {
            const auto fticks = tpool.read_ticks(0, 2);
            if (fticks[1] >= fticks[0]) {
                gpu_dense_ms += tpool.ticks_to_ms(fticks[1] - fticks[0]);
            }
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
        if (pf_is_int4 && !pf_tentative_rows) {
            committed_q_len_ = pos_ & ~(kInt4ChunkTokens - 1u);
        }
        pf_last_rows_ = B;
    }

    if (expert_cache_ && total_toks > 0u) {
        if (compute_last_logits && !pf_tentative_rows) {
            expert_cache_->on_prefill_complete();
        } else if (pf_tentative_rows && !expert_cache_->has_host_bda()) {
            expert_cache_->flush_pending_promotions();
        }
    }

    last_scratch_compute_val_ = std::max(
        last_scratch_compute_val_,
        std::max(std::max(pf_half_compute_val_[0], pf_half_compute_val_[1]),
                 std::max(pf_half_compute_val_[2], pf_half_compute_val_[3])));

    if (do_pf_prof) {
        const double inv_gib = 1.0 / (1024.0 * 1024.0 * 1024.0);
        std::printf(
            "[PF_PROF tokens=%u chunks=%u chunk_sz=%u host_bda=%u stream_min=%u] sec: merge_ple=%.1f hc_attn=%.1f gdn_proj=%.1f gdn_kern=%.1f gdn_out=%.1f "
            "qsa_proj=%.1f qsa_kern=%.1f qsa_out=%.1f hc_ffn=%.1f router_sh=%.1f\n"
            "[PF_MOE  tokens=%u] plan=%.1f fill=%.1f hit_gpu=%.1f stream_gpu=%.1f stream_prep=%.1f busy_ref=%.1f final_gpu_wait=%.1f cpu_wait=%.1f promo=%.1f | "
            "hit=%llu(%.2fGiB) stream=%llu(%.2fGiB) cpu=%llu(%.2fGiB)\n",
            total_toks, n_chunks, pf_chunk_sz, pf_host_bda_mode, pf_stream_min_tok,
            pf_sec_ms[0], pf_sec_ms[1], pf_sec_ms[2], pf_sec_ms[3], pf_sec_ms[4],
            pf_sec_ms[5], pf_sec_ms[6], pf_sec_ms[7], pf_sec_ms[8], pf_sec_ms[9],
            total_toks,
            pf_plan_ms, pf_fill_ms, pf_hit_gpu_ms, pf_stream_gpu_ms, pf_stream_prep_ms, pf_busy_ref_ms,
            pf_final_gpu_wait_ms, pf_cpu_wait_ms, pf_promo_ms,
            static_cast<unsigned long long>(pf_hit_exp_cnt), pf_hit_bytes * inv_gib,
            static_cast<unsigned long long>(total_stream), pf_stream_bytes * inv_gib,
            static_cast<unsigned long long>(total_cpu_miss), pf_cpu_exp_bytes * inv_gib);
        if (expert_cache_) {
            const auto& sp = expert_cache_->stream_prep_prof();
            std::printf(
                "[PF_SP   tokens=%u] calls=%llu copies=%llu wait_compute=%.1f wait_transfer=%.1f cmd_record=%.1f submit=%.1f\n"
                "[PF_SUB  tokens=%u] gdn: m0=%.1f m1=%.1f m3+f16=%.1f | qsa: m0+idx34=%.1f idx1=%.1f idx2=%.1f fa=%.1f f16=%.1f\n"
                "[PF_AUD  tokens=%u] moe_mrg=%.1f hc_w_prev=%.1f ple=%.1f | hc_w_mid=%.1f hc_r_ffn=%.1f | r_gemm=%.1f sh_gu_sc=%.1f topk=%.1f silu_f16=%.1f sh_dn=%.1f\n"
                "[PF_HIST tokens=%u] hit_pairs(<=32/64/128/256/>256)=%llu/%llu/%llu/%llu/%llu | str=%llu/%llu/%llu/%llu/%llu\n"
                "[PF_D2H  tokens=%u] async=%u overlap_sh=%u d2h_toks=%llu regions=%llu wait_ms=%.1f\n",
                total_toks,
                static_cast<unsigned long long>(sp.calls),
                static_cast<unsigned long long>(sp.copies),
                sp.wait_compute_ms, sp.wait_transfer_ms, sp.cmd_record_ms, sp.submit_ms,
                total_toks,
                pf_sub_ms[0], pf_sub_ms[1], pf_sub_ms[2],
                pf_sub_ms[3], pf_sub_ms[4], pf_sub_ms[5], pf_sub_ms[6], pf_sub_ms[7],
                total_toks,
                pf_aud_ms[0], pf_aud_ms[1], pf_aud_ms[2], pf_aud_ms[3], pf_aud_ms[4],
                pf_aud_ms[5], pf_aud_ms[6], pf_aud_ms[7], pf_aud_ms[8], pf_aud_ms[9],
                total_toks,
                static_cast<unsigned long long>(pf_hit_p_hist[0]), static_cast<unsigned long long>(pf_hit_p_hist[1]),
                static_cast<unsigned long long>(pf_hit_p_hist[2]), static_cast<unsigned long long>(pf_hit_p_hist[3]),
                static_cast<unsigned long long>(pf_hit_p_hist[4]),
                static_cast<unsigned long long>(pf_str_p_hist[0]), static_cast<unsigned long long>(pf_str_p_hist[1]),
                static_cast<unsigned long long>(pf_str_p_hist[2]), static_cast<unsigned long long>(pf_str_p_hist[3]),
                static_cast<unsigned long long>(pf_str_p_hist[4]),
                total_toks, pf_async_mixed ? 1u : 0u, pf_overlap_sh ? 1u : 0u,
                static_cast<unsigned long long>(pf_d2h_toks),
                static_cast<unsigned long long>(pf_d2h_regions),
                pf_d2h_wait_ms);
        }
        {
            const double total_now_ms = std::chrono::duration<double, std::milli>(clk::now() - t_all0).count();
            const double residual_ms = total_now_ms - host_embed_ms - gpu_dense_ms - moe_wall_ms;
            const double other_ms = residual_ms - pf_gap_ensure_ms - pf_plan_ms - pf_promo_ms -
                                    pf_gap_post_a_ms;
            std::printf(
                "[PF_GAP  tokens=%u] total=%.1f host_embed=%.1f gpu_dense=%.1f moe_wall=%.1f | residual=%.1f "
                "(ensure=%.1f plan=%.1f promo=%.1f post_a=%.1f other=%.1f) d2h_setup(in_wall)=%.1f\n"
                "[PF_HC   tokens=%u] attn(norm=%.1f down=%.1f silu=%.1f up=%.1f mix=%.1f) | "
                "ffn(norm=%.1f down=%.1f silu=%.1f up=%.1f mix=%.1f)\n",
                total_toks, total_now_ms, host_embed_ms, gpu_dense_ms, moe_wall_ms,
                residual_ms, pf_gap_ensure_ms, pf_plan_ms, pf_promo_ms, pf_gap_post_a_ms,
                other_ms, pf_gap_d2h_setup_ms,
                total_toks, pf_hc_ms[0], pf_hc_ms[1], pf_hc_ms[2], pf_hc_ms[3], pf_hc_ms[4],
                pf_hc_ms[5], pf_hc_ms[6], pf_hc_ms[7], pf_hc_ms[8], pf_hc_ms[9]);
            std::fflush(stdout);
        }
    }

    if (do_moe_lstats && !moe_lstats.empty()) {
        auto pct = [](std::vector<double>& v, double p) -> double {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            const size_t idx = std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1)));
            return v[idx];
        };
        std::vector<double> vw, vh, vs, vc, vcw, vsg, vbw;
        for (const auto& s : moe_lstats) {
            vw.push_back(s.wall_ms);
            vh.push_back(s.hit_ms);
            vs.push_back(s.stream_ms);
            vc.push_back(s.cpu_ms);
            vcw.push_back(s.cpu_wait_ms);
            vsg.push_back(s.stream_gib);
            if (s.stream_gib > 0.0 && s.wall_ms > 0.0) {
                vbw.push_back((s.stream_gib * 1.073741824) / (s.wall_ms * 1e-3));
            }
        }
        std::printf("[MOE_LSTATS n=%zu] wall(min/med/p95/max)=%.2f/%.2f/%.2f/%.2f | hit(med/max)=%.2f/%.2f | str(med/max)=%.2f/%.2f | cpu(med/max)=%.2f/%.2f | cwait(max)=%.2f | str_GiB(med/max)=%.3f/%.3f | eff_GBs(min/med/max)=%.2f/%.2f/%.2f\n",
            moe_lstats.size(),
            pct(vw, 0.0), pct(vw, 0.5), pct(vw, 0.95), pct(vw, 1.0),
            pct(vh, 0.5), pct(vh, 1.0),
            pct(vs, 0.5), pct(vs, 1.0),
            pct(vc, 0.5), pct(vc, 1.0),
            pct(vcw, 1.0),
            pct(vsg, 0.5), pct(vsg, 1.0),
            pct(vbw, 0.0), pct(vbw, 0.5), pct(vbw, 1.0));
        std::fflush(stdout);
    }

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

void VkQwen4Model::forward_verify(
    const std::vector<int32_t>& token_ids,
    std::vector<std::vector<float>>* row_logits,
    std::vector<float>* logits_out,
    VkPrefillTimings* timings_out,
    std::vector<int32_t>* row_argmax_out,
    bool trace) {
    using clk = std::chrono::steady_clock;
    const auto t_all0 = clk::now();
    const uint32_t B = static_cast<uint32_t>(token_ids.size());
    if (pos_ + B > max_seq_len_) {
        throw std::runtime_error("VkQwen4Model::forward_verify exceeds max_seq_len");
    }

    ensure_prefill_buffers();
    ensure_kv_capacity(pos_ + B);
    const bool vf_is_int4 = (kv_mode_ != KvCacheMode::Int8G8);
    if (vf_is_int4) {
        if (pos_ >= committed_q_len_ + kInt4ChunkTokens) {
            flush_committed_int4_chunks_sync(true, false);
        }
        assert_int4_tail_bound(pos_, committed_q_len_, B, "forward_verify");
    }
    uint64_t pub_val = 0ull;
    if (expert_cache_) {
        pub_val = expert_cache_->publish_completed_transfers();
    }

    const uint32_t N   = cfg_.n_embd;
    const uint32_t HC  = cfg_.hc;
    const uint32_t LR  = cfg_.hc_lr;
    const uint32_t D   = cfg_.hc_dim;
    const uint32_t FFN = cfg_.n_ff;
    const uint32_t pos0 = pos_;

    constexpr uint64_t kKiB = 1024ull;
    constexpr uint64_t kMiB = 1024ull * 1024ull;

    const VkDeviceAddress ple_key_raw    = pf_work_pool_addr_ + 0ull;
    const VkDeviceAddress ple_gated      = pf_work_pool_addr_ + 8ull * kMiB;
    const VkDeviceAddress ple_normed     = pf_work_pool_addr_ + 16ull * kMiB;
    const VkDeviceAddress gdn_qkv_z      = pf_work_pool_addr_ + 0ull;
    const VkDeviceAddress gdn_h          = pf_work_pool_addr_ + 12ull * kMiB;
    const VkDeviceAddress gdn_y_raw      = pf_work_pool_addr_ + 20ull * kMiB;
    const VkDeviceAddress gdn_y_out      = pf_work_pool_addr_ + 24ull * kMiB;
    const VkDeviceAddress gdn_ba         = pf_work_pool_addr_ + 30ull * kMiB;
    const VkDeviceAddress qsa_q_full     = pf_work_pool_addr_ + 0ull;
    const VkDeviceAddress qsa_k_cur      = pf_work_pool_addr_ + 8ull * kMiB;
    const VkDeviceAddress qsa_v_cur      = pf_work_pool_addr_ + 8ull * kMiB + 512ull * kKiB;
    const VkDeviceAddress qsa_q_cur      = pf_work_pool_addr_ + 9ull * kMiB;
    const VkDeviceAddress qsa_attn_out   = pf_work_pool_addr_ + 13ull * kMiB;
    const VkDeviceAddress qsa_idx_q_raw  = pf_work_pool_addr_ + 19ull * kMiB;
    const VkDeviceAddress qsa_idx_k_raw  = pf_work_pool_addr_ + 19ull * kMiB + 512ull * kKiB;
    const VkDeviceAddress qsa_idx_q_cur  = pf_work_pool_addr_ + 19ull * kMiB + 640ull * kKiB;
    const VkDeviceAddress qsa_idx_sel    = pf_work_pool_addr_ + 20ull * kMiB + 128ull * kKiB;
    const VkDeviceAddress qsa_idx_scores = pf_work_pool_addr_ + 20ull * kMiB + 640ull * kKiB;
    const VkDeviceAddress pf_sh_gate       = pf_work_pool_addr_ + kPfShGateOff;
    const VkDeviceAddress pf_sh_up         = pf_work_pool_addr_ + kPfShUpOff;
    const VkDeviceAddress pf_sh_out        = pf_work_pool_addr_ + kPfShOutOff;
    const VkDeviceAddress pf_sh_scalar     = pf_work_pool_addr_ + kPfShScalarOff;
    const VkDeviceAddress pf_router_logits = pf_work_pool_addr_ + kPfRouterOff;
    const VkDeviceAddress pf_gpu_moe_sum   = pf_work_pool_addr_ + kPfGpuMoeSumOff;
    const VkDeviceAddress pf_inject_addr   = pf_hc_down_addr_ + static_cast<uint64_t>(LR) * sizeof(float);

    const auto th0 = clk::now();
    float* init_r_dst = static_cast<float*>(rb_pf_init_R_.mapped);
    float* ple_dst    = static_cast<float*>(rb_pf_ple_emb_.mapped);
    for (uint32_t t = 0; t < B; ++t) {
        const int32_t tok_id = token_ids[t];
        dequantize_row(token_embd_->type, token_embd_->row_ptr(static_cast<uint64_t>(tok_id)), h_emb_.data(), N);
        float* r_row = init_r_dst + static_cast<size_t>(t) * D;
        for (uint32_t c = 0; c < HC; ++c) {
            std::memcpy(r_row + static_cast<size_t>(c) * N, h_emb_.data(), N * sizeof(float));
        }
        uint32_t ple_rows[32] = {};
        compute_ngram_rows_vk(tok_id, prev_tokens_, cfg_, ple_rows);
        float* p_row = ple_dst + static_cast<size_t>(t) * N;
        for (uint32_t h = 0; h < cfg_.ple_n_heads; ++h) {
            dequantize_row(
                ple_table_->type,
                ple_table_->row_ptr(ple_rows[h]),
                p_row + static_cast<size_t>(h) * cfg_.ple_head_dim,
                cfg_.ple_head_dim);
        }
        prev_tokens_[0] = prev_tokens_[1];
        prev_tokens_[1] = tok_id;
        if (t < 3u) {
            verify_prev_tokens_[t][0] = prev_tokens_[0];
            verify_prev_tokens_[t][1] = prev_tokens_[1];
        }
    }
    verify_last_B_ = B;
    const double host_embed_ms = std::chrono::duration<double, std::milli>(clk::now() - th0).count();

    VkCommandBuffer cmd_a = cmd_state_->cmd_a;
    TimestampQueryPool& tpool = cmd_state_->tpool;
    struct QuerySpan { uint32_t q0 = 0; uint32_t q1 = 0; uint8_t kind = 0; };
    QuerySpan q_spans[160];
    uint32_t n_spans = 0;
    uint32_t q_cur = 0;

    const uint32_t slots_per_layer = expert_cache_->slots_per_layer();
    const uint32_t chosen_tok_stride = cfg_.n_trunk_layers * 8u;

    vk_check(vkResetCommandBuffer(cmd_a, 0), "vkResetCommandBuffer(forward_verify)");
    {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd_a, &cbbi), "vkBeginCommandBuffer(forward_verify)");
    }

    const bool emit_ts = (profile_timestamps_ || trace);
    DenseProfiler prof{};
    if (emit_ts) {
        prof.tpool = &tpool;
        prof.spans.reserve(1024);
        active_prof_ = &prof;
    }
    uint32_t prev_q = 0;
    if (emit_ts) {
        tpool.reset(cmd_a, 0, emit_ts ? 2048u : 140u);
        prev_q = q_cur++;
        tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, prev_q);
    }

    for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
        const VkLayerWeights& lw = layers_[l];
        const VkLayerState& st = states_[l];

        if (l == 0) {
            VkBufferCopy copy_r{};
            copy_r.srcOffset = rb_pf_init_R_.buffer_offset;
            copy_r.dstOffset = pf_R_buf_off_;
            copy_r.size      = static_cast<uint64_t>(B) * D * sizeof(float);
            vkCmdCopyBuffer(cmd_a, rb_pf_init_R_.buffer, pf_R_buf_, 1, &copy_r);
            ctx_->cmd_barrier_transfer_to_compute(cmd_a);
        } else {
            cmd_split_moe_merge_batch(cmd_a, B, true, false);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
            const VkDeviceAddress next_norm =
                lw.has_ple ? lw.ple_norm_query.addr : lw.hc_attn_norm.addr;
            const VkDeviceAddress next_y =
                lw.has_ple ? pf_hc_gate_raw_addr_ : pf_xn_addr_;
            cmd_hc_write_rms_norm_batch(cmd_a, B, pf_R_addr_, pf_block_out_addr_, pf_inject_addr,
                                        next_norm, next_y, LR + HC);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
        }

        if (lw.has_ple) {
            cmd_gemv_multi(cmd_a, lw.ple_key,   N, D, rb_pf_ple_emb_.addr, ple_key_raw,    B, N, D);
            cmd_gemv_multi(cmd_a, lw.ple_value, N, N, rb_pf_ple_emb_.addr, pf_mixed_addr_, B, N, N);

            if (l == 0u) {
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
            }
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            RmsNormPC rnk{};
            rnk.x_ptr = ple_key_raw;
            rnk.w_ptr = lw.ple_norm_key.addr;
            rnk.y_ptr = pf_xn_addr_;
            rnk.cols = N;
            rnk.groups = HC;
            rnk.eps = cfg_.rms_eps;
            rnk.shared_weight = 0u;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.rms_norm.pipeline);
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
            if (d_verify_row_snap_.buffer != VK_NULL_HANDLE) {
                p1.hist_snap_ptr    = d_verify_row_snap_.addr + ple_hist_snap_off_;
                p1.hist_snap_stride = verify_snap_stride_;
            }
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.ple_layer1.pipeline);
            vkCmdPushConstants(cmd_a, pipes_.ple_layer1.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p1), &p1);
            vkCmdDispatch(cmd_a, div_ceil(D, 128u), 1, 1);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
        }

        cmd_hc_read_batch_gemv(cmd_a, B, pf_R_addr_, lw.hc_attn_norm, lw.hc_attn_down_inject,
                               lw.hc_attn_up, true, pf_mixed_addr_,
                               !lw.has_ple && (l > 0u));

        if (lw.is_recurrent) {
            cmd_gemv_multi(cmd_a, lw.attn_qkv_gate, N, cfg_.ssm_conv_channels + cfg_.ssm_inner,
                           pf_mixed_addr_, gdn_qkv_z, B, N, cfg_.ssm_conv_channels + cfg_.ssm_inner);
            cmd_gemv_multi(cmd_a, lw.ssm_beta_alpha, N, 2u * cfg_.ssm_v_heads,
                           pf_mixed_addr_, gdn_ba, B, N, 2u * cfg_.ssm_v_heads);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            const uint32_t pq_gdn0 = active_prof_ ? active_prof_->mark(cmd_a) : 0u;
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
            gp.snap_ptr = (d_verify_row_snap_.buffer != VK_NULL_HANDLE)
                              ? (d_verify_row_snap_.addr + st.snap_conv_off)
                              : 0ull;
            gp.snap_stride = verify_snap_stride_;
            vkCmdPushConstants(cmd_a, pipes_.gdn_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
            vkCmdDispatch(cmd_a, cfg_.ssm_conv_channels / 128u, 1, 1);
            if (active_prof_) active_prof_->add(pq_gdn0, active_prof_->mark(cmd_a), DenseProfKind::GDN);

            const uint32_t pq_gdn1 = active_prof_ ? active_prof_->mark(cmd_a) : 0u;
            gp.mode = 1u;
            gp.snap_ptr = (d_verify_row_snap_.buffer != VK_NULL_HANDLE)
                              ? (d_verify_row_snap_.addr + st.snap_S_off)
                              : 0ull;
            vkCmdPushConstants(cmd_a, pipes_.gdn_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
            vkCmdDispatch(cmd_a, cfg_.ssm_v_heads, 4, 1);
            if (active_prof_) active_prof_->add(pq_gdn1, active_prof_->mark(cmd_a), DenseProfKind::GDN_Scan);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            const uint32_t pq_gdn3 = active_prof_ ? active_prof_->mark(cmd_a) : 0u;
            gp.mode = 3u;
            gp.snap_ptr = 0ull;
            gp.snap_stride = 0ull;
            vkCmdPushConstants(cmd_a, pipes_.gdn_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
            vkCmdDispatch(cmd_a, cfg_.ssm_v_heads, B, 1);
            if (active_prof_) active_prof_->add(pq_gdn3, active_prof_->mark(cmd_a), DenseProfKind::GDN_Norm);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            cmd_gemv_multi(cmd_a, lw.ssm_out, cfg_.ssm_inner, N, gdn_y_out, pf_block_out_addr_, B, cfg_.ssm_inner, N);
        } else {
            cmd_gemv_multi(cmd_a, lw.attn_q,         N, cfg_.n_head * 2u * cfg_.head_dim,
                           pf_mixed_addr_, qsa_q_full, B, N, cfg_.n_head * 2u * cfg_.head_dim);
            if (lw.attn_k.type == GgmlType::BF16 && lw.attn_v.type == GgmlType::BF16 &&
                lw.indexer_q_proj.type == GgmlType::BF16 && lw.indexer_k_proj.type == GgmlType::BF16) {
                const uint32_t n0 = cfg_.n_head_kv * cfg_.head_dim;
                const uint32_t n1 = cfg_.n_head_kv * cfg_.v_head_dim;
                const uint32_t n2 = cfg_.idx_n_head * cfg_.idx_dim;
                const uint32_t n3 = cfg_.idx_dim;
                Bf16GemvPack4PC bpc{};
                bpc.a0_ptr = lw.attn_k.addr;
                bpc.a1_ptr = lw.attn_v.addr;
                bpc.a2_ptr = lw.indexer_q_proj.addr;
                bpc.a3_ptr = lw.indexer_k_proj.addr;
                bpc.y0_ptr = qsa_k_cur;
                bpc.y1_ptr = qsa_v_cur;
                bpc.y2_ptr = qsa_idx_q_raw;
                bpc.y3_ptr = qsa_idx_k_raw;
                bpc.x_ptr  = pf_mixed_addr_;
                bpc.K = N;
                bpc.N0 = n0;
                bpc.N1 = n1;
                bpc.N2 = n2;
                bpc.N3 = n3;
                bpc.batch_m = B;
                bpc.in_stride = N;
                const uint32_t pq_b4 = active_prof_ ? active_prof_->mark(cmd_a) : 0u;
                const ComputePipeline& bpipe =
                    (B <= 1u) ? pipes_.bf16_gemv_pack4 :
                    (B == 2u) ? pipes_.bf16_gemv_pack4_m2 :
                    (B == 3u) ? pipes_.bf16_gemv_pack4_m3 :
                    (B == 4u) ? pipes_.bf16_gemv_pack4_m4 :
                                pipes_.bf16_gemv_pack4_multi;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, bpipe.pipeline);
                vkCmdPushConstants(cmd_a, bpipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
                vkCmdDispatch(cmd_a, div_ceil(n0 + n1 + n2 + n3, 4u), 1, 1);
                if (active_prof_) active_prof_->add(pq_b4, active_prof_->mark(cmd_a), DenseProfKind::BF16);
            } else {
                cmd_gemv_multi(cmd_a, lw.attn_k,         N, cfg_.n_head_kv * cfg_.head_dim,
                               pf_mixed_addr_, qsa_k_cur, B, N, cfg_.n_head_kv * cfg_.head_dim);
                cmd_gemv_multi(cmd_a, lw.attn_v,         N, cfg_.n_head_kv * cfg_.v_head_dim,
                               pf_mixed_addr_, qsa_v_cur, B, N, cfg_.n_head_kv * cfg_.v_head_dim);
                cmd_gemv_multi(cmd_a, lw.indexer_q_proj, N, cfg_.idx_n_head * cfg_.idx_dim,
                               pf_mixed_addr_, qsa_idx_q_raw, B, N, cfg_.idx_n_head * cfg_.idx_dim);
                cmd_gemv_multi(cmd_a, lw.indexer_k_proj, N, cfg_.idx_dim,
                               pf_mixed_addr_, qsa_idx_k_raw, B, N, cfg_.idx_dim);
            }
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            const uint32_t pq_qsa0 = active_prof_ ? active_prof_->mark(cmd_a) : 0u;
            QsaPrefillPC qp{};
            QsaPrefillInt4PC qp4{};
            if (!vf_is_int4) {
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
            } else {
                // Tentative verify tokens go strictly into FP16 ring tail (ZERO encode before accept).
                qp4.q_full_ptr        = qsa_q_full;
                qp4.k_cur_ptr         = qsa_k_cur;
                qp4.v_cur_ptr         = qsa_v_cur;
                qp4.q_norm_ptr        = lw.attn_q_norm.addr;
                qp4.k_norm_ptr        = lw.attn_k_norm.addr;
                qp4.q_cur_ptr         = qsa_q_cur;
                qp4.page_table_ptr    = st.rb_kv_page_table.addr;
                qp4.k_tail_ptr        = st.k_tail.addr;
                qp4.v_tail_ptr        = st.v_tail.addr;
                qp4.rope_inv_freq_ptr = d_rope_inv_freq_.addr;
                qp4.sel_blocks_ptr    = qsa_idx_sel;
                qp4.attn_out_ptr      = qsa_attn_out;
                qp4.pos               = pos0;
                qp4.n_tok             = B;
                qp4.committed_q_len   = committed_q_len_;
                qp4.mode              = 0u;
                qp4.use_sparse        = 0u;
                qp4.v_chunk_size      = (kv_mode_ == KvCacheMode::Int4Kc64Vc32) ? 32u : 64u;
                qp4.write_tail_start  = pos0;
                qp4.eps               = cfg_.rms_eps;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_prefill_int4.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.qsa_prefill_int4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp4), &qp4);
                vkCmdDispatch(cmd_a, cfg_.n_head + cfg_.n_head_kv, B, 1);
            }

            const uint32_t idx_max_blocks = std::min<uint32_t>(
                kKvMaxPages * (kKvPageTokens / cfg_.idx_block),
                div_ceil(max_seq_len_, cfg_.idx_block));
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
            ip.max_blocks        = idx_max_blocks;
            ip.mode              = 3u;
            ip.eps               = cfg_.rms_eps;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_index.pipeline);
            vkCmdPushConstants(cmd_a, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
            vkCmdDispatch(cmd_a, cfg_.idx_n_head, B, 1);

            ip.mode = 4u;
            if (d_verify_row_snap_.buffer != VK_NULL_HANDLE) {
                ip.tail_snap_ptr    = d_verify_row_snap_.addr + st.snap_idx_tail_off;
                ip.tail_snap_stride = verify_snap_stride_;
            }
            vkCmdPushConstants(cmd_a, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
            vkCmdDispatch(cmd_a, 1, 1, 1);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            ip.tail_snap_ptr = 0ull;
            ip.tail_snap_stride = 0ull;

            const uint32_t max_n_bid = (pos0 + B) >> 2u;
            const bool use_sparse = (max_n_bid > kMaxSparseBlocks);
            if (use_sparse) {
                ip.mode = 1u;
                vkCmdPushConstants(cmd_a, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                vkCmdDispatch(cmd_a, div_ceil(max_n_bid, 32u), B, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);

                ip.mode = 2u;
                vkCmdPushConstants(cmd_a, pipes_.qsa_index.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ip), &ip);
                vkCmdDispatch(cmd_a, B, 1, 1);
                ctx_->cmd_barrier_compute_to_compute(cmd_a);
            }

            if (!vf_is_int4) {
                qp.mode = 1u;
                qp.use_sparse = use_sparse ? 1u : 0u;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_prefill.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.qsa_prefill.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp), &qp);
                vkCmdDispatch(cmd_a, cfg_.n_head, B, 1);
            } else {
                qp4.mode = 1u;
                qp4.use_sparse = use_sparse ? 1u : 0u;
                vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_prefill_int4.pipeline);
                vkCmdPushConstants(cmd_a, pipes_.qsa_prefill_int4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp4), &qp4);
                vkCmdDispatch(cmd_a, cfg_.n_head, B, 1);
            }
            if (active_prof_) active_prof_->add(pq_qsa0, active_prof_->mark(cmd_a), DenseProfKind::QSA);
            ctx_->cmd_barrier_compute_to_compute(cmd_a);

            cmd_gemv_multi(cmd_a, lw.attn_output, cfg_.n_head * cfg_.v_head_dim, N,
                           qsa_attn_out, pf_block_out_addr_, B, cfg_.n_head * cfg_.v_head_dim, N);
        }

        ctx_->cmd_barrier_compute_to_compute(cmd_a);
        cmd_hc_write_rms_norm_batch(cmd_a, B, pf_R_addr_, pf_block_out_addr_, pf_inject_addr,
                                    lw.hc_ffn_norm.addr, pf_xn_addr_, LR + HC);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        cmd_hc_read_batch_gemv(cmd_a, B, pf_R_addr_, lw.hc_ffn_norm, lw.hc_ffn_down_inject,
                               lw.hc_ffn_up, true, pf_mixed_addr_, true);

        if (lw.ffn_gate_inp.type == GgmlType::F32 && lw.ffn_gate_inp_shexp.type == GgmlType::F32) {
            const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd_a) : 0u;
            F32GemvPack2PC fpc{};
            fpc.a0_ptr = lw.ffn_gate_inp.addr;
            fpc.a1_ptr = lw.ffn_gate_inp_shexp.addr;
            fpc.y0_ptr = pf_router_logits;
            fpc.y1_ptr = pf_sh_scalar;
            fpc.x_ptr  = pf_mixed_addr_;
            fpc.K = N;
            fpc.N0 = cfg_.n_expert;
            fpc.N1 = 1u;
            fpc.batch_m = B;
            fpc.in_stride = N;
            const ComputePipeline& fpipe =
                (B <= 1u) ? pipes_.f32_gemv_pack2 :
                (B == 2u) ? pipes_.f32_gemv_pack2_m2 :
                (B == 3u) ? pipes_.f32_gemv_pack2_m3 :
                (B == 4u) ? pipes_.f32_gemv_pack2_m4 :
                            pipes_.f32_gemv_pack2_multi;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, fpipe.pipeline);
            vkCmdPushConstants(cmd_a, fpipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            vkCmdDispatch(cmd_a, div_ceil(cfg_.n_expert + 1u, 4u), 1, 1);
            if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd_a), DenseProfKind::F32);
        } else {
            cmd_gemv_multi(cmd_a, lw.ffn_gate_inp,       N, cfg_.n_expert,   pf_mixed_addr_, pf_router_logits, B, N, cfg_.n_expert);
            cmd_gemv_multi(cmd_a, lw.ffn_gate_inp_shexp, N, 1u,              pf_mixed_addr_, pf_sh_scalar,     B, N, 1u);
        }
        const bool fused_shexp =
            (lw.ffn_gate_shexp.type == GgmlType::Q8_0 && lw.ffn_up_shexp.type == GgmlType::Q8_0 && (N & 31u) == 0u);
        if (fused_shexp) {
            const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd_a) : 0u;
            Q8GateUpSiluPC qpc{};
            qpc.a_gate_ptr = lw.ffn_gate_shexp.addr;
            qpc.a_up_ptr   = lw.ffn_up_shexp.addr;
            qpc.x_ptr      = pf_mixed_addr_;
            qpc.y_ptr      = pf_sh_gate;
            qpc.K          = N;
            qpc.N          = cfg_.n_ff_shexp;
            qpc.batch_m    = B;
            qpc.in_stride  = N;
            qpc.out_stride = cfg_.n_ff_shexp;
            const ComputePipeline& qpipe =
                (B <= 1u) ? pipes_.q8_0_gate_up_silu :
                (B == 2u) ? pipes_.q8_0_gate_up_silu_m2 :
                (B == 3u) ? pipes_.q8_0_gate_up_silu_m3 :
                (B == 4u) ? pipes_.q8_0_gate_up_silu_m4 :
                            pipes_.q8_0_gate_up_silu_multi;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, qpipe.pipeline);
            vkCmdPushConstants(cmd_a, qpipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
            vkCmdDispatch(cmd_a, div_ceil(cfg_.n_ff_shexp, 4u), 1, 1);
            if (active_prof_) active_prof_->add(pq0, active_prof_->mark(cmd_a), DenseProfKind::Q8_0);
        } else {
            cmd_gemv_multi(cmd_a, lw.ffn_gate_shexp,     N, cfg_.n_ff_shexp, pf_mixed_addr_, pf_sh_gate,       B, N, cfg_.n_ff_shexp);
            cmd_gemv_multi(cmd_a, lw.ffn_up_shexp,       N, cfg_.n_ff_shexp, pf_mixed_addr_, pf_sh_up,         B, N, cfg_.n_ff_shexp);
        }
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        const uint32_t pq_rs0 = active_prof_ ? active_prof_->mark(cmd_a) : 0u;
        SoftmaxTopK8PC stpc{};
        stpc.logits_ptr     = pf_router_logits;
        stpc.router_out_ptr = d_verify_router_out_.addr;
        stpc.cache_map_ptr  = 0;
        stpc.layer_meta_ptr = 0;
        stpc.moe_table_ptr  = 0;
        stpc.mixed_dev_ptr  = pf_mixed_addr_;
        stpc.mixed_hc_ptr   = 0;
        stpc.n_expert       = cfg_.n_expert;
        stpc.k_used         = cfg_.n_expert_used;
        stpc.hidden_n       = N;
        stpc.flags          = 1u;
        vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.softmax_topk8.pipeline);
        vkCmdPushConstants(cmd_a, pipes_.softmax_topk8.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(stpc), &stpc);
        vkCmdDispatch(cmd_a, B, 1, 1);

        if (!fused_shexp) {
            SiluMulPC sm0{};
            sm0.a_ptr   = pf_sh_gate;
            sm0.b_ptr   = pf_sh_up;
            sm0.out_ptr = pf_sh_gate;
            sm0.N       = cfg_.n_ff_shexp;
            sm0.mode    = 0u;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.silu_mul.pipeline);
            vkCmdPushConstants(cmd_a, pipes_.silu_mul.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sm0), &sm0);
            vkCmdDispatch(cmd_a, div_ceil(cfg_.n_ff_shexp, 128u), B, 1);
        }
        if (active_prof_) active_prof_->add(pq_rs0, active_prof_->mark(cmd_a), DenseProfKind::RouterSiLU);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        const uint32_t l_slots = expert_cache_->layer_slots(l);
        const VkDeviceAddress vtbl_addr = d_verify_moe_table_.addr + static_cast<uint64_t>(l) * sizeof(VerifyMoeTable);
        VerifyGroupPC vgpc{};
        vgpc.router_out_ptr    = d_verify_router_out_.addr;
        vgpc.cache_map_ptr     = (l_slots > 0)
                                     ? (rb_cache_map_.addr + static_cast<uint64_t>(l) * 256ull * sizeof(int32_t))
                                     : 0ull;
        vgpc.slot_bda_ptr      = (l_slots > 0) ? rb_slot_bda_table_.addr : 0ull;
        vgpc.host_bda_ptr      = d_host_expert_bda_.addr + static_cast<uint64_t>(l) * 256ull * sizeof(HostExpertBda);
        vgpc.layer_meta_ptr    = rb_layer_cache_meta_.addr + static_cast<uint64_t>(l) * sizeof(LayerCacheMeta);
        vgpc.verify_table_ptr  = vtbl_addr;
        vgpc.chosen_out_ptr    = hc_verify_chosen_.addr + static_cast<uint64_t>(l) * 8ull * sizeof(uint32_t);
        vgpc.B                 = B;
        vgpc.k_used            = cfg_.n_expert_used;
        vgpc.slot_base_idx     = expert_cache_->layer_slot_base(l);
        vgpc.chosen_tok_stride = chosen_tok_stride;
        vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.verify_moe_group.pipeline);
        vkCmdPushConstants(cmd_a, pipes_.verify_moe_group.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(vgpc), &vgpc);
        vkCmdDispatch(cmd_a, 1, 1, 1);
        cmd_gemv_multi(cmd_a, lw.ffn_down_shexp, cfg_.n_ff_shexp, N, pf_sh_gate, pf_sh_out, B, cfg_.n_ff_shexp, N);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        uint32_t dq1 = 0;
        if (emit_ts) {
            dq1 = q_cur++;
            tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dq1);
            q_spans[n_spans++] = {prev_q, dq1, 0u};
        }

        // Grouped MoE pass (SPEC_MULTI_ROW=1, mode 3 gate+up+silu, mode 4 down+reduce)
        const ComputePipeline& pipe_gu = moe_pipeline_multi_for(lw.ffn_gate_exps->type);
        IqMoePC pc1{};
        pc1.a_ptr     = vtbl_addr;
        pc1.x_ptr     = pf_mixed_addr_;
        pc1.y_ptr     = d_verify_moe_inter_.addr;
        pc1.grid_ptr  = iq_luts_.grid_for(lw.ffn_gate_exps->type);
        pc1.signs_ptr = iq_luts_.ksigns_iq2xs;
        pc1.K         = N;
        pc1.N         = FFN;
        pc1.mode      = 3u;
        pc1.n_experts = 32u;
        vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gu.pipeline);
        vkCmdPushConstants(cmd_a, pipe_gu.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
        vkCmdDispatch(cmd_a, div_ceil(FFN, 4u), 32u, 1u);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        uint32_t mq_mid = 0;
        if (emit_ts) {
            mq_mid = q_cur++;
            tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq_mid);
            q_spans[n_spans++] = {dq1, mq_mid, 1u};
        }

        const ComputePipeline& pipe_dn = moe_pipeline_multi_for(lw.ffn_down_exps->type);
        IqMoePC pc2{};
        pc2.a_ptr     = vtbl_addr;
        pc2.x_ptr     = d_verify_moe_inter_.addr;
        pc2.y_ptr     = pf_gpu_moe_sum;
        pc2.grid_ptr  = iq_luts_.grid_for(lw.ffn_down_exps->type);
        pc2.signs_ptr = iq_luts_.ksigns_iq2xs;
        pc2.K         = FFN;
        pc2.N         = N;
        pc2.mode      = 4u;
        pc2.n_experts = 32u;
        vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_dn.pipeline);
        vkCmdPushConstants(cmd_a, pipe_dn.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
        vkCmdDispatch(cmd_a, div_ceil(N, 4u), 1u, 1u);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);

        if (emit_ts) {
            const uint32_t mq1 = q_cur++;
            tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mq1);
            q_spans[n_spans++] = {mq_mid, mq1, 2u};
            prev_q = mq1;
        }
    }

    cmd_split_moe_merge_batch(cmd_a, B, true, false);
    ctx_->cmd_barrier_compute_to_compute(cmd_a);

    const bool want_argmax_only =
        (row_argmax_out != nullptr) && (row_logits == nullptr) && (logits_out == nullptr) &&
        (d_draft_out_.buffer != VK_NULL_HANDLE) && (hc_draft_out_.buffer != VK_NULL_HANDLE);

    if (row_logits != nullptr || logits_out != nullptr || want_argmax_only) {
        cmd_hc_write_rms_norm_batch(cmd_a, B, pf_R_addr_, pf_block_out_addr_, pf_inject_addr,
                                    output_hc_norm_.addr, pf_xn_addr_, LR + HC);
        ctx_->cmd_barrier_compute_to_compute(cmd_a);
        cmd_hc_read_batch_gemv(cmd_a, B, pf_R_addr_, output_hc_norm_, output_hc_down_,
                               output_hc_up_, false, pf_mixed_addr_, true);
        cmd_gemv_multi(cmd_a, output_, N, cfg_.vocab_size, pf_mixed_addr_, pf_w_f16_addr_, B, N, cfg_.vocab_size);
        if (want_argmax_only) {
            ctx_->cmd_barrier_compute_to_compute(cmd_a);
            ArgmaxF32PC apc{};
            apc.logits_ptr  = pf_w_f16_addr_;
            apc.row_ids_bda = 0ull;
            apc.out_ptr     = d_draft_out_.addr;
            apc.scratch_ptr = (B <= 8u) ? cmd_state_->d_argmax_scratch.addr : 0ull;
            apc.N           = cfg_.vocab_size | 0x80000000u;
            apc.step_idx    = 0u;
            vkCmdBindPipeline(cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.argmax_f32.pipeline);
            vkCmdPushConstants(cmd_a, pipes_.argmax_f32.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(apc), &apc);
            vkCmdDispatch(cmd_a, (B <= 8u) ? 32u : 1u, B, 1u);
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
            vkCmdPipelineBarrier2(cmd_a, &dep);
        }
        if (want_argmax_only) {
            VkBufferCopy copy_am{};
            copy_am.srcOffset = d_draft_out_.buffer_offset;
            copy_am.dstOffset = hc_draft_out_.buffer_offset;
            copy_am.size = static_cast<uint64_t>(B) * sizeof(DraftStepResult);
            vkCmdCopyBuffer(cmd_a, d_draft_out_.buffer, hc_draft_out_.buffer, 1, &copy_am);
        } else {
            VkBufferCopy copy_lg{};
            copy_lg.srcOffset = pf_slab_.buffer_offset;
            copy_lg.dstOffset = hc_row_logits_.buffer_offset;
            copy_lg.size = static_cast<uint64_t>(B) * cfg_.vocab_size * sizeof(float);
            vkCmdCopyBuffer(cmd_a, pf_slab_.buffer, hc_row_logits_.buffer, 1, &copy_lg);
        }
        ctx_->cmd_barrier_transfer_to_host(cmd_a);
        ctx_->cmd_barrier_compute_to_host(cmd_a);
    } else {
        cmd_hc_write_batch(cmd_a, B, pf_R_addr_, pf_block_out_addr_, pf_inject_addr, LR + HC);
        ctx_->cmd_barrier_compute_to_host(cmd_a);
    }

    if (emit_ts) {
        const uint32_t fq1 = q_cur++;
        tpool.write(cmd_a, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, fq1);
        q_spans[n_spans++] = {prev_q, fq1, 0u};
    }
    vk_check(vkEndCommandBuffer(cmd_a), "vkEndCommandBuffer(forward_verify)");

    const auto tw0 = clk::now();
    const uint64_t done_a = ctx_->submit_compute_async(
        cmd_a,
        (pub_val > 0) ? ctx_->transfer_timeline_sem() : VK_NULL_HANDLE,
        pub_val,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    ctx_->wait_compute(done_a);
    const double gpu_wall_ms = std::chrono::duration<double, std::milli>(clk::now() - tw0).count();

    const auto* chosen_ptr = static_cast<const uint32_t*>(hc_verify_chosen_.mapped);
    uint32_t total_hits = 0;
    uint32_t total_misses = 0;
    uint32_t total_promos = 0;
    uint32_t unique_experts = 0;
    if (timings_out != nullptr) {
        for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
            uint64_t uniq_mask[4] = {};
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t* lp = chosen_ptr + static_cast<size_t>(b) * chosen_tok_stride + static_cast<size_t>(l) * 8u;
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint32_t e = lp[k];
                    if (e < 256u) {
                        const uint64_t bit = 1ull << (e & 63u);
                        uint64_t& w = uniq_mask[e >> 6u];
                        if ((w & bit) == 0ull) {
                            w |= bit;
                            ++unique_experts;
                        }
                    }
                }
            }
        }
    }
    for (uint32_t b = 0; b < B; ++b) {
        const TokenExpertStats es = expert_cache_->record_token_batch_and_promote(
            chosen_ptr + static_cast<size_t>(b) * chosen_tok_stride,
            cfg_.n_trunk_layers, done_a,
            expert_gate_views_, expert_up_views_, expert_down_views_);
        total_hits   += es.hits;
        total_misses += es.misses;
        total_promos += es.promotions;
    }

    if (want_argmax_only) {
        row_argmax_out->resize(B);
        const auto* res = static_cast<const DraftStepResult*>(hc_draft_out_.mapped);
        for (uint32_t rr = 0; rr < B; ++rr) {
            (*row_argmax_out)[rr] = static_cast<int32_t>(res[rr].token_id);
        }
    } else if (row_logits != nullptr) {
        row_logits->resize(B);
        const float* base = static_cast<const float*>(hc_row_logits_.mapped);
        for (uint32_t rr = 0; rr < B; ++rr) {
            (*row_logits)[rr].assign(base + static_cast<size_t>(rr) * cfg_.vocab_size,
                                     base + static_cast<size_t>(rr + 1u) * cfg_.vocab_size);
        }
        if (logits_out != nullptr) *logits_out = row_logits->back();
    } else if (logits_out != nullptr) {
        logits_out->resize(cfg_.vocab_size);
        const float* base = static_cast<const float*>(hc_row_logits_.mapped);
        std::memcpy(logits_out->data(), base + static_cast<size_t>(B - 1u) * cfg_.vocab_size,
                    static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }

    pos_ += B;
    pf_last_rows_ = B;

    active_prof_ = nullptr;
    if (emit_ts && !prof.spans.empty()) {
        const auto pticks = tpool.read_ticks(200, prof.next_q - 200u);
        double totals[static_cast<size_t>(DenseProfKind::Count)] = {};
        uint32_t counts[static_cast<size_t>(DenseProfKind::Count)] = {};
        for (const auto& sp : prof.spans) {
            const uint64_t t0 = pticks[sp.q0 - 200u];
            const uint64_t t1 = pticks[sp.q1 - 200u];
            if (t1 >= t0) {
                const size_t idx = static_cast<size_t>(sp.kind);
                const double ms = tpool.ticks_to_ms(t1 - t0);
                totals[idx] += ms;
                ++counts[idx];
                if (sp.kind == DenseProfKind::QSA_Dec) {
                    qsa_attn_ms_accum_ += ms;
                    ++qsa_attn_layer_calls_;
                }
            }
        }
        if (trace) {
            auto show = [&](DenseProfKind k, const char* lbl) {
                const size_t i = static_cast<size_t>(k);
                if (counts[i] > 0) std::printf(" %s=%.2f(%u)", lbl, totals[i], counts[i]);
            };
            std::printf("[verify-dense-profile pos=%u B=%u]", pos0, B);
            show(DenseProfKind::Q4_K, "Q4_K");
            show(DenseProfKind::Q5_K, "Q5_K");
            show(DenseProfKind::Q6_K_Trunk, "Q6_K_trunk");
            show(DenseProfKind::Q6_K_Head, "Q6_K_head");
            show(DenseProfKind::Q8_0, "Q8_0");
            show(DenseProfKind::BF16, "BF16");
            show(DenseProfKind::F32, "F32");
            show(DenseProfKind::IQ4_XS, "IQ4_XS");
            show(DenseProfKind::GDN, "GDN");
            show(DenseProfKind::GDN_Scan, "GDN_s");
            show(DenseProfKind::GDN_Norm, "GDN_n");
            show(DenseProfKind::QSA, "QSA");
            show(DenseProfKind::HC, "HC");
            show(DenseProfKind::HC_WriteRN, "HC_wrn");
            show(DenseProfKind::HC_Down, "HC_dn");
            show(DenseProfKind::HC_Up, "HC_up");
            show(DenseProfKind::RouterSiLU, "RouterSiLU");
            std::printf("\n");
        }
    }

    if (timings_out != nullptr) {
        double gpu_dense_ms = 0.0;
        double gpu_moe_gu_ms = 0.0;
        double gpu_moe_dn_ms = 0.0;
        if (emit_ts && q_cur > 0) {
            const auto ticks = tpool.read_ticks(0, q_cur);
            for (uint32_t s = 0; s < n_spans; ++s) {
                const uint64_t t0 = ticks[q_spans[s].q0];
                const uint64_t t1 = ticks[q_spans[s].q1];
                if (t1 >= t0) {
                    const double ms = tpool.ticks_to_ms(t1 - t0);
                    if (q_spans[s].kind == 1u) gpu_moe_gu_ms += ms;
                    else if (q_spans[s].kind == 2u) gpu_moe_dn_ms += ms;
                    else gpu_dense_ms += ms;
                }
            }
        }
        const double gpu_moe_ms = gpu_moe_gu_ms + gpu_moe_dn_ms;
        const double total_ms = std::chrono::duration<double, std::milli>(clk::now() - t_all0).count();
        timings_out->host_embed_ple_ms = host_embed_ms;
        timings_out->gpu_dense_ms      = gpu_dense_ms;
        timings_out->gpu_moe_ms        = gpu_moe_ms;
        timings_out->gpu_moe_gu_ms     = gpu_moe_gu_ms;
        timings_out->gpu_moe_dn_ms     = gpu_moe_dn_ms;
        timings_out->cpu_moe_ms        = 0.0;
        timings_out->sync_overhead_ms  = emit_ts
                                             ? std::max(0.0, total_ms - host_embed_ms - gpu_dense_ms - gpu_moe_ms)
                                             : std::max(0.0, total_ms - host_embed_ms - gpu_wall_ms);
        timings_out->total_ms          = total_ms;
        timings_out->tokens            = B;
        timings_out->chunks            = 1u;
        timings_out->moe_hits          = total_hits;
        timings_out->moe_misses        = total_misses;
        timings_out->moe_promotions    = total_promos;
        timings_out->unique_experts    = unique_experts;
    }
}

void VkQwen4Model::forward_prefill_rows(const std::vector<int32_t>& token_ids,
                                        std::vector<std::vector<float>>* row_logits,
                                        std::vector<float>* logits_out,
                                        VkPrefillTimings* timings_out,
                                        std::vector<int32_t>* row_argmax_out,
                                        bool trace) {
    if (token_ids.size() > kSpecMaxRows) {
        throw std::runtime_error("forward_prefill_rows: at most " + std::to_string(kSpecMaxRows) + " rows");
    }
    if (token_ids.size() >= 2u && token_ids.size() <= 4u &&
        moe_mode_ == MoeExecMode::HybridSplitCache &&
        expert_cache_ && expert_cache_->has_host_bda()) {
        forward_verify(token_ids, row_logits, logits_out, timings_out, row_argmax_out, trace);
        return;
    }
    std::vector<std::vector<float>> local_row_logits;
    std::vector<std::vector<float>>* eff_row_logits = row_logits;
    if (eff_row_logits == nullptr && row_argmax_out != nullptr) {
        eff_row_logits = &local_row_logits;
    }
    forward_prefill(token_ids, true, logits_out, timings_out, trace, eff_row_logits, /*tentative_rows=*/true);
    if (row_argmax_out != nullptr && eff_row_logits != nullptr) {
        row_argmax_out->resize(eff_row_logits->size());
        for (size_t i = 0; i < eff_row_logits->size(); ++i) {
            const auto& v = (*eff_row_logits)[i];
            int32_t best = 0;
            float bv = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < v.size(); ++j) {
                if (v[j] > bv) { bv = v[j]; best = static_cast<int32_t>(j); }
            }
            (*row_argmax_out)[i] = best;
        }
    }
}

void VkQwen4Model::set_draft_vocab(const std::vector<int32_t>& token_ids) {
    if (token_ids.empty()) {
        draft_vocab_host_.clear();
        draft_vocab_count_ = 0;
        return;
    }
    std::vector<uint32_t> clean_ids;
    clean_ids.reserve(token_ids.size());
    for (int32_t id : token_ids) {
        if (id >= 0 && static_cast<uint32_t>(id) < cfg_.vocab_size) {
            clean_ids.push_back(static_cast<uint32_t>(id));
        }
    }
    if (clean_ids.empty()) {
        draft_vocab_host_.clear();
        draft_vocab_count_ = 0;
        return;
    }
    const uint64_t bytes = static_cast<uint64_t>(clean_ids.size()) * sizeof(uint32_t);
    if (d_draft_vocab_ids_.buffer == VK_NULL_HANDLE || d_draft_vocab_ids_.bytes < bytes) {
        d_draft_vocab_ids_ = alloc_->alloc(MemoryPoolKind::DeviceLocal, bytes, GgmlType::I32);
    }
    alloc_->upload_to_device(d_draft_vocab_ids_, clean_ids.data(), bytes);
    draft_vocab_count_ = static_cast<uint32_t>(clean_ids.size());
    draft_vocab_host_ = std::move(clean_ids);
}

void VkQwen4Model::record_mtp_step_body(
    VkCommandBuffer cmd,
    uint32_t step_idx,
    VkDeviceAddress tok_id_ptr,
    uint32_t fixed_tok_id,
    VkDeviceAddress seed_addr,
    bool compute_logits,
    bool use_draft_vocab,
    bool gpu_moe,
    uint32_t chosen_slot,
    TimestampQueryPool* tpool,
    uint32_t* q_cur_io,
    uint32_t* out_q_trunk0,
    uint32_t* out_q_moe0,
    uint32_t* out_q_moe1,
    uint32_t* out_q_lm0,
    uint32_t* out_q_end) {
    if (tpool != nullptr && q_cur_io != nullptr && out_q_trunk0 != nullptr) {
        *out_q_trunk0 = (*q_cur_io)++;
        tpool->write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, *out_q_trunk0);
    }
    const uint32_t N = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const uint32_t LR = cfg_.hc_lr;
    const VkLayerWeights& lw = layers_[mtp_layer_index_];
    const VkLayerState& st = states_[mtp_layer_index_];
    const int64_t pos = static_cast<int64_t>(mtp_pos_);
    const VkDeviceAddress inject_addr = d_hc_down_out_.addr + static_cast<uint64_t>(LR) * sizeof(float);

    if (host_embd_addr_ != 0 && token_embd_->type == GgmlType::BF16) {
        EmbLookupBf16PC epc{};
        epc.embd_ptr     = host_embd_addr_;
        epc.out_ptr      = d_mtp_x_.addr;
        epc.tok_id_ptr   = tok_id_ptr;
        epc.N            = N;
        epc.fixed_tok_id = fixed_tok_id;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.emb_lookup_bf16.pipeline);
        vkCmdPushConstants(cmd, pipes_.emb_lookup_bf16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(epc), &epc);
        vkCmdDispatch(cmd, div_ceil(N >> 1u, 128u), 1, 1);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    } else {
        dequantize_row(token_embd_->type, token_embd_->row_ptr(static_cast<uint64_t>(fixed_tok_id)),
                       h_emb_.data(), N);
        std::memcpy(rb_init_R_.mapped, h_emb_.data(), N * sizeof(float));
        VkBufferCopy c{};
        c.srcOffset = rb_init_R_.buffer_offset;
        c.dstOffset = d_mtp_x_.buffer_offset;
        c.size = static_cast<uint64_t>(N) * sizeof(float);
        vkCmdCopyBuffer(cmd, rb_init_R_.buffer, d_mtp_x_.buffer, 1, &c);
        ctx_->cmd_barrier_transfer_to_compute(cmd);
    }

    cmd_rms_norm(cmd, d_mtp_x_.addr, mtp_enorm_.addr, d_mtp_en_.addr, N, 1u, false);
    cmd_rms_norm(cmd, seed_addr, mtp_hnorm_.addr, d_xn_.addr, N, HC, false);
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
    cmd_gemv_multi(cmd, mtp_eh_proj_, 2u * N, N, d_mtp_cat_.addr, d_R_.addr, HC, 2u * N, N);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    cmd_hc_read(cmd, d_R_.addr, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                true, d_mixed_dev_.addr);
    ctx_->cmd_barrier_compute_to_compute(cmd);
    record_qsa_block(cmd, lw, st, pos, /*is_mtp=*/true, /*allow_int4_flush=*/false);
    ++mtp_pos_;
    ctx_->cmd_barrier_compute_to_compute(cmd);
    cmd_hc_write_rms_norm(cmd, d_R_.addr, d_block_out_.addr, inject_addr,
                          lw.hc_ffn_norm.addr, d_xn_.addr, 0u);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    cmd_hc_read(cmd, d_R_.addr, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                true, d_mixed_dev_.addr, true);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    if (lw.ffn_gate_inp.type == GgmlType::F32 && lw.ffn_gate_inp_shexp.type == GgmlType::F32) {
        F32GemvPack2PC fpc{};
        fpc.a0_ptr = lw.ffn_gate_inp.addr;
        fpc.a1_ptr = lw.ffn_gate_inp_shexp.addr;
        fpc.y0_ptr = d_router_logits_.addr;
        fpc.y1_ptr = d_sh_scalar_logit_.addr;
        fpc.x_ptr  = d_mixed_dev_.addr;
        fpc.K = N;
        fpc.N0 = cfg_.n_expert;
        fpc.N1 = 1u;
        fpc.batch_m = 1u;
        fpc.in_stride = N;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.f32_gemv_pack2.pipeline);
        vkCmdPushConstants(cmd, pipes_.f32_gemv_pack2.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
        vkCmdDispatch(cmd, div_ceil(cfg_.n_expert + 1u, 4u), 1, 1);
    } else {
        cmd_gemv(cmd, lw.ffn_gate_inp, N, cfg_.n_expert, d_mixed_dev_.addr, d_router_logits_.addr);
        cmd_gemv(cmd, lw.ffn_gate_inp_shexp, N, 1u, d_mixed_dev_.addr, d_sh_scalar_logit_.addr);
    }
    cmd_gemv(cmd, lw.ffn_gate_shexp, N, cfg_.n_ff_shexp, d_mixed_dev_.addr, d_sh_gate_.addr);
    cmd_gemv(cmd, lw.ffn_up_shexp, N, cfg_.n_ff_shexp, d_mixed_dev_.addr, d_sh_up_.addr);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    if (gpu_moe) {
        const uint32_t l = mtp_layer_index_;
        const uint32_t l_slots = expert_cache_->layer_slots(l);
        const VkDeviceAddress tbl_addr = d_moe_table_.addr + static_cast<uint64_t>(l) * sizeof(GpuMoeTable);
        SoftmaxTopK8PC stpc{};
        stpc.logits_ptr     = d_router_logits_.addr;
        stpc.router_out_ptr = 0;
        stpc.cache_map_ptr  = (l_slots > 0)
                                  ? (rb_cache_map_.addr + static_cast<uint64_t>(l) * 256ull * sizeof(int32_t))
                                  : 0ull;
        stpc.layer_meta_ptr = rb_layer_cache_meta_.addr + static_cast<uint64_t>(l) * sizeof(LayerCacheMeta);
        stpc.moe_table_ptr  = tbl_addr;
        stpc.mixed_dev_ptr  = d_mixed_dev_.addr;
        stpc.mixed_hc_ptr   = 0;
        stpc.slot_bda_ptr   = (l_slots > 0) ? rb_slot_bda_table_.addr : 0ull;
        stpc.host_bda_ptr   = d_host_expert_bda_.addr + static_cast<uint64_t>(l) * 256ull * sizeof(HostExpertBda);
        stpc.chosen_out_ptr = d_draft_chosen_.addr + static_cast<uint64_t>(chosen_slot) * 8ull * sizeof(uint32_t);
        stpc.n_expert       = cfg_.n_expert;
        stpc.k_used         = cfg_.n_expert_used;
        stpc.hidden_n       = N;
        stpc.flags          = 4u;
        stpc.slot_base_idx  = expert_cache_->layer_slot_base(l);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.softmax_topk8.pipeline);
        vkCmdPushConstants(cmd, pipes_.softmax_topk8.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(stpc), &stpc);
        vkCmdDispatch(cmd, 1, 1, 1);

        {
            SiluMulPC sm0{};
            sm0.a_ptr   = d_sh_gate_.addr;
            sm0.b_ptr   = d_sh_up_.addr;
            sm0.out_ptr = d_sh_gate_.addr;
            sm0.N       = cfg_.n_ff_shexp;
            sm0.mode    = 0u;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.silu_mul.pipeline);
            vkCmdPushConstants(cmd, pipes_.silu_mul.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sm0), &sm0);
            vkCmdDispatch(cmd, div_ceil(cfg_.n_ff_shexp, 128u), 1, 1);
            ctx_->cmd_barrier_compute_to_compute(cmd);
        }
        cmd_gemv(cmd, lw.ffn_down_shexp, cfg_.n_ff_shexp, N, d_sh_gate_.addr, d_sh_out_.addr);

        const ComputePipeline& pipe_gu = moe_pipeline_for(lw.ffn_gate_exps->type);
        if (tpool != nullptr && q_cur_io != nullptr && out_q_moe0 != nullptr) {
            *out_q_moe0 = (*q_cur_io)++;
            tpool->write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, *out_q_moe0);
        }
        IqMoePC pc1{};
        pc1.a_ptr     = tbl_addr;
        pc1.x_ptr     = d_mixed_dev_.addr;
        pc1.y_ptr     = d_moe_inter_.addr;
        pc1.grid_ptr  = iq_luts_.grid_for(lw.ffn_gate_exps->type);
        pc1.signs_ptr = iq_luts_.ksigns_iq2xs;
        pc1.K         = N;
        pc1.N         = cfg_.n_ff;
        pc1.mode      = 0u;
        pc1.n_experts = cfg_.n_expert_used;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gu.pipeline);
        vkCmdPushConstants(cmd, pipe_gu.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
        vkCmdDispatch(cmd, div_ceil(cfg_.n_ff, 4u), cfg_.n_expert_used, 1u);
        ctx_->cmd_barrier_compute_to_compute(cmd);

        const ComputePipeline& pipe_dn = moe_pipeline_for(lw.ffn_down_exps->type);
        IqMoePC pc2{};
        pc2.a_ptr     = tbl_addr;
        pc2.x_ptr     = d_moe_inter_.addr;
        pc2.y_ptr     = d_gpu_moe_sum_.addr;
        pc2.grid_ptr  = iq_luts_.grid_for(lw.ffn_down_exps->type);
        pc2.signs_ptr = iq_luts_.ksigns_iq2xs;
        pc2.K         = cfg_.n_ff;
        pc2.N         = N;
        pc2.mode      = 2u;
        pc2.n_experts = cfg_.n_expert_used;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_dn.pipeline);
        vkCmdPushConstants(cmd, pipe_dn.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
        vkCmdDispatch(cmd, div_ceil(N, 4u), 1u, 1u);
        ctx_->cmd_barrier_compute_to_compute(cmd);

        cmd_split_moe_merge(cmd, true, false);
        ctx_->cmd_barrier_compute_to_compute(cmd);
        if (tpool != nullptr && q_cur_io != nullptr && out_q_moe1 != nullptr) {
            *out_q_moe1 = (*q_cur_io)++;
            tpool->write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, *out_q_moe1);
        }

        if (compute_logits) {
            if (tpool != nullptr && q_cur_io != nullptr && out_q_lm0 != nullptr) {
                *out_q_lm0 = (*q_cur_io)++;
                tpool->write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, *out_q_lm0);
            }
            cmd_hc_write_rms_norm(cmd, d_R_.addr, d_block_out_.addr, inject_addr,
                                  mtp_hc_head_norm_.addr, d_xn_.addr, 0u);
            ctx_->cmd_barrier_compute_to_compute(cmd);
            cmd_hc_read(cmd, d_R_.addr, mtp_hc_head_norm_, mtp_hc_head_down_, mtp_hc_head_up_,
                        false, d_final_hidden_.addr, true);
            ctx_->cmd_barrier_compute_to_compute(cmd);
            const bool pruned = (use_draft_vocab && d_draft_vocab_ids_.buffer != VK_NULL_HANDLE && draft_vocab_count_ > 0u);
            const uint32_t out_n = pruned ? draft_vocab_count_ : cfg_.vocab_size;
            const VkDeviceAddress row_ids_bda = pruned ? d_draft_vocab_ids_.addr : 0ull;
            cmd_gemv(cmd, output_, N, out_n, d_final_hidden_.addr, d_logits_.addr, row_ids_bda);
            ctx_->cmd_barrier_compute_to_compute(cmd);

            ArgmaxF32PC apc{};
            apc.logits_ptr  = d_logits_.addr;
            apc.row_ids_bda = row_ids_bda;
            apc.out_ptr     = d_draft_out_.addr;
            apc.scratch_ptr = 0ull;
            apc.N           = out_n;
            apc.step_idx    = step_idx;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.argmax_f32.pipeline);
            vkCmdPushConstants(cmd, pipes_.argmax_f32.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(apc), &apc);
            vkCmdDispatch(cmd, 1, 1, 1);
            ctx_->cmd_barrier_compute_to_compute(cmd);
            if (tpool != nullptr && q_cur_io != nullptr && out_q_end != nullptr) {
                *out_q_end = (*q_cur_io)++;
                tpool->write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, *out_q_end);
            }
        } else {
            cmd_hc_write(cmd, d_R_.addr, d_block_out_.addr, inject_addr);
            ctx_->cmd_barrier_compute_to_compute(cmd);
            if (tpool != nullptr && q_cur_io != nullptr && out_q_end != nullptr) {
                *out_q_end = (*q_cur_io)++;
                tpool->write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, *out_q_end);
            }
        }
    } else if (!compute_logits) {
        ctx_->cmd_barrier_compute_to_compute(cmd);
    }
}

void VkQwen4Model::draft_mtp_steps(
    int32_t first_token_id,
    VkDeviceAddress first_seed_addr,
    uint32_t K,
    std::vector<int32_t>& draft_ids_out,
    std::vector<float>& draft_probs_out,
    double* draft_head_ms_out,
    bool force_cpu_fallback,
    int32_t copy_seed_prefill_row,
    bool snapshot_mtp_only) {
    if (!mtp_available()) throw std::runtime_error("VkQwen4Model: MTP head is not loaded");
    draft_ids_out.clear();
    draft_probs_out.clear();
    if (K == 0u) return;
    if (K > kSpecMaxRows) {
        throw std::runtime_error("draft_mtp_steps: K exceeds kSpecMaxRows");
    }
    if (kv_mode_ != KvCacheMode::Int8G8) {
        if (mtp_pos_ >= mtp_committed_q_len_ + kInt4ChunkTokens) {
            flush_committed_int4_chunks_sync(false, true);
        }
        assert_int4_tail_bound(mtp_pos_, mtp_committed_q_len_, K, "draft_mtp_steps");
    }
    ensure_kv_capacity(std::max(pos_, mtp_pos_ + K));

    const VkLayerWeights& lw = layers_[mtp_layer_index_];
    const bool gpu_mtp_ok = !force_cpu_fallback &&
                            (host_embd_addr_ != 0ull) &&
                            (moe_mode_ == MoeExecMode::HybridSplitCache) &&
                            expert_cache_ && expert_cache_->has_host_bda() &&
                            (lw.ffn_gate_exps->type == GgmlType::Q4_K) &&
                            (lw.ffn_down_exps->type == GgmlType::Q4_K);

    if (!gpu_mtp_ok) {
        if (copy_seed_prefill_row >= 0) {
            copy_prefill_row_to_seed(static_cast<uint32_t>(copy_seed_prefill_row));
        }
        std::vector<float> logits;
        int32_t cur = first_token_id;
        VkDeviceAddress seed = first_seed_addr;
        for (uint32_t k = 0; k < K; ++k) {
            forward_mtp_token(cur, seed, true, &logits, nullptr);
            if (snapshot_mtp_only && k == 0u) {
                if (K > 1u) {
                    snapshot_mtp_state();
                } else {
                    snap_pos_ = pos_;
                    snap_prev_tokens_[0] = prev_tokens_[0];
                    snap_prev_tokens_[1] = prev_tokens_[1];
                    snap_mtp_pos_ = mtp_pos_;
                    snap_committed_q_len_ = committed_q_len_;
                    snap_mtp_committed_q_len_ = mtp_committed_q_len_;
                }
            }
            int32_t best = 0;
            float bv = -std::numeric_limits<float>::infinity();
            double sum = 0.0;
            if (!draft_vocab_host_.empty()) {
                for (uint32_t r : draft_vocab_host_) {
                    const float v = logits[r];
                    if (v > bv) { bv = v; best = static_cast<int32_t>(r); }
                }
                for (uint32_t r : draft_vocab_host_) {
                    const float d = logits[r] - bv;
                    if (d > -16.0f) sum += std::exp(static_cast<double>(d));
                }
            } else {
                for (size_t i = 0; i < logits.size(); ++i) {
                    if (logits[i] > bv) { bv = logits[i]; best = static_cast<int32_t>(i); }
                }
                for (float v : logits) {
                    const float d = v - bv;
                    if (d > -16.0f) sum += std::exp(static_cast<double>(d));
                }
            }
            draft_ids_out.push_back(best);
            draft_probs_out.push_back(sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f);
            cur = best;
            copy_current_R_to_seed();
            seed = mtp_seed_addr();
        }
        return;
    }

    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    const uint64_t pub_val = expert_cache_->publish_completed_transfers();

    VkCommandBuffer cmd = cmd_state_->cmd_a;
    TimestampQueryPool& tpool = cmd_state_->tpool;
    const bool emit_ts = profile_timestamps_;
    uint32_t q_cur = 0;
    uint32_t qt0[kSpecMaxRows] = {}, qm0[kSpecMaxRows] = {}, qm1[kSpecMaxRows] = {}, qlm[kSpecMaxRows] = {}, qend[kSpecMaxRows] = {};
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(draft_mtp_steps)");
    {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(draft_mtp_steps)");
    }
    if (emit_ts) tpool.reset(cmd, 0, kSpecMaxRows * 6u);

    if (copy_seed_prefill_row >= 0) {
        VkBufferCopy c{};
        c.srcOffset = pf_R_buf_off_ + static_cast<uint64_t>(copy_seed_prefill_row) * cfg_.hc_dim * sizeof(float);
        c.dstOffset = rb_mtp_seed_.buffer_offset;
        c.size = static_cast<uint64_t>(cfg_.hc_dim) * sizeof(float);
        vkCmdCopyBuffer(cmd, pf_R_buf_, rb_mtp_seed_.buffer, 1, &c);
        ctx_->cmd_barrier_transfer_to_compute(cmd);
    }
    if (snapshot_mtp_only) {
        snap_pos_ = pos_;
        snap_prev_tokens_[0] = prev_tokens_[0];
        snap_prev_tokens_[1] = prev_tokens_[1];
        snap_committed_q_len_ = committed_q_len_;
        snap_mtp_committed_q_len_ = mtp_committed_q_len_;
    }

    for (uint32_t k = 0; k < K; ++k) {
        const VkDeviceAddress tok_ptr = (k == 0u)
            ? 0ull
            : (d_draft_out_.addr + static_cast<uint64_t>(k - 1u) * sizeof(DraftStepResult));
        const uint32_t fixed_id = (k == 0u) ? static_cast<uint32_t>(first_token_id) : 0u;
        const VkDeviceAddress seed = (k == 0u) ? first_seed_addr : d_R_.addr;
        record_mtp_step_body(cmd, k, tok_ptr, fixed_id, seed, /*compute_logits=*/true,
                             /*use_draft_vocab=*/true, /*gpu_moe=*/true, k,
                             emit_ts ? &tpool : nullptr, emit_ts ? &q_cur : nullptr,
                             &qt0[k], &qm0[k], &qm1[k], &qlm[k], &qend[k]);
        if (snapshot_mtp_only && k == 0u) {
            if (K > 1u) {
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
                bool copied_mtp = false;
                for (const auto& r : snap_regions_) {
                    if (!r.is_mtp) continue;
                    VkBufferCopy c{};
                    c.srcOffset = r.src->buffer_offset;
                    c.dstOffset = d_snap_.buffer_offset + r.offset;
                    c.size = r.bytes;
                    vkCmdCopyBuffer(cmd, r.src->buffer, d_snap_.buffer, 1, &c);
                    copied_mtp = true;
                }
                if (copied_mtp) {
                    ctx_->cmd_barrier_transfer_to_compute(cmd);
                }
            }
            snap_mtp_pos_ = mtp_pos_;
            snap_mtp_committed_q_len_ = mtp_committed_q_len_;
        }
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
    {
        VkBufferCopy c_out{d_draft_out_.buffer_offset, hc_draft_out_.buffer_offset,
                           static_cast<uint64_t>(K) * sizeof(DraftStepResult)};
        vkCmdCopyBuffer(cmd, d_draft_out_.buffer, hc_draft_out_.buffer, 1, &c_out);
        VkBufferCopy c_ch{d_draft_chosen_.buffer_offset, hc_draft_chosen_.buffer_offset,
                          static_cast<uint64_t>(K) * 8ull * sizeof(uint32_t)};
        vkCmdCopyBuffer(cmd, d_draft_chosen_.buffer, hc_draft_chosen_.buffer, 1, &c_ch);
    }
    ctx_->cmd_barrier_transfer_to_host(cmd);
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(draft_mtp_steps)");

    const uint64_t done = ctx_->submit_compute_async(
        cmd,
        (pub_val > 0) ? ctx_->transfer_timeline_sem() : VK_NULL_HANDLE,
        pub_val,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    ctx_->wait_compute(done);

    const auto* res = static_cast<const DraftStepResult*>(hc_draft_out_.mapped);
    draft_ids_out.reserve(K);
    draft_probs_out.reserve(K);
    for (uint32_t k = 0; k < K; ++k) {
        draft_ids_out.push_back(static_cast<int32_t>(res[k].token_id));
        draft_probs_out.push_back(res[k].prob);
    }

    uint32_t layer_ids[kSpecMaxRows];
    for (uint32_t k = 0; k < K; ++k) layer_ids[k] = mtp_layer_index_;
    const TokenExpertStats des = expert_cache_->record_layers_batch_and_promote(
        layer_ids,
        static_cast<const uint32_t*>(hc_draft_chosen_.mapped),
        K,
        done,
        expert_gate_views_,
        expert_up_views_,
        expert_down_views_);
    mtp_prof_.draft_tokens += K;
    mtp_prof_.blk40_hits   += des.hits;
    mtp_prof_.blk40_misses += des.misses;
    if (emit_ts && q_cur > 0) {
        const auto ticks = tpool.read_ticks(0, q_cur);
        for (uint32_t k = 0; k < K; ++k) {
            if (qlm[k] >= qt0[k]) mtp_prof_.draft_trunk_ms += tpool.ticks_to_ms(ticks[qlm[k]] - ticks[qt0[k]]);
            if (qm1[k] >= qm0[k]) mtp_prof_.draft_moe_ms   += tpool.ticks_to_ms(ticks[qm1[k]] - ticks[qm0[k]]);
            if (qend[k] >= qlm[k]) mtp_prof_.draft_lm_ms   += tpool.ticks_to_ms(ticks[qend[k]] - ticks[qlm[k]]);
        }
    }

    if (draft_head_ms_out != nullptr) {
        *draft_head_ms_out += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    }
}

void VkQwen4Model::catchup_mtp_batch(
    const int32_t* token_ids,
    const VkDeviceAddress* seed_addrs,
    uint32_t count,
    bool force_cpu_fallback,
    int32_t restore_verify_row_idx) {
    if (!mtp_available()) throw std::runtime_error("VkQwen4Model: MTP head is not loaded");
    if (count == 0u) return;

    const VkLayerWeights& lw = layers_[mtp_layer_index_];
    const bool gpu_mtp_ok = !force_cpu_fallback &&
                            (host_embd_addr_ != 0ull) &&
                            (moe_mode_ == MoeExecMode::HybridSplitCache) &&
                            expert_cache_ && expert_cache_->has_host_bda() &&
                            (lw.ffn_gate_exps->type == GgmlType::Q4_K) &&
                            (lw.ffn_down_exps->type == GgmlType::Q4_K);
    if (!gpu_mtp_ok) {
        if (restore_verify_row_idx >= 0) {
            restore_verify_row(static_cast<uint32_t>(restore_verify_row_idx));
        }
        for (uint32_t i = 0; i < count; ++i) {
            forward_mtp_token(token_ids[i], seed_addrs[i], false, nullptr);
        }
        return;
    }

    const uint64_t pub_val = expert_cache_->publish_completed_transfers();
    const bool is_int4 = (kv_mode_ != KvCacheMode::Int8G8);
    if (is_int4 && restore_verify_row_idx < 0) {
        flush_committed_int4_chunks_sync(true, true);
    }

    const bool emit_ts = profile_timestamps_;
    TimestampQueryPool& tpool = cmd_state_->tpool;
    uint32_t pos_idx = 0;
    while (pos_idx < count) {
        const uint32_t chunk = std::min<uint32_t>(kSpecMaxRows, count - pos_idx);
        const uint32_t expected_mtp_pos = (pos_idx == 0u && restore_verify_row_idx >= 0) ? snap_mtp_pos_ : mtp_pos_;
        ensure_kv_capacity(std::max(pos_, expected_mtp_pos + chunk));
        VkCommandBuffer cmd = cmd_state_->cmd_a;
        uint32_t q_cur = 0;
        uint32_t qr0 = 0, qr1 = 0;
        uint32_t qt0[kSpecMaxRows] = {}, qm0[kSpecMaxRows] = {}, qm1[kSpecMaxRows] = {}, qend[kSpecMaxRows] = {};
        vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(catchup_mtp_batch)");
        {
            VkCommandBufferBeginInfo cbbi{};
            cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(catchup_mtp_batch)");
        }
        if (emit_ts) tpool.reset(cmd, 0, kSpecMaxRows * 6u + 4u);
        if (pos_idx == 0u && restore_verify_row_idx >= 0) {
            if (emit_ts) { qr0 = q_cur++; tpool.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qr0); }
            const uint32_t row_idx = static_cast<uint32_t>(restore_verify_row_idx);
            const uint64_t row_off = static_cast<uint64_t>(row_idx) * verify_snap_stride_;
            for (const auto& r : snap_regions_) {
                VkBufferCopy c{};
                if (r.is_mtp) {
                    c.srcOffset = d_snap_.buffer_offset + r.offset;
                    c.dstOffset = r.src->buffer_offset;
                    c.size = r.bytes;
                    vkCmdCopyBuffer(cmd, d_snap_.buffer, r.src->buffer, 1, &c);
                } else {
                    c.srcOffset = d_verify_row_snap_.buffer_offset + row_off + r.offset;
                    c.dstOffset = r.src->buffer_offset;
                    c.size = r.bytes;
                    vkCmdCopyBuffer(cmd, d_verify_row_snap_.buffer, r.src->buffer, 1, &c);
                }
            }
            ctx_->cmd_barrier_transfer_to_compute(cmd);
            pos_ = snap_pos_ + row_idx + 1u;
            prev_tokens_[0] = verify_prev_tokens_[row_idx][0];
            prev_tokens_[1] = verify_prev_tokens_[row_idx][1];
            mtp_pos_ = snap_mtp_pos_;
            pf_last_rows_ = row_idx + 1u;
            if (is_int4) {
                committed_q_len_ = snap_committed_q_len_;
                mtp_committed_q_len_ = snap_mtp_committed_q_len_;
                if (kv_offload_) {
                    for (uint32_t li = 0; li < cfg_.n_trunk_layers; ++li) {
                        if (!layers_[li].is_recurrent) cmd_invalidate_int4_hot(cmd, states_[li], committed_q_len_ >> 2u);
                    }
                    cmd_invalidate_int4_hot(cmd, states_[mtp_layer_index_], mtp_committed_q_len_ >> 2u);
                    ctx_->cmd_barrier_compute_to_compute(cmd);
                }
                if (pos_ >= committed_q_len_ + kInt4ChunkTokens) {
                    const uint32_t tn = (pos_ - committed_q_len_) / kInt4ChunkTokens;
                    const uint32_t tch0 = committed_q_len_ / kInt4ChunkTokens;
                    for (uint32_t li = 0; li < cfg_.n_trunk_layers; ++li) {
                        if (!layers_[li].is_recurrent) cmd_encode_int4_chunks(cmd, states_[li], tch0, tn);
                    }
                    committed_q_len_ += tn * kInt4ChunkTokens;
                }
                if (mtp_pos_ >= mtp_committed_q_len_ + kInt4ChunkTokens) {
                    const uint32_t mn = (mtp_pos_ - mtp_committed_q_len_) / kInt4ChunkTokens;
                    cmd_encode_int4_chunks(cmd, states_[mtp_layer_index_],
                                           mtp_committed_q_len_ / kInt4ChunkTokens, mn);
                    mtp_committed_q_len_ += mn * kInt4ChunkTokens;
                }
            } else if (kv_offload_) {
                const uint32_t min_blk = pos_ >> 2u;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.kv_promote.pipeline);
                for (uint32_t li = 0; li < states_.size(); ++li) {
                    const auto& st = states_[li];
                    if (st.rb_kv_hot_desc.addr == 0ull) continue;
                    KvPromotePC pp{};
                    pp.hot_desc_ptr = st.rb_kv_hot_desc.addr;
                    pp.max_blocks   = kv_hot_max_blocks_;
                    pp.min_block    = (li >= cfg_.n_trunk_layers) ? (mtp_pos_ >> 2u) : min_blk;
                    pp.mode         = 1u;
                    pp.hot_blocks   = kv_hot_blocks_;
                    vkCmdPushConstants(cmd, pipes_.kv_promote.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
                    vkCmdDispatch(cmd, 1, 1, 1);
                }
                ctx_->cmd_barrier_compute_to_compute(cmd);
            }
            if (emit_ts) { qr1 = q_cur++; tpool.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qr1); }
        }
        if (is_int4) {
            assert_int4_tail_bound(mtp_pos_, mtp_committed_q_len_, chunk, "catchup_mtp_batch");
        }
        for (uint32_t i = 0; i < chunk; ++i) {
            record_mtp_step_body(cmd, i, 0ull, static_cast<uint32_t>(token_ids[pos_idx + i]),
                                 seed_addrs[pos_idx + i], /*compute_logits=*/false,
                                 /*use_draft_vocab=*/false, /*gpu_moe=*/true, i,
                                 emit_ts ? &tpool : nullptr, emit_ts ? &q_cur : nullptr,
                                 &qt0[i], &qm0[i], &qm1[i], nullptr, &qend[i]);
        }
        if (is_int4 && mtp_pos_ >= mtp_committed_q_len_ + kInt4ChunkTokens) {
            const uint32_t mn = (mtp_pos_ - mtp_committed_q_len_) / kInt4ChunkTokens;
            cmd_encode_int4_chunks(cmd, states_[mtp_layer_index_],
                                   mtp_committed_q_len_ / kInt4ChunkTokens, mn);
            mtp_committed_q_len_ += mn * kInt4ChunkTokens;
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
        {
            VkBufferCopy c_ch{d_draft_chosen_.buffer_offset, hc_draft_chosen_.buffer_offset,
                              static_cast<uint64_t>(chunk) * 8ull * sizeof(uint32_t)};
            vkCmdCopyBuffer(cmd, d_draft_chosen_.buffer, hc_draft_chosen_.buffer, 1, &c_ch);
        }
        ctx_->cmd_barrier_transfer_to_host(cmd);
        vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(catchup_mtp_batch)");

        const uint64_t done = ctx_->submit_compute_async(
            cmd,
            (pos_idx == 0u && pub_val > 0) ? ctx_->transfer_timeline_sem() : VK_NULL_HANDLE,
            (pos_idx == 0u) ? pub_val : 0ull,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        ctx_->wait_compute(done);

        uint32_t layer_ids[kSpecMaxRows];
        for (uint32_t i = 0; i < chunk; ++i) layer_ids[i] = mtp_layer_index_;
        const TokenExpertStats ces = expert_cache_->record_layers_batch_and_promote(
            layer_ids,
            static_cast<const uint32_t*>(hc_draft_chosen_.mapped),
            chunk,
            done,
            expert_gate_views_,
            expert_up_views_,
            expert_down_views_);
        mtp_prof_.catchup_tokens += chunk;
        mtp_prof_.blk40_hits     += ces.hits;
        mtp_prof_.blk40_misses   += ces.misses;
        if (emit_ts && q_cur > 0) {
            const auto ticks = tpool.read_ticks(0, q_cur);
            if (pos_idx == 0u && restore_verify_row_idx >= 0 && qr1 >= qr0) {
                mtp_prof_.catchup_restore_ms += tpool.ticks_to_ms(ticks[qr1] - ticks[qr0]);
            }
            for (uint32_t i = 0; i < chunk; ++i) {
                if (qend[i] >= qt0[i]) mtp_prof_.catchup_trunk_ms += tpool.ticks_to_ms(ticks[qend[i]] - ticks[qt0[i]]);
                if (qm1[i] >= qm0[i])  mtp_prof_.catchup_moe_ms   += tpool.ticks_to_ms(ticks[qm1[i]] - ticks[qm0[i]]);
            }
        }
        pos_idx += chunk;
    }
}

void VkQwen4Model::restore_mtp_snapshot() {
    if (snap_regions_.empty()) return;
    bool any = false;
    for (const auto& r : snap_regions_) {
        if (r.is_mtp) { any = true; break; }
    }
    if (!any) {
        mtp_pos_ = snap_mtp_pos_;
        if (kv_mode_ != KvCacheMode::Int8G8) {
            mtp_committed_q_len_ = snap_mtp_committed_q_len_;
            if (kv_offload_ && mtp_available()) {
                VkCommandBuffer cmd = cmd_state_->cmd_a;
                vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(restore_mtp_inv)");
                VkCommandBufferBeginInfo cbbi{};
                cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(restore_mtp_inv)");
                cmd_invalidate_int4_hot(cmd, states_[mtp_layer_index_], mtp_pos_ >> 2u);
                ctx_->cmd_barrier_compute_to_compute(cmd);
                vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(restore_mtp_inv)");
                ctx_->submit_and_wait(cmd);
            }
        }
        return;
    }
    VkCommandBuffer cmd = cmd_state_->cmd_a;
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(restore_mtp_snapshot)");
    {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(restore_mtp_snapshot)");
    }
    for (const auto& r : snap_regions_) {
        if (!r.is_mtp) continue;
        VkBufferCopy c{};
        c.srcOffset = d_snap_.buffer_offset + r.offset;
        c.dstOffset = r.src->buffer_offset;
        c.size = r.bytes;
        vkCmdCopyBuffer(cmd, d_snap_.buffer, r.src->buffer, 1, &c);
    }
    ctx_->cmd_barrier_transfer_to_compute(cmd);
    mtp_pos_ = snap_mtp_pos_;
    if (kv_mode_ != KvCacheMode::Int8G8) {
        mtp_committed_q_len_ = snap_mtp_committed_q_len_;
        if (kv_offload_ && mtp_available()) {
            cmd_invalidate_int4_hot(cmd, states_[mtp_layer_index_], mtp_committed_q_len_ >> 2u);
            ctx_->cmd_barrier_compute_to_compute(cmd);
        }
    }
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(restore_mtp_snapshot)");
    ctx_->submit_and_wait(cmd);
}

void VkQwen4Model::forward_mtp_token(int32_t token_id, VkDeviceAddress seed_addr,
                                    bool compute_logits, std::vector<float>* logits_out,
                                    VkForwardTimings* timings_out) {
    if (!mtp_available()) throw std::runtime_error("VkQwen4Model: MTP head is not loaded");
    if (kv_mode_ != KvCacheMode::Int8G8) {
        if (!compute_logits && mtp_pos_ >= mtp_committed_q_len_ + kInt4ChunkTokens) {
            flush_committed_int4_chunks_sync(false, true);
        }
        assert_int4_tail_bound(mtp_pos_, mtp_committed_q_len_, 1u, "forward_mtp_token");
    }
    ensure_kv_capacity(std::max(pos_, mtp_pos_ + 1u));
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
    cmd_gemv_multi(cmd, mtp_eh_proj_, 2u * N, N, d_mtp_cat_.addr, d_R_.addr, HC, 2u * N, N);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    cmd_hc_read(cmd, d_R_.addr, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                true, d_mixed_dev_.addr);
    ctx_->cmd_barrier_compute_to_compute(cmd);
    record_qsa_block(cmd, lw, st, pos, /*is_mtp=*/true, /*allow_int4_flush=*/!compute_logits);
    ctx_->cmd_barrier_compute_to_compute(cmd);
    cmd_hc_write_rms_norm(cmd, d_R_.addr, d_block_out_.addr, inject_addr,
                          lw.hc_ffn_norm.addr, d_xn_.addr, 0u);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    cmd_hc_read(cmd, d_R_.addr, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                true, d_mixed_dev_.addr, true);
    ctx_->cmd_barrier_compute_to_compute(cmd);

    if (lw.ffn_gate_inp.type == GgmlType::F32 && lw.ffn_gate_inp_shexp.type == GgmlType::F32) {
        F32GemvPack2PC fpc{};
        fpc.a0_ptr = lw.ffn_gate_inp.addr;
        fpc.a1_ptr = lw.ffn_gate_inp_shexp.addr;
        fpc.y0_ptr = d_router_logits_.addr;
        fpc.y1_ptr = d_sh_scalar_logit_.addr;
        fpc.x_ptr  = d_mixed_dev_.addr;
        fpc.K = N;
        fpc.N0 = cfg_.n_expert;
        fpc.N1 = 1u;
        fpc.batch_m = 1u;
        fpc.in_stride = N;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.f32_gemv_pack2.pipeline);
        vkCmdPushConstants(cmd, pipes_.f32_gemv_pack2.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
        vkCmdDispatch(cmd, div_ceil(cfg_.n_expert + 1u, 4u), 1, 1);
    } else {
        cmd_gemv(cmd, lw.ffn_gate_inp, N, cfg_.n_expert, d_mixed_dev_.addr, d_router_logits_.addr);
        cmd_gemv(cmd, lw.ffn_gate_inp_shexp, N, 1u, d_mixed_dev_.addr, d_sh_scalar_logit_.addr);
    }
    cmd_gemv(cmd, lw.ffn_gate_shexp, N, cfg_.n_ff_shexp, d_mixed_dev_.addr, d_sh_gate_.addr);
    cmd_gemv(cmd, lw.ffn_up_shexp, N, cfg_.n_ff_shexp, d_mixed_dev_.addr, d_sh_up_.addr);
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
    if (kv_mode_ != KvCacheMode::Int8G8 && !compute_logits && (mtp_pos_ & (kInt4ChunkTokens - 1u)) == 0u) {
        mtp_committed_q_len_ = mtp_pos_;
    }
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
    const uint32_t pq0 = active_prof_ ? active_prof_->mark(cmd) : 0u;
    const ComputePipeline& pipe = (batch_m > 1u) ? gemv_pipeline_multi_for(w.type, batch_m) : gemv_pipeline_for(w.type);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    if (w.type == GgmlType::Q6_K) {
        Q6KGemvPC pc{};
        pc.a_ptr = w.addr;
        pc.x_ptr = x_addr;
        pc.y_ptr = y_addr;
        pc.K = K;
        pc.N = N;
        pc.flags = 0u;
        pc.batch_m = batch_m;
        pc.in_stride = in_stride;
        pc.out_stride = out_stride;
        pc.row_ids_bda = 0ull;
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    } else {
        GemvPC pc{};
        pc.a_ptr = w.addr;
        pc.x_ptr = x_addr;
        pc.y_ptr = y_addr;
        pc.K = K;
        pc.N = N;
        pc.flags = 0u;
        pc.batch_m = batch_m;
        pc.in_stride = in_stride;
        pc.out_stride = out_stride;
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    }
    vkCmdDispatch(cmd, div_ceil(N, 4u), 1, 1);
    if (active_prof_) {
        const uint32_t pq1 = active_prof_->mark(cmd);
        DenseProfKind k = DenseProfKind::F32;
        switch (w.type) {
            case GgmlType::F32:    k = DenseProfKind::F32; break;
            case GgmlType::BF16:   k = DenseProfKind::BF16; break;
            case GgmlType::Q8_0:   k = DenseProfKind::Q8_0; break;
            case GgmlType::Q4_K:   k = DenseProfKind::Q4_K; break;
            case GgmlType::Q5_K:   k = DenseProfKind::Q5_K; break;
            case GgmlType::Q6_K:   k = (w.addr == output_.addr) ? DenseProfKind::Q6_K_Head : DenseProfKind::Q6_K_Trunk; break;
            case GgmlType::IQ4_XS: k = DenseProfKind::IQ4_XS; break;
            default: break;
        }
        active_prof_->add(pq0, pq1, k);
    }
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

void VkQwen4Model::snapshot_mtp_state() {
    if (snap_regions_.empty()) return;
    bool any = false;
    for (const auto& r : snap_regions_) {
        if (r.is_mtp) { any = true; break; }
    }
    if (any) {
        VkCommandBuffer cmd = cmd_state_->cmd_a;
        vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(snapshot_mtp)");
        {
            VkCommandBufferBeginInfo cbbi{};
            cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(snapshot_mtp)");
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
            if (!r.is_mtp) continue;
            VkBufferCopy c{};
            c.srcOffset = r.src->buffer_offset;
            c.dstOffset = d_snap_.buffer_offset + r.offset;
            c.size = r.bytes;
            vkCmdCopyBuffer(cmd, r.src->buffer, d_snap_.buffer, 1, &c);
        }
        vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(snapshot_mtp)");
        ctx_->submit_and_wait(cmd);
    }
    snap_pos_ = pos_;
    snap_prev_tokens_[0] = prev_tokens_[0];
    snap_prev_tokens_[1] = prev_tokens_[1];
    snap_mtp_pos_ = mtp_pos_;
    snap_committed_q_len_ = committed_q_len_;
    snap_mtp_committed_q_len_ = mtp_committed_q_len_;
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
    snap_committed_q_len_ = committed_q_len_;
    snap_mtp_committed_q_len_ = mtp_committed_q_len_;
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
    pos_ = snap_pos_;
    prev_tokens_[0] = snap_prev_tokens_[0];
    prev_tokens_[1] = snap_prev_tokens_[1];
    mtp_pos_ = snap_mtp_pos_;
    if (kv_mode_ != KvCacheMode::Int8G8) {
        committed_q_len_ = snap_committed_q_len_;
        mtp_committed_q_len_ = snap_mtp_committed_q_len_;
        if (kv_offload_) {
            for (uint32_t li = 0; li < states_.size(); ++li) {
                if (layers_[li].is_recurrent) continue;
                const uint32_t mb = (li >= cfg_.n_trunk_layers) ? (mtp_committed_q_len_ >> 2u) : (committed_q_len_ >> 2u);
                cmd_invalidate_int4_hot(cmd, states_[li], mb);
            }
            ctx_->cmd_barrier_compute_to_compute(cmd);
        }
    }
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(restore)");
    ctx_->submit_and_wait(cmd);
}

void VkQwen4Model::reset_mtp_state() {
    if (!mtp_available()) {
        mtp_pos_ = 0;
        mtp_committed_q_len_ = 0;
        return;
    }
    const auto& st = states_[mtp_layer_index_];
    VkCommandBuffer cmd = cmd_state_->cmd_a;
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(reset_mtp_state)");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(reset_mtp_state)");
    if (st.qsa_idx_tail.buffer != VK_NULL_HANDLE) {
        vkCmdFillBuffer(cmd, st.qsa_idx_tail.buffer, st.qsa_idx_tail.buffer_offset, st.qsa_idx_tail.bytes, 0);
    }
    if (st.qsa_idx_dead.buffer != VK_NULL_HANDLE) {
        vkCmdFillBuffer(cmd, st.qsa_idx_dead.buffer, st.qsa_idx_dead.buffer_offset, st.qsa_idx_dead.bytes, 0);
    }
    if (st.k_tail.buffer != VK_NULL_HANDLE) {
        vkCmdFillBuffer(cmd, st.k_tail.buffer, st.k_tail.buffer_offset, st.k_tail.bytes, 0);
    }
    if (st.v_tail.buffer != VK_NULL_HANDLE) {
        vkCmdFillBuffer(cmd, st.v_tail.buffer, st.v_tail.buffer_offset, st.v_tail.bytes, 0);
    }
    ctx_->cmd_barrier_transfer_to_compute(cmd);
    if (kv_offload_ && kv_mode_ != KvCacheMode::Int8G8) {
        cmd_invalidate_int4_hot(cmd, st, 0u);
        ctx_->cmd_barrier_compute_to_compute(cmd);
    }
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(reset_mtp_state)");
    ctx_->submit_and_wait(cmd);
    mtp_pos_ = 0;
    mtp_committed_q_len_ = 0;
}

void VkQwen4Model::save_state_to_host(HostCheckpoint& out) {
    if (snap_regions_.empty() || snap_total_bytes_ == 0) return;
    const uint64_t max_pending = std::max(
        last_scratch_compute_val_,
        std::max(std::max(pf_half_compute_val_[0], pf_half_compute_val_[1]),
                 std::max(pf_half_compute_val_[2], pf_half_compute_val_[3])));
    if (max_pending > 0) ctx_->wait_compute(max_pending);
    const bool is_int4 = (kv_mode_ != KvCacheMode::Int8G8);
    if (is_int4) {
        flush_committed_int4_chunks_sync(true, true);
    }
    const uint64_t needed_bytes = snap_total_bytes_ + int4_tail_total_bytes_;
    if (hc_host_snap_.buffer == VK_NULL_HANDLE) {
        hc_host_snap_ = alloc_->alloc(MemoryPoolKind::HostCached, needed_bytes, GgmlType::I8);
    }
    VkCommandBuffer cmd = cmd_state_->cmd_a;
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(save_state_to_host)");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(save_state_to_host)");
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
        c.dstOffset = hc_host_snap_.buffer_offset + r.offset;
        c.size = r.bytes;
        vkCmdCopyBuffer(cmd, r.src->buffer, hc_host_snap_.buffer, 1, &c);
    }
    if (is_int4) {
        uint64_t toff = snap_total_bytes_;
        for (const auto& st : states_) {
            if (st.k_tail.buffer == VK_NULL_HANDLE) continue;
            VkBufferCopy ck{st.k_tail.buffer_offset, hc_host_snap_.buffer_offset + toff, st.k_tail.bytes};
            vkCmdCopyBuffer(cmd, st.k_tail.buffer, hc_host_snap_.buffer, 1, &ck);
            toff += st.k_tail.bytes;
            VkBufferCopy cv{st.v_tail.buffer_offset, hc_host_snap_.buffer_offset + toff, st.v_tail.bytes};
            vkCmdCopyBuffer(cmd, st.v_tail.buffer, hc_host_snap_.buffer, 1, &cv);
            toff += st.v_tail.bytes;
        }
    }
    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &dep);
    }
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(save_state_to_host)");
    ctx_->submit_and_wait(cmd);

    out.data.resize(static_cast<size_t>(snap_total_bytes_));
    std::memcpy(out.data.data(), hc_host_snap_.mapped, static_cast<size_t>(snap_total_bytes_));
    if (is_int4 && int4_tail_total_bytes_ > 0) {
        out.int4_tail_data.resize(static_cast<size_t>(int4_tail_total_bytes_));
        std::memcpy(out.int4_tail_data.data(),
                    static_cast<const uint8_t*>(hc_host_snap_.mapped) + snap_total_bytes_,
                    static_cast<size_t>(int4_tail_total_bytes_));
    } else {
        out.int4_tail_data.clear();
    }
    out.pos = pos_;
    out.mtp_pos = mtp_pos_;
    out.committed_q_len = committed_q_len_;
    out.mtp_committed_q_len = mtp_committed_q_len_;
    out.prev_tokens[0] = prev_tokens_[0];
    out.prev_tokens[1] = prev_tokens_[1];
}

void VkQwen4Model::load_state_from_host(const HostCheckpoint& cp) {
    const bool is_int4 = (kv_mode_ != KvCacheMode::Int8G8);
    if (!cp.valid() || snap_regions_.empty() || cp.data.size() != snap_total_bytes_ ||
        (is_int4 && cp.int4_tail_data.size() != int4_tail_total_bytes_)) {
        throw std::runtime_error("VkQwen4Model::load_state_from_host: invalid checkpoint");
    }
    const uint64_t max_pending = std::max(
        last_scratch_compute_val_,
        std::max(std::max(pf_half_compute_val_[0], pf_half_compute_val_[1]),
                 std::max(pf_half_compute_val_[2], pf_half_compute_val_[3])));
    if (max_pending > 0) ctx_->wait_compute(max_pending);
    if (cp.pos > 0) ensure_kv_capacity(cp.pos);
    const uint64_t needed_bytes = snap_total_bytes_ + int4_tail_total_bytes_;
    if (hc_host_snap_.buffer == VK_NULL_HANDLE) {
        hc_host_snap_ = alloc_->alloc(MemoryPoolKind::HostCached, needed_bytes, GgmlType::I8);
    }
    std::memcpy(hc_host_snap_.mapped, cp.data.data(), static_cast<size_t>(snap_total_bytes_));
    if (is_int4 && int4_tail_total_bytes_ > 0) {
        std::memcpy(static_cast<uint8_t*>(hc_host_snap_.mapped) + snap_total_bytes_,
                    cp.int4_tail_data.data(), static_cast<size_t>(int4_tail_total_bytes_));
    }

    VkCommandBuffer cmd = cmd_state_->cmd_a;
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(load_state_from_host)");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(load_state_from_host)");
    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        mb.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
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
        c.srcOffset = hc_host_snap_.buffer_offset + r.offset;
        c.dstOffset = r.src->buffer_offset;
        c.size = r.bytes;
        vkCmdCopyBuffer(cmd, hc_host_snap_.buffer, r.src->buffer, 1, &c);
    }
    if (is_int4) {
        uint64_t toff = snap_total_bytes_;
        for (const auto& st : states_) {
            if (st.k_tail.buffer == VK_NULL_HANDLE) continue;
            VkBufferCopy ck{hc_host_snap_.buffer_offset + toff, st.k_tail.buffer_offset, st.k_tail.bytes};
            vkCmdCopyBuffer(cmd, hc_host_snap_.buffer, st.k_tail.buffer, 1, &ck);
            toff += st.k_tail.bytes;
            VkBufferCopy cv{hc_host_snap_.buffer_offset + toff, st.v_tail.buffer_offset, st.v_tail.bytes};
            vkCmdCopyBuffer(cmd, hc_host_snap_.buffer, st.v_tail.buffer, 1, &cv);
            toff += st.v_tail.bytes;
        }
    }
    ctx_->cmd_barrier_transfer_to_compute(cmd);
    if (kv_offload_) {
        if (!is_int4) {
            const uint32_t min_blk = cp.pos >> 2u;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.kv_promote.pipeline);
            for (const auto& st : states_) {
                if (st.rb_kv_hot_desc.addr == 0ull) continue;
                KvPromotePC pp{};
                pp.hot_desc_ptr = st.rb_kv_hot_desc.addr;
                pp.max_blocks   = kv_hot_max_blocks_;
                pp.min_block    = min_blk;
                pp.mode         = 1u;
                pp.hot_blocks   = kv_hot_blocks_;
                vkCmdPushConstants(cmd, pipes_.kv_promote.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
                vkCmdDispatch(cmd, 1, 1, 1);
            }
            ctx_->cmd_barrier_compute_to_compute(cmd);
        } else {
            for (uint32_t li = 0; li < states_.size(); ++li) {
                if (layers_[li].is_recurrent) continue;
                const uint32_t mb = (li >= cfg_.n_trunk_layers) ? (cp.mtp_committed_q_len >> 2u) : (cp.committed_q_len >> 2u);
                cmd_invalidate_int4_hot(cmd, states_[li], mb);
            }
            ctx_->cmd_barrier_compute_to_compute(cmd);
        }
    }
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(load_state_from_host)");
    ctx_->submit_and_wait(cmd);

    pos_ = cp.pos;
    mtp_pos_ = cp.mtp_pos;
    committed_q_len_ = cp.committed_q_len;
    mtp_committed_q_len_ = cp.mtp_committed_q_len;
    prev_tokens_[0] = cp.prev_tokens[0];
    prev_tokens_[1] = cp.prev_tokens[1];
}

bool VkQwen4Model::restore_verify_row(uint32_t row_idx, bool restore_mtp) {
    if (d_verify_row_snap_.buffer == VK_NULL_HANDLE || row_idx >= 3u || row_idx + 1u >= verify_last_B_) {
        return false;
    }
    VkCommandBuffer cmd = cmd_state_->cmd_a;
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(restore_verify_row)");
    {
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(restore_verify_row)");
    }
    const uint64_t row_off = static_cast<uint64_t>(row_idx) * verify_snap_stride_;
    for (const auto& r : snap_regions_) {
        VkBufferCopy c{};
        if (r.is_mtp) {
            if (!restore_mtp) continue;
            c.srcOffset = d_snap_.buffer_offset + r.offset;
            c.dstOffset = r.src->buffer_offset;
            c.size = r.bytes;
            vkCmdCopyBuffer(cmd, d_snap_.buffer, r.src->buffer, 1, &c);
        } else {
            c.srcOffset = d_verify_row_snap_.buffer_offset + row_off + r.offset;
            c.dstOffset = r.src->buffer_offset;
            c.size = r.bytes;
            vkCmdCopyBuffer(cmd, d_verify_row_snap_.buffer, r.src->buffer, 1, &c);
        }
    }
    ctx_->cmd_barrier_transfer_to_compute(cmd);
    const uint32_t new_pos = snap_pos_ + row_idx + 1u;
    const bool is_int4 = (kv_mode_ != KvCacheMode::Int8G8);
    if (is_int4) {
        committed_q_len_ = snap_committed_q_len_;
        if (restore_mtp) {
            mtp_committed_q_len_ = snap_mtp_committed_q_len_;
        }
        if (kv_offload_) {
            for (uint32_t li = 0; li < states_.size(); ++li) {
                if (layers_[li].is_recurrent) continue;
                if (li >= cfg_.n_trunk_layers && !restore_mtp) continue;
                const uint32_t mb = (li >= cfg_.n_trunk_layers) ? (mtp_committed_q_len_ >> 2u) : (committed_q_len_ >> 2u);
                cmd_invalidate_int4_hot(cmd, states_[li], mb);
            }
            ctx_->cmd_barrier_compute_to_compute(cmd);
        }
        if (new_pos >= committed_q_len_ + kInt4ChunkTokens) {
            const uint32_t tn = (new_pos - committed_q_len_) / kInt4ChunkTokens;
            const uint32_t tch0 = committed_q_len_ / kInt4ChunkTokens;
            for (uint32_t li = 0; li < cfg_.n_trunk_layers; ++li) {
                if (!layers_[li].is_recurrent) cmd_encode_int4_chunks(cmd, states_[li], tch0, tn);
            }
            committed_q_len_ += tn * kInt4ChunkTokens;
        }
        if (restore_mtp && snap_mtp_pos_ >= mtp_committed_q_len_ + kInt4ChunkTokens) {
            const uint32_t mn = (snap_mtp_pos_ - mtp_committed_q_len_) / kInt4ChunkTokens;
            cmd_encode_int4_chunks(cmd, states_[mtp_layer_index_],
                                   mtp_committed_q_len_ / kInt4ChunkTokens, mn);
            mtp_committed_q_len_ += mn * kInt4ChunkTokens;
        }
    } else if (kv_offload_) {
        const uint32_t min_blk = new_pos >> 2u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.kv_promote.pipeline);
        for (const auto& st : states_) {
            if (st.rb_kv_hot_desc.addr == 0ull) continue;
            KvPromotePC pp{};
            pp.hot_desc_ptr = st.rb_kv_hot_desc.addr;
            pp.max_blocks   = kv_hot_max_blocks_;
            pp.min_block    = min_blk;
            pp.mode         = 1u;
            pp.hot_blocks   = kv_hot_blocks_;
            vkCmdPushConstants(cmd, pipes_.kv_promote.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
            vkCmdDispatch(cmd, 1, 1, 1);
        }
        ctx_->cmd_barrier_compute_to_compute(cmd);
    }
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(restore_verify_row)");
    ctx_->submit_and_wait(cmd);
    pos_ = new_pos;
    prev_tokens_[0] = verify_prev_tokens_[row_idx][0];
    prev_tokens_[1] = verify_prev_tokens_[row_idx][1];
    if (restore_mtp) {
        mtp_pos_ = snap_mtp_pos_;
    }
    pf_last_rows_ = row_idx + 1u;
    return true;
}

bool VkQwen4Model::verify_int4_kv_single_layer(bool trace) {
    if (kv_mode_ == KvCacheMode::Int8G8) {
        throw std::runtime_error("verify_int4_kv_single_layer requires --kv-cache int4_c64 or int4_kc64_vc32");
    }
    bool all_ok = true;
    const uint32_t v_csz = (kv_mode_ == KvCacheMode::Int4Kc64Vc32) ? 32u : 64u;
    const uint32_t NKV = cfg_.n_head_kv; // 2
    const uint32_t NH  = cfg_.n_head;    // 16
    const uint32_t HD  = cfg_.head_dim;  // 256

    // 1. Pipeline stats (VGPRs <= 80, scratch == 0)
    PipelineExecStats st_d{}, st_s{};
    int4_decode_pipeline_stats(st_d, st_s);
    if (st_d.valid) {
        const bool ok_d = (st_d.vgprs <= 80u) && (st_d.scratch_bytes == 0u);
        std::printf("  [int4-stats] qsa_decode_int4_dense  : VGPRs=%llu SGPRs=%llu LDS=%llu B scratch=%llu B -> %s\n",
                    (unsigned long long)st_d.vgprs, (unsigned long long)st_d.sgprs,
                    (unsigned long long)st_d.lds_bytes, (unsigned long long)st_d.scratch_bytes,
                    ok_d ? "PASS" : "FAIL");
        all_ok = all_ok && ok_d;
    } else {
        std::printf("  [int4-stats] qsa_decode_int4_dense  : unavailable (extension off)\n");
    }
    if (st_s.valid) {
        const bool ok_s = (st_s.vgprs <= 80u) && (st_s.scratch_bytes == 0u);
        std::printf("  [int4-stats] qsa_decode_int4_sparse : VGPRs=%llu SGPRs=%llu LDS=%llu B scratch=%llu B -> %s\n",
                    (unsigned long long)st_s.vgprs, (unsigned long long)st_s.sgprs,
                    (unsigned long long)st_s.lds_bytes, (unsigned long long)st_s.scratch_bytes,
                    ok_s ? "PASS" : "FAIL");
        all_ok = all_ok && ok_s;
    } else {
        std::printf("  [int4-stats] qsa_decode_int4_sparse : unavailable (extension off)\n");
    }

    uint32_t qsa_layer = UINT32_MAX;
    for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
        if (!layers_[l].is_recurrent) { qsa_layer = l; break; }
    }
    if (qsa_layer == UINT32_MAX) return false;
    const VkLayerState& st = states_[qsa_layer];
    const auto* pt = static_cast<const KvPageTable*>(st.rb_kv_page_table.mapped);

    // Deterministic RNG (Box-Muller Gaussian + 6 outlier K channels + DC bias + heavy-tailed V)
    auto run_case = [&](const char* label, uint32_t S, uint32_t committed_len, bool use_sparse, uint32_t n_splits) -> bool {
        if (S > max_seq_len_) {
            std::printf("  [int4-equiv %-20s] SKIP (S=%u > max_seq=%u)\n", label, S, max_seq_len_);
            return true;
        }
        reset_state();
        ensure_kv_capacity(S);
        const uint32_t test_pos = S - 1u;
        const uint32_t tail_len = S - committed_len;
        const uint32_t n_pages = div_ceil(S, kKvPageTokens);

        uint32_t rng = 0x9E3779B9u ^ S;
        auto urand = [&]() -> float {
            rng ^= rng << 13u; rng ^= rng >> 17u; rng ^= rng << 5u;
            return (static_cast<float>(rng >> 8) * (1.0f / 16777216.0f));
        };
        auto grand = [&]() -> float {
            float u1 = std::max(1e-6f, urand());
            float u2 = urand();
            return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
        };
        std::vector<float> k_bias(NKV * HD, 0.0f);
        std::vector<float> k_scale(NKV * HD, 1.0f);
        for (uint32_t h = 0; h < NKV; ++h) {
            for (uint32_t d = 0; d < HD; ++d) {
                k_bias[h * HD + d] = (urand() * 5.0f) - 2.5f;
                if (d < 6u) k_scale[h * HD + d] = 10.0f + urand() * 10.0f;
            }
        }

        const uint32_t n_chunks_k = committed_len / 64u;
        const uint32_t n_chunks_v = committed_len / v_csz;
        std::vector<float> k_raw(static_cast<size_t>(S) * NKV * HD);
        std::vector<float> v_raw(static_cast<size_t>(S) * NKV * HD);
        for (uint32_t t = 0; t < S; ++t) {
            for (uint32_t h = 0; h < NKV; ++h) {
                for (uint32_t d = 0; d < HD; ++d) {
                    const size_t idx = (static_cast<size_t>(t) * NKV + h) * HD + d;
                    k_raw[idx] = grand() * k_scale[h * HD + d] + k_bias[h * HD + d];
                    float vv = grand();
                    if ((t % 19u) == 0u && d < 8u) vv *= 6.0f;
                    v_raw[idx] = vv;
                }
            }
        }

        // Encode int4 on CPU (for committed pages) & FP16 tail, also keep decoded int4 + int8-g8 references
        std::vector<float> k_dec_i4(k_raw.size(), 0.0f), v_dec_i4(v_raw.size(), 0.0f);
        std::vector<float> k_dec_i8(k_raw.size(), 0.0f), v_dec_i8(v_raw.size(), 0.0f);
        for (uint32_t pg = 0; pg < n_pages; ++pg) {
            const uint32_t pg_t0 = pg * kKvPageTokens;
            const uint32_t pg_t1 = std::min(committed_len, pg_t0 + kKvPageTokens);
            if (pg_t1 <= pg_t0) continue;
            std::vector<uint16_t> h_kq(1024ull * NKV * HD, 0);
            std::vector<uint16_t> h_vq(1024ull * NKV * HD, 0);
            std::vector<uint32_t> h_ks(64ull * NKV * HD, 0);
            std::vector<uint32_t> h_vs((kKvPageTokens / v_csz) * NKV * HD, 0);

            auto enc_plane = [&](bool is_v, uint32_t csz, std::vector<uint16_t>& q_dst,
                                 std::vector<uint32_t>& s_dst, std::vector<float>& dec_out) {
                const std::vector<float>& src = is_v ? v_raw : k_raw;
                const uint32_t n_c_pg = (pg_t1 - pg_t0) / csz;
                for (uint32_t c = 0; c < n_c_pg; ++c) {
                    const uint32_t t0 = pg_t0 + c * csz;
                    const uint32_t blk_base = (c * csz) >> 2u;
                    for (uint32_t h = 0; h < NKV; ++h) {
                        for (uint32_t d = 0; d < HD; ++d) {
                            float vmin = src[(static_cast<size_t>(t0) * NKV + h) * HD + d];
                            float vmax = vmin;
                            for (uint32_t i = 1; i < csz; ++i) {
                                float x = src[(static_cast<size_t>(t0 + i) * NKV + h) * HD + d];
                                vmin = std::min(vmin, x);
                                vmax = std::max(vmax, x);
                            }
                            const float range = std::clamp(vmax - vmin, 0.0f, 65504.0f * 15.0f);
                            const uint16_t s16 = fp32_to_fp16((vmax > vmin) ? std::min(range * (1.0f / 15.0f), 65504.0f) : 0.0f);
                            const uint16_t z16 = fp32_to_fp16(std::clamp(vmin, -65504.0f, 65504.0f));
                            s_dst[(static_cast<size_t>(c) * NKV + h) * HD + d] = uint32_t(s16) | (uint32_t(z16) << 16u);
                            const float sf = fp16_to_fp32(s16);
                            const float zf = fp16_to_fp32(z16);
                            const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                            for (uint32_t q = 0; q < (csz >> 2u); ++q) {
                                uint32_t word = 0u;
                                for (uint32_t j = 0; j < 4u; ++j) {
                                    const uint32_t tg = t0 + q * 4u + j;
                                    const float x = src[(static_cast<size_t>(tg) * NKV + h) * HD + d];
                                    const uint32_t qi = static_cast<uint32_t>(
                                        std::clamp(static_cast<int>(std::rint((x - zf) * inv_s)), 0, 15));
                                    word |= (qi << (j * 4u));
                                    dec_out[(static_cast<size_t>(tg) * NKV + h) * HD + d] = zf + sf * static_cast<float>(qi);
                                }
                                q_dst[(static_cast<size_t>(blk_base + q) * NKV + h) * HD + d] = static_cast<uint16_t>(word);
                            }
                        }
                    }
                }
            };
            enc_plane(false, 64u, h_kq, h_ks, k_dec_i4);
            enc_plane(true, v_csz, h_vq, h_vs, v_dec_i4);

            // Upload page (supports both host-RAM offload and direct DeviceLocal!)
            auto upload_addr = [&](uint64_t dst_addr, uint32_t slab_idx, uint64_t bytes, const void* data) {
                if (kv_offload_) {
                    const uint64_t off = dst_addr - kv_host_page_slabs_[slab_idx].addr;
                    std::memcpy(static_cast<uint8_t*>(kv_host_page_slabs_[slab_idx].mapped) + off, data, static_cast<size_t>(bytes));
                } else {
                    GpuTensor tv{};
                    tv.addr = dst_addr;
                    tv.bytes = bytes;
                    tv.buffer = kv_page_slabs_[slab_idx].buffer;
                    tv.buffer_offset = dst_addr - kv_page_slabs_[slab_idx].addr;
                    tv.pool = MemoryPoolKind::DeviceLocal;
                    alloc_->upload_to_device(tv, data, bytes);
                }
            };
            upload_addr(pt->k_q[pg], pg, h_kq.size() * 2ull, h_kq.data());
            upload_addr(pt->v_q[pg], pg, h_vq.size() * 2ull, h_vq.data());
            upload_addr(pt->k_s[pg], pg, h_ks.size() * 4ull, h_ks.data());
            upload_addr(pt->v_s[pg], pg, h_vs.size() * 4ull, h_vs.data());
        }

        // Upload FP16 ring tail for [committed_len .. S-1]
        std::vector<uint16_t> h_kt(static_cast<size_t>(kInt4TailCap) * NKV * HD, 0);
        std::vector<uint16_t> h_vt(static_cast<size_t>(kInt4TailCap) * NKV * HD, 0);
        for (uint32_t t = committed_len; t < S; ++t) {
            const uint32_t slot = t & 127u;
            for (uint32_t h = 0; h < NKV; ++h) {
                for (uint32_t d = 0; d < HD; ++d) {
                    const size_t si = (static_cast<size_t>(t) * NKV + h) * HD + d;
                    const size_t di = (static_cast<size_t>(slot) * NKV + h) * HD + d;
                    const uint16_t kh = fp32_to_fp16(std::clamp(k_raw[si], -65504.0f, 65504.0f));
                    const uint16_t vh = fp32_to_fp16(std::clamp(v_raw[si], -65504.0f, 65504.0f));
                    h_kt[di] = kh; h_vt[di] = vh;
                    k_dec_i4[si] = fp16_to_fp32(kh);
                    v_dec_i4[si] = fp16_to_fp32(vh);
                }
            }
        }
        alloc_->upload_to_device(st.k_tail, h_kt.data(), h_kt.size() * sizeof(uint16_t));
        alloc_->upload_to_device(st.v_tail, h_vt.data(), h_vt.size() * sizeof(uint16_t));

        // Build int8-g8 decoded reference on the same K/V tensor
        for (uint32_t t = 0; t < S; ++t) {
            for (uint32_t h = 0; h < NKV; ++h) {
                for (uint32_t g = 0; g < HD / 8u; ++g) {
                    float ak = 0.0f, av = 0.0f;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const size_t idx = (static_cast<size_t>(t) * NKV + h) * HD + g * 8u + i;
                        ak = std::max(ak, std::fabs(k_raw[idx]));
                        av = std::max(av, std::fabs(v_raw[idx]));
                    }
                    const float sk = fp16_to_fp32(fp32_to_fp16(std::min(ak, 65504.0f))) * (1.0f / 127.0f);
                    const float sv = fp16_to_fp32(fp32_to_fp16(std::min(av, 65504.0f))) * (1.0f / 127.0f);
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const size_t idx = (static_cast<size_t>(t) * NKV + h) * HD + g * 8u + i;
                        k_dec_i8[idx] = (sk > 0.0f) ? (std::clamp(std::nearbyint(k_raw[idx] / sk), -127.0f, 127.0f) * sk) : 0.0f;
                        v_dec_i8[idx] = (sv > 0.0f) ? (std::clamp(std::nearbyint(v_raw[idx] / sv), -127.0f, 127.0f) * sv) : 0.0f;
                    }
                }
            }
        }

        // Verify GPU encoder bit-exactness on chunk 0 when S >= 64 and committed_len == 64 (or S == 65)
        if (std::strcmp(label, "dense_65_tail1") == 0) {
            // Re-upload chunk 0 into k_tail[0..63]/v_tail[0..63], encode via GPU, and rebuild CPU reference
            // for tokens 0..63 from the EXACT same FP16-rounded tail inputs that the GPU encoder reads.
            std::vector<uint16_t> kt0(static_cast<size_t>(kInt4TailCap) * NKV * HD, 0);
            std::vector<uint16_t> vt0(static_cast<size_t>(kInt4TailCap) * NKV * HD, 0);
            for (uint32_t t = 0; t < 64u; ++t) {
                for (uint32_t h = 0; h < NKV; ++h) {
                    for (uint32_t d = 0; d < HD; ++d) {
                        const size_t si = (static_cast<size_t>(t) * NKV + h) * HD + d;
                        kt0[si] = fp32_to_fp16(std::clamp(k_raw[si], -65504.0f, 65504.0f));
                        vt0[si] = fp32_to_fp16(std::clamp(v_raw[si], -65504.0f, 65504.0f));
                    }
                }
            }
            alloc_->upload_to_device(st.k_tail, kt0.data(), kt0.size() * 2ull);
            alloc_->upload_to_device(st.v_tail, vt0.data(), vt0.size() * 2ull);
            VkCommandBuffer ecmd = cmd_state_->cmd_a;
            vk_check(vkResetCommandBuffer(ecmd, 0), "vkResetCommandBuffer(enc_test)");
            VkCommandBufferBeginInfo ebi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            ebi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(ecmd, &ebi), "vkBeginCommandBuffer(enc_test)");
            cmd_encode_int4_chunks(ecmd, st, 0u, 1u);
            vk_check(vkEndCommandBuffer(ecmd), "vkEndCommandBuffer(enc_test)");
            ctx_->submit_and_wait(ecmd);
            // Restore original k_tail/v_tail (token 64)
            alloc_->upload_to_device(st.k_tail, h_kt.data(), h_kt.size() * 2ull);
            alloc_->upload_to_device(st.v_tail, h_vt.data(), h_vt.size() * 2ull);

            auto ref_enc_f16 = [&](bool is_v, uint32_t csz, const std::vector<uint16_t>& src16, std::vector<float>& dec_out) {
                for (uint32_t c = 0; c < 64u / csz; ++c) {
                    const uint32_t t0 = c * csz;
                    for (uint32_t h = 0; h < NKV; ++h) {
                        for (uint32_t d = 0; d < HD; ++d) {
                            float vmin = fp16_to_fp32(src16[(static_cast<size_t>(t0) * NKV + h) * HD + d]);
                            float vmax = vmin;
                            for (uint32_t i = 1; i < csz; ++i) {
                                float x = fp16_to_fp32(src16[(static_cast<size_t>(t0 + i) * NKV + h) * HD + d]);
                                vmin = std::min(vmin, x);
                                vmax = std::max(vmax, x);
                            }
                            const float range = std::clamp(vmax - vmin, 0.0f, 65504.0f * 15.0f);
                            const uint16_t s16 = fp32_to_fp16((vmax > vmin) ? std::min(range * (1.0f / 15.0f), 65504.0f) : 0.0f);
                            const uint16_t z16 = fp32_to_fp16(std::clamp(vmin, -65504.0f, 65504.0f));
                            const float sf = fp16_to_fp32(s16);
                            const float zf = fp16_to_fp32(z16);
                            const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                            for (uint32_t i = 0; i < csz; ++i) {
                                const size_t si = (static_cast<size_t>(t0 + i) * NKV + h) * HD + d;
                                const float x = fp16_to_fp32(src16[si]);
                                const uint32_t qi = static_cast<uint32_t>(
                                    std::clamp(static_cast<int>(std::rint((x - zf) * inv_s)), 0, 15));
                                dec_out[si] = zf + sf * static_cast<float>(qi);
                            }
                        }
                    }
                }
                (void)is_v;
            };
            ref_enc_f16(false, 64u, kt0, k_dec_i4);
            ref_enc_f16(true, v_csz, vt0, v_dec_i4);
        }

        // Queries & gate
        std::vector<float> q_cur(static_cast<size_t>(NH) * HD);
        std::vector<float> q_full(static_cast<size_t>(NH) * 2u * HD, 0.0f);
        for (uint32_t i = 0; i < q_cur.size(); ++i) q_cur[i] = grand() * 0.25f;
        for (uint32_t h = 0; h < NH; ++h) {
            for (uint32_t d = 0; d < HD; ++d) {
                q_full[static_cast<size_t>(h) * 2u * HD + HD + d] = grand() * 0.5f;
            }
        }
        alloc_->upload_to_device(d_qsa_q_cur_, q_cur.data(), q_cur.size() * sizeof(float));
        alloc_->upload_to_device(d_qsa_q_full_, q_full.data(), q_full.size() * sizeof(float));

        // Deterministic sorted top-512 block IDs (including last 16 blocks so committed/tail boundary is hit!)
        const uint32_t n_bid = S >> 2u;
        std::vector<uint32_t> sel_blocks;
        if (use_sparse) {
            sel_blocks.reserve(kMaxSparseBlocks);
            for (uint32_t i = 0; i < 496u; ++i) {
                const uint32_t b = (i * (n_bid - 16u)) / 496u;
                sel_blocks.push_back(b);
            }
            for (uint32_t i = 0; i < 16u; ++i) sel_blocks.push_back(n_bid - 16u + i);
            std::sort(sel_blocks.begin(), sel_blocks.end());
            alloc_->upload_to_device(d_idx_sel_blocks_, sel_blocks.data(), sel_blocks.size() * sizeof(uint32_t));
        }

        // Dispatch GPU (with hot-cache promotion if kv_offload_ && use_sparse)
        auto record_attn = [&](VkCommandBuffer cmd, bool with_promote) {
            if (with_promote && use_sparse && kv_offload_) {
                KvPromoteInt4PC pp{};
                pp.page_table_ptr   = st.rb_kv_page_table.addr;
                pp.hot_desc_ptr     = st.rb_kv_int4_hot_desc.addr;
                pp.sel_blocks_ptr   = d_idx_sel_blocks_.addr;
                pp.b_miss_list_ptr  = d_kv_miss_list_.addr;
                pp.c_miss_list_ptr  = d_kv_cmiss_list_.addr;
                pp.n_sel            = kMaxSparseBlocks;
                pp.committed_blocks = committed_len >> 2u;
                pp.max_blocks       = kv_hot_max_blocks_;
                pp.max_chunks       = kv_hot_max_chunks_;
                pp.mode             = 0u;
                pp.hot_blocks       = kv_hot_blocks_;
                pp.hot_chunks       = kv_hot_chunks_;
                pp.v_chunk_size     = v_csz;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.kv_promote_int4.pipeline);
                vkCmdPushConstants(cmd, pipes_.kv_promote_int4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
                vkCmdDispatch(cmd, 1u, 1u, 1u);
                ctx_->cmd_barrier_compute_to_compute(cmd);
                pp.mode = 2u;
                vkCmdPushConstants(cmd, pipes_.kv_promote_int4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
                vkCmdDispatch(cmd, kv_promote_wgs_, 1u, 1u);
                ctx_->cmd_barrier_compute_to_compute(cmd);
            }
            QsaDecodeInt4PC dp{};
            dp.q_full_ptr        = d_qsa_q_full_.addr;
            dp.q_cur_ptr         = d_qsa_q_cur_.addr;
            dp.page_table_ptr    = st.rb_kv_page_table.addr;
            dp.k_tail_ptr        = st.k_tail.addr;
            dp.v_tail_ptr        = st.v_tail.addr;
            dp.sel_blocks_ptr    = d_idx_sel_blocks_.addr;
            dp.attn_out_ptr      = d_qsa_attn_out_.addr;
            dp.hot_ptr           = (use_sparse && kv_offload_) ? st.rb_kv_int4_hot_desc.addr : 0ull;
            dp.split_scratch_ptr = d_qsa_split_scratch_.addr;
            dp.pos               = test_pos;
            dp.committed_q_len   = committed_len;
            dp.hot_max_blocks    = kv_offload_ ? kv_hot_max_blocks_ : 0u;
            dp.hot_max_chunks    = kv_offload_ ? kv_hot_max_chunks_ : 0u;
            dp.n_splits          = n_splits;
            const ComputePipeline& dpipe = use_sparse ? pipes_.qsa_decode_int4_sparse : pipes_.qsa_decode_int4_dense;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dpipe.pipeline);
            vkCmdPushConstants(cmd, dpipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dp), &dp);
            vkCmdDispatch(cmd, NKV, n_splits, 1u);
            if (n_splits > 1u) {
                ctx_->cmd_barrier_compute_to_compute(cmd);
                QsaDecodeInt4AuxPC ap{};
                ap.q_full_ptr        = d_qsa_q_full_.addr;
                ap.attn_out_ptr      = d_qsa_attn_out_.addr;
                ap.split_scratch_ptr = d_qsa_split_scratch_.addr;
                ap.pos               = test_pos;
                ap.mode              = 2u;
                ap.n_splits          = n_splits;
                ap.eps               = cfg_.rms_eps;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_.qsa_decode_int4_aux.pipeline);
                vkCmdPushConstants(cmd, pipes_.qsa_decode_int4_aux.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ap), &ap);
                vkCmdDispatch(cmd, NH, 1u, 1u);
            }
        };

        // First dispatch (with promote) + readback
        VkCommandBuffer cmd = cmd_state_->cmd_a;
        vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(int4_equiv)");
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(int4_equiv)");
        record_attn(cmd, true);
        {
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1; dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);
        }
        VkBufferCopy c_att{d_qsa_attn_out_.buffer_offset, hc_logits_.buffer_offset, static_cast<uint64_t>(NH) * HD * sizeof(float)};
        vkCmdCopyBuffer(cmd, d_qsa_attn_out_.buffer, hc_logits_.buffer, 1, &c_att);
        ctx_->cmd_barrier_transfer_to_host(cmd);
        vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(int4_equiv)");
        ctx_->submit_and_wait(cmd);

        std::vector<float> gpu_out(static_cast<size_t>(NH) * HD);
        std::memcpy(gpu_out.data(), hc_logits_.mapped, gpu_out.size() * sizeof(float));

        // Time 30 iterations (10 warmup) for steady-state us/layer
        std::vector<double> us_samples;
        TimestampQueryPool& tpool = cmd_state_->tpool;
        for (int it = 0; it < 40; ++it) {
            vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(int4_ts)");
            vk_check(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer(int4_ts)");
            tpool.reset(cmd, 0, 2);
            tpool.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0);
            record_attn(cmd, false);
            tpool.write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 1);
            vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(int4_ts)");
            ctx_->submit_and_wait(cmd);
            if (it >= 10) {
                auto tk = tpool.read_ticks(0, 2);
                if (tk[1] >= tk[0]) us_samples.push_back(tpool.ticks_to_ms(tk[1] - tk[0]) * 1000.0);
            }
        }
        std::sort(us_samples.begin(), us_samples.end());
        const double med_us = us_samples.empty() ? 0.0 : us_samples[us_samples.size() / 2];

        // CPU FP64 reference attention
        auto cpu_ref = [&](const std::vector<float>& kd, const std::vector<float>& vd) -> std::vector<float> {
            std::vector<float> out(static_cast<size_t>(NH) * HD, 0.0f);
            std::vector<uint32_t> toks;
            if (use_sparse) {
                for (uint32_t b : sel_blocks) {
                    for (uint32_t s = 0; s < 4u; ++s) toks.push_back(b * 4u + s);
                }
                for (uint32_t t = n_bid * 4u; t < S; ++t) toks.push_back(t);
            } else {
                toks.resize(S);
                for (uint32_t t = 0; t < S; ++t) toks[t] = t;
            }
            for (uint32_t qh = 0; qh < NH; ++qh) {
                const uint32_t kh = qh >> 3u;
                std::vector<double> sc(toks.size());
                double mx = -1e300;
                for (size_t i = 0; i < toks.size(); ++i) {
                    const uint32_t t = toks[i];
                    double dot = 0.0;
                    for (uint32_t d = 0; d < HD; ++d) {
                        dot += double(q_cur[qh * HD + d]) * double(kd[(static_cast<size_t>(t) * NKV + kh) * HD + d]);
                    }
                    sc[i] = dot * 0.0625;
                    mx = std::max(mx, sc[i]);
                }
                double sum = 0.0;
                for (size_t i = 0; i < toks.size(); ++i) { sc[i] = std::exp(sc[i] - mx); sum += sc[i]; }
                std::vector<double> acc(HD, 0.0);
                for (size_t i = 0; i < toks.size(); ++i) {
                    const double w = sc[i] / sum;
                    const uint32_t t = toks[i];
                    for (uint32_t d = 0; d < HD; ++d) {
                        acc[d] += w * double(vd[(static_cast<size_t>(t) * NKV + kh) * HD + d]);
                    }
                }
                for (uint32_t d = 0; d < HD; ++d) {
                    const double g = 1.0 / (1.0 + std::exp(-double(q_full[qh * 2u * HD + HD + d])));
                    out[qh * HD + d] = static_cast<float>(acc[d] * g);
                }
            }
            return out;
        };

        auto rel_l2_cos = [&](const std::vector<float>& a, const std::vector<float>& b, double& rel, double& cos_v) {
            double num = 0.0, den = 0.0, na = 0.0, nb = 0.0, ab = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double diff = double(a[i]) - double(b[i]);
                num += diff * diff; den += double(b[i]) * double(b[i]);
                na += double(a[i]) * double(a[i]); nb += double(b[i]) * double(b[i]);
                ab += double(a[i]) * double(b[i]);
            }
            rel = std::sqrt(num / std::max(den, 1e-30));
            cos_v = ab / std::max(std::sqrt(na * nb), 1e-30);
        };

        const auto ref_i4 = cpu_ref(k_dec_i4, v_dec_i4);
        const auto ref_i8 = cpu_ref(k_dec_i8, v_dec_i8);
        double rel_i4 = 0, cos_i4 = 0, rel_i4_f16 = 0, cos_i4_f16 = 0, rel_vs_i8 = 0, cos_vs_i8 = 0;
        rel_l2_cos(gpu_out, ref_i4, rel_i4, cos_i4);
        rel_l2_cos(gpu_out, ref_i8, rel_vs_i8, cos_vs_i8);
        double gate_rel = rel_i4;
        if (use_sparse) {
            std::vector<float> kd16(k_dec_i4.size()), vd16(v_dec_i4.size());
            for (size_t i = 0; i < k_dec_i4.size(); ++i) {
                kd16[i] = fp16_to_fp32(fp32_to_fp16(std::clamp(k_dec_i4[i], -65504.0f, 65504.0f)));
                vd16[i] = fp16_to_fp32(fp32_to_fp16(std::clamp(v_dec_i4[i], -65504.0f, 65504.0f)));
            }
            const auto ref_i4_f16 = cpu_ref(kd16, vd16);
            rel_l2_cos(gpu_out, ref_i4_f16, rel_i4_f16, cos_i4_f16);
            gate_rel = rel_i4_f16;
        }
        const bool ok = (gate_rel < 1e-4);
        if (use_sparse) {
            std::printf("  [int4-equiv %-20s] S=%-5u comm=%-5u tail=%-2u sp=%u splits=%-2u | vs_fp64_f16lds=%.3e (fp32deq=%.3e) | vs_int8_relL2=%.4f cos=%.5f | med=%.1f us/layer -> %s\n",
                        label, S, committed_len, tail_len, 1u, n_splits,
                        rel_i4_f16, rel_i4, rel_vs_i8, cos_vs_i8, med_us, ok ? "PASS" : "FAIL");
        } else {
            std::printf("  [int4-equiv %-20s] S=%-5u comm=%-5u tail=%-2u sp=%u splits=%-2u | vs_fp64_relL2=%.3e | vs_int8_relL2=%.4f cos=%.5f | med=%.1f us/layer -> %s\n",
                        label, S, committed_len, tail_len, 0u, n_splits,
                        rel_i4, rel_vs_i8, cos_vs_i8, med_us, ok ? "PASS" : "FAIL");
        }
        (void)trace; (void)n_chunks_k; (void)n_chunks_v;
        return ok;
    };

    all_ok = run_case("dense_65_tail1",    65u,    64u,    false, 1u)  && all_ok;
    all_ok = run_case("dense_2048_t64",    2048u,  1984u,  false, 8u)  && all_ok;
    all_ok = run_case("sparse_4096_t64",   4096u,  4032u,  true,  16u) && all_ok;
    all_ok = run_case("sparse_32768_t64",  32768u, 32704u, true,  16u) && all_ok;

    reset_state();
    return all_ok;
}

} // namespace qwen4
