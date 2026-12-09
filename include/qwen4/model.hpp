#pragma once

#include "qwen4/gguf.hpp"
#include "qwen4/tokenizer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

struct Qwen4Config {
    uint32_t vocab_size = 0;
    uint32_t n_layers_total = 0;
    uint32_t n_mtp_layers = 0;
    uint32_t n_trunk_layers = 0;
    uint32_t n_embd = 0;

    uint32_t hc = 0;
    uint32_t hc_lr = 0;
    uint32_t hc_dim = 0;

    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim = 0;
    uint32_t v_head_dim = 0;
    uint32_t n_rot = 0;
    double rope_freq_base = 1e7;
    float rms_eps = 1e-6f;

    uint32_t idx_n_head = 0;
    uint32_t idx_dim = 0;
    uint32_t idx_block = 4;
    uint32_t idx_top_k = 0;

    uint32_t ssm_conv_k = 0;
    uint32_t ssm_state_size = 0;
    uint32_t ssm_k_heads = 0;
    uint32_t ssm_v_heads = 0;
    uint32_t ssm_inner = 0;
    uint32_t ssm_conv_channels = 0;

    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_ff = 0;
    uint32_t n_ff_shexp = 0;

    std::vector<bool> recurrent_layers;
    std::vector<uint32_t> ple_layers;
    uint32_t ple_ngram_size = 3;
    uint32_t ple_heads_per_ngram = 8;
    uint32_t ple_n_heads = 16;
    uint32_t ple_head_dim = 128;
    uint32_t ple_conv_k = 4;
    uint32_t ple_dil = 3;
    uint32_t ple_hist_rows = 9;
    int32_t ple_eos_token_id = 248044;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;

    static Qwen4Config from_gguf(const GgufArchive& archive);
};

struct LayerWeights {
    bool is_recurrent = true;
    bool has_ple = false;

    const TensorView* hc_attn_norm = nullptr;
    const TensorView* hc_attn_down_inject = nullptr;
    const TensorView* hc_attn_up = nullptr;
    const TensorView* hc_ffn_norm = nullptr;
    const TensorView* hc_ffn_down_inject = nullptr;
    const TensorView* hc_ffn_up = nullptr;

    // PLE (layer 1)
    const TensorView* ple_key = nullptr;
    const TensorView* ple_value = nullptr;
    const TensorView* ple_norm_key = nullptr;
    const TensorView* ple_norm_query = nullptr;
    const TensorView* ple_norm_conv = nullptr;
    const TensorView* ple_conv1d = nullptr;

    // GDN (recurrent_layers[l] == true)
    const TensorView* attn_qkv_gate = nullptr;
    const TensorView* ssm_beta_alpha = nullptr;
    const TensorView* ssm_conv1d = nullptr;
    const TensorView* ssm_a = nullptr;
    const TensorView* ssm_dt_bias = nullptr;
    const TensorView* ssm_norm = nullptr;
    const TensorView* ssm_out = nullptr;

    // QSA (recurrent_layers[l] == false)
    const TensorView* attn_q = nullptr;
    const TensorView* attn_k = nullptr;
    const TensorView* attn_v = nullptr;
    const TensorView* attn_output = nullptr;
    const TensorView* attn_q_norm = nullptr;
    const TensorView* attn_k_norm = nullptr;
    const TensorView* indexer_q_proj = nullptr;
    const TensorView* indexer_k_proj = nullptr;
    const TensorView* indexer_q_norm = nullptr;
    const TensorView* indexer_k_norm = nullptr;

    // MoE + shared expert
    const TensorView* ffn_gate_inp = nullptr;
    const TensorView* ffn_gate_exps = nullptr;
    const TensorView* ffn_up_exps = nullptr;
    const TensorView* ffn_down_exps = nullptr;
    const TensorView* ffn_gate_inp_shexp = nullptr;
    const TensorView* ffn_gate_shexp = nullptr;
    const TensorView* ffn_up_shexp = nullptr;
    const TensorView* ffn_down_shexp = nullptr;
};

struct Qwen4State {
    struct GdnState {
        std::vector<float> S;          // [ssm_v_heads, ssm_state_size, ssm_state_size]
        std::vector<float> conv_state; // [ssm_conv_channels, ssm_conv_k - 1]
    };

    struct QsaState {
        std::vector<float> k_cache;    // [pos, n_head_kv, head_dim]
        std::vector<float> v_cache;    // [pos, n_head_kv, v_head_dim]
        std::vector<float> idx_tail;   // [idx_block - 1, idx_dim]
        std::vector<float> idx_dead;   // [idx_dim]
        std::vector<float> idx_pooled; // [n_completed_blocks, idx_dim]
    };

    std::vector<GdnState> gdn;
    std::vector<QsaState> qsa;
    std::vector<float> ple_hist; // [hc_dim, ple_hist_rows]
    int32_t prev_tokens[2] = {-1, -1};
    int64_t pos = 0;
    bool kv_int8_g8 = false;

    void reset(const Qwen4Config& cfg);
};

struct LogitCandidate {
    int32_t id = -1;
    std::string token;
    float logit = 0.0f;
    float logprob = 0.0f;
    float prob = 0.0f;
};

class Qwen4Model {
public:
    static Qwen4Model load(const GgufArchive& archive);

    const Qwen4Config& config() const { return cfg_; }

    // Runs one token through all 40 trunk layers. If compute_logits is true, populates `logits_out`.
    void forward_token(int32_t token_id, Qwen4State& state, bool compute_logits,
                       std::vector<float>* logits_out, bool trace = false) const;

    std::vector<LogitCandidate> top_k_from_logits(const std::vector<float>& logits,
                                                  const Tokenizer& tok,
                                                  int top_k) const;

private:
    Qwen4Config cfg_;
    const TensorView* token_embd_ = nullptr;
    const TensorView* ple_table_ = nullptr;
    const TensorView* output_hc_norm_ = nullptr;
    const TensorView* output_hc_down_ = nullptr;
    const TensorView* output_hc_up_ = nullptr;
    const TensorView* output_ = nullptr;
    std::vector<LayerWeights> layers_;
};

} // namespace qwen4
