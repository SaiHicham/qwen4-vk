#include "qwen4/model.hpp"
#include "qwen4/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace qwen4 {
namespace {

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

void rms_norm_weighted(const float* x, const float* w, float* y, int64_t n, float eps) {
    double sum_sq = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float v = x[i];
        sum_sq += static_cast<double>(v * v);
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(n)) + eps);
    for (int64_t i = 0; i < n; ++i) {
        y[i] = x[i] * scale * w[i];
    }
}

void grouped_rms_norm_weighted(const float* x, const float* w, float* y,
                               int64_t groups, int64_t cols, float eps) {
    for (int64_t g = 0; g < groups; ++g) {
        rms_norm_weighted(x + g * cols, w + g * cols, y + g * cols, cols, eps);
    }
}

void apply_neox_rope(float* vec, int64_t n_rot, double freq_base, int64_t pos) {
    const int64_t half = n_rot / 2;
    for (int64_t i = 0; i < half; ++i) {
        const double inv_freq = 1.0 / std::pow(freq_base, static_cast<double>(2 * i) / static_cast<double>(n_rot));
        const double angle = static_cast<double>(pos) * inv_freq;
        const float c = static_cast<float>(std::cos(angle));
        const float s = static_cast<float>(std::sin(angle));
        const float a = vec[i];
        const float b = vec[i + half];
        vec[i]        = a * c - b * s;
        vec[i + half] = a * s + b * c;
    }
}

void hc_read(const Qwen4Config& cfg,
             const float* R,
             const TensorView& w_norm_view,
             const TensorView& w_down_view,
             const TensorView& w_up_view,
             bool has_inject,
             float* mixed_out,
             float* inject_out) {
    const int64_t N = cfg.n_embd;
    const int64_t HC = cfg.hc;
    const int64_t LR = cfg.hc_lr;
    const int64_t D = cfg.hc_dim;

    std::vector<float> w_norm(static_cast<size_t>(D));
    dequantize_row(w_norm_view.type, w_norm_view.data, w_norm.data(), D);

    std::vector<float> xn(static_cast<size_t>(D));
    grouped_rms_norm_weighted(R, w_norm.data(), xn.data(), HC, N, cfg.rms_eps);

    std::vector<float> lo(static_cast<size_t>(LR));
    matvec(w_down_view, 0, LR, xn.data(), lo.data());
    const float inv_hc = 1.0f / static_cast<float>(HC);
    for (int64_t k = 0; k < LR; ++k) {
        lo[k] = silu_f32(lo[k] * inv_hc);
    }

    if (has_inject && inject_out != nullptr) {
        matvec(w_down_view, LR, HC, xn.data(), inject_out);
    }

    std::vector<float> gate_raw(static_cast<size_t>(D));
    matvec(w_up_view, 0, D, lo.data(), gate_raw.data());

    std::fill(mixed_out, mixed_out + N, 0.0f);
    for (int64_t c = 0; c < HC; ++c) {
        const float* xnc = xn.data() + c * N;
        const float* grc = gate_raw.data() + c * N;
        for (int64_t d = 0; d < N; ++d) {
            mixed_out[d] += xnc[d] * sigmoid_f32(grc[d]);
        }
    }
    for (int64_t d = 0; d < N; ++d) {
        mixed_out[d] *= inv_hc;
    }
}

void hc_write(const Qwen4Config& cfg, float* R, const float* block_out, const float* inject) {
    const float inv_hc = 1.0f / static_cast<float>(cfg.hc);
    for (uint32_t c = 0; c < cfg.hc; ++c) {
        const float w = 2.0f * sigmoid_f32(inject[c] * inv_hc);
        float* rc = R + static_cast<size_t>(c) * cfg.n_embd;
        for (uint32_t d = 0; d < cfg.n_embd; ++d) {
            rc[d] += block_out[d] * w;
        }
    }
}

void quantize_dequant_kv_g8(float* vec, uint32_t n) {
    for (uint32_t base = 0; base < n; base += 8u) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < 8u; ++i) {
            amax = std::max(amax, std::fabs(vec[base + i]));
        }
        const uint16_t amax16 = fp32_to_fp16(std::min(amax, 65504.0f));
        const float sf = fp16_to_fp32(amax16) * (1.0f / 127.0f);
        if (sf > 0.0f) {
            for (uint32_t i = 0; i < 8u; ++i) {
                const int q = std::clamp(static_cast<int>(std::nearbyint(vec[base + i] / sf)), -127, 127);
                vec[base + i] = static_cast<float>(q) * sf;
            }
        } else {
            for (uint32_t i = 0; i < 8u; ++i) {
                vec[base + i] = 0.0f;
            }
        }
    }
}

void compute_ngram_rows(int32_t token_id, const int32_t prev[2], const Qwen4Config& cfg, uint32_t* rows_out) {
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

float vec_rms(const float* v, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    return static_cast<float>(std::sqrt(s / static_cast<double>(n)));
}

} // namespace

Qwen4Config Qwen4Config::from_gguf(const GgufArchive& a) {
    Qwen4Config c;
    auto req_u32 = [&](const char* k) -> uint32_t {
        auto v = a.get_u64(k);
        if (!v) throw std::runtime_error(std::string("Missing required metadata key: ") + k);
        return static_cast<uint32_t>(*v);
    };

    c.n_layers_total = req_u32("qwen4exp.block_count");
    c.n_mtp_layers   = static_cast<uint32_t>(a.get_u64("qwen4exp.nextn_predict_layers").value_or(0));
    c.n_trunk_layers = c.n_layers_total - c.n_mtp_layers;
    c.n_embd         = req_u32("qwen4exp.embedding_length");

    c.hc     = req_u32("qwen4exp.hyper_connection.count");
    c.hc_lr  = req_u32("qwen4exp.hyper_connection.low_rank");
    c.hc_dim = c.hc * c.n_embd;

    c.n_head     = req_u32("qwen4exp.attention.head_count");
    c.n_head_kv  = req_u32("qwen4exp.attention.head_count_kv");
    c.head_dim   = req_u32("qwen4exp.attention.key_length");
    c.v_head_dim = static_cast<uint32_t>(a.get_u64("qwen4exp.attention.value_length").value_or(c.head_dim));
    c.n_rot      = req_u32("qwen4exp.rope.dimension_count");
    c.rope_freq_base = a.get_f64("qwen4exp.rope.freq_base").value_or(1e7);
    c.rms_eps    = static_cast<float>(a.get_f64("qwen4exp.attention.layer_norm_rms_epsilon").value_or(1e-6));

    c.idx_n_head = req_u32("qwen4exp.attention.indexer.head_count");
    c.idx_dim    = req_u32("qwen4exp.attention.indexer.key_length");
    c.idx_top_k  = req_u32("qwen4exp.attention.indexer.top_k");

    c.ssm_conv_k     = req_u32("qwen4exp.ssm.conv_kernel");
    c.ssm_state_size = req_u32("qwen4exp.ssm.state_size");
    c.ssm_k_heads    = req_u32("qwen4exp.ssm.group_count");
    c.ssm_v_heads    = req_u32("qwen4exp.ssm.time_step_rank");
    c.ssm_inner      = req_u32("qwen4exp.ssm.inner_size");
    c.ssm_conv_channels = 2 * c.ssm_k_heads * c.ssm_state_size + c.ssm_inner;

    c.n_expert      = req_u32("qwen4exp.expert_count");
    c.n_expert_used = req_u32("qwen4exp.expert_used_count");
    c.n_ff          = req_u32("qwen4exp.expert_feed_forward_length");
    c.n_ff_shexp    = static_cast<uint32_t>(a.get_u64("qwen4exp.expert_shared_feed_forward_length").value_or(c.n_ff));

    const auto* rec = a.get_bool_array("qwen4exp.attention.recurrent_layers");
    if (!rec || rec->size() < c.n_trunk_layers) {
        throw std::runtime_error("Missing or short qwen4exp.attention.recurrent_layers");
    }
    c.recurrent_layers.assign(rec->begin(), rec->begin() + c.n_trunk_layers);

    if (auto pl = a.get_u64_list("qwen4exp.ple.layers")) {
        for (uint64_t x : *pl) c.ple_layers.push_back(static_cast<uint32_t>(x));
    }
    c.ple_ngram_size      = static_cast<uint32_t>(a.get_u64("qwen4exp.ple.ngram_size").value_or(3));
    c.ple_heads_per_ngram = static_cast<uint32_t>(a.get_u64("qwen4exp.ple.heads_per_ngram").value_or(8));
    c.ple_n_heads         = (c.ple_ngram_size - 1) * c.ple_heads_per_ngram;
    c.ple_head_dim        = static_cast<uint32_t>(a.get_u64("qwen4exp.embedding_length_per_layer_input").value_or(128));
    c.ple_conv_k          = static_cast<uint32_t>(a.get_u64("qwen4exp.ple.conv_kernel").value_or(4));
    c.ple_dil             = c.ple_ngram_size;
    c.ple_hist_rows       = (c.ple_conv_k - 1) * c.ple_ngram_size;
    c.ple_eos_token_id    = static_cast<int32_t>(a.get_i64("qwen4exp.ple.eos_token_id").value_or(248044));

    c.ple_multipliers      = a.get_u64_list("qwen4exp.ple.layer_multipliers").value_or(std::vector<uint64_t>{});
    c.ple_head_offsets     = a.get_u64_list("qwen4exp.ple.head_offsets").value_or(std::vector<uint64_t>{});
    c.ple_head_vocab_sizes = a.get_u64_list("qwen4exp.ple.head_vocab_sizes").value_or(std::vector<uint64_t>{});
    if (c.ple_multipliers.size() != c.ple_ngram_size ||
        c.ple_head_offsets.size() != c.ple_n_heads ||
        c.ple_head_vocab_sizes.size() != c.ple_n_heads) {
        throw std::runtime_error("Invalid qwen4exp.ple.* array lengths in GGUF metadata");
    }

    const TensorView& embd = a.require_tensor("token_embd.weight");
    c.vocab_size = static_cast<uint32_t>(embd.ne[1]);
    return c;
}

void Qwen4State::reset(const Qwen4Config& cfg) {
    gdn.assign(cfg.n_trunk_layers, {});
    qsa.assign(cfg.n_trunk_layers, {});
    for (uint32_t l = 0; l < cfg.n_trunk_layers; ++l) {
        if (cfg.recurrent_layers[l]) {
            gdn[l].S.assign(static_cast<size_t>(cfg.ssm_v_heads) * cfg.ssm_state_size * cfg.ssm_state_size, 0.0f);
            gdn[l].conv_state.assign(static_cast<size_t>(cfg.ssm_conv_channels) * (cfg.ssm_conv_k - 1), 0.0f);
        } else {
            qsa[l].k_cache.clear();
            qsa[l].v_cache.clear();
            qsa[l].idx_tail.assign(static_cast<size_t>(cfg.idx_block - 1) * cfg.idx_dim, 0.0f);
            qsa[l].idx_dead.assign(cfg.idx_dim, 0.0f);
            qsa[l].idx_pooled.clear();
        }
    }
    ple_hist.assign(static_cast<size_t>(cfg.hc_dim) * cfg.ple_hist_rows, 0.0f);
    mtp_qsa.k_cache.clear();
    mtp_qsa.v_cache.clear();
    mtp_qsa.idx_tail.assign(static_cast<size_t>(cfg.idx_block - 1) * cfg.idx_dim, 0.0f);
    mtp_qsa.idx_dead.assign(cfg.idx_dim, 0.0f);
    mtp_qsa.idx_pooled.clear();
    prev_tokens[0] = -1;
    prev_tokens[1] = -1;
    pos = 0;
}

void snapshot_state(const Qwen4State& state, Qwen4StateSnapshot& snap) {
    snap.gdn = state.gdn;
    auto snap_qsa = [](const Qwen4State::QsaState& q, Qwen4StateSnapshot::QsaSnap& s) {
        s.idx_tail = q.idx_tail;
        s.idx_dead = q.idx_dead;
        s.k_size = q.k_cache.size();
        s.v_size = q.v_cache.size();
        s.pooled_size = q.idx_pooled.size();
    };
    snap.qsa.resize(state.qsa.size());
    for (size_t i = 0; i < state.qsa.size(); ++i) snap_qsa(state.qsa[i], snap.qsa[i]);
    snap_qsa(state.mtp_qsa, snap.mtp_qsa);
    snap.ple_hist = state.ple_hist;
    snap.prev_tokens[0] = state.prev_tokens[0];
    snap.prev_tokens[1] = state.prev_tokens[1];
    snap.pos = state.pos;
}

void restore_state(Qwen4State& state, const Qwen4StateSnapshot& snap) {
    state.gdn = snap.gdn;
    auto restore_qsa = [](Qwen4State::QsaState& q, const Qwen4StateSnapshot::QsaSnap& s) {
        q.idx_tail = s.idx_tail;
        q.idx_dead = s.idx_dead;
        q.k_cache.resize(s.k_size);
        q.v_cache.resize(s.v_size);
        q.idx_pooled.resize(s.pooled_size);
    };
    for (size_t i = 0; i < state.qsa.size() && i < snap.qsa.size(); ++i) restore_qsa(state.qsa[i], snap.qsa[i]);
    restore_qsa(state.mtp_qsa, snap.mtp_qsa);
    state.ple_hist = snap.ple_hist;
    state.prev_tokens[0] = snap.prev_tokens[0];
    state.prev_tokens[1] = snap.prev_tokens[1];
    state.pos = snap.pos;
}

Qwen4Model Qwen4Model::load(const GgufArchive& archive) {
    Qwen4Model m;
    m.cfg_ = Qwen4Config::from_gguf(archive);

    m.token_embd_     = &archive.require_tensor("token_embd.weight");
    m.ple_table_      = &archive.require_tensor("per_layer_token_embd.weight");
    m.output_hc_norm_ = &archive.require_tensor("output_hc_norm.weight");
    m.output_hc_down_ = &archive.require_tensor("output_hc_down.weight");
    m.output_hc_up_   = &archive.require_tensor("output_hc_up.weight");
    m.output_         = &archive.require_tensor("output.weight");

    m.layers_.resize(m.cfg_.n_trunk_layers);
    for (uint32_t l = 0; l < m.cfg_.n_trunk_layers; ++l) {
        LayerWeights& lw = m.layers_[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        lw.is_recurrent = m.cfg_.recurrent_layers[l];
        lw.has_ple = std::find(m.cfg_.ple_layers.begin(), m.cfg_.ple_layers.end(), l) != m.cfg_.ple_layers.end();

        lw.hc_attn_norm        = &archive.require_tensor(p + "hc_attn_norm.weight");
        lw.hc_attn_down_inject = &archive.require_tensor(p + "hc_attn_down_inject.weight");
        lw.hc_attn_up          = &archive.require_tensor(p + "hc_attn_up.weight");
        lw.hc_ffn_norm         = &archive.require_tensor(p + "hc_ffn_norm.weight");
        lw.hc_ffn_down_inject  = &archive.require_tensor(p + "hc_ffn_down_inject.weight");
        lw.hc_ffn_up           = &archive.require_tensor(p + "hc_ffn_up.weight");

        if (lw.has_ple) {
            lw.ple_key        = &archive.require_tensor(p + "ple_key.weight");
            lw.ple_value      = &archive.require_tensor(p + "ple_value.weight");
            lw.ple_norm_key   = &archive.require_tensor(p + "ple_norm_key.weight");
            lw.ple_norm_query = &archive.require_tensor(p + "ple_norm_query.weight");
            lw.ple_norm_conv  = &archive.require_tensor(p + "ple_norm_conv.weight");
            lw.ple_conv1d     = &archive.require_tensor(p + "ple_conv1d.weight");
        }

        if (lw.is_recurrent) {
            lw.attn_qkv_gate  = &archive.require_tensor(p + "attn_qkv_gate.weight");
            lw.ssm_beta_alpha = &archive.require_tensor(p + "ssm_beta_alpha.weight");
            lw.ssm_conv1d     = &archive.require_tensor(p + "ssm_conv1d.weight");
            lw.ssm_a          = &archive.require_tensor(p + "ssm_a");
            lw.ssm_dt_bias    = &archive.require_tensor(p + "ssm_dt.bias");
            lw.ssm_norm       = &archive.require_tensor(p + "ssm_norm.weight");
            lw.ssm_out        = &archive.require_tensor(p + "ssm_out.weight");
        } else {
            lw.attn_q         = &archive.require_tensor(p + "attn_q.weight");
            lw.attn_k         = &archive.require_tensor(p + "attn_k.weight");
            lw.attn_v         = &archive.require_tensor(p + "attn_v.weight");
            lw.attn_output    = &archive.require_tensor(p + "attn_output.weight");
            lw.attn_q_norm    = &archive.require_tensor(p + "attn_q_norm.weight");
            lw.attn_k_norm    = &archive.require_tensor(p + "attn_k_norm.weight");
            lw.indexer_q_proj = &archive.require_tensor(p + "indexer.q_proj.weight");
            lw.indexer_k_proj = &archive.require_tensor(p + "indexer.k_proj.weight");
            lw.indexer_q_norm = &archive.require_tensor(p + "indexer.q_norm.weight");
            lw.indexer_k_norm = &archive.require_tensor(p + "indexer.k_norm.weight");
        }

        lw.ffn_gate_inp       = &archive.require_tensor(p + "ffn_gate_inp.weight");
        lw.ffn_gate_exps      = &archive.require_tensor(p + "ffn_gate_exps.weight");
        lw.ffn_up_exps        = &archive.require_tensor(p + "ffn_up_exps.weight");
        lw.ffn_down_exps      = &archive.require_tensor(p + "ffn_down_exps.weight");
        lw.ffn_gate_inp_shexp = &archive.require_tensor(p + "ffn_gate_inp_shexp.weight");
        lw.ffn_gate_shexp     = &archive.require_tensor(p + "ffn_gate_shexp.weight");
        lw.ffn_up_shexp       = &archive.require_tensor(p + "ffn_up_shexp.weight");
        lw.ffn_down_shexp     = &archive.require_tensor(p + "ffn_down_shexp.weight");
    }

    // NextN MTP head (blk.<n_trunk>): a QSA + MoE layer with its own hyper-connections,
    // seeded by eh_proj([enorm(emb) | hnorm(R)]) and read out through nextn.hc_head_*.
    if (m.cfg_.n_mtp_layers > 0) {
        LayerWeights& lw = m.mtp_layer_;
        const std::string p = "blk." + std::to_string(m.cfg_.n_trunk_layers) + ".";
        lw.is_recurrent = false;
        lw.has_ple = false;

        lw.hc_attn_norm        = &archive.require_tensor(p + "hc_attn_norm.weight");
        lw.hc_attn_down_inject = &archive.require_tensor(p + "hc_attn_down_inject.weight");
        lw.hc_attn_up          = &archive.require_tensor(p + "hc_attn_up.weight");
        lw.hc_ffn_norm         = &archive.require_tensor(p + "hc_ffn_norm.weight");
        lw.hc_ffn_down_inject  = &archive.require_tensor(p + "hc_ffn_down_inject.weight");
        lw.hc_ffn_up           = &archive.require_tensor(p + "hc_ffn_up.weight");

        lw.attn_q         = &archive.require_tensor(p + "attn_q.weight");
        lw.attn_k         = &archive.require_tensor(p + "attn_k.weight");
        lw.attn_v         = &archive.require_tensor(p + "attn_v.weight");
        lw.attn_output    = &archive.require_tensor(p + "attn_output.weight");
        lw.attn_q_norm    = &archive.require_tensor(p + "attn_q_norm.weight");
        lw.attn_k_norm    = &archive.require_tensor(p + "attn_k_norm.weight");
        lw.indexer_q_proj = &archive.require_tensor(p + "indexer.q_proj.weight");
        lw.indexer_k_proj = &archive.require_tensor(p + "indexer.k_proj.weight");
        lw.indexer_q_norm = &archive.require_tensor(p + "indexer.q_norm.weight");
        lw.indexer_k_norm = &archive.require_tensor(p + "indexer.k_norm.weight");

        lw.ffn_gate_inp       = &archive.require_tensor(p + "ffn_gate_inp.weight");
        lw.ffn_gate_exps      = &archive.require_tensor(p + "ffn_gate_exps.weight");
        lw.ffn_up_exps        = &archive.require_tensor(p + "ffn_up_exps.weight");
        lw.ffn_down_exps      = &archive.require_tensor(p + "ffn_down_exps.weight");
        lw.ffn_gate_inp_shexp = &archive.require_tensor(p + "ffn_gate_inp_shexp.weight");
        lw.ffn_gate_shexp     = &archive.require_tensor(p + "ffn_gate_shexp.weight");
        lw.ffn_up_shexp       = &archive.require_tensor(p + "ffn_up_shexp.weight");
        lw.ffn_down_shexp     = &archive.require_tensor(p + "ffn_down_shexp.weight");

        m.mtp_eh_proj_      = &archive.require_tensor(p + "nextn.eh_proj.weight");
        m.mtp_enorm_        = &archive.require_tensor(p + "nextn.enorm.weight");
        m.mtp_hnorm_        = &archive.require_tensor(p + "nextn.hnorm.weight");
        m.mtp_hc_head_norm_ = &archive.require_tensor(p + "nextn.hc_head_norm.weight");
        m.mtp_hc_head_down_ = &archive.require_tensor(p + "nextn.hc_head_down.weight");
        m.mtp_hc_head_up_   = &archive.require_tensor(p + "nextn.hc_head_up.weight");
    }

    return m;
}

void Qwen4Model::qsa_attention_forward(const LayerWeights& lw, Qwen4State::QsaState& qst,
                                       int64_t pos, bool kv_int8_g8,
                                       const std::vector<float>& mixed,
                                       std::vector<float>& block_out, bool trace) const {
    (void) trace;
    const uint32_t N = cfg_.n_embd;
    // QSA full attention + sparse indexer
    const uint32_t NH = cfg_.n_head;
    const uint32_t NKV = cfg_.n_head_kv;
    const uint32_t HD = cfg_.head_dim;
    const uint32_t VD = cfg_.v_head_dim;
    const uint32_t IDH = cfg_.idx_n_head;
    const uint32_t IDD = cfg_.idx_dim;
    const uint32_t IB = cfg_.idx_block;

    std::vector<float> q_full(static_cast<size_t>(NH) * 2 * HD);
    std::vector<float> k_cur(static_cast<size_t>(NKV) * HD);
    std::vector<float> v_cur(static_cast<size_t>(NKV) * VD);
    matvec(*lw.attn_q, 0, static_cast<int64_t>(NH) * 2 * HD, mixed.data(), q_full.data());
    matvec(*lw.attn_k, 0, static_cast<int64_t>(NKV) * HD, mixed.data(), k_cur.data());
    matvec(*lw.attn_v, 0, static_cast<int64_t>(NKV) * VD, mixed.data(), v_cur.data());

    std::vector<float> q_norm_w(HD), k_norm_w(HD);
    dequantize_row(lw.attn_q_norm->type, lw.attn_q_norm->data, q_norm_w.data(), HD);
    dequantize_row(lw.attn_k_norm->type, lw.attn_k_norm->data, k_norm_w.data(), HD);

    std::vector<float> q_cur(static_cast<size_t>(NH) * HD);
    std::vector<float> q_gate(static_cast<size_t>(NH) * HD);
    for (uint32_t h = 0; h < NH; ++h) {
        const float* src_q = q_full.data() + static_cast<size_t>(h) * 2 * HD;
        const float* src_g = src_q + HD;
        float* dst_q = q_cur.data() + static_cast<size_t>(h) * HD;
        float* dst_g = q_gate.data() + static_cast<size_t>(h) * HD;
        rms_norm_weighted(src_q, q_norm_w.data(), dst_q, HD, cfg_.rms_eps);
        apply_neox_rope(dst_q, cfg_.n_rot, cfg_.rope_freq_base, pos);
        std::memcpy(dst_g, src_g, HD * sizeof(float));
    }
    for (uint32_t kh = 0; kh < NKV; ++kh) {
        float* kp = k_cur.data() + static_cast<size_t>(kh) * HD;
        rms_norm_weighted(kp, k_norm_w.data(), kp, HD, cfg_.rms_eps);
        apply_neox_rope(kp, cfg_.n_rot, cfg_.rope_freq_base, pos);
    }

    if (kv_int8_g8) {
        for (uint32_t kh = 0; kh < NKV; ++kh) {
            quantize_dequant_kv_g8(k_cur.data() + static_cast<size_t>(kh) * HD, HD);
            quantize_dequant_kv_g8(v_cur.data() + static_cast<size_t>(kh) * VD, VD);
        }
    }

    qst.k_cache.insert(qst.k_cache.end(), k_cur.begin(), k_cur.end());
    qst.v_cache.insert(qst.v_cache.end(), v_cur.begin(), v_cur.end());

    // Indexer key update & selection
    std::vector<float> idx_raw(IDD), q_idx(static_cast<size_t>(IDH) * IDD);
    matvec(*lw.indexer_k_proj, 0, IDD, mixed.data(), idx_raw.data());
    matvec(*lw.indexer_q_proj, 0, static_cast<int64_t>(IDH) * IDD, mixed.data(), q_idx.data());

    std::vector<float> iq_norm_w(IDD), ik_norm_w(IDD);
    dequantize_row(lw.indexer_q_norm->type, lw.indexer_q_norm->data, iq_norm_w.data(), IDD);
    dequantize_row(lw.indexer_k_norm->type, lw.indexer_k_norm->data, ik_norm_w.data(), IDD);

    for (uint32_t h = 0; h < IDH; ++h) {
        float* qp = q_idx.data() + static_cast<size_t>(h) * IDD;
        rms_norm_weighted(qp, iq_norm_w.data(), qp, IDD, cfg_.rms_eps);
        apply_neox_rope(qp, cfg_.n_rot, cfg_.rope_freq_base, pos);
    }

    if (pos == 0) {
        rms_norm_weighted(idx_raw.data(), ik_norm_w.data(), qst.idx_dead.data(), IDD, cfg_.rms_eps);
    }
    const uint32_t slot = static_cast<uint32_t>(pos % IB);
    if (slot < IB - 1) {
        std::memcpy(qst.idx_tail.data() + static_cast<size_t>(slot) * IDD,
                    idx_raw.data(), IDD * sizeof(float));
    } else {
        std::vector<float> mean_key(IDD, 0.0f);
        for (uint32_t s = 0; s < IB - 1; ++s) {
            const float* tp = qst.idx_tail.data() + static_cast<size_t>(s) * IDD;
            for (uint32_t d = 0; d < IDD; ++d) mean_key[d] += tp[d];
        }
        for (uint32_t d = 0; d < IDD; ++d) {
            mean_key[d] = (mean_key[d] + idx_raw[d]) / static_cast<float>(IB);
        }
        rms_norm_weighted(mean_key.data(), ik_norm_w.data(), mean_key.data(), IDD, cfg_.rms_eps);
        const int64_t b_pos = (pos / IB) * IB;
        apply_neox_rope(mean_key.data(), cfg_.n_rot, cfg_.rope_freq_base, b_pos);
        qst.idx_pooled.insert(qst.idx_pooled.end(), mean_key.begin(), mean_key.end());
    }

    const int64_t n_kv = pos + 1;
    const int64_t sel_cap = static_cast<int64_t>(cfg_.idx_top_k) + IB - 1;
    std::vector<int32_t> selected_ids;
    if (n_kv <= sel_cap) {
        selected_ids.resize(static_cast<size_t>(n_kv));
        std::iota(selected_ids.begin(), selected_ids.end(), 0);
    } else {
        const int64_t n_bid = n_kv / IB;
        std::vector<std::pair<float, int32_t>> scored;
        scored.reserve(static_cast<size_t>(n_kv));
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t cb = j / IB;
            const float* kp = (cb < n_bid)
                                  ? (qst.idx_pooled.data() + static_cast<size_t>(cb) * IDD)
                                  : qst.idx_dead.data();
            float sc = 0.0f;
            for (uint32_t h = 0; h < IDH; ++h) {
                const float* qp = q_idx.data() + static_cast<size_t>(h) * IDD;
                double d = 0.0;
                for (uint32_t i = 0; i < IDD; ++i) d += static_cast<double>(kp[i]) * static_cast<double>(qp[i]);
                if (d > 0.0) sc += static_cast<float>(d);
            }
            if (j >= n_bid * IB) sc += 1e9f;
            scored.emplace_back(sc, static_cast<int32_t>(j));
        }
        std::partial_sort(scored.begin(), scored.begin() + sel_cap, scored.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        selected_ids.resize(static_cast<size_t>(sel_cap));
        for (int64_t i = 0; i < sel_cap; ++i) selected_ids[static_cast<size_t>(i)] = scored[static_cast<size_t>(i)].second;
        std::sort(selected_ids.begin(), selected_ids.end());
    }

    // GQA attend over selected_ids
    const uint32_t q_per_kv = NH / NKV;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    std::vector<float> attn_gated(static_cast<size_t>(NH) * VD);
    std::vector<double> scores(selected_ids.size());

    for (uint32_t qh = 0; qh < NH; ++qh) {
        const uint32_t kh = qh / q_per_kv;
        const float* qp = q_cur.data() + static_cast<size_t>(qh) * HD;

        double max_s = -std::numeric_limits<double>::infinity();
        for (size_t si = 0; si < selected_ids.size(); ++si) {
            const size_t c = static_cast<size_t>(selected_ids[si]);
            const float* kp = qst.k_cache.data() + (c * NKV + kh) * HD;
            double dot = 0.0;
            for (uint32_t d = 0; d < HD; ++d) {
                dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
            }
            scores[si] = dot * static_cast<double>(attn_scale);
            if (scores[si] > max_s) max_s = scores[si];
        }

        double sum_exp = 0.0;
        for (size_t si = 0; si < selected_ids.size(); ++si) {
            scores[si] = std::exp(scores[si] - max_s);
            sum_exp += scores[si];
        }

        std::vector<double> acc(VD, 0.0);
        for (size_t si = 0; si < selected_ids.size(); ++si) {
            const double w = scores[si] / sum_exp;
            const size_t c = static_cast<size_t>(selected_ids[si]);
            const float* vp = qst.v_cache.data() + (c * NKV + kh) * VD;
            for (uint32_t d = 0; d < VD; ++d) {
                acc[d] += w * static_cast<double>(vp[d]);
            }
        }

        const float* gp = q_gate.data() + static_cast<size_t>(qh) * VD;
        float* out_p = attn_gated.data() + static_cast<size_t>(qh) * VD;
        for (uint32_t d = 0; d < VD; ++d) {
            out_p[d] = static_cast<float>(acc[d]) * sigmoid_f32(gp[d]);
        }
    }

    matvec(*lw.attn_output, 0, N, attn_gated.data(), block_out.data());
}

void Qwen4Model::moe_forward(const LayerWeights& lw, const std::vector<float>& mixed,
                             std::vector<float>& block_out, uint32_t* top1_id, float* top1_w) const {
    const uint32_t N = cfg_.n_embd;
// 3f. MoE routing (256 experts, softmax all, top-8, renormalized)
std::vector<float> r_logits(cfg_.n_expert);
matvec(*lw.ffn_gate_inp, 0, cfg_.n_expert, mixed.data(), r_logits.data());

float r_max = -std::numeric_limits<float>::infinity();
for (uint32_t e = 0; e < cfg_.n_expert; ++e) r_max = std::max(r_max, r_logits[e]);
std::vector<double> r_exp(cfg_.n_expert);
double r_sum = 0.0;
for (uint32_t e = 0; e < cfg_.n_expert; ++e) {
    r_exp[e] = std::exp(static_cast<double>(r_logits[e]) - static_cast<double>(r_max));
    r_sum += r_exp[e];
}
std::vector<float> r_prob(cfg_.n_expert);
const float inv_rsum = static_cast<float>(1.0 / r_sum);
for (uint32_t e = 0; e < cfg_.n_expert; ++e) {
    r_prob[e] = static_cast<float>(r_exp[e] * inv_rsum);
}

std::vector<uint32_t> top_ids(cfg_.n_expert_used);
std::vector<float> top_weights(cfg_.n_expert_used);
std::vector<uint8_t> taken(cfg_.n_expert, 0);
double top_sum = 0.0;
for (uint32_t k = 0; k < cfg_.n_expert_used; ++k) {
    float best_v = -std::numeric_limits<float>::infinity();
    uint32_t best_i = 0;
    for (uint32_t e = 0; e < cfg_.n_expert; ++e) {
        if (!taken[e] && r_prob[e] > best_v) {
            best_v = r_prob[e];
            best_i = e;
        }
    }
    taken[best_i] = 1;
    top_ids[k] = best_i;
    top_weights[k] = best_v;
    top_sum += static_cast<double>(best_v);
}
const double denom = std::max(top_sum, 1.0 / 16384.0);
for (uint32_t k = 0; k < cfg_.n_expert_used; ++k) {
    top_weights[k] = static_cast<float>(static_cast<double>(top_weights[k]) / denom);
}

std::vector<double> moe_accum(N, 0.0);
std::vector<float> eg(cfg_.n_ff), eu(cfg_.n_ff), ed(N);
for (uint32_t k = 0; k < cfg_.n_expert_used; ++k) {
    const uint32_t eid = top_ids[k];
    matvec_expert(*lw.ffn_gate_exps, eid, mixed.data(), eg.data());
    matvec_expert(*lw.ffn_up_exps, eid, mixed.data(), eu.data());
    for (uint32_t j = 0; j < cfg_.n_ff; ++j) {
        eg[j] = silu_f32(eg[j]) * eu[j];
    }
    matvec_expert(*lw.ffn_down_exps, eid, eg.data(), ed.data());
    const double w = static_cast<double>(top_weights[k]);
    for (uint32_t d = 0; d < N; ++d) {
        moe_accum[d] += w * static_cast<double>(ed[d]);
    }
}

// 3g. Shared expert + scalar gate
std::vector<float> sg(cfg_.n_ff_shexp), su(cfg_.n_ff_shexp), sd(N);
matvec(*lw.ffn_gate_shexp, 0, cfg_.n_ff_shexp, mixed.data(), sg.data());
matvec(*lw.ffn_up_shexp, 0, cfg_.n_ff_shexp, mixed.data(), su.data());
for (uint32_t j = 0; j < cfg_.n_ff_shexp; ++j) {
    sg[j] = silu_f32(sg[j]) * su[j];
}
matvec(*lw.ffn_down_shexp, 0, N, sg.data(), sd.data());

const float sh_gate = sigmoid_f32(
    dot_quant_row(lw.ffn_gate_inp_shexp->type, lw.ffn_gate_inp_shexp->data, mixed.data(), N));

for (uint32_t d = 0; d < N; ++d) {
    block_out[d] = static_cast<float>(moe_accum[d] + static_cast<double>(sd[d] * sh_gate));
}

    if (top1_id) *top1_id = top_ids[0];
    if (top1_w) *top1_w = top_weights[0];
}

void Qwen4Model::forward_token(int32_t token_id, Qwen4State& state, bool compute_logits,
                               std::vector<float>* logits_out, bool trace,
                               std::vector<float>* hc_residual_out) const {
    const uint32_t N = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const uint32_t D = cfg_.hc_dim;

    // 1. Embedding lookup & broadcast into 4-stream residual stack R[4][N]
    std::vector<float> emb(N);
    dequantize_row(token_embd_->type, token_embd_->row_ptr(static_cast<uint64_t>(token_id)), emb.data(), N);

    std::vector<float> R(D);
    for (uint32_t c = 0; c < HC; ++c) {
        std::memcpy(R.data() + static_cast<size_t>(c) * N, emb.data(), N * sizeof(float));
    }

    // 2. PLE n-gram hash & table gather
    std::vector<uint32_t> ple_rows(cfg_.ple_n_heads);
    compute_ngram_rows(token_id, state.prev_tokens, cfg_, ple_rows.data());
    std::vector<float> ple_emb(N);
    for (uint32_t h = 0; h < cfg_.ple_n_heads; ++h) {
        dequantize_row(ple_table_->type,
                       ple_table_->row_ptr(ple_rows[h]),
                       ple_emb.data() + static_cast<size_t>(h) * cfg_.ple_head_dim,
                       cfg_.ple_head_dim);
    }

    if (trace) {
        std::printf("[trace pos=%lld tok=%d] emb_rms=%.6f ple_row0=%u ple_rms=%.6f\n",
                    static_cast<long long>(state.pos), token_id,
                    vec_rms(emb.data(), N), ple_rows[0], vec_rms(ple_emb.data(), N));
    }

    // Advance token window for next token AFTER hashing this token
    state.prev_tokens[0] = state.prev_tokens[1];
    state.prev_tokens[1] = token_id;

    // Reusable per-layer buffers
    std::vector<float> mixed(N);
    std::vector<float> block_out(N);
    std::vector<float> inject(HC);
    uint32_t top1_id = 0;
    float top1_w = 0.0f;

    // 3. 40-layer trunk
    for (uint32_t l = 0; l < cfg_.n_trunk_layers; ++l) {
        const LayerWeights& lw = layers_[l];

        // 3a. PLE block (layer 1 only, before hc_attn_read)
        if (lw.has_ple) {
            std::vector<float> key_raw(D), key(D), query(D), value(N);
            std::vector<float> w_nk(D), w_nq(D), w_nc(D);
            dequantize_row(lw.ple_norm_key->type, lw.ple_norm_key->data, w_nk.data(), D);
            dequantize_row(lw.ple_norm_query->type, lw.ple_norm_query->data, w_nq.data(), D);
            dequantize_row(lw.ple_norm_conv->type, lw.ple_norm_conv->data, w_nc.data(), D);

            matvec(*lw.ple_key, 0, D, ple_emb.data(), key_raw.data());
            grouped_rms_norm_weighted(key_raw.data(), w_nk.data(), key.data(), HC, N, cfg_.rms_eps);
            grouped_rms_norm_weighted(R.data(), w_nq.data(), query.data(), HC, N, cfg_.rms_eps);
            matvec(*lw.ple_value, 0, N, ple_emb.data(), value.data());

            const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(N));
            std::vector<float> gated(D);
            for (uint32_t c = 0; c < HC; ++c) {
                double dot = 0.0;
                const float* kc = key.data() + static_cast<size_t>(c) * N;
                const float* qc = query.data() + static_cast<size_t>(c) * N;
                for (uint32_t d = 0; d < N; ++d) {
                    dot += static_cast<double>(kc[d] * qc[d]);
                }
                const float s = static_cast<float>(dot) * inv_sqrt_n;
                const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
                const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
                const float gate = sigmoid_f32(sgn * mag);
                float* gc = gated.data() + static_cast<size_t>(c) * N;
                for (uint32_t d = 0; d < N; ++d) {
                    gc[d] = value[d] * gate;
                }
            }

            std::vector<float> normalized(D);
            grouped_rms_norm_weighted(gated.data(), w_nc.data(), normalized.data(), HC, N, cfg_.rms_eps);

            std::vector<float> conv_w(static_cast<size_t>(D) * cfg_.ple_conv_k);
            dequantize_row(lw.ple_conv1d->type, lw.ple_conv1d->data, conv_w.data(),
                           static_cast<int64_t>(D) * cfg_.ple_conv_k);

            const int32_t kern = static_cast<int32_t>(cfg_.ple_conv_k);
            const int32_t dil = static_cast<int32_t>(cfg_.ple_dil);
            const int32_t nhist = static_cast<int32_t>(cfg_.ple_hist_rows);

            for (uint32_t c = 0; c < D; ++c) {
                float acc = 0.0f;
                const float* kw = conv_w.data() + static_cast<size_t>(c) * kern;
                float* hcol = state.ple_hist.data() + static_cast<size_t>(c) * nhist;
                for (int32_t k = 0; k < kern; ++k) {
                    const int32_t row = nhist - (kern - 1 - k) * dil;
                    const float v = (row == nhist) ? normalized[c] : hcol[row];
                    acc += kw[k] * v;
                }
                const float conv_out = silu_f32(acc);
                R[c] = R[c] + gated[c] + conv_out;

                for (int32_t r = 0; r + 1 < nhist; ++r) hcol[r] = hcol[r + 1];
                hcol[nhist - 1] = normalized[c];
            }
        }

        // 3b. Attention hyper-connection read
        hc_read(cfg_, R.data(), *lw.hc_attn_norm, *lw.hc_attn_down_inject, *lw.hc_attn_up,
                true, mixed.data(), inject.data());

        // 3c. Token mixer
        if (lw.is_recurrent) {
            // Gated DeltaNet
            const uint32_t C = cfg_.ssm_conv_channels;
            const uint32_t V = cfg_.ssm_inner;
            const uint32_t S = cfg_.ssm_state_size;
            const uint32_t hk = cfg_.ssm_k_heads;
            const uint32_t hv = cfg_.ssm_v_heads;

            std::vector<float> qkv(C), z(V);
            matvec(*lw.attn_qkv_gate, 0, C, mixed.data(), qkv.data());
            matvec(*lw.attn_qkv_gate, C, V, mixed.data(), z.data());

            std::vector<float> conv_w(static_cast<size_t>(C) * cfg_.ssm_conv_k);
            dequantize_row(lw.ssm_conv1d->type, lw.ssm_conv1d->data, conv_w.data(),
                           static_cast<int64_t>(C) * cfg_.ssm_conv_k);

            auto& gst = state.gdn[l];
            const uint32_t nh = cfg_.ssm_conv_k - 1;
            std::vector<float> h(C);
            for (uint32_t c = 0; c < C; ++c) {
                float* hcol = gst.conv_state.data() + static_cast<size_t>(c) * nh;
                const float* kw = conv_w.data() + static_cast<size_t>(c) * cfg_.ssm_conv_k;
                float sum = hcol[0] * kw[0] + hcol[1] * kw[1] + hcol[2] * kw[2] + qkv[c] * kw[3];
                hcol[0] = hcol[1];
                hcol[1] = hcol[2];
                hcol[2] = qkv[c];
                h[c] = silu_f32(sum);
            }

            float* q_ptr = h.data();
            float* k_ptr = h.data() + static_cast<size_t>(hk) * S;
            float* v_ptr = h.data() + static_cast<size_t>(2 * hk) * S;

            for (uint32_t qh = 0; qh < hk; ++qh) {
                float* qh_p = q_ptr + static_cast<size_t>(qh) * S;
                float* kh_p = k_ptr + static_cast<size_t>(qh) * S;
                double sq_q = 0.0, sq_k = 0.0;
                for (uint32_t i = 0; i < S; ++i) {
                    sq_q += static_cast<double>(qh_p[i]) * static_cast<double>(qh_p[i]);
                    sq_k += static_cast<double>(kh_p[i]) * static_cast<double>(kh_p[i]);
                }
                const float inv_q = (1.0f / std::sqrt(static_cast<float>(sq_q) + cfg_.rms_eps)) /
                                    std::sqrt(static_cast<float>(S));
                const float inv_k = 1.0f / std::sqrt(static_cast<float>(sq_k) + cfg_.rms_eps);
                for (uint32_t i = 0; i < S; ++i) {
                    qh_p[i] *= inv_q;
                    kh_p[i] *= inv_k;
                }
            }

            std::vector<float> beta(hv), alpha(hv), dt_bias(hv), ssm_a(hv), ssm_norm(S);
            matvec(*lw.ssm_beta_alpha, 0, hv, mixed.data(), beta.data());
            matvec(*lw.ssm_beta_alpha, hv, hv, mixed.data(), alpha.data());
            dequantize_row(lw.ssm_dt_bias->type, lw.ssm_dt_bias->data, dt_bias.data(), hv);
            dequantize_row(lw.ssm_a->type, lw.ssm_a->data, ssm_a.data(), hv);
            dequantize_row(lw.ssm_norm->type, lw.ssm_norm->data, ssm_norm.data(), S);

            std::vector<float> o(V);
            for (uint32_t vh = 0; vh < hv; ++vh) {
                const float b_val = sigmoid_f32(beta[vh]);
                const float a_in = alpha[vh] + dt_bias[vh];
                const float sp = (a_in > 20.0f) ? a_in : std::log1pf(std::exp(a_in));
                const float dec = std::exp(sp * ssm_a[vh]);

                const uint32_t qh = vh % hk; // tiled pairing (llama.cpp GGUF converter reorders GDN value heads)
                const float* qh_p = q_ptr + static_cast<size_t>(qh) * S;
                const float* kh_p = k_ptr + static_cast<size_t>(qh) * S;
                const float* vh_p = v_ptr + static_cast<size_t>(vh) * S;
                float* Smat = gst.S.data() + static_cast<size_t>(vh) * S * S;
                float* oh_p = o.data() + static_cast<size_t>(vh) * S;

                for (uint32_t j = 0; j < S; ++j) {
                    double sk = 0.0;
                    for (uint32_t i = 0; i < S; ++i) {
                        const float s_dec = Smat[static_cast<size_t>(i) * S + j] * dec;
                        Smat[static_cast<size_t>(i) * S + j] = s_dec;
                        sk += static_cast<double>(s_dec) * static_cast<double>(kh_p[i]);
                    }
                    const float delta = (vh_p[j] - static_cast<float>(sk)) * b_val;
                    double attn_j = 0.0;
                    for (uint32_t i = 0; i < S; ++i) {
                        const float s_new = Smat[static_cast<size_t>(i) * S + j] + kh_p[i] * delta;
                        Smat[static_cast<size_t>(i) * S + j] = s_new;
                        attn_j += static_cast<double>(s_new) * static_cast<double>(qh_p[i]);
                    }
                    oh_p[j] = static_cast<float>(attn_j);
                }
            }

            std::vector<float> y(V);
            for (uint32_t vh = 0; vh < hv; ++vh) {
                const float* oh_p = o.data() + static_cast<size_t>(vh) * S;
                const float* zh_p = z.data() + static_cast<size_t>(vh) * S;
                float* yh_p = y.data() + static_cast<size_t>(vh) * S;
                rms_norm_weighted(oh_p, ssm_norm.data(), yh_p, S, cfg_.rms_eps);
                for (uint32_t j = 0; j < S; ++j) {
                    yh_p[j] *= sigmoid_f32(zh_p[j]);
                }
            }

            matvec(*lw.ssm_out, 0, N, y.data(), block_out.data());
        } else {
            qsa_attention_forward(lw, state.qsa[l], state.pos, state.kv_int8_g8, mixed, block_out);
        }

        // 3d. Attention hyper-connection write
        hc_write(cfg_, R.data(), block_out.data(), inject.data());

        // 3e. FFN hyper-connection read
        hc_read(cfg_, R.data(), *lw.hc_ffn_norm, *lw.hc_ffn_down_inject, *lw.hc_ffn_up,
                true, mixed.data(), inject.data());

        moe_forward(lw, mixed, block_out, trace ? &top1_id : nullptr, trace ? &top1_w : nullptr);
        // 3h. FFN hyper-connection write
        hc_write(cfg_, R.data(), block_out.data(), inject.data());

        if (trace && (l == 0 || l == 1 || l == 3 || l == cfg_.n_trunk_layers - 1)) {
            std::printf("[trace pos=%lld L=%u (%s)] R_rms=%.6f top0=%u(%.4f)\n",
                        static_cast<long long>(state.pos), l, lw.is_recurrent ? "GDN" : "QSA",
                        vec_rms(R.data(), D), top1_id, top1_w);
        }
    }

    if (hc_residual_out) *hc_residual_out = R;

    state.pos += 1;

    if (!compute_logits || logits_out == nullptr) return;

    // 4. Final hyper-connection mix -> LM head projection
    std::vector<float> final_hidden(N);
    hc_read(cfg_, R.data(), *output_hc_norm_, *output_hc_down_, *output_hc_up_,
            false, final_hidden.data(), nullptr);

    logits_out->resize(cfg_.vocab_size);
    matvec(*output_, 0, cfg_.vocab_size, final_hidden.data(), logits_out->data());
}

void Qwen4Model::forward_mtp(int32_t token_id, const std::vector<float>& seed_R, Qwen4State& state,
                             int64_t pos, std::vector<float>* logits_out,
                             std::vector<float>* mtp_R_out, bool trace) const {
    if (!mtp_available()) throw std::runtime_error("MTP head is not loaded");
    const uint32_t N = cfg_.n_embd;
    const uint32_t HC = cfg_.hc;
    const uint32_t D = cfg_.hc_dim;

    // 1. Seed fusion: R[c] = E * enorm(emb) + H * hnorm(R_seed[c])   (eh_proj = [E | H])
    std::vector<float> emb(N);
    dequantize_row(token_embd_->type, token_embd_->row_ptr(static_cast<uint64_t>(token_id)), emb.data(), N);

    std::vector<float> en(N);
    {
        std::vector<float> w(N);
        dequantize_row(mtp_enorm_->type, mtp_enorm_->data, w.data(), N);
        rms_norm_weighted(emb.data(), w.data(), en.data(), N, cfg_.rms_eps);
    }
    std::vector<float> hn(D);
    {
        std::vector<float> w(D);
        dequantize_row(mtp_hnorm_->type, mtp_hnorm_->data, w.data(), D);
        grouped_rms_norm_weighted(seed_R.data(), w.data(), hn.data(), HC, N, cfg_.rms_eps);
    }

    std::vector<float> R(D), cat(static_cast<size_t>(2) * N), fused(N);
    for (uint32_t c = 0; c < HC; ++c) {
        std::memcpy(cat.data(), en.data(), N * sizeof(float));
        std::memcpy(cat.data() + N, hn.data() + static_cast<size_t>(c) * N, N * sizeof(float));
        matvec(*mtp_eh_proj_, 0, N, cat.data(), fused.data());
        std::memcpy(R.data() + static_cast<size_t>(c) * N, fused.data(), N * sizeof(float));
    }

    // 2. The MTP block itself: a QSA + MoE layer with hyper-connections.
    std::vector<float> mixed(N), block_out(N), inject(HC);
    hc_read(cfg_, R.data(), *mtp_layer_.hc_attn_norm, *mtp_layer_.hc_attn_down_inject,
            *mtp_layer_.hc_attn_up, true, mixed.data(), inject.data());
    qsa_attention_forward(mtp_layer_, state.mtp_qsa, pos, state.kv_int8_g8, mixed, block_out, trace);
    hc_write(cfg_, R.data(), block_out.data(), inject.data());

    hc_read(cfg_, R.data(), *mtp_layer_.hc_ffn_norm, *mtp_layer_.hc_ffn_down_inject,
            *mtp_layer_.hc_ffn_up, true, mixed.data(), inject.data());
    moe_forward(mtp_layer_, mixed, block_out);
    hc_write(cfg_, R.data(), block_out.data(), inject.data());

    // 3. nextn.hc_head_* mix -> shared LM head, restricted to the draft vocab.
    std::vector<float> hidden(N);
    hc_read(cfg_, R.data(), *mtp_hc_head_norm_, *mtp_hc_head_down_, *mtp_hc_head_up_,
            false, hidden.data(), nullptr);

    if (logits_out) {
        logits_out->assign(cfg_.vocab_size, -std::numeric_limits<float>::infinity());
        if (draft_vocab_.empty()) {
            matvec(*output_, 0, cfg_.vocab_size, hidden.data(), logits_out->data());
        } else {
            for (int32_t id : draft_vocab_) {
                if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size) continue;
                (*logits_out)[static_cast<size_t>(id)] =
                    dot_quant_row(output_->type, output_->row_ptr(static_cast<uint64_t>(id)),
                                  hidden.data(), N);
            }
        }
    }
    if (mtp_R_out) *mtp_R_out = std::move(R);
}

std::vector<LogitCandidate> Qwen4Model::top_k_from_logits(const std::vector<float>& logits,
                                                          const Tokenizer& tok,
                                                          int top_k) const {
    if (logits.empty() || top_k <= 0) return {};
    const size_t V = logits.size();
    const size_t k = std::min<size_t>(static_cast<size_t>(top_k), V);

    float max_logit = -std::numeric_limits<float>::infinity();
    for (float v : logits) {
        if (v > max_logit) max_logit = v;
    }

    double sum_exp = 0.0;
    for (float v : logits) {
        sum_exp += std::exp(static_cast<double>(v) - static_cast<double>(max_logit));
    }
    const double log_denom = static_cast<double>(max_logit) + std::log(sum_exp);

    std::vector<size_t> indices(V);
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(k), indices.end(),
                      [&](size_t a, size_t b) {
                          if (logits[a] != logits[b]) return logits[a] > logits[b];
                          return a < b;
                      });

    std::vector<LogitCandidate> out;
    out.reserve(k);
    for (size_t i = 0; i < k; ++i) {
        const size_t idx = indices[i];
        const float lg = logits[idx];
        const double lp = static_cast<double>(lg) - log_denom;
        LogitCandidate cand;
        cand.id = static_cast<int32_t>(idx);
        cand.token = tok.decode_token(cand.id);
        cand.logit = lg;
        cand.logprob = static_cast<float>(lp);
        cand.prob = static_cast<float>(std::exp(lp));
        out.push_back(std::move(cand));
    }
    return out;
}

} // namespace qwen4
