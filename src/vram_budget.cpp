#include "qwen4/vram_budget.hpp"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace qwen4 {
namespace {

bool ends_with(const std::string& s, const char* suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

bool starts_with(const std::string& s, const char* prefix) {
    const size_t plen = std::strlen(prefix);
    return s.size() >= plen && s.compare(0, plen, prefix) == 0;
}

std::string fmt_mib(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MiB";
    return oss.str();
}

} // namespace

uint64_t VramBudgetPlan::remaining_for_experts(uint64_t kv_and_indexer_bytes) const {
    const uint64_t fixed = hot_trunk_bytes + gdn_state_bytes + scratch_and_reserve_bytes + kv_and_indexer_bytes;
    if (fixed >= available_vram_budget_bytes) return 0;
    return available_vram_budget_bytes - fixed;
}

uint32_t VramBudgetPlan::estimated_cached_experts(uint64_t kv_and_indexer_bytes) const {
    if (routed_experts_total_count == 0 || routed_experts_total_bytes == 0) return 0;
    const uint64_t rem = remaining_for_experts(kv_and_indexer_bytes);
    const double avg_expert_bytes =
        static_cast<double>(routed_experts_total_bytes) / static_cast<double>(routed_experts_total_count);
    const auto fit = static_cast<uint64_t>(static_cast<double>(rem) / avg_expert_bytes);
    return static_cast<uint32_t>(std::min<uint64_t>(fit, routed_experts_total_count));
}

VramBudgetPlan plan_vram_budget(const GgufArchive& archive, const VkProbeResult* vk_opt) {
    VramBudgetPlan plan;
    if (vk_opt && vk_opt->success) {
        plan.total_vram_bytes = vk_opt->device_local_vram_size();
        plan.available_vram_budget_bytes = vk_opt->device_local_vram_budget();
    } else {
        plan.total_vram_bytes = 8ull * 1024 * 1024 * 1024;
        plan.available_vram_budget_bytes = 7350ull * 1024 * 1024;
    }

    const uint64_t n_layers_total = archive.get_u64("qwen4exp.block_count").value_or(41);
    const uint64_t n_mtp = archive.get_u64("qwen4exp.nextn_predict_layers").value_or(1);
    const uint64_t n_trunk = n_layers_total > n_mtp ? n_layers_total - n_mtp : n_layers_total;
    const uint64_t n_experts = archive.get_u64("qwen4exp.expert_count").value_or(256);

    VramBucket b_embd{"token_embd", 0, 0, "Host RAM (CPU gather)"};
    VramBucket b_ple_table{"per_layer_token_embd", 0, 0, "Host mmap / SSD direct"};
    VramBucket b_head{"output + output_hc", 0, 0, "VRAM resident (hot)"};
    VramBucket b_hc{"trunk hyper-connections (40x)", 0, 0, "VRAM resident (hot)"};
    VramBucket b_gdn{"trunk GDN mixers (30x)", 0, 0, "VRAM resident (hot)"};
    VramBucket b_qsa{"trunk QSA + indexer (10x)", 0, 0, "VRAM resident (hot)"};
    VramBucket b_ple_w{"layer-1 PLE weights", 0, 0, "VRAM resident (hot)"};
    VramBucket b_moe_hot{"trunk routers + shared experts (40x)", 0, 0, "VRAM resident (hot)"};
    VramBucket b_experts{"trunk routed experts (40x256=10,240)", 0, 0, "VRAM LRU cache + Host/CPU spill"};
    VramBucket b_mtp{"blk.40 MTP head", 0, 0, "Optional (Host or VRAM)"};

    const std::string mtp_prefix = "blk." + std::to_string(n_trunk) + ".";

    for (const auto& t : archive.tensors()) {
        if (t.name == "token_embd.weight") {
            b_embd.bytes += t.nbytes;
            b_embd.tensor_count++;
        } else if (t.name == "per_layer_token_embd.weight") {
            b_ple_table.bytes += t.nbytes;
            b_ple_table.tensor_count++;
        } else if (starts_with(t.name, mtp_prefix.c_str())) {
            b_mtp.bytes += t.nbytes;
            b_mtp.tensor_count++;
        } else if (t.name == "output.weight" || starts_with(t.name, "output_hc_")) {
            b_head.bytes += t.nbytes;
            b_head.tensor_count++;
        } else if (ends_with(t.name, "_exps.weight")) {
            b_experts.bytes += t.nbytes;
            b_experts.tensor_count++;
        } else if (t.name.find(".hc_") != std::string::npos) {
            b_hc.bytes += t.nbytes;
            b_hc.tensor_count++;
        } else if (t.name.find(".ple_") != std::string::npos) {
            b_ple_w.bytes += t.nbytes;
            b_ple_w.tensor_count++;
        } else if (t.name.find(".ssm_") != std::string::npos || ends_with(t.name, ".attn_qkv_gate.weight")) {
            b_gdn.bytes += t.nbytes;
            b_gdn.tensor_count++;
        } else if (t.name.find(".attn_") != std::string::npos || t.name.find(".indexer.") != std::string::npos) {
            b_qsa.bytes += t.nbytes;
            b_qsa.tensor_count++;
        } else {
            b_moe_hot.bytes += t.nbytes;
            b_moe_hot.tensor_count++;
        }
    }

    plan.token_embd_bytes = b_embd.bytes;
    plan.ple_table_bytes = b_ple_table.bytes;
    plan.mtp_blk40_bytes = b_mtp.bytes;
    plan.routed_experts_total_bytes = b_experts.bytes;
    plan.routed_experts_total_count = static_cast<uint32_t>(n_trunk * n_experts);
    plan.hot_trunk_bytes = b_head.bytes + b_hc.bytes + b_gdn.bytes + b_qsa.bytes + b_ple_w.bytes + b_moe_hot.bytes;

    // Runtime GDN + PLE state from metadata
    const auto recurrent_opt = archive.get_bool_array("qwen4exp.attention.recurrent_layers");
    uint64_t n_gdn = 30;
    uint64_t n_qsa = 10;
    if (recurrent_opt && recurrent_opt->size() >= n_trunk) {
        n_gdn = 0;
        n_qsa = 0;
        for (uint64_t l = 0; l < n_trunk; ++l) {
            if ((*recurrent_opt)[static_cast<size_t>(l)]) ++n_gdn;
            else ++n_qsa;
        }
    }
    const uint64_t ssm_s = archive.get_u64("qwen4exp.ssm.state_size").value_or(128);
    const uint64_t ssm_hv = archive.get_u64("qwen4exp.ssm.inner_size").value_or(4096) / ssm_s;
    const uint64_t ssm_conv_k = archive.get_u64("qwen4exp.ssm.conv_kernel").value_or(4);
    const uint64_t ssm_k_heads = archive.get_u64("qwen4exp.ssm.group_count").value_or(16);
    const uint64_t conv_ch = 2 * ssm_k_heads * ssm_s + ssm_hv * ssm_s;
    const uint64_t ple_conv_k = archive.get_u64("qwen4exp.ple.conv_kernel").value_or(4);
    const uint64_t ple_ngram = archive.get_u64("qwen4exp.ple.ngram_size").value_or(3);
    const uint64_t hc_dim = archive.get_u64("qwen4exp.embedding_length").value_or(2048) *
                            archive.get_u64("qwen4exp.hyper_connection.count").value_or(4);

    plan.gdn_state_bytes =
        n_gdn * (ssm_hv * ssm_s * ssm_s + conv_ch * (ssm_conv_k - 1)) * 4 +
        ((ple_conv_k - 1) * ple_ngram * hc_dim) * 4;
    plan.scratch_and_reserve_bytes = 512ull * 1024 * 1024; // 512 MiB compute scratch + driver headroom

    const uint64_t n_kv_heads = archive.get_u64("qwen4exp.attention.head_count_kv").value_or(2);
    const uint64_t v_len = archive.get_u64("qwen4exp.attention.value_length").value_or(256);
    const uint64_t idx_dim = archive.get_u64("qwen4exp.attention.indexer.key_length").value_or(128);
    const uint64_t idx_block = 4;

    for (uint64_t ctx : {4096ull, 16384ull, 32768ull, 131072ull}) {
        ContextBudgetEstimate est;
        est.context_len = ctx;
        est.kv_bytes_fp16 = n_qsa * ctx * n_kv_heads * v_len * 2 * 2;
        est.kv_bytes_int8 = n_qsa * ctx * n_kv_heads * (v_len + (v_len / 64) * 2) * 2;
        est.indexer_bytes = n_qsa * ((ctx / idx_block) + 2) * idx_dim * 4;
        plan.context_estimates.push_back(est);
    }

    plan.buckets = {b_embd, b_ple_table, b_head, b_hc, b_gdn, b_qsa, b_ple_w, b_moe_hot, b_experts, b_mtp};
    return plan;
}

std::string format_vram_budget_markdown(const VramBudgetPlan& plan) {
    std::ostringstream oss;
    oss << "### RX 7600 8 GB VRAM Residency & Offload Plan\n\n";
    oss << "- **Device VRAM Total / Live Budget:** `" << fmt_mib(plan.total_vram_bytes) << "` / `"
        << fmt_mib(plan.available_vram_budget_bytes) << "`\n";
    oss << "- **Always-Hot Trunk Dense Weights:** `" << fmt_mib(plan.hot_trunk_bytes) << "`\n";
    oss << "- **Fixed Recurrent State (30x GDN + Layer-1 PLE Conv):** `" << fmt_mib(plan.gdn_state_bytes) << "`\n";
    oss << "- **Activation Scratch & WDDM Headroom Reserve:** `" << fmt_mib(plan.scratch_and_reserve_bytes) << "`\n\n";

    oss << "| Weight Bucket | Tensors | Size | Placement |\n";
    oss << "| --- | ---: | ---: | --- |\n";
    for (const auto& b : plan.buckets) {
        oss << "| " << b.name << " | " << b.tensor_count << " | " << fmt_mib(b.bytes) << " | " << b.residency << " |\n";
    }
    oss << "\n";

    oss << "| Target Context | QSA KV (INT8) | Indexer Keys (FP32) | Remaining VRAM for Routed Experts | Est. Resident Experts (of "
        << plan.routed_experts_total_count << ") |\n";
    oss << "| ---: | ---: | ---: | ---: | ---: |\n";
    for (const auto& c : plan.context_estimates) {
        const uint64_t kv_idx = c.kv_bytes_int8 + c.indexer_bytes;
        const uint64_t rem = plan.remaining_for_experts(kv_idx);
        const uint32_t cached = plan.estimated_cached_experts(kv_idx);
        const double pct = plan.routed_experts_total_count
                               ? (100.0 * static_cast<double>(cached) / static_cast<double>(plan.routed_experts_total_count))
                               : 0.0;
        oss << "| " << c.context_len << " | " << fmt_mib(c.kv_bytes_int8) << " | "
            << fmt_mib(c.indexer_bytes) << " | " << fmt_mib(rem) << " | "
            << cached << " (" << std::fixed << std::setprecision(1) << pct << "%) |\n";
    }
    return oss.str();
}

} // namespace qwen4
