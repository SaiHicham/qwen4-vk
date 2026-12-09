#include "qwen4/gguf.hpp"
#include "qwen4/quant.hpp"
#include "qwen4/vk_probe.hpp"
#include "qwen4/vram_budget.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string fmt_mib(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MiB";
    return oss.str();
}

std::string fmt_gib(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB";
    return oss.str();
}

std::string fmt_shape(const qwen4::TensorView& t) {
    std::ostringstream oss;
    oss << "[";
    for (uint32_t d = 0; d < t.n_dims; ++d) {
        if (d > 0) oss << ", ";
        oss << t.ne[d];
    }
    oss << "]";
    return oss.str();
}

std::string classify_group(const std::string& name, uint64_t n_trunk) {
    if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") return "Embeddings & PLE Table";
    if (name == "output.weight" || name.rfind("output_hc_", 0) == 0) return "Output LM Head";
    if (name.rfind("blk.", 0) == 0) {
        const char* p = name.c_str() + 4;
        char* endp = nullptr;
        const uint64_t idx = std::strtoull(p, &endp, 10);
        if (idx >= n_trunk) return "MTP Head (blk.40)";
        if (name.find(".ple_") != std::string::npos) return "Layer-1 PLE Mixer (blk.1)";
        if (name.find(".hc_") != std::string::npos) return "4-Stream Hyper-Connections";
        if (name.find(".ssm_") != std::string::npos || name.find(".attn_qkv_gate.") != std::string::npos) {
            return "Gated DeltaNet (30x layers)";
        }
        if (name.find(".attn_") != std::string::npos || name.find(".indexer.") != std::string::npos) {
            return "QSA + Sparse Indexer (10x layers)";
        }
        if (name.find("_exps.") != std::string::npos) return "Routed MoE Experts (40x256)";
        if (name.find("shexp") != std::string::npos || name.find("ffn_gate_inp") != std::string::npos) {
            return "MoE Router & Shared Expert (40x)";
        }
    }
    return "Other";
}

std::string canonical_pattern(const std::string& name, uint64_t n_trunk) {
    if (name.rfind("blk.", 0) != 0) return name;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return name;
    const uint64_t idx = std::strtoull(name.c_str() + 4, nullptr, 10);
    const std::string suffix = name.substr(dot + 1);
    if (idx >= n_trunk) return "blk." + std::to_string(idx) + "." + suffix;
    if (suffix.rfind("ple_", 0) == 0) return "blk." + std::to_string(idx) + "." + suffix;
    return "blk.{L}." + suffix;
}

std::string build_tensors_markdown(const qwen4::GgufArchive& arch, const qwen4::VramBudgetPlan& budget) {
    std::ostringstream out;
    out << "# Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS + Q8_0 PLE Tensor & Quantization Audit\n\n";
    out << "Generated directly by `qwen4_inspect.exe` via zero-copy `CreateFileMapping` / `MapViewOfFile` GGUF v3 parsing.\n\n";

    out << "## 1. Mapped GGUF Shards\n\n";
    out << "| Shard | Path | File Size | Version | Tensors | KV Count | Alignment | Data Start | `split.no` / `split.count` |\n";
    out << "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n";
    for (size_t i = 0; i < arch.shards().size(); ++i) {
        const auto& s = arch.shards()[i];
        out << "| " << i << " | `" << s.path << "` | " << s.file_size << " B (" << fmt_gib(s.file_size) << ") | "
            << s.version << " | " << s.n_tensors << " | " << s.n_kv << " | " << s.alignment << " | "
            << s.data_start << " | ";
        if (s.split_no && s.split_count) {
            out << *s.split_no << " / " << *s.split_count;
            if (s.split_tensors_count) out << " (total " << *s.split_tensors_count << ")";
        } else {
            out << "-";
        }
        out << " |\n";
    }
    out << "\n";
    out << "- **Total Mapped File Footprint:** `" << arch.total_file_bytes() << "` B (`"
        << fmt_gib(arch.total_file_bytes()) << "`)\n";
    out << "- **Total Tensor Payload:** `" << arch.total_tensor_bytes() << "` B (`"
        << fmt_gib(arch.total_tensor_bytes()) << "`)\n";
    out << "- **Total Tensors Loaded:** `" << arch.tensors().size() << "`\n\n";

    // Unique ggml_type breakdown (per-shard and combined)
    struct TypeStats {
        uint32_t count_shard0 = 0;
        uint32_t count_shard1 = 0;
        uint64_t bytes_shard0 = 0;
        uint64_t bytes_shard1 = 0;
        uint64_t elements = 0;
    };
    std::map<uint32_t, TypeStats> by_type;
    for (const auto& t : arch.tensors()) {
        auto& st = by_type[static_cast<uint32_t>(t.type)];
        if (t.shard_index == 0) {
            st.count_shard0++;
            st.bytes_shard0 += t.nbytes;
        } else {
            st.count_shard1++;
            st.bytes_shard1 += t.nbytes;
        }
        st.elements += t.element_count();
    }

    out << "## 2. Every Unique `ggml_type` Used\n\n";
    out << "Note: `GSQ-RCO-IQ3_XXS` is mixed-precision across layers and tensor roles (13 unique `ggml_type` formats in shard 0, plus `Q8_0` for `per_layer_token_embd.weight` in shard 1).\n\n";
    out << "| Type ID | `ggml_type` | Block Elems | Block Bytes | Shard 0 Tensors | Shard 0 Bytes | Shard 1 Tensors | Shard 1 Bytes | Combined Bytes | Combined Share |\n";
    out << "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";
    const uint64_t grand = arch.total_tensor_bytes();
    for (const auto& [tid, st] : by_type) {
        const auto gt = static_cast<qwen4::GgmlType>(tid);
        const uint64_t tot_b = st.bytes_shard0 + st.bytes_shard1;
        const double pct = grand ? (100.0 * static_cast<double>(tot_b) / static_cast<double>(grand)) : 0.0;
        out << "| " << tid << " | `" << qwen4::ggml_type_name(gt) << "` | "
            << qwen4::ggml_block_size(gt) << " | " << qwen4::ggml_type_bytes(gt) << " | "
            << st.count_shard0 << " | " << st.bytes_shard0 << " (" << fmt_mib(st.bytes_shard0) << ") | "
            << st.count_shard1 << " | " << st.bytes_shard1 << " (" << fmt_mib(st.bytes_shard1) << ") | "
            << tot_b << " (" << fmt_gib(tot_b) << ") | " << std::fixed << std::setprecision(2) << pct << "% |\n";
    }
    out << "\n";

    // Key architecture metadata
    out << "## 3. Model Architecture Metadata (`qwen4exp.*`)\n\n";
    out << "| Key | Value |\n";
    out << "| --- | --- |\n";
    for (const auto& [k, v] : arch.metadata()) {
        if (k.rfind("general.", 0) == 0 || k.rfind("qwen4exp.", 0) == 0 || k.rfind("quantize.", 0) == 0 ||
            k.rfind("split.", 0) == 0 || k.rfind("tokenizer.ggml.model", 0) == 0 ||
            k.rfind("tokenizer.ggml.pre", 0) == 0 || k.rfind("tokenizer.ggml.eos", 0) == 0 ||
            k.rfind("tokenizer.ggml.padding", 0) == 0) {
            if (k == "tokenizer.chat_template") continue;
            out << "| `" << k << "` | `" << v.summary(160) << "` |\n";
        }
    }
    out << "\n";

    // Tensor naming conventions grouped by component
    const uint64_t n_layers = arch.get_u64("qwen4exp.block_count").value_or(41);
    const uint64_t n_mtp = arch.get_u64("qwen4exp.nextn_predict_layers").value_or(1);
    const uint64_t n_trunk = n_layers - n_mtp;

    struct PatInfo {
        std::string group;
        uint32_t count = 0;
        uint64_t bytes = 0;
        std::set<std::string> shapes;
        std::set<std::string> types;
    };
    std::map<std::string, PatInfo> patterns;
    for (const auto& t : arch.tensors()) {
        const std::string pat = canonical_pattern(t.name, n_trunk);
        auto& pi = patterns[pat];
        pi.group = classify_group(t.name, n_trunk);
        pi.count++;
        pi.bytes += t.nbytes;
        pi.shapes.insert(fmt_shape(t));
        pi.types.insert(qwen4::ggml_type_name(t.type));
    }

    auto join_set = [](const std::set<std::string>& s) {
        std::string r;
        for (const auto& x : s) {
            if (!r.empty()) r += ", ";
            r += x;
        }
        return r;
    };

    out << "## 4. Tensor Naming Conventions & Shapes\n\n";
    out << "| Component Group | Tensor Name Pattern | Count | GGML Shape (`ne[0..n]`) | Quant Types Used | Total Bytes |\n";
    out << "| --- | --- | ---: | --- | --- | ---: |\n";
    for (const auto& [pat, pi] : patterns) {
        out << "| " << pi.group << " | `" << pat << "` | " << pi.count << " | `"
            << join_set(pi.shapes) << "` | `" << join_set(pi.types) << "` | "
            << pi.bytes << " (" << fmt_mib(pi.bytes) << ") |\n";
    }
    out << "\n";

    // Per-layer GSQ-RCO mixed-precision map
    out << "## 5. Per-Layer Mixed-Precision Quantization Map (`blk.0` .. `blk.40`)\n\n";
    out << "| Layer | Mixer | `attn_qkv_gate` / `attn_q` | `ssm_out` / `attn_output` | `ffn_gate_exps` | `ffn_up_exps` | `ffn_down_exps` | Layer Total |\n";
    out << "| ---: | --- | --- | --- | --- | --- | --- | ---: |\n";
    const auto rec_opt = arch.get_bool_array("qwen4exp.attention.recurrent_layers");
    for (uint64_t l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        uint64_t lbytes = 0;
        for (const auto& t : arch.tensors()) {
            if (t.name.rfind(p, 0) == 0) lbytes += t.nbytes;
        }
        const bool is_mtp = (l >= n_trunk);
        const bool is_rec = (!is_mtp && rec_opt && l < rec_opt->size()) ? (*rec_opt)[static_cast<size_t>(l)] : false;
        const std::string kind = is_mtp ? "MTP (QSA)" : (l == 1 ? "GDN + PLE" : (is_rec ? "GDN" : "QSA"));
        auto tname = [&](const std::string& suf) -> std::string {
            const auto* tv = arch.find_tensor(p + suf);
            return tv ? qwen4::ggml_type_name(tv->type) : "-";
        };
        const std::string qk = is_rec ? tname("attn_qkv_gate.weight") : tname("attn_q.weight");
        const std::string ao = is_rec ? tname("ssm_out.weight") : tname("attn_output.weight");
        out << "| " << l << " | " << kind << " | `" << qk << "` | `" << ao << "` | `"
            << tname("ffn_gate_exps.weight") << "` | `" << tname("ffn_up_exps.weight") << "` | `"
            << tname("ffn_down_exps.weight") << "` | " << fmt_mib(lbytes) << " |\n";
    }
    out << "\n";

    std::string vram_md = qwen4::format_vram_budget_markdown(budget);
    if (vram_md.rfind("### ", 0) == 0) vram_md.erase(0, 4);
    out << "## 6. " << vram_md;
    return out.str();
}

} // namespace

int main(int argc, char** argv) {
    bool run_vk = false;
    std::vector<std::string> shard_paths;
    std::string write_md_path;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--vk-probe") {
            run_vk = true;
        } else if (arg == "--shards") {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                shard_paths.emplace_back(argv[++i]);
            }
        } else if (arg == "--write-tensors-md" && i + 1 < argc) {
            write_md_path = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: qwen4_inspect [--vk-probe] [--shards <p1> [p2 ...]] [--write-tensors-md <path>]\n");
            return 0;
        } else {
            shard_paths.push_back(arg);
        }
    }

    if (!run_vk && shard_paths.empty()) {
        std::printf("Usage: qwen4_inspect [--vk-probe] [--shards <p1> [p2 ...]] [--write-tensors-md <path>]\n");
        return 1;
    }

    qwen4::VkProbeResult vk_res;
    if (run_vk) {
        vk_res = qwen4::probe_vulkan_device();
        std::printf("=== Vulkan Device Probe ===\n%s\n", qwen4::format_vk_probe_summary(vk_res).c_str());
    }

    if (!shard_paths.empty()) {
        try {
            qwen4::GgufArchive arch = qwen4::GgufArchive::open(shard_paths);
            std::printf("=== GGUF Archive Summary ===\n");
            std::printf("Shards mapped      : %zu\n", arch.shards().size());
            std::printf("Total file bytes   : %llu (%s)\n",
                        static_cast<unsigned long long>(arch.total_file_bytes()),
                        fmt_gib(arch.total_file_bytes()).c_str());
            std::printf("Total tensor bytes : %llu (%s)\n",
                        static_cast<unsigned long long>(arch.total_tensor_bytes()),
                        fmt_gib(arch.total_tensor_bytes()).c_str());
            std::printf("Total tensors      : %zu\n", arch.tensors().size());

            std::map<uint32_t, std::pair<uint32_t, uint64_t>> type_counts;
            for (const auto& t : arch.tensors()) {
                auto& e = type_counts[static_cast<uint32_t>(t.type)];
                e.first++;
                e.second += t.nbytes;
            }
            std::printf("\nQuantization types:\n");
            for (const auto& [tid, p] : type_counts) {
                const auto gt = static_cast<qwen4::GgmlType>(tid);
                std::printf("  %-8s (id=%2u): %3u tensors, %14llu bytes (%s) [supported=%s]\n",
                            qwen4::ggml_type_name(gt), tid, p.first,
                            static_cast<unsigned long long>(p.second),
                            fmt_gib(p.second).c_str(),
                            qwen4::ggml_type_supported(gt) ? "yes" : "NO");
            }

            const auto budget = qwen4::plan_vram_budget(arch, vk_res.success ? &vk_res : nullptr);
            std::printf("\nVRAM Budget (RX 7600 live budget %s):\n",
                        fmt_mib(budget.available_vram_budget_bytes).c_str());
            std::printf("  Hot trunk dense  : %s\n", fmt_mib(budget.hot_trunk_bytes).c_str());
            std::printf("  Fixed GDN+PLE    : %s\n", fmt_mib(budget.gdn_state_bytes).c_str());
            std::printf("  Scratch+Reserve  : %s\n", fmt_mib(budget.scratch_and_reserve_bytes).c_str());
            for (const auto& c : budget.context_estimates) {
                const uint64_t kv_idx = c.kv_bytes_int8 + c.indexer_bytes;
                std::printf("  @ ctx=%6llu -> remaining=%s (~%u / %u experts cached)\n",
                            static_cast<unsigned long long>(c.context_len),
                            fmt_mib(budget.remaining_for_experts(kv_idx)).c_str(),
                            budget.estimated_cached_experts(kv_idx),
                            budget.routed_experts_total_count);
            }

            if (!write_md_path.empty()) {
                const std::string md = build_tensors_markdown(arch, budget);
                std::ofstream f(write_md_path, std::ios::binary);
                if (!f) {
                    std::fprintf(stderr, "Failed to open '%s' for writing\n", write_md_path.c_str());
                    return 2;
                }
                f.write(md.data(), static_cast<std::streamsize>(md.size()));
                std::printf("\nWrote %s (%zu bytes)\n", write_md_path.c_str(), md.size());
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "Error inspecting GGUF shards: %s\n", ex.what());
            return 1;
        }
    }

    return 0;
}
