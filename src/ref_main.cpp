#include "qwen4/gguf.hpp"
#include "qwen4/model.hpp"
#include "qwen4/quant.hpp"
#include "qwen4/tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string escape_printable(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c == '"') out += "\\\"";
        else if (c < 0x20 || c == 0x7F) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", c);
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> shards;
    std::string model_path;
    std::string ple_path;
    std::string prompt = "The capital of France is";
    int top_k = 10;
    bool trace = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--ple" && i + 1 < argc) {
            ple_path = argv[++i];
        } else if (arg == "--shards") {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                shards.emplace_back(argv[++i]);
            }
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (arg == "--top-k" && i + 1 < argc) {
            top_k = std::stoi(argv[++i]);
        } else if (arg == "--trace") {
            trace = true;
        } else if (arg == "--ggml-act-quant") {
            qwen4::set_ggml_act_quant(true);
        } else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: qwen4_ref --model <shard1> --ple <shard2> [--prompt <text>] [--top-k N] [--trace] [--ggml-act-quant]\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    if (shards.empty()) {
        if (!model_path.empty()) shards.push_back(model_path);
        if (!ple_path.empty()) shards.push_back(ple_path);
    }
    if (shards.size() < 2) {
        std::fprintf(stderr, "Error: specify both --model <shard1> and --ple <shard2> (or --shards <s1> <s2>).\n");
        return 2;
    }

    try {
        using clk = std::chrono::steady_clock;
        const auto t0 = clk::now();
        qwen4::GgufArchive arch = qwen4::GgufArchive::open(shards);
        qwen4::Tokenizer tok = qwen4::Tokenizer::from_gguf(arch);
        qwen4::Qwen4Model model = qwen4::Qwen4Model::load(arch);
        const auto t1 = clk::now();

        const std::vector<int32_t> ids = tok.encode(prompt, true);
        std::printf("Model        : %s (%u trunk layers, %u experts top-%u)\n",
                    arch.get_str("general.name").value_or("Qwen4").c_str(),
                    model.config().n_trunk_layers,
                    model.config().n_expert,
                    model.config().n_expert_used);
        std::printf("Act mode     : %s\n",
                    qwen4::ggml_act_quant_enabled() ? "ggml Q8_K/Q8_0/BF16" : "FP32");
        std::printf("Prompt       : \"%s\"\n", escape_printable(prompt).c_str());
        std::printf("Prompt tokens: %zu -> [", ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) std::printf(", ");
            std::printf("%d (\"%s\")", ids[i], escape_printable(tok.decode_token(ids[i])).c_str());
        }
        std::printf("]\n");

        qwen4::Qwen4State state;
        state.reset(model.config());
        std::vector<float> logits;

        const auto t2 = clk::now();
        for (size_t i = 0; i < ids.size(); ++i) {
            const bool is_last = (i + 1 == ids.size());
            model.forward_token(ids[i], state, is_last, is_last ? &logits : nullptr, trace);
        }
        const auto t3 = clk::now();

        const auto cands = model.top_k_from_logits(logits, tok, top_k);

        const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double eval_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        std::printf("Timing       : load+init=%.1f ms, forward(%zu tok)=%.1f ms (%.1f ms/tok)\n\n",
                    load_ms, ids.size(), eval_ms, ids.empty() ? 0.0 : eval_ms / static_cast<double>(ids.size()));

        if (!cands.empty()) {
            std::printf("Greedy next  : id=%d \"%s\" (logit=%.6f, logprob=%.6f, prob=%.6f)\n\n",
                        cands[0].id, escape_printable(cands[0].token).c_str(),
                        cands[0].logit, cands[0].logprob, cands[0].prob);
        }

        std::printf("Top-%zu Next-Token Logits:\n", cands.size());
        std::printf("  Rank |   TokenID | Token                |       Logit |    LogProb |       Prob\n");
        std::printf("  -----+-----------+----------------------+-------------+------------+-----------\n");
        for (size_t i = 0; i < cands.size(); ++i) {
            const auto& c = cands[i];
            std::printf("  %4zu | %9d | %-20s | %11.6f | %10.6f | %9.6f\n",
                        i + 1, c.id,
                        ("\"" + escape_printable(c.token) + "\"").c_str(),
                        c.logit, c.logprob, c.prob);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal error: %s\n", ex.what());
        return 1;
    }
}
