#include "qwen4/gguf.hpp"
#include "qwen4/model.hpp"
#include "qwen4/quant.hpp"
#include "qwen4/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <fstream>
#include <limits>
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

int32_t argmax_f32(const std::vector<float>& v) {
    int32_t best = -1;
    float bv = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i] > bv) { bv = v[i]; best = static_cast<int32_t>(i); }
    }
    return best;
}

std::vector<int32_t> load_draft_vocab(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open draft vocab: " + path);
    f.seekg(0, std::ios::end);
    const std::streamoff bytes = f.tellg();
    f.seekg(0);
    std::vector<int32_t> ids(static_cast<size_t>(bytes) / sizeof(int32_t));
    f.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(ids.size() * sizeof(int32_t)));
    return ids;
}

struct GenResult {
    std::vector<int32_t> tokens;
    uint64_t draft_calls = 0;
    uint64_t draft_accepted = 0;
    uint64_t verify_tokens = 0;
    uint64_t steps = 0;
    double ms = 0.0;
};

// Greedy (speculative) generation from an already-prefilled state.
// `ring` holds the trunk R of recent positions (ring.back() = R of the last processed token),
// `mtp_ready_pos` is the next position the MTP has to consume.
GenResult generate(qwen4::Qwen4Model& model, qwen4::Qwen4State& state,
                   std::vector<float>& logits, std::vector<float>& last_R,
                   std::deque<std::vector<float>>& ring, uint32_t mtp_window,
                   int max_new, int spec) {
    GenResult res;
    const auto t0 = std::chrono::steady_clock::now();
    int32_t x = argmax_f32(logits);
    qwen4::Qwen4StateSnapshot snap;

    while (static_cast<int>(res.tokens.size()) < max_new) {
        res.tokens.push_back(x);
        if (static_cast<int>(res.tokens.size()) >= max_new) break;

        const int64_t pos = state.pos;
        if (spec <= 0) {
            model.forward_token(x, state, true, &logits, false, &last_R);
            ring.push_back(last_R);
            if (ring.size() > mtp_window + 2) ring.pop_front();
            x = argmax_f32(logits);
            continue;
        }

        // ---- draft K tokens with the MTP
        qwen4::snapshot_state(state, snap);
        std::vector<int32_t> drafts;
        std::vector<float> seed = last_R;
        std::vector<float> mtp_logits, mtp_R;
        int32_t cur = x;
        for (int k = 0; k < spec; ++k) {
            model.forward_mtp(cur, seed, state, pos + k, &mtp_logits, &mtp_R);
            ++res.draft_calls;
            const int32_t d = argmax_f32(mtp_logits);
            drafts.push_back(d);
            seed = mtp_R;
            cur = d;
        }

        // ---- verify [x, drafts...] through the trunk
        std::vector<int32_t> verify;
        verify.push_back(x);
        for (int32_t d : drafts) verify.push_back(d);

        std::vector<std::vector<float>> step_logits(verify.size());
        std::vector<std::vector<float>> step_R(verify.size());
        for (size_t i = 0; i < verify.size(); ++i) {
            model.forward_token(verify[i], state, true, &step_logits[i], false, &step_R[i]);
        }
        res.verify_tokens += verify.size();

        // greedy of the main model after each verified token
        std::vector<int32_t> g(verify.size());
        for (size_t i = 0; i < verify.size(); ++i) g[i] = argmax_f32(step_logits[i]);

        int r = 0;  // accepted drafts
        for (int k = 0; k < spec; ++k) {
            if (drafts[k] == g[k]) ++r; else break;
        }
        res.draft_accepted += r;
        ++res.steps;

        // emit accepted drafts; the bonus becomes the next iteration's `x`
        for (int k = 0; k < r; ++k) {
            res.tokens.push_back(drafts[k]);
            if (static_cast<int>(res.tokens.size()) >= max_new) break;
        }
        if (static_cast<int>(res.tokens.size()) >= max_new) break;
        const int32_t bonus = g[r];

        // ---- settle the state at pos + r + 1
        if (r == spec) {
            logits = step_logits.back();
            last_R = step_R.back();
            ring.push_back(last_R);
            if (ring.size() > mtp_window + 2) ring.pop_front();
            // The MTP is one position behind after a fully-accepted window: it has
            // consumed pos..pos+K-1 while the trunk is at pos+K+1.  Catch it up on
            // pos+K using the trunk R of pos+K-1 from the verify pass.
            model.forward_mtp(verify.back(), step_R[verify.size() - 2], state,
                              pos + static_cast<int64_t>(spec), nullptr, nullptr);
        } else {
            qwen4::restore_state(state, snap);
            // replay the accepted prefix through trunk + MTP
            std::vector<float> rseed = ring.empty() ? last_R : ring.back();
            for (int k = 0; k <= r; ++k) {
                std::vector<float> rl, rR;
                model.forward_token(verify[k], state, true, &rl, false, &rR);
                model.forward_mtp(verify[k], rseed, state, pos + k, nullptr, &rseed);
                ring.push_back(rR);
                if (ring.size() > mtp_window + 2) ring.pop_front();
                if (k == r) { logits = rl; last_R = rR; }
            }
        }
        x = bonus;
    }
    const auto t1 = std::chrono::steady_clock::now();
    res.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> shards;
    std::string model_path;
    std::string ple_path;
    std::string prompt = "The capital of France is";
    std::string draft_vocab_path;
    int top_k = 10;
    int max_new = 0;
    int spec = 0;
    int mtp_window = 128;
    bool trace = false;
    bool mtp_check = false;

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
        } else if (arg == "--max-new" && i + 1 < argc) {
            max_new = std::stoi(argv[++i]);
        } else if (arg == "--spec" && i + 1 < argc) {
            spec = std::stoi(argv[++i]);
        } else if (arg == "--mtp-window" && i + 1 < argc) {
            mtp_window = std::max(4, std::stoi(argv[++i]));
        } else if (arg == "--draft-vocab" && i + 1 < argc) {
            draft_vocab_path = argv[++i];
        } else if (arg == "--mtp-check") {
            mtp_check = true;
        } else if (arg == "--trace") {
            trace = true;
        } else if (arg == "--ggml-act-quant") {
            qwen4::set_ggml_act_quant(true);
        } else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: qwen4_ref --model <shard1> --ple <shard2> [--prompt <text>] [--top-k N] [--trace]\n"
                        "                  [--ggml-act-quant] [--max-new N] [--spec K] [--draft-vocab <path>]\n"
                        "                  [--mtp-window W] [--mtp-check]\n");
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
        if (!draft_vocab_path.empty()) model.set_draft_vocab(load_draft_vocab(draft_vocab_path));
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

        auto run_once = [&](int spec_k, std::vector<int32_t>* tokens_out) -> GenResult {
            qwen4::Qwen4State state;
            state.reset(model.config());
            std::vector<float> logits;
            std::vector<float> R;
            std::deque<std::vector<float>> ring;
            // prefill; keep the trunk R of recent positions for the MTP seed chain
            for (size_t i = 0; i < ids.size(); ++i) {
                const bool is_last = (i + 1 == ids.size());
                std::vector<float> cur_R;
                model.forward_token(ids[i], state, is_last || max_new > 0, &logits, trace, &cur_R);
                ring.push_back(cur_R);
                if (ring.size() > static_cast<size_t>(mtp_window) + 2) ring.pop_front();
            }
            GenResult res;
            if (max_new > 0) {
                // bring the MTP up to the end of the prompt over the last `mtp_window` positions
                if (spec_k > 0 && model.mtp_available()) {
                    const int64_t p = static_cast<int64_t>(ids.size());
                    int64_t start = std::max<int64_t>(0, p - mtp_window);
                    start = (start / 4) * 4;
                    const int64_t ring_first = p - static_cast<int64_t>(ring.size());
                    for (int64_t j = start; j < p; ++j) {
                        std::vector<float> seed;
                        if (j == 0) {
                            seed.assign(ring.front().size(), 0.0f);
                        } else {
                            int64_t sidx = j - 1 - ring_first;
                            if (sidx < 0) sidx = 0;
                            seed = ring[static_cast<size_t>(sidx)];
                        }
                        model.forward_mtp(ids[static_cast<size_t>(j)], seed, state, j, nullptr, nullptr);
                    }
                }
                res = generate(model, state, logits, ring.back(), ring, static_cast<uint32_t>(mtp_window),
                               max_new, spec_k);
            }
            if (tokens_out) *tokens_out = res.tokens;
            return res;
        };

        if (max_new <= 0) {
            // prompt-only mode: report the next-token distribution
            qwen4::Qwen4State state;
            state.reset(model.config());
            std::vector<float> logits;
            for (size_t i = 0; i < ids.size(); ++i) {
                const bool is_last = (i + 1 == ids.size());
                model.forward_token(ids[i], state, is_last, is_last ? &logits : nullptr, trace);
            }
            const auto cands = model.top_k_from_logits(logits, tok, top_k);
            if (!cands.empty()) {
                std::printf("Greedy next  : id=%d \"%s\" (logit=%.6f, logprob=%.6f, prob=%.6f)\n\n",
                            cands[0].id, escape_printable(cands[0].token).c_str(),
                            cands[0].logit, cands[0].logprob, cands[0].prob);
            }
            std::printf("Top-%zu Next-Token Logits:\n", cands.size());
            for (size_t i = 0; i < cands.size(); ++i) {
                const auto& c = cands[i];
                std::printf("  %4zu | %9d | %-20s | %11.6f | %10.6f | %9.6f\n",
                            i + 1, c.id,
                            ("\"" + escape_printable(c.token) + "\"").c_str(),
                            c.logit, c.logprob, c.prob);
            }
            return 0;
        }

        const bool have_mtp = model.mtp_available();
        if (mtp_check) {
            if (!have_mtp) {
                std::fprintf(stderr, "MTP head not available in this GGUF\n");
                return 1;
            }
            std::vector<int32_t> base;
            run_once(0, &base);
            int failures = 0;
            for (int k : {2, 3}) {
                std::vector<int32_t> cand;
                GenResult r = run_once(k, &cand);
                const bool same = (cand == base);
                std::printf("\n[mtp-check] spec=%d  identical=%s  drafts=%llu accepted=%llu (%.1f%%)  tok/step=%.2f  %.1f ms\n",
                            k, same ? "YES" : "NO",
                            static_cast<unsigned long long>(r.draft_calls),
                            static_cast<unsigned long long>(r.draft_accepted),
                            r.draft_calls ? 100.0 * static_cast<double>(r.draft_accepted) / static_cast<double>(r.draft_calls) : 0.0,
                            r.steps ? static_cast<double>(r.tokens.size()) / static_cast<double>(r.steps) : 0.0,
                            r.ms);
                if (!same) {
                    ++failures;
                    std::printf("  base: ");
                    for (int32_t t : base) std::printf("%d ", t);
                    std::printf("\n  spec: ");
                    for (int32_t t : cand) std::printf("%d ", t);
                    std::printf("\n");
                }
            }
            std::printf("\n[mtp-check] %s\n", failures == 0 ? "PASS (token-for-token identical)" : "FAIL");
            return failures == 0 ? 0 : 1;
        }

        GenResult r = run_once(spec, nullptr);
        std::printf("\nGenerated %zu tokens (%s):\n  ", r.tokens.size(),
                    spec > 0 ? "speculative" : "greedy");
        for (int32_t t : r.tokens) std::printf("%d ", t);
        std::printf("\n  text: \"%s\"\n",
                    escape_printable(tok.decode(r.tokens)).c_str());
        if (spec > 0) {
            std::printf("  spec stats: drafts=%llu accepted=%llu (%.1f%%) tok/step=%.2f time=%.1f ms (%.2f tok/s)\n",
                        static_cast<unsigned long long>(r.draft_calls),
                        static_cast<unsigned long long>(r.draft_accepted),
                        r.draft_calls ? 100.0 * static_cast<double>(r.draft_accepted) / static_cast<double>(r.draft_calls) : 0.0,
                        r.steps ? static_cast<double>(r.tokens.size()) / static_cast<double>(r.steps) : 0.0,
                        r.ms, r.ms > 0 ? 1000.0 * static_cast<double>(r.tokens.size()) / r.ms : 0.0);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal error: %s\n", ex.what());
        return 1;
    }
}
