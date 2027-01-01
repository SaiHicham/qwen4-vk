// qwen4_vk_server: minimal OpenAI-compatible HTTP server for qwen4-vk.
//
//   GET  /v1/models
//   POST /v1/chat/completions   (stream: false | true; text/event-stream)
//   GET  /metrics
//   GET  /health
//
// One model instance, one request at a time (the engine owns a single sequence).

#include <winsock2.h>
#include <ws2tcpip.h>

#include "qwen4/gguf.hpp"
#include "qwen4/model.hpp"
#include "qwen4/tokenizer.hpp"
#include "qwen4/vk_ctx.hpp"
#include "qwen4/vk_model.hpp"
#include "qwen4/vk_greedy.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#pragma comment(lib, "ws2_32.lib")

namespace {

using namespace qwen4;
using json = nlohmann::json;
using ordered_json = nlohmann::ordered_json;
using clk = std::chrono::steady_clock;

constexpr const char* kModelId = "qwen4-35b-a3b-gsq-rco-iq3-xxs-vk";

// ---------------------------------------------------------------------------
// small utilities
// ---------------------------------------------------------------------------

// Length of the longest valid UTF-8 prefix (byte-level BPE tokens can split a sequence).
size_t utf8_valid_prefix(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t need = 0;
        if ((c & 0x80) == 0) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else break;  // invalid lead byte
        if (i + need > s.size()) break;
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) { ok = false; break; }
        }
        if (!ok) break;
        i += need;
    }
    return i;
}

struct SampleParams {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float presence_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    uint64_t seed = 0;
};

int32_t argmax_f32(const std::vector<float>& v) {
    int32_t best = -1;
    float bv = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i] > bv) { bv = v[i]; best = static_cast<int32_t>(i); }
    }
    return best;
}

inline float apply_penalties_to_logit(float val, int32_t tok_id, const SampleParams& sp,
                                      const std::unordered_map<int32_t, int>* seen) {
    if (!seen || seen->empty()) return val;
    if (sp.presence_penalty == 0.0f && sp.repetition_penalty == 1.0f) return val;
    if (seen->find(tok_id) == seen->end()) return val;
    if (sp.presence_penalty != 0.0f) {
        val -= sp.presence_penalty;
    }
    if (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f) {
        val = (val > 0.0f) ? (val / sp.repetition_penalty) : (val * sp.repetition_penalty);
    }
    return val;
}

int32_t sample_token(const std::vector<float>& logits, const SampleParams& sp, std::mt19937_64& rng,
                     const std::unordered_map<int32_t, int>* seen = nullptr) {
    // Explicit temperature <= 0 stays strictly greedy (bit-exact parity mode).
    if (sp.temperature <= 0.0f) return argmax_f32(logits);

    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) continue;
        const float lv = apply_penalties_to_logit(logits[i], static_cast<int32_t>(i), sp, seen);
        cand.emplace_back(lv / sp.temperature, static_cast<int32_t>(i));
    }
    if (cand.empty()) return -1;
    const size_t keep = (sp.top_k > 0) ? std::min<size_t>(static_cast<size_t>(sp.top_k), cand.size()) : cand.size();
    std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(keep), cand.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
    cand.resize(keep);

    float mx = cand.front().first;
    double sum = 0.0;
    std::vector<double> probs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(cand[i].first - mx));
        sum += probs[i];
    }
    for (auto& p : probs) p /= sum;

    // nucleus
    size_t n = probs.size();
    if (sp.top_p < 1.0f) {
        double acc = 0.0;
        n = 0;
        while (n < probs.size() && acc < static_cast<double>(sp.top_p)) { acc += probs[n]; ++n; }
        n = std::max<size_t>(1, n);
        double s2 = 0.0;
        for (size_t i = 0; i < n; ++i) s2 += probs[i];
        for (size_t i = 0; i < n; ++i) probs[i] /= s2;
    }

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double u = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += probs[i];
        if (u <= acc) return cand[i].second;
    }
    return cand[n - 1].second;
}

int32_t verify_sample_token(const std::vector<float>& logits, const SampleParams& sp,
                            std::mt19937_64& rng, int32_t draft_id, bool* accepted_out,
                            const std::unordered_map<int32_t, int>* seen = nullptr) {
    if (sp.temperature <= 0.0f) {
        const int32_t best = argmax_f32(logits);
        if (accepted_out) *accepted_out = (best == draft_id);
        return best;
    }
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) continue;
        const float lv = apply_penalties_to_logit(logits[i], static_cast<int32_t>(i), sp, seen);
        cand.emplace_back(lv / sp.temperature, static_cast<int32_t>(i));
    }
    if (cand.empty()) {
        if (accepted_out) *accepted_out = false;
        return -1;
    }
    const size_t keep = (sp.top_k > 0) ? std::min<size_t>(static_cast<size_t>(sp.top_k), cand.size()) : cand.size();
    std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(keep), cand.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
    cand.resize(keep);

    const float mx = cand.front().first;
    double sum = 0.0;
    std::vector<double> probs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(cand[i].first - mx));
        sum += probs[i];
    }
    for (auto& p : probs) p /= sum;

    size_t n = probs.size();
    if (sp.top_p < 1.0f) {
        double acc = 0.0;
        n = 0;
        while (n < probs.size() && acc < static_cast<double>(sp.top_p)) { acc += probs[n]; ++n; }
        n = std::max<size_t>(1, n);
        double s2 = 0.0;
        for (size_t i = 0; i < n; ++i) s2 += probs[i];
        for (size_t i = 0; i < n; ++i) probs[i] /= s2;
    }

    size_t draft_idx = n;
    for (size_t i = 0; i < n; ++i) {
        if (cand[i].second == draft_id) { draft_idx = i; break; }
    }
    const double p_draft = (draft_idx < n) ? probs[draft_idx] : 0.0;
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    if (draft_idx < n && dist(rng) <= p_draft) {
        if (accepted_out) *accepted_out = true;
        return draft_id;
    }
    if (accepted_out) *accepted_out = false;
    // Sample from residual (p_target - 1_{draft})_+
    if (draft_idx < n) probs[draft_idx] = 0.0;
    double rem_sum = 0.0;
    for (size_t i = 0; i < n; ++i) rem_sum += probs[i];
    if (rem_sum <= 0.0) return cand[0].second;
    const double u = dist(rng) * rem_sum;
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += probs[i];
        if (u <= acc) return cand[i].second;
    }
    return cand[n - 1].second;
}

std::vector<int32_t> load_draft_vocab_bin(const std::string& path, bool quiet_if_missing) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (quiet_if_missing) return {};
        throw std::runtime_error("failed to open draft vocab: " + path);
    }
    const std::streamsize sz = f.tellg();
    if (sz <= 0 || (sz % static_cast<std::streamsize>(sizeof(int32_t))) != 0) {
        throw std::runtime_error("invalid draft vocab file size: " + path);
    }
    f.seekg(0, std::ios::beg);
    std::vector<int32_t> ids(static_cast<size_t>(sz) / sizeof(int32_t));
    if (!f.read(reinterpret_cast<char*>(ids.data()), sz)) {
        throw std::runtime_error("failed reading draft vocab: " + path);
    }
    return ids;
}

// ---------------------------------------------------------------------------
// chat template (mirrors GGUF tokenizer.chat_template with anti-injection)
// ---------------------------------------------------------------------------

struct ChatToolCall {
    std::string id;
    std::string name;
    ordered_json arguments = ordered_json::object(); // preserve original key order for prefix cache stability
};

struct ChatMsg {
    std::string role;
    std::string content;
    std::string reasoning;
    std::string tool_call_id;
    std::string name;
    std::vector<ChatToolCall> tool_calls;
};

struct ToolDef {
    std::string name;
    json spec;       // normalized {"type":"function","function":{...}}
    json properties; // parameters.properties object (may be null)
};

// Reorder consecutive role=="tool" runs to match preceding assistant tool_calls[].id
// when every explicit tool_call_id resolves (matches GGUF tokenizer.chat_template).
std::vector<ChatMsg> reorder_tool_messages(const std::vector<ChatMsg>& in) {
    std::vector<ChatMsg> out;
    out.reserve(in.size());
    std::vector<std::string> call_ids;
    std::vector<std::pair<int, size_t>> pending; // (position, index in `in`)
    bool unresolved = false;
    auto flush_pending = [&]() {
        if (pending.empty()) return;
        if (!unresolved) {
            std::stable_sort(pending.begin(), pending.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        for (const auto& p : pending) out.push_back(in[p.second]);
        pending.clear();
        unresolved = false;
    };
    for (size_t i = 0; i < in.size(); ++i) {
        const auto& m = in[i];
        if (m.role != "tool") {
            flush_pending();
            if (m.role == "assistant") {
                call_ids.clear();
                for (const auto& tc : m.tool_calls) {
                    if (!tc.id.empty()) call_ids.push_back(tc.id);
                }
            }
            out.push_back(m);
        } else {
            int pos = -1;
            if (!m.tool_call_id.empty()) {
                for (size_t k = 0; k < call_ids.size(); ++k) {
                    if (call_ids[k] == m.tool_call_id) { pos = static_cast<int>(k); break; }
                }
            }
            if (pos < 0) unresolved = true;
            pending.emplace_back(pos, i);
        }
    }
    flush_pending();
    return out;
}

std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::string render_tools_block(const std::vector<ToolDef>& tools, const std::string& forced_fn, bool required) {
    std::string out = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                      "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto& t : tools) {
        out += t.spec.dump() + "\n";
    }
    out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
           "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    if (!forced_fn.empty()) {
        out += "\n\nYou must call the function `" + forced_fn + "`.";
    } else if (required) {
        out += "\n\nYou must call at least one function from <tools>.";
    }
    return out;
}

// Encode chat using template framing (parse_special=true) and data text (parse_special=false)
// so message content / tool results / parameter values can never inject control tokens.
std::vector<int32_t> encode_chat_prompt(const Tokenizer& tok,
                                        const std::vector<ChatMsg>& raw_msgs,
                                        const std::vector<ToolDef>& tools,
                                        const std::string& forced_fn,
                                        bool required,
                                        const std::string& effort,
                                        bool add_gen) {
    std::vector<int32_t> ids;
    auto add_ctrl = [&](const std::string& s) {
        if (s.empty()) return;
        const auto v = tok.encode(s, true);
        ids.insert(ids.end(), v.begin(), v.end());
    };
    auto add_text = [&](const std::string& s) {
        if (s.empty()) return;
        const auto v = tok.encode(s, false);
        ids.insert(ids.end(), v.begin(), v.end());
    };

    const auto msgs = reorder_tool_messages(raw_msgs);

    // Header system turn (mirrors GGUF tokenizer.chat_template lines 126-131)
    add_ctrl("<|im_start|>system\n");
    add_text("Reasoning effort is set to " + effort + ".");
    if (!tools.empty()) {
        add_text("\n\n");
        add_text(render_tools_block(tools, forced_fn, required));
    }
    add_ctrl("<|im_end|>\n");

    for (const auto& m : msgs) {
        const std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "system" || role == "user") {
            add_ctrl("<|im_start|>");
            add_text(role + "\n" + m.content);
            add_ctrl("<|im_end|>\n");
        } else if (role == "assistant") {
            add_ctrl("<|im_start|>assistant\n<think>");
            const std::string r_trim = trim_copy(m.reasoning);
            const std::string c_trim = trim_copy(m.content);
            if (effort == "off" && r_trim.empty()) {
                add_ctrl("</think>");
            } else {
                add_text(r_trim);
                add_ctrl("</think>");
            }
            add_text(c_trim);
            for (const auto& tc : m.tool_calls) {
                add_ctrl("<tool_call>");
                add_text("\n<function=" + tc.name + ">\n");
                if (tc.arguments.is_object()) {
                    for (auto it = tc.arguments.begin(); it != tc.arguments.end(); ++it) {
                        add_text("<parameter=" + it.key() + ">\n");
                        if (it.value().is_string()) {
                            add_text(it.value().get<std::string>());
                        } else {
                            add_text(it.value().dump());
                        }
                        add_text("\n</parameter>\n");
                    }
                }
                add_text("</function>\n");
                add_ctrl("</tool_call>");
            }
            add_ctrl("<|im_end|>\n");
        } else if (role == "tool") {
            add_ctrl("<|im_start|>tool\n");
            add_text(m.content + "\n");
            add_ctrl("<|im_end|>\n");
        } else {
            add_ctrl("<|im_start|>");
            add_text("user\n" + m.content);
            add_ctrl("<|im_end|>\n");
        }
    }
    if (add_gen) {
        add_ctrl("<|im_start|>assistant\n<think>");
        if (effort == "off") add_ctrl("</think>");
    }
    return ids;
}

std::string effort_from_request(const json& req, const std::string& server_default) {
    auto norm = [](const std::string& s) {
        if (s == "none" || s == "off") return std::string("off");
        if (s == "low") return std::string("low");
        if (s == "medium" || s == "high") return std::string("high");
        if (s == "xhigh") return std::string("xhigh");
        return std::string("off");
    };
    if (!req.contains("reasoning_effort")) return norm(server_default);
    const auto v = req["reasoning_effort"];
    if (v.is_null()) return norm(server_default);
    return norm(v.get<std::string>());
}

std::vector<ToolDef> parse_tools_req(const json& req, bool& disable_tools, bool& required_tools, std::string& forced_fn) {
    disable_tools = false;
    required_tools = false;
    forced_fn.clear();
    std::vector<ToolDef> tools;
    if (req.contains("tool_choice")) {
        const auto& tc = req["tool_choice"];
        if (tc.is_string()) {
            const std::string s = tc.get<std::string>();
            if (s == "none") disable_tools = true;
            else if (s == "required") required_tools = true;
        } else if (tc.is_object()) {
            if (tc.contains("function") && tc["function"].is_object()) {
                forced_fn = tc["function"].value("name", "");
                if (!forced_fn.empty()) required_tools = true;
            }
        }
    }
    if (disable_tools || !req.contains("tools") || !req["tools"].is_array()) {
        return tools;
    }
    for (const auto& item : req["tools"]) {
        if (!item.is_object()) continue;
        json spec;
        if (item.value("type", "") == "function" && item.contains("function") && item["function"].is_object()) {
            spec = item;
        } else if (item.contains("function") && item["function"].is_object()) {
            spec = json{{"type", "function"}, {"function", item["function"]}};
        } else {
            spec = json{{"type", "function"}, {"function", item}};
        }
        const auto& fn = spec["function"];
        if (!fn.is_object()) continue;
        ToolDef td;
        td.name = fn.value("name", "");
        if (td.name.empty()) continue;
        td.spec = std::move(spec);
        if (fn.contains("parameters") && fn["parameters"].is_object() &&
            fn["parameters"].contains("properties") && fn["parameters"]["properties"].is_object()) {
            td.properties = fn["parameters"]["properties"];
        }
        tools.push_back(std::move(td));
    }
    return tools;
}

// Schema-aware parameter decoding: pure type:"string" values stay verbatim.
json decode_param_value(const std::string& raw_val, const json& prop_schema) {
    auto is_strict_type = [](const json& sch, const char* tname) -> bool {
        if (!sch.is_object() || !sch.contains("type")) return false;
        const auto& ty = sch["type"];
        return ty.is_string() && ty.get<std::string>() == tname;
    };
    auto allows_type = [](const json& sch, const char* tname) -> bool {
        if (!sch.is_object() || !sch.contains("type")) return false;
        const auto& ty = sch["type"];
        if (ty.is_string()) return ty.get<std::string>() == tname;
        if (ty.is_array()) {
            for (const auto& e : ty) {
                if (e.is_string() && e.get<std::string>() == tname) return true;
            }
        }
        return false;
    };

    if (is_strict_type(prop_schema, "string")) {
        return json(raw_val);
    }

    const std::string trimmed = trim_copy(raw_val);
    if (is_strict_type(prop_schema, "integer")) {
        try {
            size_t idx = 0;
            const long long v = std::stoll(trimmed, &idx, 10);
            if (idx == trimmed.size()) return json(v);
        } catch (...) {}
        return json(raw_val);
    }
    if (is_strict_type(prop_schema, "number")) {
        try {
            size_t idx = 0;
            const double v = std::stod(trimmed, &idx);
            if (idx == trimmed.size() && std::isfinite(v)) return json(v);
        } catch (...) {}
        return json(raw_val);
    }
    if (is_strict_type(prop_schema, "boolean")) {
        if (trimmed == "true") return json(true);
        if (trimmed == "false") return json(false);
        return json(raw_val);
    }
    if (is_strict_type(prop_schema, "null")) {
        if (trimmed == "null") return json(nullptr);
        return json(raw_val);
    }
    if (is_strict_type(prop_schema, "object")) {
        try {
            auto parsed = json::parse(trimmed);
            if (parsed.is_object()) return parsed;
        } catch (...) {}
        return json(raw_val);
    }
    if (is_strict_type(prop_schema, "array")) {
        try {
            auto parsed = json::parse(trimmed);
            if (parsed.is_array()) return parsed;
        } catch (...) {}
        return json(raw_val);
    }
    if (prop_schema.is_object() && prop_schema.contains("type") && prop_schema["type"].is_array()) {
        if (allows_type(prop_schema, "null") && trimmed == "null") return json(nullptr);
        if (allows_type(prop_schema, "boolean")) {
            if (trimmed == "true") return json(true);
            if (trimmed == "false") return json(false);
        }
        if (allows_type(prop_schema, "integer")) {
            try {
                size_t idx = 0;
                const long long v = std::stoll(trimmed, &idx, 10);
                if (idx == trimmed.size()) return json(v);
            } catch (...) {}
        }
        if (allows_type(prop_schema, "number")) {
            try {
                size_t idx = 0;
                const double v = std::stod(trimmed, &idx);
                if (idx == trimmed.size() && std::isfinite(v)) return json(v);
            } catch (...) {}
        }
        if (allows_type(prop_schema, "object") || allows_type(prop_schema, "array")) {
            try {
                auto parsed = json::parse(trimmed);
                if ((parsed.is_object() && allows_type(prop_schema, "object")) ||
                    (parsed.is_array() && allows_type(prop_schema, "array"))) return parsed;
            } catch (...) {}
        }
        if (allows_type(prop_schema, "string")) return json(raw_val);
    }
    // No schema type provided: keep as string unless it is an explicit JSON object/array/bool/null/number.
    try {
        auto parsed = json::parse(trimmed);
        if (parsed.is_object() || parsed.is_array() || parsed.is_boolean() ||
            parsed.is_null() || parsed.is_number()) {
            return parsed;
        }
    } catch (...) {}
    return json(raw_val);
}

bool parse_qwen4_tool_call_body(const std::string& body,
                                 const std::vector<ToolDef>& tools,
                                 std::string& name_out,
                                 ordered_json& args_out) {
    name_out.clear();
    args_out = ordered_json::object();
    const size_t fn_pos = body.find("<function=");
    if (fn_pos == std::string::npos) return false;
    const size_t fn_name_start = fn_pos + 10;
    const size_t fn_gt = body.find('>', fn_name_start);
    if (fn_gt == std::string::npos) return false;
    name_out = trim_copy(body.substr(fn_name_start, fn_gt - fn_name_start));
    if (name_out.empty()) return false;

    const size_t fn_end = body.rfind("</function>");
    const size_t inner_start = fn_gt + 1;
    const size_t inner_end = (fn_end != std::string::npos && fn_end >= inner_start) ? fn_end : body.size();
    const std::string inner = body.substr(inner_start, inner_end - inner_start);

    json properties = json::object();
    for (const auto& t : tools) {
        if (t.name == name_out && t.properties.is_object()) {
            properties = t.properties;
            break;
        }
    }

    size_t cur = 0;
    while (cur < inner.size()) {
        const size_t p_start = inner.find("<parameter=", cur);
        if (p_start == std::string::npos) break;
        const size_t p_name_start = p_start + 11;
        const size_t p_gt = inner.find('>', p_name_start);
        if (p_gt == std::string::npos) break;
        const std::string param_name = trim_copy(inner.substr(p_name_start, p_gt - p_name_start));
        size_t val_start = p_gt + 1;
        if (val_start < inner.size() && inner[val_start] == '\r') ++val_start;
        if (val_start < inner.size() && inner[val_start] == '\n') ++val_start;

        // Find the closing </parameter> that precedes either another \n<parameter= or end of function body.
        size_t close_pos = std::string::npos;
        size_t search = val_start;
        while (true) {
            const size_t cand = inner.find("</parameter>", search);
            if (cand == std::string::npos) break;
            size_t after = cand + 12;
            while (after < inner.size() && (inner[after] == ' ' || inner[after] == '\t' ||
                                            inner[after] == '\r' || inner[after] == '\n')) ++after;
            if (after == inner.size() || inner.compare(after, 11, "<parameter=") == 0) {
                close_pos = cand;
                break;
            }
            search = cand + 12;
        }
        if (close_pos == std::string::npos) return false; // malformed / truncated parameter

        size_t val_end = close_pos;
        if (val_end > val_start && inner[val_end - 1] == '\n') --val_end;
        if (val_end > val_start && inner[val_end - 1] == '\r') --val_end;
        const std::string raw_val = inner.substr(val_start, val_end - val_start);

        const json sch = (properties.is_object() && properties.contains(param_name))
                             ? properties[param_name]
                             : json();
        args_out[param_name] = ordered_json::parse(decode_param_value(raw_val, sch).dump());
        cur = close_pos + 12;
    }
    return true;
}

// ---------------------------------------------------------------------------
// generation
// ---------------------------------------------------------------------------

struct EmittedToolCall {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments; // JSON string
};

struct GenPiece {
    bool reasoning = false;
    bool has_tool_call = false;
    std::string text;
    EmittedToolCall tool_call;
};

struct GenResult {
    std::string content;
    std::string reasoning;
    std::vector<EmittedToolCall> tool_calls;
    std::string finish_reason = "stop";
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    uint64_t mtp_drafts = 0;
    uint64_t mtp_accepted = 0;
    double mtp_draft_ms = 0.0;
};

struct PrefixCacheEntry {
    std::vector<int32_t> tokens;
    VkQwen4Model::HostCheckpoint state;
    uint64_t last_used = 0;
};

class PrefixCache {
public:
    explicit PrefixCache(size_t max_entries = 8) : max_entries_(max_entries) {}

    bool enabled() const { return max_entries_ > 0; }

    // Find the longest cached entry whose tokens are a strict prefix of `prompt`
    // (len < prompt.size() so at least 1 token is prefilled to yield fresh logits).
    const PrefixCacheEntry* find_longest_prefix(const std::vector<int32_t>& prompt, size_t& match_len_out) {
        match_len_out = 0;
        const PrefixCacheEntry* best = nullptr;
        for (const auto& e : entries_) {
            const size_t n = e.tokens.size();
            if (n == 0 || n >= prompt.size() || n <= match_len_out) continue;
            if (std::memcmp(e.tokens.data(), prompt.data(), n * sizeof(int32_t)) == 0) {
                match_len_out = n;
                best = &e;
            }
        }
        if (best != nullptr) {
            const_cast<PrefixCacheEntry*>(best)->last_used = ++tick_;
        }
        return best;
    }

    // Store a checkpoint if no entry already holds this exact token length/prefix.
    void store(const std::vector<int32_t>& tokens, VkQwen4Model& model) {
        if (max_entries_ == 0 || tokens.empty() || model.host_checkpoint_bytes() == 0) return;
        for (auto& e : entries_) {
            if (e.tokens.size() == tokens.size() &&
                std::memcmp(e.tokens.data(), tokens.data(), tokens.size() * sizeof(int32_t)) == 0) {
                e.last_used = ++tick_;
                return;
            }
        }
        PrefixCacheEntry* dst = nullptr;
        if (entries_.size() < max_entries_) {
            entries_.emplace_back();
            dst = &entries_.back();
        } else {
            // Evict least-recently-used entry.
            auto it = std::min_element(entries_.begin(), entries_.end(),
                                       [](const auto& a, const auto& b) { return a.last_used < b.last_used; });
            dst = &(*it);
        }
        dst->tokens = tokens;
        model.save_state_to_host(dst->state);
        dst->last_used = ++tick_;
    }

    size_t size() const { return entries_.size(); }
    size_t capacity() const { return max_entries_; }

private:
    size_t max_entries_ = 8;
    uint64_t tick_ = 0;
    std::vector<PrefixCacheEntry> entries_;
};

class Generator {
public:
    Generator(VkQwen4Model& model, const Tokenizer& tok, uint32_t max_seq,
              int spec = 0, float spec_min_p = 0.0f, PrefixCache* prefix_cache = nullptr)
        : model_(model), tok_(tok), max_seq_(max_seq), spec_(spec),
          spec_min_p_(spec_min_p), prefix_cache_(prefix_cache) {
        eos_im_end_ = require_token("<|im_end|>");
        eos_endoftext_ = require_token("<|endoftext|>");
        think_start_ = require_token("<think>");
        think_end_ = require_token("</think>");
        tool_call_start_ = require_token("<tool_call>");
        tool_call_end_ = require_token("</tool_call>");
    }

    int32_t think_end_id() const { return think_end_; }
    int32_t think_start_id() const { return think_start_; }

    // on_piece (optional) is called for every emitted text piece or completed tool call.
    GenResult generate(const std::vector<int32_t>& prompt, int max_tokens, const SampleParams& sp,
                       const std::vector<std::string>& stops, bool reasoning_on,
                       int reasoning_budget,
                       const std::vector<ToolDef>& tools,
                       const std::string& call_id_prefix,
                       const std::function<void(const GenPiece&)>& on_piece);

private:
    int32_t require_token(const std::string& text) const {
        const auto ids = tok_.encode(text, true);
        if (ids.size() != 1) throw std::runtime_error("token not found: " + text);
        return ids[0];
    }

    VkQwen4Model& model_;
    const Tokenizer& tok_;
    uint32_t max_seq_;
    int spec_ = 0;
    float spec_min_p_ = 0.0f;
    PrefixCache* prefix_cache_ = nullptr;
    int32_t eos_im_end_ = -1;
    int32_t eos_endoftext_ = -1;
    int32_t think_start_ = -1;
    int32_t think_end_ = -1;
    int32_t tool_call_start_ = -1;
    int32_t tool_call_end_ = -1;
};

GenResult Generator::generate(const std::vector<int32_t>& prompt, int max_tokens, const SampleParams& sp,
                              const std::vector<std::string>& stops, bool reasoning_on,
                              int reasoning_budget,
                              const std::vector<ToolDef>& tools,
                              const std::string& call_id_prefix,
                              const std::function<void(const GenPiece&)>& on_piece) {
    GenResult res;
    res.prompt_tokens = static_cast<int>(prompt.size());
    if (prompt.empty()) throw std::runtime_error("empty prompt");
    if (prompt.size() >= max_seq_) throw std::runtime_error("prompt exceeds max sequence length");
    max_tokens = std::max(1, std::min<int>(max_tokens, static_cast<int>(max_seq_ - prompt.size())));

    const bool use_pcache = (prefix_cache_ != nullptr && prefix_cache_->enabled());
    size_t matched = 0;
    const PrefixCacheEntry* hit = use_pcache ? prefix_cache_->find_longest_prefix(prompt, matched) : nullptr;
    const auto t_pf0 = clk::now();
    if (hit != nullptr) {
        model_.load_state_from_host(hit->state);
        res.cached_tokens = static_cast<int>(matched);
    } else {
        model_.reset_state();
        matched = 0;
    }

    std::vector<float> logits;
    const size_t p_total = prompt.size();
    const size_t slice_step = VkQwen4Model::kPrefillChunk;
    size_t cur = matched;
    size_t last_slice_start = matched;
    while (cur < p_total) {
        const size_t end = std::min(p_total, cur + slice_step);
        const bool is_last = (end == p_total);
        last_slice_start = cur;
        std::vector<int32_t> slice(prompt.begin() + static_cast<std::ptrdiff_t>(cur),
                                   prompt.begin() + static_cast<std::ptrdiff_t>(end));
        VkPrefillTimings pf{};
        model_.forward_prefill(slice, is_last, is_last ? &logits : nullptr, &pf);
        cur = end;
        if (!is_last && use_pcache) {
            std::vector<int32_t> prefix_snap(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(cur));
            prefix_cache_->store(prefix_snap, model_);
        }
    }
    // (a) Save end-of-prompt checkpoint BEFORE mtp_wu (immune to assistant JSON key reordering).
    if (use_pcache && (p_total - matched) > 0) {
        prefix_cache_->store(prompt, model_);
    }

    const bool spec_on = (spec_ > 0) && model_.mtp_available();
    if (spec_on) {
        // Re-sync blk.40 cleanly on the tail <=128 tokens of the final prefill slice so
        // restored checkpoints never leave blk.40's QSA KV or mtp_pos_ out of sync.
        model_.reset_mtp_state();
        const uint32_t p = static_cast<uint32_t>(p_total);
        const uint32_t s_start = static_cast<uint32_t>(last_slice_start);
        const uint32_t window = 128u;
        uint32_t j0 = (p > window) ? (p - window) : 1u;
        j0 = std::max(1u, (j0 / 4u) * 4u);
        if (j0 <= s_start) j0 = s_start + 1u;
        if (j0 < p) {
            std::vector<int32_t> wu_ids;
            std::vector<VkDeviceAddress> wu_seeds;
            wu_ids.reserve(p - j0);
            wu_seeds.reserve(p - j0);
            for (uint32_t j = j0; j < p; ++j) {
                wu_ids.push_back(prompt[j]);
                wu_seeds.push_back(model_.prefill_row_addr(j - 1u - s_start));
            }
            model_.catchup_mtp_batch(wu_ids.data(), wu_seeds.data(),
                                     static_cast<uint32_t>(wu_ids.size()), false);
        }
    }
    res.prefill_ms = std::chrono::duration<double, std::milli>(clk::now() - t_pf0).count();

    std::vector<int32_t> seq_tokens = prompt;
    bool seq_exact = true;
    std::unordered_map<int32_t, int> gen_seen;

    std::mt19937_64 rng(sp.seed ? sp.seed : 1234);
    int32_t next = sample_token(logits, sp, rng, &gen_seen);

    bool in_think = reasoning_on;
    int think_tokens = 0;
    const bool parse_tools = !tools.empty();
    bool in_tool_call = false;
    bool at_line_start = true; // true at content start or after newline (+ optional spaces/tabs)
    std::string tool_call_buf;
    std::string tool_byte_pending;
    std::string byte_pending;  // incomplete UTF-8
    std::string content_all;
    std::string reasoning_all;

    auto emit = [&](bool reasoning, const std::string& delta) {
        if (delta.empty()) return;
        if (reasoning) reasoning_all += delta; else content_all += delta;
        if (on_piece) {
            GenPiece gp;
            gp.reasoning = reasoning;
            gp.text = delta;
            on_piece(gp);
        }
    };
    auto emit_tool_call = [&](const EmittedToolCall& tc) {
        res.tool_calls.push_back(tc);
        if (on_piece) {
            GenPiece gp;
            gp.has_tool_call = true;
            gp.tool_call = tc;
            on_piece(gp);
        }
    };
    auto update_line_start = [&](const std::string& s) {
        for (char c : s) {
            if (c == '\n' || c == '\r') at_line_start = true;
            else if (c == ' ' || c == '\t') { /* preserve at_line_start */ }
            else at_line_start = false;
        }
    };

    // stop-sequence safe streaming: hold back a tail that could be a stop prefix
    size_t max_stop = 0;
    for (const auto& s : stops) max_stop = std::max(max_stop, s.size());
    std::string content_pending;
    bool stop_hit = false;

    // Emit one committed token; returns: 0=continue, 1=done (EOS/stop/length/error), 2=budget forced think_end_
    auto emit_tok = [&](int32_t& tok) -> int {
        if (tok < 0) { res.finish_reason = "error"; return 1; }
        if (tok == eos_im_end_ || tok == eos_endoftext_) {
            // Never emit a broken truncated call if EOS arrives mid-<tool_call>.
            if (in_tool_call) {
                in_tool_call = false;
                tool_call_buf.clear();
                tool_byte_pending.clear();
            }
            res.finish_reason = "stop";
            return 1;
        }
        bool forced_think_end = false;
        if (in_think && think_tokens >= reasoning_budget && tok != think_end_) {
            tok = think_end_;
            forced_think_end = true;
        }
        if (in_think) {
            if (tok == think_end_) {
                in_think = false;
                at_line_start = true;
                byte_pending.clear();
            } else {
                std::string piece = (tok == think_start_) ? std::string() : tok_.decode_token(tok);
                byte_pending += piece;
                const size_t ok = utf8_valid_prefix(byte_pending);
                emit(true, byte_pending.substr(0, ok));
                byte_pending.erase(0, ok);
                ++think_tokens;
            }
        } else if (in_tool_call) {
            if (tok == tool_call_end_) {
                if (!tool_byte_pending.empty()) {
                    tool_call_buf += tool_byte_pending;
                    tool_byte_pending.clear();
                }
                std::string fn_name;
                ordered_json fn_args;
                if (parse_qwen4_tool_call_body(tool_call_buf, tools, fn_name, fn_args)) {
                    EmittedToolCall tc;
                    tc.index = static_cast<int>(res.tool_calls.size());
                    tc.id = call_id_prefix + "_" + std::to_string(tc.index);
                    tc.name = std::move(fn_name);
                    tc.arguments = fn_args.dump();
                    emit_tool_call(tc);
                } else {
                    std::fprintf(stderr, "[server] dropped malformed tool_call: %s\n", tool_call_buf.c_str());
                }
                in_tool_call = false;
                tool_call_buf.clear();
                at_line_start = true;
            } else {
                tool_byte_pending += tok_.decode_token(tok);
                const size_t ok = utf8_valid_prefix(tool_byte_pending);
                tool_call_buf += tool_byte_pending.substr(0, ok);
                tool_byte_pending.erase(0, ok);
            }
        } else if (parse_tools && tok == tool_call_start_) {
            // Note: Qwen4's native template emits the type=3 <tool_call> control token
            // immediately after content with no preceding newline (e.g., "parameters.<tool_call>").
            // Flush any buffered content before entering tool call mode.
            if (!content_pending.empty()) {
                emit(false, content_pending);
                content_pending.clear();
            }
            byte_pending.clear();
            in_tool_call = true;
            tool_call_buf.clear();
            tool_byte_pending.clear();
        } else {
            std::string piece;
            if (tok != think_end_ && tok != think_start_) {
                piece = tok_.decode_token(tok);
            }
            byte_pending += piece;
            const size_t ok = utf8_valid_prefix(byte_pending);
            const std::string delta = byte_pending.substr(0, ok);
            byte_pending.erase(0, ok);
            if (!delta.empty()) update_line_start(delta);
            content_pending += delta;

            size_t cut = std::string::npos;
            for (const auto& s : stops) {
                if (s.empty()) continue;
                const size_t p = content_pending.find(s);
                if (p != std::string::npos && p < cut) cut = p;
            }
            if (cut != std::string::npos) {
                emit(false, content_pending.substr(0, cut));
                content_pending.clear();
                stop_hit = true;
                res.finish_reason = "stop";
            } else if (content_pending.size() > max_stop) {
                const size_t safe = content_pending.size() - max_stop;
                emit(false, content_pending.substr(0, safe));
                content_pending.erase(0, safe);
            }
        }
        if (stop_hit) return 1;
        ++res.completion_tokens;
        if (res.completion_tokens >= max_tokens) {
            // Cut off by max_tokens: if mid-<tool_call>, keep finish_reason="length" and discard partial call.
            if (in_tool_call) {
                in_tool_call = false;
                tool_call_buf.clear();
                tool_byte_pending.clear();
            }
            res.finish_reason = "length";
            return 1;
        }
        return forced_think_end ? 2 : 0;
    };

    while (res.completion_tokens < max_tokens) {
        const int st_first = emit_tok(next);
        if (st_first == 1) break;

        const int rem = max_tokens - res.completion_tokens;
        const int cur_spec = spec_on ? std::min(spec_, rem - 1) : 0;
        if (cur_spec <= 0) {
            VkForwardTimings ft{};
            const bool is_greedy = (sp.temperature <= 0.0f) ||
                                   (sp.top_k == 1 && sp.presence_penalty == 0.0f && sp.repetition_penalty == 1.0f);
            seq_tokens.push_back(next);
            ++gen_seen[next];
            if (is_greedy) {
                next = vk_forward_token_greedy(model_, next, &ft);
            } else {
                model_.forward_token(next, true, &logits, &ft);
                next = sample_token(logits, sp, rng, &gen_seen);
            }
            res.decode_ms += ft.total_ms;
            continue;
        }

        const auto td0 = clk::now();
        VkDeviceAddress seed = 0;
        if (model_.prefill_last_rows() > 0u) {
            const uint32_t seed_row = model_.prefill_last_rows() - 1;
            model_.copy_prefill_row_to_seed(seed_row);
            seed = model_.prefill_row_addr(seed_row);
        } else {
            model_.copy_current_R_to_seed();
            seed = model_.mtp_seed_addr();
        }
        model_.snapshot_state();

        std::vector<int32_t> drafts;
        std::vector<float> draft_probs;
        double draft_call_ms = 0.0;
        model_.draft_mtp_steps(next, seed, static_cast<uint32_t>(cur_spec),
                               drafts, draft_probs, &draft_call_ms, false);
        const int orig_drafts = static_cast<int>(drafts.size());
        int keep = orig_drafts;
        if (spec_min_p_ > 0.0f && orig_drafts > 1) {
            for (int k = 0; k < orig_drafts; ++k) {
                if (draft_probs[static_cast<size_t>(k)] < spec_min_p_) {
                    keep = std::max(1, k);
                    break;
                }
            }
            drafts.resize(static_cast<size_t>(keep));
        }
        res.mtp_drafts += static_cast<uint64_t>(keep);
        res.mtp_draft_ms += draft_call_ms;

        std::vector<int32_t> verify;
        verify.reserve(static_cast<size_t>(keep) + 1);
        verify.push_back(next);
        for (int32_t d : drafts) verify.push_back(d);

        std::vector<std::vector<float>> row_logits;
        std::vector<float> last_logits;
        VkPrefillTimings vt{};
        model_.forward_prefill_rows(verify, &row_logits, &last_logits, &vt);

        int r = 0;
        int32_t bonus = -1;
        // Include verify[0..k] in a temporary penalty map when penalties are active.
        const bool need_pen = (sp.temperature > 0.0f) &&
                              (sp.presence_penalty != 0.0f || sp.repetition_penalty != 1.0f);
        std::unordered_map<int32_t, int> step_seen;
        if (need_pen) {
            step_seen = gen_seen;
            ++step_seen[next];
        }
        for (int k = 0; k < keep; ++k) {
            bool acc = false;
            const int32_t cand = verify_sample_token(row_logits[static_cast<size_t>(k)], sp, rng,
                                                     drafts[static_cast<size_t>(k)], &acc,
                                                     need_pen ? &step_seen : nullptr);
            if (acc) {
                ++r;
                if (need_pen) ++step_seen[drafts[static_cast<size_t>(k)]];
            } else {
                bonus = cand;
                break;
            }
        }
        if (r == keep) {
            bonus = sample_token(row_logits[static_cast<size_t>(r)], sp, rng,
                                 need_pen ? &step_seen : nullptr);
        }
        ++gen_seen[next];

        // Emit up to `r` accepted drafts, stopping early if EOS/stop/length/think-budget reached.
        bool finished = false;
        int r_commit = 0;
        bool override_next = false;
        for (int k = 0; k < r; ++k) {
            int32_t tok_k = drafts[static_cast<size_t>(k)];
            if (in_think && think_tokens >= reasoning_budget && tok_k != think_end_) {
                next = think_end_;
                override_next = true;
                break;
            }
            const int est = emit_tok(tok_k);
            if (est == 1) {
                if (res.finish_reason == "length") ++r_commit;
                res.mtp_accepted += static_cast<uint64_t>(r_commit);
                finished = true;
                break;
            }
            ++r_commit;
        }
        if (finished) {
            if (r_commit < keep && model_.restore_verify_row(static_cast<uint32_t>(r_commit))) {
                for (int k = 0; k <= r_commit; ++k) seq_tokens.push_back(verify[static_cast<size_t>(k)]);
            } else if (r_commit == keep) {
                for (int32_t tid : verify) seq_tokens.push_back(tid);
            } else {
                seq_exact = false;
            }
            res.decode_ms += std::chrono::duration<double, std::milli>(clk::now() - td0).count();
            break;
        }
        res.mtp_accepted += static_cast<uint64_t>(r_commit);
        for (int k = 0; k < r_commit; ++k) ++gen_seen[drafts[static_cast<size_t>(k)]];
        if (!override_next) next = bonus;

        if (r_commit == keep && keep == orig_drafts) {
            const VkDeviceAddress cu_seed = model_.prefill_row_addr(static_cast<uint32_t>(keep - 1));
            model_.catchup_mtp_batch(&verify.back(), &cu_seed, 1u, false);
            for (int32_t tid : verify) seq_tokens.push_back(tid);
        } else if (r_commit == keep) {
            model_.restore_mtp_snapshot();
            std::vector<VkDeviceAddress> cu_seeds(static_cast<size_t>(keep + 1));
            cu_seeds[0] = model_.mtp_seed_addr();
            for (int j = 1; j <= keep; ++j) {
                cu_seeds[static_cast<size_t>(j)] = model_.prefill_row_addr(static_cast<uint32_t>(j - 1));
            }
            model_.catchup_mtp_batch(verify.data(), cu_seeds.data(),
                                     static_cast<uint32_t>(keep + 1), false);
            for (int32_t tid : verify) seq_tokens.push_back(tid);
        } else {
            if (model_.restore_verify_row(static_cast<uint32_t>(r_commit))) {
                std::vector<VkDeviceAddress> cu_seeds(static_cast<size_t>(r_commit + 1));
                cu_seeds[0] = model_.mtp_seed_addr();
                for (int k = 1; k <= r_commit; ++k) {
                    cu_seeds[static_cast<size_t>(k)] = model_.prefill_row_addr(static_cast<uint32_t>(k - 1));
                }
                model_.catchup_mtp_batch(verify.data(), cu_seeds.data(),
                                         static_cast<uint32_t>(r_commit + 1), false);
                for (int k = 0; k <= r_commit; ++k) seq_tokens.push_back(verify[static_cast<size_t>(k)]);
            } else {
                model_.restore_state();
                std::vector<int32_t> replay(verify.begin(), verify.begin() + r_commit + 1);
                std::vector<std::vector<float>> rr;
                std::vector<float> rl;
                VkPrefillTimings rt{};
                model_.forward_prefill_rows(replay, &rr, &rl, &rt);
                std::vector<VkDeviceAddress> cu_seeds(replay.size());
                cu_seeds[0] = model_.mtp_seed_addr();
                for (size_t k = 1; k < replay.size(); ++k) {
                    cu_seeds[k] = model_.prefill_row_addr(static_cast<uint32_t>(k - 1));
                }
                model_.catchup_mtp_batch(replay.data(), cu_seeds.data(),
                                         static_cast<uint32_t>(replay.size()), false);
                for (int32_t tid : replay) seq_tokens.push_back(tid);
            }
        }
        res.decode_ms += std::chrono::duration<double, std::milli>(clk::now() - td0).count();
    }
    if (!content_pending.empty()) emit(false, content_pending);
    if (!res.tool_calls.empty() && res.finish_reason == "stop") {
        res.finish_reason = "tool_calls";
    }
    // (b) Save end-of-turn checkpoint when trunk state exactly matches seq_tokens.
    if (use_pcache && seq_exact && seq_tokens.size() == model_.pos() && seq_tokens.size() > prompt.size()) {
        prefix_cache_->store(seq_tokens, model_);
    }
    res.content = content_all;
    res.reasoning = reasoning_all;
    return res;
}

// ---------------------------------------------------------------------------
// HTTP plumbing
// ---------------------------------------------------------------------------

bool send_all(SOCKET s, const char* data, size_t len) {
    while (len > 0) {
        const int n = ::send(s, data, static_cast<int>(len), 0);
        if (n <= 0) return false;
        data += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool send_all(SOCKET s, const std::string& d) { return send_all(s, d.data(), d.size()); }

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_request(SOCKET s, HttpRequest& req) {
    std::string buf;
    char tmp[8192];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        const int n = ::recv(s, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20)) return false;
    }
    const std::string head = buf.substr(0, header_end);
    const size_t sp1 = head.find(' ');
    const size_t sp2 = head.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    req.method = head.substr(0, sp1);
    req.path = head.substr(sp1 + 1, sp2 - sp1 - 1);
    const size_t q = req.path.find('?');
    if (q != std::string::npos) req.path = req.path.substr(0, q);

    size_t content_length = 0;
    std::string lower = head;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const size_t cl = lower.find("content-length:");
    if (cl != std::string::npos) {
        content_length = static_cast<size_t>(std::stoull(lower.substr(cl + 15)));
    }
    req.body = buf.substr(header_end + 4);
    while (req.body.size() < content_length) {
        const int n = ::recv(s, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        req.body.append(tmp, static_cast<size_t>(n));
    }
    return true;
}

void send_response(SOCKET s, int status, const std::string& ctype, const std::string& body) {
    const char* reason = status == 200 ? "OK" : (status == 400 ? "Bad Request" : (status == 404 ? "Not Found" : "Internal Server Error"));
    std::string h = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
    h += "Content-Type: " + ctype + "\r\n";
    h += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    h += "Connection: close\r\n\r\n";
    send_all(s, h);
    send_all(s, body);
}

void send_sse_headers(SOCKET s) {
    std::string h = "HTTP/1.1 200 OK\r\n";
    h += "Content-Type: text/event-stream\r\n";
    h += "Cache-Control: no-cache\r\n";
    h += "Connection: close\r\n";
    h += "X-Accel-Buffering: no\r\n\r\n";
    send_all(s, h);
}

// ---------------------------------------------------------------------------
// server
// ---------------------------------------------------------------------------

class Qwen4Server {
public:
    Qwen4Server(VkQwen4Model& model, const Tokenizer& tok, uint32_t max_seq, std::string default_effort,
                int spec = 0, float spec_min_p = 0.0f, size_t prefix_cache_slots = 8)
        : prefix_cache_(prefix_cache_slots),
          gen_(model, tok, max_seq, spec, spec_min_p, &prefix_cache_),
          model_(model), tok_(tok), max_seq_(max_seq), default_effort_(std::move(default_effort)) {}

    int run(uint16_t port) {
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("WSAStartup failed");
        SOCKET ls = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (ls == INVALID_SOCKET) throw std::runtime_error("socket() failed");
        BOOL yes = TRUE;
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (::bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
            throw std::runtime_error("bind(127.0.0.1:" + std::to_string(port) + ") failed");
        }
        ::listen(ls, 16);
        std::printf("[server] listening on http://127.0.0.1:%u\n", port);
        std::fflush(stdout);
        for (;;) {
            SOCKET c = ::accept(ls, nullptr, nullptr);
            if (c == INVALID_SOCKET) continue;
            BOOL nodelay = TRUE;
            setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
            try {
                handle(c);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[server] request failed: %s\n", ex.what());
            }
            ::closesocket(c);
        }
        WSACleanup();
        return 0;
    }

private:
    void handle(SOCKET s) {
        HttpRequest req;
        if (!read_request(s, req)) return;
        if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
            send_response(s, 200, "application/json", R"({"status":"ok"})");
        } else if (req.method == "GET" && req.path == "/v1/models") {
            json j;
            j["object"] = "list";
            j["data"] = json::array({json{{"id", kModelId}, {"object", "model"}, {"owned_by", "qwen4-vk"}}});
            send_response(s, 200, "application/json", j.dump());
        } else if (req.method == "GET" && req.path == "/metrics") {
            send_response(s, 200, "application/json", metrics_json().dump());
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            handle_chat(s, req.body);
        } else {
            send_response(s, 404, "application/json", R"({"error":{"message":"not found"}})");
        }
    }

    json metrics_json() {
        const auto ecs = model_.expert_cache_stats();
        json j;
        j["cache_hit_rate"] = ecs.hit_rate_pct() / 100.0;
        j["cache_hits"] = ecs.hits;
        j["cache_misses"] = ecs.misses;
        j["last_cache_hit_rate"] = last_req_cache_hit_rate_;
        j["last_cache_hits"] = last_req_cache_hits_;
        j["last_cache_misses"] = last_req_cache_misses_;
        j["mtp_accept_rate"] = mtp_drafts_ ? static_cast<double>(mtp_accepted_) / static_cast<double>(mtp_drafts_) : 0.0;
        j["mtp_drafts"] = mtp_drafts_;
        j["mtp_accepted"] = mtp_accepted_;
        j["prefill_tok_s"] = last_prefill_tok_s_;
        j["decode_tok_s"] = last_decode_tok_s_;
        const auto snap = model_.memory_budget();
        uint64_t dev = 0;
        for (const auto& h : snap.heaps) {
            if ((h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) dev += h.usage_bytes;
        }
        j["device_local_mib"] = static_cast<double>(dev) / (1024.0 * 1024.0);
        j["prefix_cache_hits"] = prefix_cache_hits_;
        j["prefix_cached_tokens"] = prefix_cached_tokens_;
        j["prefix_cache_entries"] = prefix_cache_.size();
        j["requests"] = requests_.load();
        j["kv_cache"] = kv_cache_mode_name(model_.kv_cache_mode());
        j["kv_offload"] = model_.kv_offload_enabled();
        return j;
    }

    void handle_chat(SOCKET s, const std::string& body) {
        json req;
        try {
            req = json::parse(body);
        } catch (const std::exception&) {
            send_response(s, 400, "application/json", R"({"error":{"message":"invalid JSON"}})");
            return;
        }
        const std::string effort = effort_from_request(req, default_effort_);
        const bool reasoning_on = effort != "off";
        const int reasoning_budget = req.value("reasoning_budget_tokens", 2048);
        const bool stream = req.value("stream", false);
        bool include_usage = false;
        if (req.contains("stream_options") && req["stream_options"].is_object()) {
            include_usage = req["stream_options"].value("include_usage", false);
        }
        const int max_tokens = req.value("max_tokens", req.value("max_completion_tokens", 512));
        const bool use_qwen4_defaults = []() {
            const char* s = std::getenv("QWEN4_SAMPLING_DEFAULTS");
            return (!s || !*s) ? true : (s[0] != '0');
        }();
        SampleParams sp;
        if (use_qwen4_defaults) {
            // Qwen4 mode-aware defaults (explicit request fields always override).
            if (reasoning_on) {
                sp.temperature = 1.0f;
                sp.top_p = 0.95f;
                sp.top_k = 20;
                sp.presence_penalty = 0.0f;
            } else {
                sp.temperature = 0.7f;
                sp.top_p = 0.80f;
                sp.top_k = 20;
                sp.presence_penalty = 1.5f;
            }
        }
        if (req.contains("temperature") && !req["temperature"].is_null()) {
            sp.temperature = req["temperature"].get<float>();
        }
        if (req.contains("top_k") && !req["top_k"].is_null()) {
            sp.top_k = req["top_k"].get<int>();
        }
        if (req.contains("top_p") && !req["top_p"].is_null()) {
            sp.top_p = req["top_p"].get<float>();
        }
        if (req.contains("presence_penalty") && !req["presence_penalty"].is_null()) {
            sp.presence_penalty = req["presence_penalty"].get<float>();
        }
        if (req.contains("repetition_penalty") && !req["repetition_penalty"].is_null()) {
            sp.repetition_penalty = req["repetition_penalty"].get<float>();
        }
        sp.seed = req.value("seed", static_cast<uint64_t>(0));
        std::vector<std::string> stops;
        if (req.contains("stop")) {
            if (req["stop"].is_string()) stops.push_back(req["stop"].get<std::string>());
            else if (req["stop"].is_array()) {
                for (const auto& x : req["stop"]) if (x.is_string()) stops.push_back(x.get<std::string>());
            }
        }
        bool disable_tools = false;
        bool required_tools = false;
        std::string forced_fn;
        const std::vector<ToolDef> tools = parse_tools_req(req, disable_tools, required_tools, forced_fn);

        std::vector<ChatMsg> msgs;
        if (req.contains("messages")) {
            for (const auto& m : req["messages"]) {
                ChatMsg cm;
                cm.role = m.value("role", "user");
                cm.tool_call_id = m.value("tool_call_id", "");
                cm.name = m.value("name", "");
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                    cm.reasoning = m["reasoning_content"].get<std::string>();
                } else if (m.contains("reasoning") && m["reasoning"].is_string()) {
                    cm.reasoning = m["reasoning"].get<std::string>();
                }
                if (m.contains("content")) {
                    if (m["content"].is_string()) cm.content = m["content"].get<std::string>();
                    else if (m["content"].is_array()) {
                        for (const auto& part : m["content"]) {
                            if (part.is_string()) cm.content += part.get<std::string>();
                            else if (part.is_object() && part.value("type", "") == "text") cm.content += part.value("text", "");
                        }
                    }
                }
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"]) {
                        if (!tc.is_object()) continue;
                        ChatToolCall ctc;
                        ctc.id = tc.value("id", "");
                        const json& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
                        ctc.name = fn.value("name", "");
                        if (fn.contains("arguments")) {
                            const auto& a = fn["arguments"];
                            if (a.is_object()) {
                                try {
                                    auto parsed = ordered_json::parse(a.dump());
                                    if (parsed.is_object()) ctc.arguments = std::move(parsed);
                                } catch (...) {}
                            } else if (a.is_string()) {
                                const std::string as = trim_copy(a.get<std::string>());
                                if (!as.empty()) {
                                    try {
                                        auto parsed = ordered_json::parse(as);
                                        if (parsed.is_object()) ctc.arguments = std::move(parsed);
                                    } catch (...) {}
                                }
                            }
                        }
                        if (!ctc.name.empty()) cm.tool_calls.push_back(std::move(ctc));
                    }
                }
                msgs.push_back(std::move(cm));
            }
        }
        std::vector<int32_t> prompt = encode_chat_prompt(tok_, msgs, tools, forced_fn, required_tools, effort, true);
        if (prompt.empty() || prompt.size() >= max_seq_) {
            send_response(s, 400, "application/json",
                          R"({"error":{"message":"prompt is empty or exceeds max_seq"}})");
            return;
        }
        const int clamped_max_tokens = std::max(
            1, std::min<int>(max_tokens, static_cast<int>(max_seq_ - prompt.size())));

        std::lock_guard<std::mutex> lock(gen_mutex_);
        ++requests_;

        const uint64_t req_num = requests_.load();
        const std::string id = "chatcmpl-" + std::to_string(req_num);
        const std::string call_id_prefix = "call_" + std::to_string(req_num);
        const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        if (stream) {
            send_sse_headers(s);
            json head;
            head["id"] = id; head["object"] = "chat.completion.chunk"; head["created"] = created;
            head["model"] = kModelId;
            head["choices"] = json::array({json{{"index", 0}, {"delta", json{{"role", "assistant"}}}, {"finish_reason", nullptr}}});
            send_all(s, "data: " + head.dump() + "\n\n");

            auto on_piece = [&](const GenPiece& p) {
                json ch;
                ch["id"] = id; ch["object"] = "chat.completion.chunk"; ch["created"] = created;
                ch["model"] = kModelId;
                json delta;
                if (p.has_tool_call) {
                    delta["tool_calls"] = json::array({json{
                        {"index", p.tool_call.index},
                        {"id", p.tool_call.id},
                        {"type", "function"},
                        {"function", json{
                            {"name", p.tool_call.name},
                            {"arguments", p.tool_call.arguments}
                        }}
                    }});
                } else if (p.reasoning) {
                    delta["reasoning_content"] = p.text;
                } else {
                    delta["content"] = p.text;
                }
                ch["choices"] = json::array({json{{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}});
                send_all(s, "data: " + ch.dump() + "\n\n");
            };
            const auto ecs0 = model_.expert_cache_stats();
            const GenResult r = gen_.generate(prompt, clamped_max_tokens, sp, stops, reasoning_on, reasoning_budget,
                                              tools, call_id_prefix, on_piece);
            const auto ecs1 = model_.expert_cache_stats();
            json fin;
            fin["id"] = id; fin["object"] = "chat.completion.chunk"; fin["created"] = created;
            fin["model"] = kModelId;
            fin["choices"] = json::array({json{{"index", 0}, {"delta", json::object()}, {"finish_reason", r.finish_reason}}});
            send_all(s, "data: " + fin.dump() + "\n\n");
            if (include_usage) {
                json u;
                u["id"] = id; u["object"] = "chat.completion.chunk"; u["created"] = created;
                u["model"] = kModelId;
                u["choices"] = json::array();
                u["usage"] = json{
                    {"prompt_tokens", r.prompt_tokens},
                    {"completion_tokens", r.completion_tokens},
                    {"total_tokens", r.prompt_tokens + r.completion_tokens},
                    {"prompt_tokens_details", json{{"cached_tokens", r.cached_tokens}}}
                };
                send_all(s, "data: " + u.dump() + "\n\n");
            }
            send_all(s, "data: [DONE]\n\n");
            update_rates(req_num, r, ecs0, ecs1);
        } else {
            const auto ecs0 = model_.expert_cache_stats();
            const GenResult r = gen_.generate(prompt, clamped_max_tokens, sp, stops, reasoning_on, reasoning_budget,
                                              tools, call_id_prefix, nullptr);
            const auto ecs1 = model_.expert_cache_stats();
            json resp;
            resp["id"] = id; resp["object"] = "chat.completion"; resp["created"] = created;
            resp["model"] = kModelId;
            json msg;
            msg["role"] = "assistant";
            if (!r.tool_calls.empty()) {
                msg["content"] = r.content.empty() ? json(nullptr) : json(r.content);
                json tcs = json::array();
                for (const auto& tc : r.tool_calls) {
                    tcs.push_back(json{
                        {"id", tc.id},
                        {"type", "function"},
                        {"function", json{{"name", tc.name}, {"arguments", tc.arguments}}}
                    });
                }
                msg["tool_calls"] = std::move(tcs);
            } else {
                msg["content"] = r.content;
            }
            if (!r.reasoning.empty() || reasoning_on) msg["reasoning_content"] = r.reasoning;
            resp["choices"] = json::array({json{{"index", 0}, {"message", msg}, {"finish_reason", r.finish_reason}}});
            resp["usage"] = json{
                {"prompt_tokens", r.prompt_tokens},
                {"completion_tokens", r.completion_tokens},
                {"total_tokens", r.prompt_tokens + r.completion_tokens},
                {"prompt_tokens_details", json{{"cached_tokens", r.cached_tokens}}}
            };
            send_response(s, 200, "application/json", resp.dump());
            update_rates(req_num, r, ecs0, ecs1);
        }
    }

    void update_rates(uint64_t req_num, const GenResult& r,
                      const ExpertCacheStats& ecs0, const ExpertCacheStats& ecs1) {
        const int new_prompt = std::max(0, r.prompt_tokens - r.cached_tokens);
        if (r.prefill_ms > 0 && new_prompt > 0) {
            last_prefill_tok_s_ = 1000.0 * static_cast<double>(new_prompt) / r.prefill_ms;
        }
        if (r.decode_ms > 0 && r.completion_tokens > 0) {
            last_decode_tok_s_ = 1000.0 * static_cast<double>(r.completion_tokens) / r.decode_ms;
        }
        if (r.cached_tokens > 0) {
            ++prefix_cache_hits_;
            prefix_cached_tokens_ += static_cast<uint64_t>(r.cached_tokens);
        }
        const uint64_t rh = (ecs1.hits >= ecs0.hits) ? (ecs1.hits - ecs0.hits) : 0;
        const uint64_t rm = (ecs1.misses >= ecs0.misses) ? (ecs1.misses - ecs0.misses) : 0;
        last_req_cache_hits_ = rh;
        last_req_cache_misses_ = rm;
        last_req_cache_hit_rate_ = (rh + rm) ? (static_cast<double>(rh) / static_cast<double>(rh + rm)) : 0.0;
        mtp_drafts_ += r.mtp_drafts;
        mtp_accepted_ += r.mtp_accepted;
        std::printf("[server] req=%llu p=%d(cr=%d) c=%d pf=%.1fms(%.1f) dec=%.1fms(%.1f) "
                    "req_hit=%.1f%%(%llu/%llu) cum_hit=%.1f%% mtp=%llu/%llu fin=%s\n",
                    static_cast<unsigned long long>(req_num),
                    r.prompt_tokens, r.cached_tokens, r.completion_tokens,
                    r.prefill_ms, last_prefill_tok_s_,
                    r.decode_ms, last_decode_tok_s_,
                    100.0 * last_req_cache_hit_rate_,
                    static_cast<unsigned long long>(rh),
                    static_cast<unsigned long long>(rh + rm),
                    ecs1.hit_rate_pct(),
                    static_cast<unsigned long long>(r.mtp_accepted),
                    static_cast<unsigned long long>(r.mtp_drafts),
                    r.finish_reason.c_str());
        std::fflush(stdout);
    }

    PrefixCache prefix_cache_;
    Generator gen_;
    VkQwen4Model& model_;
    const Tokenizer& tok_;
    uint32_t max_seq_ = 32768;
    std::string default_effort_;
    std::mutex gen_mutex_;
    std::atomic<uint64_t> requests_{0};
    uint64_t prefix_cache_hits_ = 0;
    uint64_t prefix_cached_tokens_ = 0;
    uint64_t last_req_cache_hits_ = 0;
    uint64_t last_req_cache_misses_ = 0;
    double last_req_cache_hit_rate_ = 0.0;
    uint64_t mtp_drafts_ = 0;
    uint64_t mtp_accepted_ = 0;
    double last_prefill_tok_s_ = 0.0;
    double last_decode_tok_s_ = 0.0;
};

void print_usage(const char* argv0) {
    std::printf("Usage: %s [--model <shard1>] [--ple <shard2>] [--shards <p1> <p2>] [--port N]\n"
                "          [--max-seq M] [--cache-mib N] [--shader-dir <dir>] [--reasoning-effort none|low|high]\n"
                "          [--spec K] [--spec-min-p P] [--draft-vocab <path|full>] [--kv-cache int8|int4_c64|int4_kc64_vc32]\n"
                "          [--validation]\n",
                argv0);
}

KvCacheMode parse_kv_mode(const std::string& raw) {
    std::string s = raw;
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "int8" || s == "int8-g8" || s == "int8_g8") return KvCacheMode::Int8G8;
    if (s == "int4" || s == "int4_c64" || s == "int4-c64" || s == "c64") return KvCacheMode::Int4C64;
    if (s == "int4_kc64_vc32" || s == "int4-kc64-vc32" || s == "kc64_vc32") return KvCacheMode::Int4Kc64Vc32;
    throw std::runtime_error("Unknown --kv-cache mode: " + raw + " (expected int8|int4_c64|int4_kc64_vc32)");
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path =
            "models/Qwen4-35B-A3B-GSQ-RCO-GGUF/"
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
        std::string ple_path =
            "models/ngram-qwen4/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf";
        std::vector<std::string> shards;
        std::string shader_dir = QWEN4_DEFAULT_SHADER_DIR;
        uint32_t max_seq = 32768;
        uint64_t cache_mib = 0;
        int port = 8080;
        std::string effort = "none";
        int spec = 3;
        float spec_min_p = -1.0f;
        std::string draft_vocab_path;
        bool validation = false;
        KvCacheMode kv_mode = KvCacheMode::Int8G8;
        if (const char* env_kv = std::getenv("QWEN4_KV_CACHE")) {
            if (*env_kv) kv_mode = parse_kv_mode(env_kv);
        }

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (arg == "--ple" && i + 1 < argc) ple_path = argv[++i];
            else if (arg == "--shards") {
                shards.clear();
                while (i + 1 < argc && argv[i + 1][0] != '-') shards.emplace_back(argv[++i]);
            } else if (arg == "--shader-dir" && i + 1 < argc) shader_dir = argv[++i];
            else if (arg == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
            else if (arg == "--max-seq" && i + 1 < argc) max_seq = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (arg == "--cache-mib" && i + 1 < argc) cache_mib = std::stoull(argv[++i]);
            else if (arg == "--reasoning-effort" && i + 1 < argc) effort = argv[++i];
            else if (arg == "--spec" && i + 1 < argc) spec = std::stoi(argv[++i]);
            else if (arg == "--spec-min-p" && i + 1 < argc) spec_min_p = std::stof(argv[++i]);
            else if (arg == "--draft-vocab" && i + 1 < argc) draft_vocab_path = argv[++i];
            else if (arg == "--kv-cache" && i + 1 < argc) kv_mode = parse_kv_mode(argv[++i]);
            else if (arg == "--validation") validation = true;
            else if (arg == "-h" || arg == "--help") { print_usage(argv[0]); return 0; }
            else { std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str()); print_usage(argv[0]); return 2; }
        }
        if (shards.empty()) { shards.push_back(model_path); shards.push_back(ple_path); }
        const float resolved_spec_min_p = (spec_min_p >= 0.0f) ? spec_min_p : (spec >= 3 ? 0.5f : 0.0f);
        const bool enable_mtp = (spec > 0);

        GgufArchive arch = GgufArchive::open(shards);
        Tokenizer tok = Tokenizer::from_gguf(arch);

        VkContextConfig vcfg;
        vcfg.enable_validation = validation;
        vcfg.prefer_dedicated_compute = true;
        VkContext ctx(vcfg);
        VkQwen4Model model = VkQwen4Model::load(ctx, arch, shader_dir, max_seq, cache_mib, enable_mtp, kv_mode);
        const uint64_t released_mmap = model.release_redundant_shard_mappings(arch);
        if (released_mmap > 0) {
            std::printf("[server] released redundant shard mmap: %.2f GiB\n",
                        static_cast<double>(released_mmap) / (1024.0 * 1024.0 * 1024.0));
        }

        size_t draft_vocab_sz = 0;
        if (enable_mtp && model.mtp_available()) {
            std::vector<int32_t> vocab;
            if (draft_vocab_path == "full" || draft_vocab_path == "none") {
                // Keep full vocab
            } else if (!draft_vocab_path.empty()) {
                vocab = load_draft_vocab_bin(draft_vocab_path, false);
            } else {
                for (const char* cand : {
                         "..\\strata-rx7600\\terminal\\data\\draft_vocab_en.bin",
                         "data\\draft_vocab_en.bin"}) {
                    vocab = load_draft_vocab_bin(cand, true);
                    if (!vocab.empty()) {
                        draft_vocab_path = cand;
                        break;
                    }
                }
            }
            if (!vocab.empty()) {
                model.set_draft_vocab(vocab);
                draft_vocab_sz = vocab.size();
            }
        } else if (enable_mtp && !model.mtp_available()) {
            std::fprintf(stderr, "[server] MTP head not found in GGUF; running with --spec 0\n");
            spec = 0;
        }

        std::printf("[server] model loaded: %s\n", arch.get_str("general.name").value_or("Qwen4").c_str());
        std::printf("[server] device: %s\n", ctx.device_name().c_str());
        std::printf("[server] spec=%d spec_min_p=%.2f draft_vocab=%zu\n",
                    spec, resolved_spec_min_p, draft_vocab_sz);
        const auto snap = model.memory_budget();
        uint64_t dev = 0;
        for (const auto& h : snap.heaps) {
            if ((h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) dev += h.usage_bytes;
        }
        const auto ecs = model.expert_cache_stats();
        const char* pc_env = std::getenv("QWEN4_PREFIX_CACHE");
        const size_t pc_slots = (pc_env && *pc_env && pc_env[0] == '0') ? 0u : 8u;
        std::printf("[server] DEVICE_LOCAL: %.2f MiB | slots/layer=%u total_slots=%u | kv=%s offload=%d kv_vram_fixed=%.2f MiB kv_res=%.2f MiB kv_host=%.2f MiB (%u/%u pages)\n",
                    static_cast<double>(dev) / (1024.0 * 1024.0),
                    ecs.slots_per_layer, ecs.total_slots,
                    kv_cache_mode_name(model.kv_cache_mode()),
                    model.kv_offload_enabled() ? 1 : 0,
                    static_cast<double>(model.kv_vram_fixed_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(model.kv_reserve_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(model.kv_host_bytes()) / (1024.0 * 1024.0),
                    model.allocated_kv_pages(), model.max_kv_pages());
        std::printf("[server] prefix_cache: %zu slots (%.2f MiB/ckpt)\n",
                    pc_slots, static_cast<double>(model.host_checkpoint_bytes()) / (1024.0 * 1024.0));
        std::fflush(stdout);

        Qwen4Server server(model, tok, max_seq, effort, spec, resolved_spec_min_p, pc_slots);
        return server.run(static_cast<uint16_t>(port));
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal error: %s\n", ex.what());
        return 1;
    }
}
