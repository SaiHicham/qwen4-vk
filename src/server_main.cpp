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

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#pragma comment(lib, "ws2_32.lib")

namespace {

using namespace qwen4;
using json = nlohmann::json;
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

int32_t sample_token(const std::vector<float>& logits, const SampleParams& sp, std::mt19937_64& rng) {
    if (sp.temperature <= 0.0f) return argmax_f32(logits);

    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i])) cand.emplace_back(logits[i] / sp.temperature, static_cast<int32_t>(i));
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

// ---------------------------------------------------------------------------
// chat template (mirrors tokenizer.chat_template for text-only turns)
// ---------------------------------------------------------------------------

struct ChatMsg {
    std::string role;
    std::string content;
};

// effort: "off" | "low" | "high" | "xhigh"
std::string render_chat(const std::vector<ChatMsg>& msgs, const std::string& effort, bool add_gen) {
    std::string out;
    out += "<|im_start|>system\nReasoning effort is set to " + effort + ".<|im_end|>\n";
    for (const auto& m : msgs) {
        if (m.role == "assistant") {
            out += "<|im_start|>assistant\n";
            if (effort == "off") out += " thinking</think>";
            else out += " thinking";
            out += m.content + "<|im_end|>\n";
        } else if (m.role == "tool") {
            out += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
        } else if (m.role == "system" || m.role == "developer") {
            out += "<|im_start|>system\n" + m.content + "<|im_end|>\n";
        } else {
            out += "<|im_start|>user\n" + m.content + "<|im_end|>\n";
        }
    }
    if (add_gen) {
        out += "<|im_start|>assistant\n";
        out += " thinking";
        if (effort == "off") out += "</think>";
    }
    return out;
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

// ---------------------------------------------------------------------------
// generation
// ---------------------------------------------------------------------------

struct GenPiece {
    bool reasoning = false;
    std::string text;
};

struct GenResult {
    std::string content;
    std::string reasoning;
    std::string finish_reason = "stop";
    int prompt_tokens = 0;
    int completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
};

class Generator {
public:
    Generator(VkQwen4Model& model, const Tokenizer& tok, uint32_t max_seq)
        : model_(model), tok_(tok), max_seq_(max_seq) {
        eos_im_end_ = require_token("<|im_end|>");
        eos_endoftext_ = require_token("<|endoftext|>");
        think_start_ = require_token(" thinking");
        think_end_ = require_token("</think>");
    }

    int32_t think_end_id() const { return think_end_; }
    int32_t think_start_id() const { return think_start_; }

    // on_piece (optional) is called for every emitted text piece.
    GenResult generate(const std::vector<int32_t>& prompt, int max_tokens, const SampleParams& sp,
                       const std::vector<std::string>& stops, bool reasoning_on,
                       int reasoning_budget, const std::function<void(const GenPiece&)>& on_piece);

private:
    int32_t require_token(const std::string& text) const {
        const auto ids = tok_.encode(text, true);
        if (ids.size() != 1) throw std::runtime_error("token not found: " + text);
        return ids[0];
    }

    VkQwen4Model& model_;
    const Tokenizer& tok_;
    uint32_t max_seq_;
    int32_t eos_im_end_ = -1;
    int32_t eos_endoftext_ = -1;
    int32_t think_start_ = -1;
    int32_t think_end_ = -1;
};

GenResult Generator::generate(const std::vector<int32_t>& prompt, int max_tokens, const SampleParams& sp,
                              const std::vector<std::string>& stops, bool reasoning_on,
                              int reasoning_budget,
                              const std::function<void(const GenPiece&)>& on_piece) {
    GenResult res;
    res.prompt_tokens = static_cast<int>(prompt.size());
    if (prompt.empty()) throw std::runtime_error("empty prompt");
    if (prompt.size() >= max_seq_) throw std::runtime_error("prompt exceeds max sequence length");
    max_tokens = std::min<int>(max_tokens, static_cast<int>(max_seq_ - prompt.size()));
    if (max_tokens <= 0) throw std::runtime_error("no room left for generation");

    model_.reset_state();

    std::vector<float> logits;
    VkPrefillTimings pf{};
    model_.forward_prefill(prompt, true, &logits, &pf);
    res.prefill_ms = pf.total_ms;

    std::mt19937_64 rng(sp.seed ? sp.seed : 1234);
    int32_t next = sample_token(logits, sp, rng);

    bool in_think = reasoning_on;
    int think_tokens = 0;
    std::string byte_pending;  // incomplete UTF-8
    std::string content_all;
    std::string reasoning_all;

    auto emit = [&](bool reasoning, const std::string& delta) {
        if (delta.empty()) return;
        if (reasoning) reasoning_all += delta; else content_all += delta;
        if (on_piece) on_piece(GenPiece{reasoning, delta});
    };

    // stop-sequence safe streaming: hold back a tail that could be a stop prefix
    size_t max_stop = 0;
    for (const auto& s : stops) max_stop = std::max(max_stop, s.size());
    std::string content_pending;
    bool stop_hit = false;

    for (int i = 0; i < max_tokens; ++i) {
        if (next < 0) { res.finish_reason = "error"; break; }
        if (next == eos_im_end_ || next == eos_endoftext_) { res.finish_reason = "stop"; break; }

        // reasoning budget: force-close thinking instead of starving the answer
        if (in_think && think_tokens >= reasoning_budget) next = think_end_;

        std::string piece = tok_.decode_token(next);
        if (in_think) {
            if (next == think_end_) {
                in_think = false;
            } else {
                // strip an accidental start marker
                if (next == think_start_) piece.clear();
                byte_pending += piece;
                const size_t ok = utf8_valid_prefix(byte_pending);
                emit(true, byte_pending.substr(0, ok));
                byte_pending.erase(0, ok);
                ++think_tokens;
            }
        } else {
            if (next == think_end_ || next == think_start_) piece.clear();
            byte_pending += piece;
            const size_t ok = utf8_valid_prefix(byte_pending);
            const std::string delta = byte_pending.substr(0, ok);
            byte_pending.erase(0, ok);
            content_pending += delta;

            // stop-sequence check over the pending tail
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

        if (stop_hit) break;
        ++res.completion_tokens;
        if (i + 1 >= max_tokens) { res.finish_reason = "length"; break; }

        VkForwardTimings ft{};
        model_.forward_token(next, true, &logits, &ft);
        res.decode_ms += ft.total_ms;
        next = sample_token(logits, sp, rng);
    }
    if (!content_pending.empty()) emit(false, content_pending);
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
    Qwen4Server(VkQwen4Model& model, const Tokenizer& tok, uint32_t max_seq, std::string default_effort)
        : gen_(model, tok, max_seq), model_(model), tok_(tok), default_effort_(std::move(default_effort)) {}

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
        j["requests"] = requests_.load();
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
        const int max_tokens = req.value("max_tokens", req.value("max_completion_tokens", 512));
        SampleParams sp;
        sp.temperature = req.value("temperature", 0.0f);
        sp.top_k = req.value("top_k", 0);
        sp.top_p = req.value("top_p", 1.0f);
        sp.seed = req.value("seed", static_cast<uint64_t>(0));
        std::vector<std::string> stops;
        if (req.contains("stop")) {
            if (req["stop"].is_string()) stops.push_back(req["stop"].get<std::string>());
            else if (req["stop"].is_array()) {
                for (const auto& x : req["stop"]) if (x.is_string()) stops.push_back(x.get<std::string>());
            }
        }
        std::vector<ChatMsg> msgs;
        if (req.contains("messages")) {
            for (const auto& m : req["messages"]) {
                ChatMsg cm;
                cm.role = m.value("role", "user");
                if (m.contains("content")) {
                    if (m["content"].is_string()) cm.content = m["content"].get<std::string>();
                    else if (m["content"].is_array()) {
                        for (const auto& part : m["content"]) {
                            if (part.value("type", "") == "text") cm.content += part.value("text", "");
                        }
                    }
                }
                msgs.push_back(std::move(cm));
            }
        }
        const std::string text = render_chat(msgs, effort, true);
        std::vector<int32_t> prompt = tok_.encode(text, true);

        std::lock_guard<std::mutex> lock(gen_mutex_);
        ++requests_;

        const std::string id = "chatcmpl-" + std::to_string(requests_.load());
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
                if (p.reasoning) delta["reasoning_content"] = p.text; else delta["content"] = p.text;
                ch["choices"] = json::array({json{{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}});
                send_all(s, "data: " + ch.dump() + "\n\n");
            };
            const GenResult r = gen_.generate(prompt, max_tokens, sp, stops, reasoning_on, reasoning_budget, on_piece);
            json fin;
            fin["id"] = id; fin["object"] = "chat.completion.chunk"; fin["created"] = created;
            fin["model"] = kModelId;
            fin["choices"] = json::array({json{{"index", 0}, {"delta", json::object()}, {"finish_reason", r.finish_reason}}});
            send_all(s, "data: " + fin.dump() + "\n\n");
            send_all(s, "data: [DONE]\n\n");
            update_rates(r);
        } else {
            const GenResult r = gen_.generate(prompt, max_tokens, sp, stops, reasoning_on, reasoning_budget, nullptr);
            json resp;
            resp["id"] = id; resp["object"] = "chat.completion"; resp["created"] = created;
            resp["model"] = kModelId;
            json msg;
            msg["role"] = "assistant";
            msg["content"] = r.content;
            if (!r.reasoning.empty() || reasoning_on) msg["reasoning_content"] = r.reasoning;
            resp["choices"] = json::array({json{{"index", 0}, {"message", msg}, {"finish_reason", r.finish_reason}}});
            resp["usage"] = json{{"prompt_tokens", r.prompt_tokens},
                                {"completion_tokens", r.completion_tokens},
                                {"total_tokens", r.prompt_tokens + r.completion_tokens}};
            send_response(s, 200, "application/json", resp.dump());
            update_rates(r);
        }
    }

    void update_rates(const GenResult& r) {
        if (r.prefill_ms > 0 && r.prompt_tokens > 0) {
            last_prefill_tok_s_ = 1000.0 * static_cast<double>(r.prompt_tokens) / r.prefill_ms;
        }
        if (r.decode_ms > 0 && r.completion_tokens > 0) {
            last_decode_tok_s_ = 1000.0 * static_cast<double>(r.completion_tokens) / r.decode_ms;
        }
    }

    Generator gen_;
    VkQwen4Model& model_;
    const Tokenizer& tok_;
    std::string default_effort_;
    std::mutex gen_mutex_;
    std::atomic<uint64_t> requests_{0};
    uint64_t mtp_drafts_ = 0;
    uint64_t mtp_accepted_ = 0;
    double last_prefill_tok_s_ = 0.0;
    double last_decode_tok_s_ = 0.0;
};

void print_usage(const char* argv0) {
    std::printf("Usage: %s [--model <shard1>] [--ple <shard2>] [--shards <p1> <p2>] [--port N]\n"
                "          [--max-seq M] [--cache-mib N] [--shader-dir <dir>] [--reasoning-effort none|low|high]\n"
                "          [--spec K] [--draft-vocab <path>] [--validation]\n",
                argv0);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path =
            "C:\\Users\\Khalid\\Documents\\Projects\\MOELocally\\models\\Qwen4-35B-A3B-GSQ-RCO-GGUF\\"
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
        std::string ple_path =
            "C:\\Users\\Khalid\\Documents\\Projects\\MOELocally\\models\\ngram-qwen4\\ngram\\Qwen4-35B-A3B-ngram-Q8_0.gguf";
        std::vector<std::string> shards;
        std::string shader_dir = QWEN4_DEFAULT_SHADER_DIR;
        uint32_t max_seq = 32768;
        uint64_t cache_mib = 0;
        int port = 8080;
        std::string effort = "none";
        int spec = 0;
        std::string draft_vocab;
        bool validation = false;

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
            else if (arg == "--draft-vocab" && i + 1 < argc) draft_vocab = argv[++i];
            else if (arg == "--validation") validation = true;
            else if (arg == "-h" || arg == "--help") { print_usage(argv[0]); return 0; }
            else { std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str()); print_usage(argv[0]); return 2; }
        }
        if (shards.empty()) { shards.push_back(model_path); shards.push_back(ple_path); }
        if (spec != 0) std::fprintf(stderr, "[server] --spec is not wired into the server yet; running without speculation\n");

        GgufArchive arch = GgufArchive::open(shards);
        Tokenizer tok = Tokenizer::from_gguf(arch);

        VkContextConfig vcfg;
        vcfg.enable_validation = validation;
        vcfg.prefer_dedicated_compute = true;
        VkContext ctx(vcfg);
        VkQwen4Model model = VkQwen4Model::load(ctx, arch, shader_dir, max_seq, cache_mib);

        std::printf("[server] model loaded: %s\n", arch.get_str("general.name").value_or("Qwen4").c_str());
        std::printf("[server] device: %s\n", ctx.device_name().c_str());
        const auto snap = model.memory_budget();
        uint64_t dev = 0;
        for (const auto& h : snap.heaps) {
            if ((h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) dev += h.usage_bytes;
        }
        std::printf("[server] DEVICE_LOCAL: %.2f MiB\n", static_cast<double>(dev) / (1024.0 * 1024.0));
        std::fflush(stdout);

        Qwen4Server server(model, tok, max_seq, effort);
        return server.run(static_cast<uint16_t>(port));
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal error: %s\n", ex.what());
        return 1;
    }
}
