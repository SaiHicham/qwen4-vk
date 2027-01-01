#pragma once

#include <cstdint>
#include <vector>

namespace qwen4 {

class VkQwen4Model;
struct VkForwardTimings;

// Greedy single-token decode fast path: runs GPU argmax_f32 inside the same
// command buffer and copies only 4 bytes (uint32_t token ID) back to host.
// When verify_logits_out != nullptr, also copies full logits for parity checks.
int32_t vk_forward_token_greedy(VkQwen4Model& model,
                                int32_t token_id,
                                VkForwardTimings* timings_out = nullptr,
                                bool trace = false,
                                std::vector<float>* verify_logits_out = nullptr);

} // namespace qwen4
