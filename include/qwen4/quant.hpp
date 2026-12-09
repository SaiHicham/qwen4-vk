#pragma once

#include "qwen4/gguf.hpp"
#include <cstdint>

namespace qwen4 {

const char* ggml_type_name(GgmlType type);
uint32_t ggml_block_size(GgmlType type);
uint32_t ggml_type_bytes(GgmlType type);
uint64_t ggml_row_bytes(GgmlType type, uint64_t ne0);
uint64_t ggml_tensor_bytes(GgmlType type, const uint64_t ne[4], uint32_t n_dims);
bool ggml_type_supported(GgmlType type);

float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);
float bf16_to_fp32(uint16_t b);

// Dequantizes `n` contiguous elements (must be a multiple of block_size) from `src` into `dst`.
void dequantize_row(GgmlType type, const uint8_t* src, float* dst, int64_t n);

// Computes dot(dequant(row_ptr[0..n)), x[0..n)) using a stack block buffer and double accumulation.
float dot_quant_row(GgmlType type, const uint8_t* row_ptr, const float* x, int64_t n);

// Toggle llama.cpp CPU vec_dot activation quantization (Q8_K / Q8_0 / BF16) in matvec paths.
void set_ggml_act_quant(bool enabled);
bool ggml_act_quant_enabled();

// y[r] = dot(W[row_start + r, :], x[:]) for r in [0, row_count).
void matvec(const TensorView& w, int64_t row_start, int64_t row_count, const float* x, float* y);

// y[r] = dot(W[expert_id, r, :], x[:]) for 3D expert weights [ne0, ne1, n_experts].
void matvec_expert(const TensorView& w3d, int64_t expert_id, const float* x, float* y);

} // namespace qwen4
