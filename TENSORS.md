# Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS + Q8_0 PLE Tensor & Quantization Audit

Generated directly by `qwen4_inspect.exe` via zero-copy `CreateFileMapping` / `MapViewOfFile` GGUF v3 parsing.

## 1. Mapped GGUF Shards

| Shard | Path | File Size | Version | Tensors | KV Count | Alignment | Data Start | `split.no` / `split.count` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | `C:\Users\Khalid\Documents\Projects\MOELocally\models\Qwen4-35B-A3B-GSQ-RCO-GGUF\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15537914144 B (14.471 GiB) | 3 | 911 | 68 | 32 | 11006752 | 0 / 2 (total 912) |
| 1 | `C:\Users\Khalid\Documents\Projects\MOELocally\models\ngram-qwen4\ngram\Qwen4-35B-A3B-ngram-Q8_0.gguf` | 21760487616 B (20.266 GiB) | 3 | 1 | 3 | 32 | 192 | 1 / 2 (total 912) |

- **Total Mapped File Footprint:** `37298401760` B (`34.737 GiB`)
- **Total Tensor Payload:** `37287394816` B (`34.727 GiB`)
- **Total Tensors Loaded:** `912`

## 2. Every Unique `ggml_type` Used

Note: `GSQ-RCO-IQ3_XXS` is mixed-precision across layers and tensor roles (13 unique `ggml_type` formats in shard 0, plus `Q8_0` for `per_layer_token_embd.weight` in shard 1).

| Type ID | `ggml_type` | Block Elems | Block Bytes | Shard 0 Tensors | Shard 0 Bytes | Shard 1 Tensors | Shard 1 Bytes | Combined Bytes | Combined Share |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `F32` | 1 | 4 | 335 | 93199872 (88.88 MiB) | 0 | 0 (0.00 MiB) | 93199872 (0.087 GiB) | 0.25% |
| 8 | `Q8_0` | 32 | 34 | 280 | 492994560 (470.16 MiB) | 1 | 21760487424 (20752.42 MiB) | 22253481984 (20.725 GiB) | 59.68% |
| 12 | `Q4_K` | 256 | 144 | 31 | 609325056 (581.10 MiB) | 0 | 0 (0.00 MiB) | 609325056 (0.567 GiB) | 1.63% |
| 13 | `Q5_K` | 256 | 176 | 37 | 392167424 (374.00 MiB) | 0 | 0 (0.00 MiB) | 392167424 (0.365 GiB) | 1.05% |
| 14 | `Q6_K` | 256 | 210 | 10 | 479109120 (456.91 MiB) | 0 | 0 (0.00 MiB) | 479109120 (0.446 GiB) | 1.28% |
| 16 | `IQ2_XXS` | 256 | 66 | 11 | 761266176 (726.00 MiB) | 0 | 0 (0.00 MiB) | 761266176 (0.709 GiB) | 2.04% |
| 17 | `IQ2_XS` | 256 | 74 | 9 | 698351616 (666.00 MiB) | 0 | 0 (0.00 MiB) | 698351616 (0.650 GiB) | 1.87% |
| 18 | `IQ3_XXS` | 256 | 98 | 10 | 1027604480 (980.00 MiB) | 0 | 0 (0.00 MiB) | 1027604480 (0.957 GiB) | 2.76% |
| 21 | `IQ3_S` | 256 | 110 | 66 | 7612661760 (7260.00 MiB) | 0 | 0 (0.00 MiB) | 7612661760 (7.090 GiB) | 20.42% |
| 22 | `IQ2_S` | 256 | 82 | 22 | 1891631104 (1804.00 MiB) | 0 | 0 (0.00 MiB) | 1891631104 (1.762 GiB) | 5.07% |
| 23 | `IQ4_XS` | 256 | 136 | 20 | 204996608 (195.50 MiB) | 0 | 0 (0.00 MiB) | 204996608 (0.191 GiB) | 0.55% |
| 29 | `IQ1_M` | 256 | 56 | 2 | 117440512 (112.00 MiB) | 0 | 0 (0.00 MiB) | 117440512 (0.109 GiB) | 0.31% |
| 30 | `BF16` | 1 | 2 | 78 | 1146159104 (1093.06 MiB) | 0 | 0 (0.00 MiB) | 1146159104 (1.067 GiB) | 3.07% |

## 3. Model Architecture Metadata (`qwen4exp.*`)

| Key | Value |
| --- | --- |
| `general.architecture` | `qwen4exp` |
| `general.basename` | `Qwen4-35B-A3B` |
| `general.file_type` | `23` |
| `general.license` | `apache-2.0` |
| `general.name` | `Qwen4 35B A3B GSQ-RCO` |
| `general.quantization_version` | `2` |
| `general.sampling.temp` | `1` |
| `general.sampling.top_k` | `20` |
| `general.sampling.top_p` | `0.95` |
| `general.size_label` | `256x23B` |
| `general.tags` | `[array len=1]` |
| `general.type` | `model` |
| `quantize.imatrix.chunks_count` | `1000` |
| `quantize.imatrix.dataset` | `calib_qwen4-35b-a3b.tokids` |
| `quantize.imatrix.entries_count` | `632` |
| `quantize.imatrix.file` | `imatrix.gguf` |
| `qwen4exp.attention.compress_ratios` | `[array len=41]` |
| `qwen4exp.attention.head_count` | `16` |
| `qwen4exp.attention.head_count_kv` | `2` |
| `qwen4exp.attention.indexer.head_count` | `4` |
| `qwen4exp.attention.indexer.key_length` | `128` |
| `qwen4exp.attention.indexer.top_k` | `2048` |
| `qwen4exp.attention.key_length` | `256` |
| `qwen4exp.attention.layer_norm_rms_epsilon` | `1e-06` |
| `qwen4exp.attention.recurrent_layers` | `[array len=41]` |
| `qwen4exp.attention.value_length` | `256` |
| `qwen4exp.block_count` | `41` |
| `qwen4exp.context_length` | `1048576` |
| `qwen4exp.embedding_length` | `2048` |
| `qwen4exp.embedding_length_per_layer_input` | `128` |
| `qwen4exp.expert_count` | `256` |
| `qwen4exp.expert_feed_forward_length` | `512` |
| `qwen4exp.expert_shared_feed_forward_length` | `512` |
| `qwen4exp.expert_used_count` | `8` |
| `qwen4exp.full_attention_interval` | `4` |
| `qwen4exp.hyper_connection.count` | `4` |
| `qwen4exp.hyper_connection.low_rank` | `256` |
| `qwen4exp.nextn_predict_layers` | `1` |
| `qwen4exp.ple.conv_kernel` | `4` |
| `qwen4exp.ple.eos_token_id` | `248044` |
| `qwen4exp.ple.head_offsets` | `[array len=16]` |
| `qwen4exp.ple.head_vocab_sizes` | `[array len=16]` |
| `qwen4exp.ple.heads_per_ngram` | `8` |
| `qwen4exp.ple.image_token_id` | `248056` |
| `qwen4exp.ple.layer_multipliers` | `[array len=3]` |
| `qwen4exp.ple.layers` | `[array len=1]` |
| `qwen4exp.ple.ngram_size` | `3` |
| `qwen4exp.rope.dimension_count` | `64` |
| `qwen4exp.rope.dimension_sections` | `[array len=4]` |
| `qwen4exp.rope.freq_base` | `1e+07` |
| `qwen4exp.ssm.conv_kernel` | `4` |
| `qwen4exp.ssm.group_count` | `16` |
| `qwen4exp.ssm.inner_size` | `4096` |
| `qwen4exp.ssm.state_size` | `128` |
| `qwen4exp.ssm.time_step_rank` | `32` |
| `split.count` | `2` |
| `split.no` | `0` |
| `split.tensors.count` | `912` |
| `tokenizer.ggml.eos_token_id` | `248046` |
| `tokenizer.ggml.model` | `gpt2` |
| `tokenizer.ggml.padding_token_id` | `248044` |
| `tokenizer.ggml.pre` | `qwen4` |

## 4. Tensor Naming Conventions & Shapes

| Component Group | Tensor Name Pattern | Count | GGML Shape (`ne[0..n]`) | Quant Types Used | Total Bytes |
| --- | --- | ---: | --- | --- | ---: |
| Layer-1 PLE Mixer (blk.1) | `blk.1.ple_conv1d.weight` | 1 | `[4, 8192]` | `BF16` | 65536 (0.06 MiB) |
| Layer-1 PLE Mixer (blk.1) | `blk.1.ple_key.weight` | 1 | `[2048, 8192]` | `BF16` | 33554432 (32.00 MiB) |
| Layer-1 PLE Mixer (blk.1) | `blk.1.ple_norm_conv.weight` | 1 | `[8192]` | `F32` | 32768 (0.03 MiB) |
| Layer-1 PLE Mixer (blk.1) | `blk.1.ple_norm_key.weight` | 1 | `[8192]` | `F32` | 32768 (0.03 MiB) |
| Layer-1 PLE Mixer (blk.1) | `blk.1.ple_norm_query.weight` | 1 | `[8192]` | `F32` | 32768 (0.03 MiB) |
| Layer-1 PLE Mixer (blk.1) | `blk.1.ple_value.weight` | 1 | `[2048, 2048]` | `BF16` | 8388608 (8.00 MiB) |
| MTP Head (blk.40) | `blk.40.attn_k.weight` | 1 | `[2048, 512]` | `Q4_K` | 589824 (0.56 MiB) |
| MTP Head (blk.40) | `blk.40.attn_k_norm.weight` | 1 | `[256]` | `F32` | 1024 (0.00 MiB) |
| MTP Head (blk.40) | `blk.40.attn_output.weight` | 1 | `[4096, 2048]` | `Q4_K` | 4718592 (4.50 MiB) |
| MTP Head (blk.40) | `blk.40.attn_q.weight` | 1 | `[2048, 8192]` | `Q4_K` | 9437184 (9.00 MiB) |
| MTP Head (blk.40) | `blk.40.attn_q_norm.weight` | 1 | `[256]` | `F32` | 1024 (0.00 MiB) |
| MTP Head (blk.40) | `blk.40.attn_v.weight` | 1 | `[2048, 512]` | `Q4_K` | 589824 (0.56 MiB) |
| MTP Head (blk.40) | `blk.40.ffn_down_exps.weight` | 1 | `[512, 2048, 256]` | `Q4_K` | 150994944 (144.00 MiB) |
| MTP Head (blk.40) | `blk.40.ffn_down_shexp.weight` | 1 | `[512, 2048]` | `Q4_K` | 589824 (0.56 MiB) |
| MTP Head (blk.40) | `blk.40.ffn_gate_exps.weight` | 1 | `[2048, 512, 256]` | `Q4_K` | 150994944 (144.00 MiB) |
| MTP Head (blk.40) | `blk.40.ffn_gate_inp.weight` | 1 | `[2048, 256]` | `F32` | 2097152 (2.00 MiB) |
| MTP Head (blk.40) | `blk.40.ffn_gate_inp_shexp.weight` | 1 | `[2048]` | `F32` | 8192 (0.01 MiB) |
| MTP Head (blk.40) | `blk.40.ffn_gate_shexp.weight` | 1 | `[2048, 512]` | `Q4_K` | 589824 (0.56 MiB) |
| MTP Head (blk.40) | `blk.40.ffn_up_exps.weight` | 1 | `[2048, 512, 256]` | `Q4_K` | 150994944 (144.00 MiB) |
| MTP Head (blk.40) | `blk.40.ffn_up_shexp.weight` | 1 | `[2048, 512]` | `Q4_K` | 589824 (0.56 MiB) |
| MTP Head (blk.40) | `blk.40.hc_attn_down_inject.weight` | 1 | `[8192, 260]` | `Q4_K` | 1198080 (1.14 MiB) |
| MTP Head (blk.40) | `blk.40.hc_attn_norm.weight` | 1 | `[8192]` | `F32` | 32768 (0.03 MiB) |
| MTP Head (blk.40) | `blk.40.hc_attn_up.weight` | 1 | `[256, 8192]` | `Q4_K` | 1179648 (1.12 MiB) |
| MTP Head (blk.40) | `blk.40.hc_ffn_down_inject.weight` | 1 | `[8192, 260]` | `Q4_K` | 1198080 (1.14 MiB) |
| MTP Head (blk.40) | `blk.40.hc_ffn_norm.weight` | 1 | `[8192]` | `F32` | 32768 (0.03 MiB) |
| MTP Head (blk.40) | `blk.40.hc_ffn_up.weight` | 1 | `[256, 8192]` | `Q4_K` | 1179648 (1.12 MiB) |
| MTP Head (blk.40) | `blk.40.indexer.k_norm.weight` | 1 | `[128]` | `F32` | 512 (0.00 MiB) |
| MTP Head (blk.40) | `blk.40.indexer.k_proj.weight` | 1 | `[2048, 128]` | `BF16` | 524288 (0.50 MiB) |
| MTP Head (blk.40) | `blk.40.indexer.q_norm.weight` | 1 | `[128]` | `F32` | 512 (0.00 MiB) |
| MTP Head (blk.40) | `blk.40.indexer.q_proj.weight` | 1 | `[2048, 512]` | `BF16` | 2097152 (2.00 MiB) |
| MTP Head (blk.40) | `blk.40.nextn.eh_proj.weight` | 1 | `[4096, 2048]` | `Q4_K` | 4718592 (4.50 MiB) |
| MTP Head (blk.40) | `blk.40.nextn.enorm.weight` | 1 | `[2048]` | `F32` | 8192 (0.01 MiB) |
| MTP Head (blk.40) | `blk.40.nextn.hc_head_down.weight` | 1 | `[8192, 256]` | `Q4_K` | 1179648 (1.12 MiB) |
| MTP Head (blk.40) | `blk.40.nextn.hc_head_norm.weight` | 1 | `[8192]` | `F32` | 32768 (0.03 MiB) |
| MTP Head (blk.40) | `blk.40.nextn.hc_head_up.weight` | 1 | `[256, 8192]` | `Q4_K` | 1179648 (1.12 MiB) |
| MTP Head (blk.40) | `blk.40.nextn.hnorm.weight` | 1 | `[8192]` | `F32` | 32768 (0.03 MiB) |
| QSA + Sparse Indexer (10x layers) | `blk.{L}.attn_k.weight` | 10 | `[2048, 512]` | `BF16` | 20971520 (20.00 MiB) |
| QSA + Sparse Indexer (10x layers) | `blk.{L}.attn_k_norm.weight` | 10 | `[256]` | `F32` | 10240 (0.01 MiB) |
| QSA + Sparse Indexer (10x layers) | `blk.{L}.attn_output.weight` | 10 | `[4096, 2048]` | `Q4_K, Q5_K, Q6_K` | 55705600 (53.12 MiB) |
| QSA + Sparse Indexer (10x layers) | `blk.{L}.attn_q.weight` | 10 | `[2048, 8192]` | `IQ4_XS, Q4_K, Q5_K` | 97517568 (93.00 MiB) |
| QSA + Sparse Indexer (10x layers) | `blk.{L}.attn_q_norm.weight` | 10 | `[256]` | `F32` | 10240 (0.01 MiB) |
| Gated DeltaNet (30x layers) | `blk.{L}.attn_qkv_gate.weight` | 30 | `[2048, 12288]` | `IQ4_XS, Q4_K, Q5_K` | 460849152 (439.50 MiB) |
| QSA + Sparse Indexer (10x layers) | `blk.{L}.attn_v.weight` | 10 | `[2048, 512]` | `BF16` | 20971520 (20.00 MiB) |
| Routed MoE Experts (40x256) | `blk.{L}.ffn_down_exps.weight` | 40 | `[512, 2048, 256]` | `IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS` | 4362076160 (4160.00 MiB) |
| MoE Router & Shared Expert (40x) | `blk.{L}.ffn_down_shexp.weight` | 40 | `[512, 2048]` | `Q8_0` | 44564480 (42.50 MiB) |
| Routed MoE Experts (40x256) | `blk.{L}.ffn_gate_exps.weight` | 40 | `[2048, 512, 256]` | `IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS` | 3873439744 (3694.00 MiB) |
| MoE Router & Shared Expert (40x) | `blk.{L}.ffn_gate_inp.weight` | 40 | `[2048, 256]` | `F32` | 83886080 (80.00 MiB) |
| MoE Router & Shared Expert (40x) | `blk.{L}.ffn_gate_inp_shexp.weight` | 40 | `[2048]` | `F32` | 327680 (0.31 MiB) |
| MoE Router & Shared Expert (40x) | `blk.{L}.ffn_gate_shexp.weight` | 40 | `[2048, 512]` | `Q8_0` | 44564480 (42.50 MiB) |
| Routed MoE Experts (40x256) | `blk.{L}.ffn_up_exps.weight` | 40 | `[2048, 512, 256]` | `IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS` | 3873439744 (3694.00 MiB) |
| MoE Router & Shared Expert (40x) | `blk.{L}.ffn_up_shexp.weight` | 40 | `[2048, 512]` | `Q8_0` | 44564480 (42.50 MiB) |
| 4-Stream Hyper-Connections | `blk.{L}.hc_attn_down_inject.weight` | 40 | `[8192, 260]` | `Q8_0` | 90521600 (86.33 MiB) |
| 4-Stream Hyper-Connections | `blk.{L}.hc_attn_norm.weight` | 40 | `[8192]` | `F32` | 1310720 (1.25 MiB) |
| 4-Stream Hyper-Connections | `blk.{L}.hc_attn_up.weight` | 40 | `[256, 8192]` | `Q8_0` | 89128960 (85.00 MiB) |
| 4-Stream Hyper-Connections | `blk.{L}.hc_ffn_down_inject.weight` | 40 | `[8192, 260]` | `Q8_0` | 90521600 (86.33 MiB) |
| 4-Stream Hyper-Connections | `blk.{L}.hc_ffn_norm.weight` | 40 | `[8192]` | `F32` | 1310720 (1.25 MiB) |
| 4-Stream Hyper-Connections | `blk.{L}.hc_ffn_up.weight` | 40 | `[256, 8192]` | `Q8_0` | 89128960 (85.00 MiB) |
| QSA + Sparse Indexer (10x layers) | `blk.{L}.indexer.k_norm.weight` | 10 | `[128]` | `F32` | 5120 (0.00 MiB) |
| QSA + Sparse Indexer (10x layers) | `blk.{L}.indexer.k_proj.weight` | 10 | `[2048, 128]` | `BF16` | 5242880 (5.00 MiB) |
| QSA + Sparse Indexer (10x layers) | `blk.{L}.indexer.q_norm.weight` | 10 | `[128]` | `F32` | 5120 (0.00 MiB) |
| QSA + Sparse Indexer (10x layers) | `blk.{L}.indexer.q_proj.weight` | 10 | `[2048, 512]` | `BF16` | 20971520 (20.00 MiB) |
| Gated DeltaNet (30x layers) | `blk.{L}.ssm_a` | 30 | `[32]` | `F32` | 3840 (0.00 MiB) |
| Gated DeltaNet (30x layers) | `blk.{L}.ssm_beta_alpha.weight` | 30 | `[2048, 64]` | `BF16` | 7864320 (7.50 MiB) |
| Gated DeltaNet (30x layers) | `blk.{L}.ssm_conv1d.weight` | 30 | `[4, 8192]` | `F32` | 3932160 (3.75 MiB) |
| Gated DeltaNet (30x layers) | `blk.{L}.ssm_dt.bias` | 30 | `[32]` | `F32` | 3840 (0.00 MiB) |
| Gated DeltaNet (30x layers) | `blk.{L}.ssm_norm.weight` | 30 | `[128]` | `F32` | 15360 (0.01 MiB) |
| Gated DeltaNet (30x layers) | `blk.{L}.ssm_out.weight` | 30 | `[4096, 2048]` | `IQ4_XS, Q4_K, Q5_K, Q6_K` | 172425216 (164.44 MiB) |
| Output LM Head | `output.weight` | 1 | `[2048, 248320]` | `Q6_K` | 417177600 (397.85 MiB) |
| Output LM Head | `output_hc_down.weight` | 1 | `[8192, 256]` | `BF16` | 4194304 (4.00 MiB) |
| Output LM Head | `output_hc_norm.weight` | 1 | `[8192]` | `F32` | 32768 (0.03 MiB) |
| Output LM Head | `output_hc_up.weight` | 1 | `[256, 8192]` | `BF16` | 4194304 (4.00 MiB) |
| Embeddings & PLE Table | `per_layer_token_embd.weight` | 1 | `[128, 160003584]` | `Q8_0` | 21760487424 (20752.42 MiB) |
| Embeddings & PLE Table | `token_embd.weight` | 1 | `[2048, 248320]` | `BF16` | 1017118720 (970.00 MiB) |

## 5. Per-Layer Mixed-Precision Quantization Map (`blk.0` .. `blk.40`)

| Layer | Mixer | `attn_qkv_gate` / `attn_q` | `ssm_out` / `attn_output` | `ffn_gate_exps` | `ffn_up_exps` | `ffn_down_exps` | Layer Total |
| ---: | --- | --- | --- | --- | --- | --- | ---: |
| 0 | GDN | `Q4_K` | `Q6_K` | `IQ2_XXS` | `IQ2_XXS` | `IQ3_S` | 276.26 MiB |
| 1 | GDN + PLE | `IQ4_XS` | `Q5_K` | `IQ1_M` | `IQ1_M` | `IQ2_XXS` | 250.61 MiB |
| 2 | GDN | `Q4_K` | `Q4_K` | `IQ2_XXS` | `IQ2_XXS` | `IQ2_XS` | 238.20 MiB |
| 3 | QSA | `IQ4_XS` | `Q5_K` | `IQ2_S` | `IQ2_S` | `IQ2_S` | 280.33 MiB |
| 4 | GDN | `IQ4_XS` | `Q5_K` | `IQ2_XXS` | `IQ2_XXS` | `IQ3_S` | 274.45 MiB |
| 5 | GDN | `Q4_K` | `Q5_K` | `IQ2_XS` | `IQ2_XS` | `IQ3_S` | 291.20 MiB |
| 6 | GDN | `Q4_K` | `Q6_K` | `IQ2_S` | `IQ2_S` | `IQ3_S` | 308.26 MiB |
| 7 | QSA | `IQ4_XS` | `Q4_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 363.33 MiB |
| 8 | GDN | `Q5_K` | `IQ4_XS` | `IQ2_S` | `IQ2_S` | `IQ3_XXS` | 296.95 MiB |
| 9 | GDN | `IQ4_XS` | `Q6_K` | `IQ2_XXS` | `IQ2_XXS` | `IQ3_S` | 275.51 MiB |
| 10 | GDN | `Q5_K` | `Q5_K` | `IQ2_S` | `IQ2_S` | `IQ3_XXS` | 298.20 MiB |
| 11 | QSA | `Q4_K` | `Q5_K` | `IQ2_S` | `IQ2_S` | `IQ3_S` | 308.83 MiB |
| 12 | GDN | `Q5_K` | `Q6_K` | `IQ2_XS` | `IQ2_XS` | `IQ2_S` | 267.26 MiB |
| 13 | GDN | `Q5_K` | `Q5_K` | `IQ3_XXS` | `IQ3_XXS` | `IQ3_S` | 342.20 MiB |
| 14 | GDN | `Q5_K` | `Q5_K` | `IQ2_XXS` | `IQ2_XXS` | `IQ3_S` | 278.20 MiB |
| 15 | QSA | `Q5_K` | `Q6_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 367.89 MiB |
| 16 | GDN | `Q5_K` | `Q5_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 366.20 MiB |
| 17 | GDN | `Q5_K` | `Q5_K` | `IQ2_S` | `IQ2_S` | `IQ3_S` | 310.20 MiB |
| 18 | GDN | `Q5_K` | `Q5_K` | `IQ2_S` | `IQ2_S` | `IQ3_S` | 310.20 MiB |
| 19 | QSA | `Q5_K` | `Q6_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 367.89 MiB |
| 20 | GDN | `Q5_K` | `Q5_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 366.20 MiB |
| 21 | GDN | `Q5_K` | `Q5_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 366.20 MiB |
| 22 | GDN | `Q5_K` | `Q5_K` | `IQ2_XS` | `IQ2_XS` | `IQ3_S` | 294.20 MiB |
| 23 | QSA | `Q5_K` | `Q5_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 366.83 MiB |
| 24 | GDN | `Q5_K` | `Q6_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 367.26 MiB |
| 25 | GDN | `Q5_K` | `Q6_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 367.26 MiB |
| 26 | GDN | `Q4_K` | `Q5_K` | `IQ2_XS` | `IQ2_XS` | `IQ3_XXS` | 279.20 MiB |
| 27 | QSA | `IQ4_XS` | `Q4_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 363.33 MiB |
| 28 | GDN | `Q5_K` | `IQ4_XS` | `IQ2_S` | `IQ2_S` | `IQ2_S` | 280.95 MiB |
| 29 | GDN | `IQ4_XS` | `Q5_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 362.45 MiB |
| 30 | GDN | `IQ4_XS` | `IQ4_XS` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 361.20 MiB |
| 31 | QSA | `IQ4_XS` | `Q5_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 364.33 MiB |
| 32 | GDN | `IQ4_XS` | `IQ4_XS` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 361.20 MiB |
| 33 | GDN | `IQ4_XS` | `Q5_K` | `IQ2_S` | `IQ2_S` | `IQ3_S` | 306.45 MiB |
| 34 | GDN | `IQ4_XS` | `Q4_K` | `IQ3_XXS` | `IQ3_XXS` | `IQ3_S` | 337.45 MiB |
| 35 | QSA | `IQ4_XS` | `Q4_K` | `IQ3_S` | `IQ3_S` | `IQ2_S` | 335.33 MiB |
| 36 | GDN | `IQ4_XS` | `Q6_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 363.51 MiB |
| 37 | GDN | `IQ4_XS` | `Q5_K` | `IQ3_XXS` | `IQ3_XXS` | `IQ3_XXS` | 326.45 MiB |
| 38 | GDN | `Q4_K` | `Q4_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 362.20 MiB |
| 39 | QSA | `IQ4_XS` | `Q4_K` | `IQ3_S` | `IQ3_S` | `IQ3_S` | 363.33 MiB |
| 40 | MTP (QSA) | `Q4_K` | `Q4_K` | `Q4_K` | `Q4_K` | `Q4_K` | 464.24 MiB |

## 6. RX 7600 8 GB VRAM Residency & Offload Plan

- **Device VRAM Total / Live Budget:** `8176.00 MiB` / `7365.50 MiB`
- **Always-Hot Trunk Dense Weights:** `1825.37 MiB`
- **Fixed Recurrent State (30x GDN + Layer-1 PLE Conv):** `63.09 MiB`
- **Activation Scratch & WDDM Headroom Reserve:** `512.00 MiB`

| Weight Bucket | Tensors | Size | Placement |
| --- | ---: | ---: | --- |
| token_embd | 1 | 970.00 MiB | Host RAM (CPU gather) |
| per_layer_token_embd | 1 | 20752.42 MiB | Host mmap / SSD direct |
| output + output_hc | 4 | 405.88 MiB | VRAM resident (hot) |
| trunk hyper-connections (40x) | 240 | 345.16 MiB | VRAM resident (hot) |
| trunk GDN mixers (30x) | 210 | 615.21 MiB | VRAM resident (hot) |
| trunk QSA + indexer (10x) | 100 | 211.15 MiB | VRAM resident (hot) |
| layer-1 PLE weights | 6 | 40.16 MiB | VRAM resident (hot) |
| trunk routers + shared experts (40x) | 200 | 207.81 MiB | VRAM resident (hot) |
| trunk routed experts (40x256=10,240) | 120 | 11548.00 MiB | VRAM LRU cache + Host/CPU spill |
| blk.40 MTP head | 30 | 464.24 MiB | Optional (Host or VRAM) |

| Target Context | QSA KV (INT8) | Indexer Keys (FP32) | Remaining VRAM for Routed Experts | Est. Resident Experts (of 10240) |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 41.25 MiB | 5.01 MiB | 4918.77 MiB | 4361 (42.6%) |
| 16384 | 165.00 MiB | 20.01 MiB | 4780.02 MiB | 4238 (41.4%) |
| 32768 | 330.00 MiB | 40.01 MiB | 4595.02 MiB | 4074 (39.8%) |
| 131072 | 1320.00 MiB | 160.01 MiB | 3485.02 MiB | 3090 (30.2%) |
