# Spec: Fuse `SiLU_Merge` into `HC_WriteRN`, Vectorize `HC_Down`/`HC_Up`, & Wire Greedy GPU `argmax_f32`

- **Branch:** `feat/hc-fusion-vectorize` (branched from `feat/control-kernels-wave32` / `ca1a5a7`)
- **Ticket Scope:** Ticket 2 + Bonus B from `DENSE_ROOFLINE_AUDIT.md`.
- **Live `BW_max` Anchor (RX 7600 @ `2,400 MHz / Fast Timing (1) / +12%`, `scratch/vram_bw_bench.exe`):** single-pass `1x512MiB` med `301.91 GB/s` (`mean=300.82`, `max=302.92 GB/s`); sustained `150x512MiB` re-anchor med `286.51 GB/s` (`max=300.78 GB/s`; earlier session sustained med `302.19 GB/s`).

---

## 1. Scope & Hard Constraints
- **Part A Target Files (Universal — speeds up both greedy and sampled decode):**
  - `shaders/hc_write_rms_norm.comp` & `shaders/silu_mul.comp` (fusing `split_moe_merge` / `SiLU_Merge` into `HC_WriteRN`)
  - `shaders/hc_down_silu.comp` (`HC_Down`, baseline `0.8734 ms` @ `210.4 GB/s` / `69.6% BW_max`)
  - `shaders/hc_up_mix.comp` (`HC_Up`, baseline `0.8080 ms` @ `224.8 GB/s` / `74.4% BW_max`)
  - `src/vk_model.cpp` (dispatch geometry, fused call sites, barrier removal, `CmdState` scratch allocations)
- **Part B Target Files (Greedy-only fast path — keeps full logit readback untouched when `out_logits != nullptr` or `temp > 0`):**
  - `shaders/argmax_f32.comp`
  - `include/qwen4/vk_greedy.hpp` (new header declaring `vk_forward_token_greedy`, keeping `include/qwen4/vk_model.hpp` untouched so `build_repo_token_stream()` prompt hashes stay identical)
  - `src/vk_model.cpp`, `src/vk_ref_main.cpp`, `src/server_main.cpp`
- **Zero VRAM Regression:** Peak `DEVICE_LOCAL` VRAM @ `128K` must remain `<= 6,485.88 MiB` with strictly **`78` MoE slots/layer** (`3,120` total). New Part B scratch buffers (`d_argmax_scratch` = 8 KiB, `d_argmax_out` = 64 B, `hc_argmax_out` = 64 B) total `~8 KiB` inside existing allocator slabs (zero `d_hc_wrn_scratch`).
- **Zero Other GEMV Changes:** Do NOT touch `Q5_K`, `Q6_K`, `IQ4_XS`, `Q4_K`, `Q8_0`, `F32_Pack2`, or `BF16_Pack4` in this ticket.
- **Do NOT Modify `include/qwen4/vk_model.hpp`:** Tokenized verbatim by `build_repo_token_stream()`.

---

## 2. Part A1 — Fuse `SiLU_Merge` into `HC_WriteRN` & Fix `4 -> 32+` WG Under-Occupancy

Currently `HC_WriteRN` (`80` dispatches/tok, `0.2841 ms`, `39.2 GB/s` / `13.0% BW_max`) + `SiLU_Merge` (`40` dispatches/tok, `0.0768 ms`, `12.8 GB/s`) + `40` intermediate `c2c` barriers burn **`~0.39 ms/tok`** for `11.57 MiB` total.

### Final Implemented Design (`W_4wg_16`)
- **4 Workgroups × 16 Wave32 (`local_size = (32, 16, 1)` = 512 threads, 64 waves total = 1 wave/SIMD32 on RX 7600):** `VGPR=25`, `SGPR=41`, `LDS=512 B`, `Scratch=0 B`, zero cross-WG sync, zero spin-wait, zero global scratch buffer.
- **Fused Post-MoE Mode (`flags` bit 0):**
  - `block_out_ptr` carries `d_gpu_moe_sum` (when fused) or `block_out` (when unfused).
  - `cpu_moe_ptr`, `sh_out_ptr`, `sh_logit_ptr` supply routed CPU sum, shared expert output, and shared gate logit (`has_gpu` = bit 1, `has_cpu` = bit 2).
  - Eliminates all **40 `SiLU_Merge` dispatches** and **40 `c2c` barriers** per decode token in `forward_token` (`bar_c2c`: `601.0 -> 561.0` in Part A), while preserving unfused `cmd_hc_write_rms_norm` and `silu_mul.comp` for prefill, `forward_verify`, and `!compute_logits`.
- **Fast Path (`cols4 == 512u`, Qwen4 trunk):** 1 `vec4`/thread — prefetches `w4` into VGPRs, computes `rn = r4 + load_b4 * w_inj`, stores `r4`, reduces `dot(rn, rn)` via Wave32 `subgroupAdd` + 16-float LDS `s_sg[16]`, writes `y4` from VGPRs (zero re-reads).
- **Why `W_4wg_16` over multi-WG split variants:** Measured in `32K` steady-state profiling, cross-WG sync/barrier/atomic overhead on `10.94 MiB` made `W_S4_4w_acqrel` (`16` WGs × `4` waves, `0.2327 ms`), `W_S8_2w_postr` (`32` WGs × `2` waves, `0.2360 ms` stock), and `W_4wg_8` (`4` WGs × `8` waves, `0.2286 ms`) all slower than `W_4wg_16` (`0.2100–0.2165 ms`, `0.2077 ms` best).
- **Push Constants (`88 B`):** `r_ptr`, `block_out_ptr`, `inject_ptr`, `w_ptr`, `y_ptr`, `cpu_moe_ptr`, `sh_out_ptr`, `sh_logit_ptr`, `cols`, `groups`, `eps`, `inject_stride`, `flags`, `_pad`.

---

## 3. Part A2 — Vectorize `HC_Down` (`hc_down_silu.comp`) & `HC_Up` (`hc_up_mix.comp`)

Currently `80` dispatches each (`175.24 MiB` @ `210.4 GB/s` and `173.20 MiB` @ `224.8 GB/s`), targeting `>= 85%` of live `BW_max` (`>= 257 GB/s`).

### `hc_down_silu.comp` — `D_R2_u32_4w_ilv` (`SPEC_MULTI_ROW == 0u`, `B == 1` Decode)
- **2 rows/WG (`130` WGs × `4` Wave32 = `520` waves):** `VGPR=42`, `SGPR=30`, `LDS=512 B`, `Scratch=0 B`, `EstWaves/SIMD32=16`.
- Interleaved `U32Ref` Q8_0 pair loads (`68 B`/pair) across `row0` and `row1`, sharing `vec4` activations `xe`/`xo` loaded once per iteration while preserving the exact 4-wave FP32 reduction tree (`0-ULP`).
- Isolated cold-GDDR6 microbench: `0.6413 ms` (`286.5 GB/s`, `94.8% BW_max`); `32K` steady-state `prof-32k`: `0.7829–0.7853 ms` (`234.0–234.7 GB/s`).
- `SPEC_MULTI_ROW != 0u` (`m2/m3/m4/multi`) and odd-`n_blocks`/unaligned fallback preserved untouched.

### `hc_up_mix.comp` — `U_d4_unroll` / `T1` (`SPEC_MULTI_ROW == 0u`, `n_blocks == 8`, `HC == 4`)
- **4 `d`-rows/wave (`128` WGs × `4` Wave32 = `512` waves):** `VGPR=70`, `SGPR=33`, `LDS=0 B`, `Scratch=0 B`, `EstWaves/SIMD32=16`.
- Preloads `hc_lo` (`le`/`lo`, `vec4`) once across `c = 0..3`, uses 16B-aligned `F32Vec4Ref` reads for `xn` and `F32Vec4OutRef` writes for `out`, and **manually unrolls `k = 0..3` into scalar locals** (avoiding un-unrolled `OpPhi`/`OpAccessChain` codegen from dynamic arrays, keeping `cmp-logits row=1 = 9.060e-06 <= 1e-5` and outperforming `U_d4_ilv4`).
- Isolated cold-GDDR6 microbench (`U_d4_ilv4`): `0.6304 ms` (`288.1 GB/s`, `95.3% BW_max`); `32K` steady-state `prof-32k` (`U_d4_unroll`): `0.7790–0.7832 ms` (`231.9–233.1 GB/s`).
- `SPEC_MULTI_ROW != 0u` (`m2/m3/m4/multi`) and general `n_blocks != 8` / unaligned fallback preserved cleanly.

---

## 4. Part B — Wire Greedy GPU `argmax_f32` Fast Path

Currently every decode token pays `Copy_Logits` (`0.153 ms` PCIe `1.89 MiB`) + `logits_memcpy` (`0.066 ms`) + `cpu_argmax` (`0.156 ms`) = **`0.375 ms/tok`**.

### Final Implemented Design
- **`shaders/argmax_f32.comp` (`local_size = (32, 4, 1)` = 128 threads, `40 B` PC):**
  - `VGPR=16`, `SGPR=30`, `LDS=512 B`, `Scratch=0 B`, `EstWaves/SIMD32=16`.
  - `F32Vec4Ref` (128-bit, 16B-aligned) fast path with scalar fallback and tail handling; contiguous chunk partitioning across `gl_NumWorkGroups.x` WGs (`32` WGs/row).
  - Exact ascending lowest-token-ID tie-breaking from `uintBitsToFloat(0xFF800000u)` / `0xFFFFFFFFu` using `subgroupMax` + `subgroupMin((lmax == sg_m) ? lidx : 0xFFFFFFFFu)` (avoiding `findLSB(subgroupBallot)` edge cases).
  - **Multi-WG zero-spin last-WG-finishes reduction** (`!need_prob && n_wg > 1 && n_wg <= 64 && scratch_ptr != 0`): `coherent` `ScratchF32Ref`/`ScratchU32Ref` (`1 KiB/row`), `memoryBarrierBuffer()` + `GL_KHR_memory_scope_semantics` `atomicAdd(cnt, 1u, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease)` + `memoryBarrierBuffer()` on last WG; Wave32 reduces `0..n_wg-1`, resets `cnt` via release `atomicStore(sc_u.v[128u], 0u, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsRelease)`, resolves `row_ids_bda` if set, and writes `{ real_id, fm }`. The `n_wg <= 64` guard prevents overflowing the `1024 B/row` slot, and the single-WG `!need_prob` fallback guards writes with `wg == 0 && tid == 0`.
  - Preserves 1-WG `!need_prob` fallback and 1-WG `need_prob` (`vec4` `exp(d)` for `d > -16.0` + 4-subgroup sum) for `draft_mtp_steps` (`spec > 0`).
- **Host/Engine Wiring (`include/qwen4/vk_greedy.hpp`, `src/vk_model.cpp`, `src/vk_ref_main.cpp`, `src/server_main.cpp`):**
  - `vk_forward_token_greedy(model, token_id, timings_out, trace, verify_logits_out)` dispatches `argmax_f32` (`32u` WGs) inside the same command buffer, copies **4 bytes** (`sizeof(uint32_t)`) from `d_argmax_out` -> `hc_argmax_out`, and skips the `1.89 MiB` `Copy_Logits` transfer and CPU scan when `verify_logits_out == nullptr`.
  - `d_argmax_scratch` (`8 KiB`, `B <= 8`), `d_argmax_out` (`64 B`), and `hc_argmax_out` (`64 B`) live in `CmdState` (allocated unconditionally, `d_argmax_scratch` zero-filled in `reset_state()`).
  - All full-logits callers (`out_logits != nullptr`, sampling `temp > 0` with `top_k != 1` or active penalties, logprobs, NLL, parity checks) keep the exact existing `Copy_Logits` path unchanged.
  - `forward_verify` (`want_argmax_only`) uses the multi-WG path (`Dispatch(32, B, 1)` when `B <= 8`).
  - `vk_ref_main.cpp` wires 6 greedy loops (`run_vk_pass`, `run_batched_bench_pass`, `run_spec_pass` fallback, `--niah`, `--ppl-file` continuation, `--kv-bench` `spec == 0`). `server_main.cpp` uses `vk_forward_token_greedy` when `temperature <= 0 || (top_k == 1 && presence_penalty == 0 && repetition_penalty == 1)`, recording `seq_tokens`/`gen_seen` prior to overwriting `next`.

---

## 5. Frozen Verification Gates (Must All Pass Before Finishing)

Run all decode gates with `int4_c64`, `OFFLOAD=1`, `spec=0`, 1 excluded warmup, 3-run median:

1. **Gate 1 — Numerical & Token-Hash Parity:**
   - `qwen4_vk_ref --kv-cache int4_c64 --verify-parity --validation` and `--int4-kv-check --validation` (`0` errors, `0` warnings).
   - Greedy hash match vs. `ca1a5a7` (`32K`: `daf6bee8f68a8e5c`, `128K`: `30ea33c2d1a77a32` / `00bf6711c2409ee9`, `8K`: `b6ff10b1e4c6417b`). If any FP32 summation-order change in `HC_Down`/`HC_Up`/`HC_WriteRN` causes a benign 1-ULP deterministic flip, prove max abs logit diff `<= 1e-5` against `ca1a5a7` AND verify exact `argmax_f32` vs. CPU `argmax` bit-for-bit equality (`0` mismatches across 256 tokens).
2. **Gate 2 — Isolated Kernel Timestamp Gains (`32K` steady-state, 32 timed tokens, median):**
   - `HC_WriteRN + SiLU_Merge` combined: **`<= 0.14 ms/tok`** (`40` fewer `c2c` barriers/tok verified).
   - `HC_Down`: **`<= 0.72 ms/tok`** (`>= 255 GB/s`).
   - `HC_Up`: **`<= 0.71 ms/tok`** (`>= 255 GB/s`).
   - Part B `argmax_f32` + 4B readback: **`<= 0.05 ms/tok`** (replacing `~0.375 ms/tok`).
3. **Gate 3 — End-to-End Unprofiled Wall Speedup (Report Part A Alone AND Part A + B):**
   - `128K d256` med: **Part A `>= 47.6 tok/s`** · **Part A + B `>= 48.3 tok/s`**.
   - `128K d128` med: **Part A `>= 46.4 tok/s`** · **Part A + B `>= 47.0 tok/s`**.
   - `32K d256` med: **Part A `>= 52.0 tok/s`** · **Part A + B `>= 52.8 tok/s`**.
   - `8K d128` med: non-regression / speedup over `57.57 tok/s`.
4. **Gate 4 — Zero VRAM, Prefill, & Mode Regression:**
   - Peak `DEVICE_LOCAL` VRAM @ `128K`: **`6,484.88 MiB`** (`±1 MiB`), strictly **`78` slots/layer**.
   - `128K` cold prefill within `±1%` of `ca1a5a7`.
   - `int8-g8` (`8K`), `spec=1` (`K=4`, `8K`), and sampled (`temp > 0` / full-logits) smoke checks pass with `--validation` (`0` errors).
