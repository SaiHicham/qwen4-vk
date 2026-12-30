# `qwen4-vk` Paged `int4_asym_c64` KV Cache Integration Spec

**Branch:** `feat/kv-int4-asym-c64` | **Default:** `int8-g8` (unchanged until Gates 1–4 pass) | **Model:** Local `Qwen4-35B-A3B` (`10` trunk QSA layers `blk.{3,7,..,39}` + `1` NextN MTP QSA layer `blk.40` = `11` QSA layers; `H_q=16, H_kv=2, GQA=8:1, D=256`, partial NEOX RoPE `0..63`, `sigmoid(q_gate)` output).

---

## 1. Current `int8-g8` KV Lifecycle (Preserved Untouched)
- **Paging:** `kKvPageTokens = 4096`, `kKvMaxPages = 32` (`131,072` max). `KvPageTable` (`1280 B` ReBAR/layer) holds `k_q[32], v_q[32], k_s[32], v_s[32], idx_p[32]`.
- **Format & Budget:** Group-8 symmetric `int8` + FP16 amax (`10.0 bpw` = `5.00 MiB/page/layer` K+V; `1,760 MiB` @ `128K` × `11` layers) + `idx_p` (`1024 × 128` FP16 = `256 KiB/page/layer`, always VRAM).
- **Offload (`QWEN4_KV_OFFLOAD`, default `1`):** K/V pages live in pinned host RAM (`kv_host_page_slabs_`); VRAM holds `idx_p` + a `2048`-block hot cache (`kv_hot_slab`, `5 KiB/4-tok block` = `10.0 MiB/layer` = `110 MiB` total, managed by `kv_promote.comp`). With `QWEN4_KV_OFFLOAD=0`, full KV pages live in VRAM and deduct `kv_reserve_bytes_` from `VkExpertCache`.
- **Sparse Indexer (`qsa_index.comp`):** Pools every `4` keys (`idx_block=4`). Dense attention runs for `pos <= 2050` (`n_bid <= 512`); sparse top-512 sorted 4-token blocks (`2048` tok) + `0..3` tail runs for `pos >= 2051`.
- **Shaders & Paths:**
  - Decode (`record_qsa_block`): `qsa_decode.comp` mode `0` (norm+RoPE+append), `qsa_index`, optional `kv_promote`, mode `1` (dense or sparse Split-K `n_splits=16, GQA_GROUP=4`) + mode `2` (merge + `sigmoid(gate)`).
  - Prefill (`forward_prefill`, `kPrefillChunk=2048`): `qsa_prefill` mode `0` (append), `qsa_index` modes `3,4,1,2`, DMA stage host pages into dead `160 MiB` `[pf_xn_..pf_hc_gate_raw_]` via `rb_pf_stage_pt_`, then `qsa_prefill_fa.comp` (WMMA `16×16×16`) or `qsa_prefill` modes `1/2`.
  - Verify (`forward_verify`, `B=2..4`): `qsa_prefill` mode `0` -> `qsa_index` (saving per-row `qsa_idx_tail` snapshots into `d_verify_row_snap_`) -> `qsa_prefill` mode `1`.
  - MTP Rollback (`blk.40`): `draft_mtp_steps` advances `mtp_pos_`; `forward_verify` advances trunk `pos_` tentatively; `restore_verify_row(r)` / `restore_state()` restores GDN/PLE/idx snapshots, invalidates hot blocks `>= min_blk`, and rewinds `pos_` / `mtp_pos_`. `PrefixCache` uses `save_state_to_host` / `load_state_from_host`.

---

## 2. Paged `int4_asym_c64` Layout, FP16 Tail & Commit Invariant
- **Chunk-to-Page Mapping (`4.50 bpw`, `-55.0%` vs `int8-g8`):**
  - `1 chunk = 64 committed tokens` = `16` QSA 4-token blocks -> **`64` chunks per `4096`-token page** (reuses `KvPageTable` unchanged).
  - **Bit-exact QSA-aligned storage:** Each 64-token chunk encodes the exact same channel-wise asymmetric 4-bit `(scale, zmin)` values as Phase 3's `2 × 32`-token `uvec4` per dim, stored in 4-token QSA block order so sparse top-512 gathers and `kv_promote` avoid 8× strided overfetch:
    - `k_q[pg]`, `v_q[pg]`: `[1024 blk4][H_kv=2][D=256]` of `uint16_t` (`4` LSB-first nibbles/dim = `512 B/head` contiguous, `1.00 MiB/page` each).
    - `k_s[pg]`, `v_s[pg]`: `[64 chunks][H_kv=2][D=256]` of `f16vec2(scale, zmin)` (`128 KiB/page` each; `v_s` is `[128][2][256]` = `256 KiB` for optional `int4_kc64_vc32` `4.75 bpw`).
    - `idx_p[pg]`: unchanged (`256 KiB/page`, VRAM). Total K+V page = **`2.25 MiB/page/layer`** (`24.75 MiB/page` all `11` layers vs `55.0 MiB/page`).
- **FP16 Tail Buffer (DeviceLocal VRAM):**
  - Per QSA layer: `k_tail`, `v_tail` = `[128][H_kv=2][D=256]` `float16_t` (`256 KiB/layer`, **`2.75 MiB` total** across `11` layers), sized for `64` remainder + `kSpecMaxRows=8` draft tokens + headroom.
  - **Ring addressing (`slot = t & 127u`):** Even chunks occupy `0..63`, odd chunks occupy `64..127`. Encoding chunk `ch` reads contiguous half `(ch & 1u) * 64` with zero memmove; tokens `>= new_committed` stay untouched in the opposite half.
- **Strict Commit-Only Encode Invariant:**
  - Track `committed_q_len_` (trunk) and `mtp_committed_q_len_` (`blk.40`), both always multiples of `64` with `pos - committed_q_len <= 63` before any step.
  - **NEVER** invoke `kv_int4_asym_encode` inside `draft_mtp_steps` or `forward_verify`. Tentative tokens stay in `k_tail`/`v_tail`.
  - Invoke `flush_committed_int4_chunks()` ONLY when committed length crosses a 64-token boundary: after `forward_prefill` chunks, committed `forward_token`, `restore_verify_row`, `catchup_mtp_batch`, and pre-step commit when all verify drafts accepted.
  - **Rollback:** `restore_verify_row(r)` / `restore_state()` is a pure pointer rewind (`pos_`, `mtp_pos_`, `committed_q_len_`; zero tail copy since `(snap_pos + B) - snap_committed <= 71 < 128`). `HostCheckpoint` (`PrefixCache`) additionally snapshots `k_tail`/`v_tail` (`2.75 MiB`) + `committed_q_len_` so multi-turn prefix restore across >64 tokens is exact.
- **Offload Hot Cache (`kv_offload_=1`):** `2048` hot 4-token nibble slots (`2 KiB/slot = 4.0 MiB/layer`, `2.5×` less PCIe copy) + `1024` hot chunk-param slots (`4 KiB/slot = 4.0 MiB/layer`, 100% resident <= `64K`, deduplicated from sorted `sel_blocks`) -> `90.75 MiB` fixed VRAM vs `110.9 MiB` (`-20.1 MiB`), Host KV `-55%`. With `kv_offload_=0`: direct VRAM pages save `239 / 481 / 965 MiB` VRAM at `32K / 64K / 128K`.

---

## 3. Shaders, Prefill & Multi-Token Verify (`q_len > 1`)
1. **`kv_int4_asym_encode.comp`:** Port of locked Phase 3 direct-BDA encoder (`local_size=(64,1,1)`). Reads `[ch*64..ch*64+63]` seamlessly from `k_tail/v_tail` (`t < pos0`) and/or F32 batch `qsa_k_cur/qsa_v_cur` (`t >= pos0`), writes `[1024 blk4][2][256] uint16_t` + `[64][2][256] f16vec2` directly to `KvPageTable` (and optional write-through/invalidation for hot cache). Followed by `VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT` `SHADER_WRITE -> SHADER_READ` barrier before attention.
2. **`qsa_decode_int4_c64.comp`:** Port of locked `attn_int4_asym_p3_l3.comp` (`local_size=(32,8,1)`, Wave32, `f16vec4` LDS `16,384 B`, deferred log2 softmax, strict FP32 accumulation, `VGPRs <= 80`, `0` scratch):
   - Mode `0` (`Dispatch(18,1,1)`): norm+RoPE -> `q_cur` + FP16 append to `k_tail/v_tail[pos & 127u]`.
   - Mode `1` dense (`pos <= 2050`): exact `p3_l3` chunk-hoisted `qS`/`biasK`/`sV` loop over `0..committed_q_len-1` + FP16 tail loop `committed_q_len..pos`.
   - Mode `1` sparse (`pos >= 2051`, `Dispatch(2, n_splits, 1)`, 8:1 GQA sharing): `256` threads cooperatively load 4 selected 4-token blocks (`16` tok) per tile (`uint16_t` + `f16vec2` for committed blocks `< committed_q_len`, or FP16 `k_tail/v_tail` for uncommitted blocks `>= committed_q_len`), dequantize into `s_kf[4][256]`/`s_vf[4][256]`, then run exact `p3_l3` Pass 1 + 1-per-tile log2 softmax + Pass 2 + `0..3` unpooled tail.
   - Mode `2` (`Dispatch(16,1,1)`): Split-K reduce + `sigmoid(q_gate)` epilogue.
3. **Chunked Prefill (`forward_prefill`, `q_len = B <= 2048`):**
   - `qsa_prefill_int4_c64.comp` mode `0` runs norm+RoPE on `Q, K` and copies only the final `new_rem = (pos0+B) & 63u` tokens to `k_tail/v_tail`.
   - `kv_int4_asym_encode` encodes all `n_new_chunks = ((pos0 - committed_q_len) + B) >> 6` newly completed chunks -> `COMPUTE->COMPUTE` barrier (and `<= 72 MiB` DMA stage via `rb_pf_stage_pt_` when `kv_offload_=1`).
   - **`qsa_prefill_fa_int4_c64.comp`** (WMMA `16×16×16` F16->F32) attends over committed `int4_c64` chunks (`t < new_committed`) + FP16 tail (`t >= new_committed`) in both dense and sparse top-512 modes.
4. **Multi-Token Verify (`forward_verify`, `q_len = 2..4`):**
   - `qsa_prefill_int4_c64.comp` mode `0` (`write_tail_only=1`) writes tentative `pos0..pos0+B-1` ONLY to `k_tail/v_tail` (zero encode).
   - `qsa_prefill_int4_c64.comp` mode `1` attends causally (`t <= pos0+tok`) over committed `int4_c64` pages (`t < committed_q_len`) + FP16 tail (`t >= committed_q_len`, including tentative verify rows).
5. **`kv_promote_int4_c64.comp`:** Parallel promotion of missed 4-token nibble blocks (`2 KiB` contiguous) + deduplicated chunk params (`4 KiB`) when `kv_offload_=1`, plus mode `1` invalidation on rollback/restore.

---

## 4. CLI, Config & Verification Gates
- **CLI & Env:** Add `--kv-cache int8|int4_c64|int4_kc64_vc32` (default `int8`, env fallback `QWEN4_KV_CACHE`) to `qwen4_vk_ref` and `qwen4_vk_server`, plumbing `KvCacheMode` into `VkQwen4Model::load(...)`. Default `int8-g8` path remains 100% untouched.
- **Pipeline Stats:** Add `VK_KHR_pipeline_executable_properties` query helper in `VkContext` to assert `VGPRs <= 80` and `scratch = 0` on `qsa_decode_int4_c64.spv` during Gate 2.
- **Frozen Gates (`INT4_KV_REPORT.md`):**
  1. **Gate 1:** Default `int8-g8` `--validation` (`0/0`), bit-identical greedy output vs `main`, decode tok/s within `±1%`.
  2. **Gate 2:** Boundary stress (`63->64->65`, `127->128->129`) `MTP=off/on` (rollback KV == non-MTP KV), single-layer `int4_c64` vs `int8-g8` at `S=4096, 32768`, `VGPRs <= 80`, `scratch = 0`.
  3. **Gate 3:** Local `Qwen4-35B-A3B` offline NIAH at `32K, 64K, 128K` (`3/3`), fixed-prompt PPL/sanity & local EvalPlus smoke (`int4_kc64_vc32` fallback if `V` spikes degrade NIAH/PPL).
  4. **Gate 4:** RX 7600 8GB A/B (`int8-g8` vs `int4_c64`, `MTP=off/on`, `S=4K, 32K, 64K, 128K`, reporting both default `kv_offload=1` and `kv_offload=0`): VRAM/KV savings, prefill/decode tok/s (median 128 tok), attention `µs/layer`, MTP accept rate.
