# Spec: Continuous Decayed-LFU + Tail-Warm Prefill (`VkExpertCache`)

- **Branch:** `feat/moe-cache-decayed-lfu` (branched from `feat/kv-int4-asym-c64` / `04b3404`)
- **Ticket Scope:** Recommendation #1 from `MOE_CACHE_DIAGNOSTIC.md` ONLY. **NO** per-layer slot rebalancing in this ticket.
- **Target Files:**
  - `include/qwen4/vk_expert_cache.hpp`
  - `src/vk_expert_cache.cpp`
  - `src/vk_model.cpp` (minimal `plan_prefill_access` chunk-size arg + `on_prefill_complete()` hook)

---

## 1. Diagnosed Baseline Failures (`04b3404`, `128K` `int4_c64` `OFFLOAD=1` `spec=0`)

Baseline RX 7600 measurements (`len=130,752`, `fnv1a64=f23d51908a836e63`, `78` slots/layer, `3,120` total, `6,484.88 MiB` peak `DEVICE_LOCAL`):
- Cold prefill: `146.4105 s` (`893.05 tok/s`, `pf_hit=63.41%`)
- `d128`: `med=29.85 / avg=29.52 tok/s`, `ec_hit=70.30%`, `promos/tok=22.95`, `hash128=30ea33c2d1a77a32`
- `d256`: `med=37.35 / avg=34.15 tok/s`, `ec_hit=77.69%`, `promos/tok=20.73`, `t63=41.21 ms`, `t64=47.51 ms`, `t66=48.37 ms`, `max(step_ms[1..255])=66.23 ms (t=1)`

Root causes in `04b3404` (`src/vk_expert_cache.cpp`):
1. **Hard saturation cap (`QWEN4_FREQ_CAP = 32`, lines 677, 1048, 1055):** During 2048-token prefill chunks (`freq += 2 * c`), nearly all experts saturate to `32` within chunks `0–1`, permanently locking early-prompt residents in VRAM.
2. **Discrete halving & shared counter (`(access_counter & 15) == 0` / `& 63 == 0`, lines 682, 1042, 1294):** Prefill and decode share `lp.access_counter` and halve scores abruptly via `f >>= 1`, causing sawtooth eviction storms and stutter spikes (`t=63/64/66`) while refusing equal-frequency replacements (`freq[eid] <= best_freq`).
3. **Prefill hit-pinning bug (`promote_prefill_misses_async`, lines 1104–1107):** Setting `pinned_slot[h.cache_slot] = true` for every expert in `plan.hits` pins ~`73.4 / 78` slots per 2048-token chunk (any resident touched >=1 time across 16,384 activations), leaving only `~4.6 / 78` unpinned slots and blocking tail adaptation.
   - **Safety Proof (`src/vk_model.cpp:6304-6361` & `src/vk_expert_cache.cpp:1174-1180`):** Before `promote_prefill_misses_async` is called at `vk_model.cpp:6358`, `ctx_->wait_compute(last_moe_val)` (plus `busy_a_val`, `busy_b_val`, and `busy_ring_val[0..3]`) has already completed all GPU reads for the chunk, and `promote_prefill_misses_async` also waits on `lp.slot_compute_val[us]` before overwriting any evicted slot. Therefore removing `plan.hits` pinning introduces zero GPU read hazard; `pinned_slot[]` is retained only to prevent assigning two misses to the same slot in one call, alongside `lp.slot_promoting[s] != 0`.

Additional multi-context `04b3404` baselines (`int4_c64`, `OFFLOAD=1`, `spec=0`, `gen=128`, 3-run median):
- `8K` (`len=8,048`, `79/l`): `pf_s=9.3091 s` (`45.30%`), `d128 med=47.27 / avg=43.66 tok/s`, `ec_hit=86.33%`, `promos/tok=23.55`, `hash128=4a9fc97c5e6e09a0`
- `32K` (`len=32,624`, `79/l`): `pf_s=34.4943 s` (`69.49%`), `d128 med=36.49 / avg=35.38 tok/s`, `ec_hit=78.01%`, `promos/tok=24.85`, `hash128=2362d85a5cf4032b`
- `64K` (`len=65,392`, `78/l`): `pf_s=70.1772 s` (`72.15%`), `d128 med=48.72 / avg=48.55 tok/s`, `ec_hit=90.31%`, `promos/tok=17.38`, `hash128=38b458c7723b5c04`

---

## 2. Hard Constraints
- **Zero VRAM / Slot Changes:** `kWddmHardCap = 6,550 MiB`, `kSafetyReserve`, `kDefaultTargetCacheRaw`, slab sizing, and `78` slots/layer (`3,120` total) at `128K` remain completely untouched (`6,484.88 MiB` peak).
- **Zero Shader Changes:** No GLSL or SPIR-V modifications.
- **No Per-Layer Slot Rebalancing:** Uniform trunk slot count per layer is preserved so A/B measurements isolate policy gains cleanly.

---

## 3. Policy Design

### A. Continuous `float score[256]` & Decoupled Phase Counters
- Replace `uint32_t freq[256]` and shared `uint32_t access_counter` in `LayerPool` with:
  - `float score[256]` (uncapped continuous score)
  - `uint8_t decode_seen[256]` (saturating at `255`, reset on prefill→decode handoff and optionally on eviction)
  - `uint32_t prefill_chunks`, `uint32_t decode_steps`
  - `bool prefill_dirty`
- Eliminate `QWEN4_FREQ_CAP`, `QWEN4_FREQ_PF_CLAMP`, `QWEN4_FREQ_DECAY_MASK`, and all `>>= 1` discrete shifts.

### B. Exponential Tail-Weighted Prefill (`plan_prefill_access` / `promote_prefill_misses_async`)
- `plan_prefill_access(layer, counts, chunk_tokens, mark_prefill)`:
  - Decays all 256 scores continuously with chunk-size scaling:
    `score[e] *= powf(pf_decay_, float(chunk_tokens) / 2048.0f)`
  - Accumulates uncapped chunk counts: `score[e] += float(counts[e])`.
  - Increments `prefill_chunks`; sets `prefill_dirty = mark_prefill` (false for speculative verify / tentative rows).
- `promote_prefill_misses_async(...)`:
  - Removes `plan.hits` pinning (retains intra-call `pinned_slot[]` + `slot_promoting[s] != 0` checks).
  - Sorts misses by `score[eid]` descending (tie-break `eid` ascending).
  - Prefers free slots; otherwise evicts the lowest-`score` unpinned non-promoting resident (tie-break oldest `slot_last_tick`) iff `score[eid] > best_score`.
  - Retains existing `kRingSlotBytes / lp.slot_stride` (`16 MiB`) per-layer chunk promotion cap and `slot_compute_val` waits.

### C. Clean Prefill → Decode Handoff (`on_prefill_complete()` & `on_session_reset()`)
- Track per-layer `prefill_tokens_since_decode` (accumulated in `plan_prefill_access` when `mark_prefill == true`, cleared in `on_prefill_complete()` and `on_session_reset()`).
- In `forward_prefill`, call `on_prefill_complete()` strictly when `compute_last_logits && !pf_tentative_rows && total_toks > 0u` so intermediate `2048`-token slices from `server_main.cpp` (`is_last == false`) never drain SDMA or squash cross-chunk decay. For `pf_tentative_rows && !has_host_bda()`, call `flush_pending_promotions()` so non-`single-cb` decode never hits `"GPU cache map mismatch"`. Auto-trigger in decode (`record_layers_batch_and_promote` / `lookup_and_plan`) remains as a safety net.
- `on_prefill_complete()` always calls `flush_pending_promotions()` so tail-chunk SDMA copies publish to `gpu_cache_map_` (`slot_promoting[s] = 0`) before decode step `0`.
  - **When `prefill_tokens_since_decode >= norm_min_toks_` (`QWEN4_EC_NORM_MIN_TOKS`, default `2048u`):** finds `max_res = max(score[slot_expert[s]])` across occupied slots, maps residents to `init_scale_ * (0.5f + 0.5f * clamp(score[eid] / max_res, 0.0f, 1.0f))`, zeroes non-resident `score[]`, and zeroes `decode_seen[0..255]`.
  - **When `prefill_tokens_since_decode < norm_min_toks_` (e.g., short Turn-2 `B = 32` follow-ups):** leaves established Turn-1 decode scores and `decode_seen[]` intact.
- `on_session_reset()` (called from `VkQwen4Model::reset_state()`): flushes pending promotions, keeps VRAM weights resident (does not touch `slot_expert` / `gpu_cache_map_`), clears `prefill_dirty` / `prefill_tokens_since_decode` / `decode_seen[]`, and resets `score[]` to `0.0f` with a tiny `0.25f` tie-break prior on resident slots so old session scores (`50–200`) cannot dominate a new unrelated short prompt.

### D. Decode Policy (`record_layers_batch_and_promote` & `lookup_and_plan`)
- Increment `global_tick_` once per decode call (and once per prefill chunk), so equal-age slots across `L0..L39` share identical timestamps.
- In `record_layers_batch_and_promote`, split Phase 1 into two passes across all `idx = 0..count-1`:
  - **Phase 1a:** Decay `score[0..255] *= dec_decay_`, increment `decode_steps`, accumulate `score[eid] += 1.0f` and `decode_seen[eid] = min(decode_seen[eid] + 1, 255)`, update `slot_last_tick[us] = global_tick_`, and populate the **complete** `slot_pinned` bitmap for every hit across the entire call (so repeated-layer MTP batches like `blk.40` cannot evict a slot hit later in the same batch).
  - **Phase 1b:** Select miss candidates (sorted descending by `score[eid]`) against the complete `slot_pinned` / `slot_reserved` / `eid_queued` bitmaps and `slot_promoting[s] == 0`.
    - Free slots take priority (`is_free = true`, plain `margin = score[eid]` — no `1e9f` offset so float32 ordering is preserved).
    - Otherwise require `decode_seen[eid] >= min_hits_` **AND** `score[eid] > best_score * guard_ratio_` (victim = min `(score, slot_last_tick)`).
- Global per-step SDMA contention cap: scale cap by `batch_tokens` (max occurrences of any single layer in the call: `1` for 40-layer single-token decode, `K`/`chunk` for batched same-layer MTP catchup). If candidates exceed `max_promos_step_ * batch_tokens`, keep top entries ordered by `(is_free desc, margin desc, oldest victim_tick asc, ((layer + tie_cursor) % n_layers) asc, eid asc)` where `tie_cursor = uint32_t(global_tick_)`.
- On eviction: retain evicted expert's decayed `score[old_eid]`; if `reset_seen_on_evict_` is true, zero `decode_seen[old_eid]`.
- Fallback / `QWEN4_SINGLE_CB=0` hardening: `lookup_and_plan` calls `publish_completed_transfers()` at entry and skips `slot_promoting[s] != 0` in both free-slot and victim scans; `forward_token`'s non-`single-cb` branch calls `flush_pending_promotions()` before the layer loop; `forward_prefill` calls `mark_slots_compute_fence` for both `cmd_b` hits (`done_hits`) and interleaved `cmd_ring` hits (`done_s`).

---

## 4. Environment Variables & Defaults

| Env Var | Description | Compiled Default |
|---|---|---|
| `QWEN4_EC_PF_DECAY` | Per-2048-tok prefill chunk exponential decay factor (`[0.01, 1.0]`) | `0.5f` |
| `QWEN4_EC_INIT_SCALE` | Upper bound of soft tail-seeded resident scores `[0.5*s .. s]` | **`4.0f`** |
| `QWEN4_EC_DEC_DECAY` | Per-token decode exponential decay factor (`[0.5, 1.0]`) | `0.999f` |
| `QWEN4_EC_MIN_HITS` | Minimum decode observations before replacing a resident slot | `2u` |
| `QWEN4_EC_GUARD_RATIO` | Multiplicative eviction guard (`score[eid] > score[victim] * ratio`) | `1.0f` |
| `QWEN4_EC_MAX_PROMOS_STEP` | Global per-step SDMA promotion cap (`0` = uncapped; scaled by `batch_tokens` for same-layer MTP batches) | **`12u`** |
| `QWEN4_EC_RESET_SEEN_ON_EVICT` | Zero `decode_seen[evicted]` on eviction (`1` = yes, `0` = no) | **`1` (`true`)** |
| `QWEN4_EC_NORM_MIN_TOKS` | Minimum accumulated prefill tokens before `on_prefill_complete()` normalizes scores & zeroes `decode_seen[]` | **`2048u`** |

### Real-Engine Mini Tuning Sweep (`128K`, `len=130,752`, `gen=256`, `runs=1`, RX 7600)

All 10 runs matched `hash128 = 30ea33c2d1a77a32`, `hash256 = 00bf6711c2409ee9`, `pf_hit = 76.15%`, and `VRAM = 6,484.88 MiB` (`78/l`).

| `init_scale` | `max_promos_step` | `reset_seen` | `pf_s` | `d128 med` | `d128 avg` | `d128 hit` | `d128 p/t` | `d256 med` | `d256 avg` | `d256 hit` | `d256 p/t` | `p50 / p95 / max (t=208)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `2.0` | `0` | `1` | `148.22` | `40.97` | `39.76` | `84.01%` | `15.05` | `42.80` | `41.44` | `84.92%` | `11.12` | `23.35 / 33.10 / 40.04` |
| `2.0` | `12` | `1` | `148.01` | `41.68` | `40.13` | `83.82%` | `11.14` | `43.07` | `41.60` | `84.81%` | `9.17` | `23.18 / 32.97 / 40.01` |
| `2.0` | `16` | `1` | `147.99` | `41.37` | `40.02` | `83.99%` | `13.15` | `43.04` | `41.54` | `84.90%` | `10.18` | `23.18 / 32.82 / 39.56` |
| `4.0` | `0` | `1` | `148.00` | `41.80` | `40.19` | `83.61%` | `9.87` | `43.42` | `41.86` | `84.80%` | `8.17` | `23.02 / 32.74 / 39.55` |
| **`4.0`** | **`12`** | **`1`** | `148.19` | **`42.19`** | **`40.44`** | **`83.57%`** | **`9.05`** | **`43.61`** | **`42.07`** | **`84.78%`** | **`7.72`** | `22.91 / 32.59 / 39.77` |
| `4.0` | `16` | `1` | `147.98` | `42.06` | `40.34` | `83.60%` | `9.73` | `43.60` | `41.92` | `84.79%` | `8.10` | `22.90 / 32.73 / 39.90` |
| `8.0` | `0` | `1` | `148.00` | `41.94` | `40.27` | `82.68%` | `4.56` | `43.23` | `41.95` | `84.35%` | `4.82` | `23.10 / 31.82 / 41.06` |
| `8.0` | `12` | `1` | `148.04` | `42.07` | `40.31` | `82.69%` | `4.55` | `43.35` | `42.03` | `84.36%` | `4.81` | `23.05 / 32.11 / 40.94` |
| `8.0` | `16` | `1` | `148.00` | `42.05` | `40.39` | `82.68%` | `4.56` | `43.45` | `42.13` | `84.35%` | `4.82` | `23.01 / 32.19 / 41.00` |
| `4.0` | `12` | `0` | `148.01` | `42.13` | `40.39` | `83.59%` | `9.46` | `43.65` | `41.85` | `84.87%` | `8.75` | `22.88 / 32.60 / 40.49` |

---

## 5. Frozen Verification Gates (`OFFLOAD=1`, `int4_c64`, `spec=0`, 1 excluded warmup, 3-run median)

1. **Gate 1 — Exact Greedy Token Parity:** `128K` (`len=130,752`, `gen=128`) produces exact `hash128 = 30ea33c2d1a77a32` across all 3 runs (`tok_hash_match=YES`).
2. **Gate 2 — `128K` Decode Speedup & Smoothness (`d128` & `d256`):**
   - `d128`: med `>= 38.0 tok/s`, `ec_hit% >= 83.0%`, `promos/tok <= 12.0`.
   - `d256`: med `>= 40.0 tok/s`, `ec_hit% >= 84.0%`, `promos/tok <= 12.0`.
   - Smoothness: zero `t=63/127/191` stutter spikes and `max(step_ms[1..255]) <= 38.0 ms`.
3. **Gate 3 — Long Generation Stability (`128K`, `len=130,496`, `gen=512`):** Report `ec_hit%`, `promos/tok`, `tok/s` across `t=0..127 / 128..255 / 256..383 / 384..511`; zero hit-rate collapse or stale-pin decay.
4. **Gate 4 — Multi-Context & Cold Prefill Non-Regression:** `128K` cold prefill `<= 146.41 s`; `8K / 32K / 64K` (`gen=128`, 3-run median) decode `tok/s >= baseline` (within `±1.5%` noise floor).
5. **Gate 5 — Zero VRAM Regression:** Peak `DEVICE_LOCAL` at `128K` stays at `6,484.88 MiB (±2 MiB)`, `78` slots/layer (`3,120` total), `+65.12 MiB` under `kWddmHardCap`.
