# Spec: Parallelize 1-WG Serial Control Kernels (`QSA_Idx2`, `KV_Prom0`, `Softmax_TopK8`)

- **Branch:** `feat/control-kernels-wave32` (branched from `feat/moe-cache-decayed-lfu` / `28fbed7`)
- **Ticket Scope:** Ticket 1 from `DENSE_ROOFLINE_AUDIT.md` ONLY. Overhaul the three 1-WG serial control kernels for AMD Radeon RX 7600 (`gfx1102`, Wave32, 32 CUs / 64 SIMD32s, 64 KiB LDS/CU).
- **Target Files:**
  - `shaders/qsa_index.comp` (`mode = 2` + multi-WG `modes = 5, 6, 7`)
  - `shaders/kv_promote_int4_c64.comp` (`mode = 0`)
  - `shaders/softmax_topk8.comp`
  - `src/vk_model.cpp` (`CmdState` scratch buffer + multi-WG dispatch plumbing; `include/qwen4/vk_model.hpp` untouched)

---

## 1. Scope & Hard Constraints
- **Zero Quant/GEMV Changes:** Do NOT touch `Q5_K`, `Q6_K`, `HC_*`, or `QSA_DecInt4` in this ticket.
- **Zero VRAM Regression:** The multi-WG reduction scratch buffer `d_idx_topk_scratch_` for `QSA_Idx2` is allocated once and reused across all 10 QSA layers (`~0.26 MiB` at `128K`, strictly `<= 2 MiB`; peak `DEVICE_LOCAL` VRAM `<= 6,486.88 MiB`, keeping all `78` MoE expert slots/layer intact).
- **Exact Deterministic Tie-Breaking:** Top-512 (`QSA_Idx2`), hot-cache promotion plan (`KV_Prom0`), and Top-8 expert selection (`Softmax_TopK8`) preserve exact deterministic ordering so greedy token hashes remain bit-exact across `8K`, `32K`, and `128K`.

---

## 2. Kernel 1 — Multi-WG Wave32 `QSA_Idx2` (`shaders/qsa_index.comp`, `src/vk_model.cpp`)

### Diagnosed Bottleneck (`28fbed7`)
- `Dispatch(1, 1, 1)` (`1` WG, `96.9%` of RX 7600's 32 CUs idle) takes `0.4476 ms/tok` @ `32K` (and scales to `~1.1–1.8 ms/tok` @ `128K`) for `0.33 MiB` minimum traffic.
- Executes 5 global passes over `n_bid` (4× 8-bit radix histogram passes + 1 collect pass) with heavy LDS atomic contention on clustered exponent bytes (`shift = 24`), a serial `tid == 0` 256-bin scan per pass, and a 45-barrier LDS bitonic sort of 512 IDs.

### Wave32 Parallel Architecture
- **Short-Context Fast Path (`n_bid <= 2048`, i.e., `seq_len <= 8192`, plus batched prefill `n_tok > 1`):**
  - Keeps single-dispatch `mode = 2` (`Dispatch(n_tok, 1, 1)`) to avoid multi-pass barrier overhead at short context.
  - Upgrades `mode = 2` internally with: (a) subgroup zero-score coalescing, (b) parallel 128-thread Wave32 suffix scan replacing the `tid == 0` serial `while` loop, and (c) a **5-barrier Wave32 register-shuffle bitonic sort** (`subgroupShuffleXor` inside each 128-element Wave32 chunk) replacing the 45-barrier LDS sort.
- **Long-Context Multi-WG Wave32 Reduction (`n_tok == 1` and `n_bid > 2048`, i.e., `seq_len > 8192`):**
  - Reuses a single `d_idx_topk_scratch` buffer (`CmdState` PIMPL in `src/vk_model.cpp`, keeping `include/qwen4/vk_model.hpp` untouched) across all 10 QSA layers (passed via `QsaIndexPC::tail_snap_ptr`, preserving the exact `128 B` push-constant struct):
    - `g_hist[512]` (`2 KiB`): global 512-bin monotonic histogram covering `[2^-8 .. 2^8]` (`0.0039 .. 256.0`) with exact 18-bit bucket width (`score_bin_512(k)`), self-cleared on every Stage 2c.
    - `g_meta[4]` (`16 B`): `[0]=gt_cnt, [1]=eq_cnt, [2]=B_thr, [3]=above_bins`, self-cleared on every Stage 2c.
    - `g_gt[512]` (`2 KiB`): block IDs with `bin > B_thr` (`above_bins < 512`).
    - `g_eq_k[max_blocks]` + `g_eq_b[max_blocks]` (`256 KiB` @ `128K`, `64 KiB` @ `32K`): lossless `(order_key, block_id)` buffer for all blocks in `bin == B_thr`. Because capacity equals `max_blocks >= n_bid`, overflow is mathematically impossible even for all-tied inputs.
  - Dispatch count `G = min(64u, div_ceil(n_bid, 256u))` (`G = 32` @ `32K`, `G = 64` @ `128K`, matching RX 7600's 32 CUs):
    1. **Stage 2a (`mode = 5`, `Dispatch(G, 1, 1)`):** Partition `scores[0..n_bid-1]` across `G` WGs (`vec4` loads), coalesce `bin == 0` (`score < 2^-8`, including `0.0` and negatives) per subgroup, accumulate into LDS `s_hist[512]`, and atomically flush non-zero bins to `g_hist[512]`.
    2. **Stage 2b (`mode = 6`, `Dispatch(G, 1, 1)`):** Every WG loads `g_hist[512]` (`uvec4`/thread from L2) and runs a 1-barrier parallel Wave32 suffix scan to compute the identical `(B_thr, above_bins, bin_cnt)` (`WG 0, tid 0` records `g_meta[2..3]`). Each WG filters its `scores` slice in parallel, emitting `bin > B_thr` into `g_gt[]` and `bin == B_thr` into `(g_eq_k[], g_eq_b[])`.
    3. **Stage 2c (`mode = 7`, `Dispatch(1, 1, 1)`):** Reads `g_meta`, self-clears `g_hist[0..511]` and `g_meta[0..3]` for the next layer, copies `g_gt[0..above_bins-1]` into `s_sel[]`, and resolves `bin == B_thr` via:
       - Fast 4-barrier Wave32 bitonic top-`eq_budget` select when `bin_cnt <= 128` (zero radix passes).
       - 2× 9-bit (`512`-bin) VGPR-cached parallel suffix-scan radix refinement for `1 <= B_thr <= 510` (since 18 bits remain exact within each bin; falls back to 4× 8-bit exact radix when `B_thr == 0` or `511`), plus exact ascending-`b` tie-overflow selection when `s_eq_cnt > eq_budget`.
       - Finishes with the **5-barrier Wave32 register-shuffle bitonic sort** (`subgroupShuffleXor`) and emits sorted ascending `sel_blocks[0..511]`.

---

## 3. Kernel 2 — Wave32 Parallel `KV_Prom0` (`shaders/kv_promote_int4_c64.comp`)

### Diagnosed Bottleneck (`28fbed7`)
- `10` dispatches/tok take `0.1545 ms/tok` (`15.45 µs/dispatch`) for `0.05 MiB` total traffic.
- Root cause: (a) `tid == 0` serial `for (k = 0..n_miss)` `while (slot_gen[cursor] == cur_gen)` victim scan + eviction updates (`127/128` threads idle over ~40 misses/layer of dependent VRAM reads/writes), (b) contended LDS `atomicAdd`s for hit/miss counters in Phase 1, (c) redundant `sel.v[i-1]` global loads, and (d) 128-thread ReBAR reads of `meta`/`cmeta`.

### Wave32 Parallel Architecture (`mode = 0`, `128` threads = 4 Wave32s)
- **LDS Pin-Bitmap Replacement for `slot_last_gen` / `cslot_last_gen`:** Because `slot_last_gen` and `cslot_last_gen` are never read outside `kv_promote_int4_c64.comp` `mode == 0`, replacing per-hit global generation writes + `memoryBarrierBuffer()` + global victim generation scans with LDS bitmaps (`s_pinned[128]` covering 4,096 hot block slots, `s_cpinned[64]` covering 2,048 hot chunk slots) eliminates ~5,000 global R/W operations/token while preserving bit-identical victim selection. `src/vk_model.cpp` enforces these bitmap bounds with `QWEN4_KV_HOT_BLOCKS <= 4096`, `static_assert(kKvHotBlocks <= 4096u && kKvHotChunks <= 2048u)`, and runtime clamping.
- **Overlapped Probe & Zero-Atomic Deterministic Classification:** Clears `s_pinned`/`s_cpinned` in parallel with `uvec4` loads of `meta`, `cmeta`, `sel[tid*4..+3]`, and all 4 `block_slot` + deduplicated `chunk_slot` probes. After `barrier() #1`, hits set bits via `atomicOr(s_pinned[s >> 5], 1u << (s & 31))` and misses compact in exact ascending order via `subgroupExclusiveAdd` + 4-entry `s_sg_*[4]` prefix sums (zero global atomics).
- **128-Thread Parallel Clock Victim Scan & Eviction:**
  - When `n_miss > 0`, scans `s_pinned` in 128-slot parallel chunks from `cursor0`, assigns exact clock ranks via Wave32 `subgroupBallot` + `s_sg_bm[4]` prefix sum, overlaps `slot_block[s]` victim loads across all 128 threads, and updates `block_slot[old_b]`, `slot_block[s]`, `block_slot[b]`, and `b_miss[1+k]/[513+k]` in parallel (disjoint sets). The `rank == n_miss - 1` lane writes `meta` directly without an extra barrier.
  - Identical parallel scan for `n_cmiss > 0` (skipped completely when `n_cmiss == 0`).
- **Fusion Evaluation (`QSA_Idx2` Stage 2c + `KV_Prom0`):** Kept cleanly separated in `kv_promote_int4_c64.comp` to preserve `int8` vs `int4_c64` modularity, avoid bloating `qsa_index.comp`'s 121-VGPR budget and 128-byte push constants, and maintain isolated Gate 2 timestamp attribution.

---

## 4. Kernel 3 — Wave32 Parallel `Softmax_TopK8` (`shaders/softmax_topk8.comp`)

### Diagnosed Bottleneck (`28fbed7`)
- `40` dispatches/tok take `0.3204 ms/tok` (`8.01 µs/dispatch`) for `0.06 MiB` total traffic and sit on the critical path of `Grp_FfnTopkShDn` (exceeding `Q8_0_DownShExp` at `0.2865 ms`).
- Root cause: `local_size = (32, 4, 1)` (`128` threads) uses `4` full workgroup `barrier()`s and `1,536 B` LDS (`s_prob[256]`), loads `lg.v[i]` twice via scalar loads, idles `3/4` waves (`75%` of threads) during the 8-round top-k scan with dynamically indexed register arrays `p_loc[8]`/`top_i[8]`/`top_w[8]`, and stalls on sequential `cache_map -> host_bda` pointer chases.

### Wave32 Single-Wave Zero-Barrier Architecture (`local_size = (32, 1, 1)`)
- **Zero Barriers, Zero LDS (`0 B`):** A single Wave32 (`32` threads × `8` experts/lane = `256` experts) executes the entire softmax, top-8 extraction, pointer resolution, and optional `mixed_dev -> mixed_hc` copy without a single `barrier()` or `shared` variable.
- **Bit-Exact 0-ULP Single-Load Softmax in VGPRs:**
  - Lane `lane` issues 8 coalesced 128 B Wave32 loads in exact 4-subgroup strided layout (`e_s = s*32 + lane`, `s = 0..7`).
  - `r_max = subgroupMax(lmax)`, `exp(x - r_max)`, and 4-subgroup sum `((subgroupAdd(p0+p4) + subgroupAdd(p1+p5)) + (subgroupAdd(p2+p6) + subgroupAdd(p3+p7)))` reproduce the original 4-wave FP32 reduction tree bit-for-bit (`0` ULP drift).
- **Branchless 8-Way `find_local_best` + Scalar-Ballot Top-8:**
  - Each lane maintains its local best `(cur_p, cur_e)` via a branchless 7-comparator tree (`e0 < e1 < ... < e7` guarantees smallest-`e` tie-break locally).
  - For `k = 0..k_used-1`: `gmax = subgroupMax(cur_p)`, `tie = subgroupBallot(cur_p == gmax).x`; fast scalar `subgroupBroadcast(cur_e, findLSB(tie))` when `tie != 0u && (tie & (tie - 1)) == 0`, `subgroupMin` fallback when `tie != 0u`, and deterministic in-bounds fallback (`best_e = min(k, n_expert - 1)`, `best_p = 0.0`) when `tie == 0u` (all-`NaN` probs) so `findLSB(0)` UB / OOB reads cannot occur. Only the winning lane masks its winner and recomputes `find_local_best`, while lane `k` captures `(my_eid, my_raw_w)` directly.
- **Push-Constant Strides & Early PCIe Write:**
  - Emits `chosen_out` (`hc_chosen_experts_`) immediately after top-8 selection.
  - Passes `gate_stride_u32` and `up_stride_u32` directly in `SoftmaxTopK8PC` (`112 B`), eliminating 40 cold ReBAR `LayerCacheMeta` loads per token when `slot_bda_ptr != 0` (preserving exact fallback when `gate_stride_u32 == 0`). Loads `HostExpertBda` strictly on misses (`!is_hit`) to avoid cold DRAM traffic on the ~85% hit path.

---

## 5. Frozen Verification Gates (`int4_c64`, `OFFLOAD=1`, `spec=0`, 1 excluded warmup, 3-run median)

1. **Gate 1 — Exact Greedy Token-Hash Parity (`3/3` runs):**
   - `32K` (`len=32,512` / `32,624`, `gen=256`): exact match vs. `28fbed7` (`daf6bee8f68a8e5c` at `len=32,512`).
   - `128K` (`len=130,752`, `gen=256`): exact `hash128 = 30ea33c2d1a77a32`, `hash256 = 00bf6711c2409ee9`.
   - `8K` (`len=8,048`, `gen=128`): exact match vs. `28fbed7` (`f9c91e5a17c2d2e4`).
2. **Gate 2 — Isolated Kernel Timestamp Gains (`32K` & `128K`, 32 timed decode tokens, median):**
   - `QSA_Idx2` @ `32K <= 0.12 ms/tok` and @ `128K <= 0.30 ms/tok`.
   - `KV_Prom0 <= 0.05 ms/tok`.
   - `Softmax_TopK8 <= 0.12 ms/tok` (and report `Grp_FfnTopkShDn` wall time).
3. **Gate 3 — End-to-End Wall Decode Speedup (`128K` & `32K`, 3-run median, unprofiled):**
   - `128K d256 med >= 45.5 tok/s` (`>= 0.9 ms/tok` real unprofiled wall savings over `43.61 tok/s`).
   - `128K d128 med >= 44.0 tok/s` (over `42.19 tok/s`).
   - `32K` & `8K`: non-regression (`>= 28fbed7` med `tok/s`).
4. **Gate 4 — Zero VRAM & Prefill Regression:**
   - Peak `DEVICE_LOCAL` VRAM @ `128K <= 6,486.88 MiB`, strictly `78` slots/layer preserved.
   - `128K` cold prefill within `±1%` of `28fbed7` (`~147.8 s`).
5. **Gate 5 — `int8-g8` & `spec=1` Smoke Check (`8K`):**
   - `int8-g8` (`OFFLOAD=1`) and `spec=1` (`K=4`, `gen=32`) run cleanly with zero validation/runtime errors or hash mismatch.
