# Autoresearch Experiment Record

This document records all **25 experiments** (12 kept, 12 discarded, 1 crashed) from the optimization campaign on `nvblink` serving **Muse 1.5 Glimmer 30B + DFlash-2** across a heterogeneous 4-GPU workstation, including detailed postmortems of every unkept experiment and why it didn't work out.

---

## Experimental Setup

### Hardware (`CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **GPU 0**: RTX 4000 Ada 20 GB (`sm_89`, 48 SMs, 335 GB/s, no P2P)
- **GPU 1**: RTX PRO 5000 Blackwell 48 GB (`sm_120`, 110 SMs, 1,238 GB/s, PCIe Gen5 P2P with GPU 3)
- **GPU 2**: RTX A4000 16 GB (`sm_86`, 48 SMs, 406 GB/s, no P2P)
- **GPU 3**: RTX PRO 5000 Blackwell 48 GB (`sm_120`, 110 SMs, 1,238 GB/s, PCIe Gen5 P2P with GPU 1)
- **Host**: AMD Threadripper PRO 9985WX (128 threads), 122 GiB RAM, Optane SSD (`/mnt/optane/kv`)

### Benchmark & Correctness Gates
- **Workload**: `bench/bench_agents_89.py` — **45 concurrent coding agents × 3 turns = 135 turns** drawn from real multi-turn terminal-bench traces (`2K–70K` prompt tokens, 94.9–99.8% multi-turn prefix overlap), `max_completion_tokens=256`, `temperature=1.0`, `top_p=0.95`, `top_k=64`, seeded per `(agent, turn)`, `stagger=20ms`, `think_pause=100ms`, targeting `nvblink-serve` with its own defaults.
- **Primary metric**: `turns_per_min` (higher is better).
- **Hard integrity gates**: `0` failed requests, `135/135` succeeded, `completion_tokens >= 15,000`, `turn2_cache_hit_pct >= 70%`, `valid_tool_call_pct >= 85%` (every run hit `100.0%`), `gpu_blocks_active_after == 0`.
- **Correctness checks after every run**: `pytest tests/ -q`, all 4 C++ unit tests (`test_kv_cache`, `test_disk_kv`, `test_server_ipc`, `test_sampling_math`), plus whenever `engine/src/*` changed: `--verify-ref bench/reference_outputs.json --speculative dflash2` on both **Blackwell TP1** (`--devices 1`) and **Ada+A4000 TP2** (`--devices 0,2`), and 29K 3/3 needle-in-a-haystack verification (`bench/check_needle_32k.py 1`).

---

## Complete 25-Run Ledger

| # | Status | Commit | `turns/min` | Wall | Uncached Prefill | Out Tok/s | TTFT p50 | Accept | Summary |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | **KEEP** | `1f43540` | **19.34** | 418.9s | 3,204/s | 51.9/s | 48.3s | 5.29 | Baseline: default `1\|3\|0,2`, FP16 KV, BF16 dequant prefill, Turn1-only DFlash-2 |
| 2 | **KEEP** | `0b0abfa` | **26.31** (+36.1%) | 307.8s | 4,040/s | 71.8/s | 34.2s | 5.10 | `BQ=8/4/1` double-buffered `cp.async` page-hoisted FlashAttention-2 + disable live cuBLASLt autotune |
| 3 | **KEEP** | `a05d2fd` | **27.94** (+44.5%) | 289.9s | 4,581/s | 74.6/s | 19.2s | 5.58 | Native SM120 W4A4 `mma_nvfp4_m16n8k64` prefill GEMM + single-pass M33–64 W4A16 verify |
| 4 | **KEEP** | `557607d` | **43.85** (+126.8%) | 184.7s | 6,219/s | 117.9/s | 11.3s | 5.11 | Calibrated hetero router priors, fix `obs_prefill_rate` EMA bug, `soft_prompt_cap=20K` on `gpu-0,2`, warm-prefix hysteresis, Blackwell `prefill_chunk=4096` |
| 5 | **KEEP** | `b769932` | **45.29** (+134.2%) | 178.9s | 6,423/s | 123.0/s | 15.0s | 5.56 | Multi-turn DFlash-2 prefix-cache continuity (vectorized target+draft ring snapshot), batched ingest, SM120 `df_group=12` |
| 6 | discard | `58f65cc` | 43.68 (−3.6%) | 185.5s | 6,194/s | 122.0/s | 16.7s | 5.41 | FP8 E4M3 global KV unpacked in software to FP16 MMA + `BQ=16` global chunks |
| 7 | **KEEP** | `743d47c` | **66.88** (+245.8%) | 121.1s | 9,485/s | 178.8/s | 10.5s | 5.63 | Bank-free XOR-swizzled `BK=32` K/V ping-pong `cp.async` FlashAttention-2 + branchless interior masking + `exp2f` |
| 8 | **KEEP** | `bc934be` | **78.29** (+304.9%) | 103.5s | 11,104/s | 215.1/s | 10.2s | 5.46 | SM120 NVFP4 GEMM v2 (3-stage `BK=128`, bank-free XOR swizzle, halved B `ldmatrix`, serpentine L2, coalesced SMEM epilogue, `64×64` small-M) |
| 9 | discard | `30fccf2` | 76.65 (−2.1%) | 105.7s | 10,870/s | 207.0/s | 10.6s | 4.63 | DFlash-2 Draft Turbo (GQA-4 TC FlashAttn + vectorized top-16 + per-batch CUDA graphs) — hit `top64_kernel` bug |
| 10 | discard | `02b055d` | 76.90 (−1.8%) | 105.3s | 10,958/s | 211.8/s | 12.0s | 5.37 | Revisit #9: fix `top64_kernel` warp-vs-CTA pop bug — restored accept, masked by prefill/makespan floor *(later kept in #15)* |
| 11 | discard | `19a3147` | 58.78 (−24.9%) | 137.8s | 8,640/s | 159.5/s | 8.6s | 5.10 | Meta QAT INT4-g256 W4A8 backend for Ada+Ampere `gpu-0,2` — unscaled `pw=0.56` caused 45s `gpu-0,2` straggler tail |
| 12 | discard | `ded78bd` | 78.21 (−0.1%) | 103.6s | 11,290/s | 211.0/s | 10.3s | 5.29 | Revisit #11: calibrated INT4 priors (`pw=0.25, dw=0.54, cap=24K`) — exposed warm-continuation `soft_prompt_cap` eviction bug |
| 13 | discard | `26c2cd4` | 76.10 (−2.8%) | 106.4s | 10,825/s | 208.0/s | 11.6s | 5.23 | Revisit #12: gate `soft_prompt_cap` on `!is_warm_here` — masked by Blackwell `~102s` makespan floor *(later kept in #15)* |
| 14 | discard | `5159ada` | 77.97 (−0.4%) | 103.9s | 11,177/s | 207.1/s | 10.8s | 5.61 | SM120 NVFP4 GEMM v3 (`128×128 BK=256 STAGES=2 512T`, +10% GEMM TFLOPS) — masked by `gpu-0,2` `~103s` makespan floor *(later kept in #15)* |
| 15 | **KEEP** | `df1307d` | **86.76** (+348.7%) | 93.4s | 12,342/s | 238.8/s | 8.7s | 5.24 | Combined All-Replica Turbo (`#10` + `#13` + `#14`): broke all-replica `~103s` floor simultaneously |
| 16 | discard | `123c446` | 82.82 (−4.6%) | 97.8s | 11,745/s | 229.4/s | 1.8s | 5.27 | SRPT prefill + `num_logits=0` + INT4 `max_df_group=8` + drop `plain_group` overflow + `3×` decode burst |
| 17 | discard | `66f394d` | 84.46 (−2.7%) | 95.9s | 11,978/s | 233.6/s | 1.7s | 5.33 | Revisit #16: Warm-First + Cold-FIFO prefill + `num_logits=0` + INT4 `max_df_group=8` + drop `plain_group` + `3×` burst |
| 18 | discard | `faedca4` | 84.92 (−2.1%) | 95.4s | 12,044/s | 231.8/s | 13.0s | 5.04 | Revisit #17: FIFO + 1-decode-per-chunk + `num_logits=0` + INT4 `max_df_group=8` + drop `plain_group` overflow |
| 19 | **KEEP** | `d99d9f4` | **102.63** (+430.7%) | 78.9s | 14,555/s | 270.7/s | 7.8s | 5.36 | **CUDA 13.5 cuBLASLt native SM120 NVFP4 GEMM** (`VEC16_UE4M3`, 128×4 swizzled scales, device alpha/beta, CUDA-Graph safe, 1,039–1,064 TFLOPS) + `gpu-0,2` prior recalibration |
| 20 | **CRASH** | `6acb571` | 0 (crash) | — | — | — | — | — | Native pre-transposed scale-free FP8 E4M3 KV + `BK=64` FP8 TC FlashAttention-2 — crashed on unaligned Turn-2 `chunk.start_pos % 16 != 0` |
| 21 | **KEEP** | `b7776f1` | **107.10** (+453.8%) | 75.6s | 15,460/s | 303.0/s | 7.3s | 5.20 | Revisit #20: arbitrary `chunk.start_pos` prefix copy + fix `BQ=8` double-buffer warp race in `attn_tensor_fp8_kv` + `gpu-0,2` rebalance |
| 22 | **KEEP** | `5a6da66` | **111.98** (+479.0%) | 72.3s | 16,033/s | 311.8/s | 5.9s | 5.17 | Zero-copy elementwise-to-NVFP4 fusion (`swiglu→NVFP4`, `post_attn/pre_ff→NVFP4` with static `input_scale`, pre-amax `qkvg`/`o_proj`), single-pass register-cached norms, inter-layer `post_ff/pre_attn` fusion, intermediate `num_logits=0` |
| 23 | **KEEP** | `71ce634` | **117.21** (+506.1%) | **69.1s** | **16,962/s** | **320.0/s** | **6.5s** | **6.05** | **Lossless Zero Entropy Speculative Decoding (`arXiv:2612.25280` Algorithm 1, $\beta=0.25$)** — fixed exponential-race sampling, 16-node best-first tree in `selector_kernel`, CUDA-Graph-safe FP8+FP16 tree attention & accepted-path KV commit |
| 24 | discard | `04403b2` | 99.33 (−15.3%) | 81.5s | 14,501/s | 274.7/s | 7.9s | 5.86 | Revisit #18: INT4 `max_df_group=8` (keeping `plain_group`) + `gpu-0,2` `pw=0.256, cap=25600` |
| 25 | discard | `6ae3d6a` | 98.56 (−15.9%) | 82.2s | 14,027/s | 272.3/s | 9.3s | 5.71 | Revisit #24: isolate INT4 `max_df_group=8` alone with `#23`'s balanced `serve.py` weights |

---

## Why Unkept Experiments Didn't Work Out

### 1. Run #6 — Software-Unpacked FP8 Global KV (`45.29 → 43.68 turns/min`, −3.6%)
- **Idea**: Compress the 13 global layers' KV cache to FP8 E4M3 with per-token-head FP16 scales (`216 KiB/block`, 2× smaller) and unpack to FP16 registers inside the FP16 Tensor Core attention kernel, plus widen global prefill to `BQ=16`.
- **Why it failed**: Muse 1.5 Glimmer has only **2 KV heads** (`GQA 32Q / 2KV`), so even at 32K–64K context its FP16 global KV footprint (`13 × 2 × 2 × 128 × 2 B = 13.3 KiB/tok`, ~425 MB at 32K, only ~33 MB per layer) fits comfortably inside Blackwell's 96 MB L2 cache across 16Q-sharing tiles. Paying extra ALU instructions to unpack E4M3→FP16 and rescale per token on every K/V tile slowed down a compute- and SMEM-bound attention kernel more than halving HBM bytes saved.
- **What it led to**: Profiling Run #6 with `nsys` revealed the real attention bottlenecks — 8-way SMEM bank conflicts and `BK=16` (`#7`, **+47.7%** in one shot!) — and established the rule: *only use 8-bit KV with native FP8 Tensor Cores (`mma.m16n8k32.f32.e4m3`) and zero inner-loop conversion/unpack overhead*, which later paid off cleanly in **Run #21**.

### 2. Runs #9 & #10 — DFlash-2 Draft Turbo (`78.29 → 76.65 / 76.90 turns/min`)
- **Idea**: Replace the naive 1-warp-per-head DFlash-2 draft attention (`~4.8 ms/step` at `B=1`, `~20 ms` at `B=12`) with GQA-4 × 16-row Tensor Core FlashAttention, vectorized single-pass top-16 selection, fused QKV prep, packed pinned D2H, and per-batch CUDA Graphs.
- **Why #9 failed (subtle bug)**: `top64_kernel` had a 1-line bug: it incremented `++head` on each warp's local winner (`if (local_id == ci)`) instead of only the CTA-wide global winner (`best_id`). At `k=0` it silently popped all 16 warp winners at once, dropping 15 of the true top-16 candidates! Greedy top-1 parity still passed (`k=0` was right), but stochastic `T=1.0` `mean_accept_len` crashed from `5.46 → 4.63`.
- **Why #10 still didn't beat #8 alone**: Fixing `best_id` restored `mean_accept_len = 5.38` and improved single-stream 29K decode by `+11%` (`211 → 234 tok/s`), yet cluster `turns_per_min` stayed at `76.90` (within noise of `78.29`). At that stage, prefill was ~77% of wall time and all three replicas were tied at `~103s` — shaving ~3–4s off decode alone was inside Turn-0 routing variance.
- **Outcome**: Saved and combined in **Run #15**, where it contributed strongly to breaking the `103s` wall floor (`78.29 → 86.76`).

### 3. Runs #11, #12, #13, #14 — The Heterogeneous Makespan Floor (`58.78–78.21 turns/min`)
These four runs exposed a fundamental lesson about optimizing a **balanced heterogeneous multi-replica pool**: when wall-clock time is $\max(T_{\text{gpu-1}}, T_{\text{gpu-3}}, T_{\text{gpu-0,2}})$ and all three replicas are balanced at `~103s`, accelerating *only* one architecture often shows **~0% cluster improvement** until you accelerate the other replicas too!
- **Why #11 regressed sharply (`58.78`, `137.8s`)**: Implementing Meta's QAT INT4-g256 W4A8 backend (`mma.m16n8k32.s8` + `GEMV-MMA` + `__dp4a` + `0.57` Ada/A4000 split) genuinely boosted `gpu-0,2` prefill by `+21.5%` and decode by `+53%`, cutting both Blackwells down to `~92s`. However, forgetting that `serve.py` multiplies `pw` by `2` for `tp == 2` gave `gpu-0,2` an effective `pw = 0.56` instead of `0.25`, dumping 198K uncached tokens onto `gpu-0,2` and creating a **45-second solo straggler tail**.
- **Why #12 tied (`78.21`)**: Recalibrating `pw=0.250, dw=0.540, cap=24K` eliminated the straggler and hit a record `11,444 tok/s` uncached prefill, but revealed a general router bug: `soft_prompt_cap` penalized *warm* Turn 2+ continuations once total prompt length grew past `24K`, evicting a warm agent off `gpu-0,2` and forcing ~20K wasted cold re-prefill tokens (`+3.3s`).
- **Why #13 still couldn't beat #8 (`76.10`)**: Gating `soft_prompt_cap` on `not is_warm_here` fixed the warm-eviction bug, but `gpu-0,2` only represented ~11% of total cluster compute; both Blackwells still took `~102s`, capping cluster wall time.
- **Why #14 also tied (`77.97`)**: Pivoting to the 89% Blackwell compute share with SM120 NVFP4 GEMM v3 (`BK=256, STAGES=2, 512T`: `+10%` GEMM TFLOPS, 29K prefill `6,873 → 7,342 tok/s`) cut Blackwell time by ~7s — only for NVFP4 `gpu-0,2` (reverted after `#13`) to hold the exact same `~103s` makespan floor!
  - *Microbenchmark dead ends pruned during `#8` and `#14`*: `STAGES=4, BK=64` hit only `414 TFLOPS` (vs `584–613` for `BK=128/256`); a `128×256` output tile hit `506–533 TFLOPS` due to register pressure; and a 40 KiB SMEM single-read activation quantizer hurt occupancy (`-3.2%`).
- **Outcome**: Combining `#10` (DFlash-2 Draft Turbo) + `#13` (INT4 W4A8 + warm-home fix) + `#14` (SM120 GEMM v3) in **Run #15** accelerated *all three replicas simultaneously*, immediately jumping `78.29 → 86.76 turns/min` (`103.5s → 93.4s`).

### 4. Runs #16, #17, #18 — Scheduler Heuristics & Decode Bursting (`86.76 → 82.82 / 84.46 / 84.92`)
- **Idea**: Attack the `~15s` tail decode phase in Run #15 by reordering prefills (SRPT in `#16`, Warm-First + Cold-FIFO in `#17`), bursting `3×` decode steps per prefill chunk, skipping intermediate prefill `lm_head` (`num_logits=0`), raising INT4 `max_df_group=8`, and stopping `draft_ready` overflow from falling back to 1-tok/step `plain_group`.
- **Why #16 failed (`82.82`)**: SRPT dramatically cut median TTFT (`8.7s → 1.8s`), **but starved the longest 69.8K Turn-1 prompt** until `t = 88.7s`, creating a `+9s` solo straggler tail across its Turns 1–3.
- **Why #17 failed (`84.46`)**: Switching to Warm-First + Cold-FIFO cured giant-prompt starvation (`ttft_p50 = 1.7s`), but **`3×` decode bursts** interleaved between prefill chunks still delayed the final Turn-1 prefill by `+12s` (`74.8s → 86.5s`) while decoding at sub-full batch efficiency.
- **Why #18 failed (`84.92`)**: Stripping out SRPT and `3×` bursts left three changes (`num_logits=0`, INT4 `max_df_group=8`, and refusing `plain_group` to `draft_ready` overflow). Refusing `plain_group` to overflow requests stalled agents 13–17 on `gpu-1` (`ttft_p50` jumped `8.7s → 13.0s`), and INT4 `max_df_group=8` hurt non-P2P `gpu-0,2` (later isolated in `#25`).
- **Outcome**: Only the genuinely zero-downside piece — skipping intermediate prefill `lm_head` (`num_logits=0`) — was kept cleanly in **Run #22**.

### 5. Run #20 — Native FP8 KV Cache Crash & Warp Race (`CRASH`)
- **Idea**: Store pre-converted, pre-transposed scale-free E4M3 KV directly in `global_pool` + `local_ring` + `chunk` and run double-buffered `cp.async.cg.16` `BK=64` FP8 Tensor Core (`mma.m16n8k32.f32.e4m3`) FlashAttention-2 on `sm_89+` replicas (`2.00×` FP16 MMA peak).
- **Why it crashed**: Single-turn 29K smoke tests started at `chunk.start_pos = 0` (`% 16 == 0`) and hit `10,394 tok/s` (`3/3` needles, `128/128` parity). In live multi-turn serving, however, the prefix cache restores checkpoints at arbitrary `matched_tokens` (`chunk.start_pos % 16 != 0`), hitting an explicit `throw` on the very first Turn-2 cache hit at `t = 46.5s` (while running `+27%` ahead of `#19`!).
- **Second hidden bug caught during recovery**: Writing a dedicated unaligned-`start_pos` GPU unit test also caught a subtle **`BQ=8` inter-warp double-buffer race** in `attn_tensor_fp8_kv` (`cos = 0.9945` at `BQ=8` vs `0.9989` at `BQ=1`): the main loop flipped `cur ^= 1` without a trailing `attn_barrier<BQ>()`, letting fast warps start `cp.async` into `sk[old_cur]`/`sv[old_cur]` while slower warps were still finishing `PV`.
- **Outcome**: Copying the `0..lead-1` prefix from `local_ring` into block 0 of `chunk.v` + adding `if (next < hi) attn_barrier<BQ>()` before `cur ^= 1` fixed both bugs (`cos >= 0.9987`, bit-exact `commit_diff = 0`), turning `#20` into **Run #21 (`107.10 turns/min`, `1.80×` faster attention)**.

### 6. Runs #24 & #25 — Raising INT4 `max_df_group` 4 → 8 on Non-P2P `gpu-0,2` (`117.21 → 99.33 / 98.56`)
- **Idea**: After Zero Entropy Speculative Decoding (`#23`) lifted `gpu-0,2` `mean_accept_len` to `7.90 tok/step`, `max_df_group=4` capped `gpu-0,2` to 4 concurrent speculative decoders while downgrading additional active requests to 1-tok/step `plain_group`. Raising INT4 `max_df_group` to `8` (`T=128 <= 192`, still CUDA-Graph captured) should double speculative decode batching.
- **Why #24 failed (`99.33`, `81.5s`)**: Initially looked confounded by also raising `cap=25600, pw=0.256`, which pushed `123.3K` uncached tokens onto `gpu-0,2` (`+17s` straggler tail while both Blackwells finished in `~64s`).
- **Why #25 proved `max_df_group=8` itself hurt (`98.56`, `82.2s`)**: Isolating `max_df_group=8` alone with `#23`'s exact balanced router weights STILL regressed (`gpu-0,2 obs_dec` dropped `66.3 → 44.9 tok/s`, `obs_pre` dropped `1,929 → 1,787 tok/s`). On **non-P2P mapped-pinned-host TP2**, raising `df_group` from `4 → 8` (`T=64 → T=128`) had two compounding penalties:
  1. Doubled mapped-host AllReduce payload (`852 KB → 1.70 MB` × 104 AllReduces = `177 MB` per decode step over PCIe host RAM).
  2. Pushed `M=64 → M=128` off the bandwidth-optimal `int4_w4a8_gemv_mma_kernel<64>` (`358 GB/s`) onto the higher-latency `int4_w4a8_gemm_kernel<64,128>`, stretching every decode step interleaved between 2K prefill chunks and delaying Turn-1/2 prefills on `gpu-0,2`.
- **Outcome**: Reverted cleanly to `71ce634` (`max_df_group=4` on non-SM120 TP2, `12` on SM120).

---

## Profile-Driven Breakdown on 29K Blackwell (`nsys`)

Tracking single-stream 28,897-token prefill + 128-token decode on RTX PRO 5000 Blackwell (`bench/check_needle_32k.py 1`, `3/3` needles, `128/128` golden prefix parity):

| Milestone | 29K Prefill | 29K Decode | Total Wall | Top GPU Bottleneck (`nsys`) |
|---|---:|---:|---:|---|
| Baseline (`1f43540`) | ~2,385 tok/s | ~249 tok/s | ~16.4s | BF16 dequant GEMM + `BQ=1` global attention |
| Iter #7 (`743d47c`) | 5,925 tok/s | 211 tok/s | 5.4s | Custom SM120 NVFP4 GEMM (72.8% of GPU time) |
| Iter #15 (`df1307d`) | 7,342 tok/s | 260 tok/s | 4.44s | Custom SM120 GEMM v3 (68.0%, 605 TFLOPS) |
| Iter #19 (`d99d9f4`) | 9,245 tok/s | 268 tok/s | 3.65s | `cublasLt` NVFP4 at 99% peak (`1,820 ms`, 58.1%); FP16 `attn_tensor` (`905 ms`, 28.9%) |
| Iter #21 (`b7776f1`) | 10,417 tok/s | 275 tok/s | 3.26s | `cublasLt` NVFP4 (`1,837 ms`, 66.8%); FP8 `attn_tensor` (`502 ms`, 18.3%); elementwise+quant (`288 ms`, 10.5%) |
| **Iter #22–23 (`71ce634`)** | **10,851–10,988 tok/s** | **304–307 tok/s** | **3.06–3.09s** | `cublasLt` NVFP4 (~72%, 99% silicon peak) + FP8 FlashAttn (~20%) — near hardware ceiling |

---

## Permanent Multi-GPU Topology Comparison (`71ce634`)

Apples-to-apples comparison on the exact same 45-agent × 3-turn = 135-turn mixed TB2.1 workload (all runs: `0` failed requests, `100.0%` valid tool calls, `0` CPU/disk block restores):

| Topology | GPUs Used | `turns/min` | Wall | Uncached Prefill | Out Tok/s | TTFT p50 / p99 | Accept | Scaling vs 1× B5000 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1× Blackwell TP1** (`--replicas 1`) | 1× B5000 | **57.20** | 141.6s | 8,112/s | 157.0/s | 15.1s / 129.1s | 5.76 | 1.00× |
| **Blackwell TP2 + Ada/A4000 TP2** (`1,3\|0,2`) | 4 GPUs (2 replicas) | **73.26** | 110.6s | 10,389/s | 204.4/s | 15.0s / 88.4s | 6.04 | 1.28× |
| **2× Blackwell DP** (`--replicas "1\|3"`) | 2× B5000 | **111.09** | 72.9s | 15,756/s | 299.8/s | 9.0s / 54.0s | 5.80 | 1.94× |
| **4-GPU Hetero Auto** (`1\|3\|0,2`) | **All 4 GPUs (3 replicas)** | **117.21** *(repeat: 117.04)* | **69.1s** *(69.2s)* | **16,962/s** *(16,741)* | **320.0/s** *(311.8)* | **6.5s / 49.3s** | **6.05** | **2.05×** |

### Key Takeaways
1. **Independent DP beats PCIe TP2 for concurrent coding agents (+52%)**: `1|3` (`111.09 turns/min`) vastly outperforms `1,3|0,2` (`73.26 turns/min`) because speculative verification behaves like a narrow prefill whose 104 AllReduces per step add communication tax without doubling aggregate throughput.
2. **Older heterogeneous cards earn their keep when given the right quantization and prompt cap**: Running Meta's QAT INT4-g256 W4A8 natively on Ada + A4000 (`0,2`) with a `22.5K` cold-prompt cap and warm-home stickiness adds **+5.5% net throughput** (`2.05×` single Blackwell) and cuts **median TTFT by 28%** (`9.0s → 6.5s`) by draining 13–14 short/mid-context agents at `7.9–8.2 tok/step` Zero Entropy acceptance while both Blackwells focus on 30K–70K prompts.
3. **Never evaluate a single-replica kernel change without checking makespan balance**: On a balanced heterogeneous pool, speeding up only one GPU family can look like a `0%` tie (`#12–#14`) until paired with matching gains or router rebalancing across the remaining replicas (`#4`, `#15`, `#19`, `#21`).
4. **Lossless Zero Entropy Speculative Decoding (`arXiv:2612.25280`) is a pure free lunch for stochastic DFlash-2**: Reusing the exact fixed exponential-race randomness inside `selector_kernel` required zero extra drafter passes, remained 100% CUDA-Graph capturable on both FP8 and FP16 KV paths, and lifted stochastic `mean_accept_len` from `5.17 → 6.05` (`+17.1%`) with mathematically exact target sampling.
