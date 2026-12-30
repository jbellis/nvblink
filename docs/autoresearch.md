# Autoresearch Experiment Record

This document records all **60 experiments** across four optimization campaigns on `nvblink` serving **Muse 1.5 Glimmer 30B + DFlash-2**, including detailed postmortems of every unkept experiment and why it didn't work out:

- **Campaign 1 (25 experiments: 12 kept, 12 discarded, 1 crashed)** — kernel, quantization, KV, router, and lossless Zero Entropy Speculative Decoding optimization (`19.34 → 117.21 turns/min` on 4 GPUs).
- **Campaign 2 (13 experiments: 5 kept incl. baseline, 8 discarded)** — systematic evaluation of serving, caching, and scheduling ideas audited from Meta's `muse-inference` (`100.35` baseline → `134.24` peak / `127.70` 4-run median `turns/min`, median TTFT `6.64s → 2.12s` on 4 GPUs).
- **Campaign 3 (13 experiments: 7 kept incl. baseline, 5 discarded, 1 crashed)** — phase-accounted, oracle-guided systems & kernel optimization (`125.98` 3-run median baseline → **`137.46` 3-run confirmation median / `135.00` 6-run median / `143.81` peak `turns/min` (`56.3s` wall)**, warm Turn-1+ p90 TTFT **`10.59s → 2.61–4.38s`**, single-Blackwell **`65.10 → 71.09 turns/min`**).
- **Campaign 4 (9 experiments: 3 shipped wins incl. baseline + 6 evaluated/discarded)** — single-Blackwell (`1× B5000`) dual-workload optimization informed by an architectural audit of `Infernix` (**45-agent saturated:** `70.13 → 72.62` 3-run median / **`73.84`** peak `turns/min`, decode `-25.0%`; **12-agent interactive:** `55.59 → 61.87` 3-run median `turns/min` [`+11.3%`], decode `-28.2%`, warm TTFT p50 `0.70s → 0.52s`, ITL `11.01 → 8.75 ms`; **29K needle prefill:** `11,028 → 11,613 tok/s`).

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

## Campaign 1 — Complete 25-Run Ledger (v0 Port → `71ce634`)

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

## Campaign 2 — Evaluating `muse-inference` Ideas in `nvblink` (13 Runs, `4b1e226` → `1c1ee1e`)

After benchmarking Meta's `muse-inference 0.1.0rc5` (`26.05 turns/min` on 2× B5000), we audited `muse-inference`'s serving architecture for ideas `nvblink` did not yet exploit and ran a dedicated 13-experiment autoresearch campaign in an isolated worktree (`autoresearch-mi-ideas`, branched from `4b1e226`) using the exact same 45-agent × 3-turn TB2.1 workload and dual-architecture parity + 29K needle gates.

### Pre-Screened `muse-inference` Ideas (Skipped with Measurements)
1. **4-bit global KV (`q4_gs32_zpf16`)**: Pre-screened out. With FP8 global KV, each Blackwell replica had 76–88% free GPU KV blocks (`>1.5M` free tokens), and Glimmer's 2 KV heads already fit in Blackwell's 96 MB L2 cache; software unpacking regressed attention in Campaign 1 Run #6 (`-3.6%`).
2. **Growable/compactable local KV columns**: Pre-screened out. Static FP8 sliding rings occupy only `39.6 MiB/slot` (`1.27 GB` for 32 slots out of `48 GB` VRAM).
3. **Stateful delta-token session API (`session_id`) / Jinja render caching**: Pre-screened out. Profiling Python Jinja rendering + Rust tokenization across all 135 turns measured `0.343s` render + `0.135s` tokenize = `0.478s` total (`<0.7%` of wall time) and already ran off the event loop via `asyncio.to_thread`.

### Campaign 2 Complete 13-Run Ledger

| # | Status | Commit | `turns/min` | Wall | Uncached Prefill | Out Tok/s | TTFT p50 | Cache Hit | Accept | Summary |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **KEEP** | `4b1e226` | **100.35** | 80.7s | 14,268/s | 268.5/s | 6.64s | 63.9% | 6.04 | Campaign 2 baseline (`master 4b1e226`): `0%` Turn-0 cache hit + 17s `gpu-0,2` `plain_group` straggler tail (`63.7s` Blackwells vs `80.7s` `gpu-0,2`) |
| 2 | **KEEP** | `266bf10` | **112.70** (+12.3%) | 71.9s | 15,251/s | 315.5/s | 7.19s | 65.7% | 6.06 | **m-i Idea #3**: Shared `<\|eot\|>` (`200008`) 32-aligned system-prompt boundary checkpoint + `--prefix-checkpoint-interval=8192` + lazy `pos==0` prefix upgrade + `draft_valid_from` guard (+55.6K cached Turn-0 tokens) |
| 3 | **KEEP** | `aa13ab4` | **123.29** (+22.9%) | 65.7s | 16,807/s | 339.0/s | 7.07s | 65.4% | 4.76 | **m-i Idea #2**: Shared verify-row budget (`--dflash-max-verify-rows`, `192` SM120 / `64` INT4) + uniform quantized draft widths `{16, 8, 4}` + fair rotation + sliced DFlash-2 `lm_head`/`top64`/`selector` (`stride_s ∈ {3, 7, 15}`). Eliminated `gpu-0,2` `plain_group` starvation |
| 4 | **KEEP** | `5ba7efa` | **126.37** (+25.9%) | 64.1s | 17,409/s | 334.2/s | 5.44s | 65.0% | 4.77 | **m-i Idea #3 refinement**: Protect `shared_prefix` checkpoints from `mark_superseded_lineage` + default `prefix_checkpoint_interval=0` (opt-in CLI like `muse-inference`, removing ~70 unused `dflash2_ingest(2048)` + 84 MB sync D2H copies) |
| 5 | **KEEP** | `977f809` | **134.24** (+33.8%) *(4-run med **127.70**)* | **60.3s** *(med **63.4s**)* | **18,278/s** | **370.8/s** | **2.12s** | **65.4%** | **4.77** | **m-i Idea #1a**: Multi-request packed prefill (`SlidingChunkSeg[8]` + per-CTA `AttnGroup` keeping `BQ=8` across arbitrary segment boundaries + indexed DFlash-2 feature capture + warm short-tail packing ahead of non-capturing head) |
| 6 | discard | `75d27ec` | 130.69 med *(−2.6%)* | 62.0s | 17,835/s | 361.8/s | 2.72s | 65.4% | 4.52 | **m-i Idea #1b**: `DecodeFirstScheduler` unified mixed forward (prefill + ZE tree verify + plain decode in one pass); 3-run samples `[134.60, 130.69, 126.18]` |
| 7 | discard | `71eabbf` | 118.13 (−12.0%) | 68.6s | 16,069/s | 316.9/s | 2.24s | 65.5% | 5.26 | Raise SM120 verify-row budget & graph cap `192→256` + drop `width=4` to `{16, 8}` ladder |
| 8 | discard | `805b27d` | 126.72 (−5.6%) | 63.9s | 17,194/s | 341.0/s | 2.43s | 65.6% | 5.00 | Revisit #7: SM120 `256`-row budget (keeping `{16, 8, 4}`) + `131K` global KV cap + off-loop submit JSON + `HOST_TAIL_GIB=0.082` |
| 9 | discard | `3cf4117` | 128.15 (−4.5%) | 63.2s | 17,507/s | 351.5/s | 2.34s | 65.3% | 4.69 | `131K` KV cap + off-loop submit JSON + `HOST_TAIL_GIB=0.082` + INT4 `soft_prompt_cap 22528→16384` |
| 10 | discard | `9dbc300` | 126.82 (−5.5%) | 63.9s | 17,238/s | 365.6/s | 2.25s | 65.5% | 4.81 | Per-request EMA acceptance-adaptive mixed widths (`{16,8}` / `{8,4}`) + `131K` cap + `shared_prefix` LRU pin + off-loop JSON |
| 11 | discard | `cb3b930` | 126.68 (−5.6%) | 63.9s | 17,210/s | 346.5/s | 2.23s | 65.5% | 4.93 | Event-fenced async pinned staging (`commit_tree_kv`, `dflash2_ingest_batch`, pinned `topk64` D2H) + `131K` cap + `shared_prefix` LRU pin + off-loop JSON |
| 12 | discard | `46ea1fb` | 118.38 (−11.8%) | 68.4s | 16,112/s | 311.4/s | 2.63s | 65.5% | 5.20 | Finer uniform width ladder `{16, 12, 8, 6, 4}` (CUDA-graphed `BQ=8` `AttnGroup` tree) + system-prefix-aware router (`sys_hash_to_replicas` + `length/262144`) |
| 13 | discard | `45a608a` | 129.77 (−3.3%) | 62.4s | 17,644/s | 356.5/s | 2.76s | 65.5% | 4.96 | Revisit #12: isolate C++ `{16, 12, 8, 6, 4}` ladder + `AttnGroup` tree while preserving Run #5's balanced router |

*(Following Campaign 2, commit `1c1ee1e` merged `#2–#5` into `master` with two small correctness/hygiene fixes discovered during Campaign 2: exact `TREE ? tree.prefix_len[first_t] : positions[first_t]` sliding-window `begin` for branched ZE trees in `kernels_attn.cu`, and `shared_prefix` tail LRU eviction priority + compiler warning cleanup in `kv_cache.cpp`.)*

### Why Unkept Campaign 2 Experiments Didn't Work Out

1. **Run #6 — `DecodeFirstScheduler` Unified Mixed Prefill + Tree-Verify (`130.69` median vs `134.24`, `[134.60, 130.69, 126.18]`)**
   - **Why it works in `muse-inference` but not `nvblink`**: In `muse-inference` (`--concurrency 4`), standalone decode runs tiny bandwidth-bound batches (`T <= 64`) where piggybacking onto a prefill forward amortizes 15 GB weight reads for free. In `nvblink`, standalone `T=192` CUDA-graphed tree verification on Blackwell is **already compute-saturated** (`671–711 TFLOPS` in `cublasLt` NVFP4) and uses `splits_global=8` to parallelize 68K global KV scans across all 110 SMs. Appending verify tree rows onto a `T=4096` prefill forward forced `splits_global=1`, serializing 68K global verify CTAs on the final SM tail wave (`gpu-1/3 obs_pre` fell `4–8%`) and breaking CUDA Graph capture on verify steps.
2. **Run #7 — Dropping `width=4` to `{16, 8}` (`118.13`, −12.0%)**
   - On `gpu-0,2` (`row_budget=64`), removing `width=4` meant only 8 of 12 concurrent decoders could verify per step (`8×8=64`), leaving 4 waiting each rotation and slashing `gpu-0,2 obs_dec` from `70.0 → 50.5 tok/s` (`+8s` straggler tail) even though Blackwell sped up to `55–58s`.
3. **Runs #8 & #9 — SM120 `256`-row Budget (`126.72`) & INT4 `soft_prompt_cap=16384` (`128.15`)**
   - Raising SM120's verify budget `192→256` increased `accept` (`4.78→5.44`) without beating `192`'s wall time (`59.8s` vs `60.3s`), while lowering `gpu-0,2`'s cap from `22528→16384` starved `gpu-0,2` down to `72K` uncached and pushed extra prefill onto Blackwells (`62.6s`).
4. **Run #10 — Per-Request EMA Adaptive Mixed Widths (`126.82`, −5.5%)**
   - Mixing even one wider request in a batch (e.g. `{8, 4}` or `{16, 8}`) forces `dflash2.cu`'s shared `stride_s = max(n_draft)` up (`3→7` or `7→15`) across **all** `B` requests in the drafter `lm_head` and TP=2 `top64_reduce`, bloating draft work by `2.3×` (`gpu-0,2 obs_dec` dropped `70.0 → 56.8 tok/s`). Uniform quantized width across the verify batch is structurally optimal for DFlash-2.
5. **Run #11 — Event-Fenced Async Pinned Staging (`126.68`, −5.6%) & Silicon Ceiling Repeatability**
   - Repeating untouched Run #5 (`977f809`) confirmed a clean 4-run distribution of `[134.24, 127.86, 127.53, 123.41]` (median `127.70 turns/min`, `63.43s`, `±3%` Turn-0 async routing variance). Across the `1.103M` uncached prompt tokens in the trace, pure prefill already takes `~54–56s` across the 3-replica cluster (`~19.5–20.5K tok/s` sustained across 2K–70K contexts), leaving `<5s` for batched decode, stagger, and sync overhead — meaning `977f809` is already at **~92–95% of the physical hardware ceiling**, and removing sub-millisecond host-GPU sync bubbles is below Turn-0 routing noise.
6. **Runs #12 & #13 — `{16, 12, 8, 6, 4}` Width Ladder + System-Prefix-Aware Router (`118.38` / `129.77`)**
   - In `#12`, subtracting `1,792` shared system-prompt tokens in `ReplicaRouter.select()` reduced `gpu-0,2`'s apparent `ttft_s` by `1.0s` vs only `0.18s` on Blackwell (`5.5×` stronger pull onto the slowest replica), and `length/262144` amplified that shift — dumping `103K` uncached tokens onto `gpu-0,2` (`68.4s` straggler while both Blackwells finished at `~56–60s`), even though the C++ `{16, 12, 8, 6, 4}` ladder lifted acceptance across all 3 replicas (`gpu-1: 5.82`, `gpu-3: 5.08`, `gpu-0,2: 4.44`, `gpu-0,2 obs_dec: 82.5 tok/s`).
   - Isolating the C++ `{16, 12, 8, 6, 4}` ladder alone in `#13` restored balanced routing (`129.77 turns/min`, `62.42s`, `accept=4.96`), sitting squarely inside `977f809`'s silicon-ceiling variance band (`width=6` leaves 2 of 8 warps idle inside `BQ=8` vs `BQ=4` for `width=4`).

---

## Campaign 3 — Oracle-Guided Systems & Kernel Autoresearch (`493092f → 6896c92`)

After Campaign 2 concluded at `127.70` 4-run median (`134.24` peak), we consulted two independent code-reading oracles, who challenged the "92–95% of silicon ceiling" estimate and pointed to ~10–15% headroom hidden outside the Blackwell GEMM kernels. We branched an isolated worktree (`autoresearch-c3` from `master 5b006e3`), configured automatic multi-run confirmation (`noisePercent=4.5%`), and started by adding zero-overhead per-replica wall-clock phase accounting (`pre_fwd`, `pre_ing`, `draft`, `ver_fwd`, `ver_post`, `plain_dec`, `tail_alloc`/`free`/`d2h`/`h2d`, `cublas_tune`, `idle`) and cold(T0)/warm(T1+) TTFT breakdown.

### Phase X-Ray Findings on Campaign 3 Baseline (`493092f`, `125.98` 3-run median)
1. **Hidden `cudaHostAlloc` tail-snapshot stall (`1.7–3.5s` per replica!)**: On cold runs, `kv_cache` allocated pinned host tail buffers lazily via synchronous `cudaHostAlloc`, burning **`1.7–2.4s`** on each Blackwell and **`2.1–3.5s`** on `gpu-0,2` — while the actual `d2h + h2d` DMA transfers cost only **`0.18–0.30s`**!
2. **One-off cuBLASLt remainder autotuning (`0.35–0.54s`, `32–64×`)**: Packed prefill chunks with non-1024-aligned remainder `M` triggered dozens of live cuBLASLt NVFP4 microbenchmarks that were never reused.
3. **Turn-0 push-routing makespan variance (`±4.3%`) & warm TTFT inflation (`warm p90 = 10.59s`)**: Immediate push assignment committed all 45 cold prompts at `t=0..0.9s`, routinely leaving `gpu-0,2` as a solo straggler (`idle=0.06–0.22s`) while Blackwells sat idle `1.0–5.4s` at the end.
4. **Verification, attention, and final-layer compute**: `ver_fwd` (`7–10s`) ran a 2-pass scalar `tanhf` + contended SMEM histogram `top64_kernel` (~`1.5–2.5 ms/launch`); FlashAttention-2 executed redundant 64-FMUL `o *= alpha` rescales on >95% of K/V tiles; and Layer 51 computed `qkvg_proj` (`8704` rows) + global attention + `o_proj` + MLP for all `T` tokens on finishing/packed chunks only to discard `T - num_logits` rows.

### Campaign 3 Complete 13-Run Ledger

| # | Status | Commit | `turns/min` | Wall | Uncached Prefill | Out Tok/s | TTFT p50 | Warm p50 / p90 | Accept | Summary |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **KEEP** | `493092f` | **125.98** *(3-run med)* | 64.3s | 17,149/s | 343.8/s | 2.33s | 1.18s / 10.59s | 4.82 | **Phase X-Ray Baseline** (`[124.65, 125.98, 127.34]`): exposed `1.7–3.5s` `tail_alloc`, `0.35–0.54s` `cublas_tune`, and `gpu-0,2` push-routing straggler |
| 2 | **KEEP** | `7dd41ca` | **131.23** (+4.2%) | 61.8s | 17,920/s | 362.2/s | 2.12s | 1.13s / 9.52s | 4.74 | Startup-preallocated `PinnedSlabPool` (`tail_alloc → 0.00s`) + exact Layer-51 skip on `num_logits==0` + `M % 1024 == 0` cuBLASLt autotune gate (`tune → 0.07s`); `[127.88, 134.59]` |
| 3 | discard | `30ceeca` | 122.18 (−6.9%) | 66.3s | 16,382/s | 336.6/s | 1.38s | 0.74s / 2.22s | 5.31 | Late-binding pull-based cold-prompt dispatch v1 (`+4s` `gpu-0,2` guard): Blackwells finished at `56.1–57.4s`, `gpu-0,2` straggled to `66.3s` |
| 4 | **KEEP** | `686cfe9` | **133.99** (+6.4%) | 60.5s | 18,138/s | 373.4/s | 1.69s | 1.13s / 4.29s | 5.37 | **Revisit #3**: Calibrated `gpu-0,2` pull guard (`1.30× + 12s` downstream reserve vs `1.20×` fast drain) + shortest-eligible pull on `gpu-0,2`; `[133.19, 134.78]` (`±0.6%` spread!) |
| 5 | discard | `314c175` | 123.54 (−7.8%) | 65.6s | 16,764/s | 341.1/s | 1.53s | 0.81s / 3.25s | 5.18 | Loosen `gpu-0,2` pull reserve (`+7.5s`) + warm-continuation bounded slicing (`>2048` deltas) + exact DFlash capture overlap |
| 6 | crash | `0a902b0` | — | — | — | — | — | — | — | Mixed Forward v2 (fused linear GEMMs + dual attention launches per layer): `DualGpuComm::max_ar_bytes` overflow on `gpu-0,2` (`2112 > 2048`) |
| 7 | discard | `5717392` | 131.07 med *(−2.2%)* | 61.8s | 17,875/s | 357.9/s | 2.80s | 1.83s / 5.70s | 5.56 | **Revisit #6**: Mixed Forward v2 with `max_ar_bytes` `+mix_pad` fix; 3-run `[134.31, 131.07, 127.73]` |
| 8 | **KEEP** | `5c79f75` | **136.60** (+8.4%) | 59.3s | 18,506/s | 371.4/s | 1.70s | 1.07s / 3.78s | 5.30 | FlashAttn-2 rescale skip (`rm <= m[row]`) + 16B `float4`/`bf162` split-merge + longest-group-first CTA ordering + `sm_count*4` global splits + zero-copy contiguous DFlash-2 ingest; `[135.94, 137.26]` |
| 9 | **KEEP** | `8de04ad` | **137.36** (+9.0%) | 59.0s | 18,624/s | 376.4/s | 1.53s | 1.02s / 3.88s | 5.40 | **Revisit #5 (`serve.py` only)**: Midpoint `gpu-0,2` pull reserve (`1.25× + 9.5s`, `<=12` reqs), reclaiming `5–7s` of idle `gpu-0,2` capacity; `[137.71, 137.01]` |
| 10 | discard | `dd3b1b0` | 135.01 (−1.7%) | 60.0s | 18,316/s | 367.9/s | 1.51s | 1.06s / 3.74s | 5.27 | `BQ=16` native FP8 global prefill FlashAttention-2 (`512` threads, `64 KiB` dynamic SMEM, 0 spills); `[134.08, 135.94]` |
| 11 | **KEEP** | `f5de8fd` | **137.45** *(peak **141.71**)* | 58.9s *(57.2s)* | 18,658/s *(19,230)* | 370.6/s *(380.9)* | 1.58s | 1.10s / 4.09s | 5.33 | Bit-exact vectorized zero-`tanhf` pigeonhole `logit_softcap_topk64_kernel` (`108 µs` Blackwell) + SMEM-staged `top64_reduce` + one-way rank-0-only DFlash-2 TP=2 `top16`; `[141.71, 136.50, 137.45]`, 29K decode `324.0 tok/s` |
| 12 | **KEEP** | `6896c92` | **137.46** *(peak **143.81**)* | **58.9s** *(peak **56.3s**)* | **18,591/s** *(peak **19,470**)* | **372.5/s** *(peak **387.0**)* | **1.56s** | **1.04s / 4.19s** | **5.38** | **Extended Layer-51 skip**: zero-copy `[K, V]` slice (`512/8704` of `qkvg_proj`, `q_heads=0` KV store) + logit-row-only `L=51` attention/`o_proj`/MLP/AllReduce for `0 < num_logits <= T/2`; `[137.46, 134.70, 143.81]`, 29K prefill `11,177–11,214 tok/s`, Ada+A4000 `long_swa_boundary` prefill `+4.4%` |
| 13 | discard | `7deb52d` | 135.33 (−1.6%) | 59.9s | 18,302/s | 369.0/s | 1.63s | 1.07s / 4.15s | 5.32 | Gate NVFP4 cuBLASLt autotune on `N >= 1024` to drop `0.32s` skinny `N=512` tune; `[135.62, 135.04]` |

*(Final 6-run cold-server distribution of `6896c92` across 3 confirmation runs + 3 independent `master` verification runs: `[143.81, 137.46, 135.30, 134.70, 133.94, 133.01]` — **6-run median `135.00 turns/min`**, mean `136.37`, peak **`143.81 turns/min` / `56.32s` wall**, `warm(T1+) TTFT p50/p90 = 0.88–1.11s / 2.61–4.38s`.)*

### Why Unkept Campaign 3 Experiments Didn't Work Out

1. **Runs #3 & #5 — Over-Aggressive `gpu-0,2` Pull Guard (`122.18` / `123.54`)**
   - Pulling cold prompts lazily as replicas free up immediately balanced both Blackwells to within `1.3s` (`56.1s` / `57.4s`), but `gpu-0,2`'s `+4s` (`#3`) and `+7.5s` (`#5`) downstream reserves underestimated Turn-1/2 work from already-assigned agents, letting `gpu-0,2` pull `103K` uncached tokens and straggle to `65.6–66.3s`. Calibrating the reserve to `1.25× + 9.5s` (`#9`) with shortest-eligible pull (`#4`) doubled `gpu-0,2`'s decode throughput (`58 → 120–146 tok/s`) and aligned all three replicas within `0.1–2.4s` of each other.
2. **Runs #6 & #7 — Mixed Forward v2 with Dual Attention Launches (`131.07` 3-run median vs `133.99`)**
   - Splitting attention into two pointer-offset launches per layer successfully fixed Campaign 2 #6's `splits_global=1` serialization on tree rows and cut `gpu-0,2`'s `pre_fwd + ver_fwd` by `~2.5s`. On Blackwell, however, piggybacking verify rows onto a `T=4096` prefill forced `num_logits > 0` (disabling `#2`'s Layer-51 skip, `+1.4s`) and pushed cuBLASLt NVFP4 GEMMs from `M=4096 → 4288` (off the 1024-aligned autotuned tile boundary), adding `+3.5–4.5s` to `pre_fwd` while saving only `2.0–3.5s` in `ver_fwd`.
3. **Run #10 — `BQ=16` Native FP8 Global Prefill FlashAttention-2 (`135.01` vs `137.36`)**
   - `BQ=16` (`512` threads, `64 KiB` dynamic SMEM, `0` spills) halved global K/V tile loads while keeping the same 16-warp/SM occupancy as `2× BQ=8`, yet tied `BQ=8` on 29K single-stream prefill (`11,054` vs `11,064 tok/s`) and trailed slightly on 45-agent concurrent serving (`135.01` vs `137.36`). Because Glimmer has only 2 KV heads, global K/V tiles already hit Blackwell's 96 MB L2 at `BQ=8`, so `BQ=16`'s 16-warp `__syncthreads()` and coarser wave quantization outweighed the reduced L2 traffic.
4. **Run #13 — Skipping NVFP4 Autotune for Skinny `N=512` (`135.33` vs `137.46`)**
   - Phase X-Ray showed `#12`'s `kv_last_slice` (`M=4096, N=512, K=6656`) added `0.32s` of one-time cuBLASLt autotuning (`tune: 0.07s(4) → 0.39s(5)`). Disabling autotune for `N < 1024` restored `tune=0.07s(4)` but fell back to cuBLASLt's default `results[0]` heuristic, which was `+0.33–0.45s` slower across 140 prefill calls on identical routing (`gpu-1 pre_fwd 44.87s → 45.20s`, `gpu-3 45.96s → 46.41s`) — proving the `0.32s` autotune paid for itself within one trace.

---

## Campaign 4 — Single-Blackwell (`1× B5000`) Audit of `Infernix` Ideas (9 Runs, `bab5334` → `1f9f753`)

After benchmarking `Infernix` (`main @ 7fcd14346`) head-to-head against `nvblink` on a single RTX PRO 5000 Blackwell (`PCI 3`, 48.9 GiB, 110 SMs), `nvblink` already led `Infernix` by **+43%** on 45-agent saturated throughput (`70.9 vs 49.5 turns/min`) and **+16%** on 12-agent interactive (`55.8 vs 48.3 turns/min`), yet `Infernix` was **26% faster on the 12-agent decode phase** (`9.20s vs 12.42s`) and had fused SwiGLU-to-FP4 MLP ideas worth evaluating. Campaign 4 ran on a single B5000 with a dual-workload objective: **45-agent × 3-turn saturated** (`--think-pause-ms 100 --stagger-ms 20`) and **12-agent × 3-turn interactive** (`--think-pause-ms 2000 --stagger-ms 500`).

### E0 Microbenchmark & Profiling Discoveries (Before Editing Code)
1. **The `M = 17..64` SM120 GEMV Cliff (`4.1×` slower verify, `3.3×` slower draft!)**: Sweeping CUDA-graphed verify latency across `T = 16..192` exposed why `Infernix` led 12-agent decode: `nvblink` routed `M <= 64` to its custom register-dequant `mma_f16_m16n8k16` GEMV (`launch_gemv_m64`), causing verify latency to spike to **`25.3 / 60.2 / 72.7 ms`** at `T = 32 / 48 / 64` (`B = 2..4`, the exact operating point of 12-agent interactive!) vs **`17.8 ms`** at `T = 80` (`B = 5`) on SM120 cuBLASLt NVFP4 (`4.1×` cliff!). DFlash-2 hit a matching `3.3×` cliff (`10.72 ms` at `B = 4` vs `3.26 ms` at `B = 6`).
2. **Flat `T = 32..128` Verify Plateau**: Once `M > 16` used cuBLASLt NVFP4, 52-layer verify latency stayed nearly flat from `T = 32` (`17.0 ms`) through `T = 128` (`19.3 ms`), with a compute knee at `T = 128 → 144` (`+4.0 ms` to `23.3 ms`).
3. **L2-Overflowing `gate_up` Intermediate in Prefill**: At `M = 4096`, `gate_up` wrote a `327 MiB` BF16 intermediate that spilled Blackwell's `96 MiB` L2 cache before `swiglu_to_nvfp4`. Slicing `gate_up` along `I` (`S = 12` slices of `1664` cols = `26 MiB` at `M = 4096`; `S = 6` slices of `3328` cols = `26 MiB` at `M = 2048`) kept the intermediate L2-resident and passed an 8-layer ABBA microbenchmark at **`-0.124 ms/layer`** (`-6.4 ms / 52L`, bit-exact `err = 0.0000`).

### Campaign 4 Complete 9-Run Ledger (Single PCI 3 B5000)

| # | Status | Research / Ship Commit | 45a `turns/min` | 45a Wall | 45a `pre` / `dec` | 12a `turns/min` | 12a Wall | 12a `pre` / `dec` | 12a ITL p50 | Summary |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **KEEP** | `bab5334` | **70.13** | 115.5s | 98.4 / 16.0s | **55.59** | 38.9s | 26.3 / 12.2s | 11.01 ms | Single-B5000 Campaign 4 baseline (`master bab5334`) |
| 2 | **SHIP** | `e39e3e9` / `156a853` | **72.10** (+2.8%) | 112.3s | 98.4 / 12.9s | **63.44** (+14.1%) | 34.1s | 26.3 / 7.5s | 8.30 ms | **E0 discovery:** lower SM120 cuBLASLt NVFP4 threshold `M > 64 → M > 16` across generic & fused paths (eliminated `4.1×` verify / `3.3×` draft cliff) |
| 3 | **SHIP** | `8155dbe` / `36bab16` | **73.69** (+5.1%) | 109.9s | 96.9 / 12.0s | **61.77** (+11.1%) | 35.0s | 26.0 / 8.7s | 8.66 ms | **Infernix MLP inspiration:** bit-exact L2-sliced `gate_up → SwiGLU → NVFP4` for prefill (`M >= 1536`, `26 MiB` L2 working set) |
| 4 | eval *(unshipped)* | `edd23d8` | 73.12 | 110.8s | 97.0 / 12.6s | 63.15 | 34.2s | 25.9 / 7.4s | 8.20 ms | **Infernix Idea #1a:** host-only lossless N-gram copy speculation grafted into `<=16`-node ZE trees & greedy chains (`0.10–0.47%` copy-only token acceptance) |
| 5 | eval *(unshipped)* | `4b7dabd` | 74.04 *(low-tok draw)* | 109.4s | 96.5 / 11.7s | 63.17 | 34.2s | 25.8 / 8.0s | 8.86 ms | **Infernix Idea #2:** adaptive `32/24`-node ZE + N-gram trees (`B <= 5`, `T <= 128`, `0` spills, `16/16` GPU parity) — regressed 12a ITL `+10%` |
| 6 | discard | `68f7e1e` | 72.76 | 111.3s | 97.3 / 12.9s | 62.95 | 34.3s | 26.0 / 7.7s | 8.83 ms | Verify-shape cuBLASLt NVFP4 autotune (`M = 32..192`) + `AlgoCheck` tail-prefill reuse (`+0.3s` tune cost, `0%` verify gain) |
| 7 | discard | `43c49d2` | 73.29 | 110.5s | 97.2 / 12.1s | 62.74 | 34.4s | 25.9 / 8.2s | 9.03 ms | Parallelized DFlash-2 `selector_kernel` on top of `W = 32` — record-low `draft_s` (`1.81s` / `1.10s`), masked by `W = 32` verify penalty |
| 8–9 | eval *(research tip)* | `d802fd6` | 72.68 *(3-run med)* | 111.5s | 97.7 / 12.5s | 63.38 *(3-run med)* | 34.1s | 25.9 / 7.5s | 8.07 ms | Parallel `selector_kernel` + `wide_tree_budget=0` (`W <= 16` default) with N-gram graft (`[72.90, 72.65, 72.68]` 45a; `[64.76, 63.33, 63.38]` 12a) |
| **Ship** | **SHIP (`#2+#3+#7`)** | **`1f9f753`** | **72.62 med** *(peak **73.84**)* | **111.6s** *(**109.7s**)* | **98.4 / 12.0s** | **61.87 med** *(**+11.3%**)* | **34.9s** | **25.8 / 8.8s** | **8.75 ms** | **Clean shipped branch (`M > 16` cuBLASLt + L2-sliced MLP + parallel `selector_kernel`, omitting N-gram & `W = 32`):** 3-run `[73.84, 72.22, 72.62]` 45a, `[61.87, 61.67, 61.92]` 12a; **29K needle `11,613 tok/s` prefill / `325.8 tok/s` decode (`2.90s`)** |

### Why Unshipped Campaign 4 Experiments Were Left Out

1. **Run #4 — N-gram Copy Speculation Graft (`edd23d8`)**: Although Infernix accepted `47.5–49.9%` of copy tokens on the same traces, its drafter only emits linear chains (up to 8–12 tokens) whereas `nvblink`'s DFlash-2 + Zero Entropy 16-node tree already predicts nearly all short verbatim copies inside depth `1..15`. Diagnostic counters showed only `21/157` (`0.10%` of output) on 45-agent and `27/118` (`0.47%`) on 12-agent came from copy-only grafted nodes — too little lift on general coding traces to justify permanent index/cooldown complexity (copy speculation mainly pays off on heavy verbatim-refactoring edits with long `>15`-token literal repeats).
2. **Run #5 — Wide `32/24`-Node Adaptive Trees (`4b7dabd`)**: Expanding `attn_tensor_fp8_kv` and `selector_kernel` to 32 nodes compiled with zero register spills and exact `16/16` GPU parity on nodes `[16..31]`, and Run #5 initially recorded `74.04 turns/min` only because that trial happened to draw `21,078` completion tokens (`-603` fewer than normal). Because DFlash-2's draft depth stays capped at `15`, nodes `17..32` added only low-probability side branches (`<2%` extra accepted tokens) while inflating 12-agent verify `ms/step` by `+10%` (`ITL 8.20 → 8.86–9.03 ms`). Dropping back to `W <= 16` immediately recovered ITL and beat `W = 32` on interactive throughput.
3. **Run #6 — Verify-Shape cuBLASLt Autotune (`68f7e1e`)**: Standalone cuBLASLt microbenchmarks suggested `4–11%` GEMM speedups at `M = 48..192`, but end-to-end 52-layer verify runs cold-weight HBM-bandwidth bound across 260 projections (`~15 GB` streamed per step), so tuning added `0.27–0.31s` startup overhead for `0%` steady-state verify speedup; reusing `M = 4096` algos on smaller non-1024 prefill tail chunks also regressed `pre_fwd_s` slightly.
4. **Prefill Micro-Analysis (Why Prefill Is Near Silicon Ceiling)**: Per-op breakdown of `M = 4096` prefill after Run #3 showed cuBLASLt NVFP4 GEMMs (`72%`, ~1,040–1,064 TFLOPS = 99% of silicon peak) and FP8 FlashAttention-2 (`20%`) account for `92%` of prefill GPU time; remaining custom elementwise/norm/quant kernels take `<8%`, and prior S50 blind coding evals established that out-of-domain static attention scales degrade tool-call fidelity, so we deliberately left dynamic attention scaling untouched.

---

## Campaign 5 — Auditing Cross-Engine Review Ideas on Single Blackwell (`1× B5000`, 8 Runs, `5916661` → `campaign5`)

Following a cross-engine source review of **Outshine**, **Basalt**, **QJet**, **QEngine**, **Glimmer Forge**, **Ember**, **Infernix**, **Silex**, and **mgx** on Muse Glimmer 1.5 30B, Campaign 5 systematically microbenchmarked, implemented, and profiled the single-Blackwell (`1× RTX PRO 5000 Blackwell`, 48.9 GiB, 110 SMs, **300W TDP**) ideas using the same dual-workload benchmark (`sat45` 45-agent × 3-turn saturated + `inter12` 12-agent × 3-turn interactive, PCI 3 only) and full `--verify-ref` + 32K needle gates. *(Multi-GPU Ada/A4000 ideas from Silex/mgx were out of scope while GPUs 0/2 were busy; Infernix's two-term reply MLP is an accuracy/KL tradeoff evaluated separately in the NVFP4 activation-precision study.)*

### Campaign 5 Complete 8-Run Ledger (Single PCI 3 B5000)

| # | Status | Research / Ship Commit | 45a `turns/min` | 45a `pre` / `dr` / `ver` | 45a Warm p50 / p90 | 12a `turns/min` | 12a `pre` / `dr` / `ver` | 12a ITL p50 | Summary |
|---:|---|---|---:|---|---:|---:|---|---:|---|
| 1 | **BASE** | `5916661` | **73.81** | 96.83 / 1.79 / 9.79s | 1.68s / 41.2s | **66.19** *(acc 5.75)* | 25.96 / 0.91 / 5.40s | 7.99 ms | Campaign 5 baseline (`master 5916661`); note lucky high-accept `inter12` trajectory (`5,416t`, `acc=5.75`) |
| 2 | discard | `050d8ae` | 73.05 (−1.0%) | 96.80 / 1.94 / 10.85s | 1.82s / 37.4s | 63.99 | 25.84 / 1.07 / 6.25s | 8.67 ms | **Outshine-style fused persistent TMA `gate_up + SwiGLU → NVFP4`**: `0/0` bit-exact across 48 stress shapes (`872 TFLOPS` burst), throttled `+17.9%` at 300W TDP (`1,245 → 1,468 µs/L`) & evicted `d_x` from L2 |
| 3 | discard | `08e488d` | 73.40 (−0.5%) | 96.81 / 1.91 / 10.35s | 1.97s / 36.5s | 63.46 | 25.84 / 1.12 / 6.54s | **7.23 ms** | **Outshine Exp 225 prop global splits (v1)** + `FMA-softmax`: 9 `DecodeGraphKey` grid buckets fragmented verify graphs + 42K-op CPU heap planner |
| 4 | **SHIP** | `cb53284` / `e8995c6` | **73.93** (+0.2%) | **96.31** / 1.83 / 10.13s | 1.72s / 37.4s | 64.18 | **25.73** / 1.03 / 6.18s | 8.62 ms | **Exact prefill elementwise + `FMA-softmax`**: 8-warp token-packed FP8 QK-RoPE (`-66%` at `T=4096`), flat 100%-active SwiGLU slice (exact `expf`, `-29%`), load-guarded `block_amax`, `FMA-softmax` (`-1.2% to -1.6%` ABBA) |
| 5 | **SHIP** | `f3b9167` / `36dbead` | 73.70 *(22.3Kt)* | 96.48 / **1.80** / 10.32s | 2.21s / 33.0s | 62.34 *(5.65Kt)* | **25.68** / 1.15 / 7.34s | 8.60 ms | **Exact decode/draft bundle (on #4)**: zero-spill 512-thread `bf16_to_ord` DFlash-2 `top64_kernel` (`319 → 56 µs`, `5.7–9.3×`, `0/0` exact) + 110-SM `M<=16` W4A16 GEMV (`<2,1,1/2,8>` for `N<=65536`; solo `code_fib` `+8.0%`) |
| 6 | **SHIP** | `1d68573` / `05c676c` | 73.79 | **96.26** / **1.77** / 10.36s | 1.92s / 38.7s | **65.37** *(acc 5.15)* | **25.65** / **0.94** / **6.00s** | 8.37 ms | **Fixed-grid `O(ng)` Outshine Exp 225 prop splits (on #5)**: fixed `2*sm_count=220` graph grid (`0` extra graph keys) + `O(ng)` analytical prefill planner (`pre_fwd` `11,208 / 11,072 tok/s`) |
| 7 | refine | `e0b800b` | **74.03** *(22.6Kt)* | **96.15** / **1.68** / 10.26s | **1.16s / 6.05s** | 62.92 | 25.69 / 0.99 / 6.41s | 10.26 ms | **Unconditional warm-TTFT cut-in + `max_capture_T=4096` (on #6)**: slashed `sat45` warm p90 `-84%` and hit `74.03 t/m`, but delayed light `inter12` cold Turn-0 tails `+1.23s` into a `+0.74s` think-time idle gap |
| **8** | **SHIP** | `c018f3d` / `ebb734f` | **73.74** *(3-run med **73.28**)* | **96.51** / **1.69** / 10.29s | **1.16s / 6.10s** | **65.03** *(greedy **66.12**)* | **25.28** / **0.90** / **5.70s** | **6.64 ms** | **Backlog-gated fair 1:1 warm cut-in (`pre_cands>=10 \|\| !waiting.empty()`) + TP-min `cap_budget` + relaxed-atomic `block_amax`**: preserves full `sat45` warm-TTFT & throughput wins while lifting greedy `inter12` `+2.29%` (`64.64 → 66.12`) |

### Final 3-Trial Paired ABABAB Confirmation (`master @ 5916661` vs `campaign5 @ ebb734f`, Single PCI 3 B5000)

Interleaved cold-server paired runs (`base, tip, base, tip, base, tip`; all runs `0` failures, `100.0%` valid tool calls, `32/32` `--verify-ref`, `3/3` needles on 29K needle — `11,609–11,701 tok/s` prefill, `2.93s` wall, `128/128` prefix on `M=1`/`M=8` and `e8995c6` + `dflash2`, `5/128` benign FP32 warp-reduction tie-break `"Read log carefully."` vs `"Read log,"` from `M=9..16` `UB=2` `down_proj` GEMV):

| Workload (1× B5000) | Metric | `master @ 5916661` (3-run med) | `campaign5 @ ebb734f` (3-run med) | Delta |
|---|---|---:|---:|---:|
| **`sat45`** (45a × 3t, `T=1.0`) | **`turns/min`** *(3 trials)* | **72.63** `[72.90, 72.63, 72.62]` | **73.28** `[73.36, 73.26, 73.28]` | **+0.89%** *(3/3 wins)* |
| | `output_tok_s` (`comp_tokens`) | 195.1 tok/s (`21,758`) | **199.3 tok/s** (`22,028`) | **+2.14%** |
| | `pre_fwd` (`tok/s`) | 98.45s (`10,940 tok/s`) | **97.20s (`11,099 tok/s`)** | **−1.27% (+1.46% tok/s)** |
| | `draft` (`ms/step`) | 1.81s (`4.54 ms/st`) | **1.68s (`4.15 ms/st`)** | **−6.99% (−8.60%/st)** |
| | **`TTFT p50`** | 3,478 ms | **1,452 ms** | **−58.2% (2.39× faster)** |
| | **`TTFT warm(T1+) p50 / p90`** | 2,074 ms / 37,378 ms | **1,133 ms / 6,154 ms** | **−45.4% / −83.5% (6.07×)** |
| | `TTFT cold(T0) p50` / `ITL p50` | 43.70s / 40.68 ms | **42.29s / 39.72 ms** | **−3.2% / −2.4%** |
| **`inter12`** (12a × 3t, `T=1.0`) | `pre_fwd` (`tok/s`, chunks) | 25.94s (`10,948/s`, 82×) | **25.67s (`11,131/s`, 79×)** | **−1.02% (+1.66% tok/s)** |
| | `draft_ms` / `out_tok_s` | 3.23 ms / 166.0 tok/s (`5,416t`) | **2.99 ms / 172.4 tok/s** (`5,933t`) | **−7.29% / +3.85%** |
| | **`TTFT warm(T1+) p50 / p90`** | 566 ms / 8,207 ms | **530 ms / 2,155 ms** | **−6.4% / −73.7% (3.81×)** |
| | `turns/min` *(see note below)* | 66.22 (`5,416t, acc=5.75, idle=0.02s`) | 62.79–63.81 (`5,504–5,933t, idle=1.0s`) | *(stochastic length + 1s think-pause tail)* |
| **`inter12` greedy** (`T=0.0`) | **`turns/min`** / `pre_fwd` / `draft` / `ver` | 64.64 / 25.46s / 1.08s / 6.38s | **66.12 / 25.12s / 0.95s / 6.02s** | **+2.29% (−12% dr, −5.6% ver)** |
| **Solo `B=1`** (`--verify-ref`) | `code_fib` / `math_step` / `long_swa` decode | 408.6 / 335.2 / 510.9 tok/s | **441.4 / 346.3 / 523.4 tok/s** | **+8.0% / +3.3% / +2.4%** |

*(Note on `inter12` `T=1.0`: 10/12 agents finished faster on `campaign5`, active GPU time per output token improved, and warm p90 TTFT dropped 3.81×, while a single agent `a=11` sampled `230` vs `136` tokens on Turn 1, leaving its 2s client think pause running alone on an idle GPU for `1.0s`. Under matched greedy `T=0.0`, `campaign5` beat `master` cleanly by **+2.29%** `66.12 vs 64.64 turns/min` with `idle=0.14s`.)*

### Engineering Postmortems for Cross-Engine Ideas (`nvblink-engine-review.md`)

1. **Outshine Fused Persistent TMA `gate_up + SwiGLU → NVFP4` (Run #2, DISCARDED — 300W TDP Power Wall)**: After fixing a Blackwell ITS divergent-warp deadlock on `M % 8 != 0` (`__shfl_xor_sync` inside a predicated row guard), our persistent 110-CTA TMA kernel achieved `0/0` bit-exact parity across 48 stress shapes and hit `872 TFLOPS` (`1,245 µs/L`) on short bursts and chunk-0/layer-0 — matching Outshine's 600W RTX 5090 microbenchmark. Under sustained multi-chunk prefill on our **300W TDP** RTX PRO 5000 Blackwell, however, clocks throttled `+17.9%` (`1,245 → 1,468 µs/L` at `M=2048`), narrowing its `gate_up+SwiGLU` edge over L2-sliced cuBLASLt (`1,500 µs/L`) to `-33 µs/L`, which was more than offset by `+12 µs/L` slower `post_vec` (due to `L2_PROMOTION_128B` on 132 MB weights evicting `d_x`) and heavier thermal throttling on attention. **Key hardware lesson**: on 300W-capped Blackwell cards, short (<200 ms) microbenchmarks measure transient boost clocks and mislead; always validate with >=2s thermal warmup and ABBA ordering.
2. **Basalt PR 4322 Attention Staging (1-CTA/SM Lost; `FMA-softmax` Won)**: Microbenchmarking 3/4-stage `cp.async` and wider query tiles (`BQ=8 STAGES=3` `+21–28%`, `BQ=12` `+2–10%`, `BQ=16` `+6–14%`) showed that exceeding `48 KiB` SMEM drops Blackwell occupancy from **2 CTAs/SM (16 warps) to 1 CTA/SM**, losing critical cross-CTA overlap of `exp2f` SFU latency and `__syncthreads()`. Keeping `nvblink`'s 2-CTA/SM `48 KiB` `BQ=8 BK=64` kernel and applying only **`FMA-softmax`** (`fmaf(s, kScaleLog2e, neg_shift)` inside `exp2f`, 0 spills) delivered a clean **`-1.2% to -1.6%` ABBA** global attention win.
3. **Outshine Exp 225 Proportional Global Attention Splits (Fixed-Grid `O(ng)` Won)**: ABBA microbenchmarks confirmed `-21% to -30%` on skewed verify batches (`[57K, 10K, 2K]` .. `[64K..2K]`) and `-23% to -36%` on skewed packed prefill. Run #3's initial 9-bucket `DecodeGraphKey` and 42K-op CPU heap planner hid the win; switching to a single fixed `max(2*sm_count, 220)` graph grid (even fewer graph captures than baseline `splits_global`!) and an `O(ng)` analytical prefill planner recovered `-0.16s` `pre_fwd` and `-0.13s` `ver_fwd` (`-0.65s` wall) in controlled greedy ablation (`tip_prop` vs `tip_noprop`).
4. **QJet PU-29 Projected Draft Head / QEngine / Forge / Ember Vocabulary Screening (Low ROI on Concurrent Workload)**: `nsys` profiling with `--cuda-graph-trace=node` measured total DFlash-2 `lm_head` GPU time at only **`~225 ms` (`0.68%`)** of `inter12`, **`<0.25%`** of `sat45`, and **`~669 µs` (`~2.5%`)** of a solo `B=1` verify step. Rather than shipping a checkpoint-specific offline SVD basis with `~1%` acceptance risk (`99.2%` recall), zero-asset exact fixes — replacing DFlash-2's 76-register local insertion-sort `top64_kernel` with a 37-register zero-spill 512-thread `bf16_to_ord` pigeonhole kernel (`319–638 → 56–68 µs`, `5.7×–9.3×` faster) plus fixing `M=9..16` W4A16 GEMV 110-SM occupancy (`qkvg -21.5%`, `down -6.0%`, `gate_up -4.6%`) — delivered `-7.3% to -8.6%` faster per-step drafting and `+2.4% to +8.0%` solo decode with 100% exactness.
5. **Prefill Elementwise & Warm-TTFT Scheduler Bottlenecks (Big Exact Wins)**: `nsys` exposed two large non-power-capped prefill wastes: `qk_norm_rope_kv_store_fp8_kernel` computing 29M `powf` calls across 139K 1-warp CTAs per 4K chunk (cut `-66%` via 8-warp token-packed SMEM `sin/cos[64]`), and `swiglu_slice_to_nvfp4_swizzled_kernel` leaving 59% of threads idle at `M=4096` (`ns=1664`, cut `-29%` with exact `expf`; fast `__expf` regressed `math_step` `32/32 → 26/32` and was rejected). Trace analysis of `sat45.json` also exposed a sharp warm-TTFT cliff: the 10 slowest warm Turn-1/2 continuations waited `33–71s` despite needing only `2,077–3,836` uncached tokens (just above `prefill_chunk/2 = 2048`). Raising `max_capture_T = max_T` (`4096`) on `>=24 GB` GPUs plus backlog-gated fair 1:1 warm cut-in slashed `sat45` warm p90 TTFT **6.07×** (`37.4s → 6.15s`) and `inter12` warm p90 TTFT **3.81×** (`8.21s → 2.15s`).
6. **Coding-Agent Prefix Sharing & Mid-Turn Edits (`§5`, `0.0%` on Current Trace)**: Direct token-LCP measurement across all 45 agents showed pairwise Turn-0 shared prefixes are `1,814–1,819` tokens (system prompt only, already captured by `nvblink`'s `<|eot|>` checkpoint) with `0` agents sharing `>2,000` tokens and `0/90` Turn 1–2 mid-turn tool edits, so QJet sibling coalescing beyond system prompt and Basalt PR 4475 mid-turn checkpoints yield `0.0%` on this trace.

---

## Campaign 6 — Mixed Prefill+Verify v3, `M=128` Mixed 16/8 Verify & Warm-TTFT Quantum (`1× B5000`, `fb5e330` → `campaign6`)

After Campaign 5's `+0.89%` `sat45` throughput lift, we audited remaining single-Blackwell headroom via a targeted PCI 3 diagnostic probe bundle (`1× RTX PRO 5000 Blackwell`, 48.9 GiB, 110 SMs, 300W TDP) to separate real structural wins from dead ends before writing engine code.

### Oracle-Guided PCI 3 Probe Scorecard

| Hypothesis | PCI 3 Measurement | Verdict |
|---|---|---|
| **Mixed Prefill+Verify v3** (`T_pre + T_dec <= 4096` + sparse `L=51`) | Verify OLS `13.14 ms + 0.091 ms/row` (`sat45`), `16.33 ms + 0.055 ms/row` (`inter12`); `277/408` (`67.9%`) `sat45` verify steps immediately follow prefill (`~3.65s` theoretical bound) | **GREEN — SHIPPED** |
| **`T=128 → 136` standalone verify cliff** (`M=128` mixed `16/8` + `N>=16` `width=8`) | Standalone verify jumps `22.72 → 27.92 ms` (`+5.20 ms`, `+23%` second 128-row cuBLASLt M-tile), hitting `248/403` (`61.5%`) of `sat45` verify steps (`~1.34s` bound) | **GREEN — SHIPPED** |
| **Warm-TTFT `p95/max` returning-warm tail** (`>4096` uncached tokens + light-load `>=2s` age quantum) | 6 returning warm requests (`4.5K–15K` uncached) waited `44–74s` on `sat45`; 2 warm requests (`2.1K–3.3K` uncached) waited `12–19s` on `inter12` | **GREEN — SHIPPED** |
| **E4M3 `P==0` PV-MMA tile skip** | Real-trace global prefill half-tile skip rate only `0.14–0.26%` (`0.05–0.09%` global tree) across 13.6B half-tiles (16 GQA heads share each warp) | **DEAD** |
| **110-SM wave-tail shape sweep (`4224/3456`) + Top-32 cuBLASLt + MLP graphs** | True-random 300W sweep + `nsys` confirmed winning `nvjet` kernels use 256-row M tiles (`256×128`/`128×256`): `4096/S12(1664)` (`1.2755 µs/tok`, `758.8 TF`, `26 MiB` L2-resident) beat `S8 (+1.86%)`, `S6 (+1.98%)`, `S1 (+2.14%)`, `4224/S6 (+1.37%)`, `4224/S12 (+4.89%)`, `3456/S13 (+6.87%)`; top-32 vs top-4 = `0.00%`; inter-slice GPU gap = `0.29 µs` median; GPU is 100% `SwPowerCap` (`299.6–299.9W`, clocks drop `2,112 → 1,989 MHz` from `61.5 → 86.6 °C`) | **DEAD** |

### Slice-by-Slice PCI 3 Ablation (`sat45`, 45a × 3t, `T=1.0`)

Every shipped slice improved `sat45` monotonically (`0` failed requests, `100.0%` valid tool calls across all runs):

| Stage | `turns/min` | Wall | `pre_fwd` | `ver_fwd` (`steps`) | `pre + ver` | `tail_d2h` / `unacct` | Warm p50 / p90 / p95 / max | Summary |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `s0_base` (`fb5e330` toggles off) | 72.96 | 111.02s | 97.20s | 10.79s (`428`) | 107.99s | 0.41s / 0.23s | 1.15 / 5.88 / 45.55 / 73.15s | Campaign 5 baseline |
| `+ Slice 1` (warm-TTFT quantum + ckpt partial-fill fix) | 73.46 *(+0.69%)* | 110.27s | 97.31s | 9.97s (`407`) | 107.27s | 0.40s / 0.23s | 1.10 / **3.76 / 4.86 / 13.09s** | 1:1 bounded 4K quantum for multi-chunk returning-warm + `>=2s` light-load cut-in |
| `+ Slice 2` (`M=128` mixed `16/8` + `N>=16` `width=8`) | 74.00 *(+1.43%)* | 109.46s | 97.37s | 9.03s (`403`) | 106.40s | 0.41s / 0.24s | 1.12 / 4.10 / 4.58 / 15.92s | Ranks `N=9..15` lanes by `sum(exp(node_logp[8..15]))` into one shared `T=128` CUDA Graph |
| `+ Slice 3` (Mixed Forward v3 + sparse `L=51`) | 75.92 *(+4.06%)* | 106.69s | 97.26s | **6.05s** (`396`) | **103.31s** | 0.72s / 0.38s | 1.44 / 5.14 / 6.65 / 11.29s | `T_pre + T_dec <= 4096` exact `16×256` M-tile + sparse `L=51` (`d2h` exposed `>2K` ingest bug) |
| **`+ >2K` batched draft ingest fix** (`dflash2.cu`, cool start) | **76.28** *(+4.55%)* | **106.18s** | **96.75s** | 6.48s (`409`, `22.8Kt`) | 103.23s | **0.38s / 0.19s** | 1.53 / 4.73 / 5.50 / 27.52s | Removed legacy `if (total > WINDOW)` bailout in `ingest_context_batch` (`-0.54s` pure overhead) |

### Final 3-Trial Thermally-Matched ABBAAB Confirmation (`c5-ship @ fb5e330` vs `campaign6`, Single PCI 3 B5000)

Preceded by a 30s `inter12` thermal pre-warmup so all 6 interleaved cold-server runs (`c5, c6, c6, c5, c5, c6`) ran at matched steady-state GPU temperature (all runs `0` failures, `100.0%` valid tool calls; `--verify-ref` `prompts=4 failures=0 min_prefix=32 mean_prefix=32.0`; 29K needle `3/3` needles at `11,295 tok/s` hot; new unit tests verify 8-node ZE truncation lossless parity over 500 seeded rollouts and `sample_topk_gumbel_host`):

| Workload (1× B5000) | Metric | `campaign5 @ fb5e330` (3-run med) | `campaign6` (3-run med) | Delta |
|---|---|---:|---:|---:|
| **`sat45`** (45a × 3t, `T=1.0`) | **`turns/min`** *(3 hot trials)* | **73.19** `[73.23, 62.67*, 73.19]` | **74.97** `[75.05, 74.97, 74.73]` *(cool peak **76.28**)* | **+2.43%** *(3/3 wins; **+3.22%** vs `master`)* |
| | `wall_seconds` / `gpu_active` | 110.67s / 110.45s | **108.04s / 107.82s** *(peak **106.18s**)* | **−2.63s (−2.38%)** |
| | `pre_fwd` + `ver_fwd` (`ver_fwd`) | 107.74s (`10.50s`) | **105.06s (`6.64s`)** | **−2.68s (−36.8% ver)** |
| | `uncached_tok/s` / `out_tok/s` | 9,754 / 198.2 tok/s | **9,986 / 199.1 tok/s** *(peak **10,161 / 214.8**)* | **+2.38% / +0.48%** |
| | `tail_d2h` / `draft` / `accept` | 0.40s / 1.70s / 5.33 | **0.38s / 1.66s** / 5.26 | **−5.0% / −2.4%** |
| | **`TTFT warm(T1+) p90 / p95 / max`** | 5.86s / 45.96s / 73.87s | **4.63s / 5.50s / 26.80s** *(t3: **11.65s**)* | **−21.0% / −88.0% (8.36×) / −63.7% (2.76×)** |
| **`inter12`** (12a × 3t, `T=1.0`) | `pre_fwd` + `ver_fwd` (`ver_fwd`) | 32.13s (`6.77s`) | **31.18s (`5.54s`)** | **−0.95s (−18.2% ver)** |
| | `gpu_active` / `out_tok/s` / `accept` | 33.50s / 170.0 / 4.78 | **32.48s / 174.7 / 5.11** | **−3.06% gpu / +2.82% out** |
| | **`TTFT warm(T1+) p95 / max`** | 12.51s / 19.20s | **3.47s / 3.68s** | **−72.3% (3.61×) / −80.8% (5.22×)** |
| | `turns/min` *(wall / `idle_s`)* | 63.12 (`34.22s / 0.68s`) | **63.12** *(t2 **64.65**; `34.22s / 1.40s`)* | *(faster GPU exposed `+0.72s` straggler think pause)* |
| **`inter12` greedy** (`T=0.0`) | `gpu_active` / `ver_fwd` / active `out/s` | 32.39s / 5.80s / 153.4 tok/s (`4,968t`) | **31.93s / 5.06s / 161.7 tok/s** (`5,164t`) | **−1.4% gpu / −12.8% ver / +5.4% active out/s** |
| | **`TTFT warm(T1+) p95 / max`** | 11.90s / 19.34s | **3.80s / 4.55s** | **3.13× / 4.25× faster** *(9/12 agents faster; `a=8` `idle=1.36s`)* |

*(Note: `c5 t2` experienced a transient external workstation stall during `ver_fwd` (`29.24s`), and `c6 t1 inter12` during `draft` (`5.40s`); 3-trial medians (`c5=73.19`, `c6=74.97`) are unaffected and match all prior runs. On `inter12`, cutting active GPU time `-1.0s` while letting overdue returning-warm requests cut in ahead of cold Turn-0 tails finishes 9–11 of 12 agents significantly earlier, exposing the last straggler agent's 2.0s client think pause as GPU idle time.)*

### Campaign 6 Engineering Postmortems

1. **Why Mixed Prefill+Verify v3 Succeeded Where C3 #7 (`5717392`) Failed**: C3 #7 let `T_pre + T_dec` exceed `4096` (breaking `M=4096` `16×256` `nvjet` alignment and L2-sliced MLP sizing) and disabled sparse final-layer `L=51` (`+1.4s` dead `L=51` compute). Mixed Forward v3 budgets `T_pre <= prefill_chunk - T_est` so full chunks stay on exact `M=4096` (`0` extra `max_T` VRAM) and extends sparse `L=51` to mixed forwards (`T_pre` runs only `kv_last_slice` 5.9%; only `num_logits = pre_logits + T_dec` runs full `L=51`, disabling layer-50 `pre_amax` fusion for `kv_last_slice`).
2. **Proportional Splits Inside Mixed Verify (`prop_dec`, REVERTED)**: Applying `prop_splits` to the `T_dec` verify tail of a mixed forward regressed `pre_fwd` by `+0.86s` (`75.92 → 74.71 t/m`) due to host planning overhead and extra `attn_merge_prop_kernel` launches across 13 global layers when `splits_dec_global` already saturated SMs. Reverting `prop_dec` recovered the full win.
3. **`eff_budget = 128` Collapse at `N >= 17` (FIXED)**: Falling through to uniform `{16, 8, 4}` against `128` collapsed all `N=17..18` standalone lanes to `width=4` (`accept 5.02 → 4.84`, `+41` extra verify steps, `+0.64s`). Explicitly round-robining `N*8 >= mixed_cap` at `16 × width=8 = 128` restored `accept` and step count while keeping every standalone verify step `<= 128`.
4. **Legacy `total > WINDOW` Serial-Ingest Bailout in `DFlash2Worker::ingest_context_batch` (FIXED, `-0.54s`)**: Mixed forwards capturing `2048` prefill rows plus `~50` single-token verify commits had `total > 2048`, triggering a legacy fallback to ~50 serial `M=1` `ingest_context()` calls (which also skipped `cudaStreamSynchronize`, inflating `tail_d2h` `0.40 → 0.73s` and `unacct` `0.21 → 0.38s`). Because `ingest_context_batch` already chunks in 256-row tiles over `>=256`-sized scratch buffers, removing the 5-line bailout immediately cut `tail_d2h` to `0.38s` and `unacct` to `0.19s`, recovering `-0.54s` per `sat45` run.

---

## Async KV Transfers, Chunked Pinned Slabs & Tiered Eviction (`async-kv-cache`, 2026-12-30)

Eliminated synchronous worker stalls during prefix-cache offload/restore, fixed the 144-block pinned-slab allocation cliff under VRAM spill, and replaced flat LRU eviction with a 4-tier eviction hierarchy (`dead → superseded → active → shared_prefix`) plus a 30s tool-call tail hold:

1. **Dedicated `xfer_stream` + non-blocking `restoring` request pipeline (`server.cpp`, `disk_kv.{hpp,cpp}`, `kv_cache.{hpp,cpp}`)**: Split `KvPrefixCacheManager::begin_acquire_slot_for_prompt_hashed` / `finish_acquire_slot` / `cancel_acquire_slot` and added `DiskKvStore::read_blocks_batch_async` / `read_tail_async` (with queued write-promotion ahead of waiting reads to prevent thread-pool starvation). H2D block/tail restores and HBM-staged D2H offloads (64-event ring + double-buffered HBM tail staging + `TransferGuard`) overlap with `compute_stream` prefill/verify. `NVBLINK_DISABLE_ASYNC_KV=1` keeps the synchronous path as a diagnostic fallback.
2. **Chunked 64 MiB `PinnedSlabPool` growth & pooled Optane staging (`server.cpp`)**: Grows block pinned slabs on demand in 64 MiB chunks (up to `max_cpu_blocks + 4096`) instead of falling back to per-block `cudaHostAlloc`/`cudaFreeHost` after ~144 blocks, and routes Optane block/tail restores through pooled pinned staging + batched H2D.
3. **Raw-DMA DFlash-2 draft ring & zero-sync `set_block_table` (`server.cpp`)**: Uses `draft_slot_bytes` directly for DFlash-2 local ring copies (eliminating the `launch_copy_ring_tail_f16` pack/unpack kernel on `stage[r]`) and removes the redundant `x.sync()` from `op.set_block_table`.
4. **Tiered O(1) eviction, dead-block fast-drop, `shared_prefix` block protection & tool-call tail hold (`kv_cache.{hpp,cpp}`)**: Protects `shared_prefix` global blocks from eviction, drops unreferenced GPU blocks (`live_cps == 0`) directly without copying to CPU/disk, tracks lineage-superseded blocks for priority eviction, and holds recently released tool-call tails for `NVBLINK_KV_TOOL_HOLD_MS` (default `30000` ms) before tail eviction.

### 4-Tier Paired Benchmark Results (1× RTX PRO 5000 Blackwell, `master @ 2475921` vs `async-kv-cache`)

All runs passed with `0` failed requests and `100.0%` valid tool calls (`--verify-ref` `prompts=4 failures=0 min_prefix=32 mean_prefix=32.0` both default and with `NVBLINK_DISABLE_ASYNC_KV=1`; 29K needle `11,709 tok/s` prefill, `312.8 tok/s` decode, `3/3` needles; all 4 C++ unit test binaries + 10/10 pytest passing):

| Tier & Workload (1× B5000) | `master @ 2475921` | `async-kv-cache` | Delta |
|---|---|---|---|
| **Normal `sat45`** (`65,536` GPU blocks, ABBA 2-run mean) | `75.22 t/m` (`107.69s`), `d2h=0.38s`, `h2d=0.19s`, warm `p90/p95/max = 4.74 / 5.84 / 27.49s` | **`75.43 t/m`** (`107.39s`), **`d2h=0.01s`, `h2d=0.00s`**, warm **`p90/p95/max = 4.10 / 4.57 / 8.61s`** | **+0.3% t/m**, **3.2× lower warm max**, `-0.56s` xfer stall |
| **Normal `inter12`** (`65,536` GPU blocks, ABBA 2-run mean) | `65.96 t/m` (`32.75s`), `d2h=0.07s`, `h2d=0.05s` | `65.62 t/m` (`32.92s`), **`d2h=0.00s`, `h2d=0.00s`** | parity (`-0.5%` noise), `0.00s` xfer stall |
| **CPU-Spill `sat45`** (`--gpu-mem-util 0.15`, `18,094` GPU blocks, `5K–17K` CPU block restores) | `68.94 t/m` (`65.35 / 72.53`), `alloc=16.18 / 3.66s`, `ITL mx=315 / 121ms`, warm `p90=19.8 / 14.8s` | **`74.79 t/m`** (`74.80 / 74.77`), **`alloc=0.60 / 0.61s`**, **`ITL mx=119ms`**, warm **`p90=10.23s`** | **+8.5% mean (+14.5% vs t1)**, **99.2% of unconstrained VRAM**, **27× lower alloc stall** |
| **Optane-Spill `inter12`** (`--gpu-mem-util 0.045 --host-ram-gb 0.4`, `/mnt/optane/kv`, `6.4K–9.2K` disk blocks + `34–35` disk tails) | `52.98 t/m` (`51.30 / 54.66`, `42.11 / 39.52s`), `alloc+free=6.67 / 5.54s`, warm `p90/p95=5.32 / 7.07s` | **`59.15 t/m`** (`59.15 / 59.14`, **`36.52s`**), **`alloc+free=0.72 / 0.81s`**, warm **`p90/p95=3.70 / 4.37s`** | **+11.6% t/m**, **8× lower alloc+free**, **-38% warm p95** |
| **Optane-Spill `sat45`** (`--gpu-mem-util 0.15 --host-ram-gb 1.5`, `/mnt/optane/kv`, matched `>2K` disk-block spill) | `67.50 t/m` (`119.99s`, `3,265` disk blks), `alloc+free=14.94s`, warm `p90/p95=18.52 / 29.27s` | **`69.42 t/m`** (`116.68s`, `5,542` disk blks), **`alloc+free=1.24s`**, warm **`p90/p95=15.76 / 22.72s`** | **+2.8% t/m** (+70% more disk reads), **12× lower alloc+free**, **-22% warm p95** |
| **Eviction-Stress `sat45`** (`--gpu-mem-util 0.15 --host-ram-gb 3.0`, no disk) | `29.32 t/m` (`276.30s`), cache hit `9.3% / 10.3%` T2+, warm `p50/p90=58.06 / 91.58s`, `alloc+free=4.75s` | **`34.17 t/m`** (`237.04s`), cache hit **`21.6% / 28.2%` T2+**, warm **`p50/p90=38.11 / 77.31s`**, **`alloc+free=0.29s`** | **+16.5% t/m (`-39.3s`)**, **2.74× higher T2+ cache hit**, **-34% warm p50** |

---

## Campaign 7: Full-Length Multi-Turn Trace Optimization (`autoresearch-c7-full-traces`, 2026-12-30)

**Target:** Optimize single-GPU Blackwell (`1× RTX PRO 5000 48 GB`) for full-length multi-turn coding-agent conversations (`full45`: 45 real agents × full histories = `1,462` turns, `2K–98.4K` prompts, `39.5M` prompt / `37.5M` cached / `1.95M` uncached / `~480K` completion tokens, `think_pause=2000ms`, `max_completion_tokens=1024`) while preserving or improving classic 3-turn `sat45`, `inter12`, and all quality/correctness gates (`--verify-ref 4/4 min_prefix=32`, 29K needle `3/3`, `0` failed requests, `100.0%` valid tool calls).

**Methodology:** Started from `master @ e44a63e` with `nsys` kernel profiling + standalone `cuBLASLt` heuristic probing + a 22s GPU microbenchmark suite (`bench_c7_micro`: prefill `T=256..4096` at `kv=0/32K`, verify `1×16..48×8` at `kv=2K/32K`, DFlash-2 `B=1..48` at `nd=7/15`) paired with a dual-GPU simultaneous `proxy10` workload (`2 × 450 = 900` turns across PCI 1 & PCI 3 in ~2 min to halve single-straggler `T=1.0` variance), followed by paired `full45`, `sat45`, `inter12`, 29K needle validation, and a 2-oracle blind code/performance audit.

### Campaign 7 Experiment Ledger (`proxy10` Primary Metric + Microbenchmarks)

| Run | Commit | Status | `proxy10` `turns/min` *(norm)* | Wall | Out Tok/s | `pre` / `ver` / `draft` | `accept` | Warm p99 / max | `draft B=32 nd=7` | Description & Key Finding |
|---:|---|---|---:|---:|---:|---|---:|---:|---:|---|
| 1 | `e44a63e` | **keep (base)** | 210.43 | 128.31s | 1,086.6 | 62.3 / 51.3 / 11.7s | 4.10 | 25.06 / 29.88s | 7.073 ms | Baseline (`master @ e44a63e`) |
| 2 | `194b1c5` | **keep** | 215.32 *(+2.3%)* | 125.40s | 1,121.2 | 62.5 / 49.0 / 11.6s | 4.07 | 25.54 / 27.21s | 6.901 ms | Bucketed `cuBLASLt` NVFP4 autotune (`M>=64`), `T<=512` verify CUDA graphs, `131072` global KV cap (`8.3s` odd-M tune tax) |
| 3 | `9dfbf93` | **keep** | 222.61 *(+5.8%)* | 121.29s | 1,140.4 | 61.8 / 46.8 / 10.9s | 4.01 | 22.34 / 28.33s | 6.889 ms | Coarsened `bucket_m` (`64/128/256` multiples): cut odd-M tune `8.30s → 1.61s` (`778 → 99` calls) |
| 4 | *(discard)* | discard | 216.88 | 124.49s | 1,150.5 | 59.6 / 51.2 / 11.5s | 4.62 | **6.36 / 14.11s** | 6.917 ms | `max_batch=48` + `mixed_cap=256` + `row_budget=256`: `max_batch=48` cut `pre` `-2.2s` & warm p99 `3.5×`, but `mixed_cap=256` crossed `T=128` tile cliff at `N=9..16` |
| 5 | *(discard)* | discard | 221.43 | 121.94s | 1,176.5 | 59.3 / 47.5 / 11.2s | 4.41 | **4.78 / 8.02s** | 6.809 ms | Piecewise verify (`N<=15` on `T=128`; `N>=16` up to `row_budget=384`): eliminated `N=9..16` cliff while keeping `max_batch=48` TTFT wins |
| 6–8 | *(crash/disc)* | discard | 221.19 *(227.43 norm)* | 122.07s | 1,190.1 | 60.8 / 49.1 / 10.1s | 4.40 | 6.01 / 11.30s | **4.915 ms** | Added DFlash-2 Stage A (`block_n=8` at `nd<=7` [paired A/B `4.81 vs 4.80` accept, `-27%` draft], `splits` up to `B<=16`, async `2K` ingest); upgraded harness to dual-GPU 900-turn mean |
| 9 | `3a91623` | **keep** | 225.94 *(226.02 norm)* | 119.50s | 1,148.9 | 59.1 / 48.9 / 9.3s | 4.45 | 5.36 / 7.66s | **4.545 ms** | Added SM120 DFlash-2 FP8 E4M3 ring KV (`kDfTileBK=64` double-buffered `mma_e4m3_m16n8k32`, 126 regs / 0 spills, saves `1.022 GB` [`~0.952 GiB`] VRAM at `B=48` & halves `tb_draft`) + fused pre-amax (`conv`, `draft_swiglu`) + Stage A + `max_batch=48` |
| 10 | `14b0118` | **keep** | 238.35 *(239.80 norm)* | 113.50s | 1,238.7 | 59.5 / 43.9 / 8.6s | 4.40 | 6.46 / 8.93s | 4.578 ms | Lowered L2-sliced MLP threshold `M>=1536 → M>=1024` (`+3.6%` to `+4.9%` microbench) + capped SM120 `row_budget=256` (`32×8` graphed) + kept standalone `N=17..19` on `16×8` (`T=128`) |
| 11 | `4b2d6b7` | **keep (final)** | **249.17** *(**247.92** norm, **+18.4%**)* | **108.37s** | **1,273.2** *(+17.2%)* | **59.2 / 40.1 / 8.1s** | **4.42** | **5.06 / 7.19s** *(**5.0× / 4.2×**)* | **4.581 ms** *(-35.2%)* | Post-oracle hardening: fixed ragged-tree `ng > fixed_graph_grid` (`220`) dropped-row bug in `model.cu:759`, made `cuBLASLt` autotune cold-aware (skipping L2-hot `<96 MB` weights at `M<=128`, recovering `-0.30 ms/step` on `16×8` verify: `22.56 → 22.26 ms`, adding `NVBLINK_DISABLE_NVFP4_AUTOTUNE=1`), scoped `max_batch=48` & FP8 draft ring strictly to `sm_120+`, removed inactive `extract_kernel` pre-amax on TP1 `lm_head` |

### Paired End-to-End Validation (`master @ e44a63e` vs Campaign 7, Single B5000 + Apple M5 Max `Splash` Reference)

All `nvblink` runs passed with `0` failed requests, `100.0%` valid tool calls, `--verify-ref` `prompts=4 failures=0 min_prefix=32` (default FP8 draft ring, `NVBLINK_DISABLE_DFLASH_FP8_KV=1`, and `NVBLINK_DISABLE_NVFP4_AUTOTUNE=1`), 29K needle `3/3` (`11,526 tok/s` prefill, `320.8 tok/s` decode, `2.94s`), synthetic ragged-tree `T=221 / 253 / 256` exact match (`0` ID mismatches, `0.000000` max logit diff vs `NVBLINK_DISABLE_PROP_SPLITS=1`), all 4 C++ unit tests, and `10/10` pytest:

| Workload | Metric | `master @ e44a63e` (1× B5000) | **Campaign 7** (1× B5000) | `Splash 1.9.3` (Apple M5 Max) | Delta (`C7` vs `master`) |
|---|---|---:|---:|---:|---|
| **`proxy10`** (900t dual-GPU mean) | `turns/min` / wall | 210.43 / 128.31s | **249.17** *(247.92 norm)* / **108.37s** | — | **+18.4%** *(+17.8% norm)*, `-20.0s` |
| | `ver_fwd` / `draft` / warm p99 | 51.25s / 11.69s / 25.06s | **40.07s / 8.10s / 5.06s** | — | **−21.8% ver / −30.7% draft / 4.95× p99** |
| **`full45`** (1,462t, `2K–98K`, `2000ms` think) | `turns/min` / wall *(GPU active)* | 183.58 / 477.8s *(469.9s)* `[P3: 179.54 / 488.6s]` | **184.79 / 474.7s *(454.2s)*** | 41.01 / 2,138.9s | **−3.3% to −5.4% GPU active** *(wall floored by 70-turn Agent 0's 138s think pause; **4.51×** vs Splash)* |
| | Agent span p50 / p75 / p90 | 281.2 / 372.8 / 407.7s | **250.8 / 322.6 / 383.2s** | — | **−10.8% p50 / −13.5% p75 / −6.0% p90** |
| | `sum req dec_s` / `ITL p50` | 8,454s / 15.07 ms | **7,431s / 12.47 ms** | — / 52.3 ms | **−12.1%** *(−13.1% vs P3)* / **−17.3% ITL** |
| | Warm TTFT p90 / p99 / max | 2.84 / 9.38 / 19.52s | **2.42 / 5.21 / 6.99s** | 103.2 / 193.4 / 279.5s | **−15% p90 / 1.80× p99 / 2.79× max** |
| | `pre` / `draft` / `global_kv` peak | 204.3s / 42.5s / `65,383/65,536` | **195.6s / 36.8s / `75,645/110,728`** | — | **−4.3% pre / −13.4% draft / 0 GPU KV evictions** |
| **`sat45`** (135t, cold server) | `turns/min` / wall / warm p90 / max | 75.69 / 107.02s / 4.26s / 8.43s | **76.12–76.34 / 106.1–106.4s / 3.32s / 5.59–6.94s** | 11.18 / 724.6s | **+0.6–0.9%** *(incl. 1.0s cold tune)*, **−22% warm p90** |
| **`inter12`** (36t, warm server) | `turns/min` / `ver_fwd` / `ITL p50` | 68.06 / 6.51s / 9.7 ms | **71.24 / 4.97s / 7.7 ms** | 10.98 / — / 11.4 ms | **+4.7% t/m / −23.7% ver / −20.6% ITL** |

### Campaign 7 Engineering Postmortems & Dead Ends Ruled Out

1. **`BQ=16` FP8 FlashAttention (RULED OUT, `−19%` to `−23%`):** Isolated PCI 3 microbenchmark proved `BQ=16` (1 CTA/SM, 64 KB SMEM, 0 spills) loses `−19%` to `−23%` on 32K prefill and `−6%` on 32K verify vs `BQ=8` (2 CTAs/SM, 48 KB SMEM) because 1 CTA/SM loses inter-CTA `__syncthreads()` barrier hiding while L2 already shares KV across paired `BQ=8` CTAs. Isolated SM120 FP8 MMA `f16` vs `f32` accumulate measured `572.5` vs `571.8 TFLOPS` (`1.00×`).
2. **L2-Hot `cuBLASLt` Autotune Trap on `<96 MB` Matrices (`down_proj` `M=128`):** Cold-rotating 16-layer probing proved all 8 `cuBLASLt` NVFP4 candidate algorithms are bit-exact (`hash=EXACT`) and every cold winner is in `results[0..3]`, but timing `down_proj` (`74.8 MB < 96 MB L2`) on a single L2-warm layer at `M=128` mis-selected a split-K algorithm (`56 µs` hot / `75 µs` cold) over cold-optimal `results[0]` (`70 µs` cold), costing `+0.30 ms/step`. Gating `M=128` tuning to `N*K >= 200M` (`gate_up`, `lm_head`, `fc`) and `M >= 192` for smaller weights immediately recovered the predicted `-0.30 ms` on `16×8` verify (`22.56 → 22.26 ms`).
3. **Target vs. Draft Precision & Timer Attribution:** Target precision (NVFP4 weights, FP8 KV, lossless ZE acceptance rule) is unchanged; DFlash-2 short-block (`block_n=8` at `nd <= 7`, `NVBLINK_DISABLE_DFLASH_SHORT_BLOCK=1`) and SM120 FP8 E4M3 ring KV (`NVBLINK_DISABLE_DFLASH_FP8_KV=1`) modify draft proposals only while preserving exact target distribution and `4/4 min_prefix=32` golden parity. Removing the blocking `cudaStreamSynchronize` from `ingest_context_batch` genuinely eliminates 256-row sync bubbles while shifting part of async ingest GPU execution time into the subsequent synchronizing phase timer (`pre_ing 2.39 → 0.79s`, `ver_post 2.76 → 1.10s`).
4. **Tail-Regime Audits (`nsys`, `NVBLINK_ZE_BETA`, `nd=7 vs 15`, 90K Tokenization):** `nsys --cuda-graph-trace=node` on standalone `1×16 / 2×16 / 4×16` verified that sustained HBM bandwidth (`~1,150–1,190 GB/s`) accounts for `13.6–14.4 ms` of the `17.0–17.8 ms` floor (`2×16` `17.04 ms` is actually faster than `2×8` `17.51 ms`, and `4×16` is only `+3.8%` over `4×8` for `+21%` higher accept, confirming `W=16` is optimal for `B <= 8`). Sweeping `NVBLINK_ZE_BETA ∈ {0.06, 0.125, 0.25, 0.5, 1.0}` confirmed `0.25` maximizes `proxy10` acceptance (`4.42` vs `4.26` at `0.125` and `4.16` at `0.06`), and Rust 110K-token prompt encoding measured `4.6 ms` (`24.1M tok/s`, non-bottleneck).

---

## Permanent Multi-GPU Topology Comparison (`6896c92` / `campaign6`)

Apples-to-apples comparison on the exact same 45-agent × 3-turn = 135-turn mixed TB2.1 workload (all runs: `0` failed requests, `100.0%` valid tool calls, `0` CPU/disk block restores):

| Topology | GPUs Used | `turns/min` | Wall | Uncached Prefill | Out Tok/s | TTFT p50 / p99 | Cache Hit | Accept | Scaling vs 1× B5000 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`muse-inference 0.1.0rc5` 1× B5000** *(DFlash)* | 1× B5000 | 13.23 | 612.4s | 4,935/s | 37.3/s | — | 6.1% | — | 0.18× |
| **`muse-inference 0.1.0rc5` 2× B5000** *(sticky proxy)* | 2× B5000 | 26.05 | 310.9s | 9,704/s | 74.7/s | 85.4s / 108.4s | 6.1% | — | 0.35× |
| **`nvblink` 1× Blackwell TP1** (`campaign6`, 3-run med) | 1× B5000 | **74.97 med** *(peak **76.28**)* | **108.0s** *(**106.2s**)* | **9,986/s** *(**10,161/s**)* | **199.1/s** *(**214.8/s**)* | **1.63s** / 100.3s | **66.2%** | **5.26** | 1.00× |
| **`nvblink` Blackwell TP2 + Ada/A4000 TP2** (`1,3\|0,2`, `71ce634`) | 4 GPUs (2 replicas) | **73.26** | 110.6s | 10,389/s | 204.4/s | 15.0s / 88.4s | 63.9% | 6.04 | 0.98× |
| **`nvblink` 2× Blackwell DP** (`--replicas "1\|3"`, `6896c92`) | 2× B5000 | **121.94** | 66.4s | 16,350/s | 345.1/s | **1.52s** / 48.7s | 66.0% | 4.54 | 1.63× |
| **`nvblink` 4-GPU Hetero Auto** (`1\|3\|0,2`, `6896c92`) | **All 4 GPUs (3 replicas)** | **135.00 med** *(peak **143.81**)* | **60.0s** *(peak **56.3s**)* | **18,300/s** *(peak **19,470/s**)* | **371.6/s** *(peak **387.0/s**)* | **1.55s** / 46.8s | **65.6%** | **5.42** | **1.80×** *(peak **1.92×**)* |

### Key Takeaways
1. **Independent DP beats PCIe TP2 for concurrent coding agents (+66%)**: `1|3` (`121.94 turns/min`) vastly outperforms `1,3|0,2` (`73.26 turns/min`) because speculative verification behaves like a narrow prefill whose 104 AllReduces per step add communication tax without doubling aggregate throughput.
2. **Older heterogeneous cards earn their keep when given INT4 W4A8, verify-row budgeting, and pull-based cold dispatch**: Running Meta's QAT INT4-g256 W4A8 natively on Ada + A4000 (`0,2`) with a `64`-row shared verify budget and calibrated shortest-eligible pull dispatch (`1.25× + 9.5s`) adds **+10.7% median (+17.9% peak)** throughput on top of 2× Blackwell DP (`1.90×` median / `2.02×` peak single Blackwell `71.09`).
3. **Measure wall-clock phases before declaring a silicon ceiling**: Campaign 2 appeared to be at 92–95% of peak until Phase X-Ray exposed `1.7–3.5s` of synchronous `cudaHostAlloc` tail allocations, `0.35–0.54s` of one-off remainder autotuning, and `2–5s` of Turn-0 push-routing imbalance — unlocking another **+7.2% median (+14.2% peak)** on 4 GPUs and **+9.2%** on 1× Blackwell (`65.10 → 71.09 turns/min`).
4. **Lossless Zero Entropy Speculative Decoding (`arXiv:2612.25280`) + vectorized `topk64` + sparse `L=51` are pure exact wins**: Zero Entropy lifted stochastic `mean_accept_len` `+17.1%` with zero extra drafter passes; vectorized zero-`tanhf` pigeonhole `topk64` hit `108 µs/launch` on Blackwell (`0` exact mismatches across `sm_86/89/120`, lifting 29K decode to `322–324 tok/s`); and zero-copy `[K, V]` slicing + logit-row-only `L=51` eliminated nearly all dead final-layer compute across intermediate, packed/finishing, and mixed prefill+verify chunks.
5. **Packed prefill + shared system-prompt checkpoints + late-binding pull dispatch dominate serving latency**: Together they lifted `nvblink` from `100.35 → 135.00` 6-run median (`143.81` peak) `turns/min`, cut median TTFT **4.3×** (`6.64s → 1.55s`), and slashed warm Turn-1+ p90 TTFT **2.5–4×** (`10.59s → 2.61–4.38s`) — while early mixed prefill+verify (`C2 #6`, `C3 #7`) lost only because it exceeded `M=4096` alignment and broke sparse `L=51` skipping.
6. **Eliminate mid-batch dispatch cliffs and L2 spills before adding speculation complexity (Campaign 4)**: Profiling `T = 16..192` exposed a `4.1×` SM120 verify cliff at `M = 17..64` (`launch_gemv_m64` vs cuBLASLt NVFP4), while bit-exact L2-sliced `gate_up → SwiGLU → NVFP4` (`26 MiB` L2-resident slices) and parallelized DFlash-2 `selector_kernel` (warp-shuffle reductions + parallel ZE race/argmax, preserving lossless speculation and golden parity) delivered clean gains (`+3.6%` median / `+5.3%` peak 45-agent saturated, **`+11.3%`** 12-agent interactive, `11,613 tok/s` 29K prefill) without the verify-latency tax of 32-node trees or the complexity of n-gram copy indices (which only added `0.10–0.47%` extra accepted tokens on top of DFlash-2 + ZE).
7. **Respect the 300W TDP power wall and fix non-power-capped kernel + scheduler cliffs (Campaign 5)**: On a 300W Blackwell, custom fused TMA MLPs throttle `+17.9%` into the same watts-per-FLOP ceiling as L2-sliced cuBLASLt, and >48 KiB attention kernels lose critical 2-CTA/SM occupancy. The real end-to-end wins came from eliminating 29M `powf` calls in FP8 QK-RoPE (`-66%`), eliminating 59% idle threads in `swiglu_slice_to_nvfp4` (`-29%`), `FMA-softmax`, fixed-grid proportional global attention splits, zero-spill 512-thread pigeonhole DFlash-2 `top64_kernel` (`5.7×–9.3×`), 110-SM `M<=16` W4A16 GEMV occupancy, and backlog-gated fair 1:1 warm-TTFT cut-in (`sat45` median `72.63 → 73.28 turns/min`, peak `74.03`, **warm p90 TTFT `37.4s → 6.15s`**, **median TTFT `3.48s → 1.45s`**, greedy `inter12` **`+2.29%`**).
8. **Amortize cold-weight verify sweeps into fixed-`M=4096` prefill and cap standalone verify at the `T=128` M-tile boundary (Campaign 6)**: Once prefill is pinned at 300W TDP (`~759 TFLOP/s` GEMM), the largest remaining throughput sink is standalone speculative verification's `13.1 ms` weight-streaming intercept and `+5.2 ms` `T=128→136` cuBLASLt M-tile cliff. Mixed Prefill+Verify v3 (`T_pre + T_dec <= 4096` with sparse `L=51` preserved and `>2K` batched draft ingest) plus `M=128` mixed `16/8` / `N>=16` `width=8` standalone verify and a bounded returning-warm quantum lifted `sat45` another **`+2.43%` (`73.19 → 74.97` med, peak `76.28`; `+3.22%` / `+5.03%` over `master`)**, cut `ver_fwd` `-36.8%`, and slashed warm `p95` TTFT **`8.36×`** (`45.96s → 5.50s` on `sat45`) and **`3.61×`** (`12.51s → 3.47s` on `inter12`).
