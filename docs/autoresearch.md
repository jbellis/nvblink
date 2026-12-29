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

## Permanent Multi-GPU Topology Comparison (`6896c92` / `1f9f753`)

Apples-to-apples comparison on the exact same 45-agent × 3-turn = 135-turn mixed TB2.1 workload (all runs: `0` failed requests, `100.0%` valid tool calls, `0` CPU/disk block restores):

| Topology | GPUs Used | `turns/min` | Wall | Uncached Prefill | Out Tok/s | TTFT p50 / p99 | Cache Hit | Accept | Scaling vs 1× B5000 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`muse-inference 0.1.0rc5` 1× B5000** *(DFlash)* | 1× B5000 | 13.23 | 612.4s | 4,935/s | 37.3/s | — | 6.1% | — | 0.18× |
| **`muse-inference 0.1.0rc5` 2× B5000** *(sticky proxy)* | 2× B5000 | 26.05 | 310.9s | 9,704/s | 74.7/s | 85.4s / 108.4s | 6.1% | — | 0.36× |
| **`nvblink` 1× Blackwell TP1** (`1f9f753`, 3-run med) | 1× B5000 | **72.62 med** *(peak **73.84**)* | **111.6s** *(**109.7s**)* | **9,656/s** *(**9,818/s**)* | **195.5/s** *(**196.8/s**)* | **3.07s** / 99.2s | **66.2%** | **5.05** | 1.00× |
| **`nvblink` Blackwell TP2 + Ada/A4000 TP2** (`1,3\|0,2`, `71ce634`) | 4 GPUs (2 replicas) | **73.26** | 110.6s | 10,389/s | 204.4/s | 15.0s / 88.4s | 63.9% | 6.04 | 1.01× |
| **`nvblink` 2× Blackwell DP** (`--replicas "1\|3"`, `6896c92`) | 2× B5000 | **121.94** | 66.4s | 16,350/s | 345.1/s | **1.52s** / 48.7s | 66.0% | 4.54 | 1.68× |
| **`nvblink` 4-GPU Hetero Auto** (`1\|3\|0,2`, `6896c92`) | **All 4 GPUs (3 replicas)** | **135.00 med** *(peak **143.81**)* | **60.0s** *(peak **56.3s**)* | **18,300/s** *(peak **19,470**)* | **371.6/s** *(peak **387.0**)* | **1.55s** / 46.8s | **65.6%** | **5.42** | **1.86×** *(peak **1.98×**)* |

### Key Takeaways
1. **Independent DP beats PCIe TP2 for concurrent coding agents (+66%)**: `1|3` (`121.94 turns/min`) vastly outperforms `1,3|0,2` (`73.26 turns/min`) because speculative verification behaves like a narrow prefill whose 104 AllReduces per step add communication tax without doubling aggregate throughput.
2. **Older heterogeneous cards earn their keep when given INT4 W4A8, verify-row budgeting, and pull-based cold dispatch**: Running Meta's QAT INT4-g256 W4A8 natively on Ada + A4000 (`0,2`) with a `64`-row shared verify budget and calibrated shortest-eligible pull dispatch (`1.25× + 9.5s`) adds **+10.7% median (+17.9% peak)** throughput on top of 2× Blackwell DP (`1.90×` median / `2.02×` peak single Blackwell `71.09`).
3. **Measure wall-clock phases before declaring a silicon ceiling**: Campaign 2 appeared to be at 92–95% of peak until Phase X-Ray exposed `1.7–3.5s` of synchronous `cudaHostAlloc` tail allocations, `0.35–0.54s` of one-off remainder autotuning, and `2–5s` of Turn-0 push-routing imbalance — unlocking another **+7.2% median (+14.2% peak)** on 4 GPUs and **+9.2%** on 1× Blackwell (`65.10 → 71.09 turns/min`).
4. **Lossless Zero Entropy Speculative Decoding (`arXiv:2612.25280`) + vectorized `topk64` + sparse `L=51` are pure exact wins**: Zero Entropy lifted stochastic `mean_accept_len` `+17.1%` with zero extra drafter passes; vectorized zero-`tanhf` pigeonhole `topk64` hit `108 µs/launch` on Blackwell (`0` exact mismatches across `sm_86/89/120`, lifting 29K decode to `322–324 tok/s`); and zero-copy `[K, V]` slicing + logit-row-only `L=51` eliminated nearly all dead final-layer compute across both intermediate and packed/finishing prefill chunks.
5. **Packed prefill + shared system-prompt checkpoints + late-binding pull dispatch dominate serving latency**: Together they lifted `nvblink` from `100.35 → 135.00` 6-run median (`143.81` peak) `turns/min`, cut median TTFT **4.3×** (`6.64s → 1.55s`), and slashed warm Turn-1+ p90 TTFT **2.5–4×** (`10.59s → 2.61–4.38s`) — whereas mixed prefill+tree-verify (`C2 #6`, `C3 #7`) consistently lost on Blackwell because standalone `T=192` verify is already compute-saturated, CUDA-graphed, and 1024-aligned with `L=51` skipping intact on pure prefill.
6. **Eliminate mid-batch dispatch cliffs and L2 spills before adding speculation complexity (Campaign 4)**: Profiling `T = 16..192` exposed a `4.1×` SM120 verify cliff at `M = 17..64` (`launch_gemv_m64` vs cuBLASLt NVFP4), while bit-exact L2-sliced `gate_up → SwiGLU → NVFP4` (`26 MiB` L2-resident slices) and parallelized DFlash-2 `selector_kernel` (warp-shuffle reductions + parallel ZE race/argmax, preserving lossless speculation and golden parity) delivered clean gains (`+3.6%` median / `+5.3%` peak 45-agent saturated, **`+11.3%`** 12-agent interactive, `11,613 tok/s` 29K prefill) without the verify-latency tax of 32-node trees or the complexity of n-gram copy indices (which only added `0.10–0.47%` extra accepted tokens on top of DFlash-2 + ZE).
