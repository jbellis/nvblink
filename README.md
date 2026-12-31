# nvblink

Fast, heterogeneous multi-GPU C++20/CUDA inference engine and OpenAI-compatible serving backend for **Muse 1.5 Glimmer 30B** (`Muse-Glimmer-1.5-30B-NVFP4` on Blackwell + automatic `Muse-Glimmer-1.5-30B-INT4` on Ada/Ampere, paired with DFlash-2 + lossless **Zero Entropy Speculative Decoding**).

Zero PyTorch / vLLM / CUTLASS / NCCL runtime dependencies: links only `cudart`, `cublas`, `cublasLt`, `cuda_driver`, and `pthread`, paired with an async `aiohttp` OpenAI router that plans and load-balances across mixed-architecture NVIDIA GPUs (Ampere `sm_86`, Ada `sm_89`, Blackwell `sm_120a`, etc.).

---

## Benchmarks

Workstation hardware: **2× RTX PRO 5000 Blackwell 48 GB** (`sm_120`, P2P, 1,238 GB/s) + **1× RTX 4000 Ada 20 GB** (`sm_89`, 335 GB/s) + **1× RTX A4000 16 GB** (`sm_86`, 406 GB/s), Threadripper PRO 9985WX, CUDA 13.5, with an **Apple Mac Studio M5 Max** (40-core GPU, 48 GB unified memory) reference for `Splash`. Every replay comparison shown here completed with **0 failed requests** and **100.0% valid non-truncated tool calls** under `T=1.0, top_p=0.95, top_k=64`.

### Single-GPU Engine Comparison (`1× RTX PRO 5000 Blackwell`)

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/charts/single-gpu-engines-narrow-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/charts/single-gpu-engines-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/single-gpu-engines-dark.svg">
  <img src="docs/charts/single-gpu-engines-light.svg" alt="Single-device coding-agent replay throughput in turns/min across nvblink Campaign 6, Infernix, Basalt v0.12, kaiLLM 0.1, muse-inference, and Apple M5 Max Splash 1.9 on 45-agent saturated and 12-agent interactive workloads. nvblink leads at 75.0 median (76.3 peak) saturated and 63.1 median (64.7 peak) interactive, 1.3x to 5.7x faster than Blackwell peers and 5.7x to 6.7x faster than M5 Max Splash.">
</picture>

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/charts/latency-footprint-narrow-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/charts/latency-footprint-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/latency-footprint-dark.svg">
  <img src="docs/charts/latency-footprint-light.svg" alt="Warm Turn-1+ TTFT (p50 to p90 log scale) for 45-agent saturated and 12-agent interactive replays alongside 45-agent peak memory in GiB across engines. nvblink Campaign 6 keeps 45-agent returning-agent p90 TTFT under 5s (1.37s to 4.63s) and reaches a 3.68s median run max interactively (0.62s p50, 3.24s p90) in 35.9 GiB VRAM.">
</picture>

Each engine presents distinct tradeoffs on a single device: **`nvblink`** (Campaign 6, `B=32`) leads sustained throughput on both saturated (**1.52×** med / **1.55×** peak vs `Infernix`, **1.64×** vs `Basalt`, **3.16×** vs `kaiLLM`, **5.67×** vs `muse-inference`, **6.71×** vs M5 Max `Splash`) and interactive (**1.31×** to **5.75×**) replays while keeping 45-agent returning-agent p90 TTFT at **4.63 s** and interactive warm TTFT at **0.62 s** p50 / **3.68 s** median run maximum. **`Basalt v0.12`** stands out for minimal VRAM (**22.0–25.2 GiB**), batch-invariant outputs, and the lowest warm Turn-1+ p90 TTFT (`2.27 s` saturated, `1.29 s` interactive); **`Infernix`** leads 12-agent cold TTFT (`5.8 s`) with built-in n-gram + DFlash-2 speculation; **`kaiLLM`** brings broad GGUF/`kaiPTQ` support on vLLM V1 without requiring native NVFP4 checkpoints; and **`Splash`** sustains smooth **11.4–16.8 ms** decode ITL in `20.4–31.7 GiB` unified memory on Apple Silicon, limited primarily by prefill compute (`~1.48K tok/s`).

### Full-Length 1,462-Turn Coding Traces (`2K–98K` Context) & Campaign 7 Gains

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/charts/full-trace-1462-narrow-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/charts/full-trace-1462-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/full-trace-1462-dark.svg">
  <img src="docs/charts/full-trace-1462-light.svg" alt="Full-length 1,462-turn coding-agent trace throughput comparing nvblink Campaign 7 (184.8 turns/min, 7.9 min wall, 1,009 output tok/s) vs Splash 1.9 on Apple M5 Max (41.0 turns/min, 35.6 min wall, 222 output tok/s, 4.51x), plus Campaign 7 improvements over pre-C7 master: proxy10 throughput +18.4% raw / +17.8% norm (mean of two simultaneous 450-turn B5000 runs vs 1x450t base), full45 warm TTFT tail 2.8x lower max and 1.8x lower p99, agent completion span -13.5% p75 and -10.8% p50, and decode ITL p50 -17.3% on full45 and -20.6% on warm inter12.">
</picture>

Unclipped 45-agent conversations span **39.5M prompt tokens** (`95.0%` cache hit, `1.95M` uncached prefill, `~480K` completion tokens, `2,000 ms` nominal think pause with `0.8–1.2×` jitter, `max_completion_tokens=1024`). Full-trace wall throughput moved from `183.58` to **184.79 turns/min** (`+0.7%`) because 70-turn Agent 0 spends **~138 s** in nominal client think pauses (69 pauses averaging `2 s`), while Campaign 7 (`14b0118`: SM120 FP8 DFlash-2 draft ring, `T <= 512` verify CUDA graphs, `48`-slot concurrency, and `131K` global KV block ceiling) cut full-trace max warm TTFT **2.8×** (`19.52 s → 6.99 s`), summed request decode time **−12.1%** (`8,454 → 7,431 s`), and GPU-active time `469.9 → 454.2 s` with **zero GPU KV evictions** (`75.6K / 110.7K` blocks). On the 10-turn `proxy10` workload (`4b2d6b7`, adding cold-aware `cuBLASLt` NVFP4 autotune), per-GPU throughput averaged across two simultaneous 450-turn B5000 runs rose **+18.4%** raw (**+17.8%** normalized) over the `1×450t` pre-C7 baseline (`210.43 → 249.17 turns/min`).

### Multi-GPU & Heterogeneous 4-GPU Workstation Scaling

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/charts/multi-gpu-scaling-narrow-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/charts/multi-gpu-scaling-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/multi-gpu-scaling-dark.svg">
  <img src="docs/charts/multi-gpu-scaling-light.svg" alt="Multi-GPU 45-agent x 3-turn saturated replay throughput across 1 to 4 workstation GPUs: nvblink 4-GPU Hetero Auto (6896c92) reaches 135.0 turns/min median (60.0s, 5.18x baseline; peak 143.8, 56.3s), 2x Blackwell DP (6896c92) 121.9 (66.4s, 4.68x), 1x Blackwell TP1 (Campaign 6) 75.0 median (108.0s, 2.88x; peak 76.3), 4-GPU Dual TP2 (71ce634) 73.3 (110.6s, 2.81x), muse-inference 2x B5000 baseline 26.1 (310.9s, 1.00x), nvblink v0 initial port (1f43540) 19.3 (418.9s, 0.74x), and muse-inference 1x B5000 13.2 (612.4s, 0.51x).">
</picture>

Two independent TP=1 Blackwell replicas (`1|3`, `6896c92`) reach **121.9 turns/min** — **+66%** ahead of the earlier 4-GPU Dual TP=2 topology (`1,3|0,2`, `71ce634`, `73.3 turns/min`, which differs in build, replica routing, and TP=2 PCIe AllReduce overhead) — while adding the heterogeneous Ada 4000 + Ampere A4000 INT4 TP=2 pair via late-binding pull dispatch on the same `6896c92` build (`1|3|0,2`) adds **+10.7% median (+17.9% peak)** with observed warm Turn-1+ TTFT p50/p90 of **0.88–1.11 s / 2.61–4.38 s**.

### Ada + Ampere TP=2 Engine Comparison (`nvblink` vs `QEngine`)

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/charts/ada-ampere-qengine-narrow-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/charts/ada-ampere-qengine-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/ada-ampere-qengine-dark.svg">
  <img src="docs/charts/ada-ampere-qengine-light.svg" alt="Ada 20 GB plus A4000 16 GB TP=2 engine comparison on Muse-Glimmer-1.5-30B-INT4 with DFlash-2. On 45-agent saturated replay, nvblink INT4/INT8 reaches 18.43 turns/min (1.15x default QEngine at 16.04, +5.4% vs FP16 at 17.49). On 12-agent interactive replay, nvblink INT4/INT8 reaches 17.74 turns/min (1.17x default QEngine at 15.19, 1.38x QEngine --kv-bits 16 with 4-bit global and FP16 local KV at 12.83, +4.4% vs FP16 at 17.00), with 3.79s to 5.45s warm TTFT (2.9x lower p90 than QEngine's 5.61s to 15.8s). On 45-agent GPU KV capacity, nvblink INT4/INT8 holds 3.15M tokens in 32.3 GiB peak VRAM (1.77x QEngine's 1.78M in 34.7 GiB).">
</picture>

Exact apples-to-apples comparison across the **two non-Blackwell GPUs** — **1× RTX 4000 Ada 20 GB (`sm_89`) + 1× RTX A4000 16 GB (`sm_86`)** (PCIe Gen4 x16, `p2p=no`, host-RAM TP=2 exchange) — serving Meta's identical `Muse-Glimmer-1.5-30B-INT4` + `Muse-Glimmer-1.5-30B-INT4-assistant` checkpoints via `bench/bench_agents_89.py` (`T=1.0, top_p=0.95, top_k=64`, `max_completion_tokens=256`, `0` failed requests and `100.0%` valid non-truncated tool calls across every run). **`nvblink`** (`0.63/0.37` split, DFlash-2 + ZE, `kv=INT4/INT8`) leads total throughput on both saturated (**1.15×**, `18.43` vs `16.04 turns/min`, `+17.8%` output tok/s, `+15.4%` uncached prefill) and interactive (**1.17×** vs default QEngine, **1.38×** vs `--kv-bits 16`) workloads, interactive warm TTFT (median **`3.79 s` vs `5.61 s`**, p90 **`5.45 s` vs `15.8 s`**), cold 29K prefill (`2,754` vs `2,351 tok/s`), GPU KV capacity (**`98,352` blocks = `3.15M` tokens vs `1.78M`**, `0` CPU block restores on `sat45`), and peak VRAM (**`32.3 GiB` vs `34.7 GiB`**), with INT4/INT8 KV adding `+5.4%` (saturated) / `+4.4%` (interactive) `turns/min` over `nvblink`'s own FP16 KV fallback. **`QEngine v2.7.3`** leads saturated warm TTFT (`4.62 s / 11.2 s` vs `5.48 s / 13.5 s`), decode ITL (`46.7 ms` vs `190.7 ms` saturated, `23.4 ms` vs `70.0 ms` interactive), interactive cold TTFT (`28.6 s` vs `39.1 s`) via queue-aware prefill splitting, single-stream 29K decode (`295.4` vs `253.3 tok/s` SSE; primarily from QEngine's bandwidth-balanced 50/50 split vs `nvblink`'s prefill-optimal `0.63/0.37` split on Ada's 335 GB/s vs A4000's 406 GB/s bus), and bit-identical deterministic outputs (`21,254` / `6,076` tokens across repeats).

<details>
<summary><strong>Ada + Ampere TP=2 exact benchmark tables (nvblink vs QEngine)</strong></summary>

#### 45-Agent × 3-Turn Saturated Coding-Agent Replay (135 turns, `think_pause=100ms, stagger=20ms`)

| Engine (Ada 20G + A4000 16G TP=2) | KV / Config | `turns/min` | Wall | Uncached Prefill | Output Tok/s | Turn 2+ Cache Hit | Warm TTFT p50 / p90 | ITL p50 | Peak VRAM | vs `nvblink` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nvblink`** (`0.63/0.37` split, DFlash-2 + ZE) | **INT4 global / INT8 local**, `B=24`, `c=2048` | **18.43** *(`18.42 / 18.43`)* | **439.6s** | **2,454 tok/s** | **49.6 tok/s** | 93.0% | 5.48s / 13.5s | 190.7 ms | **32.3 GiB** *(18.3+14.0)* | **1.00×** |
| **`nvblink` (FP16 KV)** (`NVBLINK_DISABLE_INT8_KV=1`, `0.63/0.37` split, 1 run) | FP16 KV, `B=24`, `c=2048` | **17.49** | 463.2s | 2,329 tok/s | 47.5 tok/s | 93.0% | 5.58s / 18.4s | 207.9 ms | 34.3 GiB *(19.2+15.2)* | 0.95× *(INT4/INT8 **+5.4%**)* |
| **`QEngine v2.7.3`** (`f5d940a`, default `s=16`, DFlash-2 screened) | 4b global / 8b local KV, INT8 attn | **16.04** *(`16.04 / 16.04`)* | 505.0s | 2,126 tok/s | 42.1 tok/s | **93.1%** | **4.62s / 11.2s** | **46.7 ms** | 34.7 GiB *(19.3+15.4)* | 0.87× *(nvblink **1.15×**)* |

#### 12-Agent × 3-Turn Interactive Think-Time Workload (36 turns, `think_pause=2000ms, stagger=500ms`)

| Engine (Ada 20G + A4000 16G TP=2) | KV / Config | `turns/min` | Wall | Uncached Prefill | Output Tok/s | Turn 2+ Cache Hit | Warm TTFT p50 / p90 | Cold TTFT p50 | ITL p50 | Peak VRAM | vs `nvblink` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nvblink`** (`0.63/0.37` split, DFlash-2 + ZE) | **INT4 global / INT8 local**, `B=24` | **17.74** *(`17.84 / 17.65`)* | **121.7s** | **2,318 tok/s** | **44.6 tok/s** | **93.6%** | **3.79s / 5.45s** | 39.1s | 70.0 ms | **32.2 GiB** *(18.3+13.9)* | **1.00×** |
| **`nvblink` (FP16 KV)** (`NVBLINK_DISABLE_INT8_KV=1`, `0.63/0.37` split, 1 run) | FP16 KV, `B=24` | **17.00** | 127.1s | 2,221 tok/s | 43.4 tok/s | **93.6%** | 4.03s / 5.73s | 40.7s | 70.6 ms | 34.2 GiB *(19.1+15.1)* | 0.96× *(INT4/INT8 **+4.4%**)* |
| **`QEngine v2.7.3`** (`f5d940a`, default `s=16`, DFlash-2 screened) | 4b global / 8b local KV, INT8 attn | **15.19** *(`15.18 / 15.20`)* | 142.2s | 1,978 tok/s | 42.7 tok/s | **93.6%** | 5.61s / 15.8s | **28.6s** | **23.4 ms** | 34.6 GiB *(19.3+15.3)* | 0.86× *(nvblink **1.17×**)* |
| **`QEngine v2.7.3`** (`f5d940a`, `--kv-bits 16`, Meta scheme) | 4b global / FP16 local KV | **12.83** | 168.3s | 1,671 tok/s | 34.0 tok/s | **93.6%** | 4.31s / 12.6s | 35.0s | 28.8 ms | 34.6 GiB *(19.3+15.4)* | 0.72× *(nvblink **1.38×**)* |

</details>

### Single-Stream Long-Context & Golden Parity

- **29K Needle-in-a-Haystack (`bench/check_needle_32k.py`, Blackwell TP=1, `kv=FP8`)**: **11,526 tok/s** prefill, **320.8 tok/s** decode, **2.94 s** wall, **3/3 needles** on Campaign 7 (historical Campaign 5–6 range: `11,609–11,701 tok/s` prefill, `305.7–325.8 tok/s` decode, `2.92–2.95 s`, `128/128` exact golden prefix on `M=1`/`M=8`; `M=16` `UB=2` `down_proj` GEMV shifts a near-tie phrasing at token 5 while retrieving `3/3` needles).
- **29K Needle-in-a-Haystack (Ada+A4000 TP=2, `~28.9K` prompt, `T=0`, `3/3 needles` every run, warmup run excluded)**: `nvblink` (`master`, `kv=INT4/INT8`, `0.63/0.37`) **2,754 tok/s** prefill, **253.3 tok/s** decode, **10.95 s** wall via OpenAI SSE (`2,827 tok/s` prefill / `161.5 tok/s` decode / `11.02 s` direct CLI engine); the FP16-KV fallback (`NVBLINK_DISABLE_INT8_KV=1`) measures `2,665` / `214.3 tok/s` / `11.40 s` SSE and `2,684` / `161.6 tok/s` / `11.64 s` direct; `QEngine v2.7.3` (`4b/8b` KV + INT8 attn) **2,351 tok/s** prefill, **295.4 tok/s** decode, **12.58 s** wall (SSE).
- **2.25K SWA Boundary (`long_swa_boundary`)**: Blackwell TP=1 **10,688 tok/s** prefill, **524.1 tok/s** greedy DFlash-2 decode (`accept=10.67`); Ada+A4000 TP=2 **3,022 tok/s** prefill (`0.63` split, `kv=INT4/INT8`; `2,959` FP16 KV vs `2,029` pre-campaign).
- **Golden Parity (`bench/reference_outputs.json`, pass criterion: step-0 top-1 match and `>= 4/32` greedy prefix match)**: **0 failures** across Blackwell TP=1 (`kv=FP8`, default FP8 draft ring and FP16 fallback) and Ada+A4000 TP=2 (`--tp-split 0.63`): `kv=FP16` (`NVBLINK_DISABLE_INT8_KV=1`) matches `32/32` on `short_fact`/`code_fib`/`math_step` and `11/32` on `long_swa_boundary` (`min=11`, `mean=26.8`); `kv=INT4/INT8` (default and `NVBLINK_DISABLE_INT8_KV=0`) matches `5/32` on `short_fact`, `32/32` on `code_fib`, `26/32` on `math_step`, and `11/32` on `long_swa_boundary` (`min=5`, `mean=18.5`).

<details>
<summary><strong>Benchmark methodology, repeatability &amp; peer engine tuning notes</strong></summary>

- **Trace workloads:** All single-GPU and multi-GPU comparisons run `bench/bench_agents_89.py` (`T=1.0, top_p=0.95, top_k=64`, seeded per `(agent, turn)`, nominal think pauses multiplied by seeded `0.8–1.2×` jitter): **45-agent saturated** (`135` turns, `2K–70K` prompts, `100 ms` nominal think pause, `20 ms` stagger, `max_completion_tokens=256`), **12-agent interactive** (`36` turns, `2,000 ms` nominal pause, `500 ms` stagger, `max_completion_tokens=256`), and **`full45`** (`1,462` unclipped turns, `2K–98.4K` prompts, `2,000 ms` nominal pause, `max_completion_tokens=1024`).
- **Repeatability & build provenance:** `nvblink` 4-GPU Hetero Auto (`6896c92`, end of Campaign 3) was measured across 6 independent cold-server runs (`143.81, 137.46, 135.30, 134.70, 133.94, 133.01 turns/min`; median `135.00` / `60.0 s`, peak `143.81` / `56.3 s`, mean `136.37`, `18,300` uncached prefill tok/s, `371.6` out tok/s, `TTFT p50/p99 = 1.55 s / 46.8 s`, `accept=5.42`); `2× Blackwell DP` (`1|3`, `121.94`) ran on `6896c92`, and `4-GPU Dual TP2` (`1,3|0,2`, `73.26`) ran on `71ce634`. Single-Blackwell (`campaign6`, `B=32`, `35.9 GiB`) was measured across 3 thermally-matched paired ABBAAB cold-server runs (`75.05, 74.97, 74.73 turns/min`; median `74.97` / `108.0 s`, cool-start peak `76.28` / `106.2 s`, `9,986` uncached tok/s, `199.1` out tok/s, `93.0%` Turn 2+ cache hit, `warm TTFT p50/p90/p95 = 1.37 / 4.63 / 5.50 s`, `accept=5.26`; `inter12` median `63.12` / trial 2 `64.65`, warm TTFT `0.62 s` p50 / `3.24 s` p90 / `3.68 s` median run max). Campaign 7 `full45` (`184.79 turns/min`), cold `sat45` (`76.12–76.34`, warm p90 `3.32 s`), and warm `inter12` (`71.24 turns/min`, `7.7 ms` ITL vs pre-C7 warm `68.06` / `9.7 ms`) were measured at `14b0118`; `proxy10` (`249.17` raw / `247.92` norm, mean of two simultaneous 450-turn B5000 runs vs `1×450t` base `210.43`) was measured at `4b2d6b7` (adding cold-aware autotune and the ragged-tree fix).
- **`Infernix`** (`main @ 7fcd14346`, Release Linux build, CUDA 13.5 `120a-real`): served Meta's exact local NVFP4 + DFlash-2 checkpoints. Swept `--max-concurrency 4/8`, `--prefill-chunk 2048`, `--spec auto` vs `--spec dflash2 --draft-tokens auto --ngram-draft-tokens auto` (best), `--prefill-groups off`, and `--kv-dtype fp8` (`44.53 turns/min`, slower than default FP16 KV). Measured `49.54 / 48.99` (`49.27` mean, `164.4 s`, `6,705` uncached tok/s, `91.9%` Turn 2+ hit) on `sat45` and `48.28` (`44.7 s`, `93.6%` Turn 2+ hit, `5.8 s` cold TTFT p50) on `inter12`.
- **`Basalt v0.12.0`** (`d9dec2364a`, Release `-DBASALT_MODELS=museglimmer`): converted directly from the exact same local Meta NVFP4 + DFlash-2 checkpoints. Swept `--max-running 8/15/16/32` (`44.31 / 45.64 / 45.73 / 45.71`), `--kv fp8/fp16/int8/nvfp4` (`45.73 / 44.38 / 44.40 / 44.94` — `--kv fp8` was fastest and most compact), and `--no-grammar` (`45.79`, identical). Passed `--answer-room 0` (matching `nvblink`/`Infernix` completion lengths at `~22K` tokens), `--prompt-cache-root 512` (matching `93.0% / 93.6%` Turn 2+ cache hit), and `--conversation-cache-mib 49152 --conversation-cache-slots 64 --checkpoint-pool-mib 8192`. Measured `45.73 / 45.85` (`45.79` mean, `176.9 s`) on `sat45` and `40.92 / 41.95` (`41.44` mean, `52.1 s`, `22.0 GiB`) on `inter12`.
- **`kaiLLM 0.1.0rc6`** (`main @ 9637913`, vLLM V1 + GGUF/Humming/ITQ plugin, 23 verified `sm120` native assets): serves GGUF/`kaiPTQ` checkpoints rather than Meta's safetensors NVFP4 (and unpacks NVFP4 GGUFs to 5-bit dequant rather than native FP4 tensor cores). Swept documented flagship Glimmer checkpoints with Meta's `Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash-2 (`num_speculative_tokens=15, draft_sample_method=probabilistic`) and official `muse_glimmer` tool/reasoning parsers on `inter12`: `Dondon Q3_K_S` Humming WNA16 + BF16 KV (`18.33`) / FP8 KV (`19.27`), `VLLM_GGUF_BACKEND=compact` (`15.08` / `15.89`), `Chimachima IQ2_M` kaiPTQ ITQ (`11.40` BF16 / `15.36` INT8), and in-place Humming W4A8 `KAILLM_ACT_QUANT_DENSE=pres_fp8_tok` (`20.33`) vs `pres_i8_tok` (`22.80 / 23.28` best). Winning `pres_i8_tok` + `17 GB` FP8 KV (`23.76 GiB` weights, `990,661` KV tokens, `0` preemptions) scored `23.83 / 23.55` (`23.69` mean, `341.9 s`) at `c=16` vs `23.66` at `c=32`, with `66.3%` (`sat45`) / `66.6%` (`inter12`) all-turn prefix hit rates via Prometheus metrics (comparable to `nvblink`'s `~66.2%–66.6%`).
- **`muse-inference 0.1.0rc5`** (`Muse-Glimmer-1.5-30B-ExecuTorch/cuda-nvfp4-text/model.pte`, native `sm120` CUDA AOTI + Helion prefill + captured CUDA graphs): run with `--dflash --dflash-n-draft 15 --concurrency 4 --prefix-cache-entries 8` (the max allowed by the `.pte`'s `--max-kv-seqs=16` cap) behind an async sticky-prefix queueing proxy (`26.05 turns/min` on `2× B5000`; `13.23` with DFlash / `13.51` without DFlash on `1× B5000`; `6.1%` all-turn cache hit under the 8-entry GPU cap; cannot run on Ada 4000 or Ampere A4000).
- **`Splash 1.9.3`** (`incoai/splash` on Apple Mac Studio `Mac17,14`, M5 Max 18-core CPU / 40-core GPU / 48 GB unified memory, Metal 4, macOS 27.2): served `meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K` + `Muse-Glimmer-1.5-30B-INT4-assistant` DFlash-2 with `--language-only --idle-release off` (default INT8 KV with `2.87–2.92M` token capacity, INT8 activations, startup-calibrated Apple Neural Engine FFN split; `c=16` beat `c=32`'s `10.67` on `inter12`, `c=32` on `sat45`/`full45`). All non-truncated tool calls were `100.0%` valid (`101/101` `sat45`, `27/27` `inter12`, `1,457/1,457` `full45` with `89` length-truncated at 1,024 tokens).
- **`QEngine v2.7.3`** (`f5d940a`, built natively for `sm_86;sm_89` via `src/models/glimmer/build.sh` with `--vision 0` for text-only coding-agent traces on Ada 20G + A4000 16G TP=2): swept `--kv-bits 8/4/16`, `--max-seqs 16/24/32`, and `--max-ctx 131072` on 12-agent saturated (`15.91 / 15.81 / 13.30 / 15.68 / 14.54 / 15.68 turns/min` vs pre-campaign `nvblink master 5916661` at `11.12 turns/min`). Default `--kv-bits 8 --max-seqs 16` was fastest and used for the 2-run head-to-head suites; `--kv-bits 16` (Meta's BF16/FP16 local-attention precision) is included alongside `nvblink`'s FP16 KV row (`NVBLINK_DISABLE_INT8_KV=1`, which selects FP16 KV on this mixed `sm_89` + `sm_86` pair; all-`sm_89` replicas fall back to FP8 KV). `nvblink` Ada+A4000 rows were measured on `master` (incl. `async-kv-cache`, Campaign 5–7 scheduling, and the `131,072`-block pool cap) through the identical `bench/bench_agents_89.py` harness: 2 cold-server runs per default row, 1 run for the FP16 row, `0` failed requests and `100%` valid non-truncated tool calls in every run.
- **Full optimization ledger & chart source:** See [docs/autoresearch.md](docs/autoresearch.md) for the complete **84-experiment optimization record** (73 runs across Campaigns 1–6 plus 11 runs in Campaign 7, including all discarded experiments and failure postmortems); raw per-engine benchmark tables are preserved in git history (`08a57c1:README.md`). Regenerate all wide/narrow light/dark SVGs with `python3 docs/charts/generate_charts.py`.

</details>

---

## Architecture Highlights

- **Exact Muse 1.5 Glimmer Forward Pass**
  - 52 layers (39 sliding-window `2048` RoPE `theta=500000` + 13 global NoPE layers at `3, 7, ..., 51`), `hidden=6656`, `intermediate=19968`, GQA `32Q / 2KV` (`head_dim=128`), untied `vocab=202048`.
  - Weightless embedding RMSNorm (`eps=1e-5`), 4 centered `(1+w)` sandwich RMSNorms per layer (`1e-5` pre / `1e-8` post), weightless pre-RoPE per-head QK-norm + `Q × 3.87`, sigmoid-gated attention output (`self_attn.gate_proj`), plain final RMSNorm, and FP32 logit softcap `20 * tanh(raw * output_multiplier / 20)`.
- **Dual Quantization Backends Tailored to Each GPU Generation**
  - **Blackwell (`sm_120a`) — Native CUDA 13.5 cuBLASLt NVFP4 (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`)**: `128×4` swizzled block scales, CUDA-Graph-safe device-pointer alpha/beta, achieving **1,039–1,064 TFLOPS** (99% of silicon peak) on prefill and **671–711 TFLOPS** at `M=192` speculative verification; eligible generic and fused projections dispatch to cuBLASLt NVFP4 for all **`M > 16`**, paired with 110-SM occupancy-tuned register-dequant `mma_f16_m16n8k16` GEMV for **`M <= 16`** (`R=1` for `N <= 65536` at `M=9..16`, `R=4` for `lm_head`; and `M <= 64` fallback for ineligible matrices).
  - **Zero-Copy Elementwise-to-NVFP4 Pipeline, L2-Sliced MLP Prefill & Sparse Final Layer (`L=51`)**: bit-exact **L2-sliced `gate_up → SwiGLU → NVFP4`** for prefill (`M >= 1024`, flat 100%-active SwiGLU slice grid keeping `26 MiB` `[gate, up]` slices L2-resident inside Blackwell's 96 MiB L2 cache instead of spilling `327 MiB` to HBM), cold-aware bucketed cuBLASLt NVFP4 autotuning across `M >= 128` (`128/192/256`-row buckets, skipping L2-hot `<96 MB` weights at `M <= 128`), fused `swiglu → swizzled NVFP4` and `post_attn + pre_ff → swizzled NVFP4` using ModelOpt calibrated static `input_scale`, relaxed-atomic-guarded pre-computed `d_amax` tracking folded into `attention_gate` and fused inter-layer `post_ff + next_pre_attn` single-pass register-cached norms, plus **exact Sparse Final-Layer (`L=51`) execution**: zero-copy slicing of `qkvg_proj` to its contiguous `[K, V]` rows (`512/8704 = 5.9%`) with `q_heads=0` global KV store for all `T` tokens, skipping `99.5%` of `L=51` on intermediate prefill chunks (`num_logits=0`) and running `L=51` `Q/G`, global attention, `o_proj`, MLP, and TP=2 AllReduces **only on the `num_logits` finishing rows** on finishing and packed prefill chunks.
  - **Ada (`sm_89`) & Ampere (`sm_86`) — Automatic Meta QAT INT4-g256 W4A8 Backend**: automatically selects `Muse-Glimmer-1.5-30B-INT4` + INT4 DFlash-2 on `< sm_120` replicas, repacking weights in-place (zero extra VRAM) into QEngine's zero-shift 16-row MMA layout (`q` / `q^8`) with tile-packed `half2(scale, offset)` metadata, register-transposed B-fragment INT8 quantization, and shared mapped host-pinned `embed_tokens` (`-693 MB/GPU`). Executes 2-CTA/SM 4-warp `128×64` dynamic-SMEM `cp.async` INT8 Tensor Core MMA (`mma.m16n8k32.s8`) for prefill, exact-occupancy Forge persistent K-split verify MMA (`M=5..64`), `__dp4a` GEMV for `M <= 4`, byte-exact elementwise-to-INT8 fusions (`post_norm + res + pre_norm → INT8`, `attention_gate → INT8`) plus paired Gate/Up SwiGLU epilogue with single-pass pre-amax down quantization, and compute-balanced 256-column-aligned asymmetric TP=2 splits (`0.63 / 0.37` across RTX 4000 Ada + RTX A4000).
- **Native Pre-Transposed FP8 KV Cache, SM86+ INT4/INT8 Tensor Core Attention & Zero-Alloc Pinned Slabs**
  - **Blackwell (`sm_120a`, `kv=FP8`)**: scale-free E4M3 KV cache (`global_pool` + `local_ring` + arbitrary-`start_pos` sliding chunks) with 8-warp token-packed FP8 QK-norm/RoPE (`sin/cos[64]` computed once per token in SMEM), pre-transposed 16-token permuted `V` blocks and race-free double-buffered `cp.async.cg.16` `BK=64` FP8 Tensor Core (`mma.m16n8k32.f32.e4m3`) FlashAttention-2 (`BQ=1/4/8`, 2 CTAs/SM) with `FMA-softmax`, rescale-skip fast path when `rm <= m[row]`, 16B-aligned `float4`/`bf162` split-KV merge, and fixed-grid `O(ng)` proportional per-group global attention splits (`attn_merge_prop_kernel`), delivering **2× faster attention**, **2× KV capacity**, and **2× smaller 39.6 MiB raw-DMA tail snapshots**.
  - **Ada / Ampere (`sm_86`/`sm_87`/`sm_89`, `kv=INT4/INT8`)**: selected only when every device in the replica is compute capability `8.6`/`8.7`/`8.9` (Blackwell and `sm_90+` replicas keep their FP8/FP16 paths bit-for-bit; real INT8 kernels compile into all `sm_8x` images — matching the `sm_80` `cp.async`/MMA floor — and to a trap stub in `sm_90+` images so `sm_120a` carries `0` stack bytes), with asymmetric INT4 group-32 global KV (`66,560 B` per 32-token paged block, **3.2× smaller** than FP16, matching Meta's QAT global KV training scheme) with QEngine precomputed integer widening metadata + INT8 sliding-window rings (`21.4 MB/slot`, **2× smaller** tails), executed with **0-spill** (`STACK:0` on `sm_86`/`sm_89`/`sm_120a`) double-buffered `cp.async` native INT8 Tensor Core FlashAttention (`mma.m16n8k32.s32.{s8,u8}.s8.s32`, FP32 softmax, V-scale folding + deterministic 16-step ordered dithering), Glimmer Forge-style 32K-key INT8 prefill staging (`8.25 MiB` per KV head; scratch grows automatically for TP=1 replicas), split-KV direct attention for short and deep packed prefill segments, and 2-query/warp `width=16` pipelined INT8-TC verify kernels — **1.32–1.61× faster prefill attention**, **1.21–2.07× faster verify attention** (kernel-level), and **~3.0× more GPU KV tokens** than the FP16 fallback on the same VRAM budget (`98,352` blocks = `3.15M` tokens vs `32,397–33,136` blocks = `1.04–1.06M` tokens across interactive/saturated FP16 runs). Setting `NVBLINK_DISABLE_INT8_KV=1` restores the legacy selection: FP8 KV on all-`sm_89` replicas and FP16 KV on the mixed `sm_89` + `sm_86` pair (any other value, e.g. `=0`, keeps INT4/INT8). Fixed-grid proportional global splits are not used with INT8 KV.
  - 3-tier prefix caching (GPU VRAM → chunked-growth `PinnedSlabPool` host RAM → `O_DIRECT` Optane/SSD slabs) with dedicated per-rank `xfer_stream` non-blocking restores/D2H offloads (overlapping H2D/disk restores with active prefill/verify via a `restoring` request state and HBM D2D staging), raw-DMA target + DFlash-2 draft ring snapshots, and 4-tier O(1) eviction (`dead → superseded → active → shared_prefix` with dead-block GPU fast-drop and 30s tool-call tail hold).
- **Lossless Zero Entropy Speculative Decoding (`arXiv:2612.25280`, Algorithm 1), Vectorized Top-K & DFlash-2 Turbo**
  - Full CUDA DFlash-2 drafter with width-specific execution across all 5 drafter layers (`W_blk = stride_s + 1 ∈ {4, 8, 16}`) on INT4 replicas, QEngine-style rank-768 screened draft `lm_head` on INT4 replicas (top-224 exact `dp4a`, `-1.25 ms/draft`, `99.6–99.9%` top-1 recall), and native SM120 FP8 E4M3 ring-buffer KV (`kDfTileBK=64` double-buffered `mma.m16n8k32.f32.e4m3`, 0 spills, saving `1.02 GB` VRAM at `B=48` and halving draft tail snapshots), fused pre-amax into `conv`/`draft_swiglu`, short-block `block_n=8` drafting when `nd <= 7`, `B <= 16` split-KV attention, zero-spill 512-thread `bf16_to_ord` pigeonhole top-16 selection (`56–68 µs`, exact radix tie fallback), async contiguous `2K`-chunk batched context ingestion with pinned host staging, one-way rank-0-only TP=2 `top16` exchange (skipping rank-1 `hproj`/`selector`/codebooks/D2H, `-210 MB` on rank 1), greedy & stochastic best-first draft trees in `--serve`, and per-batch CUDA Graphs (up to 256 shapes).
  - **Bit-Exact Vectorized Zero-`tanhf` Pigeonhole `logit_softcap_topk64`**: 128-bit BF16-order pigeonhole threshold + shared-memory bitonic sort with symmetric `±6.5` saturation and subnormal FTZ exactness guards (`108 µs/launch` on Blackwell at `T=192, V=202048` vs ~`1.5–2.5 ms` scalar histogram scan), paired with SMEM-staged `top64_reduce_kernel`.
  - **Zero Entropy Speculation (ZE, `beta=0.25`, `K=16`)**: fixes per-position exponential-race randomness (`argmax_k ln(U) / p_k`, mathematically 100% lossless), builds a 16-node best-first draft tree via $\Phi_\beta(q; u_t)_i \propto u_{t,i}^{\beta/q_i}$ directly inside a parallelized `selector_kernel` (single-load `pred × hp` warp-shuffle reductions, 16-lane parallel ZE race, 256-thread frontier argmax) with zero extra drafter passes, verifies all 16 tree nodes in parallel via CUDA-Graph-safe FP8/FP16 masked tree attention, and commits only the accepted path's KV + draft features (`mean_accept_len` `5.17 → 6.05`, up to `8.2` on mid-context turns).
- **Heterogeneous Multi-GPU Serving, Late-Binding Pull Dispatch & Packed Prefill**
  - **Late-Binding Pull-Based Cold-Prompt Dispatch (`nvblink-serve`)**: keeps warm continuations sticky to their home replica while dispatching cold prompts on demand as replicas finish work — longest-processing-time (LPT) pull with shared system-prefix tie-breaking on Blackwells, and a calibrated finish-time guard (`1.25× + 9.5s` downstream reserve, `<=12` active reqs) with shortest-eligible pull on Ada/A4000 TP=2 — cutting warm Turn-1+ p90 TTFT `2.5–4×` (`10.6s → 2.6–4.4s`) and eliminating push-routing straggler tails.
  - **Multi-Request Packed Prefill, Mixed Prefill+Verify v3 & Warm-TTFT Deadline Quantum**: packs up to 8 ready prefill chunks into a single `<= 4096`-token forward pass (`SlidingChunkSeg[8]` + per-CTA `AttnGroup`), folds DFlash-2 tree/chain verify rows into packed prefill on fixed `T_pre + T_dec <= 4096` (`16×256` M-tile aligned with sparse `L=51` preserved and `>2K` batched draft context ingest) to eliminate standalone verify weight sweeps (`ver_fwd` `-36.8%`), and combines backlog-gated 1:1 warm cut-in with a bounded 4K quantum for multi-chunk returning-warm prompts (`>=2s` age override at light load), slashing saturated warm Turn-1+ TTFT p90/p95 to **4.63s / 5.50s** (**8.36×** lower p95 vs `45.96s`) and interactive warm p95/max to **3.47s / 3.68s** (**3.61× / 5.22×** lower).
  - **Shared `<|eot|>` System-Prompt Checkpoints & Opt-In Periodic Checkpointing (`--prefix-checkpoint-interval`)**: automatically captures hot 32-aligned system-prompt checkpoints at the first `<|eot|>` boundary (`shared_prefix` protected from lineage supersession and LRU tail eviction) with lazy `pos==0` prefix upgrade, unlocking Turn-0 prefix sharing across concurrent agents on top of 3-tier prefix caching.
  - **Shared Verify-Row Budget, SM120 48-Slot Concurrency & Piecewise `T=128/256` Verify (`--dflash-max-verify-rows`)**: dynamically quantizes uniform DFlash-2 draft widths `{16, 8, 4}` against a per-replica verify-row budget (`256` SM120 / `64` INT4) with fair round-robin rotation and sliced DFlash-2 `lm_head`/`top64`/`selector` (`stride_s ∈ {3, 7, 15}`), allocates up to `48` concurrent slots and up to `131,072` global KV blocks (`4.19M` token ceiling; `110,728` blocks / `3.54M` tokens allocated on 48 GB Blackwell GPUs), captures verify CUDA Graphs up to `T <= 512`, and on SM120 shapes `N=9..15` verify batches into a `node_logp`-ranked mix of `16`- and `8`-node lanes totalling `T=128` (`N=17..19` stays on `16×8 = 128` standalone to avoid crossing the `M=128` GEMM tile cliff; `N >= 20` steps up to `32×8 = 256` in one graphed pass).
  - **Auto Replica Planner & Per-Replica Phase Accounting**: places `>=24 GB` GPUs as independent TP=1 replicas and pairs smaller mixed GPUs (`16–20 GB`) as TP=2 replicas, exposing zero-overhead per-replica wall-clock phase telemetry (`pre_fwd`, `draft`, `ver_fwd`, `tail_alloc`/`d2h`/`h2d`, `cublas_tune`, `idle`) via `/metrics`.
  - **Graph-Safe Custom 2-GPU AllReduce (`DualGpuComm`)**: direct PCIe posted-write spin P2P (`3.5 µs` at `T=1`, `8.6 µs` at `T=16` on Blackwell Gen5 P2P), plus dual non-P2P host-RAM transports on mixed PCIe cards: **2-part overlapped Copy-Engine DMA (`ceAR` + `pov`)** with fused `local + peer` norm/quantization for eager prefill (`T >= 256`, `19.8 GB/s` full duplex on PCIe Gen4 x16, zero SM occupancy) and **CUDA-Graph-safe `hostp7`** coalesced 64-bit single-copy tagged-word (`ld/st.relaxed.sys.global.u64`, 3 BF16 + 16-bit sequence tag per 64-bit word, `W=4`) BF16 AllReduce for small-message verify/draft/decode (`M <= 128`).

---

## Build & Run

### 1. Build C++20/CUDA Engine

```bash
cmake -S engine -B engine/build -G Ninja -DCMAKE_CUDA_ARCHITECTURES="86;89;120a"
cmake --build engine/build -j
```

### 2. Serve Across All Heterogeneous GPUs (OpenAI API)

```bash
# Default: auto-plans all 4 GPUs (2x Blackwell TP1 NVFP4+FP8 KV + Ada/A4000 TP2 INT4 W4A8)
# and auto-enables DFlash-2 + lossless Zero Entropy Speculative Decoding:
CUDA_DEVICE_ORDER=PCI_BUS_ID uv run nvblink-serve \
  --model-dir /path/to/models/Muse-Glimmer-1.5-30B-NVFP4 \
  --host 127.0.0.1 --port 8000

# Low-latency 4-GPU mode (Blackwell P2P TP2 + Ada/A4000 TP2):
CUDA_DEVICE_ORDER=PCI_BUS_ID uv run nvblink-serve \
  --model-dir /path/to/models/Muse-Glimmer-1.5-30B-NVFP4 \
  --replicas "1,3|0,2" \
  --host 127.0.0.1 --port 8000
```

Runtime diagnostic toggles: `NVBLINK_DISABLE_ZERO_ENTROPY=1`, `NVBLINK_ZE_BETA=0.25`, `NVBLINK_DISABLE_FP8_KV=1`, `NVBLINK_DISABLE_INT8_KV=1`, `NVBLINK_DISABLE_DFLASH_FP8_KV=1`, `NVBLINK_DISABLE_DFLASH_SHORT_BLOCK=1`, `NVBLINK_DISABLE_NVFP4_AUTOTUNE=1`, `NVBLINK_DISABLE_FUSED_NVFP4=1`, `NVBLINK_DISABLE_L2_SLICED_MLP=1`, `NVBLINK_DISABLE_CUBLASLT_FP4=1`, `NVBLINK_DISABLE_FUSED_INT4=1`, `NVBLINK_DISABLE_CE_AR=1`, `NVBLINK_DISABLE_HOSTP7=1`, `NVBLINK_DISABLE_SCREENED_DRAFT=1`, `NVBLINK_DISABLE_HOST_EMBED=1`, `NVBLINK_ENABLE_INT4_CONV_PROJ=1`, `NVBLINK_DISABLE_PACKED_PREFILL=1`, `NVBLINK_DISABLE_MIXED_FORWARD=1`, `NVBLINK_DISABLE_WARM_DEADLINE=1`, `NVBLINK_DISABLE_SYS_CHECKPOINT=1`, `NVBLINK_DISABLE_PULL_QUEUE=1`, `NVBLINK_DISABLE_SPARSE_LAST_LAYER=1`, `NVBLINK_DISABLE_ASYNC_KV=1`, `NVBLINK_KV_TOOL_HOLD_MS=30000`, `NVBLINK_DFLASH_MAX_VERIFY_ROWS=<N>`, `NVBLINK_DFLASH_MIXED_WIDTH_CAP=<N>`, `NVBLINK_PREFIX_CHECKPOINT_INTERVAL=<tokens>`.

Endpoints: `POST /v1/chat/completions` (streaming SSE & non-streaming, `reasoning_effort` in `low|medium|high|xhigh`, `<atem:function_calls>` OpenAI `tool_calls`), `GET /v1/models`, `GET /health`, `GET /metrics`.

### 3. Verify & Benchmark

```bash
# C++ unit tests
./engine/build/test_kv_cache
./engine/build/test_kv_int8
./engine/build/test_sampling_math
./engine/build/test_verify_plan
./engine/build/test_disk_kv
./engine/build/test_server_ipc

# INT4/INT8 attention kernels vs references (needs an sm_86/sm_89 GPU)
CUDA_DEVICE_ORDER=PCI_BUS_ID ./engine/build/test_attn_int8

# Python planner, router, HTTP & Glimmer 1.5 format tests
uv run pytest tests/ -q

# Golden reference verification (Blackwell TP1 or hetero Ada+A4000 TP2)
CUDA_DEVICE_ORDER=PCI_BUS_ID ./engine/build/nvblink_engine \
  --model-dir /path/to/models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-model-dir /path/to/models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --devices 1 --verify-ref bench/reference_outputs.json

# 29K needle-in-a-haystack parity & throughput check
CUDA_DEVICE_ORDER=PCI_BUS_ID uv run python bench/check_needle_32k.py 1

# Multi-turn long-context concurrent coding-agent benchmark (45 agents x 3 turns)
uv run python bench/bench_agents_89.py --agents 45 --mode mixed --turns-per-agent 3 --check-gates
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
