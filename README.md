# nvblink

Fast, heterogeneous multi-GPU C++20/CUDA inference engine and OpenAI-compatible serving backend for **Muse 1.5 Glimmer 30B** (`Muse-Glimmer-1.5-30B-NVFP4` on Blackwell + automatic `Muse-Glimmer-1.5-30B-INT4` on Ada/Ampere, paired with DFlash-2 + lossless **Zero Entropy Speculative Decoding**).

Zero PyTorch / vLLM / CUTLASS / NCCL runtime dependencies: links only `cudart`, `cublas`, `cublasLt`, `cuda_driver`, and `pthread`, paired with an async `aiohttp` OpenAI router that plans and load-balances across mixed-architecture NVIDIA GPUs (Ampere `sm_86`, Ada `sm_89`, Blackwell `sm_120a`, etc.).

---

## Benchmarks

The full-trace and short-burst Blackwell comparisons ran back-to-back on a separate dedicated **1× RTX PRO 5000 Blackwell 48 GB** host (`sm_120`, 300 W, CUDA 13.5), alongside an **Apple Mac Studio M5 Max** (40-core GPU, 48 GB unified memory) reference for `Splash`. Multi-GPU, Ada+Ampere, and single-stream checks ran on a local 4-GPU workstation (**2× RTX PRO 5000 Blackwell 48 GB** + **1× RTX 4000 Ada 20 GB** + **1× RTX A4000 16 GB**, Threadripper PRO 9985WX, CUDA 13.5). Every coding-agent replay shown here completed with **0 failed requests** and **100.0% of emitted non-truncated tool calls parsing as JSON-object arguments** under `T=1.0, top_p=0.95, top_k=64` (see methodology below).

### Full-Length 1,462-Turn Coding Traces (`1× RTX PRO 5000 Blackwell`)

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/charts/full-trace-1462-narrow-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/charts/full-trace-1462-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/full-trace-1462-dark.svg">
  <img src="docs/charts/full-trace-1462-light.svg" alt="Full-length 1,462-turn coding-agent trace comparison across 45 concurrent agents up to 98.4K context (39.5M prompt tokens, 94-95% cache hit, 2s nominal think pause, 0 failures, 100% of emitted non-truncated tool calls parsed as JSON-object args) on the same 1x RTX PRO 5000 Blackwell 48 GB plus an Apple M5 Max reference. Throughput (turns/min, wall time, output tok/s): nvblink 195.0 (7.5 min, 1,070 out/s, 45.5 GiB), Infernix 119.0 (12.3 min, 638 out/s, nvblink 1.64x, 45.3 GiB), Basalt 85.0 (17.2 min, 466 out/s, nvblink 2.29x, 33.7 GiB), kaiLLM 0.1 (3-bit Q3_K_S, INT8 act) 68.5 (21.3 min, 380 out/s, nvblink 2.85x, 46.5 GiB), Apple M5 Max Splash 1.9 41.0 (35.6 min, 222 out/s, nvblink 4.75x). Returning-agent warm TTFT (p50 to p90) and decode ITL p50: nvblink 0.82s to 2.18s (4.21s p99, 8.45s max, 12.1 ms ITL), Basalt 5.23s to 9.42s (51.4 ms ITL), Infernix 12.1s to 16.9s (8.8 ms ITL), kaiLLM 16.5s to 24.8s (27.1 ms ITL), Splash 1.9 3.95s to 103s (52.4 ms ITL).">
</picture>

On unclipped 45-agent coding trajectories (**1,462 turns**, `2K–98.4K` context, **39.5M** prompt tokens, `94–95%` cache hit, `~480K` completion tokens, `2 s` nominal think pause, max `1,024` tokens/turn), **`nvblink`** finishes in **7.5 min (`195.0 turns/min`, `1,070 out tok/s`, `4,345 uncached tok/s`)** — **1.64×** faster than `Infernix`, **2.29×** faster than `Basalt`, **2.85×** faster than `kaiLLM`, and **4.75×** faster than Apple M5 Max `Splash` — while also achieving the lowest returning-agent warm TTFT across every reported percentile (**`0.82 s` p50 / `2.18 s` p90 / `4.21 s` p99 / `8.45 s` max**, **4.3×–11.4×** lower p90 than Blackwell peers and **47.5×** lower than M5 Max) with **0 CPU KV block restores** (`75.9K / 110.7K` GPU blocks cached at finish) and `12.1 ms` decode ITL. Among peers, **`Infernix`** delivers the lowest per-token decode ITL (`8.8 ms`) under its `c=8` active-request cap (with `12.1 s` p50 / `16.9 s` p90 warm TTFT), **`Basalt`** uses the least VRAM (`33.7 GiB`) with batch-invariant outputs, and **`kaiLLM`** brings broad GGUF/INT8-activation support (tested here on 3-bit `Q3_K_S`) on vLLM V1 without requiring native NVFP4 checkpoints.

### Short-Burst 3-Turn Replays (`1× RTX PRO 5000 Blackwell`)

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/charts/single-gpu-engines-narrow-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/charts/single-gpu-engines-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/single-gpu-engines-dark.svg">
  <img src="docs/charts/single-gpu-engines-light.svg" alt="Short-burst 3-turn coding-agent replay throughput in turns/min on the same 1x RTX PRO 5000 Blackwell 48 GB plus Apple M5 Max Splash reference (0 failures, 100% of emitted non-truncated tool calls parsed as JSON-object args). 45-agent saturated (135 turns, 100 ms nominal pause): nvblink 79.2 (102.3s, 10,528 uncached/s), Infernix 54.7 (nvblink 1.45x), Basalt 46.9 (nvblink 1.69x), kaiLLM 0.1 (3-bit Q3_K_S, INT8 act) 25.2 (nvblink 3.15x), Apple M5 Max Splash 1.9 11.2 (nvblink 7.08x). 12-agent interactive (36 turns, 2s nominal pause): nvblink 66.8 (32.3s, 8,727 uncached/s), Infernix 54.4 (nvblink 1.23x), Basalt 44.3 (nvblink 1.51x), kaiLLM 0.1 23.9 (nvblink 2.80x), Apple M5 Max Splash 1.9 11.0 (nvblink 6.08x).">
</picture>

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/charts/latency-footprint-narrow-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/charts/latency-footprint-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/latency-footprint-dark.svg">
  <img src="docs/charts/latency-footprint-light.svg" alt="Short-burst 3-turn warm Turn-1+ TTFT (p50 to p90, log scale) and 45-agent peak memory across single-device engines. 45-agent saturated warm TTFT: nvblink 1.67s to 3.35s (5.64s max), Basalt 0.87s to 2.11s, Splash M5 Max 2.90s to 14.6s, Infernix 16.2s to 93.5s, kaiLLM 25.5s to 138s. 12-agent interactive warm TTFT: nvblink 0.86s to 3.07s (3.84s max), Basalt 0.81s to 1.33s, Splash 1.31s to 3.70s, kaiLLM 3.45s to 4.45s, Infernix 2.68s to 17.1s. 45-agent peak memory: Basalt 25.0 GiB, Splash 31.7 GiB, Infernix 45.3 GiB, nvblink 45.5 GiB (pre-allocated 3.54M-token FP8 KV pool), kaiLLM 46.5 GiB. Decode ITL p50 (sat45 / inter12): Basalt 16.7 / 10.8 ms, Splash 16.8 / 11.4 ms, Infernix 17.3 / 12.8 ms, nvblink 43.0 / 13.2 ms, kaiLLM 60.4 / 18.9 ms.">
</picture>

On cold-heavy 3-turn bursts (`max_completion_tokens=256`, `66–67%` overall / `93–94%` Turn 2+ cache hit), **`nvblink`** leads both 45-agent saturated (**`79.2 turns/min`**, `10,528` uncached prefill tok/s — **1.45×** vs `Infernix`, **1.69×** vs `Basalt`, **3.15×** vs `kaiLLM`, **7.08×** vs M5 Max `Splash`) and 12-agent interactive (**`66.8 turns/min`** — **1.23×** to **6.08×**) replays while keeping warm Turn-1+ p90 TTFT at **`3.35 s`** saturated (`5.64 s` max) and **`3.07 s`** interactive (`3.84 s` max). **`Basalt`** leads short-burst warm p90 TTFT (`2.11 s` / `1.33 s`), interactive cold TTFT p50 (`4.04 s`, with `Infernix` close at `4.47 s`), and VRAM (`22.0–25.0 GiB`); **`Splash`** holds `11.4–16.8 ms` decode ITL in `20.4–31.7 GiB` unified memory on Apple Silicon, limited primarily by prefill compute (`~1.48K tok/s`).

### Multi-GPU & Heterogeneous 4-GPU Workstation Comparison

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/charts/multi-gpu-scaling-narrow-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/charts/multi-gpu-scaling-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/multi-gpu-scaling-dark.svg">
  <img src="docs/charts/multi-gpu-scaling-light.svg" alt="Multi-GPU heterogeneous workstation comparison on 45-agent x 3-turn saturated coding traces (135 turns, local 4-GPU workstation; both nvblink configurations measured on build 6896c92, not re-run on current build). nvblink 4-GPU Hetero Auto (2x B5000 + Ada 4000 + A4000): 135.0 turns/min median across 6 cold runs (60.0s, 5.18x vs 2x muse-inference, +10.7% median over 2x Blackwell DP; peak 143.8, 56.3s). nvblink 2x B5000 DP: 121.9 turns/min (66.4s, 4.68x). muse-inference 2x B5000 baseline: 26.1 turns/min (310.9s, 1.00x).">
</picture>

On the local 4-GPU workstation (measured on `nvblink` build `6896c92`; not re-run on the current build), two independent TP=1 Blackwell replicas (`1|3`) reach **121.9 turns/min** (**4.68×** vs `2× B5000 muse-inference`), and adding the heterogeneous Ada 4000 + Ampere A4000 INT4 TP=2 pair via late-binding pull dispatch (`1|3|0,2`) reaches **135.0 turns/min median** (`143.8` peak across 6 cold runs, **5.18×** baseline, **+10.7% median** over 2× Blackwell DP) with observed warm Turn-1+ TTFT p50/p90 of **0.88–1.11 s / 2.61–4.38 s**.

### Ada + Ampere TP=2 Engine Comparison (`nvblink` vs `QEngine`)

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/charts/ada-ampere-qengine-narrow-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/charts/ada-ampere-qengine-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/ada-ampere-qengine-dark.svg">
  <img src="docs/charts/ada-ampere-qengine-light.svg" alt="Ada 20 GB plus A4000 16 GB TP=2 engine comparison on Muse-Glimmer-1.5-30B-INT4 with DFlash-2. On 45-agent saturated replay, nvblink INT4/INT8 reaches 18.43 turns/min (1.15x default QEngine at 16.04, +5.4% vs FP16 at 17.49). On 12-agent interactive replay, nvblink INT4/INT8 reaches 17.74 turns/min (1.17x default QEngine at 15.19, 1.38x QEngine --kv-bits 16 with 4-bit global and FP16 local KV at 12.83, +4.4% vs FP16 at 17.00), with 3.79s to 5.45s warm TTFT (2.9x lower p90 than QEngine's 5.61s to 15.8s). On 45-agent GPU KV capacity, nvblink INT4/INT8 holds 3.15M tokens in 32.3 GiB peak VRAM (1.77x QEngine's 1.78M in 34.7 GiB).">
</picture>

Exact apples-to-apples comparison across the **two non-Blackwell GPUs** — **1× RTX 4000 Ada 20 GB (`sm_89`) + 1× RTX A4000 16 GB (`sm_86`)** (PCIe Gen4 x16, `p2p=no`, host-RAM TP=2 exchange) — serving Meta's identical `Muse-Glimmer-1.5-30B-INT4` + `Muse-Glimmer-1.5-30B-INT4-assistant` checkpoints via `bench/bench_agents_89.py` (`T=1.0, top_p=0.95, top_k=64`, `max_completion_tokens=256`, `0` failed requests and `100.0%` of emitted non-truncated tool calls parsing as JSON-object arguments across every run). **`nvblink`** (`0.63/0.37` split, DFlash-2 + ZE, `kv=INT4/INT8`) leads total throughput on both saturated (**1.15×**, `18.43` vs `16.04 turns/min`, `+17.8%` output tok/s, `+15.4%` uncached prefill) and interactive (**1.17×** vs default QEngine, **1.38×** vs `--kv-bits 16`) workloads, interactive warm TTFT (median **`3.79 s` vs `5.61 s`**, p90 **`5.45 s` vs `15.8 s`**), cold 29K prefill (`2,754` vs `2,351 tok/s`), GPU KV capacity (**`98,352` blocks = `3.15M` tokens vs `1.78M`**, `0` CPU block restores on `sat45`), and peak VRAM (**`32.3 GiB` vs `34.7 GiB`**), with INT4/INT8 KV adding `+5.4%` (saturated) / `+4.4%` (interactive) `turns/min` over `nvblink`'s own FP16 KV fallback. **`QEngine v2.7.3`** leads saturated warm TTFT (`4.62 s / 11.2 s` vs `5.48 s / 13.5 s`), decode ITL (`46.7 ms` vs `190.7 ms` saturated, `23.4 ms` vs `70.0 ms` interactive), interactive cold TTFT (`28.6 s` vs `39.1 s`) via queue-aware prefill splitting, single-stream 29K decode (`295.4` vs `253.3 tok/s` SSE; primarily from QEngine's bandwidth-balanced 50/50 split vs `nvblink`'s prefill-optimal `0.63/0.37` split on Ada's 335 GB/s vs A4000's 406 GB/s bus), and bit-identical deterministic outputs (`21,254` / `6,076` tokens across repeats).

<details>
<summary><strong>Ada + Ampere TP=2 exact figures (nvblink vs QEngine)</strong></summary>

- **45-Agent × 3-Turn Saturated (`135` turns, `think_pause=100 ms`, `stagger=20 ms`):**
  - **`nvblink` (`INT4 global / INT8 local`, `0.63/0.37`, `B=24`, `c=2048`):** **18.43 turns/min** (`18.42 / 18.43`), **439.6 s** wall, **2,454 tok/s** uncached prefill, **49.6 tok/s** output, `93.0%` Turn 2+ cache hit, warm TTFT `5.48 s / 13.5 s`, ITL `190.7 ms`, **32.3 GiB** peak VRAM (`18.3 + 14.0`).
  - **`nvblink` (`FP16 KV`, `NVBLINK_DISABLE_INT8_KV=1`, `B=24`, `c=2048`, 1 run):** `17.49 turns/min` (`INT4/INT8 +5.4%`), `463.2 s` wall, `2,329 tok/s` uncached, `47.5 tok/s` output, `93.0%` Turn 2+ hit, warm TTFT `5.58 s / 18.4 s`, ITL `207.9 ms`, `34.3 GiB` VRAM (`19.2 + 15.2`).
  - **`QEngine v2.7.3` (`f5d940a`, default `4b/8b KV`, `s=16`, screened DFlash-2):** `16.04 turns/min` (`16.04 / 16.04`, nvblink **1.15×**), `505.0 s` wall, `2,126 tok/s` uncached, `42.1 tok/s` output, **93.1%** Turn 2+ hit, warm TTFT **4.62 s / 11.2 s**, ITL **46.7 ms**, `34.7 GiB` VRAM (`19.3 + 15.4`).
- **12-Agent × 3-Turn Interactive (`36` turns, `think_pause=2000 ms`, `stagger=500 ms`):**
  - **`nvblink` (`INT4 global / INT8 local`, `0.63/0.37`, `B=24`):** **17.74 turns/min** (`17.84 / 17.65`), **121.7 s** wall, **2,318 tok/s** uncached prefill, **44.6 tok/s** output, `93.6%` Turn 2+ hit, warm TTFT **3.79 s / 5.45 s**, cold TTFT p50 `39.1 s`, ITL `70.0 ms`, **32.2 GiB** VRAM (`18.3 + 13.9`).
  - **`nvblink` (`FP16 KV`, `NVBLINK_DISABLE_INT8_KV=1`, `B=24`, 1 run):** `17.00 turns/min` (`INT4/INT8 +4.4%`), `127.1 s` wall, `2,221 tok/s` uncached, `43.4 tok/s` output, `93.6%` Turn 2+ hit, warm TTFT `4.03 s / 5.73 s`, cold TTFT p50 `40.7 s`, ITL `70.6 ms`, `34.2 GiB` VRAM (`19.1 + 15.1`).
  - **`QEngine v2.7.3` (`f5d940a`, default `4b/8b KV`, `s=16`, screened DFlash-2):** `15.19 turns/min` (`15.18 / 15.20`, nvblink **1.17×**), `142.2 s` wall, `1,978 tok/s` uncached, `42.7 tok/s` output, `93.6%` Turn 2+ hit, warm TTFT `5.61 s / 15.8 s`, cold TTFT p50 **28.6 s**, ITL **23.4 ms**, `34.6 GiB` VRAM (`19.3 + 15.3`).
  - **`QEngine v2.7.3` (`f5d940a`, `--kv-bits 16`, `4b` global / `FP16` local KV):** `12.83 turns/min` (nvblink **1.38×**), `168.3 s` wall, `1,671 tok/s` uncached, `34.0 tok/s` output, `93.6%` Turn 2+ hit, warm TTFT `4.31 s / 12.6 s`, cold TTFT p50 `35.0 s`, ITL `28.8 ms`, `34.6 GiB` VRAM (`19.3 + 15.4`).

</details>

### Single-Stream Long-Context & Golden Parity (Local Workstation)

- **29K Needle-in-a-Haystack (`bench/check_needle_32k.py`, greedy, `2048`-token chunks, Blackwell TP=1, `kv=FP8`)**: **11,526 tok/s** prefill, **320.8 tok/s** decode, **2.94 s** wall, **3/3 needles**.
- **29K Needle-in-a-Haystack (Ada+A4000 TP=2, `~28.9K` prompt, `T=0`, `3/3 needles` every run, warmup run excluded)**: `nvblink` (`kv=INT4/INT8`, `0.63/0.37`) **2,754 tok/s** prefill, **253.3 tok/s** decode, **10.95 s** wall via OpenAI SSE (`2,827 tok/s` prefill / `161.5 tok/s` decode / `11.02 s` direct CLI engine); the FP16-KV fallback (`NVBLINK_DISABLE_INT8_KV=1`) measures `2,665` / `214.3 tok/s` / `11.40 s` SSE and `2,684` / `161.6 tok/s` / `11.64 s` direct; `QEngine v2.7.3` (`4b/8b` KV + INT8 attn) **2,351 tok/s** prefill, **295.4 tok/s** decode, **12.58 s** wall (SSE).
- **2.25K SWA Boundary (`long_swa_boundary`)**: Blackwell TP=1 **10,688 tok/s** prefill, **524.1 tok/s** greedy DFlash-2 decode (`accept=10.67`); Ada+A4000 TP=2 **3,022 tok/s** prefill (`0.63` split, `kv=INT4/INT8`; `2,959` with FP16 KV).
- **Golden Parity (`bench/reference_outputs.json`, pass criterion: step-0 top-1 match and `>= 4/32` greedy prefix match)**: **0 failures** across Blackwell TP=1 (`kv=FP8`, default FP8 draft ring and FP16 fallback) and Ada+A4000 TP=2 (`--tp-split 0.63`): `kv=FP16` (`NVBLINK_DISABLE_INT8_KV=1`) matches `32/32` on `short_fact`/`code_fib`/`math_step` and `11/32` on `long_swa_boundary` (`min=11`, `mean=26.8`); `kv=INT4/INT8` (default and `NVBLINK_DISABLE_INT8_KV=0`) matches `5/32` on `short_fact`, `32/32` on `code_fib`, `26/32` on `math_step`, and `11/32` on `long_swa_boundary` (`min=5`, `mean=18.5`).

<details>
<summary><strong>Benchmark methodology, repeatability &amp; peer engine tuning notes</strong></summary>

- **Trace workloads:** All coding-agent replays run `bench/bench_agents_89.py` (`T=1.0, top_p=0.95, top_k=64`, seeded per `(agent, turn)`, nominal think pauses multiplied by seeded `0.8–1.2×` jitter): **`full45`** (`1,462` unclipped turns across 45 agents, `2K–98.4K` prompts, `39.5M` prompt tokens, `2,000 ms` nominal pause, `max_completion_tokens=1024`), **45-agent saturated** (`135` turns, `2K–70K` prompts, `100 ms` nominal pause, `20 ms` stagger, `max_completion_tokens=256`), and **12-agent interactive** (`36` turns, `2,000 ms` nominal pause, `500 ms` stagger, `max_completion_tokens=256`). Request-average decode ITL is computed per request as `(total_ms - ttft_ms) / (completion_tokens - 1)`. In `bench/bench_agents_89.py`, `tool_call_count` checks whether each emitted tool call's arguments parse as a JSON object (without validating tool names or parameter schemas) across all responses; the non-truncated percentages and ratios reported here filter the saved per-request JSON to `finish_reason != "length"`, with length-capped request counts (`finish_reason == "length"`) noted separately.
- **Single-GPU Blackwell suite (separate dedicated `1× RTX PRO 5000 Blackwell 48 GB`, driver `620.73.04`, CUDA `13.5`, `300 W`, 1 run per workload per engine):** All four Blackwell engines ran back-to-back on the exact same GPU and trace pool (`92` trajectories, `89` pool + `3` warmup), restarting or resetting prefix caches cleanly between workloads.
  - **`nvblink`** (`15bd2a0`, default SM120 NVFP4 + FP8 KV + FP8 DFlash-2 draft ring, `B=48`, `45.5 GiB` peak total VRAM including a pre-allocated `23.58 GB` / `110,729`-block / `3.54M`-token FP8 KV pool): `194.99 turns/min` (`full45`, `449.9 s`, `1,070.3 out/s`, `4,345 unc/s`, `95.0%` hit, `accept=4.27`, `0` CPU KV block restores, `75,892` GPU blocks cached at finish, `1,437/1,437` non-truncated calls with parseable JSON-object args; `105` length-truncated requests), `79.18` (`sat45`, `102.3 s`, `accept=5.14`), and `66.80` (`inter12`, `32.3 s`, `accept=5.23`).
  - **`Infernix`** (`main @ a663707`, Release Linux CUDA 13.5 build, `Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix`, default INT8 KV with `4.17M` GPU KV tokens + `48 GiB` host prefix cache, DFlash-2 + n-gram, `c=8`): launched with `--no-thinking-answer-room --vram-headroom-mib 2048 --host-context-mib 49152 --max-pending-requests 128 --pending-timeout-ms 600000 --max-http-clients 128` (avoiding default auto-pinning OOM and HTTP 429 queue rejections). Measured `118.97 turns/min` (`full45`, `737.4 s`, `638.3 out/s`, `95.0%` hit, `1,460/1,460` non-truncated calls with parseable JSON-object args; `93` length-truncated requests), `54.70` (`sat45`, `148.1 s`), and `54.36` (`inter12`, `39.7 s`).
  - **`Basalt`** (`main @ 50b6aa4`, Release `-DBASALT_MODELS=museglimmer`, `Muse-Glimmer-1.5-30B-NVFP4.basalt`, `--kv fp8 --spec 16 --max-context 131072 --answer-room 0 --prompt-cache-root 512 --conversation-cache-mib 49152 --conversation-cache-slots 64 --checkpoint-pool-mib 8192`): ran `--max-running 32` on `full45` (`85.01 turns/min`, `1,031.9 s`, `465.9 out/s`, `94.0%` overall cache hit, `33.7 GiB`, `1,432/1,432` non-truncated calls with parseable JSON-object args; `97` length-truncated requests) and `--max-running 16` (the tested 3-turn setting) on `sat45` (`46.88 turns/min`, `172.8 s`, `93.0%` Turn 2+ hit, `25.0 GiB`) and `inter12` (`44.34 turns/min`, `48.7 s`, `93.6%` Turn 2+ hit, `22.0 GiB`). Note: container `RLIMIT_MEMLOCK` was `8 MiB`, so Basalt's 48 GiB conversation cache stayed in pageable RAM rather than `mlock`ed pages.
  - **`kaiLLM 0.1.0rc6`** (`main @ 9637913`, vLLM V1 + GGUF/Humming plugin): serves GGUF/`kaiPTQ` checkpoints rather than Meta's safetensors NVFP4; ran the winning configuration from prior Glimmer sweeps (3-bit `Muse-Glimmer-1.5-30B-dondon-Q3_K_S.gguf` + `Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash-2 `num_speculative_tokens=15`, `KAILLM_ACT_QUANT_DENSE=pres_i8_tok KAILLM_ACT_QUANT_LMHEAD=pres_i8_tok` INT8 per-token activations, `17 GB` FP8 KV = `1,285,813` tokens, `--max-model-len 131072 --max-num-seqs 16 --enable-prefix-caching`, `/reset_prefix_cache` between runs, `0` preemptions). Measured `68.50 turns/min` (`full45`, `1,280.6 s`, `380.2 out/s`, Prometheus `94.9%` prefix hit / `accept=4.39`, `1,450/1,450` non-truncated calls with parseable JSON-object args; `106` length-truncated requests), `25.15` (`sat45`, `322.0 s`, Prom `66.2%` hit / `accept=5.25`), and `23.87` (`inter12`, `90.5 s`, Prom `66.1%` hit / `accept=4.41`).
  - **`Splash 1.9.3`** (`incoai/splash` on Apple Mac Studio `Mac17,14`, M5 Max 18-core CPU / 40-core GPU / 48 GB unified memory, Metal 4, macOS 27.2): served `meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K` + `Muse-Glimmer-1.5-30B-INT4-assistant` DFlash-2 with `--language-only --idle-release off` (default INT8 KV with `2.87–2.92M` token capacity, INT8 activations, startup-calibrated Apple Neural Engine FFN split; `c=32` on `full45`/`sat45`, `c=16` on `inter12`). Measured `41.01 turns/min` (`full45`, `2,138.9 s`, `222.1 out/s`, `95.0%` hit, `1,457/1,457` non-truncated calls with parseable JSON-object args; `89` length-truncated requests), `11.18` (`sat45`, `724.6 s`, `31.7 GiB`), and `10.98` (`inter12`, `196.7 s`, `20.4 GiB`).
- **Multi-GPU local workstation (`2× B5000 + RTX 4000 Ada + RTX A4000`):** Both `nvblink` configurations ran on build `6896c92` (not re-run on the current build): `4-GPU Hetero Auto` (`1|3|0,2`) was measured across 6 independent cold-server runs (`143.81, 137.46, 135.30, 134.70, 133.94, 133.01 turns/min`; median `135.00` / `60.0 s`, peak `143.81` / `56.3 s`, `18.3K` uncached tok/s, `371.6` out tok/s, `TTFT p50/p99 = 1.55 s / 46.8 s`, `accept=5.42`) alongside `2× B5000 DP` (`1|3`, `121.94`, 1 cold run); `muse-inference 0.1.0rc5` (`Muse-Glimmer-1.5-30B-ExecuTorch/cuda-nvfp4-text/model.pte`, `--dflash --dflash-n-draft 15 --concurrency 4 --prefix-cache-entries 8` behind an async sticky-prefix proxy) scored `26.05 turns/min` on `2× B5000`.
- **Ada + Ampere TP=2 (`nvblink 6ff2a52` vs `QEngine v2.7.3 f5d940a`):** `nvblink` rows were measured on `6ff2a52` (2 cold-server runs per default row, 1 run for the FP16 KV fallback `NVBLINK_DISABLE_INT8_KV=1`). `QEngine` was built natively for `sm_86;sm_89` via `src/models/glimmer/build.sh` with `--vision 0` on Ada 20G + A4000 16G TP=2; sweeping `--kv-bits 8/4/16`, `--max-seqs 16/24/32`, and `--max-ctx 131072` on 12-agent saturated selected default `--kv-bits 8 --max-seqs 16` as fastest for the 2-run head-to-head suites, with `--kv-bits 16` (Meta's BF16/FP16 local-attention precision) also shown. Single-stream local Blackwell checks were measured on the local workstation: `29K` needle at `4b2d6b7` and `2.25K` SWA at `1f9f753` (recorded in `da2cca4`).
- **Optimization history & chart source:** See [docs/autoresearch.md](docs/autoresearch.md) for the full optimization history and experimental postmortems. Regenerate all wide/narrow light/dark SVGs with `python3 docs/charts/generate_charts.py`.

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
  - **Multi-Request Packed Prefill, Mixed Prefill+Verify & Warm-TTFT Deadline Quantum**: packs up to 8 ready prefill chunks into a single `<= 4096`-token forward pass (`SlidingChunkSeg[8]` + per-CTA `AttnGroup`), folds DFlash-2 tree/chain verify rows into packed prefill on fixed `T_pre + T_dec <= 4096` (`16×256` M-tile aligned with sparse `L=51` preserved and `>2K` batched draft context ingest) to eliminate standalone verify weight sweeps, and combines backlog-gated 1:1 warm cut-in with a bounded 4K quantum for multi-chunk returning-warm prompts (`>=2s` age override at light load), keeping returning-agent warm p90 TTFT at **2.18 s** on full 1,462-turn traces, **3.35 s** under 45-agent saturation, and **3.07 s** (`3.84 s` max) interactively.
  - **Shared `<|eot|>` System-Prompt Checkpoints & Opt-In Periodic Checkpointing (`--prefix-checkpoint-interval`)**: automatically captures hot 32-aligned system-prompt checkpoints at the first `<|eot|>` boundary (`shared_prefix` protected from lineage supersession and LRU tail eviction) with lazy `pos==0` prefix upgrade, unlocking Turn-0 prefix sharing across concurrent agents on top of 3-tier prefix caching.
  - **Shared Verify-Row Budget, SM120 48-Slot Concurrency & Piecewise `T=128/256` Verify (`--dflash-max-verify-rows`)**: dynamically quantizes uniform DFlash-2 draft widths `{16, 8, 4}` against a per-replica verify-row budget (`256` SM120 / `64` INT4) with fair round-robin rotation and sliced DFlash-2 `lm_head`/`top64`/`selector` (`stride_s ∈ {3, 7, 15}`), allocates up to `48` concurrent slots and up to `131,072` global KV blocks (`4.19M` token ceiling; `110,729` blocks / `3.54M` tokens allocated on the benchmark 48 GB Blackwell GPU), captures verify CUDA Graphs up to `T <= 512`, and on SM120 shapes `N=9..15` verify batches into a `node_logp`-ranked mix of `16`- and `8`-node lanes totalling `T=128` (`N=17..19` stays on `16×8 = 128` standalone to avoid crossing the `M=128` GEMM tile cliff; `N >= 20` steps up to `32×8 = 256` in one graphed pass).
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
