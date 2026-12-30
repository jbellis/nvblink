# nvblink

Fast, heterogeneous multi-GPU C++20/CUDA inference engine and OpenAI-compatible serving backend for **Muse 1.5 Glimmer 30B** (`Muse-Glimmer-1.5-30B-NVFP4` on Blackwell + automatic `Muse-Glimmer-1.5-30B-INT4` on Ada/Ampere, paired with DFlash-2 + lossless **Zero Entropy Speculative Decoding**).

Zero PyTorch / vLLM / CUTLASS / NCCL runtime dependencies: links only `cudart`, `cublas`, `cublasLt`, `cuda_driver`, and `pthread`, paired with an async `aiohttp` OpenAI router that plans and load-balances across mixed-architecture NVIDIA GPUs (Ampere `sm_86`, Ada `sm_89`, Blackwell `sm_120a`, etc.).

---

## Architecture Highlights

- **Exact Muse 1.5 Glimmer Forward Pass**
  - 52 layers (39 sliding-window `2048` RoPE `theta=500000` + 13 global NoPE layers at `3, 7, ..., 51`), `hidden=6656`, `intermediate=19968`, GQA `32Q / 2KV` (`head_dim=128`), untied `vocab=202048`.
  - Weightless embedding RMSNorm (`eps=1e-5`), 4 centered `(1+w)` sandwich RMSNorms per layer (`1e-5` pre / `1e-8` post), weightless pre-RoPE per-head QK-norm + `Q × 3.87`, sigmoid-gated attention output (`self_attn.gate_proj`), plain final RMSNorm, and FP32 logit softcap `20 * tanh(raw * output_multiplier / 20)`.
- **Dual Quantization Backends Tailored to Each GPU Generation**
  - **Blackwell (`sm_120a`) — Native CUDA 13.5 cuBLASLt NVFP4 (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`)**: `128×4` swizzled block scales, CUDA-Graph-safe device-pointer alpha/beta, achieving **1,039–1,064 TFLOPS** (99% of silicon peak) on prefill and **671–711 TFLOPS** at `M=192` speculative verification; eligible generic and fused projections dispatch to cuBLASLt NVFP4 for all **`M > 16`**, paired with 110-SM occupancy-tuned register-dequant `mma_f16_m16n8k16` GEMV for **`M <= 16`** (`R=1` for `N <= 65536` at `M=9..16`, `R=4` for `lm_head`; and `M <= 64` fallback for ineligible matrices).
  - **Zero-Copy Elementwise-to-NVFP4 Pipeline, L2-Sliced MLP Prefill & Sparse Final Layer (`L=51`)**: bit-exact **L2-sliced `gate_up → SwiGLU → NVFP4`** for prefill (`M >= 1536`, flat 100%-active SwiGLU slice grid keeping `26 MiB` `[gate, up]` slices L2-resident inside Blackwell's 96 MiB L2 cache instead of spilling `327 MiB` to HBM), fused `swiglu → swizzled NVFP4` and `post_attn + pre_ff → swizzled NVFP4` using ModelOpt calibrated static `input_scale`, relaxed-atomic-guarded pre-computed `d_amax` tracking folded into `attention_gate` and fused inter-layer `post_ff + next_pre_attn` single-pass register-cached norms, plus **exact Sparse Final-Layer (`L=51`) execution**: zero-copy slicing of `qkvg_proj` to its contiguous `[K, V]` rows (`512/8704 = 5.9%`) with `q_heads=0` global KV store for all `T` tokens, skipping `99.5%` of `L=51` on intermediate prefill chunks (`num_logits=0`) and running `L=51` `Q/G`, global attention, `o_proj`, MLP, and TP=2 AllReduces **only on the `num_logits` finishing rows** on finishing and packed prefill chunks.
  - **Ada (`sm_89`) & Ampere (`sm_86`) — Automatic Meta QAT INT4-g256 W4A8 Backend**: automatically selects `Muse-Glimmer-1.5-30B-INT4` + INT4 DFlash-2 on `< sm_120` replicas, executing 4-stage `cp.async` INT8 Tensor Core MMA (`mma.m16n8k32.s8`) for prefill, coalesced `GEMV-MMA` (`M=5..64`) for verify, and `__dp4a` GEMV for small-batch decode with 256-column-aligned asymmetric TP=2 splits (`0.57 / 0.43` across RTX 4000 Ada + RTX A4000).
- **Native Pre-Transposed FP8 KV Cache, Bank-Free FlashAttention-2 & Zero-Alloc Pinned Slabs**
  - **`sm_89+` Replicas (`kv=FP8`)**: scale-free E4M3 KV cache (`global_pool` + `local_ring` + arbitrary-`start_pos` sliding chunks) with 8-warp token-packed FP8 QK-norm/RoPE (`sin/cos[64]` computed once per token in SMEM), pre-transposed 16-token permuted `V` blocks and race-free double-buffered `cp.async.cg.16` `BK=64` FP8 Tensor Core (`mma.m16n8k32.f32.e4m3`) FlashAttention-2 (`BQ=1/4/8`, 2 CTAs/SM) with `FMA-softmax`, rescale-skip fast path when `rm <= m[row]`, 16B-aligned `float4`/`bf162` split-KV merge, and fixed-grid `O(ng)` proportional per-group global attention splits (`attn_merge_prop_kernel`), delivering **2× faster attention**, **2× KV capacity**, and **2× smaller 39.6 MiB raw-DMA tail snapshots**.
  - **`sm_86` Replicas (`kv=FP16`)**: bank-free XOR-swizzled `BK=32` K/V ping-pong `cp.async` FP16 FlashAttention-2 with branchless interior masking, rescale skip, and hardware `exp2f`.
  - 3-tier prefix caching (GPU VRAM → startup-preallocated `PinnedSlabPool` host RAM with `0.00s` runtime `cudaHostAlloc` overhead → `O_DIRECT` Optane/SSD slabs) with vectorized target + DFlash-2 draft ring snapshots for continuous multi-turn speculation.
- **Lossless Zero Entropy Speculative Decoding (`arXiv:2612.25280`, Algorithm 1), Vectorized Top-K & DFlash-2 Turbo**
  - Full CUDA DFlash-2 drafter with GQA-4 Tensor Core FlashAttention, zero-spill 512-thread `bf16_to_ord` pigeonhole top-16 selection (`56–68 µs`, exact radix tie fallback), zero-copy contiguous batched context ingestion, one-way rank-0-only TP=2 `top16` exchange (skipping rank-1 `hproj`/`selector`/D2H), and per-batch CUDA Graphs.
  - **Bit-Exact Vectorized Zero-`tanhf` Pigeonhole `logit_softcap_topk64`**: 128-bit BF16-order pigeonhole threshold + shared-memory bitonic sort with symmetric `±6.5` saturation and subnormal FTZ exactness guards (`108 µs/launch` on Blackwell at `T=192, V=202048` vs ~`1.5–2.5 ms` scalar histogram scan), paired with SMEM-staged `top64_reduce_kernel`.
  - **Zero Entropy Speculation (ZE, `beta=0.25`, `K=16`)**: fixes per-position exponential-race randomness (`argmax_k ln(U) / p_k`, mathematically 100% lossless), builds a 16-node best-first draft tree via $\Phi_\beta(q; u_t)_i \propto u_{t,i}^{\beta/q_i}$ directly inside a parallelized `selector_kernel` (single-load `pred × hp` warp-shuffle reductions, 16-lane parallel ZE race, 256-thread frontier argmax) with zero extra drafter passes, verifies all 16 tree nodes in parallel via CUDA-Graph-safe FP8/FP16 masked tree attention, and commits only the accepted path's KV + draft features (`mean_accept_len` `5.17 → 6.05`, up to `8.2` on mid-context turns).
- **Heterogeneous Multi-GPU Serving, Late-Binding Pull Dispatch & Packed Prefill**
  - **Late-Binding Pull-Based Cold-Prompt Dispatch (`nvblink-serve`)**: keeps warm continuations sticky to their home replica while dispatching cold prompts on demand as replicas finish work — longest-processing-time (LPT) pull with shared system-prefix tie-breaking on Blackwells, and a calibrated finish-time guard (`1.25× + 9.5s` downstream reserve, `<=12` active reqs) with shortest-eligible pull on Ada/A4000 TP=2 — cutting warm Turn-1+ p90 TTFT `2.5–4×` (`10.6s → 2.6–4.4s`) and eliminating push-routing straggler tails.
  - **Multi-Request Packed Prefill (`SlidingChunkSeg[8]` + per-CTA `AttnGroup`) & Backlog-Gated Warm Cut-In**: packs up to 8 ready prefill chunks (short Turn 1/2 warm deltas and post-system-prompt tails) into a single `<= 4096`-token forward pass while keeping `BQ=8` FlashAttention-2 across arbitrary segment boundaries, `max_capture_T = 4096` indexed DFlash-2 capture on `>=24 GB` GPUs, and backlog-gated fair 1:1 warm cut-in for single-chunk warm continuations (`tail <= 4096`), slashing saturated median TTFT to **1.45s** and warm Turn-1+ p90 TTFT **6.1×** (`37.4s → 6.15s` on 1× B5000).
  - **Shared `<|eot|>` System-Prompt Checkpoints & Opt-In Periodic Checkpointing (`--prefix-checkpoint-interval`)**: automatically captures hot 32-aligned system-prompt checkpoints at the first `<|eot|>` boundary (`shared_prefix` protected from lineage supersession and LRU tail eviction) with lazy `pos==0` prefix upgrade, unlocking Turn-0 prefix sharing across concurrent agents on top of 3-tier prefix caching.
  - **Shared Verify-Row Budget (`--dflash-max-verify-rows`)**: dynamically quantizes uniform DFlash-2 draft widths `{16, 8, 4}` against a per-replica verify-row budget (`192` SM120 / `64` INT4) with fair round-robin rotation and sliced DFlash-2 `lm_head`/`top64`/`selector` (`stride_s ∈ {3, 7, 15}`), eliminating overflow decode starvation on heterogeneous older-GPU TP=2 replicas.
  - **Auto Replica Planner & Per-Replica Phase Accounting**: places `>=24 GB` GPUs as independent TP=1 replicas and pairs smaller mixed GPUs (`16–20 GB`) as TP=2 replicas, exposing zero-overhead per-replica wall-clock phase telemetry (`pre_fwd`, `draft`, `ver_fwd`, `tail_alloc`/`d2h`/`h2d`, `cublas_tune`, `idle`) via `/metrics`.
  - **Graph-Safe Custom 2-GPU AllReduce (`DualGpuComm`)**: direct PCIe posted-write spin P2P (`3.5 µs` at `T=1`, `8.6 µs` at `T=16` on Blackwell Gen5 P2P) with automatic zero-copy mapped-pinned-host fallback when P2P is unavailable.

---

## Measured Benchmarks

Hardware: **2× RTX PRO 5000 Blackwell 48 GB (`sm_120`, P2P=yes, 1238 GB/s) + 1× RTX 4000 Ada 20 GB (`sm_89`, 335 GB/s) + 1× RTX A4000 16 GB (`sm_86`, 406 GB/s)**, Threadripper PRO 9985WX, CUDA 13.5.

### Concurrent Long-Context Coding-Agent Traces (45 agents × 3 turns = 135 turns, `2K–70K` prompts, `T=1.0, top_p=0.95, top_k=64`)

Exact apples-to-apples comparison on `bench/bench_agents_89.py` (all runs: `0` failed requests, `100.0%` valid tool calls):

| Configuration / Topology | GPUs Used | `turns/min` | Wall Time | Uncached Prefill | Output Tok/s | TTFT p50 / p99 | Mean Accept | vs Baseline |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`muse-inference 0.1.0rc5` (2× TP=1 + sticky proxy, DFlash) — *Baseline*** | 2× B5000 | 26.05 | 310.9s | 9,704 tok/s | 74.7 tok/s | 85.4s / 108.4s | — | 1.00× |
| *`nvblink` v0 (naive `i2engine` port, `1f43540`)* | 4 GPUs (`1\|3\|0,2`) | 19.34 | 418.9s | 3,204 tok/s | 51.9 tok/s | 48.3s / — | 5.29 | 0.74× |
| **`nvblink` 1× Blackwell TP=1** (`--replicas 1`, 3-run med) | 1× B5000 | **73.28 med** *(peak **74.03**)* | **110.5s** *(peak **109.4s**)* | **9,760 tok/s** *(peak **9,860**)* | **199.3 tok/s** *(peak **206.8**)* | **1.45s** / 98.8s | **5.34** | 2.81× *(**5.54×** vs 1× m-i)* |
| **`nvblink` Blackwell TP=2 + Ada/A4000 TP=2** (`1,3\|0,2`, `71ce634`) | 4 GPUs (2 replicas) | **73.26** | 110.6s | 10,389 tok/s | 204.4 tok/s | 15.0s / 88.4s | 6.04 | 2.81× |
| **`nvblink` 2× Blackwell DP** (`--replicas "1\|3"`) | 2× B5000 | **121.94** | 66.4s | 16,350 tok/s | 345.1 tok/s | **1.52s** / 48.7s | 4.54 | **4.68×** |
| **`nvblink` 4-GPU Hetero Auto (`--replicas auto`)** | **All 4 GPUs (`1\|3\|0,2`)** | **135.00 median** *(peak **143.81**)* | **60.0s** *(peak **56.3s**)* | **18,300 tok/s** *(peak **19,470**)* | **371.6 tok/s** *(peak **387.0**)* | **1.55s** / 46.8s | **5.42** | **5.18×** *(peak **5.52×**)* |

- **`muse-inference` baseline details:** Meta's official `Muse-Glimmer-1.5-30B-ExecuTorch/cuda-nvfp4-text/model.pte` on `muse-inference==0.1.0rc5` (native `sm120` CUDA AOTI + Helion prefill + captured CUDA graphs, `--dflash --dflash-n-draft 15 --concurrency 4 --prefix-cache-entries 8`, the max allowed by the `.pte`'s `--max-kv-seqs=16` cap) behind an async sticky-prefix queueing proxy across both Blackwells (the published NVFP4 `.pte` cannot run on the Ada 4000 or Ampere A4000). On `1× B5000` alone, `muse-inference` scored `13.23 turns/min` with DFlash (`612.4s`, `4,935` uncached tok/s) and `13.51 turns/min` without DFlash (`599.4s`, `5,054` uncached tok/s). The `4.68×` per-GPU (`5.54×` on `1× B5000`, `5.18×` median / `5.52×` peak full-box) gain combines 3-tier + shared system-prompt prefix caching (`65.6%` hit / `92.8%` Turn 2+ vs `6.1%` under `muse-inference`'s 8-entry GPU cache cap), multi-request packed prefill, late-binding pull dispatch, and ~`1.7–2.1×` faster raw NVFP4+FP8 kernels.
- **Repeatability:** 4-GPU Hetero Auto (`6896c92`, pre-Campaign 4) was measured across 6 independent cold-server runs (`143.81`, `137.46`, `135.30`, `134.70`, `133.94`, `133.01 turns/min`; 6-run median `135.00 turns/min` / `60.0s`, mean `136.37 turns/min`, `warm(T1+) TTFT p50/p90 = 0.88–1.11s / 2.61–4.38s`), adding **+10.7% median (+17.9% peak)** on top of 2× Blackwell DP (`121.94`). Single-Blackwell (`campaign5`) was measured across 3 paired ABABAB cold-server runs (`73.36`, `73.26`, `73.28 turns/min`; median `73.28 turns/min` / `110.5s`, peak `74.03 turns/min` / `109.4s`, vs paired `5916661` median `72.63`).
- See [docs/autoresearch.md](docs/autoresearch.md) for the complete **68-experiment optimization record** (Campaign 1: 25 runs `19.34 → 117.21`; Campaign 2: 13 runs `100.35 → 127.70` median; Campaign 3: 13 runs `125.98 → 135.00` 6-run median / **`143.81`** peak `turns/min`, warm p90 TTFT `10.6s → 2.6–4.4s`; Campaign 4: 9 runs on 1× B5000 lifting 45-agent saturated `70.13 → 72.62` median and 12-agent interactive `55.59 → 61.87 turns/min`; Campaign 5: 8 runs auditing Outshine/Basalt/QJet/Infernix review ideas, lifting 1× B5000 saturated median to **`73.28`** / peak **`74.03`**, slashing saturated warm p90 TTFT **6.1×** `37.4s → 6.15s` and interactive warm p90 TTFT **3.8×** `8.21s → 2.15s`, and lifting greedy interactive **`+2.29%`** `64.64 → 66.12`), including all discarded experiments and failure postmortems.

### Single-B5000 Engine Comparison (`nvblink` vs `Infernix` vs `Basalt` vs `muse-inference`)

Exact apples-to-apples comparison on a **single RTX PRO 5000 Blackwell 48 GB** (`sm_120`, 110 SMs, 300W) serving Meta's `Muse-Glimmer-1.5-30B-NVFP4` + `Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash-2 checkpoints via `bench/bench_agents_89.py` (`T=1.0, top_p=0.95, top_k=64`, `max_completion_tokens=256`, `0` failed requests and `100.0%` valid non-truncated tool calls across every run):

#### 45-Agent × 3-Turn Saturated Coding-Agent Replay (135 turns, `think_pause=100ms, stagger=20ms`)

| Engine (1× B5000) | KV / Config | `turns/min` | Wall | Uncached Prefill | Output Tok/s | Turn 2+ Cache Hit | Warm TTFT p50 / p90 | ITL p50 | Peak VRAM | vs `nvblink` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nvblink`** (`campaign5`, default `B=32`, DFlash-2 + ZE) | **FP8 KV**, `c=4096` | **73.28 med** *(peak **74.03**)* | **110.5s** *(**109.4s**)* | **9,760 tok/s** *(**9,860**)* | **199.3 tok/s** *(**206.8**)* | **93.0%** | **1.13s / 6.15s** | 39.7 ms | 35.9 GiB | **1.00×** |
| **`Infernix`** (`7fcd14346`, `c=8`, DFlash-2 + n-gram) | FP16 KV, host prefix cache | **49.27** *(`49.54 / 48.99`)* | 164.4s | 6,705 tok/s | 135.3 tok/s | 91.9% | 18.6s / 97.8s | 19.4 ms | 47.0 GiB | 0.67× *(nvblink **1.49×**)* |
| **`Basalt v0.12.0`** (`d9dec2364a`, `r=16`, `--spec 16`) | FP8 KV, 48G RAM cache | **45.79** *(`45.73 / 45.85`)* | 176.9s | 6,086 tok/s | 127.7 tok/s | **93.0%** | **0.86s / 2.27s** | **18.1 ms** | **25.2 GiB** | 0.62× *(nvblink **1.60×**)* |
| **`muse-inference 0.1.0rc5`** (`c=4`, DFlash-2 `.pte`) | NVFP4/BF16 `.pte` | 13.23 *(13.51 no-DF)* | 612.4s | 4,935 tok/s | 37.3 tok/s | *(6.1% all)* | — | — | — | 0.18× *(nvblink **5.54×**)* |

#### 12-Agent × 3-Turn Interactive Think-Time Workload (36 turns, `think_pause=2000ms, stagger=500ms`)

| Engine (1× B5000) | KV / Config | `turns/min` | Wall | Uncached Prefill | Output Tok/s | Turn 2+ Cache Hit | Warm TTFT p50 / p90 | Cold TTFT p50 | ITL p50 | Peak VRAM | vs `nvblink` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nvblink`** (`campaign5`, default, DFlash-2 + ZE) | **FP8 KV** | **62.79 med** *(greedy **66.12**)* | **34.4s** *(**32.7s**)* | **8,307 tok/s** | **172.4 tok/s** | **93.6%** | **0.53s / 2.15s** | 10.2s | **9.19 ms** *(**6.15–9.20**)* | 35.9 GiB | **1.00×** |
| **`Infernix`** (`7fcd14346`, `c=8`, DFlash-2 + n-gram) | FP16 KV | **48.28** | 44.7s | 6,347 tok/s | 131.8 tok/s | **93.6%** | 1.03s / 18.4s | **5.8s** | 11.9 ms | 47.0 GiB | 0.77× *(nvblink **1.30×**)* |
| **`Basalt v0.12.0`** (`d9dec2364a`, `r=16`, `--spec 16`) | FP8 KV | **41.44** *(`40.92 / 41.95`)* | 52.1s | 5,445 tok/s | 113.0 tok/s | **93.6%** | 0.64s / **1.29s** | 7.3s | 14.6 ms | **22.0 GiB** | 0.66× *(nvblink **1.52×**)* |

- **Benchmark methodology & tuning fairness:** Each engine was tuned to its fastest single-B5000 configuration without relaxing sampling or quality constraints.
  - **`Infernix`** (`main @ 7fcd14346`, Release Linux build, CUDA 13.5 `120a-real`): swept `--max-concurrency 4/8`, `--prefill-chunk 2048`, `--spec auto` vs `--spec dflash2 --draft-tokens auto --ngram-draft-tokens auto` (best), `--prefill-groups off`, and `--kv-dtype fp8` (`44.53 turns/min`, slower than default FP16 KV).
  - **`Basalt v0.12.0`** (`d9dec2364a`, Release `-DBASALT_MODELS=museglimmer`): converted directly from the exact same local Meta NVFP4 + DFlash-2 checkpoints, swept `--max-running 8/15/16/32` (`44.31 / 45.64 / 45.73 / 45.71`), `--kv fp8/fp16/int8/nvfp4` (`45.73 / 44.38 / 44.40 / 44.94` — `--kv fp8` was fastest and most compact), and `--no-grammar` (`45.79`, identical). Passed `--answer-room 0` (disabling default synthetic thinking-budget truncation so completion lengths match `nvblink`/`Infernix` at ~`22K` tokens), `--prompt-cache-root 512` (so Basalt checkpoints the `1,824`-token shared system prompt and matches `nvblink`'s `93.0% / 93.6%` Turn 2+ cache hit rate), and `--conversation-cache-mib 49152 --conversation-cache-slots 64 --checkpoint-pool-mib 8192` so parked agents stay resident in host RAM.
  - **Architectural tradeoffs:** `nvblink` leads total throughput on both saturated (**1.49×** vs Infernix, **1.60×** vs Basalt, **5.54×** vs `muse-inference`) and interactive (**1.30×** vs Infernix, **1.52×** vs Basalt) workloads, plus achieves the lowest interactive warm TTFT (`0.53s` p50, `2.15s` p90) and ITL (`6.15–9.20 ms`), driven by native FP8 Tensor Core FlashAttention-2 (`FMA-softmax` + proportional global splits), L2-sliced cuBLASLt NVFP4 prefill, token-packed FP8 QK-RoPE, `M > 16` cuBLASLt verify/draft, sparse `L=51` prefill skip, backlog-gated warm cut-in, and 16-node Zero Entropy DFlash-2 trees with zero-spill pigeonhole top-16. `Basalt` stands out for minimal VRAM (`22.0–25.2 GiB`), deterministic batch-invariant outputs, and lowest warm Turn-1+ p90 TTFT (`2.27s` saturated, `1.29s` interactive), while `Infernix` leads cold TTFT on 12-agent interactive (`5.8s`) with built-in n-gram + DFlash-2 speculation.

### Single-Stream Long-Context & Golden Parity

- **29K Needle-in-a-Haystack (`bench/check_needle_32k.py`, Blackwell TP=1, `kv=FP8`)**: **11,609–11,701 tok/s** prefill, **305.7–325.8 tok/s** decode, **2.92–2.95s** total wall time, **3/3 needles** (`128/128` exact golden prefix on `M=1`/`M=8`; `M=16` `UB=2` `down_proj` GEMV shifts a near-tie phrasing at token 5 while retrieving `3/3` needles).
- **2.25K SWA-Boundary (`long_swa_boundary`)**: Blackwell TP=1 **10,688 tok/s** prefill, **524.1 tok/s** greedy DFlash-2 decode (`accept=10.67`); Ada+A4000 TP=2 **2,029 tok/s** prefill, **198.5 tok/s** decode (`accept=8.00`).
- **Golden Parity (`bench/reference_outputs.json`)**: `0` failures across both Blackwell TP=1 (`kv=FP8`) and Ada+A4000 TP=2 (`kv=FP16`, `32/32` on short/code/math prompts and `11/32` on `long_swa_boundary`).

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

Runtime diagnostic toggles: `NVBLINK_DISABLE_ZERO_ENTROPY=1`, `NVBLINK_ZE_BETA=0.25`, `NVBLINK_DISABLE_FP8_KV=1`, `NVBLINK_DISABLE_FUSED_NVFP4=1`, `NVBLINK_DISABLE_L2_SLICED_MLP=1`, `NVBLINK_DISABLE_CUBLASLT_FP4=1`, `NVBLINK_DISABLE_PACKED_PREFILL=1`, `NVBLINK_DISABLE_SYS_CHECKPOINT=1`, `NVBLINK_DISABLE_PULL_QUEUE=1`, `NVBLINK_DISABLE_SPARSE_LAST_LAYER=1`, `NVBLINK_DFLASH_MAX_VERIFY_ROWS=<N>`, `NVBLINK_PREFIX_CHECKPOINT_INTERVAL=<tokens>`.

Endpoints: `POST /v1/chat/completions` (streaming SSE & non-streaming, `reasoning_effort` in `low|medium|high|xhigh`, `<atem:function_calls>` OpenAI `tool_calls`), `GET /v1/models`, `GET /health`, `GET /metrics`.

### 3. Verify & Benchmark

```bash
# C++ unit tests
./engine/build/test_kv_cache
./engine/build/test_sampling_math
./engine/build/test_disk_kv
./engine/build/test_server_ipc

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
