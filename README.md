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
  - **Zero-Copy Elementwise-to-NVFP4 Pipeline, L2-Sliced MLP Prefill & Sparse Final Layer (`L=51`)**: bit-exact **L2-sliced `gate_up → SwiGLU → NVFP4`** for prefill (`M >= 1024`, flat 100%-active SwiGLU slice grid keeping `26 MiB` `[gate, up]` slices L2-resident inside Blackwell's 96 MiB L2 cache instead of spilling `327 MiB` to HBM), cold-aware bucketed cuBLASLt NVFP4 autotuning across `M >= 128` (`128/192/256`-row buckets, skipping L2-hot `<96 MB` weights at `M <= 128`), fused `swiglu → swizzled NVFP4` and `post_attn + pre_ff → swizzled NVFP4` using ModelOpt calibrated static `input_scale`, relaxed-atomic-guarded pre-computed `d_amax` tracking folded into `attention_gate` and fused inter-layer `post_ff + next_pre_attn` single-pass register-cached norms, plus **exact Sparse Final-Layer (`L=51`) execution**: zero-copy slicing of `qkvg_proj` to its contiguous `[K, V]` rows (`512/8704 = 5.9%`) with `q_heads=0` global KV store for all `T` tokens, skipping `99.5%` of `L=51` on intermediate prefill chunks (`num_logits=0`) and running `L=51` `Q/G`, global attention, `o_proj`, MLP, and TP=2 AllReduces **only on the `num_logits` finishing rows** on finishing and packed prefill chunks.
  - **Ada (`sm_89`) & Ampere (`sm_86`) — Automatic Meta QAT INT4-g256 W4A8 Backend**: automatically selects `Muse-Glimmer-1.5-30B-INT4` + INT4 DFlash-2 on `< sm_120` replicas, repacking weights in-place (zero extra VRAM) into QEngine's zero-shift 16-row MMA layout (`q` / `q^8`) with tile-packed `half2(scale, offset)` metadata, register-transposed B-fragment INT8 quantization, and shared mapped host-pinned `embed_tokens` (`-693 MB/GPU`). Executes 2-CTA/SM 4-warp `128×64` dynamic-SMEM `cp.async` INT8 Tensor Core MMA (`mma.m16n8k32.s8`) for prefill, exact-occupancy Forge persistent K-split verify MMA (`M=5..64`), `__dp4a` GEMV for `M <= 4`, byte-exact elementwise-to-INT8 fusions (`post_norm + res + pre_norm → INT8`, `attention_gate → INT8`) plus paired Gate/Up SwiGLU epilogue with single-pass pre-amax down quantization, and compute-balanced 256-column-aligned asymmetric TP=2 splits (`0.63 / 0.37` across RTX 4000 Ada + RTX A4000).
- **Native Pre-Transposed FP8 KV Cache, SM86+ INT4/INT8 Tensor Core Attention & Zero-Alloc Pinned Slabs**
  - **Blackwell (`sm_120a`, `kv=FP8`)**: scale-free E4M3 KV cache (`global_pool` + `local_ring` + arbitrary-`start_pos` sliding chunks) with 8-warp token-packed FP8 QK-norm/RoPE (`sin/cos[64]` computed once per token in SMEM), pre-transposed 16-token permuted `V` blocks and race-free double-buffered `cp.async.cg.16` `BK=64` FP8 Tensor Core (`mma.m16n8k32.f32.e4m3`) FlashAttention-2 (`BQ=1/4/8`, 2 CTAs/SM) with `FMA-softmax`, rescale-skip fast path when `rm <= m[row]`, 16B-aligned `float4`/`bf162` split-KV merge, and fixed-grid `O(ng)` proportional per-group global attention splits (`attn_merge_prop_kernel`), delivering **2× faster attention**, **2× KV capacity**, and **2× smaller 39.6 MiB raw-DMA tail snapshots**.
  - **Ada / Ampere (`sm_86`/`sm_87`/`sm_89`, `kv=INT4/INT8`)**: selected only when every device in the replica is compute capability `8.6`/`8.7`/`8.9` (Blackwell and `sm_90+` replicas keep their FP8/FP16 paths bit-for-bit; real INT8 kernels compile into all `sm_8x` images — matching the `sm_80` `cp.async`/MMA floor — and to a trap stub in `sm_90+` images so `sm_120a` carries `0` stack bytes), with asymmetric INT4 group-32 global KV (`66,560 B` per 32-token paged block, **3.2× smaller** than FP16, matching Meta's QAT global KV training scheme) with QEngine precomputed integer widening metadata + INT8 sliding-window rings (`21.4 MB/slot`, **2× smaller** tails), executed with **0-spill** (`STACK:0` on `sm_86`/`sm_89`/`sm_120a`) double-buffered `cp.async` native INT8 Tensor Core FlashAttention (`mma.m16n8k32.s32.{s8,u8}.s8.s32`, FP32 softmax, V-scale folding + deterministic 16-step ordered dithering), Glimmer Forge-style 32K-key INT8 prefill staging (`8.25 MiB` per KV head; scratch grows automatically for TP=1 replicas), split-KV direct attention for short and deep packed prefill segments, and 2-query/warp `width=16` pipelined INT8-TC verify kernels — **1.32–1.61× faster prefill attention**, **1.21–2.07× faster verify attention** (kernel-level), and **~3.0× more GPU KV tokens** than the FP16 fallback on the same VRAM budget (`98,352` blocks = `3.15M` tokens vs `32,397` blocks = `1.04M` tokens). Setting `NVBLINK_DISABLE_INT8_KV=1` restores the legacy selection: FP8 KV on all-`sm_89` replicas and FP16 KV on the mixed `sm_89` + `sm_86` pair (any other value, e.g. `=0`, keeps INT4/INT8). Fixed-grid proportional global splits are not used with INT8 KV.
  - 3-tier prefix caching (GPU VRAM → chunked-growth `PinnedSlabPool` host RAM → `O_DIRECT` Optane/SSD slabs) with dedicated per-rank `xfer_stream` non-blocking restores/D2H offloads (overlapping H2D/disk restores with active prefill/verify via a `restoring` request state and HBM D2D staging), raw-DMA target + DFlash-2 draft ring snapshots, and 4-tier O(1) eviction (`dead → superseded → active → shared_prefix` with dead-block GPU fast-drop and 30s tool-call tail hold).
- **Lossless Zero Entropy Speculative Decoding (`arXiv:2612.25280`, Algorithm 1), Vectorized Top-K & DFlash-2 Turbo**
  - Full CUDA DFlash-2 drafter with width-specific execution across all 5 drafter layers (`W_blk = stride_s + 1 ∈ {4, 8, 16}`) on INT4 replicas, QEngine-style rank-768 screened draft `lm_head` on INT4 replicas (top-224 exact `dp4a`, `-1.25 ms/draft`, `99.6–99.9%` top-1 recall), and native SM120 FP8 E4M3 ring-buffer KV (`kDfTileBK=64` double-buffered `mma.m16n8k32.f32.e4m3`, 0 spills, saving `1.02 GB` VRAM at `B=48` and halving draft tail snapshots), fused pre-amax into `conv`/`draft_swiglu`, short-block `block_n=8` drafting when `nd <= 7`, `B <= 16` split-KV attention, zero-spill 512-thread `bf16_to_ord` pigeonhole top-16 selection (`56–68 µs`, exact radix tie fallback), async contiguous `2K`-chunk batched context ingestion with pinned host staging, one-way rank-0-only TP=2 `top16` exchange (skipping rank-1 `hproj`/`selector`/codebooks/D2H, `-210 MB` on rank 1), greedy & stochastic best-first draft trees in `--serve`, and per-batch CUDA Graphs (up to 256 shapes).
  - **Bit-Exact Vectorized Zero-`tanhf` Pigeonhole `logit_softcap_topk64`**: 128-bit BF16-order pigeonhole threshold + shared-memory bitonic sort with symmetric `±6.5` saturation and subnormal FTZ exactness guards (`108 µs/launch` on Blackwell at `T=192, V=202048` vs ~`1.5–2.5 ms` scalar histogram scan), paired with SMEM-staged `top64_reduce_kernel`.
  - **Zero Entropy Speculation (ZE, `beta=0.25`, `K=16`)**: fixes per-position exponential-race randomness (`argmax_k ln(U) / p_k`, mathematically 100% lossless), builds a 16-node best-first draft tree via $\Phi_\beta(q; u_t)_i \propto u_{t,i}^{\beta/q_i}$ directly inside a parallelized `selector_kernel` (single-load `pred × hp` warp-shuffle reductions, 16-lane parallel ZE race, 256-thread frontier argmax) with zero extra drafter passes, verifies all 16 tree nodes in parallel via CUDA-Graph-safe FP8/FP16 masked tree attention, and commits only the accepted path's KV + draft features (`mean_accept_len` `5.17 → 6.05`, up to `8.2` on mid-context turns).
- **Heterogeneous Multi-GPU Serving, Late-Binding Pull Dispatch & Packed Prefill**
  - **Late-Binding Pull-Based Cold-Prompt Dispatch (`nvblink-serve`)**: keeps warm continuations sticky to their home replica while dispatching cold prompts on demand as replicas finish work — longest-processing-time (LPT) pull with shared system-prefix tie-breaking on Blackwells, and a calibrated finish-time guard (`1.25× + 9.5s` downstream reserve, `<=12` active reqs) with shortest-eligible pull on Ada/A4000 TP=2 — cutting warm Turn-1+ p90 TTFT `2.5–4×` (`10.6s → 2.6–4.4s`) and eliminating push-routing straggler tails.
  - **Multi-Request Packed Prefill, Mixed Prefill+Verify v3 & Warm-TTFT Deadline Quantum**: packs up to 8 ready prefill chunks into a single `<= 4096`-token forward pass (`SlidingChunkSeg[8]` + per-CTA `AttnGroup`), folds DFlash-2 tree/chain verify rows into packed prefill on fixed `T_pre + T_dec <= 4096` (`16×256` M-tile aligned with sparse `L=51` preserved and `>2K` batched draft context ingest) to eliminate standalone verify weight sweeps (`ver_fwd` `-36.8%`), and combines backlog-gated 1:1 warm cut-in with a bounded 4K quantum for multi-chunk returning-warm prompts (`>=2s` age override at light load), slashing saturated warm Turn-1+ TTFT p90/p95 to **4.63s / 5.50s** (**8.36×** lower p95 vs `45.96s`) and interactive warm p95/max to **3.47s / 3.68s** (**3.61× / 5.22×** lower).
  - **Shared `<|eot|>` System-Prompt Checkpoints & Opt-In Periodic Checkpointing (`--prefix-checkpoint-interval`)**: automatically captures hot 32-aligned system-prompt checkpoints at the first `<|eot|>` boundary (`shared_prefix` protected from lineage supersession and LRU tail eviction) with lazy `pos==0` prefix upgrade, unlocking Turn-0 prefix sharing across concurrent agents on top of 3-tier prefix caching.
  - **Shared Verify-Row Budget, SM120 48-Slot Concurrency & Piecewise `T=128/256` Verify (`--dflash-max-verify-rows`)**: dynamically quantizes uniform DFlash-2 draft widths `{16, 8, 4}` against a per-replica verify-row budget (`256` SM120 / `64` INT4) with fair round-robin rotation and sliced DFlash-2 `lm_head`/`top64`/`selector` (`stride_s ∈ {3, 7, 15}`), allocates up to `48` concurrent slots and `131,072` global KV blocks (`3.54M` tokens) on 48 GB Blackwell GPUs, captures verify CUDA Graphs up to `T <= 512`, and on SM120 shapes `N=9..15` verify batches into a `node_logp`-ranked mix of `16`- and `8`-node lanes totalling `T=128` (`N=17..19` stays on `16×8 = 128` standalone to avoid crossing the `M=128` GEMM tile cliff; `N >= 20` steps up to `32×8 = 256` in one graphed pass).
  - **Auto Replica Planner & Per-Replica Phase Accounting**: places `>=24 GB` GPUs as independent TP=1 replicas and pairs smaller mixed GPUs (`16–20 GB`) as TP=2 replicas, exposing zero-overhead per-replica wall-clock phase telemetry (`pre_fwd`, `draft`, `ver_fwd`, `tail_alloc`/`d2h`/`h2d`, `cublas_tune`, `idle`) via `/metrics`.
  - **Graph-Safe Custom 2-GPU AllReduce (`DualGpuComm`)**: direct PCIe posted-write spin P2P (`3.5 µs` at `T=1`, `8.6 µs` at `T=16` on Blackwell Gen5 P2P), plus dual non-P2P host-RAM transports on mixed PCIe cards: **2-part overlapped Copy-Engine DMA (`ceAR` + `pov`)** with fused `local + peer` norm/quantization for eager prefill (`T >= 256`, `19.8 GB/s` full duplex on PCIe Gen4 x16, zero SM occupancy) and **CUDA-Graph-safe `hostp7`** coalesced 64-bit single-copy tagged-word (`ld/st.relaxed.sys.global.u64`, 3 BF16 + 16-bit sequence tag per 64-bit word, `W=4`) BF16 AllReduce for small-message verify/draft/decode (`M <= 128`).

---

## Measured Benchmarks

Hardware: **2× RTX PRO 5000 Blackwell 48 GB (`sm_120`, P2P=yes, 1238 GB/s) + 1× RTX 4000 Ada 20 GB (`sm_89`, 335 GB/s) + 1× RTX A4000 16 GB (`sm_86`, 406 GB/s)**, Threadripper PRO 9985WX, CUDA 13.5.

### Concurrent Long-Context Coding-Agent Traces (45 agents × 3 turns = 135 turns, `2K–70K` prompts, `T=1.0, top_p=0.95, top_k=64`)

Exact apples-to-apples comparison on `bench/bench_agents_89.py` (all runs: `0` failed requests, `100.0%` valid tool calls):

| Configuration / Topology | GPUs Used | `turns/min` | Wall Time | Uncached Prefill | Output Tok/s | TTFT p50 / p99 | Mean Accept | vs Baseline |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`muse-inference 0.1.0rc5` (2× TP=1 + sticky proxy, DFlash) — *Baseline*** | 2× B5000 | 26.05 | 310.9s | 9,704 tok/s | 74.7 tok/s | 85.4s / 108.4s | — | 1.00× |
| *`nvblink` v0 (naive `i2engine` port, `1f43540`)* | 4 GPUs (`1\|3\|0,2`) | 19.34 | 418.9s | 3,204 tok/s | 51.9 tok/s | 48.3s / — | 5.29 | 0.74× |
| **`nvblink` 1× Blackwell TP=1** (`--replicas 1`, `campaign6` 3-run med) | 1× B5000 | **74.97 med** *(peak **76.28**)* | **108.0s** *(peak **106.2s**)* | **9,986 tok/s** *(peak **10,161**)* | **199.1 tok/s** *(peak **214.8**)* | **1.63s** / 100.3s | **5.26** | 2.88× *(**5.67×** vs 1× m-i)* |
| **`nvblink` Blackwell TP=2 + Ada/A4000 TP=2** (`1,3\|0,2`, `71ce634`) | 4 GPUs (2 replicas) | **73.26** | 110.6s | 10,389 tok/s | 204.4 tok/s | 15.0s / 88.4s | 6.04 | 2.81× |
| **`nvblink` 2× Blackwell DP** (`--replicas "1\|3"`) | 2× B5000 | **121.94** | 66.4s | 16,350 tok/s | 345.1 tok/s | **1.52s** / 48.7s | 4.54 | **4.68×** |
| **`nvblink` 4-GPU Hetero Auto (`--replicas auto`)** | **All 4 GPUs (`1\|3\|0,2`)** | **135.00 median** *(peak **143.81**)* | **60.0s** *(peak **56.3s**)* | **18,300 tok/s** *(peak **19,470**)* | **371.6 tok/s** *(peak **387.0**)* | **1.55s** / 46.8s | **5.42** | **5.18×** *(peak **5.52×**)* |

- **`muse-inference` baseline details:** Meta's official `Muse-Glimmer-1.5-30B-ExecuTorch/cuda-nvfp4-text/model.pte` on `muse-inference==0.1.0rc5` (native `sm120` CUDA AOTI + Helion prefill + captured CUDA graphs, `--dflash --dflash-n-draft 15 --concurrency 4 --prefix-cache-entries 8`, the max allowed by the `.pte`'s `--max-kv-seqs=16` cap) behind an async sticky-prefix queueing proxy across both Blackwells (the published NVFP4 `.pte` cannot run on the Ada 4000 or Ampere A4000). On `1× B5000` alone, `muse-inference` scored `13.23 turns/min` with DFlash (`612.4s`, `4,935` uncached tok/s) and `13.51 turns/min` without DFlash (`599.4s`, `5,054` uncached tok/s). The `4.68×` per-GPU (`5.67×` med / `5.77×` peak on `1× B5000`, `5.18×` median / `5.52×` peak full-box) gain combines 3-tier + shared system-prompt prefix caching (`65.6%` hit / `92.8%` Turn 2+ vs `6.1%` under `muse-inference`'s 8-entry GPU cache cap), multi-request packed prefill + Mixed Forward v3, late-binding pull dispatch, and ~`1.7–2.1×` faster raw NVFP4+FP8 kernels.
- **Repeatability:** 4-GPU Hetero Auto (`6896c92`, pre-Campaign 4) was measured across 6 independent cold-server runs (`143.81`, `137.46`, `135.30`, `134.70`, `133.94`, `133.01 turns/min`; 6-run median `135.00 turns/min` / `60.0s`, mean `136.37 turns/min`, `warm(T1+) TTFT p50/p90 = 0.88–1.11s / 2.61–4.38s`), adding **+10.7% median (+17.9% peak)** on top of 2× Blackwell DP (`121.94`). Single-Blackwell (`campaign6`) was measured across 3 thermally-matched paired ABBAAB cold-server runs (`75.05`, `74.97`, `74.73 turns/min`; median `74.97 turns/min` / `108.0s`, cool-start peak `76.28 turns/min` / `106.2s`, vs paired `campaign5 @ fb5e330` median `73.19` and `master @ 5916661` median `72.63`).
- See [docs/autoresearch.md](docs/autoresearch.md) for the complete **84-experiment optimization record** (Campaigns 1–6 plus Campaign 7: 11 runs targeting full-length 1,462-turn multi-turn coding traces on 1× B5000, lifting 10-turn `proxy10` `210.43 → 249.17 turns/min` [`+18.4%` raw / `+17.8%` normalized], cutting full-length `full45` per-request decode time `-12.1%` to `-13.1%`, p75 agent span `-13.5%`, warm TTFT max `3.0×` [`21.2s → 6.99s`], and `inter12` `ver_fwd` `-23.7%`), including all discarded experiments and failure postmortems.

### Single-GPU Engine Comparison (`nvblink` vs `Infernix` vs `Basalt` vs `kaiLLM` vs `muse-inference`, plus Apple M5 Max `Splash`)

Apples-to-apples comparison on a **single RTX PRO 5000 Blackwell 48 GB** (`sm_120`, 110 SMs, 300W) via `bench/bench_agents_89.py` (`T=1.0, top_p=0.95, top_k=64`, `max_completion_tokens=256`, `0` failed requests and `100.0%` valid non-truncated tool calls across every run), plus an **Apple Mac Studio M5 Max** (40-core GPU, 48 GB unified memory) reference row running `Splash 1.9.3`. `nvblink`, `Infernix`, `Basalt`, and `muse-inference` serve Meta's `Muse-Glimmer-1.5-30B-NVFP4` + `NVFP4-assistant` DFlash-2 checkpoints; `kaiLLM` and `Splash` serve their native GGUF/`kaiPTQ` Muse Glimmer checkpoints (see methodology below).

#### 45-Agent × 3-Turn Saturated Coding-Agent Replay (135 turns, `think_pause=100ms, stagger=20ms`)

| Engine (Hardware) | Checkpoint & KV / Config | `turns/min` | Wall | Uncached Prefill | Output Tok/s | Turn 2+ Cache Hit | Warm TTFT p50 / p90 / p95 | ITL p50 | Peak Mem | vs `nvblink` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nvblink`** (1× B5000, `campaign6`, `B=32`, DFlash-2 + ZE) | NVFP4, **FP8 KV**, `c=4096` | **74.97 med** *(peak **76.28**)* | **108.0s** *(**106.2s**)* | **9,986 tok/s** *(**10,161**)* | **199.1 tok/s** *(**214.8**)* | **93.0%** | **1.37s / 4.63s / 5.50s** | 41.4 ms | 35.9 GiB | **1.00×** |
| **`Infernix`** (1× B5000, `7fcd14346`, `c=8`, DFlash-2 + n-gram) | NVFP4, FP16 KV, host cache | **49.27** *(`49.54 / 48.99`)* | 164.4s | 6,705 tok/s | 135.3 tok/s | 91.9% | 18.6s / 97.8s / — | 19.4 ms | 47.0 GiB | 0.66× *(nvblink **1.52×**)* |
| **`Basalt v0.12.0`** (1× B5000, `d9dec2364a`, `r=16`, `--spec 16`) | NVFP4, FP8 KV, 48G RAM cache | **45.79** *(`45.73 / 45.85`)* | 176.9s | 6,086 tok/s | 127.7 tok/s | **93.0%** | **0.86s / 2.27s** / — | 18.1 ms | **25.2 GiB** | 0.61× *(nvblink **1.64×**)* |
| **`kaiLLM 0.1.0rc6`** (1× B5000, `9637913`, `c=16`, DFlash-2) | Dondon `Q3_K_S` W4A8, FP8 KV | **23.69** *(`23.83 / 23.55`)* | 341.9s | 3,148 tok/s | 67.4 tok/s | *(66.3% all)* | 26.0s / 131.1s / 187.8s | 60.2 ms | 46.1 GiB | 0.32× *(nvblink **3.16×**)* |
| **`muse-inference 0.1.0rc5`** (1× B5000, `c=4`, DFlash-2 `.pte`) | NVFP4/BF16 `.pte` | 13.23 *(13.51 no-DF)* | 612.4s | 4,935 tok/s | 37.3 tok/s | *(6.1% all)* | — | — | — | 0.18× *(nvblink **5.67×**)* |
| **`Splash 1.9.3`** *(Apple M5 Max 40-core, 48 GB, `c=32`, DFlash-2)* | `INT4-Q4_K` + ANE, INT8 KV | 11.18 | 724.6s | 1,484 tok/s | 30.9 tok/s | **93.0%** | 2.90s / 14.6s / 28.7s | **16.8 ms** | 31.7 GiB | 0.15× *(nvblink **6.71×**)* |

#### 12-Agent × 3-Turn Interactive Think-Time Workload (36 turns, `think_pause=2000ms, stagger=500ms`)

| Engine (Hardware) | Checkpoint & KV / Config | `turns/min` | Wall | Uncached Prefill | Output Tok/s | Turn 2+ Cache Hit | Warm TTFT p50 / p90 / max | Cold TTFT p50 | ITL p50 | Peak Mem | vs `nvblink` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nvblink`** (1× B5000, `campaign6`, default, DFlash-2 + ZE) | NVFP4, **FP8 KV** | **63.12 med** *(t2 **64.65**)* | **34.2s** *(**33.4s**)* | **8,245 tok/s** *(**8,446**)* | **174.7 tok/s** | **93.6%** | **0.62s / 3.24s / 3.68s** | 8.9s | 14.2 ms | 35.9 GiB | **1.00×** |
| **`Infernix`** (1× B5000, `7fcd14346`, `c=8`, DFlash-2 + n-gram) | NVFP4, FP16 KV | **48.28** | 44.7s | 6,347 tok/s | 131.8 tok/s | **93.6%** | 1.03s / 18.4s / — | **5.8s** | 11.9 ms | 47.0 GiB | 0.76× *(nvblink **1.31×**)* |
| **`Basalt v0.12.0`** (1× B5000, `d9dec2364a`, `r=16`, `--spec 16`) | NVFP4, FP8 KV | **41.44** *(`40.92 / 41.95`)* | 52.1s | 5,445 tok/s | 113.0 tok/s | **93.6%** | 0.64s / **1.29s** / — | 7.3s | 14.6 ms | 22.0 GiB | 0.66× *(nvblink **1.52×**)* |
| **`kaiLLM 0.1.0rc6`** (1× B5000, `9637913`, `c=16`, DFlash-2) | Dondon `Q3_K_S` W4A8, FP8 KV | **23.04** *(`22.80 / 23.28`)* | 93.8s | 3,013 tok/s | 67.4 tok/s | *(66.6% all)* | 2.61s / 8.74s / 59.4s | 42.4s | 25.0 ms | 46.1 GiB | 0.37× *(nvblink **2.74×**)* |
| **`Splash 1.9.3`** *(Apple M5 Max 40-core, 48 GB, `c=16`, DFlash-2)* | `INT4-Q4_K` + ANE, INT8 KV | 10.98 | 196.7s | 1,435 tok/s | 28.0 tok/s | 93.5% | 1.31s / 3.70s / 5.92s | 41.3s | **11.4 ms** | **20.4 GiB** | 0.17× *(nvblink **5.75×**)* |

#### Full-Length 45-Agent Coding-Agent Replay (`full45`: 1,462 turns, `2K–98K` prompts, `think_pause=2000ms, max_completion_tokens=1024`)

Full unclipped multi-turn conversations across all 45 coding agents (`39.5M` prompt tokens, `37.5M` cached = `95.0%` hit, `1.95M` uncached prefill, `~475K–493K` completion tokens; longest agent runs `70` sequential turns up to `98.4K` context, creating a fixed `138s` think-pause floor):

| Engine (Hardware) | `turns/min` | Wall *(GPU Active)* | Output Tok/s | Agent Span p50 / p75 / max | Sum Req Decode | Warm TTFT p90 / p99 / max | ITL p50 | Valid Tool Calls (Non-Trunc) | vs `nvblink` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nvblink`** (1× B5000, `campaign7`, `B=48`, FP8 target+draft KV) | **184.79** | **474.7s** *(**454.2s**)* | **1,009.4/s** | **250.8 / 322.6 / 476.6s** | **7,431s** | **2.42 / 5.21 / 6.99s** | **12.5 ms** | **1,435/1,435 (100.0%)** | **1.00×** |
| *`nvblink` (1× B5000, `master @ e44a63e`, `B=32`, pre-C7 paired)* | 183.58 *(179.54 P3)* | 477.8s *(469.9s)* | 1,016.0/s | 281.2 / 372.8 / 477.4s | 8,454s | 2.84 / 9.38 / 19.52s | 15.1 ms | 1,464/1,464 (100.0%) | *(C7 **-12.1%** dec, **2.8×** max TTFT)* |
| **`Splash 1.9.3`** *(Apple M5 Max 40-core, 48 GB, `c=32`, DFlash-2)* | **41.01** | 2,138.9s | 222.1/s | — | — | 103.2 / 193.4 / 279.5s | 52.3 ms | **1,457/1,457 (100.0%)** *(89 len-trunc)* | 0.22× *(nvblink **4.51×**)* |

- **Benchmark methodology & tuning fairness:** Each engine was tuned to its fastest single-device configuration without relaxing sampling or quality constraints.
  - **`Infernix`** (`main @ 7fcd14346`, Release Linux build, CUDA 13.5 `120a-real`): swept `--max-concurrency 4/8`, `--prefill-chunk 2048`, `--spec auto` vs `--spec dflash2 --draft-tokens auto --ngram-draft-tokens auto` (best), `--prefill-groups off`, and `--kv-dtype fp8` (`44.53 turns/min`, slower than default FP16 KV).
  - **`Basalt v0.12.0`** (`d9dec2364a`, Release `-DBASALT_MODELS=museglimmer`): converted directly from the exact same local Meta NVFP4 + DFlash-2 checkpoints, swept `--max-running 8/15/16/32` (`44.31 / 45.64 / 45.73 / 45.71`), `--kv fp8/fp16/int8/nvfp4` (`45.73 / 44.38 / 44.40 / 44.94` — `--kv fp8` was fastest and most compact), and `--no-grammar` (`45.79`, identical). Passed `--answer-room 0` (disabling default synthetic thinking-budget truncation so completion lengths match `nvblink`/`Infernix` at ~`22K` tokens), `--prompt-cache-root 512` (so Basalt checkpoints the `1,824`-token shared system prompt and matches `nvblink`'s `93.0% / 93.6%` Turn 2+ cache hit rate), and `--conversation-cache-mib 49152 --conversation-cache-slots 64 --checkpoint-pool-mib 8192` so parked agents stay resident in host RAM.
  - **`kaiLLM 0.1.0rc6`** (`main @ 9637913`, vLLM V1 + GGUF/Humming/ITQ plugin, 23 verified `sm120` native assets): `kaiLLM` serves GGUF/`kaiPTQ` checkpoints rather than Meta's safetensors NVFP4 (and unpacks NVFP4 GGUFs to 5-bit dequant rather than native FP4 tensor cores), so we swept its documented flagship Muse Glimmer checkpoints paired with Meta's `Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash-2 (`num_speculative_tokens=15, draft_sample_method=probabilistic`) and official `muse_glimmer` tool/reasoning parsers on `inter12`: `Dondon Q3_K_S` default Humming WNA16 + BF16 KV (`18.33 turns/min`, `32.0 GiB` weights) / FP8 KV (`19.27 turns/min`), `Dondon` `VLLM_GGUF_BACKEND=compact` + BF16 KV (`15.08`) / FP8 KV + GPU embed (`15.89`), `Chimachima IQ2_M` kaiPTQ ITQ (`13.1 GiB` weights, `1.28M` FP8 KV) with `ITQ_PREFILL=bf16` (`11.40`) / `ITQ_PREFILL=int8` (`15.36`), and `Dondon` in-place Humming W4A8 activation quantization `KAILLM_ACT_QUANT_DENSE=pres_fp8_tok` (`20.33`) vs `pres_i8_tok` (`22.80 / 23.28 turns/min`, best). The winning `pres_i8_tok` + `17 GB` FP8 KV config (`23.76 GiB` weights, `990,661` KV tokens, `0` preemptions) achieved `23.83 / 23.55 turns/min` at `--max-num-seqs 16` (`57.2 / 63.2 ms` ITL, `5.22 / 4.88` mean accept) vs `23.66 turns/min` at `c=32` (`117.6 ms` ITL), matching `nvblink`'s exact `66.3%` (`sat45`) / `66.6%` (`inter12`) all-turn prefix cache hit rate via vLLM Prometheus metrics (vLLM omits per-request `cached_tokens` in SSE).
  - **`Splash 1.9.3`** (`incoai/splash` on Apple Mac Studio `Mac17,14`, M5 Max 18-core CPU / 40-core GPU / 48 GB unified memory, Metal 4, macOS 27.2): served `meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K` + `Muse-Glimmer-1.5-30B-INT4-assistant` DFlash-2 with `--language-only --idle-release off` (default INT8 KV cache with `2.87–2.92M` token capacity, INT8 activations, and startup-calibrated Apple Neural Engine FFN split; `c=16` beat `c=32`'s `10.67` on `inter12`). `INT4-Q4_K` was chosen because Splash's M5 INT8 acceleration targets GGUF `Q4_K`/MLX-g64 rather than NVFP4-g16. All non-truncated tool calls were `100.0%` valid (`101/101` `sat45`, `27/27` `inter12`; incremental tool streaming emits partial tool-call stubs on `finish_reason="length"` at 256 tokens).
  - **Architectural tradeoffs:** `nvblink` leads total throughput on both saturated (**1.52×** med / **1.55×** peak vs Infernix, **1.64×** / **1.67×** vs Basalt, **3.16×** / **3.22×** vs kaiLLM, **5.67×** / **5.77×** vs `muse-inference`, **6.71×** vs M5 Max Splash) and interactive (**1.31×** vs Infernix, **1.52×** vs Basalt, **2.74×** vs kaiLLM, **5.75×** vs M5 Max Splash) workloads, plus caps interactive warm Turn-1+ worst-case TTFT at **3.68s** (`0.62s` p50), driven by native FP8 Tensor Core FlashAttention-2 (`FMA-softmax` + proportional global splits), L2-sliced cuBLASLt NVFP4 prefill, token-packed FP8 QK-RoPE, `M > 16` cuBLASLt verify/draft, Mixed Prefill+Verify v3 with sparse `L=51` preserved, `M=128` mixed `16/8` standalone verify, bounded returning-warm TTFT quanta, and 16-node Zero Entropy DFlash-2 trees with zero-spill pigeonhole top-16. `Basalt` stands out for minimal B5000 VRAM (`22.0–25.2 GiB`), deterministic batch-invariant outputs, and lowest warm Turn-1+ p90 TTFT (`2.27s` saturated, `1.29s` interactive); `Infernix` leads cold TTFT (`5.8s`) on 12-agent interactive with built-in n-gram + DFlash-2 speculation; `kaiLLM` brings broad GGUF/`kaiPTQ` support and strong DFlash-2 acceptance (`~5.0`) on vLLM V1 without requiring native NVFP4 checkpoints; and `Splash` achieves remarkably smooth **11.4–16.8 ms** decode ITL and `20.4–31.7 GiB` unified memory footprint on Apple Silicon (M5 Max), limited primarily by prefill compute (`~1.48K tok/s`).

### Ada + Ampere TP=2 Engine Comparison (`nvblink` vs `QEngine`)

Exact apples-to-apples comparison across the **two non-Blackwell GPUs** — **1× RTX 4000 Ada 20 GB (`sm_89`) + 1× RTX A4000 16 GB (`sm_86`)** (PCIe Gen4 x16, `p2p=no`, host-RAM TP=2 exchange) — serving Meta's identical `Muse-Glimmer-1.5-30B-INT4` + `Muse-Glimmer-1.5-30B-INT4-assistant` checkpoints via `bench/bench_agents_89.py` (`T=1.0, top_p=0.95, top_k=64`, `max_completion_tokens=256`, `0` failed requests and `100.0%` valid non-truncated tool calls across every run):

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

- **QEngine tuning & fairness:** Built `QEngine v2.7.3` (`f5d940a`) natively for `sm_86;sm_89` (`src/models/glimmer/build.sh`) with `--vision 0` (text-only coding-agent traces) and swept `--kv-bits 8/4/16`, `--max-seqs 16/24/32`, and `--max-ctx 131072` on 12-agent saturated (`15.91 / 15.81 / 13.30 / 15.68 / 14.54 / 15.68 turns/min` vs pre-campaign `nvblink master 5916661` at `11.12 turns/min`). QEngine's default `--kv-bits 8 --max-seqs 16` was fastest and used for the 2-run head-to-head suites; `--kv-bits 16` (Meta's BF16/FP16 local-attention precision) is included alongside `nvblink`'s FP16 KV row (`NVBLINK_DISABLE_INT8_KV=1`, which selects FP16 KV on this mixed `sm_89` + `sm_86` pair; all-`sm_89` replicas fall back to FP8 KV) for full precision parity context. `nvblink` rows are measured on `master` (incl. `async-kv-cache`, Campaign 5–7 scheduling, and the `131072`-block pool cap) through the identical `bench/bench_agents_89.py` harness: 2 cold-server runs per default row, 1 run for the FP16 row, `0` failed requests and `100%` valid tool calls in every run.
- **Architectural tradeoffs:** `nvblink` leads total throughput on both saturated (**1.15×**, `+17.8%` output tok/s, `+15.4%` uncached prefill) and interactive (**1.17×** vs default QEngine, **1.38×** vs `--kv-bits 16`) workloads, interactive warm TTFT (median **`3.79s` vs `5.61s`**, `1.48×` faster; p90 **`5.45s` vs `15.8s`**), cold 29K prefill (`2,754` vs `2,351 tok/s`), GPU KV capacity (**`98,352` blocks = `3.15M` tokens vs `1.78M`**, `0` CPU block restores on `sat45`), and peak VRAM (**`32.3 GiB` vs `34.7 GiB`**, `-2.4 GiB` even with the pool grown to `98,352` blocks by the `131072`-block cap), driven by QEngine-layout INT4 packing, 2-CTA/SM `128×64` prefill tiles, fused elementwise/SwiGLU quantization, 2-part overlapped `ceAR` + `hostp7` host-RAM AllReduces, `0.63 / 0.37` compute-balanced sharding, rank-768 screened draft head + host-pinned `embed_tokens`, and 0-spill INT4/INT8 Tensor Core attention with Forge 32K prefill staging. INT4/INT8 KV is worth `+5.4%` (saturated) / `+4.4%` (interactive) `turns/min` over `nvblink`'s own FP16 KV row. `QEngine` is ahead on saturated warm TTFT (`4.62s / 11.2s` vs `5.48s / 13.5s` p50 / p90) and on ITL (`46.7 ms` vs `190.7 ms` saturated, `23.4 ms` vs `70.0 ms` interactive) and cold TTFT (`28.6s` vs `39.1s` interactive) via queue-aware prefill splitting (which drains decode batches sooner at the cost of lower aggregate `turns/min`), leads single-stream 29K decode (`295.4` vs `253.3 tok/s` SSE; primarily from QEngine's bandwidth-balanced 50/50 split vs `nvblink`'s prefill-optimal `0.63/0.37` split on Ada's 335 GB/s vs A4000's 407 GB/s bus), and produces bit-identical deterministic outputs (`21,254` / `6,076` tokens across repeats).

### Single-Stream Long-Context & Golden Parity

- **29K Needle-in-a-Haystack (`bench/check_needle_32k.py`, Blackwell TP=1, `kv=FP8`)**: **11,609–11,701 tok/s** prefill, **305.7–325.8 tok/s** decode, **2.92–2.95s** total wall time, **3/3 needles** (`128/128` exact golden prefix on `M=1`/`M=8`; `M=16` `UB=2` `down_proj` GEMV shifts a near-tie phrasing at token 5 while retrieving `3/3` needles).
- **29K Needle-in-a-Haystack (Ada+A4000 TP=2, `~28.9K` prompt, `T=0`, `3/3 needles` every run, warmup run excluded)**: `nvblink` (`master`, `kv=INT4/INT8`, `0.63/0.37`) **2,754 tok/s** prefill, **253.3 tok/s** decode, **10.95s** wall via OpenAI SSE (`2,827 tok/s` prefill / `161.5 tok/s` decode / `11.02s` direct CLI engine); the FP16-KV fallback (`NVBLINK_DISABLE_INT8_KV=1`) measures `2,665` / `214.3 tok/s` / `11.40s` SSE and `2,684` / `161.6 tok/s` / `11.64s` direct; `QEngine v2.7.3` (`4b/8b` KV + INT8 attn) **2,351 tok/s** prefill, **295.4 tok/s** decode, **12.58s** wall (SSE).
- **2.25K SWA-Boundary (`long_swa_boundary`)**: Blackwell TP=1 **10,688 tok/s** prefill, **524.1 tok/s** greedy DFlash-2 decode (`accept=10.67`); Ada+A4000 TP=2 **3,022 tok/s** prefill (`0.63` split, `kv=INT4/INT8`; `2,959` FP16 KV vs `2,029` pre-campaign).
- **Golden Parity (`bench/reference_outputs.json`)**: `0` failures across Blackwell TP=1 (`kv=FP8`) and Ada+A4000 TP=2 (`--tp-split 0.63`, both `kv=INT4/INT8` and `kv=FP16`; `NVBLINK_DISABLE_INT8_KV=0` keeps `kv=INT4/INT8`).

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
./engine/build/test_disk_kv
./engine/build/test_server_ipc
./engine/build/test_verify_plan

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
