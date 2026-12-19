# nvblink

Fast, heterogeneous multi-GPU C++20/CUDA inference engine and OpenAI-compatible serving backend for **Muse 1.5 Glimmer 30B** (`Muse-Glimmer-1.5-30B-NVFP4` on Blackwell + automatic `Muse-Glimmer-1.5-30B-INT4` on Ada/Ampere, paired with DFlash-2 + lossless **Zero Entropy Speculative Decoding**).

Zero PyTorch / vLLM / CUTLASS / NCCL runtime dependencies: links only `cudart`, `cublas`, `cublasLt`, `cuda_driver`, and `pthread`, paired with an async `aiohttp` OpenAI router that plans and load-balances across mixed-architecture NVIDIA GPUs (Ampere `sm_86`, Ada `sm_89`, Blackwell `sm_120a`, etc.).

---

## Architecture Highlights

- **Exact Muse 1.5 Glimmer Forward Pass**
  - 52 layers (39 sliding-window `2048` RoPE `theta=500000` + 13 global NoPE layers at `3, 7, ..., 51`), `hidden=6656`, `intermediate=19968`, GQA `32Q / 2KV` (`head_dim=128`), untied `vocab=202048`.
  - Weightless embedding RMSNorm (`eps=1e-5`), 4 centered `(1+w)` sandwich RMSNorms per layer (`1e-5` pre / `1e-8` post), weightless pre-RoPE per-head QK-norm + `Q × 3.87`, sigmoid-gated attention output (`self_attn.gate_proj`), plain final RMSNorm, and FP32 logit softcap `20 * tanh(raw * output_multiplier / 20)`.
- **Dual Quantization Backends Tailored to Each GPU Generation**
  - **Blackwell (`sm_120a`) — Native CUDA 13.5 cuBLASLt NVFP4 (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`)**: `128×4` swizzled block scales, CUDA-Graph-safe device-pointer alpha/beta, achieving **1,039–1,064 TFLOPS** (99% of silicon peak) on prefill and **671–711 TFLOPS** at `M=192` speculative verification, paired with direct register-dequant `mma_f16_m16n8k16` GEMV for `M <= 64`.
  - **Zero-Copy Elementwise-to-NVFP4 Pipeline**: fused `swiglu → swizzled NVFP4` and `post_attn + pre_ff → swizzled NVFP4` using ModelOpt calibrated static `input_scale` (eliminating BF16 HBM round-trips), pre-computed `d_amax` tracking folded into `attention_gate` and fused inter-layer `post_ff + next_pre_attn` single-pass register-cached norms, plus intermediate prefill `lm_head` skip (`num_logits=0`).
  - **Ada (`sm_89`) & Ampere (`sm_86`) — Automatic Meta QAT INT4-g256 W4A8 Backend**: automatically selects `Muse-Glimmer-1.5-30B-INT4` + INT4 DFlash-2 on `< sm_120` replicas, executing 4-stage `cp.async` INT8 Tensor Core MMA (`mma.m16n8k32.s8`) for prefill, coalesced `GEMV-MMA` (`M=5..64`) for verify, and `__dp4a` GEMV for small-batch decode with 256-column-aligned asymmetric TP=2 splits (`0.57 / 0.43` across RTX 4000 Ada + RTX A4000).
- **Native Pre-Transposed FP8 KV Cache & Bank-Free FlashAttention-2**
  - **`sm_89+` Replicas (`kv=FP8`)**: scale-free E4M3 KV cache (`global_pool` + `local_ring` + arbitrary-`start_pos` sliding chunks) with pre-transposed 16-token permuted `V` blocks and race-free double-buffered `cp.async.cg.16` `BK=64` FP8 Tensor Core (`mma.m16n8k32.f32.e4m3`) FlashAttention-2 (`BQ=1/4/8`), delivering **2× faster attention**, **2× KV capacity**, and **2× smaller 39.6 MiB raw-DMA tail snapshots**.
  - **`sm_86` Replicas (`kv=FP16`)**: bank-free XOR-swizzled `BK=32` K/V ping-pong `cp.async` FP16 FlashAttention-2 with branchless interior masking and hardware `exp2f`.
  - 3-tier prefix caching (GPU VRAM → pinned host RAM → `O_DIRECT` Optane/SSD slabs) with vectorized target + DFlash-2 draft ring snapshots for continuous multi-turn speculation.
- **Lossless Zero Entropy Speculative Decoding (`arXiv:2612.25280`, Algorithm 1) + DFlash-2 Turbo**
  - Full CUDA DFlash-2 drafter with GQA-4 Tensor Core FlashAttention, vectorized single-pass top-16 selection, batched context ingestion, and per-batch CUDA Graphs.
  - **Zero Entropy Speculation (ZE, `beta=0.25`, `K=16`)**: fixes per-position exponential-race randomness (`argmax_k ln(U) / p_k`, mathematically 100% lossless), builds a 16-node best-first draft tree via $\Phi_\beta(q; u_t)_i \propto u_{t,i}^{\beta/q_i}$ directly inside `selector_kernel` with zero extra drafter passes, verifies all 16 tree nodes in parallel via CUDA-Graph-safe FP8/FP16 masked tree attention, and commits only the accepted path's KV + draft features (`mean_accept_len` `5.17 → 6.05`, up to `8.2` on mid-context turns).
- **Heterogeneous Multi-GPU Serving, Packed Prefill & Shared Prefix Caching**
  - **Multi-Request Packed Prefill (`SlidingChunkSeg[8]` + per-CTA `AttnGroup`)**: packs up to 8 ready prefill chunks (short Turn 1/2 warm deltas and post-system-prompt tails) into a single `<= 4096`-token forward pass while keeping `BQ=8` FlashAttention-2 across arbitrary segment boundaries and indexed DFlash-2 feature capture (`launch_copy_capture_layer_indexed`), slashing median TTFT by **3–5×** (`6.5s → 2.0–2.1s` on 4 GPUs, `15.1s → 2.96s` on 1× B5000).
  - **Shared `<|eot|>` System-Prompt Checkpoints & Opt-In Periodic Checkpointing (`--prefix-checkpoint-interval`)**: automatically captures hot 32-aligned system-prompt checkpoints at the first `<|eot|>` boundary (`shared_prefix` protected from lineage supersession and LRU tail eviction) with lazy `pos==0` prefix upgrade, unlocking Turn-0 prefix sharing across concurrent agents on top of 3-tier prefix caching (GPU VRAM → pinned host RAM → `O_DIRECT` Optane/SSD slabs).
  - **Shared Verify-Row Budget (`--dflash-max-verify-rows`)**: dynamically quantizes uniform DFlash-2 draft widths `{16, 8, 4}` against a per-replica verify-row budget (`192` SM120 / `64` INT4) with fair round-robin rotation and sliced DFlash-2 `lm_head`/`top64`/`selector` (`stride_s ∈ {3, 7, 15}`), eliminating overflow decode starvation on heterogeneous older-GPU TP=2 replicas.
  - **Auto Replica Planner (`nvblink-serve`)**: places `>=24 GB` GPUs as independent TP=1 replicas and pairs smaller mixed GPUs (`16–20 GB`) as TP=2 replicas, with EMA prefill/decode tracking, warm-prefix hysteresis, and soft prompt capping so older cards drain short/mid-context turns while Blackwells process 30K–98K contexts.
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
| **`nvblink` 1× Blackwell TP=1** (`--replicas 1`) | 1× B5000 | **65.10** | 124.4s | 8,685 tok/s | 173.6 tok/s | **2.96s** / 109.8s | 5.08 | 2.50× *(4.92× vs 1× m-i)* |
| **`nvblink` Blackwell TP=2 + Ada/A4000 TP=2** (`1,3\|0,2`, `71ce634`) | 4 GPUs (2 replicas) | **73.26** | 110.6s | 10,389 tok/s | 204.4 tok/s | 15.0s / 88.4s | 6.04 | 2.81× |
| **`nvblink` 2× Blackwell DP** (`--replicas "1\|3"`) | 2× B5000 | **117.40** | 69.0s | 15,715 tok/s | 328.8 tok/s | **2.10s** / 52.6s | 5.21 | **4.51×** |
| **`nvblink` 4-GPU Hetero Auto (`--replicas auto`)** | **All 4 GPUs (`1\|3\|0,2`)** | **127.70 median** *(peak **134.24**)* | **63.4s** *(peak **60.3s**)* | **17,528 tok/s** *(peak **18,278**)* | **346.4 tok/s** *(peak **370.8**)* | **2.12s** / 48.4s | **4.83** | **4.90×** *(peak **5.15×**)* |

- **`muse-inference` baseline details:** Meta's official `Muse-Glimmer-1.5-30B-ExecuTorch/cuda-nvfp4-text/model.pte` on `muse-inference==0.1.0rc5` (native `sm120` CUDA AOTI + Helion prefill + captured CUDA graphs, `--dflash --dflash-n-draft 15 --concurrency 4 --prefix-cache-entries 8`, the max allowed by the `.pte`'s `--max-kv-seqs=16` cap) behind an async sticky-prefix queueing proxy across both Blackwells (the published NVFP4 `.pte` cannot run on the Ada 4000 or Ampere A4000). On `1× B5000` alone, `muse-inference` scored `13.23 turns/min` with DFlash (`612.4s`, `4,935` uncached tok/s) and `13.51 turns/min` without DFlash (`599.4s`, `5,054` uncached tok/s). The `4.51×` per-GPU (`4.90×` median / `5.15×` peak full-box) gain combines 3-tier + shared system-prompt prefix caching (`65–66%` hit / `93%` Turn 2+ vs `6.1%` under `muse-inference`'s 8-entry GPU cache cap), multi-request packed prefill, and ~`1.6–2.0×` faster raw NVFP4+FP8 kernels.
- **Repeatability:** 4-GPU Hetero Auto (`1c1ee1e` / `977f809`) was measured across 4 independent cold-server runs (`134.24`, `127.86`, `127.53`, `123.41 turns/min`; 4-run median `127.70 turns/min` / `63.43s`, `±3%` Turn-0 async routing variance). Adding the Ada 4000 + A4000 INT4 W4A8 replica (`0,2`) on top of 2× Blackwell DP (`117.40`) adds **+8.8% median (+14.3% peak)** throughput (`1.96×` median / `2.06×` peak vs single Blackwell).
- See [docs/autoresearch.md](docs/autoresearch.md) for the complete **38-experiment optimization record** (Campaign 1: 25 runs `19.34 → 117.21 turns/min`; Campaign 2: 13 runs testing `muse-inference` architectural ideas `100.35 → 134.24 peak / 127.70 median turns/min` and `3×` lower median TTFT), including all discarded experiments and failure postmortems.

### Single-Stream Long-Context & Golden Parity

- **29K Needle-in-a-Haystack (`bench/check_needle_32k.py 1`, Blackwell TP=1, `kv=FP8`)**: **10,832–10,988 tok/s** prefill, **304–307 tok/s** decode, **3.06–3.09s** total wall time, **3/3 needles**, **128/128** exact golden prefix match.
- **2.25K SWA-Boundary (`long_swa_boundary`, Blackwell TP=1)**: **9,006 tok/s** prefill, **514.0 tok/s** greedy DFlash-2 decode (`accept=10.67`).
- **Golden Parity (`bench/reference_outputs.json`)**: `0` failures across both Blackwell TP=1 (`kv=FP8`) and Ada+A4000 TP=2 (`kv=FP16`, `32/32` on all 4 prompts).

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

Runtime diagnostic toggles: `NVBLINK_DISABLE_ZERO_ENTROPY=1`, `NVBLINK_ZE_BETA=0.25`, `NVBLINK_DISABLE_FP8_KV=1`, `NVBLINK_DISABLE_FUSED_NVFP4=1`, `NVBLINK_DISABLE_CUBLASLT_FP4=1`, `NVBLINK_DISABLE_PACKED_PREFILL=1`, `NVBLINK_DISABLE_SYS_CHECKPOINT=1`, `NVBLINK_DFLASH_MAX_VERIFY_ROWS=<N>`, `NVBLINK_PREFIX_CHECKPOINT_INTERVAL=<tokens>`.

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
