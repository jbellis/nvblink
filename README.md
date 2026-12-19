# nvblink

Fast, heterogeneous multi-GPU C++20/CUDA inference engine and OpenAI-compatible serving backend for **Muse 1.5 Glimmer** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash-2 speculative drafter).

Zero PyTorch / vLLM / CUTLASS / NCCL runtime dependencies: links only `cudart`, `cublas`, `cublasLt`, `cuda_driver`, and `pthread`, paired with an async `aiohttp` OpenAI router that plans and load-balances across mixed-architecture NVIDIA GPUs (Ampere `sm_86`, Ada `sm_89`, Blackwell `sm_120a`, etc.).

---

## Architecture Highlights

- **Exact Muse 1.5 Glimmer Forward Pass**
  - 52 layers (39 sliding-window `2048` RoPE `theta=500000` + 13 global NoPE layers at `3, 7, ..., 51`), `hidden=6656`, `intermediate=19968`, GQA `32Q / 2KV` (`head_dim=128`), untied `vocab=202048`.
  - Weightless embedding RMSNorm (`eps=1e-5`), 4 centered `(1+w)` sandwich RMSNorms per layer (`1e-5` pre / `1e-8` post), weightless pre-RoPE per-head QK-norm + `Q × 3.87`, sigmoid-gated attention output (`self_attn.gate_proj`), plain final RMSNorm, and FP32 logit softcap `20 * tanh(raw * output_multiplier / 20)`.
- **Native ModelOpt NVFP4 Tensor Core Kernels (`sm_86`, `sm_89`, `sm_120a`)**
  - Swap-AB `mma_f16_m16n8k16` direct register-dequant NVFP4 kernel (`M <= 96`) with hardware `cvt.rn.f16x2.e2m1x2` / `cvt.rn.f16x2.e4m3x2` on Blackwell (`sm_120a`), hardware FP8 + bitwise E2M1 on Ada (`sm_89`), and bitwise E2M1/E4M3 on Ampere (`sm_86`).
  - Chunked NVFP4→BF16 dequant + FP32-accumulating `cuBLASLt` BF16 GEMM for large-`M` prefill.
  - Fused `q_proj + k_proj + v_proj + self_attn.gate_proj` (`qkvg_proj`) and `mlp.gate_proj + mlp.up_proj` (`mlp_gate_up`) with exact per-segment `weight_scale_2`.
- **GQA-16 FlashAttention-2 & Hybrid 3-Tier Prefix Cache**
  - Tensor Core `mma_f16_m16n8k16` FlashAttention-2 prefill (`BQ=4 × 16Q = 64` rows, `BK=32`) with zero-overwrite contiguous chunk staging for arbitrary sliding-window prefill lengths, and GQA-16 Tensor Core decode with SM-aware split-K.
  - Split hybrid KV cache in exact FP16:
    - **13 global layers**: paged 32-token blocks (`416 KiB` TP1 / `208 KiB` TP2 — naturally 4 KiB aligned).
    - **39 sliding-window layers**: per-slot `2080`-stride ring buffers with chronological `2048`-token tail snapshots (`78.0 MiB` TP1 / `39.0 MiB` TP2).
  - 3-tier prefix caching: GPU VRAM → pinned host RAM → `O_DIRECT` unlinked disk slabs.
- **Heterogeneous Multi-GPU Execution**
  - **Auto Replica Planner (`nvblink-serve`)**: places `>=24 GB` GPUs as independent TP=1 replicas and pairs smaller mixed GPUs (`16–20 GB`) as TP=2 replicas, with online latency-cost + sticky-prefix + KV-pressure routing.
  - **Bandwidth-Weighted Heterogeneous TP=2**: probes HBM/GDDR bandwidth of both ranks at startup and splits `intermediate_size` and `vocab_size` proportionally (e.g., `0.451 / 0.549` across RTX 4000 Ada 335 GB/s + RTX A4000 406 GB/s) so both cards finish every layer together.
  - **Graph-Safe Custom 2-GPU AllReduce (`DualGpuComm`)**: direct PCIe posted-write spin P2P (`3.51 µs` for `T=1`, `8.63 µs` for `T=16` on Blackwell Gen5 P2P) with automatic zero-copy mapped-pinned-host fallback when P2P is unavailable (Ada + A4000).
- **Lossless DFlash-2 Speculative Decoding + CUDA Graphs**
  - Full CUDA implementation of `Muse-Glimmer-1.5-30B-NVFP4-assistant` (5 sliding-window layers, target features `[1, 13, 25, 37, 49]`, dynamic width-2 grouped convolutions, raw un-normed target embeddings, single-pass top-16 candidate extraction, and GPU `CandidateSelector`).
  - Exact greedy verification and exact Leviathan et al. residual-distribution (`norm(max(0, p - q))`) stochastic rejection sampling backed by a zero-spill 2-pass histogram top-64 kernel.
  - Shape-keyed CUDA Graphs for decode and DFlash-2 verification steps (TP=1 and TP=2).

---

## Measured Benchmarks

Hardware: **2× RTX PRO 5000 Blackwell 48 GB (`sm_120`, P2P=yes, 1238 GB/s) + 1× RTX 4000 Ada 20 GB (`sm_89`, 335 GB/s) + 1× RTX A4000 16 GB (`sm_86`, 406 GB/s)**, CUDA 13.5.

### Offline Engine & Golden Reference Parity (`bench/reference_outputs.json`)

Every configuration below achieved **32/32 exact greedy token prefix match on all 4 reference prompts** (including `long_swa_boundary` at `len=2253` crossing the `2048` sliding window to retrieve `SOLARIS-7492` via global NoPE layers):

| Configuration | Interconnect / Split | Global FP16 KV Capacity | Plain Decode (B=1) | DFlash-2 Decode (`code_fib` / `long_swa`) | Mean Accept Len | Parity |
|---|---|---:|---:|---:|---:|---|
| **Blackwell TP=1** (`GPU 1`) | single GPU | 1.89M toks | 69.6 tok/s *(497.7 at B=8)* | **386.5 / 357.8 tok/s** | 6.4–10.7 | **32/32 (4/4)** |
| **Blackwell TP=2** (`GPU 1,3`) | PCIe Gen5 P2P (3.5 µs AR) | 2.10M toks | 98.7 tok/s | **603.8 / 498.9 tok/s** | 6.4–10.7 | **32/32 (4/4)** |
| **Ada + A4000 TP=2** (`GPU 0,2`) | mapped-host, **0.452 / 0.548** BW split | 531K toks *(829K plain)* | 34.9 tok/s | **177.0 / 183.2 tok/s** | 6.4–10.7 | **32/32 (4/4)** |

Prefill throughput (single Blackwell TP=1): **3,186 tok/s** at `len=2048` (643 ms).

### Live 4-GPU Heterogeneous OpenAI Serving (`bench/bench_hetero_serve.py`, DFlash-2 ON)

| Serving Topology | Replicas (all 4 GPUs) | Single-Stream Greedy | Single-Stream Stochastic (`T=1.0, p=0.95, k=64`) | Concurrent Aggregate Output | Multi-Turn Prefix Cache |
|---|---|---:|---:|---:|---|
| **Auto High-Throughput** (`--replicas auto`) | `gpu-1` (TP1), `gpu-3` (TP1), `gpu-0,2` (TP2) | **294.1 tok/s** (155 ms TTFT) | **277.3 tok/s** (156 ms TTFT) | **737.9 tok/s** (c=12, 518 ms p50 TTFT) / **707.1 tok/s** (c=24) | **97.9% hit** (1024/1046) |
| **Low-Latency 4-GPU** (`--replicas "1,3\|0,2"`) | `gpu-1,3` (P2P TP2), `gpu-0,2` (TP2) | **418.0 tok/s** (108 ms TTFT) | **354.0 tok/s** (107 ms TTFT) | **529.4 tok/s** (c=12, 751 ms p50 TTFT) | **97.9% hit** (1024/1046) |

---

## Build & Run

### 1. Build C++20/CUDA Engine

```bash
cmake -S engine -B engine/build -G Ninja
cmake --build engine/build -j
```

To speed up local rebuilds for this workstation's exact GPU architectures (`sm_86`, `sm_89`, `sm_120a`):

```bash
cmake -S engine -B engine/build -G Ninja -DCMAKE_CUDA_ARCHITECTURES="86;89;120a"
cmake --build engine/build -j
```

### 2. Serve Across All Heterogeneous GPUs (OpenAI API)

```bash
# Default: auto-plans all 4 GPUs (2x Blackwell TP1 + bandwidth-weighted Ada/A4000 TP2)
# and auto-enables DFlash-2 when <model-dir>-assistant exists:
uv run nvblink-serve \
  --model-dir /nfs/morannon/ssd/models/Muse-Glimmer-1.5-30B-NVFP4 \
  --host 127.0.0.1 --port 8000

# Low-latency 4-GPU mode (Blackwell P2P TP2 + Ada/A4000 TP2):
uv run nvblink-serve \
  --model-dir /nfs/morannon/ssd/models/Muse-Glimmer-1.5-30B-NVFP4 \
  --replicas "1,3|0,2" \
  --host 127.0.0.1 --port 8000
```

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

# Hardware topology, HBM bandwidth & P2P AllReduce probe
CUDA_DEVICE_ORDER=PCI_BUS_ID ./engine/build/nvblink_hw_probe

# Golden reference verification (single GPU, Blackwell P2P TP2, or hetero Ada+A4000 TP2)
CUDA_DEVICE_ORDER=PCI_BUS_ID ./engine/build/nvblink_engine \
  --model-dir /nfs/morannon/ssd/models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-model-dir /nfs/morannon/ssd/models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --devices 1,3 --verify-ref bench/reference_outputs.json

# End-to-end 4-GPU heterogeneous serving benchmark
uv run python3 bench/bench_hetero_serve.py --concurrency 12 --max-tokens 256
```
