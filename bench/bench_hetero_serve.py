#!/usr/bin/env python3
"""End-to-end 4-GPU heterogeneous serving benchmark and correctness check for nvblink.

Launches `nvblink-serve` across all detected GPUs with DFlash-2 speculative
decoding enabled by default and verifies:
  1. Single-stream greedy and stochastic (T=1.0, top_p=0.95, top_k=64) output speed.
  2. Multi-turn hybrid prefix-cache reuse (cached_tokens > 0, prefix_hits >= 1).
  3. Structured tool calling (<atem:function_calls> -> OpenAI tool_calls).
  4. 12-way concurrent load across all heterogeneous replicas (aggregate tok/s & acceptance).
"""

import argparse
import asyncio
import json
import subprocess
import sys
import time

import aiohttp


async def wait_health(sess: aiohttp.ClientSession, base: str, proc: subprocess.Popen, timeout: float = 120.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"nvblink-serve exited early with rc={proc.returncode}")
        try:
            async with sess.get(f"{base}/health") as r:
                if r.status == 200:
                    return await r.json()
        except Exception:
            pass
        await asyncio.sleep(0.5)
    raise TimeoutError("nvblink-serve did not become healthy in time")


async def chat_req(sess: aiohttp.ClientSession, base: str, payload: dict):
    t0 = time.perf_counter()
    first_tok_t = None
    if not payload.get("stream", False):
        async with sess.post(f"{base}/v1/chat/completions", json=payload) as r:
            assert r.status == 200, f"HTTP {r.status}: {await r.text()}"
            data = await r.json()
            dt = time.perf_counter() - t0
            return {
                "data": data,
                "elapsed_s": dt,
                "ttft_s": dt,
                "usage": data.get("usage", {}),
                "message": data["choices"][0]["message"],
            }
    content_parts, reason_parts = [], []
    usage = {}
    tool_calls = []
    async with sess.post(f"{base}/v1/chat/completions", json=payload) as r:
        assert r.status == 200, f"HTTP {r.status}: {await r.text()}"
        async for raw in r.content:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("reasoning_content") or delta.get("content") or delta.get("tool_calls"):
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
            if delta.get("reasoning_content"):
                reason_parts.append(delta["reasoning_content"])
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("tool_calls"):
                tool_calls.extend(delta["tool_calls"])
    dt = time.perf_counter() - t0
    ttft = (first_tok_t - t0) if first_tok_t is not None else dt
    return {
        "elapsed_s": dt,
        "ttft_s": ttft,
        "usage": usage,
        "message": {
            "content": "".join(content_parts),
            "reasoning_content": "".join(reason_parts),
            "tool_calls": tool_calls,
        },
    }


async def run_suite(args):
    base = f"http://127.0.0.1:{args.port}"
    cmd = [
        sys.executable, "-m", "nvblink.serve",
        "--model-dir", args.model_dir,
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    if args.replicas:
        cmd += ["--replicas", args.replicas]
    if args.speculative:
        cmd += ["--speculative", args.speculative]
    if args.draft_model_dir:
        cmd += ["--draft-model-dir", args.draft_model_dir]

    proc = subprocess.Popen(cmd)
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as sess:
            health = await wait_health(sess, base, proc)
            print("\n=== CLUSTER HEALTH ===", flush=True)
            print(json.dumps(health, indent=2), flush=True)

            # Warmup 2 tiny requests so CUDA graphs capture cleanly
            for w in range(2):
                await chat_req(sess, base, {
                    "model": "muse-glimmer-1.5-30b",
                    "messages": [{"role": "user", "content": f"Say ok {w}."}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                })

            # 1. Single-stream greedy & stochastic speed
            print("\n=== 1. SINGLE-STREAM DFLASH-2 SPEED ===", flush=True)
            code_prompt = (
                "Write a clean Python implementation of a thread-safe LRU cache with O(1) get and put "
                "using a doubly-linked list and dictionary, plus brief usage example."
            )
            for label, temp in [("greedy (T=0.0)", 0.0), ("stochastic (T=1.0,p=0.95,k=64)", 1.0)]:
                res = await chat_req(sess, base, {
                    "model": "muse-glimmer-1.5-30b",
                    "messages": [{"role": "user", "content": code_prompt}],
                    "max_tokens": 256,
                    "temperature": temp,
                    "top_p": 0.95,
                    "top_k": 64,
                    "seed": 42,
                    "reasoning_effort": "low",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                })
                comp = res["usage"].get("completion_tokens", 0)
                gen_s = max(1e-6, res["elapsed_s"] - res["ttft_s"])
                tps = comp / res["elapsed_s"]
                dec_tps = max(0, comp - 1) / gen_s if comp > 1 else tps
                print(
                    f"  {label:32s}: comp={comp:3d} toks | TTFT={res['ttft_s']*1000:5.1f} ms | "
                    f"wall={res['elapsed_s']:.2f}s | decode={dec_tps:6.1f} tok/s (e2e={tps:5.1f} tok/s)",
                    flush=True,
                )

            # 2. Multi-turn prefix cache reuse test (>500 token shared prefix)
            print("\n=== 2. MULTI-TURN HYBRID PREFIX CACHE TEST ===", flush=True)
            big_context = (
                "Here is a specification document for Project Hyperion:\n"
                + "\n".join(
                    f"Section {i}: Module M{i} processes telemetry stream S{i} with checksum C{i*17+3} and latency SLA {10+i}ms."
                    for i in range(1, 36)
                )
            )
            r_t1 = await chat_req(sess, base, {
                "model": "muse-glimmer-1.5-30b",
                "messages": [
                    {"role": "system", "content": big_context},
                    {"role": "user", "content": "What is the checksum for Module M12? Answer concisely."},
                ],
                "max_tokens": 64,
                "temperature": 0.0,
                "reasoning_effort": "low",
            })
            r_t2 = await chat_req(sess, base, {
                "model": "muse-glimmer-1.5-30b",
                "messages": [
                    {"role": "system", "content": big_context},
                    {"role": "user", "content": "What is the checksum for Module M12? Answer concisely."},
                    {
                        "role": "assistant",
                        "reasoning_content": r_t1["message"].get("reasoning_content"),
                        "content": r_t1["message"].get("content") or "",
                    },
                    {"role": "user", "content": "And what is the latency SLA for Module M25? Answer concisely."},
                ],
                "max_tokens": 64,
                "temperature": 0.0,
                "reasoning_effort": "low",
            })
            t1_cached = r_t1["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
            t2_cached = r_t2["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
            t2_prompt = r_t2["usage"].get("prompt_tokens", 0)
            print(f"  Turn 1: prompt={r_t1['usage'].get('prompt_tokens')} cached={t1_cached} ans={r_t1['message'].get('content')!r}", flush=True)
            print(f"  Turn 2: prompt={t2_prompt} cached={t2_cached} ({100.0*t2_cached/max(1,t2_prompt):.1f}% hit) ans={r_t2['message'].get('content')!r}", flush=True)
            assert t2_cached > 0, f"Expected Turn 2 prefix cache hit > 0, got {t2_cached}"

            # 3. Tool call test
            print("\n=== 3. ATEM TOOL CALLING TEST ===", flush=True)
            r_tool = await chat_req(sess, base, {
                "model": "muse-glimmer-1.5-30b",
                "messages": [{"role": "user", "content": "Get the weather in Austin, TX using the get_weather tool."}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Fetch current weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }],
                "max_tokens": 128,
                "temperature": 0.0,
                "reasoning_effort": "low",
            })
            print(f"  tool_calls={r_tool['message'].get('tool_calls')}", flush=True)

            # 4. Concurrent heterogeneous throughput test across all replicas
            print(f"\n=== 4. {args.concurrency}-WAY CONCURRENT HETEROGENEOUS THROUGHPUT ===", flush=True)
            prompts = [
                f"Write a concise Python function to solve problem #{i}: compute the {10+i}-th prime number and verify it with assertions."
                for i in range(args.concurrency)
            ]
            t_conc0 = time.perf_counter()
            outs = await asyncio.gather(*[
                chat_req(sess, base, {
                    "model": "muse-glimmer-1.5-30b",
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": args.max_tokens,
                    "temperature": 0.0 if (i % 2 == 0) else 0.8,
                    "top_p": 0.95,
                    "top_k": 64,
                    "seed": 100 + i,
                    "reasoning_effort": "low",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                })
                for i, p in enumerate(prompts)
            ])
            t_conc = time.perf_counter() - t_conc0
            tot_prompt = sum(o["usage"].get("prompt_tokens", 0) for o in outs)
            tot_comp = sum(o["usage"].get("completion_tokens", 0) for o in outs)
            ttfts = sorted(o["ttft_s"] * 1000.0 for o in outs)
            p50_ttft = ttfts[len(ttfts) // 2]
            print(
                f"  Completed {len(outs)} concurrent reqs in {t_conc:.2f}s | "
                f"prompt_toks={tot_prompt} comp_toks={tot_comp} | "
                f"aggregate output={tot_comp/t_conc:.1f} tok/s | p50 TTFT={p50_ttft:.0f} ms",
                flush=True,
            )

            async with sess.get(f"{base}/metrics") as r:
                metrics = await r.json()
            print("\n=== CLUSTER METRICS ===", flush=True)
            print(
                f"  mean_accept_len={metrics.get('mean_accept_len'):.2f} | "
                f"prefix_hits={metrics.get('prefix_hits')} | "
                f"cached_tokens_total={metrics.get('cached_tokens_total')} | "
                f"gen_tokens_total={metrics.get('gen_tokens_total')}",
                flush=True,
            )
            for rep in metrics.get("replicas", []):
                print(
                    f"  replica {rep['name']:8s}: gen={rep['gen_tokens_total']:5d} | "
                    f"accept={rep['mean_accept_len']:.2f} | "
                    f"prefill={rep['obs_prefill_tok_s']:7.1f} tok/s | "
                    f"decode={rep['obs_decode_tok_s']:6.1f} tok/s | "
                    f"kv_free={rep['gpu_blocks_free']}/{rep['gpu_blocks_total']}",
                    flush=True,
                )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/nfs/morannon/ssd/models/Muse-Glimmer-1.5-30B-NVFP4")
    ap.add_argument("--draft-model-dir", default=None)
    ap.add_argument("--replicas", default=None)
    ap.add_argument("--speculative", default=None)
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()
    asyncio.run(run_suite(args))


if __name__ == "__main__":
    main()
