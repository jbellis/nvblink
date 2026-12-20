#!/usr/bin/env python3
"""Replay real multi-turn coding-agent proxy traces concurrently against an OpenAI-compatible server."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any
from urllib.parse import urlparse, urlunparse

import aiohttp

DEFAULT_TRACES = Path("/nfs/morannon/ssd/ultraterminals/traces/dsf_v1/traces")


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0.0, min(len(ordered) - 1.0, (len(ordered) - 1) * p))
    lo = math.floor(index)
    hi = math.ceil(index)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo))


def estimate_prompt_tokens(request: dict[str, Any]) -> int:
    chars = len(json.dumps(request.get("messages", []), ensure_ascii=False))
    if request.get("tools"):
        chars += len(json.dumps(request["tools"], ensure_ascii=False))
    return max(1, (chars + 3) // 4)


def read_trajectories(
    directory: Path,
    *,
    min_turns: int = 6,
    sort_by: str = "longest",
    max_files: int = 0,
) -> list[tuple[str, list[dict[str, Any]]]]:
    paths = sorted(directory.glob("*.jsonl"))
    if not paths:
        raise ValueError(f"no *.jsonl traces found in {directory}")
    rows: list[tuple[int, str, list[dict[str, Any]]]] = []
    skipped_records = 0
    for path in paths:
        turns: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    skipped_records += 1
                    continue
                req = record.get("request") if isinstance(record, dict) else None
                if not isinstance(req, dict) or not isinstance(req.get("messages"), list):
                    skipped_records += 1
                    continue
                turns.append({"request": req, "estimated_prompt_tokens": estimate_prompt_tokens(req)})
        if len(turns) >= min_turns:
            last_est = turns[-1]["estimated_prompt_tokens"]
            rows.append((last_est, path.stem, turns))
    if skipped_records:
        print(f"Warning: skipped {skipped_records} malformed/non-request trace lines", file=sys.stderr)
    if sort_by == "longest":
        rows.sort(key=lambda item: (-item[0], item[1]))
    else:
        rows.sort(key=lambda item: item[1])
    if max_files > 0:
        rows = rows[:max_files]
    return [(name, turns) for _, name, turns in rows]


def select_turns(
    trajectories: list[tuple[str, list[dict[str, Any]]]],
    turns_per_agent: int,
    mode: str,
    start_turn: int | None,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for agent_index, (agent, turns) in enumerate(trajectories):
        count = len(turns) if turns_per_agent == 0 else min(turns_per_agent, len(turns))
        effective_mode = ("early", "mid", "peak")[agent_index % 3] if mode == "mixed" else mode
        if start_turn is not None:
            start = min(start_turn, max(0, len(turns) - count))
        elif effective_mode == "early":
            start = 0
        elif effective_mode == "mid":
            start = max(0, (len(turns) - count) // 2)
        else:
            start = max(0, len(turns) - count)
        for turn_index in range(start, start + count):
            item = turns[turn_index]
            selected.append({
                "agent": agent,
                "agent_index": agent_index,
                "turn_index": turn_index,
                "bucket": effective_mode,
                "request": item["request"],
                "estimated_prompt_tokens": item["estimated_prompt_tokens"],
            })
    return selected


def metrics_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunparse(parsed._replace(path=f"{path}/metrics", params="", query="", fragment=""))


async def fetch_metrics(session: aiohttp.ClientSession, base_url: str) -> dict[str, Any]:
    url = metrics_url(base_url)
    try:
        async with session.get(url) as resp:
            body_text = await resp.text()
            parsed = None
            try:
                parsed = json.loads(body_text)
            except json.JSONDecodeError:
                pass
            return {"available": resp.status == 200, "status": resp.status, "body": parsed, "raw": body_text}
    except Exception as exc:
        return {"available": False, "status": None, "body": None, "error": f"{type(exc).__name__}: {exc}"}


def tool_call_count(tool_calls: dict[int, dict[str, Any]]) -> tuple[int, int]:
    total = 0
    valid = 0
    for _, call in sorted(tool_calls.items()):
        total += 1
        fn = call.get("function") or {}
        args_str = fn.get("arguments", "")
        if isinstance(args_str, dict):
            valid += 1
            continue
        if isinstance(args_str, str):
            try:
                val = json.loads(args_str)
                if isinstance(val, dict):
                    valid += 1
            except json.JSONDecodeError:
                pass
    return total, valid


async def send_turn(
    session: aiohttp.ClientSession,
    base_url: str,
    item: dict[str, Any],
    *,
    model_name: str,
    temperature: float,
    top_p: float,
    top_k: int,
    max_completion_tokens: int,
    seed: int,
) -> dict[str, Any]:
    trace_request = item["request"]
    cap = max_completion_tokens or trace_request.get("max_completion_tokens") or 256
    body: dict[str, Any] = {
        "model": model_name,
        "messages": trace_request["messages"],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "max_completion_tokens": cap,
    }
    for key in ("tools", "reasoning_effort"):
        if key in trace_request and trace_request[key] is not None:
            body[key] = trace_request[key]

    started = time.perf_counter()
    first_token_at: float | None = None
    status: int | None = None
    error: str | None = None
    stream_errors: list[str] = []
    malformed: list[str] = []
    saw_done = False
    usage: dict[str, Any] = {}
    messages = {"content": "", "reasoning_content": "", "reasoning": ""}
    tool_calls: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    event_data: list[str] = []

    def process_event(data: str) -> None:
        nonlocal first_token_at, saw_done, finish_reason, usage
        if data == "[DONE]":
            saw_done = True
            return
        try:
            payload = json.loads(data)
        except json.JSONDecodeError as exc:
            malformed.append(f"json:{exc.msg}")
            return
        if not isinstance(payload, dict):
            malformed.append("non_dict_chunk")
            return
        if payload.get("error"):
            stream_errors.append(str(payload["error"])[:300])
            return
        if isinstance(payload.get("usage"), dict):
            usage = payload["usage"]
        for choice in payload.get("choices") or []:
            delta = choice.get("delta") or {}
            for field in ("content", "reasoning_content", "reasoning"):
                piece = delta.get(field)
                if piece:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    messages[field] += piece
            for part in delta.get("tool_calls") or []:
                idx = int(part.get("index", 0))
                current = tool_calls.setdefault(idx, {"function": {}})
                if part.get("id"):
                    current["id"] = part["id"]
                if part.get("type"):
                    current["type"] = part["type"]
                fn = part.get("function") or {}
                for k, v in fn.items():
                    if isinstance(v, str):
                        current["function"][k] = current["function"].get(k, "") + v
                    elif v is not None:
                        current["function"][k] = v
                if first_token_at is None:
                    first_token_at = time.perf_counter()
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]

    try:
        async with session.post(f"{base_url.rstrip('/')}/chat/completions", json=body) as resp:
            status = resp.status
            if status != 200:
                error = (await resp.text())[:1000]
            else:
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if not line:
                        if event_data:
                            process_event("\n".join(event_data))
                            event_data = []
                    elif line.startswith("data:"):
                        event_data.append(line[5:].lstrip(" "))
                if event_data:
                    process_event("\n".join(event_data))
                if not saw_done:
                    malformed.append("stream ended without [DONE]")
    except (aiohttp.ClientError, asyncio.TimeoutError, asyncio.CancelledError) as exc:
        if isinstance(exc, asyncio.CancelledError):
            raise
        error = f"{type(exc).__name__}: {exc}"

    finished = time.perf_counter()
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    prompt_tokens = int(usage.get("prompt_tokens", item["estimated_prompt_tokens"]) or 0)
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached_tokens = int(details.get("cached_tokens", details.get("cache_read_input_tokens", 0)) or 0) if isinstance(details, dict) else 0
    calls, valid_calls = tool_call_count(tool_calls)
    reasons = messages["reasoning_content"] + messages["reasoning"]
    output_text = messages["content"] + reasons
    failures: list[str] = []
    if status != 200:
        failures.append(f"http_{status}" if status is not None else "http_error")
    if error:
        failures.append("request_error")
    if stream_errors:
        failures.append("stream_error")
    failures.extend("malformed_sse" for _ in malformed)
    if not completion_tokens:
        failures.append("zero_completion_tokens")
    truncated = (not output_text and not tool_calls and finish_reason == "length"
                 and cap and completion_tokens >= cap)
    if not output_text and not tool_calls and not truncated:
        failures.append("empty_output")
    return {
        "agent": item["agent"],
        "agent_index": item["agent_index"],
        "turn_index": item["turn_index"],
        "bucket": item["bucket"],
        "status": status,
        "success": not failures,
        "failures": failures,
        "error": error or ("; ".join(stream_errors + malformed) if stream_errors or malformed else None),
        "ttft_ms": (first_token_at - started) * 1000.0 if first_token_at else None,
        "total_ms": (finished - started) * 1000.0,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "tool_calls": calls,
        "valid_tool_calls": valid_calls,
        "reasoning_chars": len(reasons),
        "saw_done": saw_done,
    }


async def run(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(42)
    trajectories = read_trajectories(
        args.traces_dir,
        min_turns=max(args.turns_per_agent, 6),
        sort_by=args.sort,
    )
    need_total = args.agents + args.warmup_agents
    if need_total > len(trajectories):
        raise ValueError(f"requested {need_total} trajectories but found {len(trajectories)}")

    # Stride evenly across top-89 longest trajectories so early/mid/peak buckets stay representative.
    pool = trajectories[: max(89, args.agents)]
    if args.agents < len(pool):
        step = len(pool) / float(args.agents)
        chosen = [pool[int(i * step)] for i in range(args.agents)]
    else:
        chosen = pool[: args.agents]

    warmup_pool = trajectories[len(pool): len(pool) + args.warmup_agents]
    tasks = select_turns(chosen, args.turns_per_agent, args.mode, args.start_turn)
    if not tasks:
        raise ValueError("turn selection produced no requests")

    summary_stats = {
        "agents": len(chosen),
        "requests": len(tasks),
        "estimated_prompt_tokens_min": min(x["estimated_prompt_tokens"] for x in tasks),
        "estimated_prompt_tokens_p50": percentile([x["estimated_prompt_tokens"] for x in tasks], 0.5),
        "estimated_prompt_tokens_max": max(x["estimated_prompt_tokens"] for x in tasks),
    }
    if args.dry_run:
        print(f"Dry run: {len(chosen)} agents, {len(tasks)} turns (pool={len(pool)} from {len(trajectories)})")
        print(f"Est prompt tokens min/p50/max: {summary_stats['estimated_prompt_tokens_min']} / "
              f"{summary_stats['estimated_prompt_tokens_p50']:.0f} / "
              f"{summary_stats['estimated_prompt_tokens_max']}")
        return {"dry_run": True, **summary_stats}

    timeout = aiohttp.ClientTimeout(total=None, connect=60, sock_read=None)
    connector = aiohttp.TCPConnector(limit=0)
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    async with aiohttp.ClientSession(connector=connector, timeout=timeout, headers=headers) as session:
        if warmup_pool:
            print(f"TIMING start warmup {int(time.time() * 1000)}", flush=True)
            warm_tasks = select_turns(warmup_pool, 1, "early", 0)
            await asyncio.gather(*(
                send_turn(
                    session, args.base_url, item,
                    model_name=args.model,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_completion_tokens=32,
                    seed=9000 + i,
                )
                for i, item in enumerate(warm_tasks)
            ))
            print(f"TIMING end warmup {int(time.time() * 1000)}", flush=True)

        before = await fetch_metrics(session, args.base_url)
        by_agent: dict[int, list[dict[str, Any]]] = {}
        for item in tasks:
            by_agent.setdefault(item["agent_index"], []).append(item)

        results: list[dict[str, Any]] = []
        results_lock = asyncio.Lock()
        print(f"TIMING start bench {int(time.time() * 1000)}", flush=True)
        wall_start = time.perf_counter()

        async def worker(agent_index: int, items: list[dict[str, Any]]) -> None:
            if args.stagger_ms:
                await asyncio.sleep(agent_index * args.stagger_ms / 1000.0)
            rng = random.Random(42 + agent_index * 131)
            for turn_position, item in enumerate(items):
                seed = args.seed_base + agent_index * 1000 + turn_position
                res = await send_turn(
                    session, args.base_url, item,
                    model_name=args.model,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_completion_tokens=args.max_completion_tokens,
                    seed=seed,
                )
                res["turn_position"] = turn_position
                async with results_lock:
                    results.append(res)
                if turn_position + 1 < len(items) and args.think_pause_ms > 0:
                    await asyncio.sleep(args.think_pause_ms * rng.uniform(0.8, 1.2) / 1000.0)

        stop_progress = asyncio.Event()

        async def progress_reporter() -> None:
            while not stop_progress.is_set():
                try:
                    await asyncio.wait_for(stop_progress.wait(), timeout=15.0)
                    break
                except asyncio.TimeoutError:
                    pass
                elapsed = time.perf_counter() - wall_start
                async with results_lock:
                    done = len(results)
                    ok = sum(r["success"] for r in results)
                    err = done - ok
                    p_tok = sum(r["prompt_tokens"] for r in results)
                    c_tok = sum(r["cached_tokens"] for r in results)
                    g_tok = sum(r["completion_tokens"] for r in results)
                raw_m = await fetch_metrics(session, args.base_url)
                m = raw_m.get("body") if isinstance(raw_m.get("body"), dict) else {}
                print(
                    f"[+{elapsed:5.1f}s] done={done}/{len(tasks)} ok={ok} err={err} "
                    f"gen={g_tok} ({g_tok / max(elapsed, 1e-6):.0f} tok/s) "
                    f"cache={100.0 * c_tok / p_tok if p_tok else 0:.1f}% | "
                    f"dec={m.get('active_decode')} pre={m.get('active_prefill')} wait={m.get('waiting')} "
                    f"gpu_blk={m.get('gpu_blocks_active')}/{m.get('gpu_blocks_cached')}/{m.get('gpu_blocks_total')} "
                    f"cpu_blk={m.get('cpu_blocks_cached')} cpu_tail={m.get('cpu_tails_cached')}",
                    flush=True,
                )

        prog_task = asyncio.create_task(progress_reporter())
        try:
            await asyncio.gather(*(worker(i, items) for i, items in sorted(by_agent.items())))
        finally:
            stop_progress.set()
            await prog_task
        wall_seconds = time.perf_counter() - wall_start
        print(f"TIMING end bench {int(time.time() * 1000)}", flush=True)
        after = await fetch_metrics(session, args.base_url)

    succeeded = sum(r["success"] for r in results)
    failed = len(results) - succeeded
    errors = Counter(f for r in results for f in r["failures"])
    prompt_total = sum(r["prompt_tokens"] for r in results)
    cached_total = sum(r["cached_tokens"] for r in results)
    uncached_total = max(0, prompt_total - cached_total)
    completion_total = sum(r["completion_tokens"] for r in results)
    turn2 = [r for r in results if r.get("turn_position", 0) >= 1]
    turn2_prompt = sum(r["prompt_tokens"] for r in turn2)
    turn2_cached = sum(r["cached_tokens"] for r in turn2)
    ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"] is not None]
    latencies = [r["total_ms"] for r in results]
    prompt_vals = [r["prompt_tokens"] for r in results]

    m_before = before.get("body") if isinstance(before.get("body"), dict) else {}
    m_after = after.get("body") if isinstance(after.get("body"), dict) else {}
    cpu_block_restores = int(m_after.get("cpu_block_restores", 0)) - int(m_before.get("cpu_block_restores", 0))
    cpu_tail_restores = int(m_after.get("cpu_tail_restores", 0)) - int(m_before.get("cpu_tail_restores", 0))
    disk_block_restores = int(m_after.get("disk_block_restores", 0)) - int(m_before.get("disk_block_restores", 0))
    disk_tail_restores = int(m_after.get("disk_tail_restores", 0)) - int(m_before.get("disk_tail_restores", 0))
    gpu_blocks_active_after = int(m_after.get("gpu_blocks_active", -1))
    mean_accept_len = float(m_after.get("mean_accept_len", 0.0) or 0.0)

    turns_per_min = (succeeded * 60.0 / wall_seconds) if wall_seconds > 0 else 0.0
    out_tok_s = (completion_total / wall_seconds) if wall_seconds > 0 else 0.0
    prompt_tok_s = (prompt_total / wall_seconds) if wall_seconds > 0 else 0.0
    uncached_prompt_tok_s = (uncached_total / wall_seconds) if wall_seconds > 0 else 0.0
    cache_hit_pct = (100.0 * cached_total / prompt_total) if prompt_total else 0.0
    turn2_cache_hit_pct = (100.0 * turn2_cached / turn2_prompt) if turn2_prompt else 0.0
    tool_calls = sum(r["tool_calls"] for r in results)
    valid_tool_calls = sum(r["valid_tool_calls"] for r in results)
    valid_tool_pct = (100.0 * valid_tool_calls / tool_calls) if tool_calls else 100.0

    summary = {
        **summary_stats,
        "succeeded": succeeded,
        "failed": failed,
        "error_breakdown": dict(errors),
        "wall_seconds": wall_seconds,
        "turns_per_min": turns_per_min,
        "completion_tokens": completion_total,
        "prompt_tokens": prompt_total,
        "cached_tokens": cached_total,
        "uncached_prompt_tokens": uncached_total,
        "aggregate_output_tokens_per_second": out_tok_s,
        "aggregate_prompt_tokens_per_second": prompt_tok_s,
        "aggregate_uncached_prompt_tokens_per_second": uncached_prompt_tok_s,
        "prefix_cache_hit_rate": cache_hit_pct / 100.0,
        "turn2_plus_prefix_cache_hit_rate": turn2_cache_hit_pct / 100.0,
        "ttft_ms": {
            "p50": percentile(ttfts, 0.5),
            "p90": percentile(ttfts, 0.9),
            "p99": percentile(ttfts, 0.99),
            "max": max(ttfts, default=None),
        },
        "latency_ms": {
            "p50": percentile(latencies, 0.5),
            "p90": percentile(latencies, 0.9),
            "p99": percentile(latencies, 0.99),
        },
        "prompt_tokens_distribution": {
            "min": min(prompt_vals, default=None),
            "p50": percentile(prompt_vals, 0.5),
            "p90": percentile(prompt_vals, 0.9),
            "max": max(prompt_vals, default=None),
        },
        "tool_calls": tool_calls,
        "valid_tool_calls": valid_tool_calls,
        "valid_tool_call_pct": valid_tool_pct,
        "reasoning_responses": sum(r["reasoning_chars"] > 0 for r in results),
        "mean_accept_len": mean_accept_len,
        "cpu_block_restores": cpu_block_restores,
        "cpu_tail_restores": cpu_tail_restores,
        "disk_block_restores": disk_block_restores,
        "disk_tail_restores": disk_tail_restores,
        "gpu_blocks_active_after": gpu_blocks_active_after,
        "metrics_before": m_before,
        "metrics_after": m_after,
    }

    print(f"Requests: {len(results)} | succeeded: {succeeded} | failed: {failed} | wall: {wall_seconds:.2f}s | turns/min: {turns_per_min:.2f}")
    if errors:
        print("Errors: " + ", ".join(f"{k}={v}" for k, v in sorted(errors.items())))
        for r in results:
            if not r["success"]:
                print(f"  fail {r['agent']} t={r['turn_index']}: {r['failures']} {r['error']}")
                break
    print(f"Tokens: output {completion_total} ({out_tok_s:.1f}/s), prompt {prompt_total} ({prompt_tok_s:.1f}/s, uncached {uncached_prompt_tok_s:.1f}/s), "
          f"cache hit {cache_hit_pct:.1f}%, turn 2+ {turn2_cache_hit_pct:.1f}%, accept={mean_accept_len:.2f}")
    print(f"TTFT p50/p90/p99/max: {summary['ttft_ms']['p50']:.1f} / {summary['ttft_ms']['p90']:.1f} / "
          f"{summary['ttft_ms']['p99']:.1f} / {summary['ttft_ms']['max']:.1f} ms")
    cold_ttfts = [r["ttft_ms"] for r in results if r["success"] and r.get("turn_position", 0) == 0 and r["ttft_ms"] is not None]
    warm_ttfts = [r["ttft_ms"] for r in results if r["success"] and r.get("turn_position", 0) > 0 and r["ttft_ms"] is not None]
    if cold_ttfts and warm_ttfts:
        print(f"  TTFT cold(T0) p50/p90/max: {percentile(cold_ttfts, 0.5):.1f} / {percentile(cold_ttfts, 0.9):.1f} / {max(cold_ttfts):.1f} ms | "
              f"warm(T1+) p50/p90/max: {percentile(warm_ttfts, 0.5):.1f} / {percentile(warm_ttfts, 0.9):.1f} / {max(warm_ttfts):.1f} ms")
    print(f"Prompt tokens min/p50/p90/max: {prompt_vals and min(prompt_vals)} / "
          f"{summary['prompt_tokens_distribution']['p50']:.0f} / "
          f"{summary['prompt_tokens_distribution']['p90']:.0f} / {prompt_vals and max(prompt_vals)}")
    print(f"Tool calls: {tool_calls} ({valid_tool_calls} valid, {valid_tool_pct:.1f}%); reasoning responses: {summary['reasoning_responses']}")
    if isinstance(m_after.get("replicas"), list):
        before_by_name = {r.get("name"): r for r in (m_before.get("replicas") or []) if isinstance(r, dict)}
        for rep in m_after["replicas"]:
            name = rep.get("name")
            rb = before_by_name.get(name, {})
            d = lambda k: float(rep.get(k, 0.0) or 0.0) - float(rb.get(k, 0.0) or 0.0)
            print(f"  replica {name}: prompt={rep.get('prompt_tokens_total')} cached={rep.get('cached_tokens_total')} "
                  f"gen={rep.get('gen_tokens_total')} accept={rep.get('mean_accept_len', 0):.2f} "
                  f"obs_pre={rep.get('obs_prefill_tok_s')} obs_dec={rep.get('obs_decode_tok_s')} "
                  f"pw={rep.get('prefill_weight')} dw={rep.get('decode_weight')} "
                  f"cpu_rest={rep.get('cpu_block_restores')}/{rep.get('cpu_tail_restores')} "
                  f"disk_rest={rep.get('disk_block_restores')}/{rep.get('disk_tail_restores')}")
            if "prefill_fwd_s" in rep:
                pf_s = d("prefill_fwd_s")
                pf_t = d("prefill_fwd_tokens")
                pf_rate = (pf_t / pf_s) if pf_s > 0 else 0.0
                print(f"    phase {name}: pre_fwd={pf_s:.2f}s ({pf_rate:.0f} tok/s, {int(d('prefill_fwd_calls'))}x) "
                      f"pre_ing={d('prefill_ingest_s'):.2f}s draft={d('draft_s'):.2f}s "
                      f"ver_fwd={d('verify_fwd_s'):.2f}s ver_post={d('verify_post_s'):.2f}s "
                      f"({int(d('verify_steps'))}st/{int(d('verify_rows'))}r) plain={d('plain_dec_s'):.2f}s "
                      f"tail[alloc={d('tail_alloc_s'):.2f} free={d('tail_free_s'):.2f} "
                      f"d2h={d('tail_d2h_s'):.2f}({int(d('tail_d2h_calls'))}) "
                      f"h2d={d('tail_h2d_s'):.2f}({int(d('tail_h2d_calls'))})] "
                      f"tune={d('cublas_tune_s'):.2f}s({int(d('cublas_tune_calls'))}) idle={d('idle_s'):.2f}s")

    if args.emit_metrics:
        print(f"METRIC turns_per_min={turns_per_min:.4f}")
        print(f"METRIC wall_s={wall_seconds:.3f}")
        print(f"METRIC output_tok_s={out_tok_s:.2f}")
        print(f"METRIC prompt_tok_s={prompt_tok_s:.2f}")
        print(f"METRIC uncached_prompt_tok_s={uncached_prompt_tok_s:.2f}")
        print(f"METRIC ttft_p50_ms={summary['ttft_ms']['p50'] or 0.0:.2f}")
        print(f"METRIC ttft_p90_ms={summary['ttft_ms']['p90'] or 0.0:.2f}")
        print(f"METRIC ttft_p99_ms={summary['ttft_ms']['p99'] or 0.0:.2f}")
        if cold_ttfts:
            print(f"METRIC ttft_cold_p50_ms={percentile(cold_ttfts, 0.5) or 0.0:.2f}")
            print(f"METRIC ttft_cold_p90_ms={percentile(cold_ttfts, 0.9) or 0.0:.2f}")
        if warm_ttfts:
            print(f"METRIC ttft_warm_p50_ms={percentile(warm_ttfts, 0.5) or 0.0:.2f}")
            print(f"METRIC ttft_warm_p90_ms={percentile(warm_ttfts, 0.9) or 0.0:.2f}")
        print(f"METRIC cache_hit_pct={cache_hit_pct:.2f}")
        print(f"METRIC turn2_cache_hit_pct={turn2_cache_hit_pct:.2f}")
        print(f"METRIC completion_tokens={completion_total}")
        print(f"METRIC mean_accept_len={mean_accept_len:.4f}")
        print(f"METRIC valid_tool_call_pct={valid_tool_pct:.2f}")
        print(f"METRIC cpu_block_restores={cpu_block_restores}")
        print(f"METRIC cpu_tail_restores={cpu_tail_restores}")
        print(f"METRIC disk_block_restores={disk_block_restores}")

    if args.check_gates:
        gate_errs: list[str] = []
        if failed != 0 or succeeded != len(tasks):
            gate_errs.append(f"failed={failed} succeeded={succeeded}/{len(tasks)}")
        if completion_total < args.min_completion_tokens:
            gate_errs.append(f"completion_tokens={completion_total} < {args.min_completion_tokens}")
        if turn2 and turn2_cache_hit_pct < 70.0:
            gate_errs.append(f"turn2_cache_hit_pct={turn2_cache_hit_pct:.1f}% < 70%")
        if tool_calls >= 10 and valid_tool_pct < 85.0:
            gate_errs.append(f"valid_tool_call_pct={valid_tool_pct:.1f}% < 85%")
        if gpu_blocks_active_after != 0:
            gate_errs.append(f"gpu_blocks_active_after={gpu_blocks_active_after} != 0 (KV leak)")
        if gate_errs:
            print("INTEGRITY GATE FAILED: " + "; ".join(gate_errs), file=sys.stderr)
            raise SystemExit(1)

    return {"summary": summary, "requests": results}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces-dir", type=Path, default=DEFAULT_TRACES)
    p.add_argument("--sort", choices=("longest", "name"), default="longest")
    p.add_argument("--agents", type=int, default=45)
    p.add_argument("--warmup-agents", type=int, default=3)
    p.add_argument("--turns-per-agent", type=int, default=3)
    p.add_argument("--start-turn", type=int, default=None)
    p.add_argument("--max-completion-tokens", type=int, default=256)
    p.add_argument("--think-pause-ms", type=float, default=100.0)
    p.add_argument("--stagger-ms", type=float, default=20.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--seed-base", type=int, default=10000)
    p.add_argument("--model", default="muse-glimmer-1.5-30b")
    p.add_argument("--base-url", default="http://127.0.0.1:8765/v1")
    p.add_argument("--mode", choices=("early", "mid", "peak", "mixed"), default="mixed")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--emit-metrics", action="store_true")
    p.add_argument("--check-gates", action="store_true")
    p.add_argument("--min-completion-tokens", type=int, default=15000)
    p.add_argument("--json-out", type=Path)
    p.add_argument("--api-key", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    result = asyncio.run(run(args))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    if not args.dry_run and result["summary"]["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
