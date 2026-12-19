#!/usr/bin/env python3
"""Verify 32K long-context needle-in-a-haystack retrieval on nvblink_engine over Unix socket."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from nvblink.glimmer_format import GlimmerFormat, GlimmerStreamParser
from nvblink.serve import EngineSubprocessManager

MODEL_DIR = Path("/nfs/morannon/ssd/models/Muse-Glimmer-1.5-30B-NVFP4")
DRAFT_DIR = Path("/nfs/morannon/ssd/models/Muse-Glimmer-1.5-30B-NVFP4-assistant")
REF_PATH = Path("bench/reference_long_32k.json")


async def run_check(devices: str, engine_bin: str, update_ref: bool) -> int:
    spec = json.loads(REF_PATH.read_text())
    prompt_ids: list[int] = spec["prompt_ids"]
    needles: list[str] = spec["needles"]
    max_new: int = int(spec.get("max_new_tokens", 128))
    fmt = GlimmerFormat(MODEL_DIR)

    mgr = EngineSubprocessManager(
        model_dir=str(MODEL_DIR),
        executable=engine_bin,
        devices=devices,
        tp=len(devices.split(",")),
        speculative="dflash2",
        draft_model_dir=str(DRAFT_DIR),
        gamma=15,
        max_batch=1,
        max_context=36864,
        prefill_chunk=2048,
        cpu_kv_gb=0.0,
        cpu_tail_slots=0,
        name=f"needle-{devices}",
    )
    t0 = time.perf_counter()
    client = await mgr.start()
    try:
        t_req = time.perf_counter()
        req_id, q = await client.submit(
            tokens=prompt_ids,
            max_tokens=max_new,
            temperature=0.0,
            top_p=1.0,
            top_k=1,
            seed=42,
            stop_token_ids=[200001, 200008],
        )
        gen_ids: list[int] = []
        prefill_tps = 0.0
        decode_tps = 0.0
        while True:
            msg = await asyncio.wait_for(q.get(), timeout=120.0)
            if msg["type"] == "tokens":
                gen_ids.extend(msg["tokens"])
            elif msg["type"] == "prefill_done":
                prefill_tps = float(msg.get("prefill_tok_s") or 0.0)
            elif msg["type"] == "done":
                decode_tps = float(msg.get("decode_tok_s") or 0.0)
                break
            elif msg["type"] == "error":
                raise RuntimeError(f"engine error: {msg.get('message')}")
        elapsed = time.perf_counter() - t_req
    finally:
        await mgr.close()

    parser = GlimmerStreamParser(fmt.tokenizer)
    events = parser.feed(gen_ids) + parser.finish("stop")
    text = "".join(e.get("content", "") + e.get("reasoning_content", "") for e in events)
    raw_text = fmt.tokenizer.decode(gen_ids, skip_special_tokens=False)
    missing = [n for n in needles if n not in text and n not in raw_text]

    ref_ids = spec.get("golden_ids")
    prefix_match = 0
    if ref_ids:
        for a, b in zip(gen_ids, ref_ids):
            if a == b:
                prefix_match += 1
            else:
                break

    print(
        f"[needle_32k dev={devices}] len={len(prompt_ids)} gen={len(gen_ids)} "
        f"prefill={prefill_tps:.0f} tok/s decode={decode_tps:.1f} tok/s wall={elapsed:.2f}s "
        f"needles={len(needles) - len(missing)}/{len(needles)}"
        + (f" prefix={prefix_match}/{min(len(gen_ids), len(ref_ids))}" if ref_ids else ""),
        flush=True,
    )
    if missing:
        print(f"MISSING NEEDLES: {missing}", file=sys.stderr)
        print(f"OUTPUT: {text[:600]}", file=sys.stderr)
        return 1
    if update_ref:
        spec["golden_ids"] = gen_ids
        spec["golden_text"] = text
        REF_PATH.write_text(json.dumps(spec, indent=2) + "\n")
        print(f"Updated golden_ids ({len(gen_ids)} tokens) in {REF_PATH}", flush=True)
    return 0


def main() -> None:
    devices = sys.argv[1] if len(sys.argv) > 1 else "1"
    update = "--update" in sys.argv
    engine_bin = os.environ.get("NVBLINK_ENGINE_BIN", "engine/build/nvblink_engine")
    raise SystemExit(asyncio.run(run_check(devices, engine_bin, update)))


if __name__ == "__main__":
    main()
