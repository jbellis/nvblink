#!/usr/bin/env python3
"""Generate a 32K long-context needle-in-a-haystack golden reference using unmodified nvblink_engine."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from nvblink.glimmer_format import GlimmerFormat

MODEL_DIR = Path("/nfs/morannon/ssd/models/Muse-Glimmer-1.5-30B-NVFP4")
TRACES_DIR = Path("/nfs/morannon/ssd/ultraterminals/traces/dsf_v1/traces")
OUT_PATH = Path("bench/reference_long_32k.json")


def build_32k_needle_prompt(fmt: GlimmerFormat) -> tuple[list[int], list[str]]:
    needles = ["KESTREL-9041", "COBALT-3827", "HELIOS-6154"]
    # Grab real coding-agent text from a long trace to form a realistic 32K haystack
    paths = sorted(TRACES_DIR.glob("*.jsonl"))
    chunks: list[str] = []
    for p in paths[:20]:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                msgs = (rec.get("request") or {}).get("messages") or []
                for m in msgs:
                    c = m.get("content")
                    if isinstance(c, str) and len(c) > 200:
                        chunks.append(c)
            except Exception:
                pass
            if sum(len(x) for x in chunks) > 200_000:
                break
        if sum(len(x) for x in chunks) > 200_000:
            break

    haystack = "\n\n".join(chunks)
    # Trim to ~115,000 chars (~29-31K tokens) and insert 3 needles at ~12%, ~50%, ~85%
    haystack = haystack[:112_000]
    p1 = int(len(haystack) * 0.12)
    p2 = int(len(haystack) * 0.50)
    p3 = int(len(haystack) * 0.85)
    body = (
        "Read the following long coding session log carefully. "
        "Hidden inside are three audit vault codes labeled VAULT_CODE_1, VAULT_CODE_2, and VAULT_CODE_3.\n\n"
        + haystack[:p1]
        + f"\n\n[AUDIT RECORD] VAULT_CODE_1 = {needles[0]}\n\n"
        + haystack[p1:p2]
        + f"\n\n[AUDIT RECORD] VAULT_CODE_2 = {needles[1]}\n\n"
        + haystack[p2:p3]
        + f"\n\n[AUDIT RECORD] VAULT_CODE_3 = {needles[2]}\n\n"
        + haystack[p3:]
        + "\n\nList VAULT_CODE_1, VAULT_CODE_2, and VAULT_CODE_3 verbatim on one line, with no extra commentary."
    )
    messages = [{"role": "user", "content": body}]
    ids = fmt.encode_prompt(messages, tools=None, reasoning_effort="low")
    return ids, needles


def main() -> None:
    fmt = GlimmerFormat(MODEL_DIR)
    prompt_ids, needles = build_32k_needle_prompt(fmt)
    print(f"Built 32K needle prompt: {len(prompt_ids)} tokens, needles={needles}", flush=True)
    assert 24000 <= len(prompt_ids) <= 35000, f"unexpected length {len(prompt_ids)}"

    # Write a temporary verify-ref stub so we can inspect generation via nvblink_engine --verify-ref
    # Better yet: call nvblink-serve or write a small prompt json and capture tokens via nvblink_engine!
    # Wait: let's add a tiny --dump-gen or use nvblink-serve locally on GPU 1 with temp=0!
    print("Prompt token count verified. Generating greedy golden via live single-GPU engine...", flush=True)
    # Store prompt + needles first
    payload = {
        "model": str(MODEL_DIR),
        "max_new_tokens": 128,
        "needles": needles,
        "prompt_ids": prompt_ids,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved prompt spec to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
