#!/usr/bin/env python3
"""Ground-truth PyTorch reference for Muse-Glimmer-1.5-30B-NVFP4.

Implements the exact HuggingFace modeling_muse_glimmer.py math by dequantizing
ModelOpt NVFP4 weights to BF16 across two GPUs (or one GPU if >=64GB) and
recording golden step-0 logits, layer checkpoints, and greedy completions.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

E2M1_LUT = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


class ShardedSafetensors:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        with open(idx_path) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._handles = {}

    def _handle(self, filename: str):
        h = self._handles.get(filename)
        if h is None:
            h = safe_open(os.path.join(self.model_dir, filename), framework="pt", device="cpu")
            self._handles[filename] = h
        return h

    def get(self, name: str, device: torch.device) -> torch.Tensor:
        return self._handle(self.weight_map[name]).get_tensor(name).to(device)


def dequant_nvfp4(loader: ShardedSafetensors, prefix: str, device: torch.device, lut: torch.Tensor) -> torch.Tensor:
    packed = loader.get(f"{prefix}.weight", device)          # uint8 [N, K//2]
    scale = loader.get(f"{prefix}.weight_scale", device)     # fp8_e4m3fn [N, K//16]
    scale_2 = loader.get(f"{prefix}.weight_scale_2", device) # f32 [] or [1]
    s2 = float(scale_2.reshape(-1)[0].item())

    N, K_half = packed.shape
    K = K_half * 2
    lo = (packed & 0x0F).to(torch.long)
    hi = ((packed >> 4) & 0x0F).to(torch.long)
    # Interleave even/odd columns: [N, K//2, 2] -> [N, K]
    vals = torch.empty((N, K), dtype=torch.bfloat16, device=device)
    # Process in row chunks to keep peak scratch VRAM modest
    chunk = 8192
    for r0 in range(0, N, chunk):
        r1 = min(r0 + chunk, N)
        v_lo = lut[lo[r0:r1]]
        v_hi = lut[hi[r0:r1]]
        v = torch.stack((v_lo, v_hi), dim=-1).reshape(r1 - r0, K // 16, 16)
        sc = scale[r0:r1].float().unsqueeze(-1) * s2
        vals[r0:r1] = (v * sc).reshape(r1 - r0, K).to(torch.bfloat16)
    return vals


def rms_norm_weightless(x: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    ms = xf.pow(2).mean(dim=-1, keepdim=True) + eps
    return (xf * torch.pow(ms, -0.5)).to(dtype)


def rms_norm_plain(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    ms = xf.pow(2).mean(dim=-1, keepdim=True) + eps
    return (xf * torch.pow(ms, -0.5) * weight.float()).to(dtype)


def rms_norm_centered(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps) * (1.0 + weight.float())).to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, pos_ids: torch.Tensor, inv_freq: torch.Tensor):
    # q: [1, Hq, T, D], k: [1, Hkv, T, D], pos_ids: [T]
    freqs = pos_ids.float()[:, None] * inv_freq[None, :]  # [T, D/2]
    emb = torch.cat((freqs, freqs), dim=-1)               # [T, D]
    cos = emb.cos().to(q.dtype)[None, None, :, :]
    sin = emb.sin().to(q.dtype)[None, None, :, :]
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class ReferenceGlimmer:
    def __init__(self, model_dir: str, devices: list[str]):
        with open(os.path.join(model_dir, "config.json")) as f:
            self.cfg = json.load(f)["text_config"]
        self.num_layers = self.cfg["num_hidden_layers"]
        self.hidden_size = self.cfg["hidden_size"]
        self.num_q = self.cfg["num_attention_heads"]
        self.num_kv = self.cfg["num_key_value_heads"]
        self.head_dim = self.cfg["head_dim"]
        self.sliding_window = self.cfg["sliding_window"]
        self.layer_types = self.cfg["layer_types"]
        self.layer_rope_theta = self.cfg["layer_rope_theta"]
        self.qk_scale = self.cfg["qk_scale_factor"]
        self.rms_eps = self.cfg["rms_norm_eps"]
        self.post_eps = self.cfg["post_norm_eps"]
        self.out_mult = self.cfg["output_multiplier"]
        self.softcap = self.cfg["final_logit_softcapping"]
        self.rope_theta = self.cfg["rope_parameters"]["rope_theta"]

        self.devices = [torch.device(d) for d in devices]
        self.split_layer = self.num_layers // len(self.devices) if len(self.devices) > 1 else self.num_layers
        luts = {d: E2M1_LUT.to(d) for d in self.devices}
        self.inv_freqs = {
            d: (1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=d) / self.head_dim)))
            for d in self.devices
        }

        loader = ShardedSafetensors(model_dir)
        t0 = time.time()
        print("Loading & dequantizing Muse-Glimmer-1.5-30B-NVFP4 to BF16...", flush=True)
        d0 = self.devices[0]
        d_last = self.devices[-1]
        self.embed = dequant_nvfp4(loader, "model.language_model.embed_tokens", d0, luts[d0])
        self.final_norm = loader.get("model.language_model.norm.weight", d_last)
        self.lm_head = dequant_nvfp4(loader, "lm_head", d_last, luts[d_last])

        self.layers = []
        for i in range(self.num_layers):
            dev = self.devices[0] if i < self.split_layer else self.devices[-1]
            lut = luts[dev]
            p = f"model.language_model.layers.{i}"
            layer = {
                "dev": dev,
                "in_norm": loader.get(f"{p}.input_layernorm.weight", dev),
                "post_attn_norm": loader.get(f"{p}.post_attention_layernorm.weight", dev),
                "pre_ff_norm": loader.get(f"{p}.pre_feedforward_layernorm.weight", dev),
                "post_ff_norm": loader.get(f"{p}.post_feedforward_layernorm.weight", dev),
                "q": dequant_nvfp4(loader, f"{p}.self_attn.q_proj", dev, lut),
                "k": dequant_nvfp4(loader, f"{p}.self_attn.k_proj", dev, lut),
                "v": dequant_nvfp4(loader, f"{p}.self_attn.v_proj", dev, lut),
                "attn_gate": dequant_nvfp4(loader, f"{p}.self_attn.gate_proj", dev, lut),
                "o": dequant_nvfp4(loader, f"{p}.self_attn.o_proj", dev, lut),
                "mlp_gate": dequant_nvfp4(loader, f"{p}.mlp.gate_proj", dev, lut),
                "mlp_up": dequant_nvfp4(loader, f"{p}.mlp.up_proj", dev, lut),
                "mlp_down": dequant_nvfp4(loader, f"{p}.mlp.down_proj", dev, lut),
            }
            self.layers.append(layer)
            if (i + 1) % 13 == 0:
                print(f"  loaded {i+1}/{self.num_layers} layers ({time.time()-t0:.1f}s)", flush=True)
        print(f"Model loaded in {time.time()-t0:.1f}s", flush=True)

    @torch.inference_mode()
    def run_prompt(self, input_ids: list[int], max_new_tokens: int, record_layers: list[int] | None = None):
        kv_k = [None] * self.num_layers
        kv_v = [None] * self.num_layers
        layer_traces = {}

        def forward_step(tokens: list[int], start_pos: int, record: bool):
            T = len(tokens)
            dev0 = self.devices[0]
            ids = torch.tensor(tokens, dtype=torch.long, device=dev0)
            x = F.embedding(ids, self.embed)
            x = rms_norm_weightless(x, self.rms_eps).unsqueeze(0)  # [1, T, H]
            if record and record_layers and -1 in record_layers:
                last = x[0, -1].float()
                layer_traces["embed"] = {
                    "rms": float(last.pow(2).mean().sqrt().item()),
                    "first8": [round(float(v), 6) for v in last[:8].tolist()],
                }

            pos_cpu = torch.arange(start_pos, start_pos + T, dtype=torch.long)
            for i in range(self.num_layers):
                L = self.layers[i]
                dev = L["dev"]
                if x.device != dev:
                    x = x.to(dev)
                pos = pos_cpu.to(dev)
                res = x
                h = rms_norm_centered(x, L["in_norm"], self.rms_eps)

                q = F.linear(h, L["q"]).view(1, T, self.num_q, self.head_dim).transpose(1, 2)
                k = F.linear(h, L["k"]).view(1, T, self.num_kv, self.head_dim).transpose(1, 2)
                v = F.linear(h, L["v"]).view(1, T, self.num_kv, self.head_dim).transpose(1, 2)

                q = rms_norm_weightless(q, self.rms_eps) * self.qk_scale
                k = rms_norm_weightless(k, self.rms_eps)

                if self.layer_rope_theta[i] != 0:
                    q, k = apply_rope(q, k, pos, self.inv_freqs[dev])

                if kv_k[i] is None:
                    kv_k[i] = k
                    kv_v[i] = v
                else:
                    kv_k[i] = torch.cat((kv_k[i], k), dim=2)
                    kv_v[i] = torch.cat((kv_v[i], v), dim=2)

                k_all = kv_k[i]
                v_all = kv_v[i]
                kv_len = k_all.shape[2]
                is_sliding = self.layer_types[i] == "sliding_attention"

                # Exact SDPA with explicit causal + sliding window mask
                # For long prompts, slice k/v to active window if sliding and T==1
                if is_sliding and T == 1 and kv_len > self.sliding_window:
                    k_use = k_all[:, :, -self.sliding_window:, :]
                    v_use = v_all[:, :, -self.sliding_window:, :]
                    attn_mask = None
                else:
                    k_use = k_all
                    v_use = v_all
                    if T == 1:
                        attn_mask = None
                    else:
                        q_pos = pos[:, None]  # [T, 1]
                        k_pos = torch.arange(kv_len, device=dev)[None, :]  # [1, kv_len]
                        valid = k_pos <= q_pos
                        if is_sliding:
                            valid = valid & ((q_pos - k_pos) < self.sliding_window)
                        attn_mask = torch.where(valid, 0.0, float("-inf")).to(torch.float32)[None, None, :, :]

                # Repeat KV 16x for GQA 32/2
                n_rep = self.num_q // self.num_kv
                k_rep = k_use[:, :, None, :, :].expand(1, self.num_kv, n_rep, k_use.shape[2], self.head_dim).reshape(1, self.num_q, k_use.shape[2], self.head_dim)
                v_rep = v_use[:, :, None, :, :].expand(1, self.num_kv, n_rep, v_use.shape[2], self.head_dim).reshape(1, self.num_q, v_use.shape[2], self.head_dim)

                # Compute attention in chunks of query tokens if T is large to avoid huge [1,32,T,T] fp32 matrix
                scale = 1.0 / math.sqrt(self.head_dim)
                if T <= 512:
                    scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * scale
                    if attn_mask is not None:
                        scores = scores + attn_mask
                    probs = F.softmax(scores, dim=-1).to(q.dtype)
                    attn_out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().view(1, T, -1)
                else:
                    out_chunks = []
                    q_chunk = 256
                    for qs in range(0, T, q_chunk):
                        qe = min(qs + q_chunk, T)
                        sc = torch.matmul(q[:, :, qs:qe, :].float(), k_rep.float().transpose(-2, -1)) * scale
                        if attn_mask is not None:
                            sc = sc + attn_mask[:, :, qs:qe, :]
                        pr = F.softmax(sc, dim=-1).to(q.dtype)
                        oc = torch.matmul(pr, v_rep).transpose(1, 2).contiguous().view(1, qe - qs, -1)
                        out_chunks.append(oc)
                    attn_out = torch.cat(out_chunks, dim=1)

                gate = torch.sigmoid(F.linear(h, L["attn_gate"]).float()).to(h.dtype)
                attn_out = F.linear(attn_out * gate, L["o"])
                x = res + rms_norm_centered(attn_out, L["post_attn_norm"], self.post_eps)

                res = x
                h = rms_norm_centered(x, L["pre_ff_norm"], self.rms_eps)
                mlp_mid = F.silu(F.linear(h, L["mlp_gate"])) * F.linear(h, L["mlp_up"])
                mlp_out = F.linear(mlp_mid, L["mlp_down"])
                x = res + rms_norm_centered(mlp_out, L["post_ff_norm"], self.post_eps)

                if record and record_layers and i in record_layers:
                    last = x[0, -1].float()
                    layer_traces[f"layer_{i}"] = {
                        "rms": float(last.pow(2).mean().sqrt().item()),
                        "first8": [round(float(v), 6) for v in last[:8].tolist()],
                    }

            x_last = rms_norm_plain(x[:, -1:, :], self.final_norm, self.rms_eps)
            if record and record_layers and 999 in record_layers:
                last = x_last[0, 0].float()
                layer_traces["final_norm"] = {
                    "rms": float(last.pow(2).mean().sqrt().item()),
                    "first8": [round(float(v), 6) for v in last[:8].tolist()],
                }
            logits = F.linear(x_last, self.lm_head)[0, 0].float()
            logits = self.softcap * torch.tanh(logits * (self.out_mult / self.softcap))
            return logits

        t0 = time.time()
        logits0 = forward_step(input_ids, 0, record=True)
        top_vals, top_ids = torch.topk(logits0, 10)
        gen = [int(top_ids[0].item())]
        cur_pos = len(input_ids)
        for _ in range(max_new_tokens - 1):
            logits = forward_step([gen[-1]], cur_pos, record=False)
            cur_pos += 1
            gen.append(int(torch.argmax(logits).item()))
        elapsed = time.time() - t0
        return {
            "step0_top10_ids": [int(x) for x in top_ids.tolist()],
            "step0_top10_logits": [round(float(x), 5) for x in top_vals.tolist()],
            "generated_ids": gen,
            "layer_traces": layer_traces,
            "elapsed_s": round(elapsed, 2),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/nfs/morannon/ssd/models/Muse-Glimmer-1.5-30B-NVFP4")
    ap.add_argument("--out", default="bench/reference_outputs.json")
    ap.add_argument("--devices", default="cuda:0,cuda:1")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    args = ap.parse_args()

    tok = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    model = ReferenceGlimmer(args.model_dir, devices)

    # Build 4 diverse test prompts, including a >2048 token prompt to verify SWA-2048 vs Global NoPE
    needle = "The secret project codename is SOLARIS-7492. Remember this exact code.\n"
    filler = "In systems engineering, careful verification of boundary conditions prevents silent numerical drift across long contexts.\n"
    long_prompt_text = needle + (filler * 130) + "Question: What is the exact secret project codename mentioned at the very beginning? Answer: The secret project codename is"

    raw_prompts = [
        ("short_fact", "The capital of France is"),
        ("code_fib", "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
        ("math_step", "Solve step by step: What is 17 * 23 + 19? Let's compute:"),
        ("long_swa_boundary", long_prompt_text),
    ]

    results = {
        "model_dir": args.model_dir,
        "dtype": "nvfp4_dequant_bf16_ref",
        "max_new_tokens": args.max_new_tokens,
        "prompts": [],
    }
    for idx, (name, text) in enumerate(raw_prompts):
        ids = tok.encode(text, add_special_tokens=True).ids
        rec = [-1, 0, 1, 2, 3, 51, 999] if idx == 0 else None
        out = model.run_prompt(ids, args.max_new_tokens, record_layers=rec)
        decoded = tok.decode(out["generated_ids"], skip_special_tokens=False)
        print(f"\n[{name}] prompt_len={len(ids)} ({out['elapsed_s']}s)")
        print(f"  step0 top5: {list(zip(out['step0_top10_ids'][:5], out['step0_top10_logits'][:5]))}")
        print(f"  decoded: {decoded!r}", flush=True)
        results["prompts"].append({
            "name": name,
            "prompt_text": text[:200] + ("..." if len(text) > 200 else ""),
            "prompt_ids": ids,
            "decoded": decoded,
            **out,
        })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
