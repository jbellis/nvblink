#!/usr/bin/env python3
"""Empirically verify Muse-Glimmer-1.5-30B-NVFP4-assistant (DFlash-2) math and
measure real greedy acceptance rate against ReferenceGlimmer on the 4 golden prompts.
Also emits bench/dflash2_golden.json for C++/CUDA DFlash-2 verification.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_reference import (
    E2M1_LUT,
    ReferenceGlimmer,
    ShardedSafetensors,
    apply_rope,
    dequant_nvfp4,
    rms_norm_centered,
    rms_norm_plain,
    rms_norm_weightless,
)


class ReferenceDFlash2:
    def __init__(self, draft_dir: str, device: torch.device):
        with open(os.path.join(draft_dir, "config.json")) as f:
            self.cfg = json.load(f)
        dcfg = self.cfg["dflash_config"]
        self.hidden_size = self.cfg["hidden_size"]
        self.inter_size = self.cfg["intermediate_size"]
        self.num_layers = self.cfg["num_hidden_layers"]
        self.num_q = self.cfg["num_attention_heads"]
        self.num_kv = self.cfg["num_key_value_heads"]
        self.head_dim = self.cfg["head_dim"]
        self.rms_eps = self.cfg["rms_norm_eps"]
        self.rope_theta = self.cfg["rope_parameters"]["rope_theta"]
        self.sliding_window = self.cfg["sliding_window"]
        self.block_size = dcfg["block_size"]          # 16
        self.mask_token_id = dcfg["mask_token_id"]    # 201818
        self.target_layer_ids = dcfg["target_layer_ids"]  # [1, 13, 25, 37, 49]
        self.conv_k = dcfg["conv_kernel_size"]        # 2
        self.conv_g = dcfg["conv_group_size"]         # 16
        self.selector_rank = dcfg["selector_rank"]    # 256
        self.selector_top_k = dcfg["selector_top_k"]  # 16

        self.dev = device
        lut = E2M1_LUT.to(device)
        self.inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim)
        )

        loader = ShardedSafetensors(draft_dir)
        self.fc = dequant_nvfp4(loader, "fc", device, lut)
        self.hidden_norm = loader.get("hidden_norm.weight", device)
        self.final_norm = loader.get("norm.weight", device)
        self.sel_hproj = loader.get("candidate_selector.hidden_projection.weight", device)  # [256, 6656]
        self.sel_pred = loader.get("candidate_selector.predecessor_codebook", device)       # [202048, 256]
        self.sel_succ = loader.get("candidate_selector.successor_codebook", device)         # [202048, 256]

        self.layers = []
        for i in range(self.num_layers):
            p = f"layers.{i}"
            self.layers.append({
                "in_norm": loader.get(f"{p}.input_layernorm.weight", device),
                "post_norm": loader.get(f"{p}.post_attention_layernorm.weight", device),
                "attn_base": loader.get(f"{p}.attention_conv.base_kernel", device),         # [2, 2, 6656]
                "attn_kp": loader.get(f"{p}.attention_conv.kernel_projection.weight", device),  # [1664, 6656]
                "mlp_base": loader.get(f"{p}.mlp_conv.base_kernel", device),
                "mlp_kp": loader.get(f"{p}.mlp_conv.kernel_projection.weight", device),
                "q_norm": loader.get(f"{p}.self_attn.q_norm.weight", device),
                "k_norm": loader.get(f"{p}.self_attn.k_norm.weight", device),
                "q": dequant_nvfp4(loader, f"{p}.self_attn.q_proj", device, lut),
                "k": dequant_nvfp4(loader, f"{p}.self_attn.k_proj", device, lut),
                "v": dequant_nvfp4(loader, f"{p}.self_attn.v_proj", device, lut),
                "o": dequant_nvfp4(loader, f"{p}.self_attn.o_proj", device, lut),
                "gate": dequant_nvfp4(loader, f"{p}.mlp.gate_proj", device, lut),
                "up": dequant_nvfp4(loader, f"{p}.mlp.up_proj", device, lut),
                "down": dequant_nvfp4(loader, f"{p}.mlp.down_proj", device, lut),
            })

    def project_ctx(self, feats_cat: torch.Tensor) -> torch.Tensor:
        # feats_cat: [T, 5*H] -> [T, H]
        return rms_norm_plain(F.linear(feats_cat.to(self.dev), self.fc), self.hidden_norm, self.rms_eps)

    def make_ctx_kv(self, ctx: torch.Tensor, pos: torch.Tensor):
        # ctx: [T, H], pos: [T] -> list of (k, v) per layer, each [1, 8, T, 128]
        T = ctx.shape[0]
        kvs = []
        for L in self.layers:
            k = F.linear(ctx, L["k"]).view(1, T, self.num_kv, self.head_dim).transpose(1, 2)
            v = F.linear(ctx, L["v"]).view(1, T, self.num_kv, self.head_dim).transpose(1, 2)
            k = rms_norm_plain(k, L["k_norm"], self.rms_eps)
            # Apply RoPE to K
            _, k = apply_rope(k, k, pos, self.inv_freq)
            kvs.append((k, v))
        return kvs

    def grouped_conv(self, x: torch.Tensor, base_side: torch.Tensor, delta_side: torch.Tensor) -> torch.Tensor:
        # x: [S, H], base_side: [2, H], delta_side: [S, 2, nG]
        S, H = x.shape
        nG = H // self.conv_g
        coeff = base_side.unsqueeze(0).float() + delta_side.float().repeat_interleave(self.conv_g, dim=-1)  # [S, 2, H]
        xf = x.float()
        out = coeff[:, 0, :] * xf
        if S > 1:
            out[1:] = out[1:] + coeff[1:, 1, :] * xf[:-1]
        return out.to(x.dtype)

    @torch.inference_mode()
    def draft_block(
        self,
        raw_embed: torch.Tensor,
        lm_head: torch.Tensor,
        anchor_id: int,
        start_pos: int,
        ctx_kv: list[tuple[torch.Tensor, torch.Tensor]],
        row_offset: int = 1,
        use_target_softcap: bool = True,
        out_mult: float = 0.19611613513818404,
        softcap: float = 20.0,
    ):
        S = self.block_size
        ids = torch.full((S,), self.mask_token_id, dtype=torch.long, device=self.dev)
        ids[0] = anchor_id
        # RAW un-normed target embedding!
        x = F.embedding(ids, raw_embed.to(self.dev))  # [16, H]
        pos = torch.arange(start_pos, start_pos + S, dtype=torch.long, device=self.dev)

        hidden = x
        residual = None
        for l_idx, L in enumerate(self.layers):
            if residual is None:
                residual = hidden
                hidden = rms_norm_plain(hidden, L["in_norm"], self.rms_eps)
            else:
                residual = hidden + residual
                hidden = rms_norm_plain(residual, L["in_norm"], self.rms_eps)

            # attention_conv.prepare
            delta_all = F.linear(hidden, L["attn_kp"]).view(S, 2, self.conv_k, self.hidden_size // self.conv_g)
            hidden = self.grouped_conv(hidden, L["attn_base"][0], delta_all[:, 0])
            attn_delta_out = delta_all[:, 1]

            # DFlashAttention: non-causal within block, attends to ctx_kv (< start_pos) + block K/V
            q = F.linear(hidden, L["q"]).view(1, S, self.num_q, self.head_dim).transpose(1, 2)
            k = F.linear(hidden, L["k"]).view(1, S, self.num_kv, self.head_dim).transpose(1, 2)
            v = F.linear(hidden, L["v"]).view(1, S, self.num_kv, self.head_dim).transpose(1, 2)
            q = rms_norm_plain(q, L["q_norm"], self.rms_eps)
            k = rms_norm_plain(k, L["k_norm"], self.rms_eps)
            q, k = apply_rope(q, k, pos, self.inv_freq)

            ck, cv = ctx_kv[l_idx]
            if ck is not None and ck.shape[2] > 0:
                if ck.shape[2] > self.sliding_window:
                    ck = ck[:, :, -self.sliding_window:, :]
                    cv = cv[:, :, -self.sliding_window:, :]
                k_all = torch.cat((ck, k), dim=2)
                v_all = torch.cat((cv, v), dim=2)
            else:
                k_all, v_all = k, v

            n_rep = self.num_q // self.num_kv  # 4
            k_rep = k_all[:, :, None, :, :].expand(1, self.num_kv, n_rep, k_all.shape[2], self.head_dim).reshape(1, self.num_q, k_all.shape[2], self.head_dim)
            v_rep = v_all[:, :, None, :, :].expand(1, self.num_kv, n_rep, v_all.shape[2], self.head_dim).reshape(1, self.num_q, v_all.shape[2], self.head_dim)
            scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            probs = F.softmax(scores, dim=-1).to(q.dtype)
            attn_out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().view(S, -1)
            attn_out = F.linear(attn_out, L["o"])

            # attention_conv.finish + post_attention_layernorm(x, residual)
            attn_out = self.grouped_conv(attn_out, L["attn_base"][1], attn_delta_out)
            residual = attn_out + residual
            hidden = rms_norm_plain(residual, L["post_norm"], self.rms_eps)

            # mlp_conv.prepare
            mlp_delta_all = F.linear(hidden, L["mlp_kp"]).view(S, 2, self.conv_k, self.hidden_size // self.conv_g)
            hidden = self.grouped_conv(hidden, L["mlp_base"][0], mlp_delta_all[:, 0])
            mlp_delta_out = mlp_delta_all[:, 1]

            # MLP + mlp_conv.finish
            mlp_out = F.linear(F.silu(F.linear(hidden, L["gate"])) * F.linear(hidden, L["up"]), L["down"])
            hidden = self.grouped_conv(mlp_out, L["mlp_base"][1], mlp_delta_out)

        hidden_out = rms_norm_plain(hidden + residual, self.final_norm, self.rms_eps)  # [16, H]

        # Select 15 rows for slots 0..14 (test row_offset=1 [rows 1..15] vs row_offset=0 [rows 0..14])
        L_slots = S - 1  # 15
        h_slots = hidden_out[row_offset : row_offset + L_slots]  # [15, H]
        logits = F.linear(h_slots, lm_head.to(self.dev)).float()  # [15, V]
        top_vals, cand_ids = torch.topk(logits, self.selector_top_k, dim=-1)  # [15, 16]
        if use_target_softcap:
            unary = softcap * torch.tanh(top_vals * (out_mult / softcap))
        else:
            unary = top_vals

        # Greedy argmax without selector (baseline diagnostic)
        raw_draft = cand_ids[:, 0].tolist()

        # CandidateSelector greedy walk
        hproj = F.linear(h_slots, self.sel_hproj).float()  # [15, 256]
        draft_sel = []
        pred_id = anchor_id
        for e in range(L_slots):
            a_vec = self.sel_pred[pred_id].float() * hproj[e]          # [256]
            b_mat = self.sel_succ[cand_ids[e]].float()                 # [16, 256]
            scores_e = unary[e] + torch.matmul(b_mat, a_vec)           # [16]
            best_c = int(torch.argmax(scores_e).item())
            tok = int(cand_ids[e, best_c].item())
            draft_sel.append(tok)
            pred_id = tok
        return draft_sel, raw_draft, hidden_out


def main():
    model_dir = "/nfs/morannon/ssd/models/Muse-Glimmer-1.5-30B-NVFP4"
    draft_dir = "/nfs/morannon/ssd/models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()

    target = ReferenceGlimmer(model_dir, ["cuda:0", "cuda:1"])
    draft = ReferenceDFlash2(draft_dir, torch.device("cuda:1"))

    with open("bench/reference_outputs.json") as f:
        ref_data = json.load(f)

    # Helper to run target forward returning logits [T, V] AND captured features [T, 5*H]
    @torch.inference_mode()
    def target_forward_with_capture(tokens: list[int], start_pos: int, kv_k, kv_v):
        T = len(tokens)
        d0 = target.devices[0]
        ids = torch.tensor(tokens, dtype=torch.long, device=d0)
        x = rms_norm_weightless(F.embedding(ids, target.embed), target.rms_eps).unsqueeze(0)
        pos_cpu = torch.arange(start_pos, start_pos + T, dtype=torch.long)
        captured = {}
        capture_set = set(draft.target_layer_ids)
        for i in range(target.num_layers):
            L = target.layers[i]
            dev = L["dev"]
            if x.device != dev:
                x = x.to(dev)
            pos = pos_cpu.to(dev)
            res = x
            h = rms_norm_centered(x, L["in_norm"], target.rms_eps)
            q = F.linear(h, L["q"]).view(1, T, target.num_q, target.head_dim).transpose(1, 2)
            k = F.linear(h, L["k"]).view(1, T, target.num_kv, target.head_dim).transpose(1, 2)
            v = F.linear(h, L["v"]).view(1, T, target.num_kv, target.head_dim).transpose(1, 2)
            q = rms_norm_weightless(q, target.rms_eps) * target.qk_scale
            k = rms_norm_weightless(k, target.rms_eps)
            if target.layer_rope_theta[i] != 0:
                q, k = apply_rope(q, k, pos, target.inv_freqs[dev])
            if kv_k[i] is None:
                kv_k[i], kv_v[i] = k, v
            else:
                kv_k[i] = torch.cat((kv_k[i], k), dim=2)
                kv_v[i] = torch.cat((kv_v[i], v), dim=2)
            k_all, v_all = kv_k[i], kv_v[i]
            kv_len = k_all.shape[2]
            is_sliding = target.layer_types[i] == "sliding_attention"
            q_pos = pos[:, None]
            k_pos = torch.arange(kv_len, device=dev)[None, :]
            valid = k_pos <= q_pos
            if is_sliding:
                valid = valid & ((q_pos - k_pos) < target.sliding_window)
            mask = torch.where(valid, 0.0, float("-inf")).to(torch.float32)[None, None, :, :]
            n_rep = target.num_q // target.num_kv
            k_rep = k_all[:, :, None, :, :].expand(1, target.num_kv, n_rep, kv_len, target.head_dim).reshape(1, target.num_q, kv_len, target.head_dim)
            v_rep = v_all[:, :, None, :, :].expand(1, target.num_kv, n_rep, kv_len, target.head_dim).reshape(1, target.num_q, kv_len, target.head_dim)
            scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) / math.sqrt(target.head_dim) + mask
            probs = F.softmax(scores, dim=-1).to(q.dtype)
            attn_out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().view(1, T, -1)
            gate = torch.sigmoid(F.linear(h, L["attn_gate"]).float()).to(h.dtype)
            x = res + rms_norm_centered(F.linear(attn_out * gate, L["o"]), L["post_attn_norm"], target.post_eps)
            res = x
            h = rms_norm_centered(x, L["pre_ff_norm"], target.rms_eps)
            mlp_out = F.linear(F.silu(F.linear(h, L["mlp_gate"])) * F.linear(h, L["mlp_up"]), L["mlp_down"])
            x = res + rms_norm_centered(mlp_out, L["post_ff_norm"], target.post_eps)
            if i in capture_set:
                captured[i] = x[0].to(draft.dev)  # [T, H]
        x_norm = rms_norm_plain(x, target.final_norm, target.rms_eps)
        logits = F.linear(x_norm[0], target.lm_head).float()
        logits = target.softcap * torch.tanh(logits * (target.out_mult / target.softcap))
        feats = torch.cat([captured[lid] for lid in draft.target_layer_ids], dim=-1)  # [T, 5*H]
        return logits, feats

    # Test combinations of (row_offset, use_target_softcap) on prompt 1 (code_fib)
    p = ref_data["prompts"][1]  # code_fib
    prompt_ids = p["prompt_ids"]
    ref_gen = p["generated_ids"]

    print(f"Testing DFlash-2 config variants on prompt={p['name']} (len={len(prompt_ids)})...", flush=True)
    for row_offset in (1, 0):
        for use_sc in (True, False):
            kv_k = [None] * target.num_layers
            kv_v = [None] * target.num_layers
            logits, feats = target_forward_with_capture(prompt_ids, 0, kv_k, kv_v)
            ctx = draft.project_ctx(feats)
            pos = torch.arange(0, len(prompt_ids), dtype=torch.long, device=draft.dev)
            ctx_kv = draft.make_ctx_kv(ctx, pos)

            gen = [int(torch.argmax(logits[-1]).item())]
            cur_pos = len(prompt_ids)  # position of anchor (= gen[-1])
            accepts_sel = []
            accepts_raw = []
            while len(gen) < 32:
                anchor = gen[-1]
                draft_sel, raw_draft, _ = draft.draft_block(
                    target.embed, target.lm_head, anchor, cur_pos, ctx_kv,
                    row_offset=row_offset, use_target_softcap=use_sc,
                    out_mult=target.out_mult, softcap=target.softcap,
                )
                # Verify [anchor, d_1..d_15]
                block = [anchor] + draft_sel
                v_logits, v_feats = target_forward_with_capture(block, cur_pos, kv_k, kv_v)
                preds = torch.argmax(v_logits, dim=-1).tolist()
                a = 0
                while a < len(draft_sel) and preds[a] == draft_sel[a]:
                    a += 1
                a_raw = 0
                while a_raw < len(raw_draft) and preds[a_raw] == raw_draft[a_raw]:
                    a_raw += 1
                accepts_sel.append(a + 1)
                accepts_raw.append(a_raw + 1)

                # Commit a+1 positions (cur_pos .. cur_pos + a)
                new_toks = draft_sel[:a] + [preds[a]]
                gen.extend(new_toks)
                # Truncate target KV to cur_pos + a + 1
                commit_len = cur_pos + a + 1
                for i in range(target.num_layers):
                    kv_k[i] = kv_k[i][:, :, :commit_len, :]
                    kv_v[i] = kv_v[i][:, :, :commit_len, :]
                # Append newly committed ctx_kv for cur_pos .. cur_pos + a
                new_ctx = draft.project_ctx(v_feats[: a + 1])
                new_pos = torch.arange(cur_pos, cur_pos + a + 1, dtype=torch.long, device=draft.dev)
                new_kvs = draft.make_ctx_kv(new_ctx, new_pos)
                for l_idx in range(draft.num_layers):
                    ctx_kv[l_idx] = (
                        torch.cat((ctx_kv[l_idx][0], new_kvs[l_idx][0]), dim=2),
                        torch.cat((ctx_kv[l_idx][1], new_kvs[l_idx][1]), dim=2),
                    )
                cur_pos = commit_len

            gen = gen[:32]
            exact = (gen == ref_gen)
            mean_acc = sum(accepts_sel) / len(accepts_sel)
            mean_raw = sum(accepts_raw) / len(accepts_raw)
            print(
                f"  row_offset={row_offset} use_softcap={str(use_sc):5s} | "
                f"exact_greedy={exact} | steps={len(accepts_sel)} | "
                f"mean_toks/step={mean_acc:.2f} (raw={mean_raw:.2f}) | per_step={accepts_sel}",
                flush=True,
            )


if __name__ == "__main__":
    main()
