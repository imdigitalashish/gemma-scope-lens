from __future__ import annotations

import os
import threading
from functools import partial
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file as load_torch_file
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("GEMMA_MODEL_ID", "google/gemma-3-270m-it")
SAE_REPO_ID = os.environ.get("GEMMA_SAE_REPO_ID", "google/gemma-scope-2-270m-it")
DEFAULT_WIDTH = os.environ.get("GEMMA_SAE_WIDTH", "16k")
DEFAULT_L0 = os.environ.get("GEMMA_SAE_L0", "small")


class JumpReLUSAE(nn.Module):
    def __init__(self, d_in: int, d_sae: int, affine_skip_connection: bool = False):
        super().__init__()
        self.w_enc = nn.Parameter(torch.zeros(d_in, d_sae))
        self.w_dec = nn.Parameter(torch.zeros(d_sae, d_in))
        self.threshold = nn.Parameter(torch.zeros(d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        if affine_skip_connection:
            self.affine_skip_connection = nn.Parameter(torch.zeros(d_in, d_in))
        else:
            self.affine_skip_connection = None

    def encode(self, input_acts: torch.Tensor) -> torch.Tensor:
        pre_acts = input_acts @ self.w_enc + self.b_enc
        mask = pre_acts > self.threshold
        return mask * torch.relu(pre_acts)

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        return acts @ self.w_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acts = self.encode(x)
        recon = self.decode(acts)
        if self.affine_skip_connection is not None:
            return recon + x @ self.affine_skip_connection
        return recon


def _clean_token(tok: str) -> str:
    return tok.replace("▁", " ").replace("Ġ", " ")


class GemmaScopeEngine:
    def __init__(self) -> None:
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            self.dtype = torch.bfloat16
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.dtype = torch.bfloat16
        else:
            self.device = torch.device("cpu")
            self.dtype = torch.float32

        self.model_id = MODEL_ID
        self.sae_repo_id = SAE_REPO_ID
        self.width = DEFAULT_WIDTH
        self.l0 = DEFAULT_L0

        self._lock = threading.Lock()
        self._sae_cache: dict[tuple[str, int], JumpReLUSAE] = {}
        self._examples_path_cache: dict[tuple[str, int], str] = {}

        print(f"[GemmaScopeEngine] Loading {self.model_id} on {self.device} ({self.dtype})...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype=self.dtype,
        ).to(self.device)
        self.model.eval()
        torch.set_grad_enabled(False)

        self.num_layers = int(self.model.config.num_hidden_layers)
        self.hidden_size = int(self.model.config.hidden_size)
        # Cache unembedding matrix in float32 on device for fast logit-boost projection
        self.lm_head_weight = self.model.lm_head.weight.detach().to(self.device, dtype=self.dtype)
        print(
            f"[GemmaScopeEngine] Ready: {self.num_layers} layers, d_model={self.hidden_size}, device={self.device}"
        )

    def _sae_filename(self, lens: str, layer: int) -> tuple[str, bool]:
        if lens == "resid_post":
            return f"resid_post_all/layer_{layer}_width_{self.width}_l0_{self.l0}/params.safetensors", False
        if lens == "transcoder":
            return f"transcoder_all/layer_{layer}_width_{self.width}_l0_{self.l0}_affine/params.safetensors", True
        if lens == "mlp_out":
            return f"mlp_out_all/layer_{layer}_width_{self.width}_l0_{self.l0}/params.safetensors", False
        if lens == "attn_out":
            return f"attn_out_all/layer_{layer}_width_{self.width}_l0_{self.l0}/params.safetensors", False
        raise ValueError(f"Unsupported SAE lens: {lens}")

    def _examples_filename(self, lens: str, layer: int) -> str:
        if lens == "resid_post":
            return f"resid_post_all/layer_{layer}_width_{self.width}_l0_{self.l0}/examples.safetensors"
        if lens == "transcoder":
            return f"transcoder_all/layer_{layer}_width_{self.width}_l0_{self.l0}_affine/examples.safetensors"
        raise ValueError(f"No examples.safetensors for lens: {lens}")

    def get_sae(self, lens: str, layer: int) -> JumpReLUSAE:
        key = (lens, layer)
        if key in self._sae_cache:
            return self._sae_cache[key]
        filename, affine = self._sae_filename(lens, layer)
        path = hf_hub_download(repo_id=self.sae_repo_id, filename=filename)
        params = load_torch_file(path)
        d_in, d_sae = params["w_enc"].shape
        sae = JumpReLUSAE(d_in, d_sae, affine_skip_connection=affine)
        sae.load_state_dict(params)
        sae = sae.to(self.device, dtype=self.dtype)
        sae.eval()
        self._sae_cache[key] = sae
        return sae

    def format_messages(
        self,
        messages: list[dict[str, str]],
        prefill: str = "",
        raw_mode: bool = False,
    ) -> torch.Tensor:
        if raw_mode:
            text = messages[-1]["content"] if messages else ""
            if prefill:
                text = text + prefill
            ids = self.tokenizer.encode(text, return_tensors="pt", add_special_tokens=True)
            return ids.to(self.device)

        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if prefill:
            formatted = formatted + prefill
        ids = self.tokenizer.encode(formatted, return_tensors="pt", add_special_tokens=False)
        return ids.to(self.device)

    def _top_promoted_tokens(
        self, sae: JumpReLUSAE, feature_ids: list[int], top_k: int = 3
    ) -> dict[int, list[str]]:
        if not feature_ids:
            return {}
        unique_ids = sorted(set(feature_ids))
        idx_tensor = torch.tensor(unique_ids, device=self.device, dtype=torch.long)
        w_dec_sub = sae.w_dec.index_select(0, idx_tensor)  # [N, d_model]
        w_dec_norm = self.model.model.norm(w_dec_sub)
        logits = w_dec_norm @ self.lm_head_weight.T  # [N, vocab]
        top_vals, top_idx = torch.topk(logits, k=top_k, dim=-1)
        top_idx_cpu = top_idx.tolist()
        out: dict[int, list[str]] = {}
        for fid, tok_ids in zip(unique_ids, top_idx_cpu):
            toks = self.tokenizer.convert_ids_to_tokens(tok_ids)
            out[fid] = [_clean_token(t) for t in toks]
        return out

    def _gather_all_activations(
        self, input_ids: torch.Tensor, lenses: list[str], layers: list[int]
    ) -> dict[str, dict[int, torch.Tensor]]:
        cache: dict[str, dict[int, torch.Tensor]] = {
            "resid_post": {},
            "transcoder_in": {},
            "transcoder_target": {},
        }
        need_resid = ("resid_post" in lenses) or ("logit" in lenses)
        need_tc = "transcoder" in lenses
        handles = []

        def _make_hook(bucket: str, layer_idx: int):
            def _hook(_mod, _inputs, outputs):
                t = outputs[0] if isinstance(outputs, tuple) else outputs
                if t.dim() == 3:
                    t = t[0]
                cache[bucket][layer_idx] = t.detach()
                return outputs

            return _hook

        for l in layers:
            layer_mod = self.model.model.layers[l]
            if need_resid:
                handles.append(layer_mod.register_forward_hook(_make_hook("resid_post", l)))
            if need_tc:
                handles.append(
                    layer_mod.pre_feedforward_layernorm.register_forward_hook(
                        _make_hook("transcoder_in", l)
                    )
                )
                handles.append(
                    layer_mod.post_feedforward_layernorm.register_forward_hook(
                        _make_hook("transcoder_target", l)
                    )
                )

        try:
            with torch.no_grad():
                self.model(input_ids=input_ids)
        finally:
            for h in handles:
                h.remove()

        return cache

    def analyze_chat(
        self,
        messages: list[dict[str, str]],
        lenses: list[str],
        layer_start: int = 4,
        layer_end: int | None = None,
        max_new_tokens: int = 48,
        top_k: int = 8,
        prefill: str = "",
        raw_mode: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if layer_end is None:
                layer_end = self.num_layers - 1
            layer_start = max(0, min(layer_start, self.num_layers - 1))
            layer_end = max(layer_start, min(layer_end, self.num_layers - 1))
            layers = list(range(layer_start, layer_end + 1))

            prompt_ids = self.format_messages(messages, prefill=prefill, raw_mode=raw_mode)
            prompt_len = int(prompt_ids.shape[1])

            if max_new_tokens > 0:
                with torch.no_grad():
                    gen_out = self.model.generate(
                        input_ids=prompt_ids,
                        attention_mask=torch.ones_like(prompt_ids),
                        pad_token_id=self.tokenizer.eos_token_id,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
                full_ids = gen_out
            else:
                full_ids = prompt_ids

            token_ids = full_ids[0].tolist()
            str_tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
            tokens_payload = [
                {
                    "index": i,
                    "id": tid,
                    "text": _clean_token(tok),
                    "raw": tok,
                    "role": "prompt" if i < prompt_len else "generated",
                }
                for i, (tid, tok) in enumerate(zip(token_ids, str_tokens))
            ]

            gen_text = self.tokenizer.decode(
                token_ids[prompt_len:], skip_special_tokens=True
            ).strip()

            cache = self._gather_all_activations(full_ids, lenses=lenses, layers=layers)

            lens_results: dict[str, Any] = {}
            seq_len = len(token_ids)

            for lens in lenses:
                if lens in ("resid_post", "transcoder"):
                    per_layer: dict[str, Any] = {}
                    layer_metrics: dict[str, dict[str, float]] = {}
                    for l in layers:
                        sae = self.get_sae(lens, l)
                        acts_in = (
                            cache["resid_post"][l]
                            if lens == "resid_post"
                            else cache["transcoder_in"][l]
                        )
                        target_acts = (
                            acts_in
                            if lens == "resid_post"
                            else cache["transcoder_target"][l]
                        )
                        latent_acts = sae.encode(acts_in)  # [seq, d_sae]
                        # Compute L0 & FVU (skip BOS position 0)
                        if seq_len > 1:
                            recon = sae.decode(latent_acts[1:])
                            if sae.affine_skip_connection is not None:
                                recon = recon + acts_in[1:] @ sae.affine_skip_connection
                            tgt = target_acts[1:].float()
                            err = (recon.float() - tgt).pow(2).sum(dim=-1).mean()
                            var = (tgt - tgt.mean(dim=0, keepdim=True)).pow(2).sum(dim=-1).mean()
                            fvu = float((err / (var + 1e-8)).item())
                            l0_val = float((latent_acts[1:] > 0).float().sum(dim=-1).mean().item())
                        else:
                            fvu = 0.0
                            l0_val = float((latent_acts > 0).float().sum(dim=-1).mean().item())
                        layer_metrics[str(l)] = {
                            "l0": round(l0_val, 1),
                            "fvu": round(fvu, 4),
                        }

                        vals, idxs = torch.topk(latent_acts, k=top_k, dim=-1)
                        vals_cpu = vals.float().tolist()
                        idxs_cpu = idxs.tolist()

                        active_fids = [
                            fid
                            for pos_vals, pos_idxs in zip(vals_cpu, idxs_cpu)
                            for v, fid in zip(pos_vals, pos_idxs)
                            if v > 0
                        ]
                        promoted = self._top_promoted_tokens(sae, active_fids, top_k=3)

                        pos_entries: list[list[dict[str, Any]]] = []
                        for pos_vals, pos_idxs in zip(vals_cpu, idxs_cpu):
                            items = []
                            for v, fid in zip(pos_vals, pos_idxs):
                                if v <= 0:
                                    continue
                                top_toks = promoted.get(fid, [])
                                items.append(
                                    {
                                        "id": fid,
                                        "layer": l,
                                        "score": round(v, 3),
                                        "top_tokens": top_toks,
                                        "label": f"L{l} #{fid}",
                                    }
                                )
                            pos_entries.append(items)
                        per_layer[str(l)] = pos_entries

                    lens_results[lens] = {
                        "kind": "sae",
                        "per_layer": per_layer,
                        "metrics": layer_metrics,
                    }

                elif lens == "logit":
                    per_layer = {}
                    norm = self.model.model.norm
                    for l in layers:
                        h = cache["resid_post"][l]
                        h_norm = norm(h)
                        logits = h_norm @ self.lm_head_weight.T
                        probs = torch.softmax(logits.float(), dim=-1)
                        vals, idxs = torch.topk(probs, k=top_k, dim=-1)
                        vals_cpu = vals.tolist()
                        idxs_cpu = idxs.tolist()
                        pos_entries = []
                        for pos_vals, pos_idxs in zip(vals_cpu, idxs_cpu):
                            toks = self.tokenizer.convert_ids_to_tokens(pos_idxs)
                            pos_entries.append(
                                [
                                    {
                                        "id": tid,
                                        "layer": l,
                                        "score": round(v, 4),
                                        "top_tokens": [_clean_token(t)],
                                        "label": _clean_token(t),
                                    }
                                    for v, tid, t in zip(pos_vals, pos_idxs, toks)
                                ]
                            )
                        per_layer[str(l)] = pos_entries
                    lens_results["logit"] = {
                        "kind": "logit",
                        "per_layer": per_layer,
                        "metrics": {},
                    }

            return {
                "model_id": self.model_id,
                "sae_repo_id": self.sae_repo_id,
                "num_layers": self.num_layers,
                "prompt_len": prompt_len,
                "generated_text": gen_text,
                "tokens": tokens_payload,
                "lenses": lens_results,
            }

    def inspect_feature(
        self, lens: str, layer: int, feature_idx: int, max_examples: int = 8
    ) -> dict[str, Any]:
        with self._lock:
            sae = self.get_sae(lens, layer)
            promoted = self._top_promoted_tokens(sae, [feature_idx], top_k=10).get(feature_idx, [])

            key = (lens, layer)
            if key not in self._examples_path_cache:
                filename = self._examples_filename(lens, layer)
                self._examples_path_cache[key] = hf_hub_download(
                    repo_id=self.sae_repo_id, filename=filename
                )
            ex_path = self._examples_path_cache[key]

            with safe_open(ex_path, framework="numpy") as f:
                freq = float(f.get_slice("feature_frequencies")[feature_idx])
                top_tok_ids = f.get_slice("top_tokens")[feature_idx].tolist()
                top_logits = f.get_slice("top_logits")[feature_idx].tolist()
                bot_tok_ids = f.get_slice("bottom_tokens")[feature_idx].tolist()
                bot_logits = f.get_slice("bottom_logits")[feature_idx].tolist()

                seq_ids = f.get_slice("seq_ids")[feature_idx]
                positions = f.get_slice("positions")[feature_idx]
                acts = f.get_slice("activations")[feature_idx]
                logit_effs = f.get_slice("logit_effects")[feature_idx]
                tokens_slice = f.get_slice("tokens")

                # Group top activating snippets by unique sequence ID
                seen_seqs: set[int] = set()
                examples = []
                # Pick highest-activation occurrences
                order = np.argsort(-acts)
                max_act = float(acts[order[0]]) if len(order) > 0 and acts[order[0]] > 0 else 1.0

                for idx in order:
                    act_val = float(acts[idx])
                    if act_val <= 0:
                        break
                    sid = int(seq_ids[idx])
                    if sid in seen_seqs:
                        continue
                    seen_seqs.add(sid)
                    pos = int(positions[idx])
                    seq_tokens = tokens_slice[sid]
                    win_start = max(0, pos - 16)
                    win_end = min(len(seq_tokens), pos + 16)
                    window_ids = seq_tokens[win_start:win_end].tolist()
                    window_strs = [
                        _clean_token(t)
                        for t in self.tokenizer.convert_ids_to_tokens(window_ids)
                    ]

                    # Gather all firing positions within this same sequence
                    same_seq_mask = seq_ids == sid
                    pos_to_act: dict[int, float] = {}
                    pos_to_logit: dict[int, float] = {}
                    for p, a, le in zip(
                        positions[same_seq_mask],
                        acts[same_seq_mask],
                        logit_effs[same_seq_mask],
                    ):
                        pos_to_act[int(p)] = float(a)
                        pos_to_logit[int(p)] = float(le)

                    spans = []
                    for offset, tok_str in enumerate(window_strs):
                        abs_pos = win_start + offset
                        a = pos_to_act.get(abs_pos, 0.0)
                        le = pos_to_logit.get(abs_pos, 0.0)
                        spans.append(
                            {
                                "text": tok_str,
                                "act": round(a / (max_act + 1e-8), 3),
                                "raw_act": round(a, 3),
                                "logit": round(le, 3),
                            }
                        )
                    examples.append(
                        {
                            "seq_id": sid,
                            "peak_act": round(act_val, 3),
                            "spans": spans,
                        }
                    )
                    if len(examples) >= max_examples:
                        break

            top_tokens = [
                {
                    "token": _clean_token(t),
                    "logit": round(float(l), 3),
                }
                for t, l in zip(self.tokenizer.convert_ids_to_tokens(top_tok_ids), top_logits)
            ]
            bottom_tokens = [
                {
                    "token": _clean_token(t),
                    "logit": round(float(l), 3),
                }
                for t, l in zip(self.tokenizer.convert_ids_to_tokens(bot_tok_ids), bot_logits)
            ]

            return {
                "lens": lens,
                "layer": layer,
                "feature_idx": feature_idx,
                "frequency": freq,
                "direct_unembed_tokens": promoted,
                "top_tokens": top_tokens,
                "bottom_tokens": bottom_tokens,
                "examples": examples,
            }

    def run_intervention(
        self,
        messages: list[dict[str, str]],
        mode: str,
        lens: str,
        layer: int,
        feature_idx: int,
        strength: float = 0.5,
        swap_feature_idx: int | None = None,
        max_new_tokens: int = 64,
        prefill: str = "",
        raw_mode: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            prompt_ids = self.format_messages(messages, prefill=prefill, raw_mode=raw_mode)
            prompt_len = int(prompt_ids.shape[1])

            # 1. Default generation
            with torch.no_grad():
                default_out = self.model.generate(
                    input_ids=prompt_ids,
                    attention_mask=torch.ones_like(prompt_ids),
                    pad_token_id=self.tokenizer.eos_token_id,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            default_text = self.tokenizer.decode(
                default_out[0][prompt_len:], skip_special_tokens=True
            ).strip()

            # 2. Modified generation with Gemma Scope 2 hook (from Tutorial cell 47)
            sae = self.get_sae(lens, layer)
            w_dec_src = sae.w_dec[feature_idx].detach()
            w_dec_tgt = (
                sae.w_dec[swap_feature_idx].detach()
                if (mode == "swap" and swap_feature_idx is not None)
                else None
            )

            def _resid_hook(_mod, _inputs, outputs):
                is_tuple = isinstance(outputs, tuple)
                hidden = outputs[0] if is_tuple else outputs
                hidden = hidden.clone()

                if mode == "steer":
                    if hidden.shape[1] == 1:
                        avg_norm = torch.norm(hidden, dim=-1, keepdim=True)
                        hidden = hidden + strength * avg_norm * w_dec_src
                    else:
                        avg_norm = torch.norm(hidden[:, 1:], dim=-1, keepdim=True)
                        hidden[:, 1:] = hidden[:, 1:] + strength * avg_norm * w_dec_src
                elif mode == "ablate":
                    # Project out active feature via SAE encode + subtract act * w_dec
                    latents = sae.encode(hidden)
                    act = latents[..., feature_idx : feature_idx + 1]
                    hidden = hidden - act * w_dec_src
                elif mode == "swap" and w_dec_tgt is not None:
                    latents = sae.encode(hidden)
                    act = latents[..., feature_idx : feature_idx + 1]
                    hidden = hidden - act * w_dec_src
                    if hidden.shape[1] == 1:
                        avg_norm = torch.norm(hidden, dim=-1, keepdim=True)
                        hidden = hidden + strength * avg_norm * w_dec_tgt
                    else:
                        avg_norm = torch.norm(hidden[:, 1:], dim=-1, keepdim=True)
                        hidden[:, 1:] = hidden[:, 1:] + strength * avg_norm * w_dec_tgt

                if is_tuple:
                    return (hidden,) + outputs[1:]
                return hidden

            target_mod = (
                self.model.model.layers[layer]
                if lens == "resid_post"
                else self.model.model.layers[layer].post_feedforward_layernorm
            )
            handle = target_mod.register_forward_hook(_resid_hook)
            try:
                with torch.no_grad():
                    mod_out = self.model.generate(
                        input_ids=prompt_ids,
                        attention_mask=torch.ones_like(prompt_ids),
                        pad_token_id=self.tokenizer.eos_token_id,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
            finally:
                handle.remove()

            modified_text = self.tokenizer.decode(
                mod_out[0][prompt_len:], skip_special_tokens=True
            ).strip()

            src_tokens = self._top_promoted_tokens(sae, [feature_idx], top_k=3).get(feature_idx, [])
            tgt_tokens = (
                self._top_promoted_tokens(sae, [swap_feature_idx], top_k=3).get(swap_feature_idx, [])
                if swap_feature_idx is not None
                else []
            )

            return {
                "mode": mode,
                "lens": lens,
                "layer": layer,
                "feature_idx": feature_idx,
                "feature_tokens": src_tokens,
                "swap_feature_idx": swap_feature_idx,
                "swap_feature_tokens": tgt_tokens,
                "strength": strength,
                "default_text": default_text,
                "modified_text": modified_text,
            }

    def search_features_by_token(
        self, lens: str, layer: int, query: str, top_k: int = 12
    ) -> list[dict[str, Any]]:
        """Find latents whose decoder vector most strongly promotes the query token(s)."""
        with self._lock:
            sae = self.get_sae(lens, layer)
            tok_ids = self.tokenizer.encode(query, add_special_tokens=False)
            if not tok_ids:
                return []
            target_id = tok_ids[0]
            unembed_vec = self.lm_head_weight[target_id]  # [d_model]
            scores = sae.w_dec @ unembed_vec  # [d_sae]
            vals, idxs = torch.topk(scores.float(), k=top_k)
            fids = idxs.tolist()
            promoted = self._top_promoted_tokens(sae, fids, top_k=4)
            return [
                {
                    "id": fid,
                    "layer": layer,
                    "score": round(float(v), 3),
                    "top_tokens": promoted.get(fid, []),
                    "label": f"L{layer} #{fid}",
                }
                for fid, v in zip(fids, vals.tolist())
            ]

    def compute_circuit(
        self,
        messages: list[dict[str, str]],
        lens: str = "resid_post",
        layer_start: int = 6,
        layer_end: int = 17,
        token_idx: int = -1,
        max_new_tokens: int = 48,
        nodes_per_layer: int = 4,
        prefill: str = "",
        raw_mode: bool = False,
    ) -> dict[str, Any]:
        """Compute direct feature-to-feature virtual weights between layers for a target token."""
        with self._lock:
            layer_start = max(0, min(layer_start, self.num_layers - 1))
            layer_end = max(layer_start, min(layer_end, self.num_layers - 1))
            layers = list(range(layer_start, layer_end + 1))

            prompt_ids = self.format_messages(messages, prefill=prefill, raw_mode=raw_mode)
            if max_new_tokens > 0:
                with torch.no_grad():
                    full_ids = self.model.generate(
                        input_ids=prompt_ids,
                        attention_mask=torch.ones_like(prompt_ids),
                        pad_token_id=self.tokenizer.eos_token_id,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
            else:
                full_ids = prompt_ids

            seq_len = int(full_ids.shape[1])
            if token_idx < 0 or token_idx >= seq_len:
                token_idx = seq_len - 1

            tok_str = _clean_token(
                self.tokenizer.convert_ids_to_tokens([int(full_ids[0, token_idx].item())])[0]
            )

            cache = self._gather_all_activations(full_ids, lenses=[lens, "logit"], layers=layers)

            # Collect top active latent nodes per layer at token_idx
            nodes: list[dict[str, Any]] = []
            layer_nodes: dict[int, list[dict[str, Any]]] = {}
            layer_decoders: dict[int, torch.Tensor] = {}
            layer_encoders: dict[int, torch.Tensor] = {}

            for l in layers:
                sae = self.get_sae(lens, l)
                acts_in = (
                    cache["resid_post"][l]
                    if lens == "resid_post"
                    else cache["transcoder_in"][l]
                )
                latents = sae.encode(acts_in[token_idx : token_idx + 1])[0]  # [d_sae]
                vals, idxs = torch.topk(latents.float(), k=nodes_per_layer)
                active_pairs = [
                    (int(fid), float(v))
                    for fid, v in zip(idxs.tolist(), vals.tolist())
                    if v > 0
                ]
                fids = [fid for fid, _ in active_pairs]
                promoted = self._top_promoted_tokens(sae, fids, top_k=3)

                lnodes = []
                for rank, (fid, act_val) in enumerate(active_pairs):
                    node = {
                        "id": f"L{l}:{fid}",
                        "kind": "latent",
                        "layer": l,
                        "feature_idx": fid,
                        "rank": rank,
                        "act": round(act_val, 2),
                        "label": f"L{l} #{fid}",
                        "top_tokens": promoted.get(fid, []),
                    }
                    nodes.append(node)
                    lnodes.append(node)
                layer_nodes[l] = lnodes

                if fids:
                    fid_t = torch.tensor(fids, device=self.device, dtype=torch.long)
                    layer_decoders[l] = sae.w_dec.index_select(0, fid_t).float()  # [K, d_model]
                    layer_encoders[l] = sae.w_enc.index_select(1, fid_t).float()  # [d_model, K]

            # Compute direct feature-to-feature edges between adjacent & skip-1 layers
            edges: list[dict[str, Any]] = []
            for idx_a, l1 in enumerate(layers):
                if l1 not in layer_decoders:
                    continue
                n1_list = layer_nodes[l1]
                dec1 = layer_decoders[l1]  # [K1, d_model]
                acts1 = torch.tensor(
                    [n["act"] for n in n1_list], device=self.device, dtype=torch.float32
                )
                for step in (1, 2):
                    if idx_a + step >= len(layers):
                        continue
                    l2 = layers[idx_a + step]
                    if l2 not in layer_encoders:
                        continue
                    n2_list = layer_nodes[l2]
                    enc2 = layer_encoders[l2]  # [d_model, K2]
                    # Virtual attribution weight: act_i * (w_dec[i] . w_enc[j])
                    w_mat = (dec1 @ enc2) * acts1.unsqueeze(1)  # [K1, K2]
                    w_cpu = w_mat.cpu().tolist()
                    for i, n1 in enumerate(n1_list):
                        for j, n2 in enumerate(n2_list):
                            w = float(w_cpu[i][j])
                            if abs(w) > 1.0:
                                edges.append(
                                    {
                                        "source": n1["id"],
                                        "target": n2["id"],
                                        "weight": round(w, 2),
                                    }
                                )

            # Keep top 90 edges by absolute weight so graph stays legible
            edges.sort(key=lambda e: abs(e["weight"]), reverse=True)
            edges = edges[:90]

            # Add top-4 predicted output token nodes from final layer
            final_l = layers[-1]
            h_final = self.model.model.norm(cache["resid_post"][final_l][token_idx])
            logits_final = (h_final @ self.lm_head_weight.T).float()
            probs_final = torch.softmax(logits_final, dim=-1)
            top_p, top_tid = torch.topk(probs_final, k=4)
            output_nodes = []
            for rank, (p, tid) in enumerate(zip(top_p.tolist(), top_tid.tolist())):
                t_str = _clean_token(self.tokenizer.convert_ids_to_tokens([tid])[0])
                out_id = f"OUT:{tid}"
                output_nodes.append(
                    {
                        "id": out_id,
                        "kind": "output",
                        "layer": final_l + 1,
                        "token_id": tid,
                        "rank": rank,
                        "prob": round(p, 4),
                        "label": t_str,
                        "top_tokens": [t_str],
                    }
                )
            nodes.extend(output_nodes)

            # Connect final layer latents -> output tokens via direct logit attribution
            if final_l in layer_decoders and output_nodes:
                out_tids = torch.tensor(
                    [o["token_id"] for o in output_nodes],
                    device=self.device,
                    dtype=torch.long,
                )
                unembed_sub = self.lm_head_weight.index_select(0, out_tids).float()  # [4, d_model]
                dec_final = self.model.model.norm(layer_decoders[final_l].to(self.dtype)).float()
                acts_final = torch.tensor(
                    [n["act"] for n in layer_nodes[final_l]],
                    device=self.device,
                    dtype=torch.float32,
                )
                logit_attr = (dec_final @ unembed_sub.T) * acts_final.unsqueeze(1)
                la_cpu = logit_attr.cpu().tolist()
                for i, n1 in enumerate(layer_nodes[final_l]):
                    for j, o in enumerate(output_nodes):
                        w = float(la_cpu[i][j])
                        if abs(w) > 0.5:
                            edges.append(
                                {
                                    "source": n1["id"],
                                    "target": o["id"],
                                    "weight": round(w, 2),
                                }
                            )

            return {
                "lens": lens,
                "token_idx": token_idx,
                "token_text": tok_str,
                "layer_start": layer_start,
                "layer_end": layer_end,
                "nodes": nodes,
                "edges": edges,
            }
