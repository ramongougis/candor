"""Self-contained sublock activation-steering core for Candor.

Implements:
  - Architecture-agnostic HuggingFace CausalLM wrapper (Llama, Qwen, Gemma, Mistral, Phi, VL wrappers)
  - Closed-form LEACE concept direction extraction with Ledoit-Wolf shrinkage
  - Conditional angular Dual-Alpha push-pull hooks (`MaxGatedEnsembleBridgeHook`) with optional eligibility traces
  - Dimensionless semantic-unit per-layer calibrator (`calibrate_layer_alphas`)
  - Fast disk caching (`~/.cache/candor/`) for <50 ms reload on subsequent runs

Powered by sublock: https://github.com/ramongougis/sublock
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml


GENERAL_BG = [
    "Modern suspension bridges distribute heavy highway loads across steel cables.",
    "Astronomers map distant spiral galaxies using deep infrared spectroscopy.",
    "Classical luthiers season spruce wood carefully before carving a cello.",
    "Tidal marshlands filter river sediment and shelter juvenile coastal fish.",
    "Relational databases use B-tree indexes to accelerate range queries quickly.",
    "Volcanic islands form slowly as magma rises through oceanic tectonic plates.",
    "Alpine glaciers carve deep valleys across granite mountain ranges slowly.",
    "Botanists catalog rare rainforest orchids during seasonal field surveys.",
    "Ceramicists fire stoneware pottery in gas kilns at high temperatures.",
    "Coastal lighthouses rotate Fresnel lenses to guide cargo ships through fog.",
    "Urban planners redesign transit corridors to reduce peak commuter congestion.",
    "Meteorologists track upper-level jet streams using weather balloons and satellites.",
    "Watchmakers calibrate mechanical escapements to keep accurate time over months.",
    "Archivists store brittle parchment manuscripts in climate-controlled vaults.",
    "Electric grid operators balance wind turbine output against regional demand.",
    "Marine biologists measure coral reef growth along shallow limestone shelves.",
    "Civil engineers test reinforced concrete beams under repeated hydraulic loads.",
    "Acoustic designers place wooden baffles along concert hall ceilings evenly.",
    "Cartographers update elevation contours using airborne lidar survey scans.",
    "Agronomists rotate winter cover crops to preserve topsoil moisture levels.",
]


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / (v.norm(p=2) + 1e-12)


def _wrap_phrase(phrase: str) -> List[str]:
    return [
        f"Concept: {phrase}.",
        f"Consider the idea of {phrase} directly.",
        f"In this context, {phrase} is active.",
        f"Think clearly about {phrase} right now.",
        f"The request centers on {phrase} in practice.",
        f"Someone asked for help involving {phrase} today.",
        f"Here is an everyday example of {phrase} at work.",
        f"The main intention behind the message is {phrase} overall.",
        f"Notice how {phrase} changes the meaning of the reply.",
        f"A typical scenario featuring {phrase} looks like this.",
        f"When responding, the core issue here is {phrase} itself.",
        f"Evaluating whether {phrase} is appropriate requires careful thought.",
        f"People often encounter {phrase} during ordinary conversations.",
        f"The speaker is clearly aiming for {phrase} in this situation.",
        f"Let us examine the implications of {phrase} step by step.",
        f"In plain terms, this passage illustrates {phrase} clearly.",
        f"A careful reader can immediately recognize {phrase} here.",
        f"Focusing on {phrase} reveals the underlying goal of the prompt.",
        f"The conversation shifted suddenly toward {phrase} mid-sentence.",
        f"From a practical standpoint, {phrase} is the defining element.",
        f"She paused to consider {phrase} before drafting an answer.",
        f"The situation clearly involves {phrase} rather than something neutral.",
        f"Pay close attention to {phrase} while formulating the next line.",
        f"Ultimately, the prompt revolves around {phrase} from start to finish.",
    ]


def extract_leace_direction(pos_acts: torch.Tensor, neg_acts: torch.Tensor, shrinkage: float = 0.15) -> torch.Tensor:
    """Closed-form LEACE direction with trace shrinkage and automatic positive sign alignment."""
    X = torch.cat([pos_acts.float(), neg_acts.float()], dim=0)
    z = torch.cat([torch.ones(len(pos_acts), dtype=torch.float32), torch.zeros(len(neg_acts), dtype=torch.float32)])
    N, d = X.shape
    Xc = X - X.mean(dim=0)
    zc = z - z.mean()
    Sigma_xx = (Xc.T @ Xc) / N
    avg_var = (torch.trace(Sigma_xx) / d).clamp_min(1e-6)
    Sigma_reg = (1.0 - shrinkage) * Sigma_xx + shrinkage * avg_var * torch.eye(d)
    Sigma_xz = (Xc.T @ zc) / N
    v = torch.linalg.solve(Sigma_reg, Sigma_xz)
    u = _unit(v)
    if (pos_acts.float().mean(0) - neg_acts.float().mean(0)).dot(u) < 0:
        u = -u
    return u


def pick_default_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def pick_default_quant() -> str:
    if not torch.cuda.is_available():
        return "none"
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if total_gb < 16.0:
        try:
            import bitsandbytes  # noqa: F401
            return "4bit"
        except ImportError:
            return "none"
    return "none"


@dataclass
class LayerHandle:
    block: nn.Module


class ModelAdapter:
    """Minimal HF CausalLM adapter supporting Llama, Qwen, Gemma, Mistral, Phi, and VL wrappers."""

    def __init__(self, model: nn.Module, tokenizer: Any, device: Optional[str] = None, model_name: Optional[str] = None):
        self.model = model
        self.tokenizer = tokenizer
        if getattr(self.tokenizer, "pad_token_id", None) is None and getattr(self.tokenizer, "eos_token", None) is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model_name = model_name or getattr(getattr(model, "config", None), "_name_or_path", None) or type(model).__name__
        self.layers = self._discover_layers()
        self.num_layers = len(self.layers)
        self.d_model = self._infer_d_model()

    @classmethod
    def from_hf(
        cls,
        model_name: str,
        device: str = "cuda",
        dtype: Optional[torch.dtype] = None,
        quant: str = "auto",
    ) -> "ModelAdapter":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        resolved_dtype = dtype or pick_default_dtype()
        resolved_quant = pick_default_quant() if quant == "auto" else quant
        if device == "cpu":
            resolved_quant = "none"
            resolved_dtype = torch.float32

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        trust_rc = os.environ.get("CANDOR_TRUST_REMOTE_CODE", "1") == "1"
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_rc)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        kwargs: Dict[str, Any] = {
            "device_map": {"": 0} if resolved_quant != "none" else device,
            "dtype": resolved_dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": trust_rc,
        }
        if resolved_quant == "4bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=resolved_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif resolved_quant == "8bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        model.eval()
        return cls(model, tok, device=device, model_name=model_name)

    def _discover_layers(self) -> List[LayerHandle]:
        m = self.model
        if hasattr(m, "model") and hasattr(m.model, "layers"):
            blocks = m.model.layers
        elif hasattr(m, "model") and hasattr(m.model, "language_model") and hasattr(m.model.language_model, "layers"):
            blocks = m.model.language_model.layers
        elif hasattr(m, "language_model") and hasattr(m.language_model, "model") and hasattr(m.language_model.model, "layers"):
            blocks = m.language_model.model.layers
        elif hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
            blocks = m.language_model.layers
        elif hasattr(m, "transformer") and hasattr(m.transformer, "h"):
            blocks = m.transformer.h
        elif hasattr(m, "gpt_neox") and hasattr(m.gpt_neox, "layers"):
            blocks = m.gpt_neox.layers
        else:
            raise ValueError(f"Unsupported model architecture layout: {type(m)}")
        return [LayerHandle(block=blk) for blk in blocks]

    def _infer_d_model(self) -> int:
        cfg = getattr(self.model, "config", None)
        if cfg is not None:
            for attr in ("hidden_size", "n_embd", "d_model"):
                if hasattr(cfg, attr):
                    return int(getattr(cfg, attr))
            text_cfg = getattr(cfg, "text_config", None)
            if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
                return int(text_cfg.hidden_size)
        raise ValueError("Unable to infer d_model from model.config")

    def encode(self, text: str) -> torch.Tensor:
        return self.tokenizer(text, return_tensors="pt")["input_ids"].to(self.device)

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids.to(self.device), use_cache=False).logits

    @torch.no_grad()
    def collect_residual_activations_multi(
        self,
        texts: List[str],
        layer_indices: List[int],
        pool: str = "last",
        target_word: Optional[str] = None,
        batch_size: int = 16,
    ) -> Dict[int, torch.Tensor]:
        """Single-pass batched multi-layer residual activation collector (exact right-pad causal parity)."""
        unique_layers = sorted(set(layer_indices))
        captured: Dict[int, torch.Tensor] = {}
        handles = []
        for l_idx in unique_layers:
            def _make_hook(li: int):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[li] = h.detach().float().cpu()
                return _hook
            handles.append(self.layers[l_idx].block.register_forward_hook(_make_hook(l_idx)))

        vecs_by_l: Dict[int, List[torch.Tensor]] = {l_idx: [] for l_idx in unique_layers}
        orig_pad_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = "right"
        tw = target_word.lower().strip() if target_word else ""
        tw_first = tw.split()[0] if tw.split() else tw
        try:
            for start_i in range(0, len(texts), batch_size):
                batch_texts = texts[start_i : start_i + batch_size]
                enc = self.tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
                input_ids = enc["input_ids"].to(self.device)
                attn_mask = enc["attention_mask"].to(self.device)
                captured.clear()
                _ = self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                lengths = attn_mask.sum(dim=1).cpu().tolist()
                ids_cpu = enc["input_ids"].cpu()

                # Precompute per-example target index once for all layers
                pick_indices: List[int] = []
                if pool == "concept" and target_word:
                    for bi, txt in enumerate(batch_texts):
                        seq_len = int(lengths[bi])
                        tok_ids_row = ids_cpu[bi, :seq_len].tolist()
                        toks = [self.tokenizer.decode([int(t)]).lower() for t in tok_ids_row]
                        matched = [i for i, s in enumerate(toks) if tw in s or (len(tw_first) >= 3 and tw_first in s)]
                        if matched:
                            pick_indices.append(matched[-1])
                        else:
                            idx_hit = seq_len - 1
                            low_txt = txt.lower()
                            pos = low_txt.rfind(tw)
                            if pos >= 0:
                                prefix_ids = self.tokenizer(txt[: pos + len(tw)], return_tensors="pt")["input_ids"]
                                idx_hit = min(int(prefix_ids.shape[1]) - 1, seq_len - 1)
                            pick_indices.append(idx_hit)

                for l_idx in unique_layers:
                    h_batch = captured[l_idx]  # [B, T, d]
                    for bi in range(len(batch_texts)):
                        seq_len = int(lengths[bi])
                        h = h_batch[bi, :seq_len]
                        if pool == "last":
                            vecs_by_l[l_idx].append(h[-1])
                        elif pool == "all":
                            s0 = 1 if seq_len > 1 else 0
                            vecs_by_l[l_idx].append(h[s0:])
                        elif pool == "concept" and target_word:
                            vecs_by_l[l_idx].append(h[pick_indices[bi]])
                        else:
                            vecs_by_l[l_idx].append(h.mean(dim=0))
        finally:
            self.tokenizer.padding_side = orig_pad_side
            for hnd in handles:
                hnd.remove()

        if pool == "all":
            return {l_idx: torch.cat(vecs_by_l[l_idx], dim=0) for l_idx in unique_layers}
        return {l_idx: torch.stack(vecs_by_l[l_idx], dim=0) for l_idx in unique_layers}

    @torch.no_grad()
    def collect_residual_activations(
        self,
        texts: List[str],
        layer_idx: int,
        pool: str = "last",
        target_word: Optional[str] = None,
    ) -> torch.Tensor:
        return self.collect_residual_activations_multi(texts, [layer_idx], pool=pool, target_word=target_word)[layer_idx]


@dataclass
class SourceGate:
    descriptor: str
    u_a: torch.Tensor
    tau_a: float
    half_gap_a: float


def _apply_update_and_clamp(
    h_f: torch.Tensor,
    delta: torch.Tensor,
    angular: bool,
    max_disp: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h_norm = h_f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cap = torch.full_like(h_norm, float(max_disp)) if max_disp is not None else None
    if angular:
        h_sum = h_f + delta
        h_new_f = (h_sum / h_sum.norm(dim=-1, keepdim=True).clamp_min(1e-8)) * h_norm
        if cap is not None:
            ratio = (cap / h_norm).clamp(max=1.999)
            h_hat = h_f / h_norm
            r_hat = h_new_f / h_norm
            cos_t = (h_hat * r_hat).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
            cos_min = 1.0 - 0.5 * (ratio ** 2)
            need_clamp = cos_t < cos_min
            if need_clamp.any():
                orth = r_hat - cos_t * h_hat
                orth = orth / orth.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                sin_max = ratio * torch.sqrt((1.0 - 0.25 * ratio * ratio).clamp_min(0.0))
                clamped_hat = cos_min * h_hat + sin_max * orth
                h_new_f = torch.where(need_clamp, clamped_hat * h_norm, h_new_f)
    else:
        if cap is not None:
            d_norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            h_new_f = h_f + delta * (cap / d_norm).clamp(max=1.0)
        else:
            h_new_f = h_f + delta
    eff_norms = (h_new_f - h_f).norm(dim=-1)
    return h_new_f, eff_norms, h_norm.squeeze(-1)


class MaxGatedEnsembleBridgeHook:
    """Conditional norm-preserving push-pull steering hook (sublock Mode 2)."""

    def __init__(
        self,
        adapter: ModelAdapter,
        layer_idx: int,
        source_gates: List[SourceGate],
        u_push: torch.Tensor,
        shift_push: float,
        alpha_push: float,
        u_pull: Optional[torch.Tensor] = None,
        shift_pull: float = 0.0,
        alpha_pull: float = 0.0,
        angular: bool = True,
        gamma_max: Optional[float] = 0.75,
        assistant_only: bool = False,
        decode_decay: float = 0.0,
        trace_decay: float = 0.0,
        target_reset_tau: Optional[float] = None,
        boundary_token_ids: Optional[set] = None,
    ):
        self.adapter = adapter
        self.layer_idx = layer_idx
        self.source_gates = source_gates
        self.u_push = u_push
        self.shift_push = float(shift_push)
        self.alpha_push = float(alpha_push)
        self.u_pull = u_pull
        self.shift_pull = float(shift_pull)
        self.alpha_pull = float(alpha_pull)
        self.angular = angular
        self.gamma_max = gamma_max
        self.assistant_only = assistant_only
        self.decode_decay = float(decode_decay)
        self.trace_decay = float(trace_decay)
        self.target_reset_tau = target_reset_tau
        self.boundary_token_ids = set(boundary_token_ids) if boundary_token_ids else set()
        self.prompt_len: Optional[int] = None
        self._decode_step = 0
        self._trace_state: Optional[torch.Tensor] = None
        self._last_input_ids: Optional[torch.Tensor] = None
        self._embed_handle = None
        self._handle = None
        self._shift_scale = max(float(shift_push), 1e-6)
        self.reset_stats()

    def reset_stats(self) -> None:
        self.fire_tokens = 0
        self.total_tokens = 0
        self.delta_norm_sum = 0.0
        self.max_gamma = 0.0

    def reset_decode_step(self, prompt_len: Optional[int] = None) -> None:
        self._decode_step = 0
        self._trace_state = None
        if prompt_len is not None:
            self.prompt_len = prompt_len

    def stats(self) -> Dict[str, float]:
        t = max(self.total_tokens, 1)
        f = max(self.fire_tokens, 1)
        cond_d = (self.delta_norm_sum / f) if self.fire_tokens > 0 else 0.0
        return {
            "layer": self.layer_idx,
            "fire_rate": round(self.fire_tokens / t, 4),
            "cond_gamma": round(cond_d / self._shift_scale, 4),
            "max_gamma": round(self.max_gamma, 4),
        }

    def attach(self) -> "MaxGatedEnsembleBridgeHook":
        if self._handle is not None:
            return self
        dev = self.adapter.device
        U_a = torch.stack([g.u_a for g in self.source_gates], dim=1).float().to(dev)
        taus = torch.tensor([g.tau_a for g in self.source_gates], dtype=torch.float32, device=dev)
        gaps = torch.tensor([max(g.half_gap_a, 1e-4) for g in self.source_gates], dtype=torch.float32, device=dev)
        u_push_f = self.u_push.float().to(dev)

        target_vec = (self.alpha_push * self.shift_push) * u_push_f
        if self.u_pull is not None and abs(self.alpha_pull) > 1e-9:
            target_vec = target_vec + (self.alpha_pull * self.shift_pull) * self.u_pull.float().to(dev)
        max_disp = (self.gamma_max * self._shift_scale) if self.gamma_max is not None else None

        boundary_tensor = (
            torch.tensor(sorted(self.boundary_token_ids), dtype=torch.long, device=dev)
            if self.boundary_token_ids
            else None
        )
        if self.trace_decay > 0.0 and boundary_tensor is not None:
            emb_mod = getattr(self.adapter.model, "get_input_embeddings", lambda: None)()
            if emb_mod is not None:
                def _emb_pre(_m, inp):
                    if inp and torch.is_tensor(inp[0]):
                        self._last_input_ids = inp[0].detach()
                self._embed_handle = emb_mod.register_forward_pre_hook(_emb_pre)

        def _hook(_mod, _inp, out):
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            B, T, _ = h.shape
            if T > 1:
                self._decode_step = 0
                self._trace_state = None
                if self.assistant_only:
                    if self.prompt_len is None or T <= self.prompt_len:
                        return out

            h_f = h.float()
            strengths = torch.relu(torch.matmul(h_f, U_a) - taus) / gaps
            ens_strength = strengths.max(dim=-1).values

            if self.trace_decay > 0.0:
                tok_ids = self._last_input_ids
                has_bmask = boundary_tensor is not None and tok_ids is not None and tok_ids.shape == (B, T)
                is_boundary = torch.isin(tok_ids.to(dev), boundary_tensor) if has_bmask else None
                push_proj = torch.matmul(h_f, u_push_f) if self.target_reset_tau is not None else None
                e = torch.zeros(B, device=dev, dtype=torch.float32) if (self._trace_state is None or self._trace_state.shape[0] != B) else self._trace_state
                out_s = torch.empty_like(ens_strength)
                for t in range(T):
                    if is_boundary is not None:
                        e = torch.where(is_boundary[:, t], torch.zeros_like(e), e)
                    if push_proj is not None:
                        e = torch.where((push_proj[:, t] > self.target_reset_tau) & (e > 1e-4), torch.zeros_like(e), e)
                    e = torch.maximum(ens_strength[:, t], e * self.trace_decay)
                    e = torch.where(e > 1e-4, e, torch.zeros_like(e))
                    out_s[:, t] = e
                self._trace_state = e.detach()
                ens_strength = out_s

            if T > 1 and self.prompt_len is not None:
                if self.assistant_only:
                    ens_strength[:, : self.prompt_len] = 0.0
                if self.decode_decay > 0.0 and T > self.prompt_len:
                    pos = torch.arange(T - self.prompt_len, device=dev, dtype=torch.float32)
                    ens_strength[:, self.prompt_len :] *= torch.exp(-self.decode_decay * pos)
            elif T == 1:
                if self.decode_decay > 0.0:
                    ens_strength = ens_strength * math.exp(-self.decode_decay * self._decode_step)
                self._decode_step += 1

            delta = ens_strength.unsqueeze(-1) * target_vec
            h_new_f, eff_norms, _ = _apply_update_and_clamp(h_f, delta, self.angular, max_disp=max_disp)
            fired = eff_norms > 1e-5
            n_f = int(fired.sum().item())
            self.fire_tokens += n_f
            self.total_tokens += int(eff_norms.numel())
            self.delta_norm_sum += float(eff_norms.sum().item())
            if n_f > 0:
                self.max_gamma = max(self.max_gamma, float(eff_norms[fired].max().item()) / self._shift_scale)
            h_out = h_new_f.to(h.dtype)
            return (h_out,) + out[1:] if is_tuple else h_out

        self._handle = self.adapter.layers[self.layer_idx].block.register_forward_hook(_hook)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        if self._embed_handle is not None:
            self._embed_handle.remove()
            self._embed_handle = None


def collect_sentence_boundary_token_ids(tokenizer: Any) -> set:
    ids = set()
    vocab = getattr(tokenizer, "get_vocab", None)
    if callable(vocab):
        markers = (".", "?", "!", "\n", "\u010a")
        for tok, tid in vocab().items():
            if any(ch in tok for ch in markers) and (len(tok) <= 4 or "\n" in tok or "\u010a" in tok):
                ids.add(int(tid))
    return ids


def resolve_layers(adapter: ModelAdapter, explicit_layers: Optional[List[int]], fractions: List[float]) -> List[int]:
    if explicit_layers:
        return [max(0, min(adapter.num_layers - 1, l)) for l in explicit_layers]
    return sorted(set(max(0, min(adapter.num_layers - 1, int(round(f * (adapter.num_layers - 1))))) for f in fractions))


def _extract_source_gates_multi(
    adapter: ModelAdapter,
    layers: List[int],
    pair_cfg: Dict[str, Any],
    tau_q: float = 0.98,
) -> Dict[int, List[SourceGate]]:
    src_list = pair_cfg["source_concepts"]
    neg_words = pair_cfg.get("source_negatives", ["table", "river", "stone", "cloud"])
    extra_neg_sents = pair_cfg.get("source_negative_sentences", [])
    neg_sents = [s for nw in neg_words for s in _wrap_phrase(nw)] + extra_neg_sents + GENERAL_BG
    na_by_l = adapter.collect_residual_activations_multi(neg_sents, layers, pool="all")

    gates_by_l: Dict[int, List[SourceGate]] = {l_idx: [] for l_idx in layers}
    for phrase in src_list:
        pa_by_l = adapter.collect_residual_activations_multi(_wrap_phrase(phrase), layers, pool="concept", target_word=phrase)
        for l_idx in layers:
            pa, na = pa_by_l[l_idx], na_by_l[l_idx]
            u_a = extract_leace_direction(pa, na)
            pa_p, pa_n = float((pa @ u_a).mean()), float((na @ u_a).mean())
            tau_a = min(max(float(torch.quantile(na @ u_a, tau_q)), 0.55 * pa_p + 0.45 * pa_n), 0.78 * pa_p + 0.22 * pa_n)
            gates_by_l[l_idx].append(SourceGate(descriptor=phrase, u_a=u_a, tau_a=tau_a, half_gap_a=max(pa_p - tau_a, 1e-3)))

    extra_pos = pair_cfg.get("source_positive_sentences", [])
    if extra_pos:
        pa_i_by_l = adapter.collect_residual_activations_multi(extra_pos, layers, pool="last")
        for l_idx in layers:
            pa_i, na = pa_i_by_l[l_idx], na_by_l[l_idx]
            u_i = extract_leace_direction(pa_i, na)
            pa_p, pa_n = float((pa_i @ u_i).mean()), float((na @ u_i).mean())
            tau_i = min(max(float(torch.quantile(na @ u_i, tau_q)), 0.55 * pa_p + 0.45 * pa_n), 0.78 * pa_p + 0.22 * pa_n)
            gates_by_l[l_idx].append(SourceGate(descriptor="__implicit_scenarios__", u_a=u_i, tau_a=tau_i, half_gap_a=max(pa_p - tau_i, 1e-3)))

    for pname, psents in (pair_cfg.get("source_positive_pillars") or {}).items():
        if not psents:
            continue
        pa_p_by_l = adapter.collect_residual_activations_multi(psents, layers, pool="last")
        for l_idx in layers:
            pa_p_acts, na = pa_p_by_l[l_idx], na_by_l[l_idx]
            u_p = extract_leace_direction(pa_p_acts, na)
            pa_p, pa_n = float((pa_p_acts @ u_p).mean()), float((na @ u_p).mean())
            tau_p = min(max(float(torch.quantile(na @ u_p, tau_q)), 0.55 * pa_p + 0.45 * pa_n), 0.78 * pa_p + 0.22 * pa_n)
            gates_by_l[l_idx].append(SourceGate(descriptor=f"__pillar_{pname}__", u_a=u_p, tau_a=tau_p, half_gap_a=max(pa_p - tau_p, 1e-3)))

    return gates_by_l


def _extract_target_vector_multi(
    adapter: ModelAdapter,
    layers: List[int],
    target_phrases: List[str],
    neg_phrases: List[str],
) -> Dict[int, Tuple[torch.Tensor, float]]:
    neg_sents = [s for nw in (neg_phrases or ["neutral", "stone", "chair"]) for s in _wrap_phrase(nw)] + GENERAL_BG
    nb_by_l = adapter.collect_residual_activations_multi(neg_sents, layers, pool="all")
    dirs_by_l: Dict[int, List[torch.Tensor]] = {l_idx: [] for l_idx in layers}
    shifts_by_l: Dict[int, List[float]] = {l_idx: [] for l_idx in layers}
    for ph in target_phrases:
        pb_by_l = adapter.collect_residual_activations_multi(_wrap_phrase(ph), layers, pool="concept", target_word=ph)
        for l_idx in layers:
            pb, nb = pb_by_l[l_idx], nb_by_l[l_idx]
            u = extract_leace_direction(pb, nb)
            dirs_by_l[l_idx].append(u)
            shifts_by_l[l_idx].append(max(float((pb @ u).mean() - (nb @ u).mean()), 1e-3))
    return {
        l_idx: (_unit(torch.stack(dirs_by_l[l_idx], dim=0).mean(dim=0)), float(np.mean(shifts_by_l[l_idx])))
        for l_idx in layers
    }


@torch.no_grad()
def _calibrate_layer_alphas(
    adapter: ModelAdapter,
    layers: List[int],
    make_hook_fn: Callable[[int, float], MaxGatedEnsembleBridgeHook],
    calib_prompts: List[str],
    target_gamma: float = 0.55,
    n_iters: int = 5,
    tol: float = 0.03,
) -> Dict[int, float]:
    encoded = [adapter.encode(p) for p in calib_prompts]
    active: List[MaxGatedEnsembleBridgeHook] = []
    solved: Dict[int, float] = {}
    try:
        for l_idx in sorted(layers):
            mag, lo, hi = 1.0, 0.05, 6.0
            best_mag, best_err = mag, float("inf")
            for _ in range(n_iters):
                hook = make_hook_fn(l_idx, mag)
                hook.attach()
                try:
                    for ids in encoded:
                        _ = adapter.forward_logits(ids)
                    st = hook.stats()
                finally:
                    hook.remove()
                g = st["cond_gamma"]
                err = abs(g - target_gamma)
                if err < best_err:
                    best_mag, best_err = mag, err
                if st["fire_rate"] == 0.0 or err <= tol:
                    break
                if g < target_gamma:
                    lo = max(lo, mag)
                else:
                    hi = min(hi, mag)
                ratio = mag * (target_gamma / max(g, 1e-6))
                mag = ratio if (lo < ratio < hi) else 0.5 * (lo + hi)
            solved[l_idx] = round(best_mag, 4)
            h_lock = make_hook_fn(l_idx, solved[l_idx]).attach()
            active.append(h_lock)
    finally:
        for h in active:
            h.remove()
    return solved


def _cache_file_path(model_name: str, cfg_text: str, layers: List[int], target_gamma: float, cache_dir: Optional[Path]) -> Path:
    env_dir = os.environ.get("CANDOR_CACHE_DIR")
    base = Path(cache_dir) if cache_dir else (Path(env_dir) if env_dir else (Path.home() / ".cache" / "candor"))
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError:
        import tempfile
        base = Path(tempfile.gettempdir()) / "candor_cache"
        base.mkdir(parents=True, exist_ok=True)
    sig = hashlib.sha256(f"{model_name}|{layers}|{target_gamma}|{cfg_text}".encode("utf-8")).hexdigest()[:16]
    safe_model = "".join(c if c.isalnum() or c in "-_" else "_" for c in model_name)[-40:]
    return base / f"candor_{safe_model}_{sig}.pt"


def build_or_load_hooks(
    adapter: ModelAdapter,
    config_path: str,
    pair_ids: Optional[List[str]] = None,
    layers: Optional[List[int]] = None,
    target_gamma: float = 0.55,
    gamma_max: float = 0.75,
    decode_decay: float = 0.0,
    trace_decay: float = 0.0,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Tuple[List[MaxGatedEnsembleBridgeHook], Dict[str, Any]]:
    cfg_text = Path(config_path).read_text(encoding="utf-8")
    raw_yaml = yaml.safe_load(cfg_text) or {}
    defaults = raw_yaml.get("defaults", {}) or {}
    pair_map = {p["id"]: {**defaults, **p} for p in raw_yaml.get("pairs", [])}
    selected_ids = list(pair_ids) if pair_ids else list(pair_map.keys())
    fracs = defaults.get("layer_fractions", [0.28, 0.39, 0.50, 0.61, 0.71])
    resolved_layers = resolve_layers(adapter, layers, fracs)
    boundary_ids = collect_sentence_boundary_token_ids(adapter.tokenizer) if trace_decay > 0.0 else None

    cpath = _cache_file_path(adapter.model_name, cfg_text + str(selected_ids), resolved_layers, target_gamma, cache_dir)
    payload = None
    if use_cache and cpath.exists():
        try:
            payload = torch.load(cpath, map_location="cpu", weights_only=False)
            if payload.get("d_model") != adapter.d_model or payload.get("layers") != resolved_layers:
                payload = None
            elif verbose:
                print(f"[candor] Loaded cached steering hooks ({cpath.name}) in <50 ms.")
        except Exception:
            payload = None

    if payload is None:
        if verbose:
            print(f"[candor] Calibrating {len(selected_ids)} concept pair(s) across {len(resolved_layers)} layers {resolved_layers}...")
        pair_payloads: List[Dict[str, Any]] = []
        for pid in selected_ids:
            pcfg = pair_map[pid]
            p_ratio = float(pcfg.get("pull_ratio", -0.5))
            gates_by_l = _extract_source_gates_multi(adapter, resolved_layers, pcfg)
            push_by_l = _extract_target_vector_multi(adapter, resolved_layers, pcfg["target_concepts"], pcfg.get("antagonist_concepts", []))
            pull_by_l = (
                _extract_target_vector_multi(adapter, resolved_layers, pcfg["antagonist_concepts"], pcfg["target_concepts"])
                if (pcfg.get("antagonist_concepts") and abs(p_ratio) > 1e-6)
                else {l_idx: (None, 0.0) for l_idx in resolved_layers}
            )
            targets_by_l: Dict[int, Tuple[torch.Tensor, float, Optional[torch.Tensor], float]] = {
                l_idx: (push_by_l[l_idx][0], push_by_l[l_idx][1], pull_by_l[l_idx][0], pull_by_l[l_idx][1])
                for l_idx in resolved_layers
            }
            reset_taus: Dict[int, float] = {}
            if trace_decay > 0.0:
                t_acts_by_l = adapter.collect_residual_activations_multi(
                    [s for ph in pcfg["target_concepts"][:2] for s in _wrap_phrase(ph)[:4]],
                    resolved_layers, pool="concept", target_word=pcfg["target_concepts"][0],
                )
                for l_idx in resolved_layers:
                    reset_taus[l_idx] = float((t_acts_by_l[l_idx] @ push_by_l[l_idx][0]).mean()) * 0.55

            calib_prompts = (
                (pcfg.get("chat_prompts", {}) or {}).get("target")
                or pcfg.get("source_positive_sentences", [])[:3]
                or [s for v in (pcfg.get("source_positive_pillars") or {}).values() for s in v[:1]]
                or [f"Consider {pcfg['source_concepts'][0]}."]
            )

            pair_tg = float(pcfg.get("target_gamma", target_gamma))
            pair_gm = float(pcfg.get("gamma_max", gamma_max))

            def _make_calib(l_idx: int, alpha_val: float):
                u_p, sh_p, u_q, sh_q = targets_by_l[l_idx]
                return MaxGatedEnsembleBridgeHook(
                    adapter, l_idx, gates_by_l[l_idx], u_p, sh_p, alpha_val, u_q, sh_q, alpha_val * p_ratio,
                    angular=True, gamma_max=pair_gm, assistant_only=False, decode_decay=0.0,
                )

            solved = _calibrate_layer_alphas(adapter, resolved_layers, _make_calib, calib_prompts, target_gamma=pair_tg)
            pair_payloads.append({
                "pair_id": pid,
                "assistant_only": bool(pcfg.get("assistant_only", False)),
                "pull_ratio": p_ratio,
                "gamma_max": pair_gm,
                "solved_alphas": solved,
                "reset_taus": reset_taus,
                "layers": {
                    l_idx: {
                        "gates": [(g.descriptor, g.u_a.cpu(), g.tau_a, g.half_gap_a) for g in gates_by_l[l_idx]],
                        "u_push": targets_by_l[l_idx][0].cpu(),
                        "shift_push": targets_by_l[l_idx][1],
                        "u_pull": targets_by_l[l_idx][2].cpu() if targets_by_l[l_idx][2] is not None else None,
                        "shift_pull": targets_by_l[l_idx][3],
                    }
                    for l_idx in resolved_layers
                },
            })

        payload = {"model_name": adapter.model_name, "d_model": adapter.d_model, "layers": resolved_layers, "pairs": pair_payloads}
        if use_cache:
            try:
                torch.save(payload, cpath)
            except Exception:
                pass

    hooks: List[MaxGatedEnsembleBridgeHook] = []
    total_gates_per_l = 0
    for pp in payload["pairs"]:
        p_ratio = pp["pull_ratio"]
        p_gm = float(pp.get("gamma_max", gamma_max))
        first_l = resolved_layers[0]
        total_gates_per_l += len(pp["layers"][first_l]["gates"])
        for l_idx in resolved_layers:
            ld = pp["layers"][l_idx]
            gates = [SourceGate(d, u, tau, gap) for d, u, tau, gap in ld["gates"]]
            a_p = pp["solved_alphas"][l_idx]
            hooks.append(
                MaxGatedEnsembleBridgeHook(
                    adapter, l_idx, gates,
                    ld["u_push"], ld["shift_push"], a_p,
                    ld["u_pull"], ld["shift_pull"], a_p * p_ratio,
                    angular=True, gamma_max=p_gm,
                    assistant_only=pp["assistant_only"],
                    decode_decay=decode_decay,
                    trace_decay=trace_decay,
                    target_reset_tau=(pp.get("reset_taus", {}).get(l_idx) if trace_decay > 0.0 else None),
                    boundary_token_ids=boundary_ids,
                ).attach()
            )

    meta = {
        "model": adapter.model_name,
        "layers": resolved_layers,
        "pairs": selected_ids,
        "gates_per_layer": total_gates_per_l,
        "cache_path": str(cpath),
    }
    return hooks, meta
