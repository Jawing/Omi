"""Local open-weight PyTorch substrate implementing Q_omi = P_world + Delta_psi.

Shares one frozen HuggingFace causal LM across agents while attaching isolated per-agent
zero-initialized top-K LoRA adapters and continuous-time embeddings at the detach boundary.

Exact 3-distribution scoring on peer turn a_k:
  (1) Q_omi(a_k | a_<k, b_<k, D_i, Delta_psi, dt)  — adapted model in full dialogue + memory bank
  (2) P_world(a_k | a_<k, b_<k)                    — frozen base model in same dialogue (KL anchor)
  (3) P_world(a_k | a_<k)                          — counterfactual world without Omi (MI baseline)

I_space = log(1) - log(3) = I(B_<k -> A_k | a_<k, W) + I(Delta_psi, D_i; A_k | a_<k, b_<k, W).
"""

from __future__ import annotations

import copy
import math
import re
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from substrates.base import MetabolicCost, TurnScore, WorldNormSubstrate

_SYSTEM_STRIP_PATTERNS = (
    # ChatML (SmolLM2, Qwen2.5, etc.)
    re.compile(r"<\|im_start\|>system.*?<\|im_end\|>\s*", flags=re.S),
    # Llama-3 / Llama-3.2
    re.compile(r"<\|start_header_id\|>system<\|end_header_id\|>.*?<\|eot_id\|>\s*", flags=re.S),
    # Mistral / Llama-2
    re.compile(r"<<SYS>>.*?<</SYS>>\s*", flags=re.S),
)


def _time_feature_tensor(dt_peer_sec: float, dt_omi_sec: float, device: torch.device) -> torch.Tensor:
    """Scale-invariant 4d continuous temporal feature vector spanning seconds to weeks."""
    lp = float(np.clip(math.log1p(max(0.0, float(dt_peer_sec))), 0.0, 16.0))
    lo = float(np.clip(math.log1p(max(0.0, float(dt_omi_sec))), 0.0, 16.0))
    return torch.tensor(
        [lp / 13.0, lo / 10.0, math.sin(lp), math.cos(lp)],
        dtype=torch.float32,
        device=device,
    )


class OmiLoRAAdapter(nn.Module):
    """Per-agent isolated zero-initialized top-K LoRA + continuous-time Fast/Slow EMA consolidation."""

    def __init__(
        self,
        proj_specs: list[tuple[int, str, int, int]],  # (layer_idx, proj_name, in_features, out_features)
        d_model: int,
        *,
        model_id: str = "",
        rank: int = 4,
        alpha: float = 8.0,
        lr: float = 2.0e-3,
        weight_decay: float = 1.0e-2,
        kl_init_gamma: float = 0.25,
        ema_tau_sec: float = 45.0,
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.model_id = str(model_id)
        self.proj_specs = list(proj_specs)
        self.d_model = int(d_model)
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(self.rank)
        self.kl_gamma = float(kl_init_gamma)
        self.ema_tau_sec = max(1.0, float(ema_tau_sec))
        self.kl_last = 0.0
        self.updates = 0

        dev = device or torch.device("cpu")
        gen = torch.Generator().manual_seed(int(seed))

        # Fast learner (updated by online / replay gradients) + Slow EMA learner (serves stable inference)
        self.lora_a = nn.ParameterDict()
        self.lora_b = nn.ParameterDict()
        self.slow_lora_a: dict[str, torch.Tensor] = {}
        self.slow_lora_b: dict[str, torch.Tensor] = {}
        for li, pname, d_in, d_out in self.proj_specs:
            key = f"l{li}_{pname}"
            a_init = (torch.randn((self.rank, d_in), generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(float(d_in)))).to(dev)
            b_init = torch.zeros((d_out, self.rank), dtype=torch.float32, device=dev)
            self.lora_a[key] = nn.Parameter(a_init)
            self.lora_b[key] = nn.Parameter(b_init)
            self.slow_lora_a[key] = a_init.detach().clone()
            self.slow_lora_b[key] = b_init.detach().clone()

        # Zero-initialized continuous time embedding e_time(dt_peer, dt_omi) -> R^{d_model}
        lin0 = nn.Linear(4, 32)
        lin2 = nn.Linear(32, self.d_model)
        self.time_mlp = nn.Sequential(lin0, nn.SiLU(), lin2)
        with torch.no_grad():
            w0 = torch.randn((32, 4), generator=gen, dtype=torch.float32) * 0.35
            lin0.weight.copy_(w0)
            lin0.bias.zero_()
            lin2.weight.zero_()
            lin2.bias.zero_()
        self.time_mlp.to(dev)

        self.slow_time_mlp = copy.deepcopy(self.time_mlp)
        for p in self.slow_time_mlp.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(
            [
                {"params": list(self.lora_a.parameters()) + list(self.lora_b.parameters()), "weight_decay": float(weight_decay)},
                {"params": list(self.time_mlp.parameters()), "weight_decay": float(weight_decay) * 0.5},
            ],
            lr=float(lr),
        )
        self.n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def consolidate_ema(self, dt_sec: float) -> float:
        """Continuous-time Fast->Slow EMA consolidation: alpha(dt) = 1 - exp(-dt / tau_slow).

        Rapid spam/jitter (dt << tau) barely perturbs inference weights; steady dialogue and quiet rest
        smoothly integrate fast updates into the slow inference adapter with zero extra forward passes.
        """
        dt = max(0.1, float(dt_sec))
        alpha = 1.0 - math.exp(-dt / self.ema_tau_sec)
        for key in self.lora_a:
            self.slow_lora_a[key].lerp_(self.lora_a[key].detach(), alpha)
            self.slow_lora_b[key].lerp_(self.lora_b[key].detach(), alpha)
        for p_slow, p_fast in zip(self.slow_time_mlp.parameters(), self.time_mlp.parameters()):
            p_slow.lerp_(p_fast.detach(), alpha)
        return float(alpha)

    @torch.no_grad()
    def delta_frob_norm(self, *, use_slow: bool = True) -> float:
        """Exact Frobenius norm ||Delta W||_F via O(r^2 d) trace identity tr((B^T B)(A A^T))."""
        la = self.slow_lora_a if use_slow else self.lora_a
        lb = self.slow_lora_b if use_slow else self.lora_b
        tm = self.slow_time_mlp if use_slow else self.time_mlp
        sq_sum = 0.0
        for key in la:
            a = la[key].float()
            b = lb[key].float()
            btb = b.T @ b
            aat = a @ a.T
            sq_sum += float(torch.sum(btb * aat).item()) * (self.scale * self.scale)
        out_lin = tm[2]
        assert isinstance(out_lin, nn.Linear)
        te_w = out_lin.weight.float()
        sq_sum += float(torch.sum(te_w * te_w).item())
        return math.sqrt(max(0.0, sq_sum))

    @torch.no_grad()
    def frob_inner_product(self, other: OmiLoRAAdapter) -> float:
        """Exact Frobenius inner product <Delta W_1, Delta W_2>_F over serving slow weights."""
        acc = 0.0
        for key in self.slow_lora_a:
            if key not in other.slow_lora_a:
                continue
            a1, b1 = self.slow_lora_a[key].float(), self.slow_lora_b[key].float()
            a2, b2 = other.slow_lora_a[key].float(), other.slow_lora_b[key].float()
            if a1.shape != a2.shape or b1.shape != b2.shape:
                continue
            b1tb2 = b1.T @ b2
            a2a1t = a2 @ a1.T
            acc += float(torch.sum(b1tb2 * a2a1t.T).item()) * (self.scale * other.scale)
        lin_self = self.slow_time_mlp[2]
        lin_other = other.slow_time_mlp[2]
        assert isinstance(lin_self, nn.Linear) and isinstance(lin_other, nn.Linear)
        if lin_self.weight.shape == lin_other.weight.shape:
            acc += float(torch.sum(lin_self.weight.float() * lin_other.weight.float()).item())
        return acc

    def export_state(self) -> dict[str, Any]:
        return {
            "kind": "hf_lora_adapter",
            "model_id": self.model_id,
            "d_model": int(self.d_model),
            "rank": int(self.rank),
            "ema_tau_sec": float(self.ema_tau_sec),
            "lora_a": {k: v.detach().cpu().to(torch.float16) for k, v in self.lora_a.items()},
            "lora_b": {k: v.detach().cpu().to(torch.float16) for k, v in self.lora_b.items()},
            "time_mlp": {k: v.detach().cpu() for k, v in self.time_mlp.state_dict().items()},
            "slow_lora_a": {k: v.detach().cpu().to(torch.float16) for k, v in self.slow_lora_a.items()},
            "slow_lora_b": {k: v.detach().cpu().to(torch.float16) for k, v in self.slow_lora_b.items()},
            "slow_time_mlp": {k: v.detach().cpu() for k, v in self.slow_time_mlp.state_dict().items()},
            "delta_norm": round(self.delta_frob_norm(), 5),
            "n_params": int(self.n_params),
            "kl_gamma": float(self.kl_gamma),
            "kl_last": float(self.kl_last),
            "updates": int(self.updates),
        }

    def load_state(self, state: dict[str, Any]) -> bool:
        """Shape- and model-safe restore of Fast/Slow LoRA and continuous time embedding weights."""
        if not isinstance(state, dict) or not state:
            return False
        if state.get("kind") and state.get("kind") != "hf_lora_adapter":
            return False
        if state.get("model_id") and self.model_id and str(state["model_id"]) != self.model_id:
            return False
        if state.get("d_model") and int(state["d_model"]) != self.d_model:
            return False

        lora_a_in = state.get("lora_a") or {}
        lora_b_in = state.get("lora_b") or {}
        slow_a_in = state.get("slow_lora_a") or {}
        slow_b_in = state.get("slow_lora_b") or {}
        if not lora_a_in or not lora_b_in or not slow_a_in or not slow_b_in:
            return False

        # Pre-validate all overlapping tensor shapes before mutating any weights
        matched = 0
        for k, param in self.lora_a.items():
            if k in lora_a_in:
                if tuple(lora_a_in[k].shape) != tuple(param.shape):
                    return False
                matched += 1
        for k, param in self.lora_b.items():
            if k in lora_b_in and tuple(lora_b_in[k].shape) != tuple(param.shape):
                return False
        if matched == 0:
            return False

        tm_in = state.get("time_mlp") or {}
        if tm_in:
            cur_tm = self.time_mlp.state_dict()
            for k, v in cur_tm.items():
                if k not in tm_in or tuple(tm_in[k].shape) != tuple(v.shape):
                    return False

        slow_tm_in = state.get("slow_time_mlp") or {}
        with torch.no_grad():
            for k, t in lora_a_in.items():
                if k in self.lora_a:
                    self.lora_a[k].copy_(t.to(device=self.lora_a[k].device, dtype=torch.float32))
            for k, t in lora_b_in.items():
                if k in self.lora_b:
                    self.lora_b[k].copy_(t.to(device=self.lora_b[k].device, dtype=torch.float32))
            for k, t in slow_a_in.items():
                if k in self.slow_lora_a and tuple(t.shape) == tuple(self.slow_lora_a[k].shape):
                    self.slow_lora_a[k].copy_(t.to(device=self.slow_lora_a[k].device, dtype=torch.float32))
            for k, t in slow_b_in.items():
                if k in self.slow_lora_b and tuple(t.shape) == tuple(self.slow_lora_b[k].shape):
                    self.slow_lora_b[k].copy_(t.to(device=self.slow_lora_b[k].device, dtype=torch.float32))
            if tm_in:
                dev_tm = self.time_mlp[0].weight.device
                self.time_mlp.load_state_dict({k: v.to(device=dev_tm, dtype=torch.float32) for k, v in tm_in.items()})
            if slow_tm_in:
                dev_stm = self.slow_time_mlp[0].weight.device
                cur_stm = self.slow_time_mlp.state_dict()
                if all(k in slow_tm_in and tuple(slow_tm_in[k].shape) == tuple(v.shape) for k, v in cur_stm.items()):
                    self.slow_time_mlp.load_state_dict({k: v.to(device=dev_stm, dtype=torch.float32) for k, v in slow_tm_in.items()})
        self.kl_gamma = float(state.get("kl_gamma", self.kl_gamma))
        self.kl_last = float(state.get("kl_last", 0.0))
        self.updates = int(state.get("updates", 0))
        return True


class HFOpenSubstrate(WorldNormSubstrate):
    """Unified open-weights World Model + per-agent zero-init Fast/Slow EMA LoRA & continuous time embedding."""

    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
        *,
        name: str = "hf_instruct",
        is_base_model: bool = False,
        device: str = "auto",
        lora_rank: int = 4,
        lora_top_k_layers: int = 6,
        lora_alpha: float = 8.0,
        lora_lr: float = 2.0e-3,
        lora_weight_decay: float = 1.0e-2,
        kl_target: float = 0.05,
        kl_init_gamma: float = 0.25,
        ema_tau_sec: float = 45.0,
        seed: int = 42,
    ) -> None:
        self.name = name
        self.tier = "whitebox"
        self.model_id = model_id
        self.is_base_model = bool(is_base_model)
        self.device_pref = str(device or "auto").strip().lower()
        self.lora_rank = max(1, int(lora_rank))
        self.lora_top_k_layers = max(1, int(lora_top_k_layers))
        self.lora_alpha = float(lora_alpha)
        self.lora_lr = float(lora_lr)
        self.lora_weight_decay = float(lora_weight_decay)
        self.kl_target = float(kl_target)
        self.kl_init_gamma = float(kl_init_gamma)
        self.ema_tau_sec = max(1.0, float(ema_tau_sec))
        self.seed = int(seed)
        self.nominal_cost = 0.09
        self._infer_lock = threading.RLock()

        self._loaded = False
        self.device, self.model_dtype = self._resolve_device_and_dtype()
        self.tokenizer: Any = None
        self.model: Any = None
        self.n_params: int = 135_000_000
        self._d_model: int = 576
        self._start_layer: int = 24
        self._proj_specs: list[tuple[int, str, int, int]] = []
        self._adapters: dict[str, OmiLoRAAdapter] = {}
        self._pending_adapter_states: dict[str, dict[str, Any]] = {}
        self._last_world_cache: tuple[str, torch.Tensor, int, torch.Tensor] | None = None
        self._last_prompt_truncated: bool = False
        self._gen_prompt_suffix: str = ""

    @property
    def hidden_size(self) -> int:
        return int(self._d_model)

    def _resolve_device_and_dtype(self) -> tuple[torch.device, torch.dtype]:
        pref = self.device_pref
        if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
            dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return torch.device("cuda"), dt
        if pref == "mps" or (pref == "auto" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return torch.device("mps"), torch.float32
        return torch.device("cpu"), torch.float32

    def _get_transformer_layers(self) -> Any:
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h
        return None

    def _get_attn_module(self, layer: Any) -> Any:
        if hasattr(layer, "self_attn"):
            return layer.self_attn
        if hasattr(layer, "attn"):
            return layer.attn
        return None

    @staticmethod
    def _strip_system_headers(rendered: str) -> str:
        out = rendered
        for pat in _SYSTEM_STRIP_PATTERNS:
            out = pat.sub("", out)
        return out

    def _probe_template_suffix(self) -> str:
        """Detect exact model-specific assistant generation prefix without hardcoding ChatML."""
        if not self._use_chat_template():
            return "Omi:"
        try:
            probe = [{"role": "user", "content": "__OMI_PROBE__"}]
            no_gen = self._strip_system_headers(str(self.tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=False)))
            with_gen = self._strip_system_headers(str(self.tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)))
            if with_gen.startswith(no_gen) and len(with_gen) > len(no_gen):
                return with_gen[len(no_gen) :]
        except Exception:
            pass
        return "<|im_start|>assistant\n"

    def _ensure_loaded(self) -> None:
        with self._infer_lock:
            if self._loaded:
                return
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.device, self.model_dtype = self._resolve_device_and_dtype()
            tok = AutoTokenizer.from_pretrained(self.model_id)
            if tok is not None and getattr(tok, "pad_token_id", None) is None:
                tok.pad_token_id = getattr(tok, "eos_token_id", None)
            self.tokenizer = tok
            try:
                self.model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=self.model_dtype)
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=self.model_dtype)
            self.model.to(self.device)
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad_(False)

            self.n_params = sum(p.numel() for p in self.model.parameters())
            self._d_model = int(getattr(self.model.config, "hidden_size", getattr(self.model.config, "n_embd", 576)))

            layers = self._get_transformer_layers()
            n_layers = len(layers) if layers is not None else 0
            k_top = min(self.lora_top_k_layers, max(1, n_layers - 1)) if n_layers >= 2 else n_layers
            self._start_layer = max(1, n_layers - k_top) if n_layers >= 2 else 0

            specs: list[tuple[int, str, int, int]] = []
            if layers is not None:
                for li in range(self._start_layer, n_layers):
                    attn = self._get_attn_module(layers[li])
                    if attn is None:
                        continue
                    for pname in ("q_proj", "v_proj", "o_proj", "qkv_proj", "c_attn", "c_proj"):
                        mod = getattr(attn, pname, None)
                        if isinstance(mod, nn.Linear):
                            specs.append((li, pname, int(mod.in_features), int(mod.out_features)))
            self._proj_specs = specs
            self._loaded = True
            self._gen_prompt_suffix = self._probe_template_suffix()

            for nid, st in list(self._pending_adapter_states.items()):
                self._get_adapter(nid).load_state(st)
            self._pending_adapter_states.clear()

    def _get_adapter(self, node_id: str = "default") -> OmiLoRAAdapter:
        self._ensure_loaded()
        key = str(node_id or "default")
        ad = self._adapters.get(key)
        if ad is None:
            node_seed = self.seed + sum((i + 1) * ord(ch) for i, ch in enumerate(key)) % 9973
            # Width-invariant LR scaling (F6): exact 1.0x at 135M (d=576), ~0.47x at 4B (d=2560)
            eff_lr = float(self.lora_lr) * math.sqrt(576.0 / max(64.0, float(self._d_model)))
            ad = OmiLoRAAdapter(
                self._proj_specs,
                self._d_model,
                model_id=self.model_id,
                rank=self.lora_rank,
                alpha=self.lora_alpha,
                lr=eff_lr,
                weight_decay=self.lora_weight_decay,
                kl_init_gamma=self.kl_init_gamma,
                ema_tau_sec=self.ema_tau_sec,
                seed=node_seed,
                device=self.device,
            )
            self._adapters[key] = ad
        return ad

    @contextmanager
    def _activate_adapter(
        self,
        node_id: str,
        *,
        dt_peer_sec: float,
        dt_omi_sec: float,
        detach_boundary: bool = False,
        use_slow: bool = True,
    ) -> Generator[OmiLoRAAdapter, None, None]:
        """Thread-safe context manager attaching per-agent top-K LoRA + continuous time embedding hooks."""
        adapter = self._get_adapter(node_id)
        layers = self._get_transformer_layers()
        handles: list[Any] = []
        dt_feat = _time_feature_tensor(dt_peer_sec, dt_omi_sec, self.device)
        tm = adapter.slow_time_mlp if use_slow else adapter.time_mlp
        la_map = adapter.slow_lora_a if use_slow else adapter.lora_a
        lb_map = adapter.slow_lora_b if use_slow else adapter.lora_b

        if layers is not None and len(layers) > 0:
            boundary_idx = max(0, self._start_layer - 1)

            def _boundary_hook(_mod: Any, _ins: Any, out: Any) -> Any:
                te = tm(dt_feat).view(1, 1, -1)
                if isinstance(out, tuple):
                    h0 = out[0].detach() if detach_boundary else out[0]
                    return (h0 + te.to(dtype=h0.dtype, device=h0.device), *out[1:])
                h0 = out.detach() if detach_boundary else out
                return h0 + te.to(dtype=h0.dtype, device=h0.device)

            handles.append(layers[boundary_idx].register_forward_hook(_boundary_hook))

            scale = adapter.scale
            for li, pname, _, _ in adapter.proj_specs:
                attn = self._get_attn_module(layers[li])
                mod = getattr(attn, pname, None)
                if mod is None:
                    continue
                k = f"l{li}_{pname}"
                a_p = la_map[k]
                b_p = lb_map[k]

                def _make_lora_hook(a_param: torch.Tensor = a_p, b_param: torch.Tensor = b_p, sc: float = scale) -> Any:
                    def _lora_hook(_m: Any, ins: Any, out: Any) -> Any:
                        x = ins[0]
                        delta = F.linear(F.linear(x.float(), a_param), b_param) * sc
                        return out + delta.to(dtype=out.dtype, device=out.device)

                    return _lora_hook

                handles.append(mod.register_forward_hook(_make_lora_hook()))

        try:
            yield adapter
        finally:
            for h in handles:
                h.remove()

    def _use_chat_template(self) -> bool:
        return (not self.is_base_model) and bool(getattr(self.tokenizer, "chat_template", None))

    def _build_messages(
        self,
        context: list[dict[str, Any]],
        *,
        retrieved_memories: list[str] | None = None,
    ) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        clean_mems = [m.strip() for m in (retrieved_memories or []) if m and m.strip()]
        if clean_mems:
            msgs.append({"role": "user", "content": "\n".join(clean_mems)})
        for turn in context:
            sender = str(turn.get("sender", "You")).strip() or "You"
            role = "assistant" if sender == "omi" else "user"
            txt = str(turn.get("text", "")).strip()
            if not txt:
                continue
            content = txt if sender in ("omi", "You", "User") else f"[{sender}]: {txt}"
            if msgs and msgs[-1]["role"] == role:
                msgs[-1]["content"] += "\n" + content
            else:
                msgs.append({"role": role, "content": content})
        return msgs

    def _format_context(
        self,
        context: list[dict[str, Any]],
        *,
        add_gen_prompt: bool = False,
        retrieved_memories: list[str] | None = None,
    ) -> str:
        """Template-agnostic zero-persona formatting preserving speaker tags and optional retrieved memories."""
        if self._use_chat_template():
            msgs = self._build_messages(context, retrieved_memories=retrieved_memories)
            if not msgs:
                return self._gen_prompt_suffix if add_gen_prompt else ""
            if add_gen_prompt and msgs[-1]["role"] == "assistant":
                rendered = str(self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
                return self._strip_system_headers(rendered) + self._gen_prompt_suffix
            rendered = str(self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen_prompt))
            return self._strip_system_headers(rendered)

        lines: list[str] = [m.strip() for m in (retrieved_memories or []) if m and m.strip()]
        for turn in context:
            who = "Omi" if turn.get("sender") == "omi" else str(turn.get("sender", "User"))
            txt = str(turn.get("text", "")).strip()
            if txt:
                lines.append(f"{who}: {txt}")
        if add_gen_prompt:
            lines.append("Omi:")
        return "\n".join(lines) if lines else "Omi:"

    def _unit_vec(self, h_vec: torch.Tensor) -> np.ndarray:
        v = h_vec.detach().float()
        nrm = float(torch.linalg.norm(v).item())
        if nrm > 1e-6:
            v = v / nrm
        return v.cpu().numpy().astype(np.float32)

    def _make_cost(self, t0: float, tok_in: int, tok_out: int, *, extra_flops_m: float = 0.0) -> MetabolicCost:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        flops_m = (2.0 * self.n_params * max(1, tok_in + tok_out)) / 1e6 + float(extra_flops_m)
        # Standardized per-model token work so energy reservoir and beta scale consistently from 135M to 8B+
        c_scalar = 0.00012 * float(tok_in) + 0.0012 * float(tok_out) + 0.0005 * (dt_ms / 1000.0)
        return MetabolicCost(
            substrate=self.name,
            latency_ms=dt_ms,
            tokens_in=int(tok_in),
            tokens_out=int(tok_out),
            flops_m=flops_m,
            c_scalar=float(max(1e-4, c_scalar)),
        )

    def _tokenize_turn(
        self,
        text: str,
        context: list[dict[str, Any]],
        *,
        retrieved_memories: list[str] | None = None,
        sender: str = "You",
    ) -> tuple[torch.Tensor, int]:
        """Template-agnostic tokenization returning (input_ids [1, L], target_start_index).

        Preserves retrieved_memories when context exceeds max_total by dropping oldest context turns first.
        """
        clean_txt = (text or "").strip() or "."
        clean_mems = [m.strip() for m in (retrieved_memories or []) if m and m.strip()]
        marker = "__OMI_TARGET_SPLIT__"
        max_total = 384

        def _render_pair(ctx_slice: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
            if self._use_chat_template():
                ctx_probe = [*ctx_slice, {"sender": sender, "text": marker}]
                rendered = self._format_context(ctx_probe, add_gen_prompt=False, retrieved_memories=clean_mems)
                idx = rendered.rfind(marker)
                if idx >= 0:
                    prefix = rendered[:idx]
                    full = prefix + clean_txt
                else:
                    prefix = self._format_context(ctx_slice, add_gen_prompt=False, retrieved_memories=clean_mems)
                    full = prefix + clean_txt
            else:
                prefix_base = self._format_context(ctx_slice, add_gen_prompt=False, retrieved_memories=clean_mems)
                who = "Omi" if sender == "omi" else sender
                sep = f"\n{who}: " if prefix_base else f"{who}: "
                prefix = prefix_base + sep
                full = prefix + clean_txt
            p_t = list(self.tokenizer(prefix, add_special_tokens=True)["input_ids"])
            f_t = list(self.tokenizer(full, add_special_tokens=True)["input_ids"])
            return p_t, f_t

        p_toks, f_toks = _render_pair(context)
        if clean_mems and len(f_toks) > max_total and context:
            # Drop oldest conversation turns first so retrieved_memories are never amputated by left-truncation
            for drop_i in range(1, len(context) + 1):
                p_try, f_try = _render_pair(context[drop_i:])
                if len(f_try) <= max_total or drop_i == len(context):
                    p_toks, f_toks = p_try, f_try
                    break

        lim = min(len(p_toks), len(f_toks))
        lcp = 0
        while lcp < lim and p_toks[lcp] == f_toks[lcp]:
            lcp += 1
        if len(f_toks) > max_total:
            shift = len(f_toks) - max_total
            f_toks = f_toks[shift:]
            lcp -= shift
        n_full = len(f_toks)
        start = max(1, min(lcp, max(1, n_full - 1)))
        f_ids = torch.tensor([f_toks], dtype=torch.long, device=self.device)
        return f_ids, start

    def _safe_adapter_step(self, ad: OmiLoRAAdapter, loss: torch.Tensor, max_grad_norm: float) -> bool:
        """NaN/Inf-safe backward + optimizer step with fp16 gradient scaling on CUDA float16 (e.g. Colab T4)."""
        if not bool(torch.isfinite(loss).all().item()):
            ad.optimizer.zero_grad(set_to_none=True)
            return False
        use_fp16_scale = (self.device.type == "cuda") and (self.model_dtype == torch.float16)
        grad_scale = 256.0 if use_fp16_scale else 1.0
        (loss * grad_scale).backward()
        grads = [p.grad for p in ad.parameters() if p.grad is not None]
        if use_fp16_scale:
            inv_scale = 1.0 / grad_scale
            for g in grads:
                g.mul_(inv_scale)
        for g in grads:
            if not bool(torch.isfinite(g).all().item()):
                ad.optimizer.zero_grad(set_to_none=True)
                return False
        nn.utils.clip_grad_norm_(ad.parameters(), max_grad_norm)
        ad.optimizer.step()
        return True

    @torch.no_grad()
    def score_turn(
        self,
        text: str,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        node_id: str = "default",
        retrieved_memories: list[str] | None = None,
        sender: str = "You",
    ) -> TurnScore:
        """Strictly prequential 3-distribution scoring BEFORE updating Delta_psi.

        (3) P_world(a_k | a_<k)                          — counterfactual world without Omi (MI baseline)
        (2) P_world(a_k | a_<k, b_<k)                    — same-context frozen anchor (for KL & i_speech)
        (1) Q_omi(a_k | a_<k, b_<k, D_i, Delta_psi, dt)  — full adapted Omi model
        """
        self._ensure_loaded()
        t0 = time.perf_counter()

        with self._infer_lock:
            peer_only_ctx = [tr for tr in context if str(tr.get("sender", "")) != "omi"]
            has_omi_ctx = len(peer_only_ctx) != len(context)
            clean_mems = [m.strip() for m in (retrieved_memories or []) if m and m.strip()]

            # (3) Counterfactual P_world(a_k | a_<k) — never sees Omi's turns or private memory bank
            f_ids_w, start_w = self._tokenize_turn(text, peer_only_ctx, retrieved_memories=None, sender=sender)
            n_full_w = int(f_ids_w.shape[1])
            target_w = f_ids_w[0, start_w:]
            out_w = self.model(input_ids=f_ids_w, use_cache=False, output_hidden_states=False)
            pred_w = out_w.logits[0, start_w - 1 : n_full_w - 1].float()
            log_p_world = F.log_softmax(pred_w, dim=-1)
            tok_lp_w = log_p_world.gather(-1, target_w.unsqueeze(-1)).squeeze(-1)
            world_lp = float(tok_lp_w.mean().item()) if target_w.numel() > 0 else -4.0

            # (2) Same-context KL anchor P_world(a_k | a_<k, b_<k) — identical to (3) when Omi hasn't spoken!
            tokens_in_total = n_full_w
            if has_omi_ctx:
                f_ids_same, start_same = self._tokenize_turn(text, context, retrieved_memories=None, sender=sender)
                n_full_same = int(f_ids_same.shape[1])
                target_same = f_ids_same[0, start_same:]
                out_same = self.model(input_ids=f_ids_same, use_cache=False, output_hidden_states=False)
                pred_same = out_same.logits[0, start_same - 1 : n_full_same - 1].float()
                log_p_same = F.log_softmax(pred_same, dim=-1)
                tok_lp_same = log_p_same.gather(-1, target_same.unsqueeze(-1)).squeeze(-1)
                same_lp = float(tok_lp_same.mean().item()) if target_same.numel() > 0 else world_lp
                tokens_in_total += n_full_same
            else:
                f_ids_same, start_same, log_p_same, same_lp = f_ids_w, start_w, log_p_world, world_lp

            # Cache same-context distribution (2) strictly for learn_read_step's KL trust region
            cache_key = self._make_cache_key(text, context, sender=sender)
            self._last_world_cache = (cache_key, f_ids_same.detach(), int(start_same), log_p_same.detach())

            # (1) Adapted Q_omi(a_k | a_<k, b_<k, D_i, Delta_psi, dt)
            if clean_mems:
                f_ids_q, start_q = self._tokenize_turn(text, context, retrieved_memories=clean_mems, sender=sender)
            else:
                f_ids_q, start_q = f_ids_same, start_same
            n_full_q = int(f_ids_q.shape[1])
            target_q = f_ids_q[0, start_q:]
            tokens_in_total += n_full_q

            with self._activate_adapter(node_id, dt_peer_sec=dt_peer_sec, dt_omi_sec=dt_omi_sec, detach_boundary=False):
                out_q = self.model(input_ids=f_ids_q, use_cache=False, output_hidden_states=True)
            pred_q = out_q.logits[0, start_q - 1 : n_full_q - 1].float()
            log_q_dist = F.log_softmax(pred_q, dim=-1)
            tok_lp_q = log_q_dist.gather(-1, target_q.unsqueeze(-1)).squeeze(-1)
            omi_lp = float(tok_lp_q.mean().item()) if target_q.numel() > 0 else same_lp

            # Same-context symmetric KL D_KL_sym((1) || (2))
            if log_q_dist.shape == log_p_same.shape and log_q_dist.numel() > 0:
                p_same = log_p_same.exp()
                p_q = log_q_dist.exp()
                kl_qp = float((p_q * (log_q_dist - log_p_same)).sum(dim=-1).mean().item())
                kl_pq = float((p_same * (log_p_same - log_q_dist)).sum(dim=-1).mean().item())
                kl_val = max(0.0, 0.5 * (kl_qp + kl_pq))
            else:
                kl_val = 0.0

            h_span = (
                out_q.hidden_states[-1][0, start_q:].mean(dim=0)
                if target_q.numel() > 0
                else out_q.hidden_states[-1][0].mean(dim=0)
            )
            h_ctx = self._unit_vec(h_span)

        i_speech = float(np.clip(same_lp - world_lp, -3.0, 3.0))
        i_adapt = float(np.clip(omi_lp - same_lp, -3.0, 3.0))
        i_space = float(np.clip(omi_lp - world_lp, -3.0, 3.0))
        cost = self._make_cost(t0, tok_in=tokens_in_total, tok_out=0)
        return TurnScore(
            world_log_prob=world_lp,
            omi_log_prob=omi_lp,
            i_space=i_space,
            kl_div=kl_val,
            h_ctx=h_ctx,
            world_entropy_cap=max(0.0, -world_lp),
            n_target_tokens=int(target_q.numel()),
            cost=cost,
            i_speech=i_speech,
            i_adapt=i_adapt,
        )

    @staticmethod
    def _make_cache_key(text: str, context: list[dict[str, Any]], *, sender: str = "You") -> str:
        ctx_sig = "\x1e".join(f"{t.get('sender', '')}:{t.get('text', '')}" for t in context)
        return f"{sender}\x1d{ctx_sig}\x1f{text.strip()}"

    def learn_read_step(
        self,
        text: str,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        node_id: str = "default",
        steps: int = 1,
        ema_dt_sec: float | None = None,
        sender: str = "You",
    ) -> dict[str, float]:
        """Online KL-anchored adaptation of Delta_psi[node_id]: token NLL + same-context KL + weight decay."""
        self._ensure_loaded()
        with self._infer_lock:
            cache_key = self._make_cache_key(text, context, sender=sender)
            if self._last_world_cache is not None and self._last_world_cache[0] == cache_key:
                _, f_ids, start, log_p_dist = self._last_world_cache
            else:
                f_ids, start = self._tokenize_turn(text, context, retrieved_memories=None, sender=sender)
                with torch.no_grad():
                    out_p = self.model(input_ids=f_ids, use_cache=False, output_hidden_states=False)
                    pred_p = out_p.logits[0, start - 1 : f_ids.shape[1] - 1].float()
                    log_p_dist = F.log_softmax(pred_p, dim=-1).detach()

            n_full = int(f_ids.shape[1])
            target = f_ids[0, start:]
            if target.numel() == 0:
                ad = self._get_adapter(node_id)
                return {"loss": 0.0, "kl": ad.kl_last, "gamma": ad.kl_gamma, "delta_norm": ad.delta_frob_norm(), "mflops": 0.0, "update_cost": 0.0}

            p_p = log_p_dist.exp()
            loss_val = 0.0
            kl_val = 0.0
            n_steps = max(1, int(steps))
            ad = self._get_adapter(node_id)
            any_stepped = False

            for _ in range(n_steps):
                ad.optimizer.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    with self._activate_adapter(
                        node_id, dt_peer_sec=dt_peer_sec, dt_omi_sec=dt_omi_sec, detach_boundary=True, use_slow=False
                    ):
                        out_q = self.model(input_ids=f_ids, use_cache=False, output_hidden_states=False)
                    pred_q = out_q.logits[0, start - 1 : n_full - 1].float()
                    log_q_dist = F.log_softmax(pred_q, dim=-1)
                    nll = F.nll_loss(log_q_dist, target)

                    p_q = log_q_dist.exp()
                    kl_qp = (p_q * (log_q_dist - log_p_dist)).sum(dim=-1).mean()
                    kl_pq = (p_p * (log_p_dist - log_q_dist)).sum(dim=-1).mean()
                    kl_sym = 0.5 * (kl_qp + kl_pq)

                    loss = nll + float(ad.kl_gamma) * kl_sym
                    stepped = self._safe_adapter_step(ad, loss, 0.8)

                if stepped:
                    any_stepped = True
                    loss_val = float(loss.item())
                    kl_val = float(max(0.0, kl_sym.item()))
                    ad.kl_last = kl_val
                    ad.updates += 1

                    if self.kl_init_gamma > 0.0:
                        if kl_val > 1.5 * self.kl_target:
                            ad.kl_gamma = min(3.0, ad.kl_gamma * 1.25)
                        elif kl_val < 0.5 * self.kl_target:
                            ad.kl_gamma = max(0.02, ad.kl_gamma * 0.92)

            if any_stepped:
                eff_ema_dt = float(ema_dt_sec) if ema_dt_sec is not None else float(dt_peer_sec)
                ad.consolidate_ema(eff_ema_dt)

            top_k_frac = float(max(1, self.lora_top_k_layers)) / float(max(1, len(self._get_transformer_layers() or [1])))
            mflops = float(n_steps) * (6.0 * self.n_params * top_k_frac * n_full) / 1e6
            update_cost = float(n_steps) * (3.0 * top_k_frac) * (0.00012 * float(n_full))
            return {
                "loss": loss_val,
                "kl": kl_val,
                "gamma": float(ad.kl_gamma),
                "delta_norm": ad.delta_frob_norm(),
                "mflops": mflops,
                "update_cost": update_cost,
            }

    def learn_speak_pg_step(
        self,
        reply_text: str,
        context: list[dict[str, Any]],
        advantage: float,
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        node_id: str = "default",
    ) -> dict[str, float]:
        """Bounded KL-anchored token-level advantage update on Omi's own generated reply."""
        self._ensure_loaded()
        w_adv = float(math.tanh(float(advantage)))
        if abs(w_adv) < 1e-3 or not (reply_text or "").strip():
            return {"loss": 0.0, "kl": 0.0, "mflops": 0.0, "update_cost": 0.0}

        with self._infer_lock:
            f_ids, start = self._tokenize_turn(reply_text, context, retrieved_memories=None, sender="omi")
            n_full = int(f_ids.shape[1])
            target = f_ids[0, start:]
            if target.numel() == 0:
                return {"loss": 0.0, "kl": 0.0, "mflops": 0.0, "update_cost": 0.0}

            with torch.no_grad():
                out_p = self.model(input_ids=f_ids, use_cache=False, output_hidden_states=False)
                pred_p = out_p.logits[0, start - 1 : n_full - 1].float()
                log_p_dist = F.log_softmax(pred_p, dim=-1).detach()
                p_p = log_p_dist.exp()

            ad = self._get_adapter(node_id)
            ad.optimizer.zero_grad(set_to_none=True)
            with torch.enable_grad():
                with self._activate_adapter(
                    node_id, dt_peer_sec=dt_peer_sec, dt_omi_sec=dt_omi_sec, detach_boundary=True, use_slow=False
                ):
                    out_q = self.model(input_ids=f_ids, use_cache=False, output_hidden_states=False)
                pred_q = out_q.logits[0, start - 1 : n_full - 1].float()
                log_q_dist = F.log_softmax(pred_q, dim=-1)
                tok_lp_q = log_q_dist.gather(-1, target.unsqueeze(-1)).squeeze(-1).mean()
                p_q = log_q_dist.exp()
                kl_sym = 0.5 * (
                    (p_q * (log_q_dist - log_p_dist)).sum(dim=-1).mean()
                    + (p_p * (log_p_dist - log_q_dist)).sum(dim=-1).mean()
                )
                loss = -0.20 * w_adv * tok_lp_q + max(0.25, float(ad.kl_gamma)) * kl_sym
                stepped = self._safe_adapter_step(ad, loss, 0.4)

            kl_pg = float(max(0.0, kl_sym.item())) if stepped else ad.kl_last
            if stepped:
                ad.consolidate_ema(dt_peer_sec)
                ad.kl_last = kl_pg
                ad.updates += 1
            top_k_frac = float(max(1, self.lora_top_k_layers)) / float(max(1, len(self._get_transformer_layers() or [1])))
            mflops = (6.0 * self.n_params * top_k_frac * n_full) / 1e6
            update_cost = (3.0 * top_k_frac) * (0.00012 * float(n_full))
            return {"loss": float(loss.item()) if stepped else 0.0, "kl": kl_pg, "mflops": mflops, "update_cost": update_cost}

    def _encode_prompt_left(self, prompt: str, *, max_length: int) -> dict[str, torch.Tensor]:
        """Tokenize and left-truncate to keep the most recent turns and assistant generation prefix intact."""
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=False)
        lim = max(16, int(max_length))
        out: dict[str, torch.Tensor] = {}
        truncated = False
        for k, v in enc.items():
            if isinstance(v, torch.Tensor):
                if v.dim() >= 2 and v.shape[-1] > lim:
                    truncated = True
                    out[k] = v[:, -lim:].to(self.device)
                else:
                    out[k] = v.to(self.device)
        self._last_prompt_truncated = truncated
        return out

    def _encode_context_prompt(
        self,
        context: list[dict[str, Any]],
        *,
        add_gen_prompt: bool,
        retrieved_memories: list[str] | None,
        max_length: int,
    ) -> dict[str, torch.Tensor]:
        """Encode context + retrieved memories within max_length without amputating retrieved memories."""
        clean_mems = [m.strip() for m in (retrieved_memories or []) if m and m.strip()]
        prompt = self._format_context(context, add_gen_prompt=add_gen_prompt, retrieved_memories=clean_mems)
        lim = max(16, int(max_length))
        if not clean_mems or not context:
            return self._encode_prompt_left(prompt, max_length=lim)

        enc = self.tokenizer(prompt, return_tensors="pt", truncation=False)
        ids = enc.get("input_ids")
        if not (isinstance(ids, torch.Tensor) and ids.dim() >= 2 and ids.shape[-1] > lim):
            self._last_prompt_truncated = False
            return {k: v.to(self.device) for k, v in enc.items() if isinstance(v, torch.Tensor)}

        # Prompt exceeds limit: drop oldest context turns first (keeping at least the latest turn when feasible)
        for drop_i in range(1, len(context)):
            p_try = self._format_context(context[drop_i:], add_gen_prompt=add_gen_prompt, retrieved_memories=clean_mems)
            enc_try = self.tokenizer(p_try, return_tensors="pt", truncation=False)
            ids_try = enc_try.get("input_ids")
            if isinstance(ids_try, torch.Tensor) and ids_try.dim() >= 2 and ids_try.shape[-1] <= lim:
                self._last_prompt_truncated = True
                return {k: v.to(self.device) for k, v in enc_try.items() if isinstance(v, torch.Tensor)}

        # Even latest single turn + memories exceeds lim: keep capped memory prefix + tail of latest turn
        mem_prompt = self._format_context([], add_gen_prompt=False, retrieved_memories=clean_mems)
        tail_prompt = self._format_context(context[-1:], add_gen_prompt=add_gen_prompt, retrieved_memories=None)
        mem_enc = self.tokenizer(mem_prompt, return_tensors="pt", truncation=False)
        tail_enc = self.tokenizer(tail_prompt, return_tensors="pt", truncation=False)
        mem_ids = mem_enc.get("input_ids")
        tail_ids = tail_enc.get("input_ids")
        if isinstance(mem_ids, torch.Tensor) and isinstance(tail_ids, torch.Tensor) and mem_ids.dim() >= 2 and tail_ids.dim() >= 2:
            mem_cap = min(int(mem_ids.shape[-1]), max(16, lim // 3))
            tail_cap = max(8, lim - mem_cap)
            comb_ids = torch.cat([mem_ids[:, :mem_cap], tail_ids[:, -tail_cap:]], dim=-1).to(self.device)
            self._last_prompt_truncated = True
            return {"input_ids": comb_ids, "attention_mask": torch.ones_like(comb_ids)}
        return self._encode_prompt_left(prompt, max_length=lim)

    @torch.no_grad()
    def encode_context(
        self,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        node_id: str = "default",
        retrieved_memories: list[str] | None = None,
    ) -> np.ndarray:
        """Refresh contextual hidden state h_ctx after consolidation or model swap."""
        self._ensure_loaded()
        with self._infer_lock:
            prompt = self._format_context(context, add_gen_prompt=False, retrieved_memories=retrieved_memories)
            if not prompt.strip():
                return np.zeros(self._d_model, dtype=np.float32)
            inp = self._encode_context_prompt(
                context, add_gen_prompt=False, retrieved_memories=retrieved_memories, max_length=320
            )
            with self._activate_adapter(node_id, dt_peer_sec=dt_peer_sec, dt_omi_sec=dt_omi_sec, detach_boundary=False):
                out = self.model(**inp, use_cache=False, output_hidden_states=True)
            h_last = out.hidden_states[-1][0, -min(16, out.hidden_states[-1].shape[1]) :].mean(dim=0)
            return self._unit_vec(h_last)

    @torch.no_grad()
    def generate(
        self,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        max_new_tokens: int = 64,
        node_id: str = "default",
        retrieved_memories: list[str] | None = None,
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        """Generate outward speech directly from adapted Q_omi[node_id]."""
        self._ensure_loaded()
        t0 = time.perf_counter()

        used_ctx = list(context) if context else []
        tok_cap = max(8, int(max_new_tokens))

        with self._infer_lock:
            inp = self._encode_context_prompt(
                used_ctx, add_gen_prompt=True, retrieved_memories=retrieved_memories, max_length=512
            )
            prompt_truncated = bool(getattr(self, "_last_prompt_truncated", False))
            n_in = int(inp["input_ids"].shape[1])

            gen_eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
            eos_id = gen_eos if gen_eos is not None else self.tokenizer.eos_token_id
            with self._activate_adapter(node_id, dt_peer_sec=dt_peer_sec, dt_omi_sec=dt_omi_sec, detach_boundary=False) as ad:
                gen_ids = self.model.generate(
                    **inp,
                    max_new_tokens=tok_cap,
                    do_sample=True,
                    temperature=0.80,
                    top_p=0.92,
                    repetition_penalty=1.12,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=eos_id,
                )
                delta_norm = ad.delta_frob_norm()
                out_h = self.model(input_ids=gen_ids[:, -min(256, gen_ids.shape[1]) :], use_cache=False, output_hidden_states=True)
                n_out = max(1, int(gen_ids.shape[1] - n_in))
                h_span = out_h.hidden_states[-1][0, -min(n_out, out_h.hidden_states[-1].shape[1]) :].mean(dim=0)
                h_ctx = self._unit_vec(h_span)

            new_ids = gen_ids[0, n_in:]
            raw_text = str(self.tokenizer.decode(new_ids, skip_special_tokens=True)).strip()

        if self.is_base_model:
            for stop_marker in ("\nUser:", "\nYou:"):
                if stop_marker in raw_text:
                    raw_text = raw_text.split(stop_marker, 1)[0].strip()

        cost = self._make_cost(t0, tok_in=n_in, tok_out=n_out)
        meta = {
            "mode": "native_lora_q_omi",
            "delta_norm": round(delta_norm, 4),
            "context_turns": len(used_ctx),
            "retrieved_memories": len(retrieved_memories or []),
            "prompt_truncated": prompt_truncated,
            "hit_token_cap": bool(n_out >= tok_cap),
            "device": str(self.device),
        }
        return raw_text, h_ctx, meta, cost

    def adapter_compatibility(self, node_a: str, node_b: str) -> float:
        """Cosine alignment of learned LoRA + e_time deltas in [0, 1] (0.5 at neutral birth)."""
        with self._infer_lock:
            if not self._loaded or node_a not in self._adapters or node_b not in self._adapters:
                return 0.5
            ad_a = self._adapters[node_a]
            ad_b = self._adapters[node_b]
            na = ad_a.delta_frob_norm()
            nb = ad_b.delta_frob_norm()
            if na < 1e-6 or nb < 1e-6:
                return 0.5
            cos = ad_a.frob_inner_product(ad_b) / max(1e-12, na * nb)
            return float(np.clip(0.5 * (cos + 1.0), 0.0, 1.0))

    def adapter_stats(self, node_id: str = "default") -> dict[str, float]:
        with self._infer_lock:
            ad = self._adapters.get(node_id)
            if ad is None:
                pending = self._pending_adapter_states.get(node_id)
                if pending:
                    return {
                        "delta_norm": round(float(pending.get("delta_norm", 0.0)), 5),
                        "kl_last": round(float(pending.get("kl_last", 0.0)), 5),
                        "kl_gamma": round(float(pending.get("kl_gamma", self.kl_init_gamma)), 4),
                        "eff_lr": round(float(pending.get("eff_lr", 0.0)), 6),
                        "updates": float(pending.get("updates", 0.0)),
                        "n_params": float(pending.get("n_params", 0.0)),
                    }
                return {"delta_norm": 0.0, "kl_last": 0.0, "kl_gamma": self.kl_init_gamma, "eff_lr": 0.0, "updates": 0.0, "n_params": 0.0}
            return {
                "delta_norm": round(ad.delta_frob_norm(), 5),
                "kl_last": round(float(ad.kl_last), 5),
                "kl_gamma": round(float(ad.kl_gamma), 4),
                "eff_lr": round(float(ad.optimizer.param_groups[0]["lr"]), 6),
                "updates": float(ad.updates),
                "n_params": float(ad.n_params),
            }

    def reset_adapter(self, node_id: str = "default") -> None:
        with self._infer_lock:
            self._adapters.pop(node_id, None)
            self._pending_adapter_states.pop(node_id, None)
            self._last_world_cache = None

    def clear_adapters(self) -> None:
        with self._infer_lock:
            self._adapters.clear()
            self._pending_adapter_states.clear()
            self._last_world_cache = None

    def export_adapter(self, node_id: str = "default") -> dict[str, Any]:
        with self._infer_lock:
            ad = self._adapters.get(node_id)
            if ad is None:
                return dict(self._pending_adapter_states.get(node_id, {}))
            return ad.export_state()

    def load_adapter(self, node_id: str, state: dict[str, Any]) -> bool:
        if not isinstance(state, dict) or not state:
            return False
        if state.get("kind") and state.get("kind") != "hf_lora_adapter":
            return False
        if state.get("model_id") and str(state["model_id"]) != self.model_id:
            return False
        with self._infer_lock:
            if not self._loaded:
                self._pending_adapter_states[node_id] = state
                return True
            return self._get_adapter(node_id).load_state(state)
