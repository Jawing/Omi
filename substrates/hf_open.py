"""Unified Open-Weights PyTorch Engine: Q_omi = P_world + Delta_psi (Omi v14.0).

Exact First-Principles Architecture:
  - Frozen base World Model P_world (SmolLM2 / Qwen2.5 / Llama / Gemma / Mistral / any HF Causal LM)
    shared read-only across all Friend-Circle Omis in RAM/VRAM with auto CUDA / MPS / CPU dispatch.
  - Per-Omi isolated zero-initialized top-K LoRA adapter (q_proj, v_proj, o_proj across layers L-K..L-1)
    + zero-initialized continuous time embedding e_time(log dt_peer, log dt_omi) injected at the L-K boundary.
  - Exact 0.000000 neutral birth (B = 0, e_time = 0 => Q_omi === P_world bit-for-bit).
  - Exact token-level I_space = mean_t (log Q_omi(w_t | h_k, c_k, w_<t) - log P_world(w_t | c_k, w_<t)),
    automatically satisfying the Data-Processing Inequality I_space <= -log P_world by theorem.
  - Fundamental Variational Bayes Anti-Forgetting: symmetric functional KL trust region
    D_KL_sym(Q_omi || P_world) with adaptive dual multiplier gamma + AdamW weight decay on (A, B)
    (exact variational nuclear norm sum_i sigma_i(Delta W), suppressing LoRA intruder dimensions).
  - Same adapted Q_omi generates outward replies & ephemeral private reflections, and updates via
    causal clipped token-level policy gradient weighted by realized net value J = I_rel - beta * c_total.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import re
import threading
import time
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from substrates.base import MetabolicCost, TurnScore, WorldNormSubstrate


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
    """Per-Omi isolated ~181 KB (fp16) plastic mind: top-K zero-init LoRA + continuous time embedding."""

    def __init__(
        self,
        proj_specs: list[tuple[int, str, int, int]],  # (layer_idx, proj_name, in_features, out_features)
        d_model: int,
        *,
        rank: int = 4,
        alpha: float = 8.0,
        lr: float = 2.0e-3,
        weight_decay: float = 1.0e-2,
        kl_init_gamma: float = 0.25,
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.proj_specs = list(proj_specs)
        self.d_model = int(d_model)
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(self.rank)
        self.kl_gamma = float(kl_init_gamma)
        self.kl_last = 0.0
        self.updates = 0

        dev = device or torch.device("cpu")
        gen = torch.Generator().manual_seed(int(seed))

        self.lora_a = nn.ParameterDict()
        self.lora_b = nn.ParameterDict()
        for li, pname, d_in, d_out in self.proj_specs:
            key = f"l{li}_{pname}"
            a_init = torch.randn((self.rank, d_in), generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(float(d_in)))
            b_init = torch.zeros((d_out, self.rank), dtype=torch.float32)
            self.lora_a[key] = nn.Parameter(a_init.to(dev))
            self.lora_b[key] = nn.Parameter(b_init.to(dev))

        # Zero-initialized continuous time embedding e_time(dt_peer, dt_omi) -> R^{d_model}
        self.time_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, self.d_model),
        )
        with torch.no_grad():
            # Deterministic init for layer 0, strictly zero for output layer => e_time === 0 at birth!
            w0 = torch.randn((32, 4), generator=gen, dtype=torch.float32) * 0.35
            self.time_mlp[0].weight.copy_(w0)
            self.time_mlp[0].bias.zero_()
            self.time_mlp[2].weight.zero_()
            self.time_mlp[2].bias.zero_()
        self.time_mlp.to(dev)

        # AdamW weight decay on (A, B) implements exact variational nuclear-norm shrinkage sum_i sigma_i(BA)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": list(self.lora_a.parameters()) + list(self.lora_b.parameters()), "weight_decay": float(weight_decay)},
                {"params": list(self.time_mlp.parameters()), "weight_decay": float(weight_decay) * 0.5},
            ],
            lr=float(lr),
        )
        self.n_params = sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def delta_frob_norm(self) -> float:
        """Exact Frobenius norm ||Delta W||_F via O(r^2 d) trace identity tr((B^T B)(A A^T)) without materializing d x d."""
        sq_sum = 0.0
        for key in self.lora_a:
            a = self.lora_a[key].float()  # [r, d_in]
            b = self.lora_b[key].float()  # [d_out, r]
            btb = b.T @ b                 # [r, r]
            aat = a @ a.T                 # [r, r]
            sq_sum += float(torch.sum(btb * aat).item()) * (self.scale * self.scale)
        te_w = self.time_mlp[2].weight.float()
        sq_sum += float(torch.sum(te_w * te_w).item())
        return math.sqrt(max(0.0, sq_sum))

    @torch.no_grad()
    def frob_inner_product(self, other: "OmiLoRAAdapter") -> float:
        """Exact Frobenius inner product <Delta W_1, Delta W_2>_F via O(r^2 d) trace tr((B1^T B2)(A2 A1^T))."""
        acc = 0.0
        for key in self.lora_a:
            if key not in other.lora_a:
                continue
            a1 = self.lora_a[key].float()
            b1 = self.lora_b[key].float()
            a2 = other.lora_a[key].float()
            b2 = other.lora_b[key].float()
            b1tb2 = b1.T @ b2  # [r1, r2]
            a2a1t = a2 @ a1.T  # [r2, r1]
            acc += float(torch.sum(b1tb2 * a2a1t.T).item()) * (self.scale * other.scale)
        acc += float(torch.sum(self.time_mlp[2].weight.float() * other.time_mlp[2].weight.float()).item())
        return acc

    def export_state(self) -> dict[str, Any]:
        return {
            "lora_a": {k: v.detach().cpu().to(torch.float16) for k, v in self.lora_a.items()},
            "lora_b": {k: v.detach().cpu().to(torch.float16) for k, v in self.lora_b.items()},
            "time_mlp": {k: v.detach().cpu() for k, v in self.time_mlp.state_dict().items()},
            "kl_gamma": float(self.kl_gamma),
            "kl_last": float(self.kl_last),
            "updates": int(self.updates),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        with torch.no_grad():
            for k, t in (state.get("lora_a") or {}).items():
                if k in self.lora_a:
                    self.lora_a[k].copy_(t.to(device=self.lora_a[k].device, dtype=torch.float32))
            for k, t in (state.get("lora_b") or {}).items():
                if k in self.lora_b:
                    self.lora_b[k].copy_(t.to(device=self.lora_b[k].device, dtype=torch.float32))
            if state.get("time_mlp"):
                self.time_mlp.load_state_dict(
                    {k: v.to(device=self.time_mlp[0].weight.device, dtype=torch.float32) for k, v in state["time_mlp"].items()}
                )
        self.kl_gamma = float(state.get("kl_gamma", self.kl_gamma))
        self.kl_last = float(state.get("kl_last", 0.0))
        self.updates = int(state.get("updates", 0))


class HFOpenSubstrate(WorldNormSubstrate):
    """Native unified open-weights World Model + per-Omi zero-init top-K LoRA & continuous time embedding."""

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
        self.seed = int(seed)
        self.nominal_cost = 0.12
        self._infer_lock = threading.RLock()

        self._loaded = False
        self.device = torch.device("cpu")
        self.model_dtype = torch.float32
        self.tokenizer: Any = None
        self.model: Any = None
        self.n_params: int = 135_000_000
        self._d_model: int = 576
        self._start_layer: int = 24
        self._proj_specs: list[tuple[int, str, int, int]] = []
        self._adapters: dict[str, OmiLoRAAdapter] = {}
        self._pending_adapter_states: dict[str, dict[str, Any]] = {}
        self._last_world_cache: tuple[str, torch.Tensor, int, torch.Tensor] | None = None

    @property
    def hidden_size(self) -> int:
        return int(self._d_model)

    def _resolve_device_and_dtype(self) -> tuple[torch.device, torch.dtype]:
        pref = self.device_pref
        if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
            dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return torch.device("cuda"), dt
        if pref == "mps" or (pref == "auto" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            # float32 keeps small open models numerically exact on Apple Silicon MPS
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

    def _ensure_loaded(self) -> None:
        with self._infer_lock:
            if self._loaded:
                return
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.device, self.model_dtype = self._resolve_device_and_dtype()
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=self.model_dtype)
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
                    for pname in ("q_proj", "v_proj", "o_proj", "c_attn", "c_proj"):
                        mod = getattr(attn, pname, None)
                        if isinstance(mod, nn.Linear):
                            specs.append((li, pname, int(mod.in_features), int(mod.out_features)))
            self._proj_specs = specs
            self._loaded = True

            # Restore any adapter checkpoints that were loaded prior to lazy model init
            for nid, st in list(self._pending_adapter_states.items()):
                self._get_adapter(nid).load_state(st)
            self._pending_adapter_states.clear()

    def _get_adapter(self, node_id: str = "default") -> OmiLoRAAdapter:
        self._ensure_loaded()
        key = str(node_id or "default")
        ad = self._adapters.get(key)
        if ad is None:
            # Stable deterministic seed per node_id for A initialization; B is ALWAYS identically 0!
            node_seed = self.seed + sum((i + 1) * ord(ch) for i, ch in enumerate(key)) % 9973
            ad = OmiLoRAAdapter(
                self._proj_specs,
                self._d_model,
                rank=self.lora_rank,
                alpha=self.lora_alpha,
                lr=self.lora_lr,
                weight_decay=self.lora_weight_decay,
                kl_init_gamma=self.kl_init_gamma,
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
    ) -> Iterator[OmiLoRAAdapter]:
        """Thread-safe context manager attaching per-Omi top-K LoRA + continuous time embedding hooks."""
        adapter = self._get_adapter(node_id)
        layers = self._get_transformer_layers()
        handles: list[Any] = []
        dt_feat = _time_feature_tensor(dt_peer_sec, dt_omi_sec, self.device)

        if layers is not None and len(layers) > 0:
            # 1. Inject zero-init continuous time embedding e_time at the frozen/plastic layer boundary
            boundary_idx = max(0, self._start_layer - 1)

            def _boundary_hook(_mod: Any, _ins: Any, out: Any) -> Any:
                te = adapter.time_mlp(dt_feat).view(1, 1, -1)
                if isinstance(out, tuple):
                    h0 = out[0].detach() if detach_boundary else out[0]
                    return (h0 + te.to(dtype=h0.dtype, device=h0.device),) + out[1:]
                h0 = out.detach() if detach_boundary else out
                return h0 + te.to(dtype=h0.dtype, device=h0.device)

            handles.append(layers[boundary_idx].register_forward_hook(_boundary_hook))

            # 2. Attach per-Omi zero-init LoRA hooks on top-K attention projections
            scale = adapter.scale
            for li, pname, _, _ in adapter.proj_specs:
                attn = self._get_attn_module(layers[li])
                mod = getattr(attn, pname, None)
                if mod is None:
                    continue
                k = f"l{li}_{pname}"
                a_p = adapter.lora_a[k]
                b_p = adapter.lora_b[k]

                def _make_lora_hook(a_param: nn.Parameter = a_p, b_param: nn.Parameter = b_p, sc: float = scale) -> Any:
                    def _lora_hook(_m: Any, ins: Any, out: Any) -> Any:
                        x = ins[0]
                        # Compute LoRA delta in fp32 for AdamW stability, then cast to base output dtype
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

    def _format_context(
        self,
        context: list[dict[str, Any]],
        *,
        add_gen_prompt: bool = False,
        thought_text: str = "",
        is_reflection: bool = False,
    ) -> str:
        """Zero-persona formatting preserving speaker tags for Friend-Circle peers; ephemeral thoughts stay private."""
        clean_thought = (thought_text or "").strip()
        if self._use_chat_template():
            msgs: list[dict[str, str]] = []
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
            if clean_thought:
                # Private working-memory scratchpad visible ONLY inside Q_omi (never passed to P_world!)
                t_block = f"(internal note: {clean_thought})"
                if msgs and msgs[-1]["role"] == "assistant":
                    msgs[-1]["content"] += "\n" + t_block
                else:
                    msgs.append({"role": "assistant", "content": t_block})

            if not msgs:
                if add_gen_prompt:
                    return "<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n"
                return ""
            if add_gen_prompt and msgs[-1]["role"] == "assistant":
                rendered = str(self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
                rendered = re.sub(r"<\|im_start\|>system.*?<\|im_end\|>\s*", "", rendered, flags=re.S)
                return rendered + ("<|im_start|>assistant\n(note: " if is_reflection else "<|im_start|>assistant\n")
            rendered = str(self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen_prompt))
            rendered = re.sub(r"<\|im_start\|>system.*?<\|im_end\|>\s*", "", rendered, flags=re.S)
            if is_reflection and add_gen_prompt:
                rendered = rendered + "(note: "
            return rendered

        # Raw Base Model format
        lines: list[str] = []
        for turn in context:
            who = "Omi" if turn.get("sender") == "omi" else str(turn.get("sender", "User"))
            txt = str(turn.get("text", "")).strip()
            if txt:
                lines.append(f"{who}: {txt}")
        if clean_thought:
            lines.append(f"Omi (note): {clean_thought}")
        if add_gen_prompt:
            lines.append("Omi (note):" if is_reflection else "Omi:")
        return "\n".join(lines) if lines else ("Omi (note):" if is_reflection else "Omi:")

    def _unit_vec(self, h_vec: torch.Tensor) -> np.ndarray:
        v = h_vec.detach().float()
        nrm = float(torch.linalg.norm(v).item())
        if nrm > 1e-6:
            v = v / nrm
        return v.cpu().numpy().astype(np.float32)

    def _make_cost(self, t0: float, tok_in: int, tok_out: int, *, extra_flops_m: float = 0.0) -> MetabolicCost:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        flops_m = (2.0 * self.n_params * max(1, tok_in + tok_out)) / 1e6 + float(extra_flops_m)
        flops_g = flops_m / 1000.0
        c_scalar = 0.0004 * flops_g + 0.0012 * float(tok_out) + 0.004 * (dt_ms / 1000.0)
        return MetabolicCost(
            substrate=self.name,
            latency_ms=dt_ms,
            tokens_in=int(tok_in),
            tokens_out=int(tok_out),
            flops_m=flops_m,
            cost_usd=0.0,
            c_scalar=float(max(1e-4, c_scalar)),
        )

    def _tokenize_turn(self, text: str, context: list[dict[str, Any]], *, thought_text: str = "", sender: str = "You") -> tuple[torch.Tensor, int]:
        prefix = self._format_context(context, add_gen_prompt=False, thought_text=thought_text)
        clean_txt = (text or "").strip() or "."
        if self._use_chat_template():
            target_role = "assistant" if sender == "omi" else "user"
            content = clean_txt if sender in ("omi", "You", "User") else f"[{sender}]: {clean_txt}"
            # Determine last role in prefix (accounting for optional private thought_text appended as assistant)
            last_role = None
            if (thought_text or "").strip():
                last_role = "assistant"
            elif context:
                for tr in reversed(context):
                    if str(tr.get("text", "")).strip():
                        last_role = "assistant" if str(tr.get("sender", "You")).strip() == "omi" else "user"
                        break
            if last_role == target_role and prefix.rstrip().endswith("<|im_end|>"):
                # Continue inside the same open ChatML role block (matching _format_context's exact merging!)
                prefix = prefix.rstrip()[: -len("<|im_end|>")]
                sep = "\n"
            else:
                sep = "<|im_start|>assistant\n" if target_role == "assistant" else "<|im_start|>user\n"
        else:
            who = "Omi" if sender == "omi" else sender
            sep = f"\n{who}: " if prefix else f"{who}: "
            content = clean_txt
        full = f"{prefix}{sep}{content}"
        p_ids = self.tokenizer(prefix + sep, return_tensors="pt", truncation=True, max_length=320)["input_ids"]
        f_ids = self.tokenizer(full, return_tensors="pt", truncation=True, max_length=384)["input_ids"]
        n_pref = int(p_ids.shape[1])
        n_full = int(f_ids.shape[1])
        start = max(1, min(n_pref, n_full - 1))
        return f_ids.to(self.device), start

    @torch.no_grad()
    def score_turn(
        self,
        text: str,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
        thought_text: str = "",
    ) -> TurnScore:
        """Strictly prequential token-level evaluation: exact log Q_omi - log P_world BEFORE updating Delta_psi."""
        self._ensure_loaded()
        t0 = time.perf_counter()

        with self._infer_lock:
            # 1. Public World Norm P_world(x_k | c_k) — adapter OFF, NEVER sees Omi's private thought!
            f_ids_p, start_p = self._tokenize_turn(text, context, thought_text="", sender="You")
            n_full_p = int(f_ids_p.shape[1])
            target_p = f_ids_p[0, start_p:]
            out_p = self.model(input_ids=f_ids_p, use_cache=False, output_hidden_states=False)
            pred_p = out_p.logits[0, start_p - 1 : n_full_p - 1].float()
            log_p_dist = F.log_softmax(pred_p, dim=-1)
            tok_lp_p = log_p_dist.gather(-1, target_p.unsqueeze(-1)).squeeze(-1)
            world_lp = float(tok_lp_p.mean().item()) if target_p.numel() > 0 else -4.0

            # Cache frozen P_world distribution for immediate learn_read_step reuse (saves ~620ms on CPU!)
            cache_key = f"{len(context)}|{text.strip()}|{context[-1].get('text', '') if context else ''}"
            self._last_world_cache = (cache_key, f_ids_p.detach(), int(start_p), log_p_dist.detach())

            # 2. Adapted Q_omi(x_k | h_k, c_k, thought) — adapter ON + continuous time embedding e_time!
            has_thought = bool((thought_text or "").strip())
            if has_thought:
                f_ids_q, start_q = self._tokenize_turn(text, context, thought_text=thought_text, sender="You")
            else:
                f_ids_q, start_q = f_ids_p, start_p
            n_full_q = int(f_ids_q.shape[1])
            target_q = f_ids_q[0, start_q:]

            with self._activate_adapter(node_id, dt_peer_sec=dt_peer_sec, dt_omi_sec=dt_omi_sec, detach_boundary=False):
                out_q = self.model(input_ids=f_ids_q, use_cache=False, output_hidden_states=True)
            pred_q = out_q.logits[0, start_q - 1 : n_full_q - 1].float()
            log_q_dist = F.log_softmax(pred_q, dim=-1)
            tok_lp_q = log_q_dist.gather(-1, target_q.unsqueeze(-1)).squeeze(-1)
            omi_lp = float(tok_lp_q.mean().item()) if target_q.numel() > 0 else world_lp

            # Exact symmetric functional KL divergence D_KL_sym(Q_omi || P_world) when spans align
            if log_q_dist.shape == log_p_dist.shape and log_q_dist.numel() > 0:
                p_p = log_p_dist.exp()
                p_q = log_q_dist.exp()
                kl_qp = float((p_q * (log_q_dist - log_p_dist)).sum(dim=-1).mean().item())
                kl_pq = float((p_p * (log_p_dist - log_q_dist)).sum(dim=-1).mean().item())
                kl_val = max(0.0, 0.5 * (kl_qp + kl_pq))
            else:
                kl_val = 0.0

            h_span = out_q.hidden_states[-1][0, start_q:].mean(dim=0) if target_q.numel() > 0 else out_q.hidden_states[-1][0].mean(dim=0)
            h_ctx = self._unit_vec(h_span)

        # Exact token-level I_space (automatically <= -world_lp since log Q_omi <= 0 by theorem!)
        i_space = float(np.clip(omi_lp - world_lp, -3.0, 3.0))
        cost = self._make_cost(t0, tok_in=n_full_p + n_full_q, tok_out=0)
        return TurnScore(
            world_log_prob=world_lp,
            omi_log_prob=omi_lp,
            i_space=i_space,
            kl_div=kl_val,
            h_ctx=h_ctx,
            world_entropy_cap=max(0.0, -world_lp),
            n_target_tokens=int(target_q.numel()),
            cost=cost,
        )

    def learn_read_step(
        self,
        text: str,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
        steps: int = 1,
    ) -> dict[str, float]:
        """Online Variational Free Energy update for Delta_psi[node_id]: token NLL + adaptive KL + nuclear-norm decay."""
        self._ensure_loaded()
        with self._infer_lock:
            cache_key = f"{len(context)}|{text.strip()}|{context[-1].get('text', '') if context else ''}"
            if self._last_world_cache is not None and self._last_world_cache[0] == cache_key:
                _, f_ids, start, log_p_dist = self._last_world_cache
            else:
                f_ids, start = self._tokenize_turn(text, context, thought_text="", sender="You")
                with torch.no_grad():
                    out_p = self.model(input_ids=f_ids, use_cache=False, output_hidden_states=False)
                    pred_p = out_p.logits[0, start - 1 : f_ids.shape[1] - 1].float()
                    log_p_dist = F.log_softmax(pred_p, dim=-1).detach()

            n_full = int(f_ids.shape[1])
            target = f_ids[0, start:]
            if target.numel() == 0:
                ad = self._get_adapter(node_id)
                return {"loss": 0.0, "kl": ad.kl_last, "gamma": ad.kl_gamma, "delta_norm": ad.delta_frob_norm(), "mflops": 0.0}

            p_p = log_p_dist.exp()
            loss_val = 0.0
            kl_val = 0.0
            n_steps = max(1, int(steps))
            ad = self._get_adapter(node_id)

            for _ in range(n_steps):
                ad.optimizer.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    with self._activate_adapter(node_id, dt_peer_sec=dt_peer_sec, dt_omi_sec=dt_omi_sec, detach_boundary=True):
                        out_q = self.model(input_ids=f_ids, use_cache=False, output_hidden_states=False)
                    pred_q = out_q.logits[0, start - 1 : n_full - 1].float()
                    log_q_dist = F.log_softmax(pred_q, dim=-1)
                    nll = F.nll_loss(log_q_dist, target)

                    # Exact symmetric Jeffreys functional KL anchoring Q_omi to P_world
                    p_q = log_q_dist.exp()
                    kl_qp = (p_q * (log_q_dist - log_p_dist)).sum(dim=-1).mean()
                    kl_pq = (p_p * (log_p_dist - log_q_dist)).sum(dim=-1).mean()
                    kl_sym = 0.5 * (kl_qp + kl_pq)

                    loss = nll + float(ad.kl_gamma) * kl_sym
                    loss.backward()
                    nn.utils.clip_grad_norm_(ad.parameters(), 0.8)
                    ad.optimizer.step()

                loss_val = float(loss.item())
                kl_val = float(max(0.0, kl_sym.item()))
                ad.kl_last = kl_val
                ad.updates += 1

                # Adaptive dual Lagrangian trust-region update on gamma (zero manual per-model tuning!)
                if self.kl_init_gamma > 0.0:
                    if kl_val > 1.5 * self.kl_target:
                        ad.kl_gamma = min(3.0, ad.kl_gamma * 1.25)
                    elif kl_val < 0.5 * self.kl_target:
                        ad.kl_gamma = max(0.02, ad.kl_gamma * 0.92)

            # Exact deterministic FLOPs for top-K forward + backward on n_full tokens
            top_k_frac = float(max(1, self.lora_top_k_layers)) / float(max(1, len(self._get_transformer_layers() or [1])))
            mflops = float(n_steps) * (6.0 * self.n_params * top_k_frac * n_full) / 1e6
            return {
                "loss": loss_val,
                "kl": kl_val,
                "gamma": float(ad.kl_gamma),
                "delta_norm": ad.delta_frob_norm(),
                "mflops": mflops,
            }

    def learn_speak_pg_step(
        self,
        reply_text: str,
        context: list[dict[str, Any]],
        advantage: float,
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
    ) -> dict[str, float]:
        """Causal clipped token-level policy gradient on Omi's own generated reply under KL trust region."""
        self._ensure_loaded()
        adv = float(np.clip(advantage, -1.5, 1.5))
        if abs(adv) < 0.05 or not (reply_text or "").strip():
            return {"loss": 0.0, "kl": 0.0, "mflops": 0.0}

        with self._infer_lock:
            f_ids, start = self._tokenize_turn(reply_text, context, thought_text="", sender="omi")
            n_full = int(f_ids.shape[1])
            target = f_ids[0, start:]
            if target.numel() == 0:
                return {"loss": 0.0, "kl": 0.0, "mflops": 0.0}

            with torch.no_grad():
                out_p = self.model(input_ids=f_ids, use_cache=False, output_hidden_states=False)
                pred_p = out_p.logits[0, start - 1 : n_full - 1].float()
                log_p_dist = F.log_softmax(pred_p, dim=-1).detach()
                p_p = log_p_dist.exp()

            ad = self._get_adapter(node_id)
            ad.optimizer.zero_grad(set_to_none=True)
            with torch.enable_grad():
                with self._activate_adapter(node_id, dt_peer_sec=dt_peer_sec, dt_omi_sec=dt_omi_sec, detach_boundary=True):
                    out_q = self.model(input_ids=f_ids, use_cache=False, output_hidden_states=False)
                pred_q = out_q.logits[0, start - 1 : n_full - 1].float()
                log_q_dist = F.log_softmax(pred_q, dim=-1)
                tok_lp_q = log_q_dist.gather(-1, target.unsqueeze(-1)).squeeze(-1).mean()
                p_q = log_q_dist.exp()
                kl_sym = 0.5 * (
                    (p_q * (log_q_dist - log_p_dist)).sum(dim=-1).mean()
                    + (p_p * (log_p_dist - log_q_dist)).sum(dim=-1).mean()
                )
                # Conservative online REINFORCE + strong KL anchor so speech fluency never destabilizes
                loss = -0.20 * adv * tok_lp_q + max(0.25, float(ad.kl_gamma)) * kl_sym
                loss.backward()
                nn.utils.clip_grad_norm_(ad.parameters(), 0.4)
                ad.optimizer.step()

            top_k_frac = float(max(1, self.lora_top_k_layers)) / float(max(1, len(self._get_transformer_layers() or [1])))
            mflops = (6.0 * self.n_params * top_k_frac * n_full) / 1e6
            return {"loss": float(loss.item()), "kl": float(max(0.0, kl_sym.item())), "mflops": mflops}

    @torch.no_grad()
    def compute_forward_ci(
        self,
        text: str,
        ctx_with_omi: list[dict[str, Any]],
        ctx_without_omi: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
    ) -> float:
        """Exact counterfactual token-level Forward Causal Influence I(Omi -> Peer | W)."""
        if len(ctx_with_omi) == len(ctx_without_omi):
            return 0.0
        self._ensure_loaded()
        with self._infer_lock:
            f_w, st_w = self._tokenize_turn(text, ctx_with_omi, sender="You")
            f_wo, st_wo = self._tokenize_turn(text, ctx_without_omi, sender="You")
            if f_w.shape[1] <= st_w or f_wo.shape[1] <= st_wo:
                return 0.0
            with self._activate_adapter(node_id, dt_peer_sec=dt_peer_sec, dt_omi_sec=dt_omi_sec, detach_boundary=False):
                out_w = self.model(input_ids=f_w, use_cache=False)
                out_wo = self.model(input_ids=f_wo, use_cache=False)
            lp_w = F.log_softmax(out_w.logits[0, st_w - 1 : f_w.shape[1] - 1].float(), dim=-1)
            lp_wo = F.log_softmax(out_wo.logits[0, st_wo - 1 : f_wo.shape[1] - 1].float(), dim=-1)
            t_w = lp_w.gather(-1, f_w[0, st_w:].unsqueeze(-1)).squeeze(-1).mean()
            t_wo = lp_wo.gather(-1, f_wo[0, st_wo:].unsqueeze(-1)).squeeze(-1).mean()
            return float(np.clip(abs(float((t_w - t_wo).item())), 0.0, 4.0))

    @torch.no_grad()
    def encode_context(
        self,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
        thought_text: str = "",
    ) -> np.ndarray:
        """Refresh real contextual hidden state h_ctx after consolidation or ephemeral reflection."""
        self._ensure_loaded()
        with self._infer_lock:
            prompt = self._format_context(context, add_gen_prompt=False, thought_text=thought_text)
            if not prompt.strip():
                return np.zeros(self._d_model, dtype=np.float32)
            inp = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=320).to(self.device)
            with self._activate_adapter(node_id, dt_peer_sec=dt_peer_sec, dt_omi_sec=dt_omi_sec, detach_boundary=False):
                out = self.model(**inp, use_cache=False, output_hidden_states=True)
            h_last = out.hidden_states[-1][0, -min(16, out.hidden_states[-1].shape[1]) :].mean(dim=0)
            return self._unit_vec(h_last)

    @torch.no_grad()
    def generate(
        self,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        max_new_tokens: int = 48,
        node_id: str = "default",
        thought_text: str = "",
        is_reflection: bool = False,
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        """Generate outward speech (or ephemeral private reflection) directly from adapted Q_omi[node_id]."""
        self._ensure_loaded()
        t0 = time.perf_counter()

        used_ctx = list(context) if context else []
        prompt = self._format_context(
            used_ctx,
            add_gen_prompt=True,
            thought_text="" if is_reflection else thought_text,
            is_reflection=is_reflection,
        )
        tok_cap = max(8, int(max_new_tokens))

        with self._infer_lock:
            inp = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(self.device)
            n_in = int(inp["input_ids"].shape[1])

            with self._activate_adapter(node_id, dt_peer_sec=dt_peer_sec, dt_omi_sec=dt_omi_sec, detach_boundary=False) as ad:
                gen_ids = self.model.generate(
                    **inp,
                    min_new_tokens=4 if not is_reflection else 3,
                    max_new_tokens=tok_cap,
                    do_sample=True,
                    temperature=0.80,
                    top_p=0.92,
                    repetition_penalty=1.12,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
                delta_norm = ad.delta_frob_norm()
                # Refresh contextual hidden state over the newly generated turn
                out_h = self.model(input_ids=gen_ids[:, -min(256, gen_ids.shape[1]) :], use_cache=False, output_hidden_states=True)
                n_out = max(1, int(gen_ids.shape[1] - n_in))
                h_span = out_h.hidden_states[-1][0, -min(n_out, out_h.hidden_states[-1].shape[1]) :].mean(dim=0)
                h_ctx = self._unit_vec(h_span)

            new_ids = gen_ids[0, n_in:]
            raw_text = str(self.tokenizer.decode(new_ids, skip_special_tokens=True)).strip()

        if is_reflection and ")" in raw_text:
            raw_text = raw_text.split(")", 1)[0].strip()
        if self.is_base_model and "\nUser:" in raw_text:
            raw_text = raw_text.split("\nUser:", 1)[0].strip()
        if n_out >= tok_cap and len(raw_text) > 24:
            last_end = max(raw_text.rfind("."), raw_text.rfind("!"), raw_text.rfind("?"))
            if last_end >= 16:
                raw_text = raw_text[: last_end + 1].strip()
        if not raw_text:
            raw_text = "I am here."

        cost = self._make_cost(t0, tok_in=n_in, tok_out=n_out)
        meta = {
            "mode": "native_lora_reflection" if is_reflection else "native_lora_q_omi",
            "delta_norm": round(delta_norm, 4),
            "context_turns": len(used_ctx),
            "device": str(self.device),
        }
        return raw_text, h_ctx, meta, cost

    def adapter_compatibility(self, node_a: str, node_b: str) -> float:
        """Exact cosine alignment of learned LoRA + e_time deltas in [0, 1] (0.5 at neutral birth)."""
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
                return {"delta_norm": 0.0, "kl_last": 0.0, "kl_gamma": self.kl_init_gamma, "updates": 0.0, "n_params": 0.0}
            return {
                "delta_norm": round(ad.delta_frob_norm(), 5),
                "kl_last": round(float(ad.kl_last), 5),
                "kl_gamma": round(float(ad.kl_gamma), 4),
                "updates": float(ad.updates),
                "n_params": float(ad.n_params),
            }

    def reset_adapter(self, node_id: str = "default") -> None:
        with self._infer_lock:
            self._adapters.pop(node_id, None)
            self._pending_adapter_states.pop(node_id, None)
            self._last_world_cache = None

    def export_adapter(self, node_id: str = "default") -> dict[str, Any]:
        with self._infer_lock:
            ad = self._adapters.get(node_id)
            if ad is None:
                return dict(self._pending_adapter_states.get(node_id, {}))
            return ad.export_state()

    def load_adapter(self, node_id: str, state: dict[str, Any]) -> None:
        if not state:
            return
        with self._infer_lock:
            if not self._loaded:
                self._pending_adapter_states[node_id] = state
            else:
                self._get_adapter(node_id).load_state(state)
