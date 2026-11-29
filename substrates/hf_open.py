"""Transparent White-Box Open-Weights PyTorch Substrate (SmolLM2 / Qwen2.5 / any HuggingFace causal LM).

- Zero system-prompt personas: raw lived dialogue turns with speaker tags preserved.
- Exact World Norm token cross-entropy log P_world(x_k | c_k) directly from model logits.
- True unlabeled middle-layer residual-stream activation steering: h_l <- h_l + scale * (W_steer[node] @ z_act).
- Per-Omi isolated plastic fast-weights W_steer[node_id] while sharing ONE frozen model in RAM!
"""

from __future__ import annotations

import math
import re
import threading
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from substrates.base import MetabolicCost, WorldNormSubstrate


class HFOpenSubstrate(WorldNormSubstrate):
    """100% transparent open-weights causal LM with exact token log-probabilities & per-Omi isolated steering."""

    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
        *,
        name: str = "hf_instruct",
        is_base_model: bool = False,
        latent_dim: int = 32,
        action_latent_dim: int = 8,
        steering_scale: float = 0.35,
        seed: int = 42,
    ) -> None:
        self.name = name
        self.tier = "whitebox"
        self.model_id = model_id
        self.is_base_model = bool(is_base_model)
        self.latent_dim = int(latent_dim)
        self.action_latent_dim = int(action_latent_dim)
        self.steering_scale = float(steering_scale)
        self.seed = int(seed)
        self.nominal_cost = 0.18
        self._infer_lock = threading.RLock()

        self._loaded = False
        self.tokenizer: Any = None
        self.model: Any = None
        self.n_params: int = 135_000_000
        self.d_model: int = 576
        self.steer_layer_idx: int = 15
        self.sem_proj: torch.Tensor | None = None          # [latent_dim, d_model] fixed orthonormal JL projection
        self._base_w_steer: torch.Tensor | None = None     # [d_model, action_latent_dim] initial orthonormal basis
        self._w_steer_by_node: dict[str, torch.Tensor] = {}

    def _ensure_loaded(self) -> None:
        with self._infer_lock:
            if self._loaded:
                return
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=torch.float32)
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad_(False)

            self.n_params = sum(p.numel() for p in self.model.parameters())
            self.d_model = int(self.model.config.hidden_size)
            n_layers = int(getattr(self.model.config, "num_hidden_layers", 12))
            self.steer_layer_idx = max(1, n_layers // 2)

            gen = torch.Generator().manual_seed(self.seed)
            raw_sem = torch.randn(self.latent_dim, self.d_model, generator=gen)
            q_sem, _ = torch.linalg.qr(raw_sem.T)
            self.sem_proj = q_sem.T[: self.latent_dim].contiguous()  # [32, d_model]

            raw_st = torch.randn(self.d_model, self.action_latent_dim, generator=gen)
            q_st, _ = torch.linalg.qr(raw_st)
            self._base_w_steer = q_st[:, : self.action_latent_dim].contiguous()  # [d_model, 8]
            self._w_steer_by_node["default"] = self._base_w_steer.clone()
            self._loaded = True

    def _get_w_steer(self, node_id: str = "default") -> torch.Tensor:
        assert self._base_w_steer is not None
        w = self._w_steer_by_node.get(node_id)
        if w is None:
            w = self._base_w_steer.clone()
            self._w_steer_by_node[node_id] = w
        return w

    @property
    def w_steer(self) -> torch.Tensor | None:
        if self._base_w_steer is None:
            return None
        return self._get_w_steer("default")

    def _use_chat_template(self) -> bool:
        return (not self.is_base_model) and bool(getattr(self.tokenizer, "chat_template", None))

    def _format_context(self, context: list[dict[str, Any]], *, add_gen_prompt: bool = False) -> str:
        # Strict Zero-Persona Rule: NO system prompt adjectives! Preserve speaker tags for Portal friends.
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
            if not msgs:
                return "<|im_start|>assistant\n" if add_gen_prompt else ""
            if add_gen_prompt and msgs[-1]["role"] == "assistant":
                rendered = str(self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
                rendered = re.sub(r"<\|im_start\|>system.*?<\|im_end\|>\s*", "", rendered, flags=re.S)
                return rendered + "<|im_start|>assistant\n"
            rendered = str(self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen_prompt))
            # Strip vendor-default hidden assistant persona (e.g. SmolLM2's built-in system prompt)
            rendered = re.sub(r"<\|im_start\|>system.*?<\|im_end\|>\s*", "", rendered, flags=re.S)
            return rendered

        # Raw Base Model format: pure conversational stream with zero assistant framing!
        lines: list[str] = []
        for turn in context:
            who = "Omi" if turn.get("sender") == "omi" else str(turn.get("sender", "User"))
            txt = str(turn.get("text", "")).strip()
            if txt:
                lines.append(f"{who}: {txt}")
        if add_gen_prompt:
            lines.append("Omi:")
        return "\n".join(lines) if lines else "Omi:"

    def _project_hidden(self, h_vec: torch.Tensor) -> np.ndarray:
        assert self.sem_proj is not None
        proj = torch.matmul(self.sem_proj, h_vec.float())
        norm = float(torch.linalg.norm(proj).item())
        if norm > 1e-6:
            proj = proj / norm
        return proj.cpu().numpy().astype(np.float32)

    def _make_cost(self, t0: float, tok_in: int, tok_out: int) -> MetabolicCost:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        flops_m = (2.0 * self.n_params * max(1, tok_in + tok_out)) / 1e6
        flops_g = flops_m / 1000.0
        # Prefill FLOPs (parallel GEMM) + memory-bandwidth autoregressive decode tokens + measured latency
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

    @torch.no_grad()
    def encode(self, text: str, context: list[dict[str, Any]] | None = None) -> np.ndarray:
        _ = context
        self._ensure_loaded()
        txt = (text or "").strip() or "."
        with self._infer_lock:
            inp = self.tokenizer(txt, return_tensors="pt", truncation=True, max_length=256)
            out = self.model(**inp, output_hidden_states=True)
            h_mean = out.hidden_states[-1][0].mean(dim=0)
            return self._project_hidden(h_mean)

    @torch.no_grad()
    def world_log_prob(self, text: str, context: list[dict[str, Any]]) -> tuple[float, np.ndarray, MetabolicCost]:
        """Exact World Norm token mean log-probability log P_world(x_k | c_k) + 32d semantic hidden state."""
        self._ensure_loaded()
        t0 = time.perf_counter()
        prefix = self._format_context(context, add_gen_prompt=False)
        if self._use_chat_template():
            sep = "<|im_start|>user\n"
        else:
            sep = "\nUser: " if prefix else "User: "
        full = f"{prefix}{sep}{text.strip()}"

        with self._infer_lock:
            p_ids = self.tokenizer(prefix + sep, return_tensors="pt", truncation=True, max_length=320)["input_ids"]
            f_ids = self.tokenizer(full, return_tensors="pt", truncation=True, max_length=384)["input_ids"]
            n_pref = int(p_ids.shape[1])
            n_full = int(f_ids.shape[1])

            out = self.model(input_ids=f_ids, output_hidden_states=True)
            logits = out.logits[0]  # [T, V]
            start = max(1, min(n_pref, n_full - 1))
            target_ids = f_ids[0, start:]
            pred_logits = logits[start - 1 : n_full - 1]
            if target_ids.numel() > 0 and pred_logits.shape[0] == target_ids.shape[0]:
                log_probs = F.log_softmax(pred_logits.float(), dim=-1)
                tok_lp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                mean_lp = float(tok_lp.mean().item())
                h_span = out.hidden_states[-1][0, start:].mean(dim=0)
            else:
                mean_lp = -4.0
                h_span = out.hidden_states[-1][0].mean(dim=0)

            emb = self._project_hidden(h_span)
        cost = self._make_cost(t0, tok_in=n_full, tok_out=0)
        return mean_lp, emb, cost

    def _get_transformer_layers(self) -> Any:
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h
        return None

    @torch.no_grad()
    def generate(
        self,
        context: list[dict[str, Any]],
        z_act: np.ndarray,
        *,
        max_new_tokens: int = 48,
        scorer_fn: Callable[[str, np.ndarray], float] | None = None,
        node_id: str = "default",
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        _ = scorer_fn
        self._ensure_loaded()
        t0 = time.perf_counter()

        z_vec = np.asarray(z_act, dtype=np.float32).reshape(-1)
        if z_vec.size < self.action_latent_dim:
            z_vec = np.pad(z_vec, (0, self.action_latent_dim - z_vec.size))
        z_t = torch.from_numpy(z_vec[: self.action_latent_dim])

        used_ctx = list(context) if context else []
        prompt = self._format_context(used_ctx, add_gen_prompt=True)
        temp = float(np.clip(0.82 + 0.18 * math.tanh(float(z_vec[0])), 0.55, 1.25))
        tok_cap = int(np.clip(round(max_new_tokens * (0.65 + 0.35 * (0.5 + 0.5 * math.tanh(float(z_vec[1]))))), 14, max_new_tokens))

        layers = self._get_transformer_layers()
        with self._infer_lock:
            w_node = self._get_w_steer(node_id)
            steer_vec = (w_node @ z_t) * float(self.steering_scale)
            steer_norm = float(torch.linalg.norm(steer_vec).item())

            inp = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384)
            n_in = int(inp["input_ids"].shape[1])

            hook_handle = None
            if layers is not None and steer_norm > 1e-5:
                target_layer = layers[min(self.steer_layer_idx, len(layers) - 1)]

                def _steer_hook(_mod: Any, _in: Any, output: Any) -> Any:
                    if isinstance(output, tuple):
                        hs = output[0]
                        return (hs + steer_vec.to(hs.device, dtype=hs.dtype),) + output[1:]
                    return output + steer_vec.to(output.device, dtype=output.dtype)

                hook_handle = target_layer.register_forward_hook(_steer_hook)

            try:
                gen_ids = self.model.generate(
                    **inp,
                    max_new_tokens=tok_cap,
                    do_sample=True,
                    temperature=temp,
                    top_p=0.92,
                    repetition_penalty=1.12,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            finally:
                if hook_handle is not None:
                    hook_handle.remove()

            new_ids = gen_ids[0, n_in:]
            n_out = int(new_ids.numel())
            raw_text = str(self.tokenizer.decode(new_ids, skip_special_tokens=True)).strip()

        if self.is_base_model and "\nUser:" in raw_text:
            raw_text = raw_text.split("\nUser:", 1)[0].strip()
        if n_out >= tok_cap and len(raw_text) > 24:
            last_end = max(raw_text.rfind("."), raw_text.rfind("!"), raw_text.rfind("?"))
            if last_end >= 16:
                raw_text = raw_text[: last_end + 1].strip()
        if not raw_text:
            raw_text = "..."

        emb = self.encode(raw_text)
        cost = self._make_cost(t0, tok_in=n_in, tok_out=n_out)
        meta = {
            "mode": "whitebox_residual_steering",
            "layer": self.steer_layer_idx,
            "steer_norm": round(steer_norm, 4),
            "temperature": round(temp, 3),
            "context_turns": len(used_ctx),
        }
        return raw_text, emb, meta, cost

    def distill_step(self, z_act: np.ndarray, target_emb: np.ndarray, lr: float = 0.015, *, node_id: str = "default") -> float:
        """Per-Omi isolated plastic fast-weights update: nudges W_steer[node_id] toward high-I_rel directions."""
        with self._infer_lock:
            if not self._loaded or self._base_w_steer is None or self.sem_proj is None:
                return 0.0
            z_t = torch.as_tensor(z_act[: self.action_latent_dim], dtype=torch.float32)
            z_norm2 = float(torch.dot(z_t, z_t).item())
            if z_norm2 < 1e-4:
                return 0.0
            tgt = torch.as_tensor(target_emb[: self.latent_dim], dtype=torch.float32)
            tgt_h = torch.matmul(self.sem_proj.T, tgt)
            w_node = self._get_w_steer(node_id)
            cur_h = torch.matmul(w_node, z_t)
            err = tgt_h - cur_h
            delta_w = (float(lr) / (1.0 + z_norm2)) * torch.outer(err, z_t)
            updated = w_node + delta_w
            col_norms = torch.linalg.norm(updated, dim=0, keepdim=True).clamp(min=1e-6)
            self._w_steer_by_node[node_id] = updated / col_norms.clamp(min=1.0)
            return float(torch.linalg.norm(err).item())
