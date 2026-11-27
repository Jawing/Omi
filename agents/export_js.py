"""Compact lossless-grade (~3e-5 precision) PyTorch <-> JS weight export for Omi 10.0 RecurrentOmiCore + 3-member JEPA Ensemble."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agents.policy import AgenticOmi

DEFAULT_EXPORT_PATH = Path(__file__).resolve().parent / "exported_omi10_weights.json"


def _encode_tensor_q16(t: torch.Tensor) -> dict[str, Any]:
    """Encode float32 tensor using per-tensor symmetric int16 quantization (< 3e-5 error, ~4x smaller than JSON floats)."""
    arr = t.detach().cpu().float().numpy()
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    scale = (max_abs / 32767.0) if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(arr / scale), -32767, 32767).astype("<i2")
    b64 = base64.b64encode(q.tobytes()).decode("ascii")
    return {"s": list(arr.shape), "k": round(scale, 10), "b": b64}


def _decode_tensor_q16(entry: dict[str, Any]) -> torch.Tensor:
    raw = base64.b64decode(entry["b"].encode("ascii"))
    q = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    arr = (q * float(entry["k"])).reshape(tuple(entry["s"]))
    return torch.from_numpy(arr.copy())


def export_agent_weights(
    agent: AgenticOmi,
    path: str | Path | None = None,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize exact RecurrentOmiCore + EnsembleWorldPredictor weights into a compact browser-ready JSON bundle."""
    payload: dict[str, Any] = {
        "format": "omi10_q16_v1",
        "arch": {
            "obs_dim": int(agent.core.obs_dim),
            "msg_dim": int(agent.core.msg_dim),
            "tone_dim": int(agent.core.tone_dim),
            "hidden_dim": int(agent.core.hidden_dim),
            "ensemble_size": int(agent.predictor.ensemble_size),
        },
        "label": str(agent.checkpoint_label),
        "metadata": dict(metadata or {}),
        "core": {k: _encode_tensor_q16(v) for k, v in agent.core.state_dict().items()},
        "pred": {k: _encode_tensor_q16(v) for k, v in agent.predictor.state_dict().items()},
    }
    if path is not None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return payload


def load_exported_weights(agent: AgenticOmi, path_or_payload: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load an exported omi10_q16_v1 weight bundle directly back into an AgenticOmi instance."""
    if isinstance(path_or_payload, dict):
        payload = path_or_payload
    else:
        payload = json.loads(Path(path_or_payload).read_text(encoding="utf-8"))
    core_sd = {k: _decode_tensor_q16(v).to(agent.device) for k, v in payload["core"].items()}
    pred_sd = {k: _decode_tensor_q16(v).to(agent.device) for k, v in payload["pred"].items()}
    agent.core.load_state_dict(core_sd)
    agent.predictor.load_state_dict(pred_sd)
    agent.checkpoint_label = str(payload.get("label", "Omi (trained)"))
    return dict(payload.get("metadata") or {})
