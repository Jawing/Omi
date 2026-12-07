"""Model-agnostic episodic Information Bank (D_i) with lexical retrieval and MI-weighted consolidation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any

import numpy as np


_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def _extract_terms(text: str) -> list[str]:
    """Language-agnostic term extractor: Unicode words + char 3-grams for CJK / code / identifiers."""
    low = (text or "").lower().strip()
    if not low:
        return []
    terms: list[str] = []
    for tok in _WORD_RE.findall(low):
        if len(tok) >= 2:
            terms.append(tok)
        # Add character trigrams for long/non-space scripts (e.g. CJK, compound identifiers)
        if len(tok) >= 4 and not tok.isascii():
            for i in range(len(tok) - 2):
                terms.append(tok[i : i + 3])
    return terms


@dataclass
class MemoryRecord:
    """Single lived episodic record stored independently of any base model architecture."""

    id: int
    t_rel: float
    peer_id: str
    sender: str
    text: str
    i_rel: float = 0.0
    dt_peer: float = 20.0
    dt_omi: float = 20.0
    context_tail: list[dict[str, Any]] = field(default_factory=list)
    consolidated: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MemoryRecord":
        return cls(
            id=int(d.get("id", 0)),
            t_rel=float(d.get("t_rel", 0.0)),
            peer_id=str(d.get("peer_id", d.get("sender", "You"))),
            sender=str(d.get("sender", "You")),
            text=str(d.get("text", "")),
            i_rel=float(d.get("i_rel", 0.0)),
            dt_peer=float(d.get("dt_peer", 20.0)),
            dt_omi=float(d.get("dt_omi", 20.0)),
            context_tail=list(d.get("context_tail") or []),
            consolidated=int(d.get("consolidated", 0)),
        )


class InformationBank:
    """Persistent, model-agnostic episodic store for lived user turns and approved peer exchanges.

    - Completely independent of base LM weights or hidden dimensions (portable across model swaps).
    - Retrieves relevant past memories into Q_omi's context (never into counterfactual P_world).
    - Samples consolidation episodes weighted by realized relational mutual information I_rel
      (not raw world surprisal, avoiding replay of random noise/gibberish).
    """

    def __init__(self, max_records: int = 1024) -> None:
        self.max_records = max(16, int(max_records))
        self.records: list[MemoryRecord] = []
        self._next_id: int = 1
        self._unconsolidated: int = 0
        self._df: dict[str, int] = {}
        self._tf_cache: dict[int, dict[str, float]] = {}

    def __len__(self) -> int:
        return len(self.records)

    @property
    def unconsolidated_count(self) -> int:
        return int(max(0, self._unconsolidated))

    def _index_record(self, rec: MemoryRecord) -> None:
        terms = _extract_terms(rec.text)
        tf: dict[str, float] = {}
        for t in terms:
            tf[t] = tf.get(t, 0.0) + 1.0
        for t in tf:
            self._df[t] = self._df.get(t, 0) + 1
        self._tf_cache[rec.id] = tf

    def _deindex_record(self, rec: MemoryRecord) -> None:
        tf = self._tf_cache.pop(rec.id, None)
        if not tf:
            return
        for t in tf:
            cur = self._df.get(t, 0) - 1
            if cur <= 0:
                self._df.pop(t, None)
            else:
                self._df[t] = cur

    def add(
        self,
        *,
        t_rel: float,
        peer_id: str,
        sender: str,
        text: str,
        i_rel: float = 0.0,
        dt_peer: float = 20.0,
        dt_omi: float = 20.0,
        context_tail: list[dict[str, Any]] | None = None,
        mark_unconsolidated: bool = True,
    ) -> MemoryRecord | None:
        clean = (text or "").strip()
        if not clean:
            return None
        rec = MemoryRecord(
            id=self._next_id,
            t_rel=float(t_rel),
            peer_id=str(peer_id or sender or "You"),
            sender=str(sender or "You"),
            text=clean,
            i_rel=float(i_rel),
            dt_peer=float(max(0.1, dt_peer)),
            dt_omi=float(max(0.1, dt_omi)),
            context_tail=[
                {"sender": str(c.get("sender", "You")), "text": str(c.get("text", "")), "t_rel": float(c.get("t_rel", 0.0))}
                for c in (context_tail or [])[-8:]
                if str(c.get("text", "")).strip()
            ],
            consolidated=0,
        )
        self._next_id += 1
        self.records.append(rec)
        self._index_record(rec)
        if mark_unconsolidated:
            self._unconsolidated += 1

        while len(self.records) > self.max_records:
            old = self.records.pop(0)
            self._deindex_record(old)
        return rec

    def retrieve(
        self,
        query: str,
        *,
        exclude_texts: set[str] | None = None,
        top_k: int = 3,
        min_score: float = 0.16,
    ) -> list[MemoryRecord]:
        """Retrieve top-k non-recent memories matching `query` via TF-IDF cosine similarity."""
        if not self.records or top_k <= 0:
            return []
        q_terms = _extract_terms(query)
        if not q_terms:
            return []

        n_docs = len(self.records)
        q_tf: dict[str, float] = {}
        for t in q_terms:
            q_tf[t] = q_tf.get(t, 0.0) + 1.0

        q_vec: dict[str, float] = {}
        q_norm_sq = 0.0
        for t, cnt in q_tf.items():
            df = self._df.get(t, 0)
            if df <= 0:
                continue
            idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            w = (1.0 + math.log(cnt)) * idf
            q_vec[t] = w
            q_norm_sq += w * w
        if q_norm_sq <= 1e-12:
            return []
        q_norm = math.sqrt(q_norm_sq)

        skip = {t.strip().lower() for t in (exclude_texts or set()) if t and t.strip()}
        scored: list[tuple[float, MemoryRecord]] = []
        for rec in self.records:
            if rec.text.strip().lower() in skip:
                continue
            d_tf = self._tf_cache.get(rec.id)
            if not d_tf:
                continue
            dot = 0.0
            d_norm_sq = 0.0
            for t, cnt in d_tf.items():
                df = self._df.get(t, 1)
                idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
                dw = (1.0 + math.log(cnt)) * idf
                d_norm_sq += dw * dw
                qw = q_vec.get(t)
                if qw is not None:
                    dot += qw * dw
            if dot <= 0.0 or d_norm_sq <= 1e-12:
                continue
            sim = dot / (q_norm * math.sqrt(d_norm_sq))
            if sim >= min_score:
                scored.append((sim, rec))

        scored.sort(key=lambda x: (x[0], x[1].t_rel), reverse=True)
        return [r for _, r in scored[: int(top_k)]]

    @staticmethod
    def format_memory(rec: MemoryRecord) -> str:
        """Compact provenance-preserving memory string for Q_omi context."""
        src = rec.sender if rec.sender not in ("You", "User") else "user"
        return f"[{src}] {rec.text}"

    def sample_for_consolidation(self, rng: np.random.Generator) -> MemoryRecord | None:
        """Sample a lived episode weighted by realized relational MI max(0, i_rel) and freshness."""
        if not self.records:
            return None
        weights = np.array(
            [
                (0.20 + max(0.0, float(r.i_rel))) / (1.0 + 0.5 * float(r.consolidated))
                for r in self.records
            ],
            dtype=np.float64,
        )
        total = float(weights.sum())
        if total <= 1e-12:
            idx = int(rng.integers(0, len(self.records)))
        else:
            weights /= total
            idx = int(rng.choice(len(self.records), p=weights))
        rec = self.records[idx]
        rec.consolidated += 1
        if self._unconsolidated > 0:
            self._unconsolidated -= 1
        return rec

    def vocabulary_overlap(self, other: "InformationBank") -> float:
        """Model-agnostic lexical overlap in [0, 1] between two agents' lived Information Banks."""
        if not self._df or not other._df:
            return 0.5
        a_keys = set(self._df.keys())
        b_keys = set(other._df.keys())
        inter = len(a_keys & b_keys)
        union = len(a_keys | b_keys)
        if union == 0:
            return 0.5
        # Centered at 0.5 when empty; smooth Jaccard lift when overlapping
        return float(min(1.0, max(0.0, 0.35 + 0.65 * (inter / float(union)))))

    def reset(self) -> None:
        self.records.clear()
        self._next_id = 1
        self._unconsolidated = 0
        self._df.clear()
        self._tf_cache.clear()

    def export_state(self) -> dict[str, Any]:
        return {
            "max_records": self.max_records,
            "next_id": self._next_id,
            "unconsolidated": self._unconsolidated,
            "records": [r.to_dict() for r in self.records],
        }

    def load_state(self, st: dict[str, Any]) -> None:
        self.reset()
        if not st:
            return
        self.max_records = max(16, int(st.get("max_records", self.max_records)))
        self._next_id = int(st.get("next_id", 1))
        self._unconsolidated = int(st.get("unconsolidated", 0))
        for raw in st.get("records") or []:
            rec = MemoryRecord.from_dict(raw)
            if rec.text.strip():
                self.records.append(rec)
                self._index_record(rec)
                if rec.id >= self._next_id:
                    self._next_id = rec.id + 1
        while len(self.records) > self.max_records:
            old = self.records.pop(0)
            self._deindex_record(old)

    def migrate_legacy(
        self,
        *,
        episodic_replay: list[dict[str, Any]] | None = None,
        messages: list[dict[str, Any]] | None = None,
        owner_name: str = "You",
    ) -> None:
        """Backward-compatible migration from v1 checkpoints lacking an explicit memory_bank."""
        seen: set[str] = set()
        for ep in episodic_replay or []:
            txt = str(ep.get("text", "")).strip()
            if not txt or txt.lower() in seen:
                continue
            seen.add(txt.lower())
            self.add(
                t_rel=float(ep.get("t_rel", 0.0)),
                peer_id=owner_name,
                sender=owner_name,
                text=txt,
                i_rel=float(ep.get("i_rel", 0.0)),
                dt_peer=float(ep.get("dt_peer", 20.0)),
                dt_omi=float(ep.get("dt_omi", 20.0)),
                context_tail=list(ep.get("context") or []),
                mark_unconsolidated=False,
            )
        for m in messages or []:
            sender = str(m.get("sender", owner_name)).strip() or owner_name
            if sender == "omi":
                continue
            txt = str(m.get("text", "")).strip()
            if not txt or txt.lower() in seen:
                continue
            seen.add(txt.lower())
            self.add(
                t_rel=float(m.get("t_rel", 0.0)),
                peer_id=sender,
                sender=sender,
                text=txt,
                i_rel=0.0,
                dt_peer=float(m.get("dt_prev", 20.0) or 20.0),
                mark_unconsolidated=False,
            )
