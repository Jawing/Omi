"""Live Social Network Portal of Independent Mortal Omis (core/portal.py — Omi 12.0).

True Multi-Agent Relational Reality:
  sum_j I(A_j ; B | W) across independent (User, Omi) nodes connected online!

- Every user owns ONE independent, mortal Omi node (e.g., Omi-You, Omi-Nova, Omi-Sol).
- Each Omi has its OWN OmiChatMind, SpaceTimeResidualModel, energy E(t), adaptive Lagrangian beta,
  and real mortality (alive / dead — no fake shadow copies!).
- Private You <-> Your Omi chat stays strictly private on Omi-You; cross-Omi exchanges happen over
  the shared online Portal under the EXACT same Free-Energy law J, grounding each Omi in shared
  multi-agent social reality and preventing single-user echo loops organically.
"""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom, format_duration
from core.mind import MODE_EXPRESS
from substrates.router import SubstrateRouter


@dataclass
class PortalExchange:
    """Single outward utterance sent between two independent Omis on the online Portal."""

    id: int
    from_omi: str
    to_omi: str
    text: str
    t_rel: float
    i_rel_receiver: float
    receiver_mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "from_omi": self.from_omi,
            "to_omi": self.to_omi,
            "text": self.text,
            "t_rel": round(float(self.t_rel), 2),
            "t_label": format_duration(self.t_rel),
            "i_rel_receiver": round(float(self.i_rel_receiver), 4),
            "receiver_mode": self.receiver_mode,
        }


class OmiPortal:
    """Shared online Portal connecting independent mortal (User, Omi) nodes under unified continuous-time physics."""

    def __init__(
        self,
        physics: ChatPhysicsConfig | None = None,
        substrate_cfg: SubstrateConfig | None = None,
        rl_cfg: RLConfig | None = None,
        *,
        peer_nodes: tuple[tuple[str, str], ...] = (("Omi-Nova", "Nova"), ("Omi-Sol", "Sol")),
        enable_heartbeat: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self.base_physics = copy.deepcopy(physics) if physics is not None else ChatPhysicsConfig()
        self.base_substrate_cfg = copy.deepcopy(substrate_cfg) if substrate_cfg is not None else SubstrateConfig()
        self.base_rl_cfg = copy.deepcopy(rl_cfg) if rl_cfg is not None else RLConfig()
        self._peer_specs = list(peer_nodes)

        # Share ONE read-only SubstrateRouter (single frozen SmolLM2 weights in RAM) across independent Omis!
        self.shared_router = SubstrateRouter(
            self.base_substrate_cfg,
            latent_dim=self.base_physics.latent_dim,
            action_latent_dim=self.base_physics.action_latent_dim,
        )

        self._stop_evt = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._init_network()

        if enable_heartbeat:
            self.start_heartbeat()

    def _init_network(self) -> None:
        self.nodes: dict[str, OmiChatRoom] = {}
        self.exchanges: list[PortalExchange] = []
        self._next_ex_id = 1
        self._portal_tick_count = 0

        # Primary user's Omi
        self.primary = OmiChatRoom(
            physics=self.base_physics,
            substrate_cfg=self.base_substrate_cfg,
            rl_cfg=self.base_rl_cfg,
            node_id="Omi-You",
            owner_name="You",
            router=self.shared_router,
            enable_heartbeat=False,
        )
        self.nodes[self.primary.node_id] = self.primary

        # Independent mortal peer Omis (each has its OWN mind, predictor, energy, beta, mortality!)
        for idx, (nid, owner) in enumerate(self._peer_specs, start=1):
            peer_phy = copy.deepcopy(self.base_physics)
            peer_phy.log_dir = None  # Avoid duplicate trace logs for autonomous peers
            peer_sub = copy.deepcopy(self.base_substrate_cfg)
            peer_sub.max_new_tokens = min(24, int(peer_sub.max_new_tokens))
            peer_rl = copy.deepcopy(self.base_rl_cfg)
            peer_rl.seed = int(self.base_rl_cfg.seed) + idx * 101
            self.nodes[nid] = OmiChatRoom(
                physics=peer_phy,
                substrate_cfg=peer_sub,
                rl_cfg=peer_rl,
                node_id=nid,
                owner_name=owner,
                router=self.shared_router,
                enable_heartbeat=False,
            )

    def register_node(
        self,
        node_id: str,
        owner_name: str,
        *,
        physics: ChatPhysicsConfig | None = None,
        seed: int | None = None,
    ) -> OmiChatRoom:
        """Connect a new independent mortal (User, Omi) node onto the live Portal."""
        with self._lock:
            phy = copy.deepcopy(physics or self.base_physics)
            phy.log_dir = None
            sub = copy.deepcopy(self.base_substrate_cfg)
            sub.max_new_tokens = min(24, int(sub.max_new_tokens))
            rl = copy.deepcopy(self.base_rl_cfg)
            if seed is not None:
                rl.seed = int(seed)
            else:
                rl.seed = int(self.base_rl_cfg.seed) + (len(self.nodes) + 1) * 101
            node = OmiChatRoom(
                physics=phy,
                substrate_cfg=sub,
                rl_cfg=rl,
                node_id=node_id,
                owner_name=owner_name,
                router=self.shared_router,
                enable_heartbeat=False,
            )
            self.nodes[node_id] = node
            return node

    def start_heartbeat(self) -> None:
        if self._hb_thread is not None and self._hb_thread.is_alive():
            return
        self._stop_evt.clear()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, name="omi-portal-hb", daemon=True)
        self._hb_thread.start()

    def stop_heartbeat(self) -> None:
        self._stop_evt.set()
        if self._hb_thread is not None and self._hb_thread.is_alive():
            self._hb_thread.join(timeout=2.0)

    def _heartbeat_loop(self) -> None:
        while not self._stop_evt.wait(timeout=max(0.5, float(self.primary.physics.heartbeat_sec))):
            try:
                self.tick_network()
            except Exception:
                pass

    def _record_exchange(
        self, from_omi: str, to_omi: str, text: str, t_rel: float, i_rel: float, mode: str
    ) -> PortalExchange:
        with self._lock:
            ex = PortalExchange(
                id=self._next_ex_id,
                from_omi=from_omi,
                to_omi=to_omi,
                text=text,
                t_rel=t_rel,
                i_rel_receiver=i_rel,
                receiver_mode=mode,
            )
            self._next_ex_id += 1
            self.exchanges.append(ex)
            if len(self.exchanges) > 60:
                self.exchanges = self.exchanges[-60:]
            return ex

    def exchange_portal_turn(
        self,
        from_omi_id: str,
        to_omi_id: str,
        text: str,
        *,
        dt_override: float | None = None,
        force_reply_mode: int | None = None,
        allow_reply_bounce: bool = True,
    ) -> dict[str, Any]:
        """Deliver an utterance from one independent Omi to another over the Portal under exact J physics."""
        with self._lock:
            src = self.nodes.get(from_omi_id)
            dst = self.nodes.get(to_omi_id)
        if src is None or dst is None or (not src.alive) or (not dst.alive):
            return self.snapshot()

        reply_txt, dst_snap = dst.receive_portal_message(
            from_omi_id, text, dt_override=dt_override, force_mode=force_reply_mode
        )
        self._record_exchange(
            from_omi_id,
            to_omi_id,
            text,
            dst.now(),
            float(dst_snap["metrics"]["i_rel"]),
            str(dst_snap["metrics"]["mode"]),
        )
        if allow_reply_bounce and reply_txt and src.alive:
            _, src_snap = src.receive_portal_message(to_omi_id, reply_txt, dt_override=dt_override)
            self._record_exchange(
                to_omi_id,
                from_omi_id,
                reply_txt,
                src.now(),
                float(src_snap["metrics"]["i_rel"]),
                str(src_snap["metrics"]["mode"]),
            )
        return self.snapshot()

    def send_user_message(
        self,
        text: str,
        *,
        node_id: str = "Omi-You",
        dt_override: float | None = None,
        force_mode: int | None = None,
    ) -> dict[str, Any]:
        """Deliver a private message from a user to their own Omi (strictly You <-> Your Omi)."""
        with self._lock:
            node = self.nodes.get(node_id, self.primary)
        node.send_message(node.owner_name, text, dt_override=dt_override, force_mode=force_mode)
        return self.snapshot()

    def tick_network(
        self,
        *,
        dt_beat_override: float | None = None,
        allow_spontaneous_express: bool = True,
        allow_portal_chatter: bool = True,
    ) -> dict[str, Any]:
        """Advance continuous-time physics across EVERY independent mortal Omi on the Portal without cross-node lock blocking."""
        with self._lock:
            self._portal_tick_count += 1
            tick_idx = self._portal_tick_count
            items = list(self.nodes.items())
            primary_id = self.primary.node_id

        for nid, node in items:
            if not node.alive:
                continue
            if nid == primary_id:
                node.tick_continuous(
                    dt_beat_override=dt_beat_override,
                    allow_spontaneous_express=allow_spontaneous_express,
                )
            else:
                prev_msg_count = len(node.messages)
                node.tick_continuous(
                    dt_beat_override=dt_beat_override,
                    allow_spontaneous_express=(allow_spontaneous_express and allow_portal_chatter),
                )
                if allow_portal_chatter and len(node.messages) > prev_msg_count and node.alive:
                    spont_text = node.messages[-1].text
                    node._append_portal_context("omi", spont_text, node.now())
                    with self._lock:
                        living_targets = [k for k, n in self.nodes.items() if k != nid and n.alive]
                    if living_targets:
                        target_id = living_targets[tick_idx % len(living_targets)]
                        self.exchange_portal_turn(nid, target_id, spont_text, allow_reply_bounce=False)
        return self.snapshot()

    def advance_clock(self, seconds: float) -> dict[str, Any]:
        """Advance shared continuous silence clock across ALL independent Omis on the Portal (+1m..+3d)."""
        return self.tick_network(
            dt_beat_override=max(1.0, float(seconds)),
            allow_spontaneous_express=False,
            allow_portal_chatter=False,
        )

    def set_substrate(self, name: str) -> dict[str, Any]:
        with self._lock:
            for node in self.nodes.values():
                node.set_substrate(name)
            return self.snapshot()

    def configure_api(
        self, *, provider: str, model_id: str, base_url: str = "", api_key: str = "", activate: bool = True
    ) -> dict[str, Any]:
        with self._lock:
            self.primary.configure_api(
                provider=provider, model_id=model_id, base_url=base_url, api_key=api_key, activate=activate
            )
            if activate:
                for nid, node in self.nodes.items():
                    if nid != self.primary.node_id:
                        node.auto_route_substrate = False
            return self.snapshot()

    def update_physics(
        self,
        *,
        metabolic_beta: float | None = None,
        beta_auto: bool | None = None,
        power_budget_rate: float | None = None,
        world_cadence_rate: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.primary.update_physics(
                metabolic_beta=metabolic_beta,
                beta_auto=beta_auto,
                power_budget_rate=power_budget_rate,
                world_cadence_rate=world_cadence_rate,
            )
            return self.snapshot()

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._init_network()
            return self.snapshot()

    def _compute_cross_omi_alignment(self) -> float:
        vecs: list[np.ndarray] = []
        for node in self.nodes.values():
            if not node.alive:
                continue
            v = node.spacetime.world_sem_mean.detach().cpu().numpy()
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-6:
                vecs.append(v / nrm)
        if len(vecs) < 2:
            return 0.0
        sims: list[float] = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                sims.append(float(np.dot(vecs[i], vecs[j])))
        return float(np.mean(sims)) if sims else 0.0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = self.primary.snapshot()
            snap["heartbeat_active"] = bool(self._hb_thread is not None and self._hb_thread.is_alive())
            node_list = [n.node_summary() for n in self.nodes.values()]
            alive_count = sum(1 for n in node_list if n["alive"])
            snap["portal"] = {
                "total_nodes": len(node_list),
                "alive_nodes": alive_count,
                "exchange_count": len(self.exchanges),
                "cross_omi_alignment": round(self._compute_cross_omi_alignment(), 4),
                "nodes": node_list,
                "recent_exchanges": [e.to_dict() for e in self.exchanges[-10:]],
            }
            return snap
