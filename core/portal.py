"""Live Social Network Portal of Independent Omis with Human-Controlled Friend Circle & Compatibility (Omi 13.0).

Human Sovereignty + Exact sum_{j in N(i)} I(A_j ; B_i | W):
  - Humans explicitly control who is in their Friend Circle N(Omi-You) (Add Friend / Remove).
  - Your Omi socializes meaningfully ONLY within your added Friend Circle!
  - Discoverable peers outside your circle expose lightweight mutual-information compatibility scores
    so humans can decide whether to bridge and add them to their circle.
  - Every Omi runs on honest 6-term physical fuel (auto-pausing cleanly at E = 0 until resupplied by its human,
    or manually paused at 0.000 watts anytime) with unified speaker-tagged memory and per-peer sum_j clocks.
"""

from __future__ import annotations

import copy
import math
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom, format_duration
from substrates.router import SubstrateRouter


@dataclass
class PortalExchange:
    """Single outward utterance exchanged between two connected Friend-Circle Omis on the Portal."""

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
    """Shared online Portal with human-controlled Friend Circle, compatibility discovery & honest physical fuel."""

    def __init__(
        self,
        physics: ChatPhysicsConfig | None = None,
        substrate_cfg: SubstrateConfig | None = None,
        rl_cfg: RLConfig | None = None,
        *,
        peer_nodes: tuple[tuple[str, str, bool], ...] = (
            ("Omi-Nova", "Nova", True),    # In your Friend Circle from start
            ("Omi-Sol", "Sol", False),     # Discoverable peer (human chooses whether to add!)
            ("Omi-Kai", "Kai", False),     # Discoverable peer (human chooses whether to add!)
        ),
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
        self.friends: dict[str, set[str]] = {}
        self.exchanges: list[PortalExchange] = []
        self._next_ex_id = 1
        self._portal_tick_count = 0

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
        self.friends[self.primary.node_id] = set()

        for idx, spec in enumerate(self._peer_specs, start=1):
            nid, owner = spec[0], spec[1]
            is_initial_friend = bool(spec[2]) if len(spec) > 2 else False
            peer_phy = copy.deepcopy(self.base_physics)
            peer_phy.log_dir = None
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
            self.friends[nid] = set()
            if is_initial_friend:
                self.friends[self.primary.node_id].add(nid)
                self.friends[nid].add(self.primary.node_id)

    def register_node(
        self,
        node_id: str,
        owner_name: str,
        *,
        is_friend: bool = False,
        physics: ChatPhysicsConfig | None = None,
        seed: int | None = None,
    ) -> OmiChatRoom:
        with self._lock:
            phy = copy.deepcopy(physics or self.base_physics)
            phy.log_dir = None
            sub = copy.deepcopy(self.base_substrate_cfg)
            sub.max_new_tokens = min(24, int(sub.max_new_tokens))
            rl = copy.deepcopy(self.base_rl_cfg)
            rl.seed = int(seed) if seed is not None else int(self.base_rl_cfg.seed) + (len(self.nodes) + 1) * 101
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
            self.friends.setdefault(node_id, set())
            if is_friend:
                self.friends[self.primary.node_id].add(node_id)
                self.friends[node_id].add(self.primary.node_id)
            return node

    def add_friend(self, peer_node_id: str, *, node_id: str = "Omi-You") -> dict[str, Any]:
        """Human final say: add a peer Omi into your active Friend Circle N(i)."""
        with self._lock:
            if node_id in self.nodes and peer_node_id in self.nodes and peer_node_id != node_id:
                self.friends.setdefault(node_id, set()).add(peer_node_id)
                self.friends.setdefault(peer_node_id, set()).add(node_id)
            return self.snapshot()

    def remove_friend(self, peer_node_id: str, *, node_id: str = "Omi-You") -> dict[str, Any]:
        """Human final say: remove a peer Omi from your active Friend Circle N(i)."""
        with self._lock:
            self.friends.get(node_id, set()).discard(peer_node_id)
            self.friends.get(peer_node_id, set()).discard(node_id)
            return self.snapshot()

    def is_friend(self, a: str, b: str) -> bool:
        with self._lock:
            return b in self.friends.get(a, set())

    def compute_compatibility(self, id_a: str, id_b: str) -> float:
        """Lightweight mutual-information compatibility score in [0, 1] between two Omis (semantic + cadence closeness)."""
        with self._lock:
            na = self.nodes.get(id_a)
            nb = self.nodes.get(id_b)
        if na is None or nb is None:
            return 0.5
        va = na.spacetime.global_sem_signature()
        vb = nb.spacetime.global_sem_signature()
        n1, n2 = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        sem_sim = 0.5 * (float(np.dot(va, vb)) + 1.0) if (n1 > 1e-6 and n2 > 1e-6) else 0.5

        pa = na.spacetime._get_peer(na.owner_name)
        pb = nb.spacetime._get_peer(nb.owner_name)
        sig_sum = max(0.5, pa.pub_sigma_t + pb.pub_sigma_t)
        cadence_sim = math.exp(-0.5 * ((pa.pub_mu_t - pb.pub_mu_t) / sig_sum) ** 2)
        return float(np.clip(0.65 * sem_sim + 0.35 * cadence_sim, 0.0, 1.0))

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
        require_friendship: bool = True,
    ) -> dict[str, Any]:
        """Deliver an utterance between two connected Friend-Circle Omis under exact J physics."""
        with self._lock:
            src = self.nodes.get(from_omi_id)
            dst = self.nodes.get(to_omi_id)
            connected = (not require_friendship) or (to_omi_id in self.friends.get(from_omi_id, set()))
        if src is None or dst is None or (not connected) or (not src.is_active) or (not dst.is_active):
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
        if allow_reply_bounce and reply_txt and src.is_active:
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
        with self._lock:
            node = self.nodes.get(node_id, self.primary)
        node.send_message(node.owner_name, text, dt_override=dt_override, force_mode=force_mode)
        return self.snapshot()

    def grant_energy(self, amount: float = 1.0, *, node_id: str = "Omi-You") -> dict[str, Any]:
        with self._lock:
            node = self.nodes.get(node_id, self.primary)
        node.grant_energy(amount)
        return self.snapshot()

    def set_paused(self, paused: bool, *, node_id: str = "Omi-You") -> dict[str, Any]:
        with self._lock:
            node = self.nodes.get(node_id, self.primary)
        node.set_paused(paused)
        return self.snapshot()

    def tick_network(
        self,
        *,
        dt_beat_override: float | None = None,
        allow_spontaneous_express: bool = True,
        allow_portal_chatter: bool = True,
    ) -> dict[str, Any]:
        """Advance continuous-time physics across all active Omis; portal chatter flows ONLY across human-added friends!"""
        with self._lock:
            self._portal_tick_count += 1
            tick_idx = self._portal_tick_count
            items = list(self.nodes.items())
            primary_id = self.primary.node_id

        for nid, node in items:
            if not node.is_active:
                continue
            if nid == primary_id:
                node.tick_continuous(
                    dt_beat_override=dt_beat_override,
                    allow_spontaneous_express=allow_spontaneous_express,
                )
            else:
                with self._lock:
                    friend_ids = [
                        k for k in self.friends.get(nid, set())
                        if k in self.nodes and self.nodes[k].is_active
                    ]
                can_chatter = allow_spontaneous_express and allow_portal_chatter and bool(friend_ids)
                prev_msg_count = len(node.messages)
                node.tick_continuous(
                    dt_beat_override=dt_beat_override,
                    allow_spontaneous_express=can_chatter,
                )
                if can_chatter and len(node.messages) > prev_msg_count and node.is_active:
                    spont_text = node.messages[-1].text
                    target_id = friend_ids[tick_idx % len(friend_ids)]
                    self.exchange_portal_turn(
                        nid, target_id, spont_text, allow_reply_bounce=False, require_friendship=True
                    )
        return self.snapshot()

    def advance_clock(self, seconds: float, *, simulate: bool = True) -> dict[str, Any]:
        """True continuous-time Gillespie fast-forward across all active Omis (+1m..+3d).

        Simulates Omi-You's genuine spontaneous messages (shown in chat with exact time dividers!),
        thinking, PPO learning, fuel burn / E=0 Auto-Pause, AND connected Friend-Circle Portal exchanges.
        """
        sec = max(1.0, float(seconds))
        with self._lock:
            items = list(self.nodes.items())
            primary_id = self.primary.node_id

        # 1. Fast-forward Omi-You first (emits any genuine spontaneous messages into personal chat!)
        self.primary.advance_clock(sec, simulate=simulate)

        # 2. Fast-forward peer Omis; deliver any spontaneous messages from connected friends onto the Portal!
        friend_exp_budget = (2 if self.primary.router.get().tier == "micro" else 1) if simulate else 0
        for idx, (nid, node) in enumerate(items):
            if nid == primary_id:
                continue
            with self._lock:
                friend_ids = [
                    k for k in self.friends.get(nid, set())
                    if k in self.nodes and self.nodes[k].is_active
                ]
            prev_len = len(node.messages)
            # Only spend LLM outward generation on connected friends within the per-click budget!
            peer_max_exp = (min(1, friend_exp_budget) if friend_ids else 0) if simulate else 0
            node.advance_clock(sec, simulate=simulate, max_express=peer_max_exp)
            if simulate and friend_ids and len(node.messages) > prev_len:
                new_msgs = node.messages[prev_len:]
                friend_exp_budget = max(0, friend_exp_budget - len(new_msgs))
                for m_idx, msg in enumerate(new_msgs):
                    target_id = friend_ids[(idx + m_idx) % len(friend_ids)]
                    if self.nodes[target_id].is_active:
                        self.exchange_portal_turn(
                            nid,
                            target_id,
                            msg.text,
                            allow_reply_bounce=False,
                            require_friendship=True,
                        )
        return self.snapshot()

    def set_substrate(self, name: str) -> dict[str, Any]:
        with self._lock:
            nodes = list(self.nodes.values())
        for node in nodes:
            node.set_substrate(name)
        return self.snapshot()

    def configure_api(
        self, *, provider: str, model_id: str, base_url: str = "", api_key: str = "", activate: bool = True
    ) -> dict[str, Any]:
        self.primary.configure_api(
            provider=provider, model_id=model_id, base_url=base_url, api_key=api_key, activate=activate
        )
        return self.snapshot()

    def update_physics(
        self,
        *,
        metabolic_beta: float | None = None,
        world_cadence_rate: float | None = None,
    ) -> dict[str, Any]:
        self.primary.update_physics(
            metabolic_beta=metabolic_beta,
            world_cadence_rate=world_cadence_rate,
        )
        return self.snapshot()

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._init_network()
            return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = self.primary.snapshot()
            snap["heartbeat_active"] = bool(self._hb_thread is not None and self._hb_thread.is_alive())
            primary_id = self.primary.node_id
            my_friends = set(self.friends.get(primary_id, set()))

            friends_list: list[dict[str, Any]] = []
            discover_list: list[dict[str, Any]] = []
            all_nodes: list[dict[str, Any]] = []

            for nid, node in self.nodes.items():
                summary = node.node_summary()
                summary["is_self"] = (nid == primary_id)
                summary["is_friend"] = (nid in my_friends)
                summary["compatibility"] = (
                    1.0 if nid == primary_id else round(self.compute_compatibility(primary_id, nid), 3)
                )
                all_nodes.append(summary)
                if nid != primary_id:
                    if nid in my_friends:
                        friends_list.append(summary)
                    else:
                        discover_list.append(summary)

            # Sort recommendations by highest mutual-information compatibility
            discover_list.sort(key=lambda d: float(d["compatibility"]), reverse=True)
            active_count = sum(1 for n in all_nodes if n["active"])

            snap["portal"] = {
                "total_nodes": len(all_nodes),
                "active_nodes": active_count,
                "friend_count": len(friends_list),
                "exchange_count": len(self.exchanges),
                "nodes": all_nodes,
                "friends": friends_list,
                "recommendations": discover_list,
                "recent_exchanges": [e.to_dict() for e in self.exchanges[-10:]],
            }
            return snap
