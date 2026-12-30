"""Multi-agent peer network sharing one frozen base model with isolated per-agent adapters and checkpoints."""

from __future__ import annotations

import copy
import math
import os
import threading
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import numpy as np

from config import DEFAULT_STATE_PATH, ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom, format_duration
from core.checkpoint import create_portal_backup, load_portal_checkpoint, save_portal_checkpoint
from substrates.router import SubstrateRouter


@dataclass
class PortalExchange:
    """Single message exchanged between two connected peer agents."""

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
    """Peer network of independent agents with user-controlled connections, compatibility scoring, and persistence."""

    @classmethod
    def create(
        cls,
        *,
        substrate: str = "hf_instruct",
        hf_model: str | None = None,
        device: str = "auto",
        log_dir: str | None = "runs/omi_chat",
        state_path: str | None = None,
        enable_heartbeat: bool = False,
    ) -> OmiPortal:
        """Build a configured OmiPortal from CLI/server startup arguments."""
        sub_cfg = SubstrateConfig(active_substrate=substrate, device=device)
        sub_cfg.apply_model_override(hf_model)
        return cls(
            physics=ChatPhysicsConfig(log_dir=log_dir, state_path=state_path),
            substrate_cfg=sub_cfg,
            rl_cfg=RLConfig(),
            enable_heartbeat=enable_heartbeat,
            state_path=state_path,
        )

    def __init__(
        self,
        physics: ChatPhysicsConfig | None = None,
        substrate_cfg: SubstrateConfig | None = None,
        rl_cfg: RLConfig | None = None,
        *,
        peer_nodes: tuple[tuple[str, str, bool], ...] = (
            ("peer-1", "Peer 1", False),
            ("peer-2", "Peer 2", False),
            ("peer-3", "Peer 3", False),
        ),
        router: SubstrateRouter | None = None,
        enable_heartbeat: bool = False,
        state_path: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.base_physics = copy.deepcopy(physics) if physics is not None else ChatPhysicsConfig()
        self.base_substrate_cfg = copy.deepcopy(substrate_cfg) if substrate_cfg is not None else SubstrateConfig()
        self.base_rl_cfg = copy.deepcopy(rl_cfg) if rl_cfg is not None else RLConfig()
        self._peer_specs = list(peer_nodes)
        self.state_path: str | None = state_path or self.base_physics.state_path
        self.last_saved_info: dict[str, Any] = {}

        # Share one frozen base model in RAM/VRAM with isolated per-node Delta_psi adapters
        self.shared_router = router or SubstrateRouter(self.base_substrate_cfg)

        self._stop_evt = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._init_network()

        if self.state_path and os.path.exists(self.state_path):
            self.load_state(self.state_path)

        if enable_heartbeat:
            self.start_heartbeat()

    def _init_network(self) -> None:
        self.nodes: dict[str, OmiChatRoom] = {}
        self.friends: dict[str, set[str]] = {}
        self.exchanges: list[PortalExchange] = []
        self.pair_mi: dict[tuple[str, str], float] = {}
        self.pair_turns: dict[tuple[str, str], int] = {}
        self._next_ex_id = 1
        self._portal_tick_count = 0

        self.primary = OmiChatRoom(
            physics=self.base_physics,
            substrate_cfg=self.base_substrate_cfg,
            rl_cfg=self.base_rl_cfg,
            node_id="local",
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

    def _maybe_autosave(self) -> None:
        if self.state_path:
            with suppress(OSError):
                self.save_state(self.state_path)

    def autosave(self) -> None:
        """Persist current portal state to state_path when disk persistence is enabled."""
        self._maybe_autosave()

    def save_state(self, path: str | None = None) -> dict[str, Any]:
        target = path or self.state_path or DEFAULT_STATE_PATH
        info = save_portal_checkpoint(self, target)
        self.last_saved_info = info
        return info

    def create_backup(self, backup_dir: str | None = None) -> dict[str, Any]:
        info = create_portal_backup(self, backup_dir=backup_dir)
        return info

    def load_state(self, path: str | None = None) -> dict[str, Any]:
        target = path or self.state_path or DEFAULT_STATE_PATH
        return load_portal_checkpoint(self, target)

    def add_friend(self, peer_node_id: str, *, node_id: str = "local") -> dict[str, Any]:
        with self._lock:
            if node_id in self.nodes and peer_node_id in self.nodes and peer_node_id != node_id:
                added = peer_node_id not in self.friends.setdefault(node_id, set())
                self.friends.setdefault(node_id, set()).add(peer_node_id)
                self.friends.setdefault(peer_node_id, set()).add(node_id)
                if added:
                    nd = self.nodes[node_id]
                    nd.logger.log(
                        "peer_connect",
                        {
                            "node_id": node_id,
                            "peer_id": peer_node_id,
                            "step": nd.step_count,
                            "t_rel": round(nd.now(), 2),
                            "friend_count": len(self.friends[node_id]),
                        },
                    )
            self._maybe_autosave()
            return self.snapshot()

    def remove_friend(self, peer_node_id: str, *, node_id: str = "local") -> dict[str, Any]:
        with self._lock:
            was_connected = peer_node_id in self.friends.get(node_id, set())
            self.friends.get(node_id, set()).discard(peer_node_id)
            self.friends.get(peer_node_id, set()).discard(node_id)
            if node_id in self.nodes:
                nd = self.nodes[node_id]
                nd.drop_peer(peer_node_id)
                if was_connected:
                    nd.logger.log(
                        "peer_disconnect",
                        {
                            "node_id": node_id,
                            "peer_id": peer_node_id,
                            "step": nd.step_count,
                            "t_rel": round(nd.now(), 2),
                            "friend_count": len(self.friends.get(node_id, set())),
                        },
                    )
            if peer_node_id in self.nodes:
                self.nodes[peer_node_id].drop_peer(node_id)
            self._maybe_autosave()
            return self.snapshot()

    def is_friend(self, a: str, b: str) -> bool:
        with self._lock:
            return b in self.friends.get(a, set())

    @staticmethod
    def _pair_key(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    def compute_compatibility(self, id_a: str, id_b: str) -> float:
        """Model-agnostic compatibility in [0, 1]: realized pairwise MI blended with InformationBank, adapter, and cadence prior."""
        with self._lock:
            na = self.nodes.get(id_a)
            nb = self.nodes.get(id_b)
            pk = self._pair_key(id_a, id_b)
            turns = int(self.pair_turns.get(pk, 0))
            real_mi = float(self.pair_mi.get(pk, 0.0))
        if na is None or nb is None:
            return 0.5

        mem_sim = na.memory.vocabulary_overlap(nb.memory)
        adapter_sim = self.shared_router.get().adapter_compatibility(id_a, id_b)
        pa = na.spacetime._get_peer(na.owner_name)
        pb = nb.spacetime._get_peer(nb.owner_name)
        sig_sum = max(0.5, pa.pub_sigma_t + pb.pub_sigma_t)
        cadence_sim = math.exp(-0.5 * ((pa.pub_mu_t - pb.pub_mu_t) / sig_sum) ** 2)
        prior = float(np.clip(0.40 * adapter_sim + 0.35 * mem_sim + 0.25 * cadence_sim, 0.0, 1.0))

        if turns <= 0:
            return prior
        mi_score = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 1.5 * real_mi))))
        w_real = float(turns) / float(turns + 2.0)
        return float(np.clip((1.0 - w_real) * prior + w_real * mi_score, 0.0, 1.0))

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
        self._maybe_autosave()

    def _heartbeat_loop(self) -> None:
        while not self._stop_evt.wait(timeout=max(0.5, float(self.primary.physics.heartbeat_sec))):
            try:
                self.tick_network()
            except Exception as exc:
                self.primary.logger.log("portal_heartbeat_error", {"error": f"{type(exc).__name__}: {exc}"})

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

            # Symmetric pairwise realized MI update
            pk = self._pair_key(from_omi, to_omi)
            cnt = self.pair_turns.get(pk, 0)
            prev = self.pair_mi.get(pk, 0.0)
            alpha = 1.0 / float(cnt + 1) if cnt < 4 else 0.25
            self.pair_mi[pk] = (1.0 - alpha) * prev + alpha * float(i_rel)
            self.pair_turns[pk] = cnt + 1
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
        node_id: str = "local",
        dt_override: float | None = None,
        force_mode: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            node = self.nodes.get(node_id, self.primary)
        turn_snap = node.send_message(node.owner_name, text, dt_override=dt_override, force_mode=force_mode)
        self._maybe_autosave()
        return self.snapshot(primary_snap=turn_snap if node.node_id == self.primary.node_id else None)

    def grant_energy(self, amount: float = 1.0, *, node_id: str = "local") -> dict[str, Any]:
        with self._lock:
            node = self.nodes.get(node_id, self.primary)
        node.grant_energy(amount)
        self._maybe_autosave()
        return self.snapshot()

    def set_paused(self, paused: bool, *, node_id: str = "local") -> dict[str, Any]:
        with self._lock:
            node = self.nodes.get(node_id, self.primary)
        node.set_paused(paused)
        self._maybe_autosave()
        return self.snapshot()

    def tick_network(
        self,
        *,
        dt_beat_override: float | None = None,
        allow_spontaneous_express: bool = True,
        allow_portal_chatter: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            self._portal_tick_count += 1
            tick_idx = self._portal_tick_count
            items = list(self.nodes.items())
            primary_id = self.primary.node_id

        for nid, node in items:
            if not node.is_active:
                node.tick_continuous(
                    dt_beat_override=dt_beat_override,
                    allow_spontaneous_express=False,
                    allow_idle_consolidate=False,
                )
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
                prev_last_id = node.messages[-1].id if node.messages else 0
                node.tick_continuous(
                    dt_beat_override=dt_beat_override,
                    allow_spontaneous_express=can_chatter,
                )
                new_msgs = [m for m in node.messages if m.id > prev_last_id]
                if can_chatter and new_msgs and node.is_active:
                    spont_text = new_msgs[-1].text
                    target_id = friend_ids[tick_idx % len(friend_ids)]
                    self.exchange_portal_turn(
                        nid, target_id, spont_text, allow_reply_bounce=False, require_friendship=True
                    )
        return self.snapshot()

    def advance_clock(self, seconds: float, *, simulate: bool = True) -> dict[str, Any]:
        """True continuous-time Gillespie fast-forward across all active agents (+1m..+3d)."""
        sec = max(1.0, float(seconds))
        with self._lock:
            items = list(self.nodes.items())
            primary_id = self.primary.node_id

        self.primary.advance_clock(sec, simulate=simulate)

        friend_exp_budget = (2 if self.primary.router.get().tier == "micro" else 1) if simulate else 0
        for idx, (nid, node) in enumerate(items):
            if nid == primary_id:
                continue
            with self._lock:
                friend_ids = [
                    k for k in self.friends.get(nid, set())
                    if k in self.nodes and self.nodes[k].is_active
                ]
            prev_last_id = node.messages[-1].id if node.messages else 0
            peer_max_exp = (min(1, friend_exp_budget) if friend_ids else 0) if simulate else 0
            node.advance_clock(sec, simulate=simulate, max_express=peer_max_exp)
            new_msgs = [m for m in node.messages if m.id > prev_last_id]
            if simulate and friend_ids and new_msgs:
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
        self._maybe_autosave()
        return self.snapshot()

    def set_substrate(self, name: str, *, readapt_steps: int = 0) -> dict[str, Any]:
        if name not in self.shared_router.substrates:
            raise ValueError(f"Unknown substrate: {name}")
        with self._lock:
            nodes = list(self.nodes.values())
        if self.shared_router.active_name != name:
            for node in nodes:
                node._stash_active_adapter()
            self.shared_router.set_active(name)
        for node in nodes:
            node.set_substrate(name, readapt_steps=readapt_steps)
        self._maybe_autosave()
        return self.snapshot()

    def readapt_all(self, *, steps: int = 4) -> dict[str, Any]:
        """Warm re-adapt all active nodes' Delta_psi from their model-agnostic InformationBanks D_i."""
        with self._lock:
            nodes = list(self.nodes.values())
        for node in nodes:
            if len(node.memory) > 0:
                node.readapt_to_substrate(steps=steps)
        self._maybe_autosave()
        return self.snapshot()

    def update_physics(
        self,
        *,
        metabolic_beta: float | None = None,
        world_cadence_rate: float | None = None,
        energy_regen_per_sec: float | None = None,
    ) -> dict[str, Any]:
        self.primary.update_physics(
            metabolic_beta=metabolic_beta,
            world_cadence_rate=world_cadence_rate,
            energy_regen_per_sec=energy_regen_per_sec,
        )
        self._maybe_autosave()
        return self.snapshot()

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self.shared_router.reset_all_adapters()
            self._init_network()
            self._maybe_autosave()
            return self.snapshot()

    def snapshot(self, *, primary_snap: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            snap = dict(primary_snap) if primary_snap is not None else self.primary.snapshot()
            snap["heartbeat_active"] = bool(self._hb_thread is not None and self._hb_thread.is_alive())
            snap["state_path"] = self.state_path
            snap["last_saved"] = dict(self.last_saved_info)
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
