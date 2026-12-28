"""Run an exported network with numpy only (no torch), as the game server would."""
from __future__ import annotations

import json
import random
from typing import Dict, List, Optional

import numpy as np

import vector_encoder as ve
from . import env

STATE = ve.N_CARDS * ve.X_DIM + 4 * ve.S_DIM + ve.G_DIM


def blank_unused(v: Dict[str, np.ndarray], game: str) -> None:
    """Remove inputs that are constant in training but change in real matches."""
    if game == "dh":
        v["S"][..., ve.S_LEVEL_OR_SCORE] = 0  # match totals do not affect the frame score


class NumpyNet:
    def __init__(self, path: str):
        with np.load(path) as f:
            self.w = {k: f[k].astype(np.float32) for k in f.files if k != "config"}
            self.config = json.loads(str(f["config"]))
        self._history: Dict[int, tuple] = {}

    def _linear(self, name: str, x: np.ndarray) -> np.ndarray:
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def _gru(self, H: np.ndarray, key: Optional[int]) -> np.ndarray:
        """Last hidden state. Steps shared with the previous call for `key` are not repeated."""
        w, n = self.w, self.config["gru"]
        old_H, states = self._history.get(key, (H[:0], [np.zeros(n, np.float32)]))
        m = min(len(old_H), len(H))
        same = (old_H[:m] == H[:m]).all(axis=1)
        keep = m if same.all() else int(np.argmin(same))
        states = states[:keep + 1]
        inp = (H[keep:] / w["h_scale"]) @ w["gru.weight_ih_l0"].T + w["gru.bias_ih_l0"]
        for i in inp:
            h = states[-1]
            g = w["gru.weight_hh_l0"] @ h + w["gru.bias_hh_l0"]
            reset = 1 / (1 + np.exp(-(i[:n] + g[:n])))
            update = 1 / (1 + np.exp(-(i[n:2 * n] + g[n:2 * n])))
            states.append((1 - update) * np.tanh(i[2 * n:] + reset * g[2 * n:]) + update * h)
        if key is not None:
            self._history[key] = (H.copy(), states)
        return states[-1]

    def _norm(self, name: str, x: np.ndarray) -> np.ndarray:
        x = x - x.mean(-1, keepdims=True)
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * self.w[name + ".weight"] + self.w[name + ".bias"]

    def _transformer(self, x: np.ndarray, H: np.ndarray, a: np.ndarray) -> Dict[str, np.ndarray]:
        w, heads, split = self.w, self.config["heads"], ve.N_CARDS * ve.X_DIM
        t = np.concatenate([
            self._linear("in_table", x[None, split:]), self._linear("in_card", x[:split].reshape(ve.N_CARDS, -1)) + w["card_id"],
            self._linear("in_event", H / w["h_scale"]) + w["event_id"][:len(H)], self._linear("in_play", a)])
        n, d = t.shape
        state = n - len(a)
        blocked = np.zeros((n, n), bool)
        blocked[:, state:] = True
        blocked[np.arange(state, n), np.arange(state, n)] = False
        for i in range(self.config["layers"]):
            name = f"blocks.{i}."
            q, k, v = self._linear(name + "qkv", self._norm(name + "ln1", t)).reshape(n, 3, heads, d // heads).transpose(1, 2, 0, 3)
            s = q @ k.transpose(0, 2, 1) / np.float32(np.sqrt(d // heads))
            s[:, blocked] = -np.inf
            s = np.exp(s - s.max(-1, keepdims=True))
            y = (s / s.sum(-1, keepdims=True)) @ v
            t = t + self._linear(name + "proj", y.transpose(1, 0, 2).reshape(n, d))
            t = t + self._linear(name + "down", np.maximum(self._linear(name + "up", self._norm(name + "ln2", t)), 0))
        t = self._norm("ln", t)
        q = self._linear("act_out", t[state:])
        return {"belief": self._linear("belief", t[1:1 + ve.N_CARDS]), "value": self._linear("value", t[0]),
                "adv": q[:, 0], "quantiles": np.sort(q[:, 1:], axis=1)}

    def forward(self, v: Dict[str, np.ndarray], A: np.ndarray, key: Optional[int] = None) -> Dict[str, np.ndarray]:
        w, relu = self.w, lambda x: np.maximum(x, 0)
        x = np.concatenate([v["X"].ravel(), v["S"].ravel(), v["G"]])
        x = np.clip((x - w["x_mean"]) / w["x_std"], -6, 6)
        a = np.clip((A - w["a_mean"]) / w["a_std"], -6, 6)
        if self.config["arch"] == "transformer":
            return self._transformer(x, v["H"], a)
        z = relu(self._linear("fc1", np.concatenate([x, self._gru(v["H"], key)])))
        z = relu(self._linear("fc2", z))
        q = self._linear("act_out", relu(self._linear("act_fc", relu(self._linear("act_z", z) + self._linear("act_a", a)))))
        return {
            "belief": self._linear("belief", z).reshape(ve.N_CARDS, 10), "value": self._linear("value", z),
            "adv": q[:, 0], "quantiles": np.sort(q[:, 1:], axis=1),
        }


class NetAgent(env.Agent):
    """Plays the candidate with the best predicted advantage; other phases use the current AI.

    base, gate: play what `base` would play unless the network prefers another play by more than `gate`
      (points per frame in dh, levels per hand in sj). Use the policy the network was trained to improve.
    risk < 1 ranks by the mean of the worst `risk` share of the predicted return quantiles instead.
    """

    def __init__(self, path: str, risk: float = 1.0, eps: float = 0.0, base: Optional[env.Agent] = None, gate: float = 0.0):
        self.net, self.risk, self.eps, self.rng = NumpyNet(path), risk, eps, random.Random(0)
        self.base, self.gate = base, gate / (100.0 if self.net.config["game"] == "dh" else 1.0)

    def scores(self, room, seat: int, cands: List[List]) -> np.ndarray:
        v = ve.encode_state(room, seat)
        blank_unused(v, self.net.config["game"])
        A, legal = ve.encode_actions(room, seat, [[c.alias for c in p] for p in cands])
        out = self.net.forward(v, A, key=seat)
        q = out["adv"]
        if self.risk < 1:
            n = max(1, int(round(self.risk * out["quantiles"].shape[1])))
            q = out["quantiles"][:, :n].mean(axis=1)
        return np.where(legal, q, -np.inf)

    def play(self, room, seat):
        cands = env.candidates(room, seat)
        if len(cands) == 1:
            best = 0
        elif self.eps and self.rng.random() < self.eps:
            best = self.rng.randrange(len(cands))
        else:
            own, start = None, len(cands)
            if self.base is not None:
                own = self.base.play(room, seat)
                alias = {c.card_id: c.alias for c in room.seats[seat].hand}
                key = sorted(alias[i] for i in own)
                start = next((k for k, p in enumerate(cands) if sorted(c.alias for c in p) == key), start)
                if start == len(cands):
                    cands = cands + [[c for c in room.seats[seat].hand if c.card_id in own]]
            q = self.scores(room, seat, cands)
            best = int(np.argmax(q))
            if own is not None and q[best] - q[start] <= self.gate:
                return own
        return [c.card_id for c in cands[best]]
