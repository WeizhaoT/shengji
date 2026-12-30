"""Run an exported network with numpy only (no torch), as the game server would."""
from __future__ import annotations

import itertools
import json
import os
import random
import time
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
        with np.load(path if os.path.exists(path) else env.WEB / path) as f:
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


class Ensemble:
    """The mean output of several networks for the same game (paths separated by commas)."""

    def __init__(self, paths: str):
        self.nets = [NumpyNet(p) for p in paths.split(",")]
        self.config = self.nets[0].config

    def forward(self, v, A, key: Optional[int] = None) -> Dict[str, np.ndarray]:
        outs = [n.forward(v, A, key) for n in self.nets]
        return {k: sum(o[k].reshape(outs[0][k].shape) for o in outs) / len(outs) for k in outs[0]}


class NetAgent(env.Agent):
    """Plays the candidate with the best predicted advantage; other phases use the current AI.

    base, gate: play what `base` would play unless the network prefers another play by more than `gate`
      (points per frame in dh, levels per hand in sj). Use the policy the network was trained to improve.
    risk < 1 ranks by the mean of the worst `risk` share of the predicted return quantiles instead.
    """

    def __init__(self, path: str, risk: float = 1.0, eps: float = 0.0, base: Optional[env.Agent] = None, gate: float = 0.0):
        self.net, self.risk, self.eps, self.rng = Ensemble(path), risk, eps, random.Random(0)
        self.base, self.gate = base, gate / (100.0 if self.net.config["game"] == "dh" else 1.0)

    def scores(self, room, seat: int, cands: List[List]) -> np.ndarray:
        v = ve.encode_state(room, seat)
        blank_unused(v, self.net.config["game"])
        A, legal = ve.encode_actions(room, seat, [[c.alias for c in p] for p in cands])
        out = self.out = self.net.forward(v, A, key=seat)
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


PAIR_CLASS = {pair: k for k, pair in enumerate(itertools.combinations_with_replacement(range(4), 2))}  # as PAIRS in model.py


def apply_belief(ctx: dict, seat: int, logits: np.ndarray) -> None:
    """Shengji: sample hidden hands by the network's opinion instead of the hand-made weights in shengji_bot/belief.py.

    The network was trained to correct what hand sizes and known voids already say, which is what the sampler does by itself,
    so its output only replaces the soft weights. Hard facts stay as they are.
    """
    capacity, slack, groups = ctx["allocation"]
    if any(place == 5 for _, options, _ in groups for places, _, _ in options for place in places):  # cards out of play
        return
    relative = {4: 3, **{(seat + 1 + k) % 4: k for k in range(3)}}  # 0-2 next, opposite, previous seat; 3 kitty
    new = []
    for alias, options, _ in groups:
        known = [relative[s] for s in ctx["others"] for a in ctx["fixed"].get(s, ()) if a == alias]
        w = []
        for places, _, _ in options:
            to = sorted([relative[p] for p in places] + known)
            w.append(logits[ve.CARD_ROW[alias], to[0] if len(to) == 1 else PAIR_CLASS[tuple(to)]])
        w = np.exp(np.maximum(np.array(w) - max(w), -12.0))
        # two copies in different hands can be dealt in two ways
        new.append((alias, [(places, float(x) * (2.0 if len(set(places)) == 2 else 1.0), extra)
                            for (places, _, extra), x in zip(options, w)], 0.0))
    ctx["allocation"], ctx["dealer_void_plans"] = (capacity, slack, new), []


class BlendAgent(NetAgent):
    """Runs the game AI's search and ranks its candidates by w * advantage + (1 - w) * search score (w below 1).

    Both are in the same unit (points per frame, levels per hand).
    deals (sj): the advantage counts like that many sampled deals instead, so that it fades when there is time to sample more.
    In Shengji the network also says which hidden hands are likely (belief=0 turns that off).
    """

    def __init__(self, path: str, w: float = 0.5, worlds: Optional[int] = None, sec: float = 0.15, iters: Optional[int] = None,
                 belief: bool = True, wide=False, deals: Optional[float] = None):
        from .scored_search import ScoredSearch
        super().__init__(path)
        game = self.net.config["game"]
        self.search, self.w, self.budget = ScoredSearch(game, wide), w, dict(worlds=worlds, sec=sec, iters=iters)
        self.deals = deals
        self.belief = None if game == "dh" else belief

    # Everything before the first trick is the game AI's own search or rule, as in the AI this agent is compared with.
    def trade(self, room, seat): return self.search.module.ai_dh_trade(room, seat)
    def expose(self, room, seat): return self.search.module.ai_dh_expose(room, seat)
    def call(self, room, seat): return self.search.module.ai_sj_call(self.search.module.clone_sj_view_for_ai(room, seat), seat)
    def bury(self, room, seat): return self.search.module.ai_sj_bury(self.search.module.clone_sj_view_for_ai(room, seat), seat)

    def play(self, room, seat):
        return self._play_sj(room, seat) if self.belief is not None else self._play_dh(room, seat)

    def _play_dh(self, room, seat):
        ids, found = self.search(room, seat, **self.budget)
        if len(found) < 2:
            return ids
        s, q = np.array([v for _, v in found]), 100.0 * self.scores(room, seat, [p for p, _ in found])
        if not np.isfinite(q).all():
            return ids
        best = int(np.argmax(self.w * (q - q.mean()) + (1 - self.w) * (s - s.mean())))
        return [c.card_id for c in found[best][0]]

    def _play_sj(self, room, seat):
        """The network's opinion is added before the search starts, because the search drops weak plays on the way: scores of plays
        dropped after a few deals cannot be compared with the others afterwards."""
        start, budget = time.perf_counter(), dict(self.budget)
        budget["plays"] = plays = self.search.plays(room, seat)
        if len(plays) > 1:
            q = self.scores(room, seat, plays)
            logits = self.out["belief"].reshape(ve.N_CARDS, 10)
            if np.isfinite(q).all() and (self.w > 0 or self.deals):
                share = 1.0 if self.deals else self.w / (1 - self.w)
                known = {tuple(sorted(c.alias for c in p)): share * float(x) for p, x in zip(plays, q)}
                budget.update(prior=lambda roots: [known[tuple(sorted(c.alias for c in p))] for p in roots], prior_deals=self.deals)
            if self.belief:
                budget["belief"] = lambda ctx: apply_belief(ctx, seat, logits)
            budget["sec"] -= time.perf_counter() - start
        return self.search(room, seat, **budget)[0]


class SetupAgent(env.Agent):
    """Exposes (dh) or calls trump (sj) with a network; `player` does everything else.

    The network was trained to improve the rule in `env.Agent`, so it replaces the rule's choice only when it
    prefers another one by more than `gate` (points per frame in dh, levels per hand in sj).
    """

    def __init__(self, path: str, player: env.Agent, gate: float = 0.0):
        self.net, self.player = NumpyNet(path), player
        self.gate = gate / (100.0 if self.net.config["game"] == "dh" else 1.0)

    def trade(self, room, seat): return self.player.trade(room, seat)
    def bury(self, room, seat): return self.player.bury(room, seat)
    def play(self, room, seat): return self.player.play(room, seat)
    def expose(self, room, seat): return self._choose(room, seat, super().expose(room, seat))
    def call(self, room, seat): return self._choose(room, seat, super().call(room, seat))

    def _choose(self, room, seat, own):
        options = env.setup_options(room, seat)
        if len(options) < 2:
            return own
        alias = {c.card_id: c.alias for c in room.seats[seat].hand}
        names = [sorted(c.alias for c in p) for p in options]
        v = ve.encode_state(room, seat)
        blank_unused(v, self.net.config["game"])
        q = self.net.forward(v, ve.encode_actions(room, seat, names)[0])["adv"]
        best = int(np.argmax(q))
        if q[best] - q[names.index(sorted(alias[i] for i in own))] <= self.gate:
            return own
        return [c.card_id for c in options[best]]
