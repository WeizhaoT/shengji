"""DoubleHearts play AI, version 3: dh_ai_v2's search with a small neural network in place of the fast rule.

The search deals the unseen cards at random and plays every deal to the end of the frame. Version 2 lets a hand-written rule
play all four seats there; that rule costs about 47 points a move against the search's own choice, and more or better
training data for a network beside the search no longer helped. Here models/dh_playout_net.npz, a network of about 45,000
weights, plays the four seats. It was trained to choose the play that the search rates best, and costs about 22 points a move.

* It sees what its seat knows: hand, unseen cards, table, voids shown, cards won, exposures. dh_playout_net.c computes it.
* Up to 400 deals per move. After every 40, plays clearly behind the leader (2 standard errors) are dropped.
* Passing and exposing cards are still dh_ai_v2's.

Without a C compiler, numpy or a sound network file, or with settings the network was not trained for, dh_ai_net plays.
Several AIs may think at the same time in different threads: they share only the network's weights, which nobody changes.
"""
from __future__ import annotations

import ctypes
import logging
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import dh_ai_net
import dh_ai_v2 as v2
import playout_kernel
from dh_plays import legal_plays

NUM_WORLDS = 400
FIRST = 400   # deals prepared at once; four times as many when these do not settle it
ROUND = 40    # deals between two checks
BEHIND = 2.0  # standard errors behind the leader at which a play is dropped

ai_dh_trade, ai_dh_expose = v2.ai_dh_trade, v2.ai_dh_expose
_code, _Int, _Double = v2.v1._dh_card_code, ctypes.c_int, ctypes.c_double


def _load_kernel():
    lib = playout_kernel.load("dh_playout_net.c", native=True)
    if lib is not None:
        lib.init()
        lib.net_new.restype = ctypes.c_void_p
        lib.network_play.restype = ctypes.c_float
        lib.net_free.argtypes = [ctypes.c_void_p]
    return lib


KERNEL = _load_kernel()


class PlayoutNet:
    """The network's weights inside the C library."""

    def __init__(self, path):
        import numpy as np
        with np.load(path) as f:
            w = {k: np.ascontiguousarray(f[k], np.float32) for k in f.files}
        names = ("a.weight", "a.bias", "b.weight", "b.bias", "E.weight", "P.weight")
        n1, n2, second = w["a.weight"].shape[0], w["b.weight"].shape[0], None
        if "c.weight" in w:  # a second part looks at every play by itself, see dh_playout_net.c
            second = [w[k] for k in ("c.weight", "c.bias", "d.weight", "d.bias", "e.weight", "e.bias", "E.weight")]
            n3, n4, faces = w["c.weight"].shape[0], w["d.weight"].shape[0], w["E.weight"].shape[1]
            if [x.shape for x in second] != [(n3, 122 + n2 + faces), (n3,), (n4, n3), (n4,), (1, n4), (1,), (159, faces)]:
                raise ValueError(f"{path} is not a playout network")
            w["E.weight"] = w["P.weight"] = np.zeros((159, n2 + 1), np.float32)
        if [w[k].shape for k in names] != [(n1, 214), (n1,), (n2, n1), (n2,), (159, n2 + 1), (159, n2 + 1)]:
            raise ValueError(f"{path} is not a playout network")
        self.pointer = ctypes.c_void_p(KERNEL.net_new(n1, n2, *(w[k].ctypes.data_as(ctypes.c_void_p) for k in names)))
        if not self.pointer:
            raise MemoryError(f"cannot load {path}")
        if second:
            at = [x.ctypes.data_as(ctypes.c_void_p) for x in second]
            if not KERNEL.net_second(self.pointer, n3, n4, faces, *at[:5], ctypes.c_float(second[5][0]), at[6]):
                raise ValueError(f"{path} is too large")

    def __del__(self):
        if getattr(self, "pointer", None) and KERNEL is not None:
            KERNEL.net_free(self.pointer)


def _load() -> Optional[PlayoutNet]:
    """The published network, or None (with the reason in the log)."""
    if KERNEL is None:
        return None
    try:
        return PlayoutNet(dh_ai_net.published_file("dh", "v3"))
    except Exception as e:  # the game must start without the network
        logging.getLogger(__name__).warning("playout network not available, dh_ai_net plays: %s: %s", type(e).__name__, e)
        return None


NET = _load()


class _Position:
    """The arguments of dh_playout_net.c that stay the same while one move is being decided."""

    def __init__(self, room, seat: int):
        t = v2.Table(room, seat)
        won, assets = t.won, [[_code(c) for c in s.assets] for s in room.seats]
        seen = [c for a in assets for c in a] + [c for cs in t.trick for c in cs] + [_code(c) for c in room.seats[seat].hand]

        def count(kind):
            return [sum(v2.KIND[c] == kind for c in a) for a in assets]

        def exposed(*kinds):
            return max((v2.EXPOSED[c] for c in seen if v2.KIND[c] in kinds), default=0)

        value = [sum(10 + 10 * max(0, v2.RANK[c] - 10) for c in a if v2.KIND[c] == v2.HEART) for a in assets]
        counts = (*won.others, *won.doublers, *won.top_exposed, *won.hearts, *t.voids, *count(v2.PIG), *count(v2.SHEEP), *value,
                  exposed(v2.PIG), exposed(v2.SHEEP), exposed(v2.DOUBLER), exposed(v2.HEART, v2.ZERO_HEART))
        self.counts = (_Int * 36)(*counts)
        self.sums = (_Double * 16)(*won.heart_sum, *won.other_sum, *won.pig_sum, *won.doubler_sum)
        self.rules = (_Double * 5)(t.exp, t.get, t.scale, t.hearts, t.scored)
        self.trick = (_Int * 8)(*[c for cs in t.trick for c in (cs + [-1])[:2]])
        self.seat, self.leader, self.first, self.plays, self.block = seat, t.leader, int(t.first_round), len(t.trick), int(t.block_moon)


def _hands(worlds):
    """Deals as one C array: 30 places for every hand, filled up with -1."""
    return (_Int * (120 * len(worlds)))(*[c for world in worlds for h in world for c in h + [-1] * (30 - len(h))])


def score_plays(room, seat: int, num_worlds: Optional[int] = None, race: bool = True, net: Optional[PlayoutNet] = None,
                prior: Optional[Callable[[object, int, list], List[float]]] = None) -> Tuple[list, List[float]]:
    """(distinct legal plays, average result of each in points; -inf: dropped). With one legal play, or a play of 3+ cards, no search
    is made. race=False: no play is dropped (for training labels). prior(room, seat, plays): points added to the results of each play."""
    net = net or NET
    plays = legal_plays(room, seat)
    if len(plays) == 1 or any(len(p) > 2 for p in plays):
        return plays[:1], [0.0]
    most = num_worlds or NUM_WORLDS

    def deal(n):  # the same position always gives the same deals in the same order, so asking for more keeps the first ones
        return [[[_code(c) for c in w[i]] for i in range(4)] for w in v2.v1._dh_sample_worlds(room, seat, num_worlds=n)]

    deals = deal(min(most, FIRST) if race else most)
    at, codes = _Position(room, seat), [(_Int * 2)(*([_code(c) for c in p] + [-1])[:2]) for p in plays]
    extra = prior(room, seat, plays) if prior else [0.0] * len(plays)
    results, live, done = [[] for _ in plays], list(range(len(plays))), 0
    while done < most and len(live) > 1:
        if done == len(deals):
            deals = deal(min(most, 4 * done))
        part = deals[done:done + (ROUND if race else most)]
        hands, out = _hands(part), (_Double * len(part))()
        for k in live:
            KERNEL.rollouts(net.pointer, len(part), hands, at.counts, at.sums, at.rules, seat, seat, at.leader, at.first, at.plays,
                            at.trick, codes[k], at.block, out)
            results[k].extend(x + extra[k] for x in out)
        done += len(part)
        if race and done < most:
            live = [k for k in live if not _behind(results[max(live, key=lambda j: sum(results[j]))], results[k])]
    return plays, [sum(results[k]) / done if k in live else -math.inf for k in range(len(plays))]


def _behind(leader: List[float], other: List[float]) -> bool:
    if other is leader:
        return False
    n = len(leader)
    d = [a - b for a, b in zip(leader, other)]
    mean = sum(d) / n
    return mean > BEHIND * math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n) + 1e-9


def ai_dh_play(room, seat: int, num_worlds: Optional[int] = None) -> List[int]:
    if NET is None or not dh_ai_net.trained_for(room.config):
        return dh_ai_net.ai_dh_play(room, seat)
    plays, scores = score_plays(dh_ai_net.view_for(room, seat), seat, num_worlds)
    return [c.card_id for c in plays[scores.index(max(scores))]]


def network_play(room, seat: int, net: Optional[PlayoutNet] = None) -> Tuple[List[int], float]:
    """(ids the playout network itself would play, its score). Without search it is a weak player; for tests and training."""
    at, out, ids = _Position(room, seat), (_Int * 2)(), {}
    hands = _hands([[[_code(c) for c in s.hand] for s in room.seats]])
    value = KERNEL.network_play((net or NET).pointer, hands, at.counts, at.rules, seat, at.leader, at.first, at.plays, at.trick, out)
    for c in room.seats[seat].hand:
        ids.setdefault(_code(c), []).append(c.card_id)
    return [ids[c].pop() for c in out if c >= 0], value


def faces(codes) -> tuple:
    """A play of one or two cards by what is printed on them (cards that no longer exist: -1)."""
    return tuple(sorted(c // 3 for c in codes if c >= 0))


def network_scores(room, seat: int, net: PlayoutNet) -> Dict[tuple, float]:
    """{faces of a play: the network's score} for every play of `seat`."""
    at, out, value = _Position(room, seat), (_Int * 1200)(), (ctypes.c_float * 600)()
    hands = _hands([[[_code(c) for c in s.hand] for s in room.seats]])
    n = KERNEL.network_scores(net.pointer, hands, at.counts, at.rules, seat, at.leader, at.first, at.plays, at.trick, out, value)
    return {faces(out[2 * i:2 * i + 2]): value[i] for i in range(n)}
