"""Python side of sj_playout.c: playing sampled Shengji deals to the end with the fast rule of shengji_ai_v8.

KERNEL is None without a C compiler (see playout_kernel.py); the AI then uses the same rule in Python.
"""
from __future__ import annotations

import ctypes
from typing import List, Optional, Sequence, Tuple

import playout_kernel
import shengji_ai_v4 as v4
from shengji_engine import SCard, kitty_multiplier

KERNEL = playout_kernel.load("sj_playout.c")
_Int, _Short = ctypes.c_int, ctypes.c_short
_Callback = ctypes.CFUNCTYPE(_Int, _Int, _Int, ctypes.POINTER(_Int), ctypes.POINTER(_Int), ctypes.POINTER(_Short), ctypes.POINTER(_Short))


def _ints(values: Sequence[int]):
    return (_Int * max(1, len(values)))(*values)


def _shorts(values: Sequence[int]):
    return (_Short * max(1, len(values)))(*values)


class _TrumpStruct(ctypes.Structure):
    _fields_ = [("es", _Int * 54), ("ord", _Int * 54), ("pts", _Int * 54), ("ace", _Int * 54), ("callback", _Callback)]


class Trump:
    """Card tables of one trump suit and rank."""

    def __init__(self, ts: Optional[str], tr: str):
        self.ts, self.tr = ts, tr
        self.aliases, self.index, self.es, self.ord, self.pts, _, _, ace = v4._build_alias_tables(ts, tr)
        self.c = _TrumpStruct((_Int * 54)(*self.es), (_Int * 54)(*self.ord), (_Int * 54)(*self.pts),
                              (_Int * 54)(*map(int, ace)), _Callback(self._rare))

    def _rare(self, kind, n, seats, lengths, cards, out) -> int:
        groups, k = [], 0
        for i in range(n):
            groups.append([cards[j] for j in range(k, k + lengths[i])])
            k += lengths[i]
        if kind == 0:
            return v4._resolve_trick_i([(seats[i], groups[i]) for i in range(n)], self.ts, self.tr, self.es, self.ord, self.aliases)
        owed = v4._required_pairs_i(*([(self.ord[a], a) for a in g] for g in groups), True)
        for i, a in enumerate(owed):
            out[i] = a
        return len(owed)

    def kitty_multiplier(self, lead: Sequence[int]) -> int:
        return kitty_multiplier([SCard(j, self.aliases[a]) for j, a in enumerate(lead)], self.ts, self.tr)


_trumps: dict = {}


def trump(ts: Optional[str], tr: str) -> Trump:
    t = _trumps.get((ts, tr))
    if t is None:
        t = _trumps[ts, tr] = Trump(ts, tr)
    return t


def playout(t: Trump, hands: Sequence[List[int]], trick: Sequence[Tuple[int, List[int]]], play: List[int], voids: Sequence[int],
            left: Sequence[int], top: Sequence[int], score: int, seat: int, dealer_team: int, kitty_points: int, weights, kernel=None) -> int:
    """Defenders' points, kitty included, after `seat` plays `play` (empty: the rule's choice) and the rule plays on.

    A throw must already be reduced to what the other hands let through. `weights`: PARAMS as a C array.
    `kernel`: another compiled rule (sj_playout_v10.c) in place of KERNEL.
    """
    last, n_last, last_winner = (_Short * 40)(), _Int(), _Int()
    score = (kernel or KERNEL).playout(
        ctypes.byref(t.c), _shorts([a for h in hands for a in h]), _ints([len(h) for h in hands]), ctypes.byref(_Int(len(trick))),
        _ints([s for s, _ in trick]), _ints([len(cs) for _, cs in trick]), _shorts([a for _, cs in trick for a in cs]),
        _shorts(play), len(play), _ints(voids), _ints(left), _ints(top), score, seat, dealer_team, kitty_points, weights,
        last, ctypes.byref(n_last), ctypes.byref(last_winner))
    if (last_winner.value & 1) != dealer_team and n_last.value and kitty_points > 0:
        score += kitty_points * t.kitty_multiplier(last[:n_last.value])
    return score


def choose(t: Trump, hand: List[int], trick, voids, top, seat: int, dealer_team: int, kitty_points: int, weights) -> List[int]:
    """The rule's own play."""
    out = (_Short * 40)()
    n = KERNEL.choose(ctypes.byref(t.c), _shorts(hand), len(hand), len(trick), _ints([s for s, _ in trick]),
                      _ints([len(cs) for _, cs in trick]), _shorts([a for _, cs in trick for a in cs]), _ints(voids), _ints(top),
                      seat, dealer_team, kitty_points, weights, out)
    return out[:n]
