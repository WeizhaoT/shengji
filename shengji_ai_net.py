"""Shengji AI: shengji_ai_v10's search combined with a neural network, the strongest one here.

The network (models/sj_net_v10.npz, numpy, no torch) was trained on what this search thinks of 390,000 positions. It helps twice:

* Its opinion of each play counts like DEALS sampled deals before the search starts. The more deals the search adds, the less it matters.
* It says which hidden hands are likely, and the search samples from those.

Calling trump and burying are version 10's. Without numpy, a sound network file or a C compiler, and with other than two decks,
version 10 plays alone. Several AIs may think at the same time in different threads: they share only read-only weights.
"""
from __future__ import annotations

import logging
import math
import os
import time
from typing import List, Optional

import shengji_ai_v10 as v10
import shengji_ai_v8 as v8
from sj_plays import legal_plays

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one core per AI that is thinking; must be set before numpy is imported

DEALS = 30  # measured: this many sampled deals are as accurate as the network

clone_sj_view_for_ai, ai_sj_call, ai_sj_bury, fast_play = v10.clone_sj_view_for_ai, v10.ai_sj_call, v10.ai_sj_bury, v10.fast_play


def _load():
    """The network with read-only weights, or None (with the reason in the log)."""
    try:
        from dh_ai_net import published_file
        from training.runtime import NumpyNet
        net = NumpyNet(str(published_file("sj", "best")))
        for w in net.w.values():
            w.flags.writeable = False
        return net
    except Exception as e:  # the game must start without the network
        logging.getLogger(__name__).warning("Shengji network not available, shengji_ai_v10 plays alone: %s: %s", type(e).__name__, e)
        return None


NET = _load()


def _names(play) -> tuple:
    return tuple(sorted(c.alias for c in play))


def usable(room) -> bool:
    return NET is not None and v10.KERNEL is not None and room.config.num_decks == 2


def advice(room, seat: int, plays: list) -> dict:
    """What the network adds to shengji_ai_v8.ai_sj_play: its opinion of the plays and its guess of the hidden hands."""
    options = {}
    if len(plays) > 1:
        import vector_encoder as ve
        from training.runtime import apply_belief
        actions, legal = ve.encode_actions(room, seat, [[c.alias for c in p] for p in plays])
        out = NET.forward(ve.encode_state(room, seat), actions)
        opinion = {_names(p): float(x) for p, x in zip(plays, out["adv"])}
        if legal.all() and all(map(math.isfinite, opinion.values())):
            options.update(prior=lambda roots: [opinion[_names(p)] for p in roots], prior_deals=DEALS)
        options["belief"] = lambda ctx: apply_belief(ctx, seat, out["belief"].reshape(ve.N_CARDS, 10))
    return options


def ai_sj_play(room, seat: int, time_budget_s: float = 2.2, max_iters: Optional[int] = None) -> List[int]:
    if not usable(room):
        return v10.ai_sj_play(room, seat, time_budget_s, max_iters)
    start = time.perf_counter()
    plays = legal_plays(room, seat, more=True)
    options = advice(room, seat, plays)
    left = time_budget_s - (time.perf_counter() - start)
    return v8.ai_sj_play(room, seat, left, max_iters, plays=plays, rule=v10.RULE, **options)
