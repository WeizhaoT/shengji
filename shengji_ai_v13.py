"""Shengji AI, version 13: version 12 whose sampled deals are played to the end by a small network instead of a rule.

models/sj_playout_net.npz (256 and 128 hidden units) learned from the results of version 10's search which play is best for a seat that sees
only its own cards, the table and what has been played. At all four seats it loses 0.055 levels per move against the best play, version
10's rule 0.063. A sampled deal takes 2.5 times as long, which the usual time per play has room for.

The rest is version 12: the large network's opinion and guess of the hidden hands, late dropping of plays, solved endings. Without a C
compiler, numpy or a sound network file version 12 plays. Several AIs may think at the same time in different threads.
"""
from __future__ import annotations

import ctypes
import logging
from typing import List, Optional

import playout_kernel
import shengji_ai_v12 as v12
import sj_kernel

clone_sj_view_for_ai, ai_sj_call, ai_sj_bury, fast_play = v12.clone_sj_view_for_ai, v12.ai_sj_call, v12.ai_sj_bury, v12.fast_play


def load(path):
    """sj_playout_net.c with the network of this file (training/sj_playout_net.py writes it). The library keeps one network."""
    import numpy as np
    kernel = playout_kernel.load("sj_playout_net.c", native=True)
    if kernel is None:
        raise OSError("no C compiler")
    with np.load(path, allow_pickle=False) as z:
        w = [np.ascontiguousarray(z[k], np.float32) for k in ("a.weight", "a.bias", "b.weight", "b.bias", "E.weight", "P.weight", "T.weight")]
    n1, n2 = w[1].size, w[3].size
    if [x.shape for x in w] != [(n1, 250), (n1,), (n2, n1), (n2,), (207, n2 + 1), (207, n2 + 1), (12, n2 + 1)]:
        raise ValueError(f"{path} is not a Shengji playout network")
    if not kernel.set_net(n1, n2, *(x.ctypes.data_as(ctypes.c_void_p) for x in w)):
        raise ValueError(f"{path} is too large")
    return kernel


def _load():
    """The compiled network, or None (with the reason in the log)."""
    try:
        from dh_ai_net import published_file
        return load(published_file("sj", "playout"))
    except Exception as e:  # the game must start without the network
        logging.getLogger(__name__).warning("Shengji playout network not available, shengji_ai_v12 plays: %s: %s", type(e).__name__, e)
        return None


KERNEL = _load()


def ai_sj_play(room, seat: int, time_budget_s: float = 2.2, max_iters: Optional[int] = None) -> List[int]:
    if KERNEL is None:
        return v12.ai_sj_play(room, seat, time_budget_s, max_iters)

    def on_deal(kitty):
        KERNEL.set_deal(room.dealer, sj_kernel._shorts(kitty), len(kitty))

    return v12.ai_sj_play(room, seat, time_budget_s, max_iters, playouts={"rule": (v12.rule(v12.LAST)[0], KERNEL), "on_deal": on_deal})
