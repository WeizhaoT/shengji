"""Shengji AI, version 15: version 14 with a searched kitty, and small networks (sj_nets.h) in place of the tables that play the sampled deals.

The networks choose the leads, the answers to one card and, new in this version, the answers to a pair. They were trained on positions that
version 14's playouts had judged (training/sj_nets.py). Tractors and throws are still answered by version 10's rule. They see facts, not
cards, and run inside the C program: without the large network this version needs no numpy (shengji_ai_v15_classic.py). The same program plays
whole frames to compare kitties (sj_bury.py). Without a C compiler version 12 plays, and the old rule buries.

A free Apple M4 plays 500 to 5000 deals in the game's 2.2 seconds. If the computer is too busy for a hundredth of that, luck decides: with 15 to
40 deals one lead in eight was a weak one, with 100 none. So the search goes on until it has LEAST deals per second of its time, but ends at
PATIENCE times the time.
"""
from __future__ import annotations

import time
from typing import List, Optional

import playout_kernel
import shengji_ai_v12 as v12
import sj_bury

clone_sj_view_for_ai, ai_sj_call, fast_play = v12.clone_sj_view_for_ai, v12.ai_sj_call, v12.fast_play
KERNEL = playout_kernel.load("sj_playout_nets.c", native=True)
LEAST, PATIENCE = 45, 3.0


def ai_sj_bury(room, seat: int) -> List[int]:
    return sj_bury.choose(room, seat, KERNEL, v12.rule(v12.LAST)[0])


def ai_sj_play(room, seat: int, time_budget_s: float = 2.2, max_iters: Optional[int] = None, network: bool = True) -> List[int]:
    playouts = KERNEL and {"rule": (v12.rule(v12.LAST)[0], KERNEL), "least": max(4, LEAST * time_budget_s),
                           "latest": time.perf_counter() + PATIENCE * time_budget_s}
    return v12.ai_sj_play(room, seat, time_budget_s, max_iters, network=network, playouts=playouts)
