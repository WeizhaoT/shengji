"""Shengji AI, version 14: version 12 whose sampled deals are played to the end by two tables of learned weights.

For every lead and every answer to one card the program (sj_playout_tables.c, sj_tables.h) lists the plays with some fifty plain facts: how many
higher cards are still out, whether the next seat can ruff, points on the table, trumps left, the score. The weights of the facts and of their
products were learned from searched positions (training/sj_tables.py). A pair, a tractor or a throw is answered by version 10's rule.

The rest is version 12: the large network's opinion and guess of the hidden hands, late dropping of plays, solved endings. The tables need
no numpy; without the large network the same search plays alone (shengji_ai_v14_classic.py always does). Without a C compiler version 12 plays.
"""
from __future__ import annotations

from typing import List, Optional

import playout_kernel
import shengji_ai_v12 as v12

clone_sj_view_for_ai, ai_sj_call, ai_sj_bury, fast_play = v12.clone_sj_view_for_ai, v12.ai_sj_call, v12.ai_sj_bury, v12.fast_play
KERNEL = playout_kernel.load("sj_playout_tables.c", native=True)


def ai_sj_play(room, seat: int, time_budget_s: float = 2.2, max_iters: Optional[int] = None, network: bool = True) -> List[int]:
    playouts = KERNEL and {"rule": (v12.rule(v12.LAST)[0], KERNEL)}
    return v12.ai_sj_play(room, seat, time_budget_s, max_iters, network=network, playouts=playouts)
