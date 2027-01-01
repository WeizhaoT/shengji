"""Shengji AI, version 18: version 17 whose sampled deals answer tractors and throws by a network too.

In the sampled deals of versions 15 to 17 small networks lead and answer single cards and pairs, but a tractor or a throw was still answered by
version 10's rule. That is 7 % of the plays and was 12 % of everything the play-outs lose: a hand without the suit lost 0.37 levels per answer when
pairs were led, because the rule hardly ever ruffs there and throws the wrong cards. A fourth network (sj_nets.h under MANY, sj_many_weights.h) now
compares the cheapest discards by several ideas of what is cheap, emptied suits, points for the partner, and ruffs. On positions it was not trained
on such an answer loses 0.06 levels. With enough cards of the suit the rule still answers; it is nearly as good there.

The kitty is chosen by the same play-outs. Without a C compiler version 17's stand-in plays.
"""
from __future__ import annotations

from typing import List, Optional

import playout_kernel
import shengji_ai_v12 as v12
import shengji_ai_v17 as v17
import sj_bury

clone_sj_view_for_ai, ai_sj_call, fast_play = v17.clone_sj_view_for_ai, v17.ai_sj_call, v17.fast_play
KERNEL = playout_kernel.load("sj_playout_many.c", native=True)


def ai_sj_bury(room, seat: int) -> List[int]:
    if KERNEL is None:
        return v17.ai_sj_bury(room, seat)
    return sj_bury.choose(room, seat, KERNEL, v12.rule(v12.LAST)[0], ace_rule=True, value=v17.value_for(room, 25))


def ai_sj_play(room, seat: int, time_budget_s: float = 2.2, max_iters: Optional[int] = None, network: bool = True) -> List[int]:
    return v17.ai_sj_play(room, seat, time_budget_s, max_iters, network, KERNEL)
