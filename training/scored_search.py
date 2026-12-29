"""The game's search AIs (dh_ai_v2, shengji_ai_v8), reporting the average score of every candidate play as well as the best one."""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

import dh_ai_v2
import shengji_ai_v8
from advanced_ai import clone_sj_view_for_ai


class ScoredSearch:
    def __init__(self, game: str):
        self.game, self.module = game, dh_ai_v2 if game == "dh" else shengji_ai_v8

    def __call__(self, room, seat: int, worlds: Optional[int] = None, sec: float = 0.15, iters: Optional[int] = None,
                 race: bool = True, belief: Optional[Callable[[dict], None]] = None) -> Tuple[List[int], List[Tuple[list, float]]]:
        """(ids the search plays, [(cards, average score)]). The list is empty when no search was needed.

        dh uses `worlds` (default 300); sj uses `sec`, or exactly `iters` iterations. race=False keeps searching weak plays, for labels.
        `belief`: see shengji_ai_v8.ai_sj_play (sj only).
        """
        if self.game == "dh":
            plays, scores = dh_ai_v2.score_plays(room, seat, worlds, race)
            best = plays[scores.index(max(scores))]
            return [c.card_id for c in best], [x for x in zip(plays, scores) if len(plays) > 1 and x[1] > -math.inf]
        found: list = []
        ids = shengji_ai_v8.ai_sj_play(clone_sj_view_for_ai(room, seat), seat, time_budget_s=sec if iters is None else math.inf,
                                       max_iters=iters, race_z=2.0 if race else 1e9, scores=found, belief=belief)
        return ids, found
