"""The game's search AIs (dh_ai_v2, shengji_ai_v8), reporting the average score of every candidate play as well as the best one."""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

import dh_ai_v2
import dh_plays
import sj_plays
import shengji_ai_v10
import shengji_ai_v8
from advanced_ai import clone_sj_view_for_ai


class ScoredSearch:
    def __init__(self, game: str, wide=False):
        """wide (sj only): "v10": the plays and the playout rule of shengji_ai_v10; True: the plays of shengji_ai_v9 with v8's rule;
        False: v8's own plays and rule."""
        self.wide, self.rule = wide, {"rule": shengji_ai_v10.RULE} if wide == "v10" and shengji_ai_v10.KERNEL else {}
        self.game, self.module = game, dh_ai_v2 if game == "dh" else shengji_ai_v8

    def plays(self, room, seat: int) -> List[list]:
        """The plays that will be compared."""
        if self.game == "dh":
            return dh_plays.legal_plays(room, seat)
        view = clone_sj_view_for_ai(room, seat)
        if self.wide:
            return sj_plays.legal_plays(view, seat, more=self.wide == "v10")
        return shengji_ai_v8._sj_follow_candidates_v2(view, seat) if view.lead_cards else shengji_ai_v8._sj_lead_candidates(view, seat)

    def __call__(self, room, seat: int, worlds: Optional[int] = None, sec: float = 0.15, iters: Optional[int] = None,
                 race: bool = True, belief: Optional[Callable[[dict], None]] = None,
                 prior: Optional[Callable[[list], List[float]]] = None, prior_deals: Optional[float] = None,
                 plays: Optional[List[list]] = None) -> Tuple[List[int], List[Tuple[list, float]]]:
        """(ids the search plays, [(cards, average score)]). The list is empty when no search was needed.

        dh uses `worlds` (default 300); sj uses `sec`, or exactly `iters` iterations. race=False keeps searching weak plays, for labels.
        `belief`, `prior`, `prior_deals`: see shengji_ai_v8.ai_sj_play (sj only).
        `plays`: self.plays(room, seat), if the caller already has it.
        """
        if self.game == "dh":
            plays, scores = dh_ai_v2.score_plays(room, seat, worlds, race, plays or self.plays(room, seat))
            best = plays[scores.index(max(scores))]
            return [c.card_id for c in best], [x for x in zip(plays, scores) if len(plays) > 1 and x[1] > -math.inf]
        found: list = []
        view = clone_sj_view_for_ai(room, seat)
        ids = shengji_ai_v8.ai_sj_play(view, seat, time_budget_s=sec if iters is None else math.inf, max_iters=iters,
                                       race_z=2.0 if race else 1e9, scores=found, belief=belief, prior=prior, prior_deals=prior_deals,
                                       plays=plays or self.plays(room, seat), **self.rule)
        return ids, found
