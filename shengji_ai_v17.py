"""Shengji AI, version 17: version 16 that knows how far its play-outs are off, and lets every point count.

A sampled deal is played to the end by small networks. Their final score is right on average, but in 171 of the AI's own games it was off by 36
points (standard error) with a full hand, 27 in the middle and 12 near the end. Version 16 took it at its word: 75 points were a level for the
dealer, 80 two more for the defenders, and between the steps a point was worth 0.0025 levels. Here a play-out counts as the average over what
the score may really be (WRONG), so that near a step every point counts, which also predicts the level result better. On top of that a point is
worth 0.01 levels, so that the AI goes on for points when the level no longer changes. The kitty is chosen by the same value.
"""
from __future__ import annotations

import functools
import math
from typing import Callable, List, Optional, Tuple

import shengji_ai_v5 as v5
import shengji_ai_v12 as v12
import shengji_ai_v15 as v15
import shengji_ai_v16 as v16
import sj_bury

clone_sj_view_for_ai, ai_sj_call, fast_play = v16.clone_sj_view_for_ai, v16.ai_sj_call, v16.fast_play
POINT = 0.01  # levels
MOST = 800    # scores from here on, which hardly exist, are taken at their word
# From so many cards in hand on: the chance that the play-out's score is right, and the standard error if it is not.
WRONG = ((14, 0.2, 60.0), (10, 0.4, 45.0), (7, 0.5, 30.0), (5, 0.8, 45.0), (0, 1.0, 0.0))
_STEPS = [k / 8 for k in range(-24, 25)]
_BELL = [math.exp(-x * x / 2) for x in _STEPS]


def _levels(score: int, threshold: int, step: int) -> float:
    return v5._eval_v5_terminal(score, threshold, step, True) - score / 400


@functools.lru_cache(4096)
def table(now: int, cards: int, threshold: int, step: int) -> Tuple[float, ...]:
    """What the final scores 0, 5, 10, ... of a play-out are worth to the defenders, who have `now` points already."""
    _, right, error = next(r for r in WRONG if cards >= r[0])
    worth = []
    for score in range(0, MOST, 5):
        blurred = sum(b * _levels(max(now, 5 * round((score + error * x) / 5)), threshold, step) for x, b in zip(_STEPS, _BELL)) / sum(_BELL)
        worth.append(right * _levels(max(now, score), threshold, step) + (1 - right) * blurred + POINT * score)
    return tuple(worth)


def value_for(room, cards: int) -> Callable[[int, int, int, bool], float]:
    now = room.defender_score

    def value(score: int, threshold: int, step: int, attacking: bool) -> float:
        if score >= MOST or score % 5:
            worth = _levels(score, threshold, step) + POINT * score
        else:
            worth = table(now, cards, threshold, step)[score // 5]
        return worth if attacking else -worth
    return value


def ai_sj_bury(room, seat: int) -> List[int]:
    return sj_bury.choose(room, seat, v15.KERNEL, v12.rule(v12.LAST)[0], ace_rule=True, value=value_for(room, 25))


def ai_sj_play(room, seat: int, time_budget_s: float = 2.2, max_iters: Optional[int] = None, network: bool = True, kernel=None) -> List[int]:
    """`kernel`: another program to play the sampled deals, for a later version."""
    return v16.ai_sj_play(room, seat, time_budget_s, max_iters, network, value_for(room, len(room.seats[seat].hand)), kernel)
