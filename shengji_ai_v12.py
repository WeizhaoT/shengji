"""Shengji AI, version 12: version 11 with two repairs of the search itself.

Every sampled deal ends with perfect play. The last trick decides the kitty, up to eight times its points, and the fast rule that plays the sampled deals to the end is weakest
there: it cannot see that a card must be kept for it. So from LAST cards in hand on, sj_playout_v10.c solves the deal instead of
following the rule: all four seats see all cards and play their best. The same solver, about 400 times as fast as the Python one of
version 11, decides the AI's own last four tricks.

A play is given up later. The search used to drop plays that looked worse from the sixth deal on, and looked again after every deal,
so luck in the first few deals often threw out the best play for good, and more time did not help: on 77 positions the choice
cost 0.012 levels per decision however long it searched. Dropping from the 30th deal on, a little more strictly, leaves less
than 0.001 for about 0.15 seconds more.

Without the network the same search plays alone (shengji_ai_v12_classic.py always does); without a C compiler version 11 plays.
"""
from __future__ import annotations

import ctypes
import random
import time
from typing import List, Optional

import shengji_ai as v1
import shengji_ai_net as net
import shengji_ai_v10 as v10
import shengji_ai_v11 as v11
import shengji_ai_v5 as v5
import shengji_ai_v8 as v8
import sj_kernel
from shengji_bot import belief as beliefs
from shengji_engine import team_of
from sj_plays import legal_plays

LAST = 3       # cards in hand from which on a sampled deal is solved
OWN = 4        # the same for the AI's own decision
DEALS = 600    # sampled deals are enough then, even if there is time for more
ENOUGH = 8     # with fewer the ordinary search decides
DROP_FROM, DROP_Z = 30, 2.5  # a play that is this many standard errors behind after at least so many deals is given up

clone_sj_view_for_ai, ai_sj_call, ai_sj_bury, fast_play = v11.clone_sj_view_for_ai, v11.ai_sj_call, v11.ai_sj_bury, v11.fast_play


def rule(cards: int):
    """v10's weights and compiled rule, with the last `cards` tricks solved."""
    weights = dict(v10.WEIGHTS, end_cards=cards)
    return (ctypes.c_double * len(v10._ORDER))(*(weights[n] for n in v10._ORDER)), v10.KERNEL


def solve_end(room, seat: int, plays: list, deadline: float, belief=None, deals: int = DEALS,
              value=v5._eval_v5_terminal) -> Optional[List[float]]:
    """The average result of each play, in levels, if everybody plays the rest perfectly. None: too few deals in the time."""
    meta, t = v1._card_meta_table(room.trump_suit, room.trump_rank), sj_kernel.trump(room.trump_suit, room.trump_rank)
    try:
        ctx = beliefs._build_belief_context(room, seat, meta)
    except ValueError:
        return None
    if ctx.get("partial") or room.dealer is None:
        return None
    if belief is not None:
        belief(ctx)
    rng = random.Random((room.frame_id * 1013) ^ (room.turn_seq * 131) ^ (seat * 37) ^ (len(room.seats[seat].hand) * 7))
    trick, voids, left, top = v8._public_state(room, t)
    moves, totals, done = [[t.index[c.alias] for c in p] for p in plays], [0.0] * len(plays), 0
    bank, attacking, solver = team_of(room.dealer), team_of(seat) != team_of(room.dealer), rule(OWN)
    while done < deals and time.perf_counter() < deadline:
        try:
            hands, kitty = beliefs._sample_world_bayesian(ctx, rng)
        except ValueError:
            break
        hands, points = [[t.index[c[4]] for c in h] for h in hands], sum(c[3] for c in kitty)
        for i, play in enumerate(moves):
            score = sj_kernel.playout(t, hands, trick, play, voids, left, top, room.defender_score, seat, bank, points, *solver)
            totals[i] += value(score, room.config.score_threshold, room.config.score_step, attacking)
        done += 1
    return [x / done for x in totals] if done >= min(ENOUGH, deals) else None


def ai_sj_play(room, seat: int, time_budget_s: float = 2.2, max_iters: Optional[int] = None, network: bool = True,
               playouts: Optional[dict] = None) -> List[int]:
    """playouts: other options of shengji_ai_v8.ai_sj_play for playing the sampled deals to the end, in place of `rule(LAST)`."""
    if v10.KERNEL is None or room.config.num_decks != 2:
        return v11.ai_sj_play(room, seat, time_budget_s, max_iters)
    start = time.perf_counter()
    hand = room.seats[seat].hand
    plays = legal_plays(room, seat, more=True, sure_throws=True)
    if len(plays) == 1:
        return [c.card_id for c in plays[0]]
    options = net.advice(room, seat, plays) if network and net.usable(room) else {}
    if len(hand) <= OWN:
        values = solve_end(room, seat, plays, start + 0.8 * time_budget_s, options.get("belief"), min(max_iters or DEALS, DEALS))
        if values is not None:
            return v11.best_of_equals(room, seat, plays, values)
    return v8.ai_sj_play(room, seat, time_budget_s - (time.perf_counter() - start), max_iters, DROP_Z, DROP_FROM, plays=plays,
                         bonus=v11._give(room, seat), **(playouts or {"rule": rule(LAST)}), **options)
