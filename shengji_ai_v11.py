"""Shengji AI, version 11: shengji_ai_net with three faults repaired that a person noticed in a recorded hand (2026-12-30).

* The last four tricks are solved exactly on sampled deals, with card points deciding between equal levels. Until now this began at
  three cards and looked at levels only, so the last tricks gave points away for nothing; and with four cards left the fast rule
  that plays the sampled deals to the end lost the last trick, and the kitty with it, after a ruff that was right.
* No throw that a card still out could beat. The rules only make a beaten throw play its smallest part, so the search saw no harm.
* A trick that is ours for certain gets the five or the ten when the search finds that about as good as keeping it. A king is
  different: it may win a trick later, so it has no bonus.
"""
from __future__ import annotations

import random
import time
from typing import List, Optional

import shengji_ai as v1
import shengji_ai_net as net
import shengji_ai_v10 as v10
import shengji_ai_v8 as v8
from shengji_bot import belief as beliefs, search
from shengji_engine import effective_suit, resolve_shengji_trick, team_of
from sj_plays import legal_plays

LAST = 4         # cards in hand from which on the rest is solved
DEALS = 300      # sampled deals are enough then, even if there is time for more
ENOUGH = 8       # with fewer deals the ordinary search decides, unless only three cards are left
GIVE = 0.03      # levels for a five or a ten on a trick that is ours

clone_sj_view_for_ai, ai_sj_call, ai_sj_bury, fast_play = v10.clone_sj_view_for_ai, v10.ai_sj_call, v10.ai_sj_bury, v10.fast_play


class _Deal(search.Deal):
    def value(self, pos):
        attacking = self.team != self.bank
        points = search.terminal_value(pos.points, self.threshold, self.step, attacking)
        return points + (pos.points if attacking else -pos.points) / 400  # as in the search: a level is worth 400 points


def _ours(room, seat: int, play) -> bool:
    """Is this the last card of the trick, and does the trick then belong to my side?"""
    trick = room.current_trick
    return len(trick) == 3 and team_of(resolve_shengji_trick(trick + [(seat, play)], room.trump_suit, room.trump_rank)) == team_of(seat)


def _give(room, seat: int):
    """A bonus for a five or a ten of the suit led, or a discard of a side suit, on a trick that is ours anyway."""
    def bonus(play) -> float:
        if len(play) != 1 or play[0].points not in (5, 10) or play[0].rank == "K" or not _ours(room, seat, play):
            return 0.0
        led, own = (effective_suit(c, room.trump_suit, room.trump_rank) for c in (room.lead_cards[0], play[0]))
        return GIVE if own == led or own != "TRUMP" else 0.0
    return bonus


def solve_end(room, seat: int, plays: list, deadline: float, belief=None, deals: int = DEALS) -> Optional[List[float]]:
    """The average result of each play, in levels, if everybody plays the rest perfectly. None: too few deals in the time."""
    meta = v1._card_meta_table(room.trump_suit, room.trump_rank)
    try:
        ctx = beliefs._build_belief_context(room, seat, meta)
    except ValueError:
        return None
    if ctx.get("partial") or room.dealer is None:
        return None
    if belief is not None:
        belief(ctx)
    rng = random.Random((room.frame_id * 1013) ^ (room.turn_seq * 131) ^ (seat * 37) ^ (len(room.seats[seat].hand) * 7))
    trick = [(s, [v1._to_fcard(c, meta) for c in cs]) for s, cs in room.current_trick]
    moves, totals, done = [[v1._to_fcard(c, meta) for c in p] for p in plays], [0.0] * len(plays), 0
    while done < deals and time.perf_counter() < deadline:
        try:
            hands, kitty = beliefs._sample_world_bayesian(ctx, rng)
            values = search.endgame_values(_Deal(room, seat, hands, kitty, trick), moves, deadline)
        except (ValueError, search._BudgetReached):
            break
        totals, done = [a + b for a, b in zip(totals, values)], done + 1
    return [t / done for t in totals] if done >= (min(ENOUGH, deals) if len(room.seats[seat].hand) > 3 else 1) else None


def best_of_equals(room, seat: int, plays: list, values: List[float]) -> List[int]:
    """The play of the highest value; of equal ones, that which gives points to our tricks and not to theirs."""
    def order(i):
        points = sum(c.points for c in plays[i])
        return round(values[i], 6), points if _ours(room, seat, plays[i]) else -points
    return [c.card_id for c in plays[max(range(len(plays)), key=order)]]


def ai_sj_play(room, seat: int, time_budget_s: float = 2.2, max_iters: Optional[int] = None) -> List[int]:
    start = time.perf_counter()
    hand = room.seats[seat].hand
    plays = legal_plays(room, seat, more=True, sure_throws=True)
    if len(plays) == 1:
        return [c.card_id for c in plays[0]]
    options = net.advice(room, seat, plays) if net.usable(room) else {}
    if 1 < len(hand) <= LAST:
        values = solve_end(room, seat, plays, start + 0.8 * time_budget_s, options.get("belief"), min(max_iters or DEALS, DEALS))
        if values is not None:
            return best_of_equals(room, seat, plays, values)
    rule = v10.RULE if v10.KERNEL is not None else None
    return v8.ai_sj_play(room, seat, time_budget_s - (time.perf_counter() - start), max_iters, plays=plays, rule=rule,
                         bonus=_give(room, seat), **options)
