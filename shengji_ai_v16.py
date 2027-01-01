"""Shengji AI, version 16: version 15 with three corrections of plays that people noticed in its games.

* The agreed signal counts: whoever's partner leads a side ace answers 2, 4, 6, J or Q if he holds the other ace, and 3, 7, 8 or 9 if not.
  Version 15 guessed the hidden cards without it, so the dealer did not know that a small card would bring his partner to the lead.
* A side ace goes into the kitty only if that empties its suit (sj_bury.py). Burying one and keeping other cards of the suit cost 0.23 +- 0.08
  levels in 40 such frames.
* A player with fewer than two cards of the suit compares more answers to two cards (sj_discards.py).

Such positions are rare: in 900 duplicate deals it was 0.006 +- 0.013 levels and 0.5 +- 0.4 points per frame ahead of version 15, which is no
proven gain. Where version 15's program or the large network is missing, the same versions stand in as for version 15.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import shengji_ai as v1
import shengji_ai_net as net
import shengji_ai_v8 as v8
import shengji_ai_v11 as v11
import shengji_ai_v12 as v12
import shengji_ai_v15 as v15
import shengji_ai_v5 as v5
import sj_bury
import sj_discards
from shengji_engine import SCard, effective_suit

clone_sj_view_for_ai, ai_sj_call, fast_play = v15.clone_sj_view_for_ai, v15.ai_sj_call, v15.fast_play
YES, NO = 12.0, 0.04  # in version 15's own games "yes" was true 41 times of 48 and "no" 49 times of 49; without a signal it is 31 %


def ai_sj_bury(room, seat: int) -> List[int]:
    return sj_bury.choose(room, seat, v15.KERNEL, v12.rule(v12.LAST)[0], ace_rule=True)


def signals(room, seat: int) -> Dict[Tuple[str, int], float]:
    """{(ace, seat that answered): how much likelier than another seat he holds the second one}, from the other three seats' answers."""
    ts, tr, found = room.trump_suit, room.trump_rank, {}
    tricks = [[(p["seat"], p["cards"]) for p in t["plays"]] for t in room.trick_history]
    for plays in tricks + [[(s, [c.alias for c in cards]) for s, cards in room.current_trick]]:
        if not plays or len(plays[0][1]) != 1:
            continue
        led = SCard(0, plays[0][1][0])
        if led.is_joker or led.rank != "A" or effective_suit(led, ts, tr) == "TRUMP":
            continue
        for s, cards in plays[1:]:
            c = SCard(0, cards[0])
            if s == (plays[0][0] + 2) % 4 and s != seat and not c.is_joker and effective_suit(c, ts, tr) == led.suit:
                k = YES if c.rank in v1.SIGNAL_HAS_A else NO if c.rank in v1.SIGNAL_NO_A else None
                if k:
                    found.setdefault((led.alias, s), k)
    return found


def _believing(belief, room, seat: int):
    """`belief` (how the large network guesses the hidden cards, or None) corrected by the signals."""
    told = signals(room, seat)
    if not told:
        return belief

    def corrected(ctx):
        if belief is not None:
            belief(ctx)
        capacity, slack, groups = ctx["allocation"]
        new = []
        for alias, options, signal in groups:
            mine = [(s, k) for (a, s), k in told.items() if a == alias]
            for s, k in mine:
                options = [(places, w * (k if s in places else 1.0), extra) for places, w, extra in options]
            new.append((alias, options, 0.0 if mine else signal))
        ctx["allocation"], ctx["dealer_void_plans"] = (capacity, slack, new), []
    return corrected


def ai_sj_play(room, seat: int, time_budget_s: float = 2.2, max_iters: Optional[int] = None, network: bool = True,
               value: Callable[[int, int, int, bool], float] = v5._eval_v5_terminal, kernel=None) -> List[int]:
    """For later versions: `value`, what the end of a sampled deal is worth; `kernel`, the compiled program that plays the sampled deals."""
    if v15.KERNEL is None or room.config.num_decks != 2:
        return v15.ai_sj_play(room, seat, time_budget_s, max_iters, network)
    start = time.perf_counter()
    plays = v12.legal_plays(room, seat, more=True, sure_throws=True)
    if len(plays) == 1:
        return [c.card_id for c in plays[0]]
    options = {}
    if network and net.usable(room):
        plays = sj_discards.wider(room, seat, plays)
        options = net.advice(room, seat, plays)
    options["belief"] = _believing(options.get("belief"), room, seat)
    if len(room.seats[seat].hand) <= v12.OWN:
        values = v12.solve_end(room, seat, plays, start + 0.8 * time_budget_s, options["belief"], min(max_iters or v12.DEALS, v12.DEALS), value)
        if values is not None:
            return v11.best_of_equals(room, seat, plays, values)
    return v8.ai_sj_play(room, seat, time_budget_s - (time.perf_counter() - start), max_iters, v12.DROP_Z, v12.DROP_FROM, plays=plays,
                         bonus=v11._give(room, seat), rule=(v12.rule(v12.LAST)[0], kernel or v15.KERNEL), least=max(4, v15.LEAST * time_budget_s),
                         latest=start + v15.PATIENCE * time_budget_s, value=value, **options)
