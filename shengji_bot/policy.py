"""Trump and kitty decisions. All inputs are available to the acting player."""
from __future__ import annotations

from collections import Counter
from typing import List, Sequence

import shengji_ai as legacy
from shengji_engine import SCard, ShengjiRoom, SPhase, effective_suit


def _support(hand: Sequence[SCard], suit: str, rank: str) -> float:
    # Jokers and level cards are trumps whichever suit is chosen. They must
    # not make a two-card suit look longer than our partner's suit.
    ordinary = Counter(c.alias for c in hand if c.suit == suit and c.rank != rank)
    return sum(ordinary.values()) + sum(n // 2 for n in ordinary.values()) + 0.5 * ordinary["A" + suit]


def ai_sj_call(room: ShengjiRoom, seat: int) -> List[int]:
    """Keep the opening race aggressive, require support to change an established suit."""
    proposal = legacy.ai_sj_call(room, seat)
    if not proposal:
        return []
    hand = room.seats[seat].hand
    card = next(c for c in hand if c.card_id == proposal[0])
    partner_called = room.call_seat == (seat + 2) % 4
    if card.is_joker:
        # In NT everyone loses their ordinary trumps. Avoid stripping our
        # partner's suit with just the calling jokers and little other control.
        controls = sum(c.is_joker or c.rank == room.trump_rank for c in hand)
        if partner_called and controls <= len(proposal) + 1:
            return []
        return proposal
    if room.call_seat == seat or (room.dealer is None and room.call_seat is None):
        return proposal
    strength = _support(hand, card.suit, room.trump_rank)
    if partner_called:
        if room.trump_suit == card.suit:
            return proposal
        existing = _support(hand, room.trump_suit, room.trump_rank)
        if strength < max(4, existing + 2):
            return []
    if room.config.num_decks == 2:
        # A lone pair of level cards is not a suit. During the draw leave
        # room for the dealer to choose when we are their partner.
        minimum = 3 if room.phase == SPhase.DEALING and room.dealer == (seat + 2) % 4 else 2
        if strength < minimum:
            return []
    return proposal


def ai_sj_bury(room: ShengjiRoom, seat: int) -> List[int]:
    """Improve the legacy shortlist by exploring one-card exchanges around its best bury."""
    initial = legacy.ai_sj_bury(room, seat)
    hand = room.seats[seat].hand
    buried = [c for c in hand if c.card_id in initial]
    ts, tr = room.trump_suit, room.trump_rank
    # The initial policy already considers whole-suit voids. Explore nearby
    # alternatives to keep pairs and tractors or reduce vulnerable points.
    alternatives = [c for c in hand if c.card_id not in initial and
                    effective_suit(c, ts, tr) != "TRUMP" and c.rank != "A"]
    best = buried
    score = legacy._score_kitty_bury(hand, best, ts, tr)
    seen = set()
    for i in range(len(buried)):
        for other in alternatives:
            swap = (buried[i].alias, other.alias)
            if swap in seen or swap[0] == swap[1]:
                continue
            seen.add(swap)
            candidate = buried[:i] + [other] + buried[i+1:]
            value = legacy._score_kitty_bury(hand, candidate, ts, tr)
            if value > score:
                best, score = candidate, value
    return [c.card_id for c in best]
