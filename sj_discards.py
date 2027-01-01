"""More answers to two cards for a Shengji player who has fewer than two of the suit led (shengji_ai_v16.py).

sj_plays.legal_plays lists on average 17 of the 66 legal ones there. In 242 of 2,049 such positions the best play was missing; with those that the
network likes best they gained 0.013 +- 0.004 levels each. For three cards or more there are so many answers that asking the network about
them takes more from the search than it gives.
"""
from __future__ import annotations

import itertools
from typing import List

import shengji_ai_net as net
from shengji_engine import effective_suit

MORE = 12  # answers to add


def _key(cards) -> tuple:
    return tuple(sorted(c.alias for c in cards))


def missing(room, seat: int, plays: list) -> list:
    """Every legal answer that is not in `plays`, if two cards were led and the seat holds fewer than two of that suit."""
    lead, hand, ts, tr = room.lead_cards, room.seats[seat].hand, room.trump_suit, room.trump_rank
    if not lead or len(lead) != 2 or len(hand) <= 2:
        return []
    suit = effective_suit(lead[0], ts, tr)
    own = [c for c in hand if effective_suit(c, ts, tr) == suit]
    if len(own) > 1:
        return []
    others, seen, found = sorted((c for c in hand if effective_suit(c, ts, tr) != suit), key=lambda c: c.alias), {_key(p) for p in plays}, []
    for cards in itertools.combinations(others, 2 - len(own)):
        play = own + list(cards)
        if _key(play) not in seen:
            seen.add(_key(play))
            found.append(play)
    return found


def wider(room, seat: int, plays: List[list], more: int = MORE) -> List[list]:
    """`plays` and the best of the missing answers, by the network's opinion."""
    others = missing(room, seat, plays)
    if len(others) > more:
        prior = net.advice(room, seat, others).get("prior")
        if prior is None:
            return plays
        others = [others[i] for _, i in sorted(zip(prior(others), range(len(others))), key=lambda r: (-r[0], r[1]))[:more]]
    return plays + others
