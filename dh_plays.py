"""The plays a DoubleHearts AI should compare: every distinct legal play, or a selection when a void hand allows too many pairs of discards.

advanced_ai._dh_distinct_legal_plays, which dh_ai_v2 keeps using because its play is the fixed baseline, offers each special card
only together with the lowest other card. Following a pair of 9S under KS AS with 2S 4S 7S JS QS KS, it lists 2S QS but neither
JS QS nor KS QS, so the AI could not give the pig away together with a high card.
"""
from __future__ import annotations

from typing import List

from advanced_ai import _dh_distinct_legal_plays
from game_engine import ERR_NORMAL, sort_cards, validate_play

MOST = 60  # more pairs of discards than this are cut down to those of the cards named in `_worth_discarding`


def _worth_discarding(cards: list) -> list:
    """Of one card per rank and suit: pig, sheep, doubler, the three highest hearts, the two highest and the lowest of every other suit."""
    keep = [c for c in cards if c.is_pig or c.is_sheep or c.is_transformer]
    for suit in "CDSH":
        plain = sorted((c for c in cards if c.suit == suit and c not in keep), key=lambda c: -c.rank_value)
        keep += plain[:3] if suit == "H" else plain[:2] + plain[2:][-1:]
    return keep


def legal_plays(room, seat: int) -> List[list]:
    """Lists of card objects, no two with the same cards."""
    lead, hand = room.lead_cards, room.seats[seat].hand
    if len(lead) != 2 or len(hand) <= 2:
        return _dh_distinct_legal_plays(room, seat)
    kinds = {}
    for c in hand:
        kinds.setdefault(c.alias, []).append(c)
    ones, pairs = [group[0] for group in kinds.values()], [group[:2] for group in kinds.values() if len(group) > 1]
    legal = [p for p in pairs if validate_play(hand, p, lead, room.first_round) == ERR_NORMAL]

    def mixed(cards):
        out = [[a, b] for i, a in enumerate(cards) for b in cards[i + 1:]]
        return [sort_cards(p) for p in out if validate_play(hand, p, lead, room.first_round) == ERR_NORMAL]

    own = [c for c in ones if c.suit == lead[0].suit]
    rest = mixed(own if sum(c.suit == lead[0].suit for c in hand) >= 2 else ones)
    if len(rest) > MOST:
        rest = mixed(_worth_discarding(ones)) or rest[:MOST]
    return legal + rest
