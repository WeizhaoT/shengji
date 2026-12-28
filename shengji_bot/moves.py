"""Shengji move selection shared by live decisions and simulated play.

FCard tuples are (id, effective suit, order, points, alias). The alias identifies
copies of a card. Order alone cannot identify a pair of off-suit level cards.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from typing import Iterable, List, Optional, Sequence, Set, Tuple

import shengji_ai as legacy
from shengji_ai import FCard
from shengji_engine import (
    SCard, ShengjiRoom, decompose_same_suit, effective_suit, match_tractors,
    pair_order_counts, rank_order_in_suit, resolve_shengji_trick, validate_shengji_follow,
)


def _cards(cards: Sequence[FCard]) -> List[SCard]:
    return [SCard(c[0], c[4]) for c in cards]


def _distinct(options: Iterable[List[FCard]]) -> Iterable[List[FCard]]:
    seen = set()
    for move in options:
        key = tuple(sorted(c[4] for c in move))
        if key not in seen:
            seen.add(key)
            yield move


def endgame_moves(
    hand: List[FCard], lead: List[FCard], ts: Optional[str], tr: str,
) -> List[List[FCard]]:
    """Enumerate every distinct move in a small hand, including attempted throws.

    Only the engine (or a simulated world) may inspect the other hands to
    determine the forced component of a failed throw.
    """
    if not lead:
        suits = defaultdict(list)
        for card in hand:
            suits[card[1]].append(card)
        return list(_distinct(
            list(cs) for suit in suits.values()
            for n in range(1, len(suit) + 1) for cs in combinations(suit, n)
        ))
    sc_hand, sc_lead = _cards(hand), _cards(lead)
    choices = _distinct(list(cs) for cs in combinations(hand, len(lead)))
    return [cs for cs in choices
            if validate_shengji_follow(sc_hand, _cards(cs), sc_lead, ts, tr) is None]


def _pairs(cards: List[FCard]) -> List[List[FCard]]:
    # At most two copies in the deployed game.
    first = {}
    pairs = []
    for c in cards:
        if c[4] in first:
            pairs.append([first[c[4]], c])
        else:
            first[c[4]] = c
    return sorted(pairs, key=lambda pair: pair[0][2])


def _runs(pairs: List[List[FCard]]) -> Iterable[List[List[FCard]]]:
    """Consecutive pairs within one effective suit, skipping tied orders."""
    run = []
    for pair in pairs:
        order = pair[0][2]
        if run and order == run[-1][0][2]:
            continue
        if run and order != run[-1][0][2] + 1:
            if len(run) > 1:
                yield run
            run = []
        run.append(pair)
    if len(run) > 1:
        yield run


def _shapes(hand: List[FCard]) -> List[List[FCard]]:
    """Non-throw leads and cuts. Keep individual pairs inside tractors too."""
    shapes = _pairs(hand)
    if len(shapes) < 2:
        return shapes
    suits = defaultdict(list)
    for pair in shapes:
        suits[pair[0][1]].append(pair)
    for group in suits.values():
        shapes.extend([c for pair in run for c in pair] for run in _runs(group))
    return sorted(shapes, key=lambda cs: (len(cs), cs[-1][2]), reverse=True)


def _structured(
    suit: List[FCard], lead: List[FCard], ts: Optional[str], tr: str,
) -> List[List[FCard]]:
    """Construct follows when enough cards of one suit are available.

    Reserve the required tractors first, then pairs, then fill the open slots.
    The engine requires every led tractor the hand can answer, and as many
    pairs as possible beyond that. Searching just the outermost pairs misses
    the only tractor in 33 66 77 99.
    """
    need = len(lead)
    if len(suit) == need:
        return [suit]
    pairs = _pairs(suit)
    required = min(len(pairs), len(_pairs(lead)))
    if required and need == 2:
        return pairs

    anchors = []
    if required >= 2:
        parts = decompose_same_suit(_cards(lead), ts, tr)
        lens = tuple(sorted((p.length for p in parts if p.kind == "tractor"), reverse=True))
        counts = pair_order_counts(_cards(suit), ts, tr)
        owed = match_tractors(counts, lens)[0]
        if len(owed) == 1:
            length = owed[0]
            for run in _runs(pairs):
                for start in range(len(run) - length + 1):
                    anchors.append(run[start:start + length])
        elif owed:
            # Several tractors are owed together. Offer the cheapest and the
            # strongest arrangement the engine accepts.
            for prefer_low in (True, False):
                anchor = []
                for length, top in zip(*match_tractors(counts, lens, prefer_low)):
                    for order in range(top - length + 1, top + 1):
                        anchor.append(next(p for p in pairs if p[0][2] == order and p not in anchor))
                anchors.append(anchor)

    # Keep losing cards cheap, but also offer the strongest possible response.
    paired = {pair[0][4] for pair in pairs}
    low = sorted(suit, key=lambda c: (c[3], c[4] in paired, c[2]))
    high = sorted(suit, key=lambda c: -c[2])
    cheap_pairs = sorted(pairs, key=lambda pair: (pair[0][3], pair[0][2]))
    results = []
    for anchor in anchors or [[]]:
        reserved = {pair[0][4] for pair in anchor}
        for ordered, fillers in ((cheap_pairs, low), (reversed(pairs), high)):
            chosen = list(anchor)
            for pair in ordered:
                if len(chosen) == required:
                    break
                if pair[0][4] not in reserved:
                    chosen.append(pair)
            move = [c for pair in chosen for c in pair]
            used = {c[0] for c in move}
            move.extend([c for c in fillers if c[0] not in used][:need - len(move)])
            results.append(move)
    return list(_distinct(results))


def _sj_lead_candidates(room: ShengjiRoom, seat: int) -> List[List[SCard]]:
    options = legacy._sj_lead_candidates(room, seat)
    # A void opponent can cut a single without having a trump pair. Do not
    # discard the entire suit's paired leads on the strength of a void alone.
    meta = legacy._card_meta_table(room.trump_suit, room.trump_rank)
    hand = [legacy._to_fcard(c, meta) for c in room.seats[seat].hand]
    seen = {tuple(sorted(c.alias for c in cs)) for cs in options}
    for shape in _shapes(hand):
        if tuple(sorted(c[4] for c in shape)) not in seen:
            options.append(_cards(shape))
    return options


def _sj_follow_candidates_v2(room: ShengjiRoom, seat: int) -> List[List[SCard]]:
    hand, lead = room.seats[seat].hand, room.lead_cards
    ts, tr = room.trump_suit, room.trump_rank
    options = legacy._sj_follow_candidates_v2(room, seat)
    if len(lead) == 1:
        # An equal ace or level card cannot overtake the earlier copy. Retain
        # control when a cheaper, unpaired, point-free follow is available.
        counts = Counter(c.alias for c in hand)
        suit = effective_suit(lead[0], ts, tr)
        cheap = [c for c in hand if effective_suit(c, ts, tr) == suit
                 and not c.points and counts[c.alias] == 1]
        if cheap and room.current_trick:
            cheapest = min(rank_order_in_suit(c, ts, tr) for c in cheap)
            winning = max(rank_order_in_suit(cs[0], ts, tr)
                          for _, cs in room.current_trick
                          if effective_suit(cs[0], ts, tr) == suit)
            kept = [cs for cs in options if not (
                effective_suit(cs[0], ts, tr) == suit and
                rank_order_in_suit(cs[0], ts, tr) == winning and
                winning >= 11 and cheapest < winning and not cs[0].points
            )]
            return kept or options
        return options

    # Preserve the tactical discards proposed by the old generator, except
    # for its unchecked fallback. Add structure-aware follows and trump cuts.
    meta = legacy._card_meta_table(ts, tr)
    f_lead = [legacy._to_fcard(c, meta) for c in lead]
    f_hand = [legacy._to_fcard(c, meta) for c in hand]
    pool = [c for c in f_hand if c[1] == f_lead[0][1]]
    if len(pool) >= len(lead):
        options.extend(_cards(move) for move in _structured(pool, f_lead, ts, tr))
    elif not pool:
        trumps = [c for c in f_hand if c[1] == 0]
        if len(trumps) >= len(lead):
            for move in _structured(trumps, f_lead, ts, tr):
                cut = _cards(move)
                if resolve_shengji_trick(room.current_trick + [(seat, cut)], ts, tr) == seat:
                    options.append(cut)
    valid = {}
    for move in options:
        key = tuple(sorted(c.alias for c in move))
        if key not in valid and validate_shengji_follow(hand, move, lead, ts, tr) is None:
            valid[key] = move
    if not valid:
        raise ValueError("No valid Shengji follow in this position")
    return list(valid.values())


def _fast_tree_cands(
    hand: List[FCard], lead: List[FCard], ts: Optional[str], tr: str, max_k: int = 6,
) -> List[List[FCard]]:
    if not lead:
        singles = legacy._fast_tree_cands(hand, lead, ts, tr, max_k)
        return list(_distinct(_shapes(hand)[:2] + singles))[:max_k]
    if len(lead) == 1:
        return legacy._fast_tree_cands(hand, lead, ts, tr, max_k)
    suit = [c for c in hand if c[1] == lead[0][1]]
    if len(suit) >= len(lead):
        return _structured(suit, lead, ts, tr)[:max_k]
    # With fewer cards than led, exhausting this suit is the sole obligation.
    options = legacy._fast_tree_cands(hand, lead, ts, tr, max_k)
    if not suit:
        trumps = [c for c in hand if c[1] == 0]
        if len(trumps) >= len(lead):
            options.extend(_structured(trumps, lead, ts, tr))
    return list(_distinct(options))[:max_k]


def _rollout_pick_v2(
    hand: List[FCard], lead: List[FCard], trick: List[Tuple[int, List[FCard]]],
    seat: int, dealer_team: int, ts: Optional[str], tr: str, voids: List[Set[int]],
) -> List[FCard]:
    if not lead:
        for shape in _shapes(hand):
            suit = shape[0][1]
            if suit and any(suit in voids[s] and 0 not in voids[s]
                            for s in ((seat + 1) % 4, (seat + 3) % 4)):
                continue
            if len(shape) >= 4 or shape[-1][2] >= 10 or len(hand) <= 5:
                return shape
    if len(lead) <= 1:
        return legacy._rollout_pick_v2(hand, lead, trick, seat, dealer_team, ts, tr, voids)

    choices = _fast_tree_cands(hand, lead, ts, tr)
    if len(choices) == 1:
        return choices[0]
    partner_winning = legacy._fast_resolve_trick(trick, ts, tr) == (seat + 2) % 4
    if not partner_winning:
        winners = [cs for cs in choices if
                   legacy._fast_resolve_trick(trick + [(seat, cs)], ts, tr) == seat]
        if winners:
            return min(winners, key=lambda cs: max(c[2] for c in cs))
    feed = len(trick) == 3 and partner_winning
    return min(choices, key=lambda cs: (
        (-1 if feed else 1) * sum(c[3] for c in cs),
        sum(c[1] == 0 for c in cs), sum(c[2] for c in cs),
    ))
