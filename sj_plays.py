"""The plays a Shengji AI should compare: every distinct legal play where that is possible, otherwise a wide selection.

shengji_ai_v8's own list averages 9 leads and 3 answers, and leaves out ordinary plays: leading a side-suit king or ace, most
discards of a void hand, most ways to give the partner points when a pair is led. `legal_plays` keeps v8's list and adds the rest.
Throws that an unseen card could beat stay out: see shengji_ai_v8._sj_lead_candidates.
"""
from __future__ import annotations

import itertools
import random
from typing import List

import shengji_ai as v1
import shengji_ai_v8 as v8
from shengji_bot.moves import _shapes
from shengji_engine import (SCard, check_throw_beaten_details, decompose_same_suit, effective_suit, rank_order_in_suit,
                            validate_shengji_follow)

MOST = 45  # answers to a pair or a longer lead
DEALS = 60  # random deals that estimate whether a throw would stand


def _key(cards):
    return tuple(sorted(c.alias for c in cards))


def _kinds(cards):
    groups = {}
    for c in cards:
        groups.setdefault(c.alias, []).append(c)
    return list(groups.values())


def _add(plays, more):
    seen = {_key(p) for p in plays}
    for p in more:
        k = _key(p)
        if k not in seen:
            seen.add(k)
            plays.append(list(p))
    return plays


def _leads(room, seat):
    hand, ts, tr = room.seats[seat].hand, room.trump_suit, room.trump_rank
    kinds, meta, by_id = _kinds(hand), v1._card_meta_table(ts, tr), {c.card_id: c for c in hand}
    more = [k[:1] for k in kinds] + [k[:2] for k in kinds if len(k) > 1]
    for shape in _shapes([v1._to_fcard(c, meta) for c in hand]):
        cards = [by_id[c[0]] for c in shape]
        more += [cards[i:j] for i in range(0, len(cards), 2) for j in range(i + 4, len(cards) + 1, 2)]  # tractors and their parts
    pool = [SCard(-1 - i, a) for i, a in enumerate(a for a, n in v1._sj_unseen_pool(room, seat).items() for _ in range(n))]
    voids, suits = v1._sj_hard_voids_str(room), {}
    for c in hand:
        suits.setdefault(effective_suit(c, ts, tr), []).append(c)
    for suit, cards in suits.items():  # throws that nobody can beat
        cards.sort(key=lambda c: -rank_order_in_suit(c, ts, tr))
        others = [[] if s == seat or suit in voids[s] else pool for s in range(4)]
        for p in [cards[:k] for k in range(2, len(cards) + 1)] + [list(p) for k in (2, 3) for p in itertools.combinations(cards[:6], k)]:
            parts = decompose_same_suit(p, ts, tr)
            if len(parts) > 1 and check_throw_beaten_details(seat, parts, suit, others, ts, tr)[0] is None:
                more.append(p)
    return more


def _answers(room, seat):
    lead, hand, ts, tr = room.lead_cards, room.seats[seat].hand, room.trump_suit, room.trump_rank
    n, suit = len(lead), effective_suit(lead[0], ts, tr)
    own = [c for c in hand if effective_suit(c, ts, tr) == suit]
    if n == 1:
        return [k[:1] for k in _kinds(own or hand)]
    fixed, pool, free = ([], own, n) if len(own) >= n else (own, [c for c in hand if c not in own], n - len(own))
    if len(own) < n and len(pool) > 10:
        # Of the discards: the least valuable cards, the points, and single cards of side suits (they empty the suit).
        def cost(c):
            return (effective_suit(c, ts, tr) == "TRUMP", c.points, rank_order_in_suit(c, ts, tr))
        side = {}
        for c in pool:
            side.setdefault(effective_suit(c, ts, tr), []).append(c)
        cheap = sorted(pool, key=cost)
        points = sorted((c for c in pool if c.points), key=lambda c: (effective_suit(c, ts, tr) == "TRUMP", -c.points))
        lone = [cs[0] for s, cs in side.items() if s != "TRUMP" and len(cs) == 1]
        pool = list({c.card_id: c for c in cheap[:max(5, free + 2)] + points[:max(3, free)] + lone[:2]}.values())
        extra = [k[:2] for k in _kinds([c for c in hand if c not in own]) if len(k) > 1] if free == 2 else []
    else:
        extra = []
    if free <= 2 or len(pool) <= 9:
        found = [list(p) for p in itertools.combinations(pool, free)]
    else:
        rng = random.Random(len(hand) * 101 + free)  # the same position always gives the same list
        found = [rng.sample(pool, free) for _ in range(300)]
    out, seen = [], set()
    for p in extra + found:
        p = fixed + p
        k = _key(p)
        if k not in seen:
            seen.add(k)
            if validate_shengji_follow(hand, p, lead, ts, tr) is None:
                out.append(p)
                if len(out) >= MOST:
                    break
    return out


def _likely_throws(room, seat):
    """Throws that an unseen card could beat, but in at least 75% of the possible deals does not.

    In the recorded games people led these and v9 could not: late in the hand K 9 9 7 7 of a side suit usually stands. The search
    plays a beaten throw as the rules do (its smallest part), but does not see the price of showing the cards; hence the limit.
    """
    hand, ts, tr = room.seats[seat].hand, room.trump_suit, room.trump_rank
    try:
        deals = [[w[s] if s != seat else [] for s in range(4)] for w, _ in v8._sj_sample_worlds(room, seat, num_worlds=DEALS)]
    except ValueError:  # no deal found that fits everything shown so far; the search has its own answer to that
        return []
    suits, found = {}, []
    for c in hand:
        suits.setdefault(effective_suit(c, ts, tr), []).append(c)
    for suit, cards in suits.items():
        cards.sort(key=lambda c: (-rank_order_in_suit(c, ts, tr), c.alias))
        kinds = sorted(_kinds(cards), key=lambda k: -rank_order_in_suit(k[0], ts, tr))
        pairs, tops = [k for k in kinds if len(k) > 1], [k[:1] for k in kinds]
        options = [cards[:k] for k in range(2, len(cards) + 1)]
        options += [[c for k in pairs[:n] for c in k] + extra for n in range(1, len(pairs) + 1) for extra in ([], *(t for t in tops[:2] if t[0] not in sum(pairs[:n], [])))]
        for p in _add([], options):
            parts = decompose_same_suit(p, ts, tr)
            if len(parts) > 1:
                lost = sum(check_throw_beaten_details(seat, parts, suit, hands, ts, tr)[0] is not None for hands in deals)
                if lost <= 0.25 * len(deals):
                    found.append(p)
    return found


def _planned_answers(room, seat):
    """Answers to three or more cards that follow a plan: throw the cheapest cards, give points, empty a suit, keep pairs."""
    lead, hand, ts, tr = room.lead_cards, room.seats[seat].hand, room.trump_suit, room.trump_rank
    n, suit = len(lead), effective_suit(lead[0], ts, tr)
    own = [c for c in hand if effective_suit(c, ts, tr) == suit]
    fixed, pool = ([], own) if len(own) >= n else (own, [c for c in hand if c not in own])
    count, length = {}, {}
    for c in pool:
        count[c.alias] = count.get(c.alias, 0) + 1
        length[effective_suit(c, ts, tr)] = length.get(effective_suit(c, ts, tr), 0) + 1

    def price(c, points, pairs):
        trump = effective_suit(c, ts, tr) == "TRUMP"
        return (40 * trump * (len(own) < n) + rank_order_in_suit(c, ts, tr) - points * c.points + pairs * (count[c.alias] > 1), c.alias)
    out = []
    for points, pairs in itertools.product((-2.0, 0.0, 3.0), (0, 8)):
        order = sorted(pool, key=lambda c: price(c, points, pairs))
        out.append(fixed + order[:n - len(fixed)])
        for s in length:  # empty this suit first
            out.append(fixed + sorted(order, key=lambda c: effective_suit(c, ts, tr) != s)[:n - len(fixed)])
    return [p for p in _add([], out) if validate_shengji_follow(hand, p, lead, ts, tr) is None]


def legal_plays(room, seat: int, more: bool = False, sure_throws: bool = False) -> List[list]:
    """Lists of card objects, no two with the same cards; v8's own come first. more: also throws that will probably stand and more
    ways to answer three or more cards (shengji_ai_v10). sure_throws: never a throw that a card still out could beat (shengji_ai_v11)."""
    if room.lead_cards:
        plays = _add([list(p) for p in v8._sj_follow_candidates_v2(room, seat)], _answers(room, seat))
        return _add(plays, _planned_answers(room, seat)) if more and len(room.lead_cards) > 2 else plays
    plays = _add([list(p) for p in v8._sj_lead_candidates(room, seat)], _leads(room, seat))
    return _add(plays, _likely_throws(room, seat)) if more and not sure_throws else plays
