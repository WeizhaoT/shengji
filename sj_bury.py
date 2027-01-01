"""Chooses the kitty by search: deals are sampled and the whole frame is played out after every kitty (shengji_ai_v15.py, shengji_ai_v16.py).

It starts from the old rule's kitty and from kitties that empty one or two suits, and exchanges one card at a time while that helps. The best
kitty found must then beat the rule's on newly sampled deals: the best of many on the same deals is partly the luckiest. On an idle Apple M4
this takes 1.7 seconds on average and 3 at most; on a busy computer the exchanges stop after LIMIT seconds.
"""
import ctypes
import random
import time
from collections import Counter
from itertools import combinations_with_replacement
from typing import List

import shengji_ai as v1
import shengji_ai_v4 as v4
import sj_kernel
from shengji_bot import belief as beliefs

FEW, MANY, CHECK = 40, 400, 1500  # sampled deals: to sort the exchanges, to compare the best KEEP of them, to confirm the winner
ROUNDS, KEEP = 6, 8
LIMIT = 3.0
FAR = 10 ** 6  # a threshold that no score reaches
LEAST, SURE = 0.02, 1.5  # levels and standard errors by which it must beat the rule's kitty


def _public(t, kitty):
    """Copies of each card that the dealer knows to be in the hands, and the highest left in each suit."""
    left = [2] * 54
    for a in kitty:
        left[a] -= 1
    return left, [max((t.ord[a] for a in range(54) if left[a] and t.es[a] == e), default=-1) for e in range(5)]


def _starts(t, full, first, size):
    """Kitties that empty one or two side suits, filled up with the lowest cards, those without points first."""
    def cheap(a):
        return t.pts[a] > 0, t.ord[a]

    side = {e: [a for a in full.elements() if t.es[a] == e] for e in range(1, 5)}
    low, found = Counter(a for a in full.elements() if t.es[a]), [first]
    for e, f in combinations_with_replacement(range(1, 5), 2):
        out = side[e] + (side[f] if f != e else [])
        rest = sorted((low - Counter(out)).elements(), key=cheap)
        if 0 < len(out) <= size <= len(out) + len(rest):
            found.append(tuple(sorted(out + rest[:size - len(out)])))
    return list(dict.fromkeys(found))


def choose(room, seat: int, kernel, weights, ace_rule: bool = False, value=None) -> List[int]:
    """The card ids to bury. `room`: with the kitty in the dealer's hand; `kernel`: a program with `kitty_values`, `weights`: its rule's.
    `value(defenders' points, threshold, step, attacking)`: what the end of a deal is worth, in place of the program's own levels."""
    base, size, hand = v4.ai_sj_bury(room, seat), room.config.kitty_size, room.seats[seat].hand
    if kernel is None or room.config.num_decks != 2 or len(hand) != 33:
        return base
    t = sj_kernel.trump(room.trump_suit, room.trump_rank)
    end, chosen, full = time.monotonic() + LIMIT, set(base), Counter(t.index[c.alias] for c in hand)
    first = tuple(sorted(t.index[c.alias] for c in hand if c.card_id in chosen))
    view = v1.clone_sj_view_for_ai(room, seat)
    ok, err = view.submit_bury(seat, base)
    if not ok:
        raise ValueError(err)
    rng = random.Random(room.frame_id * 77 + seat)
    ctx, deals = beliefs._build_belief_context(view, seat, v1._card_meta_table(room.trump_suit, room.trump_rank)), []

    def values(kitties, start, n):
        """For each kitty its result on n deals."""
        while len(deals) < 75 * (start + n):
            hands, _ = beliefs._sample_world_bayesian(ctx, rng)
            deals.extend(t.index[c[4]] for k in (1, 2, 3) for c in hands[(seat + k) % 4])
        kept = [a for k in kitties for a in (full - Counter(k)).elements()]
        left, top = zip(*(_public(t, k) for k in kitties))
        out, aim = (ctypes.c_double * (n * len(kitties)))(), (room.config.score_threshold, room.config.score_step)
        kernel.kitty_values(ctypes.byref(t.c), sj_kernel._shorts(deals[75 * start:75 * (start + n)]), n, sj_kernel._shorts(kept),
                            sj_kernel._ints([sum(t.pts[a] for a in k) for k in kitties]), sj_kernel._ints([x for v in left for x in v]),
                            sj_kernel._ints([x for v in top for x in v]), len(kitties), weights, *((FAR, FAR // 10) if value else aim), out)
        if value:  # with such a threshold the program gives 2.5 (without points 3.5) less 0.0025 for each point
            out = [value(round((2.5 - x) * 400) if x < 3 else 0, *aim, False) for x in out]
        return [out[n * i:n * (i + 1)] for i in range(len(kitties))]

    def means(kitties, n):
        return {k: sum(v) / n for k, v in zip(kitties, values(kitties, 0, n))}

    aces = {a for a in full if t.aliases[a][0] == "A" and t.es[a]} if ace_rule else set()

    def allowed(kitty):
        """By `ace_rule` a side ace may go into the kitty only if that empties its suit."""
        gone = {t.es[a] for a in aces & set(kitty)}
        return not gone or all(t.es[a] not in gone for a in full - Counter(kitty))

    if not allowed(first):  # the rule's kitty, with the lowest cards in place of its aces
        low = sorted((a for a in (full - Counter(first)).elements() if t.es[a] and a not in aces), key=lambda a: (t.pts[a] > 0, t.ord[a]))
        first = tuple(sorted([a for a in first if a not in aces] + low[:sum(a in aces for a in first)]))
        if len(first) != size:
            return base
        base, want = [], Counter(first)
        for c in hand:
            if want[t.index[c.alias]] > 0:
                want[t.index[c.alias]] -= 1
                base.append(c.card_id)
    seen = means([k for k in _starts(t, full, first, size) if allowed(k)], MANY)
    best = max(seen, key=seen.get)
    for _ in range(ROUNDS):
        if time.monotonic() > end:
            break
        swaps = {tuple(sorted((Counter(best) - Counter([out]) + Counter([into])).elements()))
                 for out in set(best) for into in full - Counter(best) if into != out and into < 52}
        swaps = sorted(k for k in swaps - set(seen) if allowed(k))
        if not swaps:
            break
        rough = means(swaps, FEW)
        seen.update(means(sorted(swaps, key=rough.get, reverse=True)[:KEEP], MANY))
        better = max(seen, key=seen.get)
        if better == best:
            break
        best = better
    if best == first:
        return base
    gains = [a - b for a, b in zip(*values([best, first], MANY, CHECK))]
    gain = sum(gains) / CHECK
    error = (sum((g - gain) ** 2 for g in gains) / CHECK / (CHECK - 1)) ** 0.5
    if gain <= max(LEAST, SURE * error):
        return base
    want, ids = Counter(best), []
    for c in hand:
        if want[t.index[c.alias]] > 0:
            want[t.index[c.alias]] -= 1
            ids.append(c.card_id)
    return ids
