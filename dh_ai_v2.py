"""DoubleHearts (拱猪牵羊) play AI, version 2.

Like version 1 (`advanced_ai._ai_dh_play_v1`): deal the unseen cards at random in ways that fit everything known, play each
deal to the end of the frame with a fast rule for all four seats, and choose the play with the best average result.
What differs, with the strength it brought in matches against version 1 in training/TRAINING_GUIDE.md:

* 300 deals per move instead of 48. The choice is a difference between averages, and with 48 deals chance decided too often.
* The fast rule's weights were tuned over whole frames. It no longer wins or leads the sheep (JD) while a higher diamond
  is still to come, and it leads low spades to drive out the pig (QS).
* Exposures and the three passed cards are chosen by the same kind of search instead of by fixed rules.
* The hand-written corrections of single plays and the extra weight on the worst deals are gone; with a better
  fast rule and more deals they only added error.

The deals are played out by dh_playout.c (see playout_kernel.py). Without a C compiler the same rule runs in Python: about
20 times slower, so it works under a time limit and stops spending deals on plays that are clearly behind.

DH_BOT_VERSION=v1 switches back to version 1.
"""
from __future__ import annotations

import ctypes
import itertools
import math
import random
import time
from collections import Counter
from typing import List, Optional, Sequence, Tuple

import advanced_ai as v1
import playout_kernel
from game_engine import RANK_ALIASES, Card

NUM_WORLDS = 300
PYTHON_TIME_BUDGET = 1.2  # seconds per move without the C kernel

# Weights of the fast rule, in the order of the enum in dh_playout.c. d_: discarding or losing a trick, l_: leading,
# f_: following suit, f2_: following a pair. Units are points at the standard base score.
WEIGHTS = {
    "d_qs": 9.11, "d_jd": 21.48, "d_tc": 0.9794, "d_h": 0.2148, "d_hr": 1.075, "d_h0": -1.145, "d_sk": 20.12,
    "d_sl": -5.493, "d_r": 1.665, "d_dk": 30.91, "d_short": 3.54,
    "l_qs": 132.9, "l_tc": 88.06, "l_sk": 154.1, "l_jd_top": -7.478, "l_jd_ctrl": 59.4, "l_jd": 100.5,
    "l_pull": -12.39, "l_hh": 113, "l_hm": 6.619, "l_hl": -14.34, "l_void": 51.26, "l_len": 2.104, "l_s": -1.439,
    "l_sq": 9.574,
    "f_sk": 145.2, "f_jd": 313.3, "f_win": -43.15, "f_lose": 30.29, "f_r": 0.507, "f_last": 37.25, "f2_lose": 60.06,
}
W = tuple(WEIGHTS.values())
(D_QS, D_JD, D_TC, D_H, D_HR, D_H0, D_SK, D_SL, D_R, D_DK, D_SHORT, L_QS, L_TC, L_SK, L_JD_TOP, L_JD_CTRL, L_JD, L_PULL,
 L_HH, L_HM, L_HL, L_VOID, L_LEN, L_S, L_SQ, F_SK, F_JD, F_WIN, F_LOSE, F_R, F_LAST, F2_LOSE) = W

# A card is a number: (suit * 13 + rank - 2) * 3 + times exposed; suits C D S H = 0..3.
SUIT, RANK, FACE, EXPOSED = v1._DH_I_SUIT, v1._DH_I_RANK, v1._DH_I_ALIAS, v1._DH_I_EXP
KIND, VALUE, BANNED = v1._DH_I_KIND, v1._DH_I_UNIT_VAL, v1._DH_I_R1_BAN
DOUBLER, SHEEP, PIG, HEART, ZERO_HEART = 1, 2, 4, 8, 16  # KIND; 10C, JD, QS, hearts with a value, hearts 2-4
SPADES, DIAMONDS = 2, 1
OPENER = 0  # 2C, always led first


class Table:
    """Numbers that stay the same while one move is being decided."""

    def __init__(self, room, seat: int):
        cfg, two = room.config, room.config.num_decks == 2
        self.exp, self.get, self.scale = cfg.mult_exp, cfg.mult_get, cfg.base_score / 10.0
        self.hearts, self.scored = 13 * cfg.num_decks, 16 * cfg.num_decks
        self.moon_opp, self.moon_hand, self.moon_got, self.moon_feed = (7, 11, 6, 10) if two else (4, 6, 3, 5)
        self.seat, self.leader, self.first_round = seat, room.leader, bool(room.first_round)
        self.actor = seat  # who makes the play that is being tried; results are always for `seat`
        self.trick = [[v1._dh_card_code(c) for c in cs] for _, cs in room.current_trick]
        self.voids = [sum(1 << v1._DH_SUIT_INT[s] for s in vs) for vs in v1._dh_current_voids(room)]
        self.won = Won([[v1._dh_card_code(c) for c in room.seats[i].assets] for i in range(4)], self)
        # Someone else is collecting all hearts: taking a first heart ourselves is worth something.
        self.block_moon = self.moon_threat(self.won.hearts) >= 0

    def moon_threat(self, hearts: Sequence[int]) -> int:
        best, most = -1, 0
        for i in range(4):
            if i != self.seat and hearts[i] > most:
                best, most = i, hearts[i]
        return best if most >= self.moon_opp else -1

    def factor(self, doublers: int, top_exposed: int) -> float:
        return 1.0 + top_exposed * self.exp + doublers * self.get if doublers else 1.0


class Won:
    """What each seat has won: counts, and point sums before the doubler (10C) is applied."""
    __slots__ = ("others", "doublers", "top_exposed", "hearts", "heart_sum", "other_sum", "pig_sum", "doubler_sum")

    def __init__(self, cards: Optional[List[List[int]]] = None, t: Optional[Table] = None):
        for name in self.__slots__:
            setattr(self, name, [0] * 4 if name in ("others", "doublers", "top_exposed", "hearts") else [0.0] * 4)
        for i, cs in enumerate(cards or ()):
            self.take(i, cs, t.scale)

    def copy(self) -> "Won":
        w = Won.__new__(Won)
        for name in self.__slots__:
            setattr(w, name, getattr(self, name)[:])
        return w

    def take(self, i: int, cards: Sequence[int], scale: float) -> None:
        for c in cards:
            k = KIND[c]
            if not k:
                continue
            value = VALUE[c] * scale
            if k == DOUBLER:
                self.doublers[i] += 1
                self.top_exposed[i] = max(self.top_exposed[i], EXPOSED[c])
                self.doubler_sum[i] += value
                continue
            self.others[i] += 1
            if k >= HEART:
                self.hearts[i] += 1
                self.heart_sum[i] += value if k == HEART else 0.0
            else:
                self.other_sum[i] += value
                if k == PIG:
                    self.pig_sum[i] += value

    def running(self, t: Table) -> List[float]:
        return [((-self.heart_sum[i] if self.hearts[i] == t.hearts else self.heart_sum[i]) + self.other_sum[i])
                * t.factor(self.doublers[i], self.top_exposed[i]) if self.others[i] else 0.0 for i in range(4)]

    def final(self, t: Table) -> List[float]:
        out = []
        for i in range(4):
            if not self.others[i]:
                out.append(self.doubler_sum[i])
                continue
            every_heart = self.hearts[i] == t.hearts
            hearts = -self.heart_sum[i] if every_heart else self.heart_sum[i]
            other = self.other_sum[i]
            if every_heart and self.others[i] + self.doublers[i] == t.scored:
                other -= 2.0 * self.pig_sum[i]
            out.append((hearts + other) * t.factor(self.doublers[i], self.top_exposed[i]))
        return out


# ------------------------------------------------------------------ the fast rule (Python; dh_playout.c is the same)

def _discard_value(c, winner, score, won, moon, has_pig, has_sheep, t) -> float:
    """How good it is to give card c to `winner`."""
    k, r = KIND[c], RANK[c]
    if k == PIG:
        return -VALUE[c] * t.scale * 1.6 + D_QS
    if k == SHEEP:
        return -VALUE[c] * t.scale * 1.5 - D_JD
    if k == DOUBLER:
        return -v1._dh_i_tc_marg(score[winner], won.others[winner], won.doublers[winner], won.top_exposed[winner],
                                 EXPOSED[c], t.exp, t.get, t.scale) * D_TC
    feeds = winner == moon and won.hearts[winner] >= t.moon_feed
    if k == HEART:
        value = -VALUE[c] * t.scale
        return -value * 0.65 - 15.0 if feeds else value * D_H + r * D_HR
    if k == ZERO_HEART:
        return -18.0 if feeds else D_H0
    if SUIT[c] == SPADES:
        if r >= 13 and not has_pig:
            return D_SK + (r - 12) * 6.0
        if r < 12 and has_pig:
            return D_SL + r * 0.2
    return r * D_R - (D_DK if has_sheep and r > 11 and SUIT[c] == DIAMONDS else 0.0)


def _trick_value(cards, score, won, me, moon, t) -> float:
    return v1._dh_i_trick_ev(cards, score[me], won.others[me], won.doublers[me], won.top_exposed[me], won.hearts[me],
                             moon, me, t.scale, t.exp, t.get, t.moon_feed)


def _pick(hands, seat, trick, leader, first_round, won, voids, t) -> List[int]:
    hand, score, moon = hands[seat], won.running(t), t.moon_threat(won.hearts)
    pig_out = high_diamond_out = False  # held by somebody else
    for i in range(4):
        if i != seat:
            for c in hands[i]:
                if KIND[c] == PIG:
                    pig_out = True
                elif 69 <= c < 78:  # QD KD AD
                    high_diamond_out = True
    kinds = [KIND[c] for c in hand]
    has_pig, has_sheep = PIG in kinds, SHEEP in kinds
    count = [0, 0, 0, 0]
    for c in hand:
        count[SUIT[c]] += 1

    if not trick:
        own_control = any(SUIT[c] == DIAMONDS and RANK[c] >= 13 for c in hand)
        moon_try = count[3] >= t.moon_hand and won.hearts[seat] >= t.moon_got
        all_void = voids[(seat + 1) & 3] & voids[(seat + 2) & 3] & voids[(seat + 3) & 3]
        best, best_key = hand[0], (math.inf, 0)
        for c in hand:
            k, s, r = KIND[c], SUIT[c], RANK[c]
            if k == PIG:
                cost = L_QS
            elif k == DOUBLER:
                cost = 115.0 if score[seat] <= 0 else L_TC
            elif pig_out and s == SPADES and r >= 13:
                cost = L_SK
            elif k == SHEEP:
                cost = L_JD_TOP if not high_diamond_out else L_JD_CTRL if own_control else L_JD
            elif has_sheep and high_diamond_out and s == DIAMONDS and r >= 13:
                cost = r * 0.5 - L_PULL
            elif k == HEART and not moon_try:
                cost = (L_HH if r >= 11 else L_HM) + r
            elif k == ZERO_HEART and not moon_try:
                cost = L_HL + r
            elif all_void >> s & 1 and score[seat] > -100 and not moon_try:
                cost = L_VOID + r * 0.2
            else:
                cost = r * 0.5 + L_LEN * count[s]
                if s == SPADES:
                    cost += L_S if pig_out else L_SQ if has_pig else 0.0
            if (cost, r) < best_key:
                best, best_key = c, (cost, r)
        return [best]

    suit = SUIT[trick[0][0]]
    same = [c for c in hand if SUIT[c] == suit]
    winner = v1._dh_i_winner(trick, leader)
    table = [c for cs in trick for c in cs]
    if len(trick[0]) == 1:
        if len(same) == 1:
            return same
        if not same:
            pool = ([c for c in hand if not BANNED[c]] or hand) if first_round else hand
            count = [0, 0, 0, 0]
            for c in pool:
                count[SUIT[c]] += 1
            return [max(pool, key=lambda c: _discard_value(c, winner, score, won, moon, has_pig, has_sheep, t)
                        - D_SHORT * count[SUIT[c]])]
        behind = 3 - len(trick)
        top = max(RANK[c] for c in table if SUIT[c] == suit)
        risky_spade = suit == SPADES and behind and pig_out and not any(KIND[c] == PIG for c in table) \
            and any(RANK[c] < 12 for c in same)

        def value(c):
            r = RANK[c]
            if r <= top:
                return _discard_value(c, winner, score, won, moon, has_pig, has_sheep, t)
            gain = _trick_value(table + [c], score, won, seat, moon, t)
            v = gain + F_WIN if gain > 0 else gain - F_LOSE + r * F_R + (0.0 if behind else F_LAST)
            if behind and high_diamond_out and KIND[c] == SHEEP:
                return v - F_JD * t.scale * behind
            return v - F_SK * (1.0 + 0.25 * behind) if risky_spade and r >= 13 else v
        return [max(same, key=value)]

    if len(same) < 2:
        pool = [c for c in hand if SUIT[c] != suit and not (first_round and BANNED[c])]
        pool.sort(key=lambda c: _discard_value(c, winner, score, won, moon, has_pig, False, t), reverse=True)
        chosen = (same + pool)[:2]
        rest = list(hand)
        for c in chosen:
            rest.remove(c)
        return chosen + rest[:2 - len(chosen)]
    same.sort(key=RANK.__getitem__)
    pairs, i = [], 0
    while i + 1 < len(same):
        if FACE[same[i]] == FACE[same[i + 1]]:
            pairs.append(same[i:i + 2])
            i += 1
        i += 1
    options = [pairs[0], pairs[-1]] if pairs else [same[:2], same[-2:]]

    def pair_value(p):
        if v1._dh_i_winner(trick + [p], leader) == seat:
            gain = _trick_value(table + p, score, won, seat, moon, t)
            return gain + 30.0 if gain > 0 else gain - F2_LOSE
        return sum(_discard_value(c, winner, score, won, moon, has_pig, False, t) for c in p)
    return max(options, key=pair_value)


def _playout(world, play, t: Table) -> float:
    """Result of `play` in one deal: own score against the mean of the others, half weight (as in version 1)."""
    won = _play_to_end(world, play, t)
    return _result(won.final(t), won.hearts, t)


def _play_to_end(world, play, t: Table) -> Won:
    hands, won, voids = [list(h) for h in world], t.won.copy(), t.voids[:]
    trick, cur, leader, first_round = [list(cs) for cs in t.trick], t.actor, t.leader, t.first_round
    move = list(play)
    while True:
        for c in move:
            hands[cur].remove(c)
            if SUIT[c] != SUIT[(trick[0] if trick else move)[0]]:
                voids[cur] |= 1 << SUIT[trick[0][0]]
        trick.append(move)
        cur = (cur + 1) & 3
        if len(trick) == 4:
            leader = cur = v1._dh_i_winner(trick, leader)
            won.take(cur, [c for cs in trick for c in cs], t.scale)
            trick, first_round = [], False
            if not hands[cur]:
                break
        move = _pick(hands, cur, trick, leader, first_round, won, voids, t)
    return won


def _result(final, hearts, t: Table) -> float:
    me = final[t.seat]
    value = me - (sum(final) - me) / 6.0
    return value + 45.0 if t.block_moon and hearts[t.seat] > 0 and t.won.hearts[t.seat] == 0 else value


# ------------------------------------------------------------------ C kernel

KERNEL = playout_kernel.load("dh_playout.c")
if KERNEL is not None:
    KERNEL.init()
_WEIGHTS_C = (ctypes.c_double * len(W))(*W)


def _kernel_scores(plays, worlds, t: Table, finals=None) -> List[float]:
    n, w = len(worlds), t.won
    hands = (ctypes.c_int * (n * 120))(*[c for world in worlds for h in world for c in h + [-1] * (30 - len(h))])
    counts = (ctypes.c_int * 20)(*w.others, *w.doublers, *w.top_exposed, *w.hearts, *t.voids)
    sums = (ctypes.c_double * 16)(*w.heart_sum, *w.other_sum, *w.pig_sum, *w.doubler_sum)
    trick = (ctypes.c_int * 8)(*[c for cs in t.trick for c in (cs + [-1])[:2]])
    config = (ctypes.c_double * 9)(t.exp, t.get, t.scale, t.hearts, t.scored, t.moon_opp, t.moon_hand, t.moon_got, t.moon_feed)
    out, scores = (ctypes.c_double * n)(), []
    for k, p in enumerate(plays):
        KERNEL.rollouts(n, hands, counts, sums, t.actor, t.seat, t.leader, int(t.first_round), len(t.trick), trick,
                        (ctypes.c_int * 2)(*(p + [-1])[:2]), int(t.block_moon), config, _WEIGHTS_C, out, finals and finals[k])
        scores.append(sum(out) / n)
    return scores


def _python_scores(plays, worlds, t: Table, deadline: float) -> List[float]:
    """Average of every play; plays clearly behind the leader (2 standard errors) are dropped and score -inf."""
    live, results = list(range(len(plays))), [[] for _ in plays]
    for start in range(0, len(worlds), 12):
        for world in worlds[start:start + 12]:
            for k in live:
                results[k].append(_playout(world, plays[k], t))
        n = len(results[live[0]])
        lead = max(live, key=lambda k: sum(results[k]))
        keep = []
        for k in live:
            d = [a - b for a, b in zip(results[lead], results[k])]
            mean = sum(d) / n
            if mean * mean * n * (n - 1) <= 4.0 * sum((x - mean) ** 2 for x in d):
                keep.append(k)
        if deadline == math.inf:
            continue
        live = keep
        if len(live) == 1 or time.perf_counter() > deadline:
            break
    return [sum(r) / len(r) if k in live else -math.inf for k, r in enumerate(results)]


def score_plays(room, seat: int, num_worlds: Optional[int] = None, race: bool = True, plays: Optional[list] = None) -> Tuple[list, List[float]]:
    """(distinct legal plays, average result of each). With one legal play, or a play of 3+ cards, no search is made.

    plays: what to compare. By default the list this version has always used, which lacks some answers to a pair; see dh_plays.py.
    race=False: Python, too, tries every play in every deal, without a time limit (for training labels).
    """
    plays = plays or v1._dh_distinct_legal_plays(room, seat)
    if len(plays) == 1 or any(len(p) > 2 for p in plays):
        return plays[:1], [0.0]
    start = time.perf_counter()
    worlds = [[[v1._dh_card_code(c) for c in w[i]] for i in range(4)]
              for w in v1._dh_sample_worlds(room, seat, num_worlds=num_worlds or NUM_WORLDS)]
    t, codes = Table(room, seat), [[v1._dh_card_code(c) for c in p] for p in plays]
    if KERNEL is not None:
        return plays, _kernel_scores(codes, worlds, t)
    return plays, _python_scores(codes, worlds, t, start + PYTHON_TIME_BUDGET if race else math.inf)


def fast_play(room, seat: int) -> List[int]:
    """The fast rule's own play. It is not search, and it looks at two facts about hidden hands (see `_pick`)."""
    plays = v1._dh_distinct_legal_plays(room, seat)
    if len(plays) == 1 or (room.first_round and not room.current_trick):  # the opening lead must be 2C
        return [c.card_id for c in plays[0]]
    t, hand = Table(room, seat), {}
    for c in room.seats[seat].hand:
        hand.setdefault(v1._dh_card_code(c), []).append(c.card_id)
    hands = [[v1._dh_card_code(c) for c in room.seats[i].hand] for i in range(4)]
    return [hand[c].pop() for c in _pick(hands, seat, t.trick, t.leader, t.first_round, t.won, t.voids, t)]


def finish_actual_deal(room, seat: int, plays) -> List[List[float]]:
    """For training labels: scores of seats 0-3 after each play, when the fast rule finishes the deal as it really is."""
    t, codes = Table(room, seat), [[v1._dh_card_code(c) for c in p] for p in plays]
    world = [[v1._dh_card_code(c) for c in room.seats[i].hand] for i in range(4)]
    if KERNEL is None:
        return [_play_to_end(world, p, t).final(t) for p in codes]
    finals = [(ctypes.c_double * 4)() for _ in codes]
    _kernel_scores(codes, [world], t, finals)
    return [list(f) for f in finals]


def ai_dh_play(room, seat: int, num_worlds: Optional[int] = None) -> List[int]:
    plays, scores = score_plays(room, seat, num_worlds)
    return [c.card_id for c in plays[scores.index(max(scores))]]


# ------------------------------------------------------------------ before the first trick

def _whole_frame_scores(plans, t: Table) -> List[float]:
    """Average result of each plan. A plan is a list of complete deals; the k-th deals of all plans belong together."""
    scores = []
    for worlds in plans:
        by_leader, total = {}, 0.0
        for k, world in enumerate(worlds):
            holders = [i for i in range(4) if OPENER in world[i]]
            by_leader.setdefault(holders[k % len(holders)], []).append(world)
        for t.leader, group in by_leader.items():
            t.actor, t.first_round = t.leader, True
            mean = _kernel_scores([[OPENER]], group, t) if KERNEL is not None else _python_scores([[OPENER]], group, t, math.inf)
            total += mean[0] * len(group)
        scores.append(total / len(worlds))
    return scores


EXPOSE_GATE = 0.0  # points per frame by which an exposure must beat exposing nothing


def score_exposures(room, seat: int, num_worlds: Optional[int] = None, judge=None) -> Tuple[list, List[float]]:
    """(every set of cards that can be exposed, average result of each). The first set is always "nothing".

    Seats that have not decided yet are taken to pass.
    `judge` plays the deals to the end in place of _whole_frame_scores.
    """
    by_alias = {}
    for c in room.seats[seat].hand:
        if c.is_exposable:
            by_alias.setdefault(c.alias, []).append(c)
    options = [[c for cards, n in zip(by_alias.values(), pick) for c in cards[:n]]
               for pick in itertools.product(*(range(len(cards) + 1) for cards in by_alias.values()))]
    if len(options) == 1:
        return options, [0.0]
    n = num_worlds or (NUM_WORLDS if KERNEL is not None else 48)
    worlds = [[[v1._dh_card_code(c) for c in w[i]] for i in range(4)] for w in v1._dh_sample_worlds(room, seat, num_worlds=n)]

    def exposed(cards):
        raised = list(range(156))  # card after this exposure
        for c in cards:
            same = range(126, 156) if c.is_heart else range(v1._dh_card_code(c) // 3 * 3, v1._dh_card_code(c) // 3 * 3 + 3)
            for code in same:
                raised[code] = min(raised[code] + 1, code // 3 * 3 + 2)
        return [[[raised[c] for c in h] for h in world] for world in worlds]
    return options, (judge or _whole_frame_scores)(map(exposed, options), Table(room, seat))


def ai_dh_expose(room, seat: int, num_worlds: Optional[int] = None) -> List[int]:
    """Card ids to expose; empty: nothing."""
    options, scores = score_exposures(room, seat, num_worlds)
    best = scores.index(max(scores))
    return [c.card_id for c in options[best]] if scores[best] > scores[0] + EXPOSE_GATE else []


def ai_dh_trade(room, seat: int, num_worlds: int = NUM_WORLDS) -> List[int]:
    """Ids of the three cards to pass: version 1's choice, improved one card at a time over sampled deals.

    The other seats are taken to pass by version 1's rule and nobody to expose. The result must beat version 1's choice on
    fresh deals too, because the best of many candidates always looks better than it is.
    """
    rule, hand, gap = v1._ai_dh_trade_v1(room, seat), room.seats[seat].hand, room.trade_gap
    if KERNEL is None or not gap or len(rule) != 3:
        return rule
    t, rng, decks = Table(room, seat), random.Random((room.frame_id * 1009) ^ (seat * 31) ^ 77), room.config.num_decks
    own = Counter(v1._dh_card_code(c) for c in hand)
    unseen = list((Counter({c: decks for c in range(0, 156, 3)}) - own).elements())
    size, others = len(hand), [i for i in range(4) if i != seat]

    def sample(n):
        """Deals after the trade, still without this seat's own cards."""
        deals = []
        for _ in range(n):
            rng.shuffle(unseen)
            deal = [[] for _ in range(4)]
            for k, i in enumerate(others):
                cards = [Card(j, RANK_ALIASES[RANK[c] - 2], "CDSH"[SUIT[c]], 0) for j, c in enumerate(unseen[k * size:(k + 1) * size])]
                passed = set(v1.trade_rule(cards, room.config))
                for c in cards:
                    deal[(i + gap) % 4 if c.card_id in passed else i].append(v1._dh_card_code(c))
            deals.append(deal)
        return deals

    def scores(choices, deals):
        def complete(choice):
            kept = list((own - Counter(choice)).elements())
            return [[h + (kept if i == seat else list(choice) if i == (seat + gap) % 4 else []) for i, h in enumerate(deal)]
                    for deal in deals]
        return _whole_frame_scores(map(complete, choices), t)

    deals, ids = sample(num_worlds), set(rule)
    start = best = tuple(sorted(v1._dh_card_code(c) for c in hand if c.card_id in ids))
    seen = {start: scores([start], deals)[0]}
    for _ in range(5):
        near = {tuple(sorted(best[:k] + (new,) + best[k + 1:])) for k in range(3) for new in own - Counter(best)}
        near = sorted(near - set(seen))
        rough = dict(zip(near, scores(near, deals[:num_worlds // 6])))
        found = sorted(near, key=rough.get, reverse=True)[:12]
        seen.update(zip(found, scores(found, deals)))
        if max(seen, key=seen.get) == best:
            break
        best = max(seen, key=seen.get)
    if best != start:
        old, new = scores([start, best], sample(2 * num_worlds))
        if new > old:
            want, rule = Counter(best), []
            for c in hand:
                code = v1._dh_card_code(c)
                if want[code]:
                    want[code] -= 1
                    rule.append(c.card_id)
    return rule
