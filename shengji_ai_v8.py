"""Shengji AI v8: v6 with a better fast policy, no reckless throws, and more initiative for the partner.

The search is v6's: sampled deals shared by all candidate plays, and candidates that fall clearly behind are dropped.
What differs:
  * `_rollout_pick_v8`, the fast policy that plays out each sampled deal, weighs expected trick points and tempo against
    the price of the card. Its weights (`PARAMS`) were tuned on results: +0.61 +- 0.01 levels/hand between fast policies.
  * Throws that an unseen card could beat are no longer candidates (`_sj_lead_candidates`).
  * More ruffs are considered (`_sj_follow_candidates_v2`), and winning a trick the partner led gets a small bonus
    (`TAKE_OVER`). It now ruffs more often when the partner leads a suit it is void in, and ducks less on trump leads.
Sampled deals are played out by sj_playout.c when a C compiler is available; `_simulate_from_root_v8` is the same in Python.
Match results against v6 are in training/TRAINING_GUIDE.md.
"""
from __future__ import annotations

import ctypes
import math
import random
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import shengji_ai as v1
import sj_kernel
import shengji_ai_v3 as v3
import shengji_ai_v4 as v4
import shengji_ai_v5 as v5
from shengji_bot import belief as v2_belief
from shengji_bot import moves as v2_moves
from shengji_bot import policy as v2_policy
from shengji_bot import search as v2_search
from shengji_engine import (
    SCard,
    ShengjiRoom,
    check_throw_beaten_details,
    decompose_same_suit,
    effective_suit,
    kitty_multiplier,
    rank_order_in_suit,
    resolve_shengji_trick,
    team_of,
)

clone_sj_view_for_ai = v1.clone_sj_view_for_ai
decode_partner_signals = v1.decode_partner_signals
_sj_unseen_pool = v1._sj_unseen_pool
_sj_sample_worlds = v2_belief._sj_sample_worlds
ai_sj_call = v2_policy.ai_sj_call
ai_sj_bury = v4.ai_sj_bury


def _sj_lead_candidates(room: ShengjiRoom, seat: int) -> List[List[SCard]]:
    """v3's list without throws that an unseen card could beat.

    A failed throw only forces its smallest part, so the search saw A+4 as never worse than leading the 4 and threw it
    whenever it could: over half of the side-suit throws failed. It cannot see the real price, which is showing the ace.
    """
    out = v3._sj_lead_candidates(room, seat)
    ts, tr = room.trump_suit, room.trump_rank
    throws = [cs for cs in out if len(decompose_same_suit(cs, ts, tr)) >= 2]
    if not throws:
        return out
    pool = [SCard(-1 - i, a) for i, a in enumerate(a for a, n in v1._sj_unseen_pool(room, seat).items() for _ in range(n))]
    voids = v1._sj_hard_voids_str(room)
    risky = set()
    for cs in throws:
        es = effective_suit(cs[0], ts, tr)
        hands = [[] if s == seat or es in voids[s] else pool for s in range(4)]
        if check_throw_beaten_details(seat, decompose_same_suit(cs, ts, tr), es, hands, ts, tr)[0] is not None:
            risky.add(id(cs))
    return [cs for cs in out if id(cs) not in risky] or out[:1]



def _sj_follow_candidates_v2(room: ShengjiRoom, seat: int) -> List[List[SCard]]:
    """v3's list, plus ruffing a single the partner led into my void while the partner still holds the trick.

    v3 offers that ruff only when there are points on the table, although the last seat may still beat the partner.
    """
    out = v3._sj_follow_candidates_v2(room, seat)
    lead, ts, tr = room.lead_cards, room.trump_suit, room.trump_rank
    if len(lead) != 1 or len(room.current_trick) == 3:
        return out
    hand, ls = room.seats[seat].hand, effective_suit(lead[0], ts, tr)
    if ls == "TRUMP" or any(effective_suit(c, ts, tr) == ls for c in hand):
        return out
    trumps = sorted((c for c in hand if effective_suit(c, ts, tr) == "TRUMP"), key=lambda c: rank_order_in_suit(c, ts, tr))
    wins = [c for c in trumps if resolve_shengji_trick(list(room.current_trick) + [(seat, [c])], ts, tr) == seat]
    known = {tuple(c.alias for c in p) for p in out}
    # The cheapest one, the cheapest without points, and one that is harder to over-ruff.
    for c in wins[:1] + [c for c in wins if c.points == 0][:1] + [c for c in wins if not c.is_joker][-1:]:
        if (c.alias,) not in known:
            known.add((c.alias,))
            out.append([c])
    return out



def _build_suit_desc_tables(a_es: List[int], a_ord: List[int]) -> Tuple[List[List[int]], List[int]]:
    """Per effective suit 0..4: alias indices sorted descending by rank order."""
    by_s: List[List[Tuple[int, int]]] = [[], [], [], [], []]
    for ai in range(54):
        by_s[a_es[ai]].append((a_ord[ai], ai))
    suit_desc: List[List[int]] = []
    for es in range(5):
        by_s[es].sort(reverse=True)
        suit_desc.append([ai for _, ai in by_s[es]])
    return suit_desc, [0, 0, 0, 0, 0]


# Levels added to winning a trick that the partner led and an opponent is winning. The search rates winning and ducking
# there almost equally, so without this it often ducked. In 400 duplicate deals it cost nothing (-0.005 +- 0.024).
TAKE_OVER = 0.08

# Weights of the fast policy that plays out every sampled deal, in card points. Tuned on results, not by hand.
PARAMS = {
    # chance that the best card on the table survives one opponent still to play
    "q_low": 0.37, "q_ord": 0.11, "q_master": 0.84, "q_ruff": 0.33, "q_partner": 0.35,
    "tempo": 2.26, "future": 6.43,  # value of leading next; points still expected on this trick
    # price of spending a card
    "c_trump": 3.84, "c_tr_ord": 3.26, "c_level": 3.82, "c_sj": 8.71, "c_bj": 13.88, "c_ord": 1.99, "c_master": 3.55, "c_pair": 3.75,
    "c_short": 0.58, "late": 1.3,
    # leads: a base value per kind of lead, then adjustments
    "l_tractor": 23.14, "l_pair": 7.22, "l_pair_master": 11.79, "l_pair_ord": 5.06, "l_pair_trump": -4.47,
    "l_master": 10.46, "l_master_pts": 0.45, "l_low": 0.41, "l_low_ord": -7.44, "l_low_pts": -0.59, "l_low_len": -0.27,
    "l_partner_ruff": 5.8, "l_risk": 2.66, "l_trump": -8.28, "l_trump_dealer": 0.72, "l_trump_len": -0.12,
    "l_trump_master": 1.21, "l_keep_last": 13.47,
}
_PARAMS_C = (ctypes.c_double * len(PARAMS))(*PARAMS.values())  # for sj_playout.c, which relies on this order


def _rollout_pick_v8(
    hand: List[int],
    lead: List[int],
    trick: List[Tuple[int, List[int]]],
    seat: int,
    dealer_team: int,
    voids_m: List[int],
    top_ord_rem: List[int],
    a_es, a_ord, a_pts, a_is_j, a_is_a,
    ts, tr, aliases,
    kitty_pts: int,
) -> List[int]:
    """Fast policy for playing out a deal: expected points and tempo of the trick minus the price of the cards spent."""
    P = PARAMS
    n_h = len(hand)
    vm_o1 = voids_m[(seat + 1) & 3]
    vm_o2 = voids_m[(seat + 3) & 3]
    if not lead:
        vm_p = voids_m[(seat + 2) & 3]
        opp_tr = not (vm_o1 & 1 and vm_o2 & 1)
        buckets: List[List[int]] = [[], [], [], [], []]
        for ai in hand:
            buckets[a_es[ai]].append(ai)
        dealer = (seat & 1) == dealer_team
        best: List[int] = []
        best_v = -1e18
        for es in range(5):
            grp = buckets[es]
            if not grp:
                continue
            bit = 1 << es
            top = top_ord_rem[es]
            n = len(grp)
            base = 0.0
            if es == 0:
                base = P["l_trump"] + (P["l_trump_dealer"] if dealer else 0.0) + P["l_trump_len"] * n
            elif opp_tr and ((vm_o1 & bit and not vm_o1 & 1) or (vm_o2 & bit and not vm_o2 & 1)):
                base = P["l_risk"]
            hi = lo = grp[0]
            lo_k = (a_pts[lo] > 0, a_ord[lo])
            for ai in grp:
                if a_ord[ai] > a_ord[hi]:
                    hi = ai
                k = (a_pts[ai] > 0, a_ord[ai])
                if k < lo_k:
                    lo_k, lo = k, ai
            if n >= 2:
                prs = v4._pairs_i(grp, a_ord)
                if prs:
                    if len(prs) >= 2:
                        mv = v4._best_tractor_i(prs)
                        if mv:
                            v = base + P["l_tractor"] + len(mv)
                            if v > best_v:
                                best_v, best = v, mv
                    po, pai = prs[-1]
                    v = base + P["l_pair"] + P["l_pair_ord"] * po / 12.0
                    if po >= top:
                        v += P["l_pair_master"]
                    if es == 0:
                        v += P["l_pair_trump"]
                    if v > best_v:
                        best_v, best = v, [pai, pai]
            if a_ord[hi] >= top:
                v = base + (P["l_trump_master"] if es == 0 else P["l_master"]) + P["l_master_pts"] * a_pts[hi]
                if es == 0 and 1 < n_h <= 4 and kitty_pts >= 10:
                    v -= P["l_keep_last"]
                if v > best_v:
                    best_v, best = v, [hi]
            v = base + P["l_low"] + P["l_low_ord"] * a_ord[lo] / 12.0 + P["l_low_pts"] * a_pts[lo] + P["l_low_len"] * n
            if es and vm_p & bit and not vm_p & 1:
                v += P["l_partner_ruff"]
            if v > best_v:
                best_v, best = v, [lo]
        return best

    if len(lead) > 1:
        return v4._rollout_pick_i(
            hand, lead, trick, seat, dealer_team, voids_m,
            a_es, a_ord, a_pts, a_is_j, a_is_a, ts, tr, aliases, kitty_pts,
        )

    ls = a_es[lead[0]]
    pool = [ai for ai in hand if a_es[ai] == ls]
    if len(pool) == 1:
        return pool
    void = not pool
    if void:
        pool = hand
    cur_win = trick[0][0]
    w_es, w_ord, pts = ls, a_ord[lead[0]], 0
    for st, cs in trick:
        ai = cs[0]
        pts += a_pts[ai]
        e, o = a_es[ai], a_ord[ai]
        if (w_es != 0 and e == 0) or (e == w_es and o > w_ord):
            cur_win, w_es, w_ord = st, e, o
    ours = (cur_win & 1) == (seat & 1)
    behind = 3 - len(trick)
    bit = 1 << ls
    ruffers = 0
    n_opp = 1 if behind else 0
    if behind and ls:
        ruffers += 1 if vm_o1 & bit and not vm_o1 & 1 else 0
    partner_behind = behind >= 2
    if behind == 3 or behind == 2:
        n_opp = 1  # seats play in turn, so the seats behind are opponent, partner(, opponent)

    def survive(es: int, o: int) -> float:
        if not n_opp:
            return 1.0
        top = top_ord_rem[es]
        q = P["q_master"] if o >= top else P["q_low"] + P["q_ord"] * o / (top or 1)
        if ruffers and es:
            q *= P["q_ruff"]
        return q

    held = survive(w_es, w_ord) if ours else 0.0
    if not ours and partner_behind:
        held = P["q_partner"]
    elif ours and partner_behind:
        held += (1.0 - held) * P["q_partner"]
    stake = pts + P["tempo"] + (P["future"] if behind else 0.0)
    late = P["late"] if n_h <= 5 else 1.0
    if n_h <= 4:
        stake += kitty_pts * 0.5
    counts = [0, 0, 0, 0, 0]
    if void:
        for ai in pool:
            counts[a_es[ai]] += 1
    best_c = pool[0]
    best_v = -1e18
    seen = -1
    for ai in pool:
        if ai == seen:
            continue
        seen = ai
        e, o, p = a_es[ai], a_ord[ai], a_pts[ai]
        if (e == 0 and w_es != 0) or (e == w_es and o > w_ord):
            win = survive(e, o)
            if partner_behind:
                win += (1.0 - win) * P["q_partner"]
            if ours and win < held:
                win = held  # the partner's card was as good
        else:
            win = held
        if e == 0:
            price = P["c_trump"] * (1 if ls else 0) + (
                P["c_bj"] if o == 15 else P["c_sj"] if o == 14 else P["c_level"] if o >= 12 else P["c_tr_ord"] * o / 12.0)
        else:
            price = P["c_ord"] * o / 12.0 + (P["c_master"] if o >= top_ord_rem[e] else 0.0)
            if void:
                price += P["c_short"] * counts[e]
        if pool.count(ai) > 1:
            price += P["c_pair"]
        v = win * stake + (2.0 * win - 1.0) * p - price * late
        if v > best_v:
            best_v, best_c = v, ai
    return [best_c]


def _unbeaten_part(play, hands, seat, a_es, ts, tr, aliases, es_str_table) -> List[int]:
    """What a lead turns into: a throw that another hand can beat shrinks to the beaten part."""
    if len(play) < 2 or (len(play) == 2 and play[0] == play[1]):
        return play
    comps = decompose_same_suit([SCard(j, aliases[ai]) for j, ai in enumerate(play)], ts, tr)
    if len(comps) < 2:
        return play
    cards = [[SCard(s_i * 100 + j, aliases[ai]) for j, ai in enumerate(hands[s_i])] for s_i in range(4)]
    beaten, _ = check_throw_beaten_details(seat, comps, es_str_table[a_es[play[0]]], cards, ts, tr)
    if beaten is None:
        return play
    ids = {c.card_id for c in beaten.cards}
    return [ai for j, ai in enumerate(play) if j in ids] or play[:1]


def _simulate_from_root_v8(
    hands_0: List[List[int]],
    k_pts: int,
    root_play: List[int],
    base_trick_i,
    base_lead_i,
    base_voids_m,
    base_def_score: int,
    seat: int,
    dealer_team: int,
    i_am_defender: bool,
    threshold: int,
    step: int,
    base_rem_cnt: List[int],
    base_top_ord: List[int],
    suit_desc: List[List[int]],
    a_es, a_ord, a_pts, a_is_j, a_is_a,
    ts, tr, aliases,
    es_str_table,
    rule=None,
    value=None,
) -> float:
    value = value or v5._eval_v5_terminal
    if sj_kernel.KERNEL is not None:
        play = root_play if base_lead_i else _unbeaten_part(root_play, hands_0, seat, a_es, ts, tr, aliases, es_str_table)
        def_score = sj_kernel.playout(sj_kernel.trump(ts, tr), hands_0, base_trick_i, play, base_voids_m, base_rem_cnt,
                                      base_top_ord, base_def_score, seat, dealer_team, k_pts, *(rule or (_PARAMS_C,)))
        return value(def_score, threshold, step, i_am_defender)
    hands = [list(hands_0[0]), list(hands_0[1]), list(hands_0[2]), list(hands_0[3])]
    trick = [(s, list(cs)) for s, cs in base_trick_i]
    lead = list(base_lead_i)
    voids_m = list(base_voids_m)
    rem_cnt = list(base_rem_cnt)
    top_ord = list(base_top_ord)
    def_score = base_def_score
    cur = seat
    last_winner = seat
    last_lead_cards: List[int] = []

    def _consume(ai_list: List[int], s_play: int):
        h_s = hands[s_play]
        for ai in ai_list:
            h_s.remove(ai)
            rc = rem_cnt[ai] - 1
            rem_cnt[ai] = rc
            if rc == 0:
                es_i = a_es[ai]
                if a_ord[ai] >= top_ord[es_i]:
                    new_o = -1
                    for cand_ai in suit_desc[es_i]:
                        if rem_cnt[cand_ai] > 0:
                            new_o = a_ord[cand_ai]
                            break
                    top_ord[es_i] = new_o

    play = root_play
    if not lead:
        play = _unbeaten_part(play, hands, seat, a_es, ts, tr, aliases, es_str_table)
        lead = list(play)
    else:
        ls_i = a_es[lead[0]]
        bit = 1 << ls_i
        for ai in play:
            if a_es[ai] != ls_i:
                voids_m[cur] |= bit
                break
    _consume(play, cur)
    trick.append((cur, play))
    if len(trick) == 4:
        ww = v4._resolve_trick_i(trick, ts, tr, a_es, a_ord, aliases)
        last_winner = ww
        last_lead_cards = trick[0][1]
        if (ww & 1) != dealer_team:
            for _, cs_t in trick:
                for ai in cs_t:
                    def_score += a_pts[ai]
        trick = []
        lead = []
        cur = ww
    else:
        cur = (cur + 1) & 3

    while hands[cur]:
        p = _rollout_pick_v8(
            hands[cur], lead, trick, cur, dealer_team, voids_m, top_ord,
            a_es, a_ord, a_pts, a_is_j, a_is_a, ts, tr, aliases, k_pts,
        )
        if not lead:
            lead = p
        else:
            ls_i = a_es[lead[0]]
            bit = 1 << ls_i
            for ai in p:
                if a_es[ai] != ls_i:
                    voids_m[cur] |= bit
                    break
        _consume(p, cur)
        trick.append((cur, p))
        if len(trick) == 4:
            ww = v4._resolve_trick_i(trick, ts, tr, a_es, a_ord, aliases)
            last_winner = ww
            last_lead_cards = trick[0][1]
            if (ww & 1) != dealer_team:
                for _, cs_t in trick:
                    for ai in cs_t:
                        def_score += a_pts[ai]
            trick = []
            lead = []
            cur = ww
        else:
            cur = (cur + 1) & 3

    if (last_winner & 1) != dealer_team and last_lead_cards and k_pts > 0:
        sc_lead = [SCard(j, aliases[ai]) for j, ai in enumerate(last_lead_cards)]
        def_score += k_pts * kitty_multiplier(sc_lead, ts, tr)

    return value(def_score, threshold, step, i_am_defender)


SEARCH = threading.local()  # .deals: how many deals the last search in this thread played out


def _public_state(room: ShengjiRoom, t: sj_kernel.Trump):
    """What the fast policy looks at besides the hand: the trick, known voids, cards left, highest card left per suit."""
    trick = [(s, [t.index[c.alias] for c in cs]) for s, cs in room.current_trick]
    voids = [sum(1 << v4._ES_STR_TO_INT[e] for e in vs) for vs in v1._sj_hard_voids_str(room)]
    left = [0] * 54
    for cards in [s.hand for s in room.seats] + [room.kitty]:
        for c in cards:
            left[t.index[c.alias]] += 1
    top = [max((t.ord[a] for a in range(54) if left[a] and t.es[a] == e), default=-1) for e in range(5)]
    return trick, voids, left, top


def fast_play(room: ShengjiRoom, seat: int) -> List[int]:
    """The fast policy's own play, without search. It knows the points in the kitty, so it is no opponent for matches."""
    t = sj_kernel.trump(room.trump_suit, room.trump_rank)
    trick, voids, _, top = _public_state(room, t)
    hand, ids = [], {}
    for c in room.seats[seat].hand:
        hand.append(t.index[c.alias])
        ids.setdefault(hand[-1], []).append(c.card_id)
    team, kitty = team_of(room.dealer), sum(c.points for c in room.kitty)
    if sj_kernel.KERNEL is not None:
        play = sj_kernel.choose(t, hand, trick, voids, top, seat, team, kitty, _PARAMS_C)
    else:
        play = _rollout_pick_v8(hand, trick[0][1] if trick else [], trick, seat, team, voids, top, t.es, t.ord, t.pts, None, None,
                                t.ts, t.tr, t.aliases, kitty)
    return [ids[a].pop() for a in play]


def finish_actual_deal(room: ShengjiRoom, seat: int, plays) -> List[int]:
    """For training labels: the defenders' points after each play when the fast policy finishes the deal as it really is."""
    t = sj_kernel.trump(room.trump_suit, room.trump_rank)
    trick, voids, left, top = _public_state(room, t)
    hands, kitty = [[t.index[c.alias] for c in s.hand] for s in room.seats], sum(c.points for c in room.kitty)
    out = []
    for cards in plays:
        play = [t.index[c.alias] for c in cards]
        if not trick:
            play = _unbeaten_part(play, hands, seat, t.es, t.ts, t.tr, t.aliases, v4._INT_TO_ES_STR)
        out.append(sj_kernel.playout(t, hands, trick, play, voids, left, top, room.defender_score, seat, team_of(room.dealer),
                                     kitty, _PARAMS_C))
    return out


def ai_sj_play(
    room: ShengjiRoom,
    seat: int,
    time_budget_s: float = 2.2,
    max_iters: Optional[int] = None,
    race_z: float = 2.0,
    min_race_w: int = 6,
    sig_weight: float = 0.5,
    scores: Optional[list] = None,
    belief: Optional[Callable[[dict], None]] = None,
    plays: Optional[List[List[SCard]]] = None,
    rule: Optional[tuple] = None,
    prior: Optional[Callable[[List[List[SCard]]], List[float]]] = None,
    prior_deals: Optional[float] = None,
    bonus: Optional[Callable[[List[SCard]], float]] = None,
    on_deal: Optional[Callable[[List[int]], None]] = None,
    least: float = 4,
    latest: float = 0.0,
    value: Optional[Callable[[int, int, int, bool], float]] = None,
) -> List[int]:
    """Paired CRN + Statistical Paired-SE Racing + Fast Suit-Master Scan.

    `scores`, if given, receives (cards, average score) of every play searched; it stays empty when no search was needed.
    `belief`, if given, may change the weights in the belief context (shengji_bot/belief.py) from which hidden hands are sampled.
    `plays`: what to compare; by default this version's own list, which is narrow (see sj_plays.py).
    `rule`: (weights, compiled rule) that plays the sampled deals to the end, in place of this version's.
    `prior(plays)`: what is thought of each play before the search, in levels, for example by a network. With `prior_deals` it counts
    like that many sampled deals, so it matters less and less; without, it is added to every result. Not used in the last three tricks.
    `bonus(play)`, in levels, is added to every result of a play, so that it decides between plays that are about as good.
    `on_deal(kitty)` is told the buried cards of every sampled deal (their numbers in the tables of the trump) before it is played.
    `least` deals are played even if the time is over, on a busy computer, but none after the moment `latest` (as time.perf_counter() counts).
    `value(defenders' points, threshold, step, attacking)`: what the end of a sampled deal is worth, in place of shengji_ai_v5._eval_v5_terminal.
    """
    start, SEARCH.deals = time.perf_counter(), 0
    deadline = start + max(0.05, float(time_budget_s))
    hand = room.seats[seat].hand
    if not hand:
        return []
    ts, tr = room.trump_suit, room.trump_rank
    is_lead = not room.lead_cards
    roots = plays or (_sj_lead_candidates(room, seat) if is_lead else _sj_follow_candidates_v2(room, seat))
    if not roots:
        return [hand[0].card_id]

    roots.sort(key=lambda cs: (v1._sj_signal_bonus(room, seat, cs), len(cs)), reverse=True)
    fallback = [c.card_id for c in roots[0]]
    exact = len(hand) <= 3
    if (len(roots) == 1 and not exact) or len(hand) == 1:
        return fallback

    meta = v1._card_meta_table(ts, tr)
    try:
        ctx = v2_belief._build_belief_context(room, seat, meta)
    except ValueError:
        return fallback
    if ctx.get("partial") or room.dealer is None:
        return fallback
    if belief is not None:
        belief(ctx)

    if exact:
        trick_base = [(s, [v1._to_fcard(c, meta) for c in cs]) for s, cs in room.current_trick]
        moves = [[v1._to_fcard(c, meta) for c in cs] for cs in roots]
        known = {tuple(sorted(c[4] for c in cs)) for cs in moves}
        for cs in v2_moves.endgame_moves(ctx["my_hand_fc"], trick_base[0][1] if trick_base else [], ts, tr):
            k = tuple(sorted(c[4] for c in cs))
            if k not in known:
                known.add(k)
                moves.append(cs)
        if len(moves) == 1:
            return [c[0] for c in moves[0]]
        rng_e = random.Random((room.frame_id * 1013) ^ (room.turn_seq * 131) ^ (seat * 37) ^ (len(hand) * 7))
        totals = [0.0] * len(moves)
        completed = 0
        while (max_iters is None or completed < max_iters) and time.perf_counter() < deadline:
            try:
                hands_fc, kitty_fc = v2_belief._sample_world_bayesian(ctx, rng_e)
            except ValueError:
                break
            deal = v2_search.Deal(room, seat, hands_fc, kitty_fc, trick_base)
            try:
                vals = v2_search.endgame_values(deal, moves, deadline)
                totals = [a + b for a, b in zip(totals, vals)]
            except v2_search._BudgetReached:
                break
            completed += 1
        if not completed:
            return fallback
        if scores is not None:
            card = {c.card_id: c for c in hand}
            scores.extend(([card[c[0]] for c in m], t / completed) for m, t in zip(moves, totals))
        best_i = max(range(len(moves)), key=totals.__getitem__)
        return [c[0] for c in moves[best_i]]

    aliases, a_to_i, a_es, a_ord, a_pts, a_is_j, a_is_l, a_is_a = v4._build_alias_tables(ts, tr)
    suit_desc, _ = _build_suit_desc_tables(a_es, a_ord)
    plan_i, checks_i = v4._prepare_plan_i(ctx, a_to_i, a_es)
    base_trick_i = [(s, sorted(a_to_i[c.alias] for c in cs)) for s, cs in room.current_trick]
    base_lead_i = sorted(a_to_i[c.alias] for c in room.lead_cards)
    base_voids_m = [0, 0, 0, 0]
    for s_i in range(4):
        m = 0
        for e_i in ctx["hard_voids"][s_i]:
            m |= 1 << e_i
        base_voids_m[s_i] = m

    unseen = v1._sj_unseen_pool(room, seat)
    base_rem_cnt = [0] * 54
    for al, cnt in unseen.items():
        base_rem_cnt[a_to_i[al]] += cnt
    for c in hand:
        base_rem_cnt[a_to_i[c.alias]] += 1
    base_top_ord = [-1] * 5
    for es_i in range(5):
        for ai in suit_desc[es_i]:
            if base_rem_cnt[ai] > 0:
                base_top_ord[es_i] = a_ord[ai]
                break

    root_move_lists = [sorted(a_to_i[c.alias] for c in cs) for cs in roots]
    root_sigs = [v1._sj_signal_bonus(room, seat, cs) / 100.0 * sig_weight for cs in roots]
    trick = room.current_trick
    if trick and trick[0][0] == (seat + 2) % 4 and (resolve_shengji_trick(trick, ts, tr) - seat) % 2:
        for i, cs in enumerate(roots):
            if resolve_shengji_trick(trick + [(seat, cs)], ts, tr) == seat:
                root_sigs[i] += TAKE_OVER
    if bonus is not None:
        root_sigs = [x + bonus(cs) for x, cs in zip(root_sigs, roots)]
    opinion = prior(roots) if prior is not None else [0.0] * len(roots)
    if prior_deals is None:
        root_sigs, opinion = [a + b for a, b in zip(root_sigs, opinion)], [0.0] * len(roots)
    else:
        opinion = [prior_deals * x for x in opinion]
    n_roots = len(root_move_lists)
    dealer_team = team_of(room.dealer)
    i_am_defender = (seat & 1) != dealer_team
    base_def_score = room.defender_score
    threshold = room.config.score_threshold
    step = room.config.score_step
    es_str_table = v4._INT_TO_ES_STR
    rng = random.Random((room.frame_id * 1013) ^ (room.turn_seq * 131) ^ (seat * 37) ^ (len(hand) * 7))

    active = list(range(n_roots))
    sum_scores = list(opinion)  # and later the sum of the results
    # Store per-world scores only for surviving active moves -> exact paired SE against leader!
    hist: List[List[float]] = [[] for _ in range(n_roots)]
    worlds_cap = max_iters // max(1, min(4, n_roots)) if max_iters is not None else 10**9
    w_count = 0
    sqrt = math.sqrt

    while w_count < worlds_cap:
        end = deadline if w_count >= least else max(deadline, latest)
        if w_count >= 4 and time.perf_counter() >= end:
            break
        if len(active) == 1 and w_count >= min_race_w:
            break
        try:
            hands_0, kitty_0 = v4._sample_world_fast_i(ctx, plan_i, checks_i, aliases, rng, ts, tr, a_es)
        except ValueError:
            break
        k_pts = 0
        for ai in kitty_0:
            k_pts += a_pts[ai]

        if on_deal is not None:
            on_deal(kitty_0)
        aborted = False
        world_vals: List[Tuple[int, float]] = []
        for idx in active:
            if w_count >= 4 and time.perf_counter() >= end:
                aborted = True
                break
            sc = _simulate_from_root_v8(
                hands_0, k_pts, root_move_lists[idx],
                base_trick_i, base_lead_i, base_voids_m, base_def_score,
                seat, dealer_team, i_am_defender, threshold, step,
                base_rem_cnt, base_top_ord, suit_desc,
                a_es, a_ord, a_pts, a_is_j, a_is_a, ts, tr, aliases, es_str_table, rule, value,
            )
            world_vals.append((idx, sc))
        if aborted:
            break
        for idx, sc in world_vals:
            val = sc + root_sigs[idx]
            sum_scores[idx] += val
            hist[idx].append(val)
        w_count += 1

        # Statistical Paired-SE Racing: eliminate any candidate dominated by leader across same worlds!
        if len(active) > 1 and w_count >= min_race_w:
            leader = max(active, key=lambda i: sum_scores[i])
            hl = hist[leader]
            ml = sum_scores[leader] / w_count
            new_active = [leader]
            for idx in active:
                if idx == leader:
                    continue
                hi = hist[idx]
                diff_m = ml - (sum_scores[idx] / w_count)
                if diff_m <= 0.0:
                    new_active.append(idx)
                    continue
                # Paired variance of (hl[w] - hi[w])
                mean = diff_m - (opinion[leader] - opinion[idx]) / w_count
                ss = 0.0
                for w in range(w_count):
                    d = (hl[w] - hi[w]) - mean
                    ss += d * d
                se = sqrt(ss / (w_count * (w_count - 1))) if w_count > 1 else 1e9
                # Require stronger evidence early to avoid cutting a sneaky winner
                z_eff = race_z * (1.25 if w_count < 12 else 1.0)
                if se > 1e-6 and diff_m > z_eff * se:
                    continue
                if se <= 1e-6 and diff_m > 0.25:
                    continue
                new_active.append(idx)
            active = new_active

    SEARCH.deals = w_count
    if w_count == 0:
        return fallback
    best_i = max(active, key=lambda i: sum_scores[i])
    if scores is not None:
        # A dropped play was tried on fewer deals than the best one, perhaps luckier ones. Its plain average could then beat the best
        # play's, so every play is measured by its difference to the best play on the deals that both were tried on.
        top, best = sum_scores[best_i] / w_count, hist[best_i]
        scores.extend((cs, top - sum(b - x for b, x in zip(best, h)) / len(h)) for cs, h in zip(roots, hist) if h)
    return [c.card_id for c in roots[best_i]]
