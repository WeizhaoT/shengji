"""Ultra-fast exact-rule DoubleHearts simulator & 1000-seed x 6-seating AI evolution harness.

Every card inside the rollout is a compact int `code = (suit*13 + (rank-2))*3 + exp` (0..155),
eliminating ~75M Card property calls/frame while preserving 100% exact DoubleHearts rules.
"""
from __future__ import annotations

import math
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

WEB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WEB_DIR not in sys.path:
    sys.path.insert(0, WEB_DIR)

# Suit: C=0, D=1, S=2, H=3; rank: 2..14; exp: 0..2
# code = ((s * 13 + (r - 2)) * 3) + exp  in 0..155
_SUIT = [0] * 156
_RANK = [0] * 156
_ALIAS_IDX = [0] * 156  # 0..51
_BASE_VAL = [0] * 156
_KIND = [0] * 156  # 0=plain, 1=TC, 2=JD, 4=QS, 8=negH, 16=lowH
_SCORED = [False] * 156
_R1_BAN = [False] * 156
_EXP = [0] * 156

for _s in range(4):
    for _r in range(2, 15):
        _ai = _s * 13 + (_r - 2)
        for _e in range(3):
            _c = _ai * 3 + _e
            _SUIT[_c] = _s
            _RANK[_c] = _r
            _ALIAS_IDX[_c] = _ai
            _EXP[_c] = _e
            if _s == 0 and _r == 10:  # TC
                _KIND[_c] = 1
                _BASE_VAL[_c] = 50 << _e
                _SCORED[_c] = True
            elif _s == 1 and _r == 11:  # JD
                _KIND[_c] = 2
                _BASE_VAL[_c] = 100 << _e
                _SCORED[_c] = True
            elif _s == 2 and _r == 12:  # QS
                _KIND[_c] = 4
                _BASE_VAL[_c] = -100 << _e
                _SCORED[_c] = True
                _R1_BAN[_c] = True
            elif _s == 3 and _r > 4:  # negH
                _KIND[_c] = 8
                _v = -10
                if _r >= 11:
                    _v += -10 * (_r - 10)
                _BASE_VAL[_c] = _v << _e
                _SCORED[_c] = True
                _R1_BAN[_c] = True
            elif _s == 3:  # 2H..4H
                _KIND[_c] = 16
                _SCORED[_c] = True

_OPENER_AI = 0  # 2C
_TC_AI = 8      # TC
_JD_AI = 22     # JD
_QS_AI = 36     # QS
_AH_AI = 51     # AH
_AD_AI = 25     # AD
_KD_AI = 24     # KD
_QD_AI = 23     # QD
_EXPOSABLE_AIS = (_TC_AI, _JD_AI, _QS_AI, _AH_AI)
_MULT_EXP = 0.4
_MULT_GET = 0.4

SEATINGS = (
    (0, 1), (0, 2), (0, 3),
    (1, 2), (1, 3), (2, 3),
)


@dataclass(frozen=True)
class DHParams:
    name: str = "v1"
    # Search / risk parameters
    cvar_weight: float = 0.15
    opp_weight: float = 0.50
    max_horizon: int = 12
    # Lead / follow bonus adjustments
    lead_pig_pen: float = 45.0        # * (1 << exp)
    lead_tc_pen: float = 45.0         # * (1 + exp)
    lead_as_ks_pen: float = 70.0      # * avg_qs_unseen
    lead_neg_h_pen: float = 0.0       # penalty for leading negative heart when not moon
    lead_low_h_pen: float = 0.0       # penalty for leading 2H-4H when not moon
    lead_jd_single_pen: float = 0.0   # penalty for leading single JD without D ctrl
    lead_jd_pair_mult: float = 0.75   # * p_opp_higher_d_pair * 2 * abs(JD)
    lead_void_suit_pen: float = 0.0   # penalty for leading suit all 3 opps are void in (when sc > -100)
    lead_hunt_jd_bonus: float = 0.0   # bonus for leading AD/KD when JD unseen & we don't have JD
    lead_short_suit_bonus: float = 0.0  # bonus for leading from shorter non-dangerous suit to create void
    lead_low_rank_bonus: float = 0.0  # slight bonus for leading lower rank in safe suit
    follow_as_ks_pen: float = 75.0    # * avg_qs_behind * (1 + 0.25*behind)
    follow_duck_mult: float = 2.5     # user-specified max-under-table & void max single discard
    follow_avoid_h_pen: float = 0.0   # penalty for needlessly winning hearts when a duck exists
    follow_keep_jd_pair_bonus: float = 0.0  # unused placeholder
    # Rollout policy
    rollout_avoid_h_cost: float = 42.0
    rollout_win_pos_bonus: float = 35.0
    rollout_qs_shed_mult: float = 1.6
    rollout_tc_dump_mult: float = 1.15
    rollout_jd_keep_mult: float = 1.5
    rollout_lead_all_void_pen: float = 40.0
    # Expose policy thresholds (2-deck)
    exp_jd_single_ad_min_d: int = 6
    exp_jd_single_kd_min_d: int = 8
    exp_jd_single_len_no_ad: int = 10
    exp_jd_single_require_ad: bool = False
    exp_jd_pair_require_immune: bool = True
    exp_jd_pair_min_d: int = 6
    exp_tc_allow_long: bool = True
    exp_tc_long_min_c: int = 8
    exp_tc_long_max_h: int = 6
    exp_tc_long_max_hi_h: int = 2
    exp_tc_no_expose: bool = False
    exp_qs_long_min_s: int = 8
    exp_qs_cushion_min_s: int = 6
    exp_qs_short_max_s: int = 2
    exp_ah_min_h: int = 10
    exp_ah_pair_min_h: int = 8
    exp_ah_disable_short: bool = False
    # Trade policy
    trade_void_bonus: float = 12.0
    trade_as_ks_bonus: float = 36.0
    trade_pass_tc_danger: float = 28.0
    trade_keep_tc_with_jd_ad: float = 40.0
    trade_keep_low_s_if_qs: float = 22.0
    trade_pass_qs_if_short: float = 48.0
    trade_pass_neg_h_mult: float = 1.0
    trade_keep_jd_bonus: float = 75.0
    trade_keep_ad_bonus: float = 0.0
    trade_keep_kd_bonus: float = 0.0
    # Exposure-aware scoring / moon defense
    moon_opp_thresh: int = 7
    moon_block_bonus: float = 45.0
    # Exact rollout lead cost for hearts
    rollout_lead_hi_h: float = 75.0
    rollout_lead_neg_h: float = 45.0


def _jround(x: float) -> int:
    return int(math.floor(x + 0.5))


def _fast_asset_score(non_tc: int, tc_cnt: int, tc_exp: int, hearts: int, bsum: int, exp_tc_sum: int) -> int:
    if non_tc == 0:
        return exp_tc_sum
    if hearts == 26:
        # Heart sum flipped! Approximate via separate heart sum tracking in caller if exact needed.
        pass
    if tc_cnt == 0:
        return bsum
    mult = 1.0 + tc_exp * _MULT_EXP + tc_cnt * _MULT_GET
    return _jround(bsum * mult)


def _exact_score(non_tc: int, tc_cnt: int, tc_exp: int, hearts: int, h_sum: int, other_sum: int, exp_tc_sum: int, pig_sum: int = 0) -> int:
    if non_tc == 0:
        return exp_tc_sum
    hs = h_sum
    os_ = other_sum
    if hearts == 26:
        hs = -hs
        if non_tc + tc_cnt == 32:
            os_ = os_ - 2 * pig_sum  # pig flips too!
    bsum = hs + os_
    if tc_cnt == 0:
        return bsum
    mult = 1.0 + tc_exp * _MULT_EXP + tc_cnt * _MULT_GET
    return _jround(bsum * mult)


def _fast_winner(trick_codes: List[List[int]], trick_seats: List[int], leader: int) -> int:
    """Fast exact 4-player (or partial trick) winner matching game_engine.round_result."""
    lead = trick_codes[0]
    lead_len = len(lead)
    n = len(trick_codes)
    if lead_len > 2:
        return leader
    ls = _SUIT[lead[0]]
    if lead_len == 1:
        br = _RANK[lead[0]]
        wo = 0
        for i in range(1, n):
            c = trick_codes[i][0]
            if _SUIT[c] == ls:
                r = _RANK[c]
                if r > br:
                    br = r
                    wo = i
        return (leader + wo) & 3
    # lead_len == 2
    p0, p1 = lead[0], lead[1]
    is_p = (p0 == p1) or (_ALIAS_IDX[p0] == _ALIAS_IDX[p1])
    if not is_p:
        return leader
    br = _RANK[p0]
    best_pair = True
    non_d = ls != 1
    wo = 0
    for i in range(1, n):
        pl = trick_codes[i]
        a, b = pl[0], pl[1]
        if _SUIT[a] != ls or _SUIT[b] != ls:
            continue
        ra, rb = _RANK[a], _RANK[b]
        mr = ra if ra >= rb else rb
        cp = (ra == rb)
        if (mr > br and best_pair == cp) or (non_d and best_pair and not cp):
            br = mr
            wo = i
            best_pair = cp
    return (leader + wo) & 3


def _fast_winner_single(c0: int, c1: int, c2: int, c3: int, leader: int) -> int:
    ls = _SUIT[c0]
    br = _RANK[c0]
    wo = 0
    if _SUIT[c1] == ls and _RANK[c1] > br:
        br = _RANK[c1]; wo = 1
    if _SUIT[c2] == ls and _RANK[c2] > br:
        br = _RANK[c2]; wo = 2
    if _SUIT[c3] == ls and _RANK[c3] > br:
        wo = 3
    return (leader + wo) & 3


def _trade_pick(hand: List[int], p: DHParams) -> List[int]:
    sc = [0, 0, 0, 0]
    hearts = 0
    hi_h = 0
    has_qs = False
    has_jd = False
    ad_cnt = 0
    kd_cnt = 0
    s_below_q = 0
    s_above_q = 0
    for c in hand:
        su = _SUIT[c]
        r = _RANK[c]
        sc[su] += 1
        if su == 3:
            hearts += 1
            if r >= 11:
                hi_h += 1
        elif su == 2:
            if r == 12:
                has_qs = True
            elif r < 12:
                s_below_q += 1
            else:
                s_above_q += 1
        elif su == 1:
            if r == 11:
                has_jd = True
            elif r == 14:
                ad_cnt += 1
            elif r == 13:
                kd_cnt += 1

    trying_moon = hearts >= 10 and hi_h >= 4

    def key_fn(idx: int) -> Tuple[float, int]:
        c = hand[idx]
        su = _SUIT[c]
        r = _RANK[c]
        k = _KIND[c]
        if trying_moon:
            if su == 3:
                return (-80.0 - r, idx)
            if k == 4:
                return (-30.0, idx)
            if k == 2:
                return (10.0, idx)
            return (30.0 - r, idx)
        # base threat
        if k == 4:
            score = 100.0 + (p.trade_pass_qs_if_short if s_below_q < 4 else -10.0)
        elif k == 2:
            score = -70.0 - p.trade_keep_jd_bonus
        elif k == 1:
            score = -15.0
            if has_jd and ad_cnt >= 1 and not has_qs and hearts <= 4:
                score -= p.trade_keep_tc_with_jd_ad
            elif has_qs or hi_h >= 2 or hearts >= 6:
                score += p.trade_pass_tc_danger
        elif k == 8:
            score = (22.0 + r * 3.0) * p.trade_pass_neg_h_mult
        elif su == 2 and r >= 13:
            score = 35.0 + (r - 12) * 12.0
            if not has_qs:
                score += p.trade_as_ks_bonus if s_below_q < 3 else p.trade_as_ks_bonus * 0.5
        elif su == 1 and r == 14:
            score = -10.0 - p.trade_keep_ad_bonus
        elif su == 1 and r == 13:
            score = -10.0 - p.trade_keep_kd_bonus
        elif su == 1 and r == 12:
            score = -10.0
        else:
            score = r * 0.8
        if su == 2 and r < 12 and s_above_q > 0 and has_qs:
            score -= p.trade_keep_low_s_if_qs
        if c // 3 == _OPENER_AI:
            score += 5.0
        if sc[su] <= 3 and k != 2:
            score += (4 - sc[su]) * p.trade_void_bonus
        return (score, r)

    order = sorted(range(len(hand)), key=key_fn, reverse=True)
    return order[:3]


def _expose_pick(hand: List[int], p: DHParams) -> List[int]:
    d_cnt = s_cnt = c_cnt = h_cnt = 0
    ad = kd = qd = jd = ah = qs = 0
    hi_d = hi_h = neg_h = low_h = hi_s = s_below_q = s_tiny = 0
    for c in hand:
        su = _SUIT[c]
        r = _RANK[c]
        if su == 0:
            c_cnt += 1
        elif su == 1:
            d_cnt += 1
            if r == 14: ad += 1
            elif r == 13: kd += 1
            elif r == 12: qd += 1
            elif r == 11: jd += 1
            if r >= 12: hi_d += 1
        elif su == 2:
            s_cnt += 1
            if r == 12: qs += 1
            elif r >= 13: hi_s += 1
            if r < 12: s_below_q += 1
            if r <= 8: s_tiny += 1
        else:
            h_cnt += 1
            if r == 14: ah += 1
            if r >= 11: hi_h += 1
            if r > 4: neg_h += 1
            else: low_h += 1

    short_ns = min(c_cnt, d_cnt, h_cnt)
    short_nh = min(c_cnt, d_cnt, s_cnt)
    clean_s = (qs == 0) and (hi_s == 0)
    moon_like = (
        (h_cnt >= p.exp_ah_min_h + 1 and hi_h >= 4)
        or (h_cnt >= p.exp_ah_min_h and hi_h >= 4 and (short_nh <= 3 or ah >= 2))
        or (h_cnt >= p.exp_ah_min_h and hi_h >= 3 and short_nh <= 3 and clean_s)
    )
    moon_tc = clean_s and h_cnt >= 12 and hi_h >= 5

    out = []
    for idx, c in enumerate(hand):
        ai = c // 3
        if ai == _JD_AI:
            if jd >= 2:
                if p.exp_jd_pair_require_immune:
                    imm = (ad >= 2) or (ad >= 1 and kd >= 2) or (ad >= 1 and kd >= 1 and qd >= 1)
                    ok = imm and (ad >= 2 or d_cnt >= p.exp_jd_pair_min_d)
                else:
                    ok = (ad >= 2) or (ad >= 1 and d_cnt >= 6) or (kd >= 1 and hi_d >= 2 and d_cnt >= 8)
            else:
                if p.exp_jd_single_require_ad:
                    ok = (ad >= 2) or (ad >= 1 and d_cnt >= p.exp_jd_single_ad_min_d)
                else:
                    ok = (
                        (ad >= 2)
                        or (ad >= 1 and d_cnt >= p.exp_jd_single_ad_min_d)
                        or (kd >= 1 and hi_d >= 2 and d_cnt >= p.exp_jd_single_kd_min_d)
                        or (d_cnt >= p.exp_jd_single_len_no_ad and (ad + kd) >= 1)
                    )
            if ok:
                out.append(idx)
        elif ai == _TC_AI and not p.exp_tc_no_expose:
            strong_jd = (jd > 0 and ad >= 1 and clean_s and hi_h <= 1 and h_cnt <= 5 and d_cnt >= 5)
            long_c = (
                p.exp_tc_allow_long and clean_s and c_cnt >= p.exp_tc_long_min_c
                and h_cnt <= p.exp_tc_long_max_h and hi_h <= p.exp_tc_long_max_hi_h
                and (short_ns <= 3 or ad >= 1 or c_cnt >= 10)
            )
            mid_c = (clean_s and hi_h == 0 and neg_h <= 4 and c_cnt >= 7 and (short_ns <= 3 or ad >= 1))
            void_c = (clean_s and short_ns <= 1 and c_cnt >= 6 and hi_h <= 1 and h_cnt <= 5)
            if moon_tc or strong_jd or long_c or mid_c or void_c:
                out.append(idx)
        elif ai == _AH_AI:
            ah_pair = (ah >= 2 and h_cnt >= p.exp_ah_pair_min_h and hi_h >= 3 and (short_nh <= 2 or (ad >= 1 and d_cnt >= 6)))
            short_ah = (not p.exp_ah_disable_short) and (h_cnt <= 1 or (h_cnt <= 2 and low_h >= 1 and short_nh <= 1))
            if moon_like or ah_pair or short_ah:
                out.append(idx)
        elif ai == _QS_AI:
            esc_short = (hi_s == 0 and s_cnt <= p.exp_qs_short_max_s and short_ns <= (0 if qs >= 2 else 1))
            esc_long = (
                s_cnt >= p.exp_qs_long_min_s and s_below_q >= 5 and s_tiny >= 3
                and (hi_s == 0 or (s_cnt >= p.exp_qs_long_min_s + 1 and s_tiny >= 4))
            )
            esc_cush = (hi_s == 0 and short_ns <= 2 and s_cnt >= p.exp_qs_cushion_min_s and s_tiny >= 3 and qs == 1)
            if esc_short or esc_long or esc_cush:
                out.append(idx)
    return out


def _tc_marg(w_sc: float, w_ntc: int, w_tcc: int, w_tce: int, tc_exp: int) -> float:
    if w_ntc <= 0:
        return -12.0 * (1 + tc_exp)
    om = 1.0 + w_tce * _MULT_EXP + w_tcc * _MULT_GET if w_tcc > 0 else 1.0
    nme = tc_exp if (w_tcc == 0 or tc_exp > w_tce) else w_tce
    nm = 1.0 + nme * _MULT_EXP + (w_tcc + 1) * _MULT_GET
    return (w_sc / om if om > 1e-6 else w_sc) * (nm - om)


def _discard_sc(c: int, ws: int, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_t: int, has_qs: bool, p: DHParams) -> float:
    k = _KIND[c]
    if k == 4:
        return (-_BASE_VAL[c]) * p.rollout_qs_shed_mult + 20.0
    if k == 2:
        return -_BASE_VAL[c] * p.rollout_jd_keep_mult - 30.0
    if k == 1:
        return -_tc_marg(a_sc[ws], a_ntc[ws], a_tcc[ws], a_tce[ws], _EXP[c]) * p.rollout_tc_dump_mult
    if k == 8:
        hv = -_BASE_VAL[c]
        if ws == moon_t and a_h[ws] >= 10:
            return -hv * 0.65 - 15.0
        return hv * 1.35 + _RANK[c] * 0.3
    if k == 16:
        if ws == moon_t and a_h[ws] >= 10:
            return -18.0
        return 1.5
    su = _SUIT[c]
    r = _RANK[c]
    if su == 2 and r >= 13 and not has_qs:
        return 24.0 + (r - 12) * 6.0
    if su == 2 and r < 12 and has_qs:
        return -6.0 + r * 0.2
    return r * 1.5


def _trick_marg_ev(cards: List[int], w_sc: float, w_ntc: int, w_tcc: int, w_tce: int, w_h: int, moon_t: int, ws: int) -> float:
    m = 1.0 + w_tce * _MULT_EXP + w_tcc * _MULT_GET if w_tcc > 0 else 1.0
    val = 0.0
    tcc = w_tcc; tce = w_tce; ntc = w_ntc
    for c in cards:
        k = _KIND[c]
        if k == 1:
            ce = _EXP[c]
            val += _tc_marg(w_sc, ntc, tcc, tce, ce)
            if tcc == 0 or ce > tce:
                tce = ce
            tcc += 1
        elif k == 2 or k == 4:
            val += _BASE_VAL[c] * m
            ntc += 1
        elif k == 8:
            hv = _BASE_VAL[c] * m
            val += (-hv * 0.35) if (ws == moon_t and w_h >= 10) else hv
            ntc += 1
    return val


def _rollout_pick_fast(
    hand: List[int],
    lead: List[int],
    trick_codes: List[List[int]],
    trick_seats: List[int],
    seat: int,
    leader: int,
    first_r: bool,
    qs_unseen_other: bool,
    a_sc: List[float],
    a_ntc: List[int],
    a_tcc: List[int],
    a_tce: List[int],
    a_h: List[int],
    voids: List[int],  # bitmask per seat: bit s = void in suit s
    moon_t: int,
    p: DHParams,
) -> List[int]:
    has_qs = False
    h_cnt = 0
    has_d_ctrl = False
    for c in hand:
        k = _KIND[c]
        if k == 4:
            has_qs = True
        elif _SUIT[c] == 3:
            h_cnt += 1
        elif _SUIT[c] == 1 and _RANK[c] >= 13:
            has_d_ctrl = True

    if not lead:
        my_sc = a_sc[seat]
        trying_moon = h_cnt >= 11 and a_h[seat] >= 6
        o1 = (seat + 1) & 3
        o2 = (seat + 2) & 3
        o3 = (seat + 3) & 3
        all_v_mask = voids[o1] & voids[o2] & voids[o3]
        best_c = hand[0]
        best_key = (1e18, 99)
        for c in hand:
            k = _KIND[c]
            su = _SUIT[c]
            r = _RANK[c]
            if k == 4:
                cost = 140.0
            elif k == 1:
                cost = 115.0 if my_sc <= 0 else 80.0
            elif qs_unseen_other and su == 2 and r >= 13:
                cost = 100.0
            elif k == 2 and not has_d_ctrl:
                cost = 90.0
            elif k == 8 and not trying_moon:
                cost = (p.rollout_lead_hi_h if r >= 11 else p.rollout_lead_neg_h) + r
            elif k == 16 and not trying_moon:
                cost = 25.0 + r
            elif my_sc > -100 and not trying_moon and (all_v_mask & (1 << su)):
                cost = p.rollout_lead_all_void_pen + r * 0.2
            else:
                cost = r * 0.5
            ck = (cost, r)
            if ck < best_key:
                best_key = ck
                best_c = c
        return [best_c]

    ls = _SUIT[lead[0]]
    same = [c for c in hand if _SUIT[c] == ls]
    if len(lead) == 1:
        if not same:
            if first_r:
                pool = [c for c in hand if not _R1_BAN[c]] or hand
            else:
                pool = hand
            if len(pool) == 1:
                return [pool[0]]
            cw = _fast_winner(trick_codes, trick_seats, leader)
            best_c = pool[0]
            best_s = -1e18
            for c in pool:
                sc = _discard_sc(c, cw, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_t, has_qs, p)
                if sc > best_s:
                    best_s = sc
                    best_c = c
            return [best_c]
        if len(same) == 1:
            return [same[0]]
        behind = 3 - len(trick_codes)
        qs_in = False
        tcards: List[int] = []
        for cs in trick_codes:
            for tc in cs:
                tcards.append(tc)
                if _KIND[tc] == 4:
                    qs_in = True
        has_safe_s = ls == 2 and any(_RANK[x] < 12 for x in same)
        cw = _fast_winner(trick_codes, trick_seats, leader)
        # current best rank in lead suit
        br = _RANK[trick_codes[0][0]]
        for i in range(1, len(trick_codes)):
            tc = trick_codes[i][0]
            if _SUIT[tc] == ls and _RANK[tc] > br:
                br = _RANK[tc]
        best_c = same[0]
        best_s = -1e18
        for c in same:
            r = _RANK[c]
            if r > br:
                tcards.append(c)
                marg = _trick_marg_ev(tcards, a_sc[seat], a_ntc[seat], a_tcc[seat], a_tce[seat], a_h[seat], moon_t, seat)
                tcards.pop()
                pen = 0.0
                if ls == 2 and r >= 13 and behind > 0 and qs_unseen_other and not qs_in and has_safe_s:
                    pen = -110.0 * (1.0 + 0.25 * behind)
                sc = (marg + p.rollout_win_pos_bonus if marg > 0 else marg - p.rollout_avoid_h_cost + r * 0.2) + pen
            else:
                sc = _discard_sc(c, cw, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_t, has_qs, p)
            if sc > best_s:
                best_s = sc
                best_c = c
        return [best_c]

    # Pair follow
    cw = _fast_winner(trick_codes, trick_seats, leader)
    if len(same) < 2:
        pool = [c for c in hand if _SUIT[c] != ls and (not first_r or not _R1_BAN[c])]
        pool.sort(key=lambda c: _discard_sc(c, cw, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_t, has_qs, p), reverse=True)
        chosen = list(same)
        for c in pool:
            if len(chosen) >= 2:
                break
            chosen.append(c)
        if len(chosen) < 2:
            for c in hand:
                if c not in chosen:
                    chosen.append(c)
                    if len(chosen) >= 2:
                        break
        return chosen

    by_ai: Dict[int, List[int]] = {}
    for c in same:
        by_ai.setdefault(c // 3, []).append(c)
    pairs = sorted([g[:2] for g in by_ai.values() if len(g) >= 2], key=lambda pr: _RANK[pr[0]])
    cands: List[List[int]] = []
    if pairs:
        cands.append(pairs[0])
        if len(pairs) > 1:
            cands.append(pairs[-1])
    else:
        ss = sorted(same, key=lambda c: _RANK[c])
        cands.append(ss[:2])
        if len(ss) > 2:
            cands.append(ss[-2:])

    tcards = [tc for cs in trick_codes for tc in cs]
    best_p = cands[0]
    best_s = -1e18
    for pl in cands:
        trick_codes.append(pl)
        trick_seats.append(seat)
        ws = _fast_winner(trick_codes, trick_seats, leader)
        trick_codes.pop()
        trick_seats.pop()
        if ws == seat:
            marg = _trick_marg_ev(tcards + pl, a_sc[seat], a_ntc[seat], a_tcc[seat], a_tce[seat], a_h[seat], moon_t, seat)
            sc = marg + 30.0 if marg > 0 else marg - 40.0
        else:
            sc = _discard_sc(pl[0], cw, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_t, has_qs, p) + _discard_sc(pl[1], cw, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_t, has_qs, p)
        if sc > best_s:
            best_s = sc
            best_p = pl
    return best_p


def _distinct_legal(hand: List[int], lead: List[int], first_r: bool, voids: List[int], seat: int) -> List[List[int]]:
    if lead and len(lead) > 2:
        return [list(hand)]
    if not lead:
        if first_r:
            return [[c] for c in hand if c // 3 == _OPENER_AI][:1]
        # Mono-suit sweep check
        if len(hand) >= 2:
            su0 = _SUIT[hand[0]]
            if all(_SUIT[c] == su0 for c in hand[1:]) and all(voids[o] & (1 << su0) for o in range(4) if o != seat):
                return [list(hand)]
        seen = set()
        plays: List[List[int]] = []
        by_ai: Dict[int, List[int]] = {}
        for c in hand:
            ai = c // 3
            if ai not in seen:
                seen.add(ai)
                plays.append([c])
            by_ai.setdefault(ai, []).append(c)
        for g in by_ai.values():
            if len(g) >= 2:
                plays.append([g[0], g[1]])
        return plays

    ls = _SUIT[lead[0]]
    same = [c for c in hand if _SUIT[c] == ls]
    if len(lead) == 1:
        pool = same if same else ([c for c in hand if not _R1_BAN[c]] if first_r else hand)
        if not pool:
            pool = hand
        seen = set()
        plays = []
        for c in pool:
            ai = c // 3
            if ai not in seen:
                seen.add(ai)
                plays.append([c])
        return plays

    # len(lead) == 2
    by_ai = {}
    for c in same:
        by_ai.setdefault(c // 3, []).append(c)
    pairs = [g[:2] for g in by_ai.values() if len(g) >= 2]
    if pairs:
        return pairs
    seen2 = set()
    plays = []
    if len(same) >= 2:
        reps = [g[0] for g in by_ai.values()]
        # Include any duplicate-free combo up to 16
        for i in range(len(same)):
            for j in range(i + 1, len(same)):
                a, b = (same[i], same[j]) if same[i] <= same[j] else (same[j], same[i])
                key = (a // 3, b // 3)
                if key not in seen2:
                    seen2.add(key)
                    plays.append([same[i], same[j]])
                    if len(plays) >= 16:
                        return plays
        return plays
    # Insufficient in suit
    rest = [c for c in hand if _SUIT[c] != ls and (not first_r or not _R1_BAN[c])]
    if len(same) == 1:
        s0 = same[0]
        if not rest:
            rest = [c for c in hand if c != s0]
        for c in rest:
            key = c // 3
            if key not in seen2:
                seen2.add(key)
                plays.append([s0, c])
                if len(plays) >= 16:
                    break
        return plays or [hand[:2]]
    if len(rest) < 2:
        rest = hand
    by_ai_r: Dict[int, List[int]] = {}
    for c in rest:
        by_ai_r.setdefault(c // 3, []).append(c)
    # pairs first
    for g in by_ai_r.values():
        if len(g) >= 2:
            key = (g[0] // 3, g[1] // 3)
            if key not in seen2:
                seen2.add(key)
                plays.append([g[0], g[1]])
    reps = [g[0] for g in by_ai_r.values()]
    for i in range(len(reps)):
        for j in range(i + 1, len(reps)):
            a, b = (reps[i], reps[j]) if reps[i] <= reps[j] else (reps[j], reps[i])
            key = (a // 3, b // 3)
            if key not in seen2:
                seen2.add(key)
                plays.append([reps[i], reps[j]])
                if len(plays) >= 18:
                    return plays
    return plays or [hand[:2]]


def _ai_play_fast(
    hands_real: List[List[int]],
    seat: int,
    leader: int,
    cur_trick_codes: List[List[int]],
    cur_trick_seats: List[int],
    lead: List[int],
    first_r: bool,
    voids_real: List[int],
    exposed_counts: List[int],  # [TC, JD, QS, AH]
    exposed_by_seat: List[List[int]],  # per seat unplayed exposed alias_idx list
    trade_sent: Tuple[int, List[int]],  # (dst_seat, remaining alias_idx list) or (-1, [])
    played_counts: List[int],  # length 52
    init_non_tc: List[int],
    init_tc_cnt: List[int],
    init_tc_exp: List[int],
    init_hearts: List[int],
    init_h_sum: List[int],
    init_o_sum: List[int],
    init_exp_tc_sum: List[int],
    rng_seed: int,
    p: DHParams,
    num_worlds: int = 16,
) -> List[int]:
    my_hand = hands_real[seat]
    plays = _distinct_legal(my_hand, lead, first_r, voids_real, seat)
    if len(plays) == 1:
        return plays[0]
    if not lead and first_r:
        return plays[0]

    # Sample constrained worlds (strictly fair — never reads hands_real[opp] contents, only lengths!)
    rng = random.Random(rng_seed)
    rem_pool = [2 - played_counts[ai] for ai in range(52)]
    for c in my_hand:
        rem_pool[c // 3] -= 1
    others = [i for i in range(4) if i != seat]
    target_sz = {i: len(hands_real[i]) for i in others}
    fixed: Dict[int, List[int]] = {i: [] for i in others}
    # Pin unplayed exposed + trade-sent (deduped via max)
    tdst, tlist = trade_sent
    for i in others:
        ec: Dict[int, int] = {}
        for ai in exposed_by_seat[i]:
            ec[ai] = ec.get(ai, 0) + 1
        tc: Dict[int, int] = {}
        if i == tdst:
            for ai in tlist:
                tc[ai] = tc.get(ai, 0) + 1
        for ai in set(ec) | set(tc):
            cnt = max(ec.get(ai, 0), tc.get(ai, 0))
            for _ in range(cnt):
                if rem_pool[ai] > 0 and len(fixed[i]) < target_sz[i]:
                    fixed[i].append(ai)
                    rem_pool[ai] -= 1

    # Convert alias_idx to packed code using exposed_counts
    ai_to_code = [0] * 52
    for ai in range(52):
        if ai == _TC_AI: ex = min(2, exposed_counts[0])
        elif ai == _JD_AI: ex = min(2, exposed_counts[1])
        elif ai == _QS_AI: ex = min(2, exposed_counts[2])
        elif ai >= 39: ex = min(2, exposed_counts[3])
        else: ex = 0
        ai_to_code[ai] = ai * 3 + ex

    pool_ais: List[int] = []
    for ai in range(52):
        if rem_pool[ai] > 0:
            pool_ais.extend([ai] * rem_pool[ai])

    worlds: List[List[List[int]]] = []
    for _ in range(num_worlds):
        rng.shuffle(pool_ais)
        ha: List[List[int]] = [[] for _ in range(4)]
        for i in others:
            ha[i] = [ai_to_code[ai] for ai in fixed[i]]
        for ai in pool_ais:
            su_bit = 1 << (ai // 13)
            cands = [i for i in others if len(ha[i]) < target_sz[i] and not (voids_real[i] & su_bit)]
            if not cands:
                cands = [i for i in others if len(ha[i]) < target_sz[i]]
            if not cands:
                continue
            pick = min(cands, key=lambda i: (len(ha[i]) - target_sz[i], rng.random()))
            ha[pick].append(ai_to_code[ai])
        ha[seat] = list(my_hand)
        worlds.append(ha)

    # Precompute fast stats
    played_now = set(cur_trick_seats)
    played_now.add(seat)
    behind_seats = [i for i in range(4) if i not in played_now]
    qs_unseen_sum = 0
    qs_behind_sum = 0
    d_pair_hits = 0
    jd_unseen = rem_pool[_JD_AI] > 0 or any(ai == _JD_AI for i in others for ai in fixed[i])
    for w in worlds:
        q_u = 0
        q_b = 0
        hit_d = False
        for i in others:
            qd = kd = ad = 0
            for c in w[i]:
                ai = c // 3
                if ai == _QS_AI:
                    q_u += 1
                    if i in behind_seats:
                        q_b += 1
                elif ai == _QD_AI:
                    qd += 1
                elif ai == _KD_AI:
                    kd += 1
                elif ai == _AD_AI:
                    ad += 1
            if qd >= 2 or kd >= 2 or ad >= 2:
                hit_d = True
        qs_unseen_sum += q_u
        qs_behind_sum += q_b
        if hit_d:
            d_pair_hits += 1
    nw = max(1, len(worlds))
    avg_qs_unseen = qs_unseen_sum / nw
    avg_qs_behind = qs_behind_sum / nw
    p_opp_higher_d_pair = d_pair_hits / nw

    # Moon threat check
    def _mt(hearts):
        bs = -1; bh = 0
        for i in range(4):
            if i != seat and hearts[i] > bh:
                bh = hearts[i]; bs = i
        return bs if bh >= p.moon_opp_thresh else -1

    init_moon_opp = _mt(init_hearts)
    base_scores = [
        _exact_score(init_non_tc[i], init_tc_cnt[i], init_tc_exp[i], init_hearts[i], init_h_sum[i], init_o_sum[i], init_exp_tc_sum[i])
        for i in range(4)
    ]
    my_cur_sc = base_scores[seat]
    suit_lens = [0, 0, 0, 0]
    has_non_s_safe = False
    has_other_safe_lead = False
    has_non_jd_lead = False
    has_safe_s = False
    has_d_ctrl = False
    my_hearts = 0
    for c in my_hand:
        su = _SUIT[c]; k = _KIND[c]; r = _RANK[c]
        suit_lens[su] += 1
        if su == 3:
            my_hearts += 1
        if su == 2 and r < 12:
            has_safe_s = True
        if su == 1 and r >= 13:
            has_d_ctrl = True
        if k not in (1, 4, 8):
            has_other_safe_lead = True
            if su != 2:
                has_non_s_safe = True
            if k != 2:
                has_non_jd_lead = True
    my_trying_moon = my_hearts >= 11 and init_hearts[seat] >= 6
    has_qs_in_trick = any(_KIND[tc] == 4 for cs in cur_trick_codes for tc in cs)
    has_h_in_trick = any(_KIND[tc] == 8 for cs in cur_trick_codes for tc in cs)
    max_on_table = 0
    if len(lead) == 1:
        ls0 = _SUIT[lead[0]]
        is_void_ls = suit_lens[ls0] == 0
        for cs in cur_trick_codes:
            for tc in cs:
                if _SUIT[tc] == ls0 and _RANK[tc] > max_on_table:
                    max_on_table = _RANK[tc]
    else:
        ls0 = -1
        is_void_ls = False
    others_void_mask = voids_real[(seat + 1) & 3] & voids_real[(seat + 2) & 3] & voids_real[(seat + 3) & 3]
    has_duck_under_h = False
    if has_h_in_trick and len(lead) == 1 and not is_void_ls:
        has_duck_under_h = any(_SUIT[c] == ls0 and _RANK[c] <= max_on_table for c in my_hand)

    def bonus_of(act: List[int]) -> float:
        if not lead:
            if len(act) == 2 and _KIND[act[0]] == 2 and _KIND[act[1]] == 2 and p_opp_higher_d_pair > 0.0 and has_non_jd_lead:
                return -p_opp_higher_d_pair * p.lead_jd_pair_mult * 2.0 * _BASE_VAL[act[0]]
            if len(act) != 1:
                return 0.0
            c = act[0]; k = _KIND[c]; su = _SUIT[c]; r = _RANK[c]
            b = 0.0
            if k == 4 and has_other_safe_lead:
                return -p.lead_pig_pen * (1 << _EXP[c])
            if k == 1 and my_cur_sc <= 0 and has_other_safe_lead:
                return -p.lead_tc_pen * (1 + _EXP[c])
            if avg_qs_unseen > 0.0 and su == 2 and r >= 13 and has_non_s_safe:
                return -p.lead_as_ks_pen * avg_qs_unseen
            if k == 2 and not has_d_ctrl and has_non_jd_lead:
                b -= p.lead_jd_single_pen
            if k == 8 and not my_trying_moon and has_other_safe_lead:
                b -= p.lead_neg_h_pen * (1.0 + (r - 4) * 0.1)
            if k == 16 and not my_trying_moon and has_other_safe_lead:
                b -= p.lead_low_h_pen
            if my_cur_sc > -100 and not my_trying_moon and has_other_safe_lead and (others_void_mask & (1 << su)):
                b -= p.lead_void_suit_pen
            if su == 1 and r >= 13 and jd_unseen and not any(_KIND[x] == 2 for x in my_hand):
                b += p.lead_hunt_jd_bonus
            if k == 0 and not (su == 2 and r >= 13 and avg_qs_unseen > 0.0):
                b += p.lead_short_suit_bonus * max(0, 6 - suit_lens[su])
                b += p.lead_low_rank_bonus * (14 - r)
            return b

        if len(act) != 1:
            return 0.0
        c = act[0]; k = _KIND[c]; su = _SUIT[c]; r = _RANK[c]
        if len(lead) == 1:
            if is_void_ls and k not in (1, 2, 4, 8):
                return r * p.follow_duck_mult
            if not is_void_ls and su == ls0 and k not in (1, 2) and r <= max_on_table:
                return r * p.follow_duck_mult
            if not is_void_ls and has_h_in_trick and has_duck_under_h and r > max_on_table and not my_trying_moon and p.follow_avoid_h_pen > 0.0:
                if init_hearts[seat] < 6:
                    return -p.follow_avoid_h_pen
            if ls0 == 2 and su == 2 and r >= 13 and behind_seats and avg_qs_behind > 0.0 and not has_qs_in_trick and has_safe_s:
                cur_trick_codes.append(act)
                cur_trick_seats.append(seat)
                ws = _fast_winner(cur_trick_codes, cur_trick_seats, leader)
                cur_trick_codes.pop()
                cur_trick_seats.pop()
                if ws == seat:
                    return -p.follow_as_ks_pen * avg_qs_behind * (1.0 + 0.25 * len(behind_seats))
        return 0.0

    # Rollout evaluator
    best_act = plays[0]
    best_sc = -1e18
    ow = p.opp_weight / 3.0
    cw = p.cvar_weight
    mw = 1.0 - cw
    max_h = p.max_horizon

    for act in plays:
        bon = bonus_of(act)
        vals: List[float] = []
        for w in worlds:
            hands = [list(w[0]), list(w[1]), list(w[2]), list(w[3])]
            ntc = list(init_non_tc)
            tcc = list(init_tc_cnt)
            tce = list(init_tc_exp)
            hrs = list(init_hearts)
            hsum = list(init_h_sum)
            osum = list(init_o_sum)
            etcs = list(init_exp_tc_sum)
            vs = list(voids_real)
            tcodes = [list(cs) for cs in cur_trick_codes]
            tseats = list(cur_trick_seats)
            ldr = leader
            fr = first_r
            ld = list(lead)

            # Track total remaining QSs for O(1) qs_unseen_other check
            qs_tot = [0, 0, 0, 0]
            for si in range(4):
                qc = 0
                for cc in hands[si]:
                    if _KIND[cc] == 4:
                        qc += 1
                qs_tot[si] = qc

            # Apply actor's play (duplicate-safe removal!)
            h_actor = hands[seat]
            for cc in act:
                h_actor.remove(cc)
                if _KIND[cc] == 4:
                    qs_tot[seat] -= 1
            if not ld:
                ld = list(act)
            else:
                ls_a = _SUIT[ld[0]]
                for cc in act:
                    if _SUIT[cc] != ls_a:
                        vs[seat] |= (1 << ls_a)
                        break
            tcodes.append(act)
            tseats.append(seat)

            # Finish current trick
            cur = (seat + 1) & 3
            while len(tcodes) < 4:
                asc = [
                    0.0 if ntc[i] == 0 else (
                        (-hsum[i] if hrs[i] == 26 else hsum[i]) + osum[i]
                    ) * ((1.0 + tce[i] * _MULT_EXP + tcc[i] * _MULT_GET) if tcc[i] > 0 else 1.0)
                    for i in range(4)
                ]
                mt = _mt(hrs)
                q_other = (qs_tot[0] + qs_tot[1] + qs_tot[2] + qs_tot[3] - qs_tot[cur]) > 0
                pk = _rollout_pick_fast(hands[cur], ld, tcodes, tseats, cur, ldr, fr, q_other, asc, ntc, tcc, tce, hrs, vs, mt, p)
                h_cur = hands[cur]
                ls_a = _SUIT[ld[0]]
                for cc in pk:
                    h_cur.remove(cc)
                    if _KIND[cc] == 4: qs_tot[cur] -= 1
                    if _SUIT[cc] != ls_a: vs[cur] |= (1 << ls_a)
                tcodes.append(pk)
                tseats.append(cur)
                cur = (cur + 1) & 3

            ww = _fast_winner(tcodes, tseats, ldr)
            for cs in tcodes:
                for cc in cs:
                    k = _KIND[cc]
                    if k == 1:
                        tcc[ww] += 1
                        ce = _EXP[cc]
                        if ce > tce[ww]: tce[ww] = ce
                        etcs[ww] += _BASE_VAL[cc]
                    elif k == 8:
                        ntc[ww] += 1; hrs[ww] += 1; hsum[ww] += _BASE_VAL[cc]
                    elif k == 16:
                        ntc[ww] += 1; hrs[ww] += 1
                    elif k == 2 or k == 4:
                        ntc[ww] += 1; osum[ww] += _BASE_VAL[cc]
            ldr = ww
            fr = False

            # Rollout up to max_h additional tricks
            for _ in range(max_h):
                if not hands[ldr]:
                    break
                tcodes = []
                tseats = []
                ld = []
                cur = ldr
                for _step in range(4):
                    if not hands[cur]:
                        break
                    asc = [
                        0.0 if ntc[i] == 0 else (
                            (-hsum[i] if hrs[i] == 26 else hsum[i]) + osum[i]
                        ) * ((1.0 + tce[i] * _MULT_EXP + tcc[i] * _MULT_GET) if tcc[i] > 0 else 1.0)
                        for i in range(4)
                    ]
                    mt = _mt(hrs)
                    q_other = (qs_tot[0] + qs_tot[1] + qs_tot[2] + qs_tot[3] - qs_tot[cur]) > 0
                    pk = _rollout_pick_fast(hands[cur], ld, tcodes, tseats, cur, ldr, fr, q_other, asc, ntc, tcc, tce, hrs, vs, mt, p)
                    h_cur = hands[cur]
                    for cc in pk:
                        h_cur.remove(cc)
                        if _KIND[cc] == 4: qs_tot[cur] -= 1
                    if not ld:
                        ld = list(pk)
                    else:
                        ls_a = _SUIT[ld[0]]
                        for cc in pk:
                            if _SUIT[cc] != ls_a: vs[cur] |= (1 << ls_a)
                    tcodes.append(pk)
                    tseats.append(cur)
                    cur = (cur + 1) & 3
                if len(tcodes) == 4:
                    ww = _fast_winner(tcodes, tseats, ldr)
                    for cs in tcodes:
                        for cc in cs:
                            k = _KIND[cc]
                            if k == 1:
                                tcc[ww] += 1
                                ce = _EXP[cc]
                                if ce > tce[ww]: tce[ww] = ce
                                etcs[ww] += _BASE_VAL[cc]
                            elif k == 8:
                                ntc[ww] += 1; hrs[ww] += 1; hsum[ww] += _BASE_VAL[cc]
                            elif k == 16:
                                ntc[ww] += 1; hrs[ww] += 1
                            elif k == 2 or k == 4:
                                ntc[ww] += 1; osum[ww] += _BASE_VAL[cc]
                    ldr = ww

            scs = [
                _exact_score(ntc[i], tcc[i], tce[i], hrs[i], hsum[i], osum[i], etcs[i])
                for i in range(4)
            ]
            val = scs[seat] - ow * (scs[0] + scs[1] + scs[2] + scs[3] - scs[seat])
            if init_moon_opp >= 0 and hrs[seat] > init_hearts[seat] and init_hearts[seat] == 0:
                val += p.moon_block_bonus
            vals.append(val)

        vals.sort()
        mv = sum(vals) / nw
        tn = max(1, nw // 5)
        cvar = sum(vals[:tn]) / tn
        tot_sc = mw * mv + cw * cvar + bon
        if tot_sc > best_sc:
            best_sc = tot_sc
            best_act = act
    return best_act


def play_one_game(args) -> Tuple[int, int, List[int], List[int]]:
    seed, seating_idx, p1, p2, num_worlds = args
    v2_seats = set(SEATINGS[seating_idx])
    params = [p2 if i in v2_seats else p1 for i in range(4)]
    rng = random.Random(seed)
    # Deal 2-deck shoe (104 cards) as unique ids 0..103 mapped to alias_idx 0..51
    shoe = [i // 2 for i in range(104)]
    rng.shuffle(shoe)
    # Encode as unique card tokens inside hands via alias_idx*3+exp; for duplicate disambiguation use unique id list!
    # Wait: hands store unique card_id (0..103) shifted? Simpler: store codes as ai*3+exp; remove() removes 1 copy!
    # WAIT: list.remove() works cleanly with duplicate values AND distinct_legal only picks 1 rep per alias!
    # Check act_set bug in rollout: if hand has 2 identical codes (e.g. two 5H), `if cc not in act_set` removes BOTH!
    # FIX: Use unique uid=0..103 mapped in lookup tables! Actually even cleaner: inside play_one_game store hands as
    # `code = ai*3 + exp`, and in _ai_play_fast convert act to count removal instead of set removal (100% duplicate safe!).
    hands_ai = [sorted(shoe[i * 26:(i + 1) * 26]) for i in range(4)]
    # Trading
    trade_gap = 1 + (seed % 3)
    trade_outs: List[List[int]] = []
    trade_sent: List[Tuple[int, List[int]]] = [(-1, []) for _ in range(4)]
    hands_code = [[ai * 3 for ai in h] for h in hands_ai]
    for s in range(4):
        idxs = _trade_pick(hands_code[s], params[s])
        idxs_set = set(idxs)
        out = [hands_ai[s][i] for i in idxs]
        hands_ai[s] = [hands_ai[s][i] for i in range(len(hands_ai[s])) if i not in idxs_set]
        trade_outs.append(out)
        dst = (s + trade_gap) & 3
        trade_sent[s] = (dst, list(out))
    for s in range(4):
        dst = (s + trade_gap) & 3
        hands_ai[dst].extend(trade_outs[s])
        hands_ai[dst].sort()

    # Exposing
    exp_counts = [0, 0, 0, 0]  # TC, JD, QS, AH
    exp_by_seat: List[List[int]] = [[], [], [], []]
    hands_code = [[ai * 3 for ai in h] for h in hands_ai]
    for s in range(4):
        idxs = _expose_pick(hands_code[s], params[s])
        for i in idxs:
            ai = hands_ai[s][i]
            exp_by_seat[s].append(ai)
            if ai == _TC_AI: exp_counts[0] += 1
            elif ai == _JD_AI: exp_counts[1] += 1
            elif ai == _QS_AI: exp_counts[2] += 1
            elif ai == _AH_AI: exp_counts[3] += 1

    # Upgrade all card codes with exposure counts
    def upgrade(ai: int) -> int:
        if ai == _TC_AI: return ai * 3 + min(2, exp_counts[0])
        if ai == _JD_AI: return ai * 3 + min(2, exp_counts[1])
        if ai == _QS_AI: return ai * 3 + min(2, exp_counts[2])
        if ai >= 39: return ai * 3 + min(2, exp_counts[3])
        return ai * 3

    hands = [[upgrade(ai) for ai in h] for h in hands_ai]
    # Pick random 2C owner as leader
    c2_owners = [s for s in range(4) for c in hands[s] if c // 3 == _OPENER_AI]
    leader = c2_owners[rng.randrange(len(c2_owners))]
    voids = [0, 0, 0, 0]
    played_cnt = [0] * 52
    ntc = [0, 0, 0, 0]
    tcc = [0, 0, 0, 0]
    tce = [0, 0, 0, 0]
    hrs = [0, 0, 0, 0]
    hsum = [0, 0, 0, 0]
    osum = [0, 0, 0, 0]
    etcs = [0, 0, 0, 0]
    first_r = True
    tseq = 0
    cards_rem = 26

    # Duplicate-safe helper: ensure _ai_play_fast handles duplicate card codes properly (patched below)
    # Track pig_sum for exact all-32-scored-cards flip!
    pig_sum = [0, 0, 0, 0]
    while cards_rem > 0:
        tcodes: List[List[int]] = []
        tseats: List[int] = []
        ld: List[int] = []
        cur = leader
        for _ in range(4):
            tseq += 1
            pk = _ai_play_fast(
                hands, cur, leader, tcodes, tseats, ld, first_r, voids,
                exp_counts, exp_by_seat, trade_sent[cur], played_cnt,
                ntc, tcc, tce, hrs, hsum, osum, etcs,
                (seed * 1009) ^ (tseq * 97) ^ (cur * 31),
                params[cur], num_worlds=num_worlds,
            )
            for cc in pk:
                hands[cur].remove(cc)
                ai = cc // 3
                played_cnt[ai] += 1
                if ai in exp_by_seat[cur]:
                    exp_by_seat[cur].remove(ai)
                if cur == trade_sent[cur][0]:
                    pass
            # Subtract from whoever traded to cur
            for src in range(4):
                dst, tlist = trade_sent[src]
                if dst == cur and tlist:
                    for cc in pk:
                        ai = cc // 3
                        if ai in tlist:
                            tlist.remove(ai)
            if not ld:
                ld = list(pk)
                cards_rem -= len(pk)
            else:
                ls = _SUIT[ld[0]]
                for cc in pk:
                    if _SUIT[cc] != ls:
                        voids[cur] |= (1 << ls)
            tcodes.append(pk)
            tseats.append(cur)
            cur = (cur + 1) & 3
        ww = _fast_winner(tcodes, tseats, leader)
        for cs in tcodes:
            for cc in cs:
                k = _KIND[cc]
                if k == 1:
                    tcc[ww] += 1
                    ce = _EXP[cc]
                    if ce > tce[ww]: tce[ww] = ce
                    etcs[ww] += _BASE_VAL[cc]
                elif k == 8:
                    ntc[ww] += 1; hrs[ww] += 1; hsum[ww] += _BASE_VAL[cc]
                elif k == 16:
                    ntc[ww] += 1; hrs[ww] += 1
                elif k == 2:
                    ntc[ww] += 1; osum[ww] += _BASE_VAL[cc]
                elif k == 4:
                    ntc[ww] += 1; osum[ww] += _BASE_VAL[cc]; pig_sum[ww] += _BASE_VAL[cc]
        leader = ww
        first_r = False

    scores = [
        _exact_score(ntc[i], tcc[i], tce[i], hrs[i], hsum[i], osum[i], etcs[i], pig_sum[i])
        for i in range(4)
    ]
    v1_sc = [scores[i] for i in range(4) if i not in v2_seats]
    v2_sc = [scores[i] for i in range(4) if i in v2_seats]
    return seed, seating_idx, v1_sc, v2_sc


def evaluate_detailed(
    p1: DHParams,
    p2: DHParams,
    num_games: int = 1000,
    num_worlds: int = 8,
    seed_base: int = 20000,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    workers = min(10, os.cpu_count() or 4)
    chunk = 1 if num_games < 80 else 4
    tasks = [(seed_base + g, g % 6, p1, p2, num_worlds) for g in range(num_games)]
    v1_all: List[int] = []
    v2_all: List[int] = []
    wins_v2 = wins_v1 = ties = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _, _, s1, s2 in ex.map(play_one_game, tasks, chunksize=chunk):
            v1_all.extend(s1)
            v2_all.extend(s2)
            a1 = (s1[0] + s1[1]) * 0.5
            a2 = (s2[0] + s2[1]) * 0.5
            if a2 > a1:
                wins_v2 += 1
            elif a1 > a2:
                wins_v1 += 1
            else:
                ties += 1
    m1 = statistics.mean(v1_all)
    m2 = statistics.mean(v2_all)
    diffs = [(v2_all[2 * i] + v2_all[2 * i + 1] - v1_all[2 * i] - v1_all[2 * i + 1]) * 0.5 for i in range(num_games)]
    md = statistics.mean(diffs)
    se = statistics.pstdev(diffs) / math.sqrt(num_games)
    t_stat = md / se if se > 1e-9 else 0.0
    dt = time.perf_counter() - t0
    print(f"[{p2.name} vs {p1.name}] {num_games} games (6 seatings, w={num_worlds}) in {dt:.1f}s")
    print(f"  {p1.name:18s}: avg={m1:7.2f}  med={statistics.median(v1_all):6.1f}  min={min(v1_all):5d}  max={max(v1_all):4d}")
    print(f"  {p2.name:18s}: avg={m2:7.2f}  med={statistics.median(v2_all):6.1f}  min={min(v2_all):5d}  max={max(v2_all):4d}")
    print(f"  diff ({p2.name} - {p1.name}): {md:+.2f} ± {1.96*se:.2f} (95% CI, t={t_stat:+.2f}) | W/L/T={wins_v2}/{wins_v1}/{ties} ({100*wins_v2/num_games:.1f}%)")
    return {
        "num_games": num_games,
        "num_worlds": num_worlds,
        "seed_base": seed_base,
        "seatings": len(SEATINGS),
        "p1_name": p1.name,
        "p2_name": p2.name,
        "p1_avg": round(m1, 2),
        "p2_avg": round(m2, 2),
        "p1_med": round(float(statistics.median(v1_all)), 1),
        "p2_med": round(float(statistics.median(v2_all)), 1),
        "p1_min": int(min(v1_all)),
        "p1_max": int(max(v1_all)),
        "p2_min": int(min(v2_all)),
        "p2_max": int(max(v2_all)),
        "diff": round(md, 2),
        "se": round(se, 2),
        "ci95": round(1.96 * se, 2),
        "t_stat": round(t_stat, 2),
        "wins_p2": wins_v2,
        "wins_p1": wins_v1,
        "ties": ties,
        "win_rate_p2": round(wins_v2 / max(1, num_games), 4),
        "elapsed_s": round(dt, 2),
    }


def evaluate(p1: DHParams, p2: DHParams, num_games: int = 1000, num_worlds: int = 12, seed_base: int = 20000):
    res = evaluate_detailed(p1, p2, num_games=num_games, num_worlds=num_worlds, seed_base=seed_base)
    return res["diff"], res["se"], res["t_stat"], res["p1_avg"], res["p2_avg"]


if __name__ == "__main__":
    # Quick sanity + speed check on 10 games!
    v1 = DHParams(name="v1")
    evaluate(v1, DHParams(name="v1_mirror"), num_games=20, num_worlds=12, seed_base=90000)
