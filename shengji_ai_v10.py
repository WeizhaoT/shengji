"""Shengji AI v10: v9's search and list of plays, with a better rule playing the sampled deals to the end (sj_playout_v10.c).

The search judges a play by how the hand ends when a fast rule plays all four seats from there, so whatever that rule cannot do
is misjudged. Checking recorded games against what experienced players do showed such gaps in v8's rule, which v9 still used:
it never gave points to a partner's winning pair unless it played last, always answered a pair with its lowest one, treated a
small ruff as risky even when the next seat still had to follow suit, and never threw several winning cards together.
The new rule closes them. sj_playout_v10.c explains it; the results are in training/TRAINING_GUIDE.md.

Without a C compiler v9 plays: this rule exists only in C.
"""
from __future__ import annotations

import ctypes
from typing import List, Optional

import playout_kernel
import shengji_ai_v8 as v8
import shengji_ai_v9 as v9
from sj_plays import legal_plays

clone_sj_view_for_ai, ai_sj_call, ai_sj_bury, fast_play = v8.clone_sj_view_for_ai, v8.ai_sj_call, v8.ai_sj_bury, v8.fast_play

# In card points, except chances and shares. Tuned by playing the rule against older weights, not by hand. The order is that of the
# enum in sj_playout_v10.c: `_ORDER`.
WEIGHTS = {
    # chance that the best card on the table holds; other chances
    "q_low": 0.35, "q_ord": 0.09, "q_ruff": 0.18, "q_partner": 0.27, "s_void": 0.88, "s_high": 0.81, "s_over": 0.87,
    # what is at stake on a trick besides its points
    "tempo": 2.41, "future": 9.59, "t_mine": 3.34, "t_kitty": -0.12,
    # price of spending a card
    "c_trump": 5.19, "c_tr_ord": 3.39, "c_level": 3.65, "c_sj": 7.08, "c_bj": 15.48, "c_ord": 2.22, "c_master": 3.60,
    "c_pair": 4.71, "c_short": 0.49, "late": 1.50,
    # answers to two or more cards
    "m_beat": 0.06, "m_beat0": 0.12, "m_ruff": 0.37, "m_partner": 0.14, "m_long": 0.98, "m_price": 0.85,
    "m_ruffpair": -0.12,
    # leads
    "l_tractor": 28.07, "l_pair": 7.18, "l_pair_master": 10.09, "l_pair_ord": 3.95, "l_pair_trump": -5.27,
    "l_master": 10.18, "l_master_pts": 0.42, "l_low": 0.50, "l_low_ord": -6.40, "l_low_pts": -0.70, "l_low_len": -0.14,
    "l_partner_ruff": 5.41, "l_risk": 1.49, "l_trump": -10.04, "l_trump_dealer": 0.52, "l_trump_len": -0.11,
    "l_trump_master": 0.83, "l_keep_last": 15.57, "l_pv": -8.52, "l_throw": 23.70, "l_throw_n": 2.23,
    "l_pair_low": -0.16, "l_cost": 0.47, "l_tr_adv": 3.71, "l_tr_kitty": -0.30, "l_single": 3.48, "l_low_out": 0.81,
    "l_dl_low": 0.15,
    # the rule plays to the last card (shengji_ai_v12 solves the last ones instead)
    "end_cards": 0,
}
_ORDER = (
    "q_low q_ord q_ruff q_partner tempo future c_trump c_tr_ord c_level c_sj c_bj c_ord c_master c_pair c_short late "
    "l_tractor l_pair l_pair_master l_pair_ord l_pair_trump l_master l_master_pts l_low l_low_ord l_low_pts "
    "l_low_len l_partner_ruff l_risk l_trump l_trump_dealer l_trump_len l_trump_master l_keep_last m_beat m_beat0 "
    "m_ruff m_partner m_long m_price m_ruffpair s_void s_high s_over l_pv l_throw l_throw_n l_pair_low l_cost t_mine "
    "t_kitty l_tr_adv l_tr_kitty l_single l_low_out l_dl_low end_cards"
).split()

KERNEL = playout_kernel.load("sj_playout_v10.c")
RULE = ((ctypes.c_double * len(_ORDER))(*(WEIGHTS[n] for n in _ORDER)), KERNEL)


def ai_sj_play(room, seat: int, time_budget_s: float = 2.2, max_iters: Optional[int] = None, **options) -> List[int]:
    if KERNEL is None:
        return v9.ai_sj_play(room, seat, time_budget_s, max_iters, **options)
    return v8.ai_sj_play(room, seat, time_budget_s, max_iters, plays=legal_plays(room, seat, more=True), rule=RULE, **options)
