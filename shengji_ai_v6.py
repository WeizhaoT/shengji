"""Shengji AI v6: CRN + Paired-SE Statistical Racing + Fast Suit-Master Scan + Koudi/Trump Discipline.

Iterative upgrade over `shengji_ai_v5` (which beat v1 by +0.300 levels/hand, t=+6.06):
  1. Paired-SE Statistical Racing replaces arbitrary fixed halving checkpoints:
     for every active move m vs current leader L across the EXACT SAME shared worlds,
     eliminate m once paired (L - m) > z * SE (after min_w worlds). Blunders drop in 4-6
     worlds; close contenders keep battling on 80-150+ shared worlds!
  2. O(1) sorted per-suit master lookup eliminates scanning range(54) on card depletion,
     unlocking noticeably more shared worlds inside the same wall-clock budget.
  3. Upgraded master-tracking rollout:
     - Tracks partner/opponent trump pulling discipline (dealer pulls trump when holding >= 6
       trumps and side master/pair threats; defenders avoid wasting master trump early).
     - Koudi-aware master preservation on last 4 tricks when kitty has points.
     - Smarter 3rd-seat point feeding & safe multi-card follow avoiding pointless point gifts.
"""
from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Tuple

import shengji_ai as v1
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
    kitty_multiplier,
    team_of,
)

clone_sj_view_for_ai = v1.clone_sj_view_for_ai
decode_partner_signals = v1.decode_partner_signals
_sj_unseen_pool = v1._sj_unseen_pool
_sj_sample_worlds = v2_belief._sj_sample_worlds
ai_sj_call = v2_policy.ai_sj_call
ai_sj_bury = v4.ai_sj_bury
_sj_lead_candidates = v3._sj_lead_candidates
_sj_follow_candidates_v2 = v3._sj_follow_candidates_v2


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


def _rollout_pick_v6(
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
    my_team = seat & 1
    partner = (seat + 2) & 3
    opp1 = (seat + 1) & 3
    opp2 = (seat + 3) & 3
    vm_o1 = voids_m[opp1]
    vm_o2 = voids_m[opp2]
    vm_p = voids_m[partner]
    opp_has_tr = (vm_o1 & 1) == 0 or (vm_o2 & 1) == 0
    n_h = len(hand)

    if not lead:
        b0: List[int] = []
        b1: List[int] = []
        b2: List[int] = []
        b3: List[int] = []
        b4: List[int] = []
        buckets = (b0, b1, b2, b3, b4)
        for ai in hand:
            buckets[a_es[ai]].append(ai)

        # 1. Safe tractor lead
        for es in (1, 2, 3, 4, 0):
            grp = buckets[es]
            if len(grp) >= 4:
                if es != 0 and opp_has_tr and ((vm_o1 & (1 << es)) or (vm_o2 & (1 << es))):
                    continue
                tr_mv = v4._best_tractor_i(v4._pairs_i(grp, a_ord))
                if tr_mv:
                    return tr_mv

        # 2. Dealer with strong trump + opponents having side voids pulls trump FIRST with master trump/pair
        if my_team == dealer_team and b0 and len(b0) >= 6 and opp_has_tr and ((vm_o1 | vm_o2) & 0b11110):
            prs0 = v4._pairs_i(b0, a_ord)
            if prs0 and prs0[-1][0] >= top_ord_rem[0]:
                pai = prs0[-1][1]
                return [pai, pai]
            hi0 = b0[0]
            hi0_o = a_ord[hi0]
            for ai in b0[1:]:
                if a_ord[ai] > hi0_o:
                    hi0_o = a_ord[ai]
                    hi0 = ai
            if hi0_o >= top_ord_rem[0] and not (n_h <= 4 and kitty_pts >= 20):
                return [hi0]

        # 3. Cash safe MASTER side single (not into opponent ruff!)
        for es in (1, 2, 3, 4):
            grp = buckets[es]
            if not grp:
                continue
            bit = 1 << es
            if opp_has_tr and ((vm_o1 & bit) or (vm_o2 & bit)):
                continue
            hi = grp[0]
            hi_o = a_ord[hi]
            for ai in grp[1:]:
                if a_ord[ai] > hi_o:
                    hi_o = a_ord[ai]
                    hi = ai
            if hi_o >= top_ord_rem[es]:
                return [hi]

        # 4. Safe master/high side pair
        for es in (1, 2, 3, 4):
            grp = buckets[es]
            if len(grp) >= 2:
                bit = 1 << es
                if opp_has_tr and ((vm_o1 & bit) or (vm_o2 & bit)):
                    continue
                prs = v4._pairs_i(grp, a_ord)
                if prs:
                    po, pai = prs[-1]
                    if po >= top_ord_rem[es] or po >= 10 or n_h <= 5:
                        return [pai, pai]

        # 5. Lead low 0-pt into partner's void (when partner has trump & opponents aren't void with trump)
        if (vm_p & 1) == 0:
            for es in (1, 2, 3, 4):
                grp = buckets[es]
                if not grp:
                    continue
                bit = 1 << es
                if (vm_p & bit) and not (opp_has_tr and ((vm_o1 & bit) or (vm_o2 & bit))):
                    lo = grp[0]
                    lo_k = (1 if a_pts[lo] else 0, a_ord[lo])
                    for ai in grp[1:]:
                        k = (1 if a_pts[ai] else 0, a_ord[ai])
                        if k < lo_k:
                            lo_k = k
                            lo = ai
                    return [lo]

        # 6. Defender with master trump + koudi endgame leads low side unless holding master trump pair
        if b0 and my_team == dealer_team and len(b0) >= 5:
            hi0 = max(b0, key=lambda x: a_ord[x])
            if a_ord[hi0] >= top_ord_rem[0] or (not a_is_j[hi0] and ((vm_o1 | vm_o2) & 0b11110)):
                return [hi0]

        # 7. Safe low 0-pt card from shortest safe suit
        best_c = -1
        best_k = (99, 99, 99)
        for es in (1, 2, 3, 4):
            grp = buckets[es]
            if not grp:
                continue
            bit = 1 << es
            risk = 1 if (opp_has_tr and ((vm_o1 & bit) or (vm_o2 & bit))) else 0
            lg = len(grp) if risk == 0 else 9
            for ai in grp:
                k = (risk * 2 + (1 if a_pts[ai] else 0), lg, a_ord[ai])
                if k < best_k:
                    best_k = k
                    best_c = ai
        if best_c >= 0:
            return [best_c]
        # Only trumps left: save master trump for last trick when kitty has points!
        if b0 and n_h <= 4 and n_h > 1 and kitty_pts >= 10:
            return [min(b0, key=lambda x: (1 if a_pts[x] else 0, a_ord[x]))]
        return [max(b0, key=lambda x: a_ord[x])] if b0 else [hand[0]]

    need = len(lead)
    ls = a_es[lead[0]]
    in_s = [ai for ai in hand if a_es[ai] == ls]
    is_last = len(trick) == 3

    if need == 1:
        cur_win = trick[0][0]
        w_es = a_es[trick[0][1][0]]
        w_ord = a_ord[trick[0][1][0]]
        trick_pts = a_pts[trick[0][1][0]]
        for i in range(1, len(trick)):
            st, cst = trick[i]
            ai = cst[0]
            trick_pts += a_pts[ai]
            e = a_es[ai]
            o = a_ord[ai]
            if w_es != 0 and e == 0:
                cur_win, w_es, w_ord = st, 0, o
            elif e == w_es and o > w_ord:
                cur_win, w_ord = st, o
        p_win = (cur_win & 1) == my_team
        late_koudi = n_h <= 4 and kitty_pts >= 10
        safe_third_feed = False
        if not is_last and len(trick) == 2 and p_win and w_es == ls:
            fourth = (seat + 1) & 3
            if w_ord >= top_ord_rem[ls] and not (ls != 0 and (voids_m[fourth] & (1 << ls)) and (voids_m[fourth] & 1) == 0):
                safe_third_feed = True

        if in_s:
            if p_win and (is_last or safe_third_feed):
                best_pt = -1
                best_po = (-1, -1)
                low_c = in_s[0]
                low_o = a_ord[low_c]
                for ai in in_s:
                    pt = a_pts[ai]
                    o = a_ord[ai]
                    if pt > 0:
                        k = (pt, o)
                        if k > best_po:
                            best_po = k
                            best_pt = ai
                    if o < low_o:
                        low_o = o
                        low_c = ai
                return [best_pt if best_pt >= 0 else low_c]
            if not p_win and ls == w_es:
                low_w = -1
                low_wo = 999
                for ai in in_s:
                    o = a_ord[ai]
                    if o > w_ord and o < low_wo:
                        low_wo = o
                        low_w = ai
                if low_w >= 0 and (trick_pts > 0 or is_last or late_koudi or low_wo >= top_ord_rem[ls] or n_h <= 3):
                    # On non-final trick with 0 pts and koudi risk, avoid wasting lone master trump
                    if not (ls == 0 and n_h in (2, 3, 4) and trick_pts == 0 and kitty_pts >= 15 and low_wo >= top_ord_rem[0]):
                        return [low_w]
            best_c = in_s[0]
            best_k = (1 if a_pts[best_c] else 0, 1 if a_ord[best_c] >= top_ord_rem[ls] else 0, a_ord[best_c])
            for ai in in_s[1:]:
                k = (1 if a_pts[ai] else 0, 1 if a_ord[ai] >= top_ord_rem[ls] else 0, a_ord[ai])
                if k < best_k:
                    best_k = k
                    best_c = ai
            return [best_c]

        if p_win and (is_last or safe_third_feed):
            best_pt = -1
            best_po = (-1, -1)
            for ai in hand:
                if a_es[ai] != 0 and a_pts[ai] > 0:
                    k = (a_pts[ai], a_ord[ai])
                    if k > best_po:
                        best_po = k
                        best_pt = ai
            if best_pt >= 0:
                return [best_pt]
            best_c = hand[0]
            best_k = (1 if a_es[best_c] == 0 else 0, a_ord[best_c])
            for ai in hand[1:]:
                k = (1 if a_es[ai] == 0 else 0, a_ord[ai])
                if k < best_k:
                    best_k = k
                    best_c = ai
            return [best_c]

        if not p_win and (trick_pts > 0 or is_last or late_koudi):
            low_t = -1
            low_to = 999
            for ai in hand:
                if a_es[ai] == 0 and (w_es != 0 or a_ord[ai] > w_ord):
                    o = a_ord[ai]
                    if o < low_to:
                        low_to = o
                        low_t = ai
            if low_t >= 0 and (not a_is_j[low_t] or trick_pts >= 15 or late_koudi or n_h <= 3):
                return [low_t]

        best_c = hand[0]
        best_k = (1 if a_pts[best_c] else 0, 1 if a_es[best_c] == 0 else 0, a_ord[best_c])
        for ai in hand[1:]:
            k = (1 if a_pts[ai] else 0, 1 if a_es[ai] == 0 else 0, a_ord[ai])
            if k < best_k:
                best_k = k
                best_c = ai
        return [best_c]

    return v4._rollout_pick_i(
        hand, lead, trick, seat, dealer_team, voids_m,
        a_es, a_ord, a_pts, a_is_j, a_is_a, ts, tr, aliases, kitty_pts,
    )


def _simulate_from_root_v6(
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
) -> float:
    hands = [list(hands_0[0]), list(hands_0[1]), list(hands_0[2]), list(hands_0[3])]
    trick = [(s, list(cs)) for s, cs in base_trick_i]
    lead = list(base_lead_i)
    voids_m = list(base_voids_m)
    rem_cnt = list(base_rem_cnt)
    top_ord = list(base_top_ord)
    def_score = base_def_score
    cur = seat
    last_winner = seat
    last_win_cards: List[int] = []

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
        if len(play) >= 2 and not (len(play) == 2 and play[0] == play[1]):
            sc_play = [SCard(j, aliases[ai]) for j, ai in enumerate(play)]
            es_s = es_str_table[a_es[play[0]]]
            comps = decompose_same_suit(sc_play, ts, tr)
            if len(comps) >= 2:
                sc_h = [[SCard(s_i * 100 + j, aliases[ai]) for j, ai in enumerate(hands[s_i])] for s_i in range(4)]
                beaten, _ = check_throw_beaten_details(cur, comps, es_s, sc_h, ts, tr)
                if beaten is not None:
                    b_ids = {c.card_id for c in beaten.cards}
                    reduced = [play[j] for j in range(len(play)) if j in b_ids]
                    play = reduced if reduced else play[:1]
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
        for s_t, cs_t in trick:
            if s_t == ww:
                last_win_cards = cs_t
                break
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
        p = _rollout_pick_v6(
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
            for s_t, cs_t in trick:
                if s_t == ww:
                    last_win_cards = cs_t
                    break
            if (ww & 1) != dealer_team:
                for _, cs_t in trick:
                    for ai in cs_t:
                        def_score += a_pts[ai]
            trick = []
            lead = []
            cur = ww
        else:
            cur = (cur + 1) & 3

    if (last_winner & 1) != dealer_team and last_win_cards and k_pts > 0:
        sc_win = [SCard(j, aliases[ai]) for j, ai in enumerate(last_win_cards)]
        def_score += k_pts * kitty_multiplier(sc_win, ts, tr)

    return v5._eval_v5_terminal(def_score, threshold, step, i_am_defender)


def ai_sj_play(
    room: ShengjiRoom,
    seat: int,
    time_budget_s: float = 2.2,
    max_iters: Optional[int] = None,
    race_z: float = 2.0,
    min_race_w: int = 6,
    sig_weight: float = 0.5,
) -> List[int]:
    """Paired CRN + Statistical Paired-SE Racing + Fast Suit-Master Scan."""
    deadline = time.perf_counter() + max(0.05, float(time_budget_s))
    hand = room.seats[seat].hand
    if not hand:
        return []
    ts, tr = room.trump_suit, room.trump_rank
    is_lead = not room.lead_cards
    roots = _sj_lead_candidates(room, seat) if is_lead else _sj_follow_candidates_v2(room, seat)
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
    n_roots = len(root_move_lists)
    dealer_team = team_of(room.dealer)
    i_am_defender = (seat & 1) != dealer_team
    base_def_score = room.defender_score
    threshold = room.config.score_threshold
    step = room.config.score_step
    es_str_table = v4._INT_TO_ES_STR
    rng = random.Random((room.frame_id * 1013) ^ (room.turn_seq * 131) ^ (seat * 37) ^ (len(hand) * 7))

    active = list(range(n_roots))
    sum_scores = [0.0] * n_roots
    # Store per-world scores only for surviving active moves -> exact paired SE against leader!
    hist: List[List[float]] = [[] for _ in range(n_roots)]
    worlds_cap = max_iters // max(1, min(4, n_roots)) if max_iters is not None else 10**9
    w_count = 0
    sqrt = math.sqrt

    while w_count < worlds_cap:
        if w_count >= 4 and time.perf_counter() >= deadline:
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

        aborted = False
        world_vals: List[Tuple[int, float]] = []
        for idx in active:
            if w_count >= 4 and time.perf_counter() >= deadline:
                aborted = True
                break
            sc = _simulate_from_root_v6(
                hands_0, k_pts, root_move_lists[idx],
                base_trick_i, base_lead_i, base_voids_m, base_def_score,
                seat, dealer_team, i_am_defender, threshold, step,
                base_rem_cnt, base_top_ord, suit_desc,
                a_es, a_ord, a_pts, a_is_j, a_is_a, ts, tr, aliases, es_str_table,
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
                ss = 0.0
                for w in range(w_count):
                    d = (hl[w] - hi[w]) - diff_m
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

    if w_count == 0:
        return fallback
    best_i = max(active, key=lambda i: sum_scores[i])
    return [c.card_id for c in roots[best_i]]
