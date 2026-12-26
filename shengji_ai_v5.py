"""Shengji AI v5: Paired Common-Random-Numbers (CRN) + Successive Halving + Master-Tracking Rollout.

Why v5 beats vanilla SO-ISMCTS in trick-taking games:
  1. Vanilla SO-ISMCTS distributes different random hidden deals across different root moves.
     The variance across hidden deals (~+/-120 pts) dwarfs tactical move differences (~+/-15 pts).
  2. v5 evaluates EVERY surviving candidate move on the EXACT SAME set of Bayesian-sampled
     worlds (Common Random Numbers), cutting comparison variance dramatically inside the same
     wall-clock budget.
  3. Successive Halving drops clearly dominated moves after initial shared worlds and pours the
     remaining budget into the top finalists (plus exact alpha-beta when len(hand) <= 3).
  4. Rollout tracks live master cards (O(1) suit-remaining counts) so defenders cash real K/Q/J
     masters after Aces fall, feed points safely, preserve trump for koudi, and avoid leading
     side suits opponents can ruff.
"""
from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import shengji_ai as v1
import shengji_ai_v3 as v3
import shengji_ai_v4 as v4
from shengji_bot import belief as v2_belief
from shengji_bot import moves as v2_moves
from shengji_bot import policy as v2_policy
from shengji_bot import search as v2_search
from shengji_engine import (
    BIG_JOKER,
    SCard,
    ShengjiRoom,
    check_throw_beaten_details,
    decompose_same_suit,
    effective_suit,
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


def _eval_v5_terminal(def_score: int, threshold: int, step: int, attacking: bool) -> float:
    if def_score >= threshold:
        levels = (def_score - threshold) // step
        bank = 0.5
    else:
        levels = -3 if def_score == 0 else (-2 if def_score < step else -1)
        bank = -0.5
    # Exact levels + bank value, plus smooth 0.25*pts/100 gradient so CRN distinguishes +20/+35 pt edges
    val = levels + bank + (def_score / 100.0) * 0.25
    return val if attacking else -val


def _rollout_pick_v5(
    hand: List[int],
    lead: List[int],
    trick: List[Tuple[int, List[int]]],
    seat: int,
    dealer_team: int,
    voids_m: List[int],
    top_ord_rem: List[int],  # max a_ord remaining anywhere in each effective suit 0..4
    rem_cnt: List[int],      # count of each alias_idx 0..53 still unplayed (in all hands + kitty)
    a_es, a_ord, a_pts, a_is_j, a_is_a,
    ts, tr, aliases,
    kitty_pts: int,
    my_team_root: int,
    allow_ruff_feed: bool = True,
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
        # Flat 5-slot suit buckets (no dict overhead!)
        b0: List[int] = []
        b1: List[int] = []
        b2: List[int] = []
        b3: List[int] = []
        b4: List[int] = []
        buckets = (b0, b1, b2, b3, b4)
        for ai in hand:
            buckets[a_es[ai]].append(ai)

        # 1. Safe tractor lead (never into an opponent ruff!)
        for es in (1, 2, 3, 4, 0):
            grp = buckets[es]
            if len(grp) >= 4:
                if es != 0 and opp_has_tr and ((vm_o1 & (1 << es)) or (vm_o2 & (1 << es))):
                    continue
                tr_mv = v4._best_tractor_i(v4._pairs_i(grp, a_ord))
                if tr_mv:
                    return tr_mv

        # 2. Cash actual MASTER side single (e.g. A, or K/Q/J once higher cards are played!)
        #    Prefer masters where opponents aren't void with trump; avoid cashing master K if partner void risks waste? Still good!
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

        # 3. Safe master/high side pair (avoid burning defender trump pairs blindly!)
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

        # 4. Lead low 0-pt into partner's void (only if partner has trump & opponents aren't void with trump!)
        if (vm_p & 1) == 0:
            for es in (1, 2, 3, 4):
                grp = buckets[es]
                if not grp:
                    continue
                bit = 1 << es
                if (vm_p & bit) and not (opp_has_tr and ((vm_o1 & bit) or (vm_o2 & bit))):
                    # Feed a point card ONLY if 4th seat isn't going to over-ruff (defensive low if uncertain)
                    lo = min(grp, key=lambda x: (1 if a_pts[x] else 0, a_ord[x]))
                    return [lo]

        # 5. Dealer team pulls trump with master trump (or pair when strong!)
        if b0 and my_team == dealer_team and len(b0) >= 5:
            prs0 = v4._pairs_i(b0, a_ord)
            if prs0 and prs0[-1][0] >= top_ord_rem[0]:
                pai = prs0[-1][1]
                return [pai, pai]
            hi0 = max(b0, key=lambda x: a_ord[x])
            if a_ord[hi0] >= top_ord_rem[0] or (not a_is_j[hi0] and ((vm_o1 | vm_o2) & 0b11110)):
                return [hi0]

        # 6. Safe low non-trump 0-pt card from shortest safe suit (creates ruffing void!)
        best_c = -1
        best_k = (99, 99, 99)
        for es in (1, 2, 3, 4):
            grp = buckets[es]
            if not grp:
                continue
            bit = 1 << es
            risk = 1 if (opp_has_tr and ((vm_o1 & bit) or (vm_o2 & bit))) else 0
            # Never lead an unguarded point card if safer exists
            for ai in grp:
                k = (risk * 2 + (1 if a_pts[ai] else 0), len(grp) if risk == 0 else 9, a_ord[ai])
                if k < best_k:
                    best_k = k
                    best_c = ai
        if best_c >= 0:
            return [best_c]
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
        # 3rd seat safe feed: partner winning with a master card and 4th seat isn't known void with trump!
        safe_third_feed = False
        if allow_ruff_feed and not is_last and len(trick) == 2 and p_win and w_es == ls:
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
                    return [low_w]
            # Lowest 0-pt card (avoid wasting master cards or jokers when losing!)
            best_c = in_s[0]
            best_k = (1 if a_pts[best_c] else 0, 1 if a_ord[best_c] >= top_ord_rem[ls] else 0, a_ord[best_c])
            for ai in in_s[1:]:
                k = (1 if a_pts[ai] else 0, 1 if a_ord[ai] >= top_ord_rem[ls] else 0, a_ord[ai])
                if k < best_k:
                    best_k = k
                    best_c = ai
            return [best_c]

        # Void in led suit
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

    # Multi-card follow (reuse fast v4 logic)
    return v4._rollout_pick_i(
        hand, lead, trick, seat, dealer_team, voids_m,
        a_es, a_ord, a_pts, a_is_j, a_is_a, ts, tr, aliases, kitty_pts,
    )


def _simulate_from_root(
    hands_0: List[List[int]],
    kitty_0: List[int],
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
    my_team = seat & 1

    def _consume(ai_list: List[int], s_play: int):
        h_s = hands[s_play]
        for ai in ai_list:
            h_s.remove(ai)
            rem_cnt[ai] -= 1
            if rem_cnt[ai] == 0:
                es_i = a_es[ai]
                if a_ord[ai] >= top_ord[es_i]:
                    # Recompute new highest remaining ord in suit es_i (rare event!)
                    best_o = -1
                    for a_k in range(54):
                        if a_es[a_k] == es_i and rem_cnt[a_k] > 0 and a_ord[a_k] > best_o:
                            best_o = a_ord[a_k]
                    top_ord[es_i] = best_o

    # Apply root play (with exact throw-beaten reduction in this sampled world!)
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

    # Complete rest of hand with master-tracking rollout
    while hands[cur]:
        p = _rollout_pick_v5(
            hands[cur], lead, trick, cur, dealer_team, voids_m, top_ord, rem_cnt,
            a_es, a_ord, a_pts, a_is_j, a_is_a, ts, tr, aliases, k_pts, my_team,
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

    return _eval_v5_terminal(def_score, threshold, step, i_am_defender)


def ai_sj_play(
    room: ShengjiRoom,
    seat: int,
    time_budget_s: float = 2.2,
    max_iters: Optional[int] = None,
) -> List[int]:
    """Paired CRN + Successive Halving with master-tracking rollouts & alpha-beta endgame."""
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
    plan_i, checks_i = v4._prepare_plan_i(ctx, a_to_i, a_es)
    base_trick_i = [(s, sorted(a_to_i[c.alias] for c in cs)) for s, cs in room.current_trick]
    base_lead_i = sorted(a_to_i[c.alias] for c in room.lead_cards)
    base_voids_m = [0, 0, 0, 0]
    for s_i in range(4):
        m = 0
        for e_i in ctx["hard_voids"][s_i]:
            m |= 1 << e_i
        base_voids_m[s_i] = m

    # Precompute remaining card counts (unseen + my_hand) & top order in each effective suit!
    unseen = v1._sj_unseen_pool(room, seat)
    base_rem_cnt = [0] * 54
    for al, cnt in unseen.items():
        base_rem_cnt[a_to_i[al]] += cnt
    for c in hand:
        base_rem_cnt[a_to_i[c.alias]] += 1
    base_top_ord = [-1] * 5
    for ai in range(54):
        if base_rem_cnt[ai] > 0:
            es_i = a_es[ai]
            if a_ord[ai] > base_top_ord[es_i]:
                base_top_ord[es_i] = a_ord[ai]

    root_move_lists = [sorted(a_to_i[c.alias] for c in cs) for cs in roots]
    root_sigs = [v1._sj_signal_bonus(room, seat, cs) / 100.0 for cs in roots]
    n_roots = len(root_move_lists)
    dealer_team = team_of(room.dealer)
    i_am_defender = (seat & 1) != dealer_team
    base_def_score = room.defender_score
    threshold = room.config.score_threshold
    step = room.config.score_step
    es_str_table = v4._INT_TO_ES_STR

    rng = random.Random((room.frame_id * 1013) ^ (room.turn_seq * 131) ^ (seat * 37) ^ (len(hand) * 7))

    # Active move indices for Successive Halving (all evaluated on the EXACT SAME shared worlds!)
    active = list(range(n_roots))
    sum_scores = [0.0] * n_roots
    worlds_done = [0] * n_roots
    worlds_cap = max_iters // max(1, min(4, n_roots)) if max_iters is not None else 10**9
    budget_total = max(0.05, float(time_budget_s))
    start_t = time.perf_counter()
    # Successive halving checkpoints: after 10 worlds keep top 55%, after 22 worlds keep top 4 (if time remains)
    halved_1 = False
    halved_2 = False
    w_count = 0

    while w_count < worlds_cap:
        if w_count >= 4 and time.perf_counter() >= deadline:
            break
        try:
            hands_0, kitty_0 = v4._sample_world_fast_i(ctx, plan_i, checks_i, aliases, rng, ts, tr, a_es)
        except ValueError:
            break
        k_pts = 0
        for ai in kitty_0:
            k_pts += a_pts[ai]

        # Evaluate EVERY active move on this EXACT SAME world (Common Random Numbers!)
        aborted_mid_world = False
        world_vals: List[Tuple[int, float]] = []
        for idx in active:
            if w_count >= 4 and time.perf_counter() >= deadline:
                aborted_mid_world = True
                break
            sc = _simulate_from_root(
                hands_0, kitty_0, k_pts, root_move_lists[idx],
                base_trick_i, base_lead_i, base_voids_m, base_def_score,
                seat, dealer_team, i_am_defender, threshold, step,
                base_rem_cnt, base_top_ord,
                a_es, a_ord, a_pts, a_is_j, a_is_a, ts, tr, aliases, es_str_table,
            )
            world_vals.append((idx, sc))
        if aborted_mid_world:
            # Discard incomplete world so every active move stays perfectly paired!
            break
        for idx, sc in world_vals:
            sum_scores[idx] += sc
            worlds_done[idx] += 1
        w_count += 1

        elapsed = time.perf_counter() - start_t
        if not halved_1 and len(active) > 4 and (w_count >= 10 or elapsed >= 0.35 * budget_total) and w_count >= 5:
            active.sort(key=lambda i: (sum_scores[i] / worlds_done[i]) + root_sigs[i] * 0.5, reverse=True)
            keep = max(4, math.ceil(len(active) * 0.55))
            active = active[:keep]
            halved_1 = True
        elif not halved_2 and len(active) > 3 and (w_count >= 24 or elapsed >= 0.65 * budget_total) and w_count >= 10:
            active.sort(key=lambda i: (sum_scores[i] / worlds_done[i]) + root_sigs[i] * 0.5, reverse=True)
            active = active[:3]
            halved_2 = True

    done_active = [i for i in active if worlds_done[i] > 0]
    if not done_active:
        return fallback
    best_i = max(done_active, key=lambda i: (sum_scores[i] / worlds_done[i]) + root_sigs[i] * 0.5)
    return [c.card_id for c in roots[best_i]]
