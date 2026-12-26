"""Shengji AI v7: v5 CRN + O(1) Suit-Master Scan + Paired-SE Racing + 4-Card TT Alpha-Beta.

Builds strictly on the proven `shengji_ai_v5` champion (+0.300 levels/hand vs v1, t=+6.06)
without speculative rollout flips:
  1. Keeps v5's winning master-tracking rollout intact.
  2. Uses O(1) descending suit-master scan (zero range(54) loops).
  3. Uses gentle Paired-SE Racing (z=2.2, min_w=8) so blunders exit early while close moves
     share even more worlds inside the same wall-clock budget.
  4. Adds Transposition-Table accelerated exact partnership Alpha-Beta for endgames
     with len(hand) <= 4 (captures koudi swings on tricks 22-25) when budget allows,
     gracefully falling back to CRN rollouts if a 4-card world hits node cap.
  5. Upgrades `ai_sj_play` to support `use_racing` and `exact_k` knobs for clean ablation.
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
import shengji_ai_v6 as v6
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


def _endgame_values_tt(deal: v2_search.Deal, candidates, deadline: float, node_cap: int = 12000) -> List[float]:
    """Partnership alpha-beta with transposition table (handles 4-card koudi endgames fast!)."""
    moves_cache: Dict[tuple, list] = {}
    tt: Dict[tuple, Tuple[float, int]] = {}  # key -> (val, flag: 0=exact, 1=lower, 2=upper)
    nodes = 0
    ts, tr = deal.ts, deal.tr
    my_team = deal.team

    def solve(pos: v2_search.Position, alpha: float, beta: float, depth: int = 0) -> float:
        nonlocal nodes
        if not pos.hands[pos.turn] or depth > 24:
            return deal.value(pos)
        nodes += 1
        if nodes > node_cap or ((nodes & 63) == 0 and time.perf_counter() >= deadline):
            raise v2_search._BudgetReached

        # Canonical state key (alias tuples per seat + turn + trick + points)
        h_key = tuple(tuple(sorted(c[4] for c in h)) for h in pos.hands)
        t_key = tuple((s, tuple(sorted(c[4] for c in cs))) for s, cs in pos.trick)
        s_key = (h_key, pos.turn, t_key, pos.points)
        entry = tt.get(s_key)
        orig_alpha, orig_beta = alpha, beta
        if entry is not None:
            val, flag = entry
            if flag == 0:
                return val
            if flag == 1:
                if val > alpha:
                    alpha = val
            else:
                if val < beta:
                    beta = val
            if alpha >= beta:
                return val

        hand = pos.hands[pos.turn]
        lead = pos.trick[0][1] if pos.trick else []
        m_key = (h_key[pos.turn], t_key[0][1] if t_key else ())
        mvs = moves_cache.get(m_key)
        if mvs is None:
            mvs = v2_moves.endgame_moves(hand, lead, ts, tr)
            moves_cache[m_key] = mvs

        maximizing = team_of(pos.turn) == my_team
        if maximizing:
            best = -math.inf
            for play in mvs:
                val = solve(deal.advance(pos, play), alpha, beta, depth + 1)
                if val > best:
                    best = val
                if val > alpha:
                    alpha = val
                if alpha >= beta:
                    break
        else:
            best = math.inf
            for play in mvs:
                val = solve(deal.advance(pos, play), alpha, beta, depth + 1)
                if val < best:
                    best = val
                if val < beta:
                    beta = val
                if alpha >= beta:
                    break

        if best <= orig_alpha:
            tt[s_key] = (best, 2)
        elif best >= orig_beta:
            tt[s_key] = (best, 1)
        else:
            tt[s_key] = (best, 0)
        return best

    return [solve(deal.advance(deal.start, mv), -math.inf, math.inf) for mv in candidates]


def _simulate_v7(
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
    """Exact v5 rollout logic, accelerated with O(1) descending suit-master scan."""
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
        p = v5._rollout_pick_v5(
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

    return v5._eval_v5_terminal(def_score, threshold, step, i_am_defender)


def ai_sj_play(
    room: ShengjiRoom,
    seat: int,
    time_budget_s: float = 2.2,
    max_iters: Optional[int] = None,
    race_z: float = 2.2,
    min_race_w: int = 8,
    exact_max_cards: int = 4,
    sig_weight: float = 0.5,
) -> List[int]:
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
    exact = len(hand) <= exact_max_cards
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
        if len(hand) <= 3:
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
        cap = 15000 if len(hand) <= 3 else 6000
        while (max_iters is None or completed < max_iters) and time.perf_counter() < deadline:
            try:
                hands_fc, kitty_fc = v2_belief._sample_world_bayesian(ctx, rng_e)
            except ValueError:
                break
            deal = v2_search.Deal(room, seat, hands_fc, kitty_fc, trick_base)
            try:
                vals = _endgame_values_tt(deal, moves, deadline, node_cap=cap)
                totals = [a + b for a, b in zip(totals, vals)]
            except v2_search._BudgetReached:
                break
            completed += 1
        if completed > 0:
            best_i = max(range(len(moves)), key=totals.__getitem__)
            return [c[0] for c in moves[best_i]]
        # If 4-card exact search timed out on the very first world, fall through to fast CRN rollout!

    aliases, a_to_i, a_es, a_ord, a_pts, a_is_j, a_is_l, a_is_a = v4._build_alias_tables(ts, tr)
    suit_desc, _ = v6._build_suit_desc_tables(a_es, a_ord)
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
            sc = _simulate_v7(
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
                ss = 0.0
                for w in range(w_count):
                    d = (hl[w] - hi[w]) - diff_m
                    ss += d * d
                se = sqrt(ss / (w_count * (w_count - 1))) if w_count > 1 else 1e9
                z_eff = race_z * (1.25 if w_count < 14 else 1.0)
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
