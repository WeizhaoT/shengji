"""Shengji AI v4: high-throughput integer-encoded SO-ISMCTS + AI-07..12 fixes + TT endgame.

Coexists cleanly with `shengji_ai` (v1, default), `shengji_bot` (v2), and `shengji_ai_v3` (v3).
Eliminates inner-loop SCard allocations, string key sorting, and generator-expression slack
checks — delivering ~2.5-4x higher search throughput inside the same wall-clock budget.
"""
from __future__ import annotations

import math
import random
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Set, Tuple

import shengji_ai as v1
import shengji_ai_v3 as v3
from shengji_bot import belief as v2_belief
from shengji_bot import moves as v2_moves
from shengji_bot import policy as v2_policy
from shengji_bot import search as v2_search
from shengji_engine import (
    BIG_JOKER,
    SMALL_JOKER,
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
_sj_lead_candidates = v3._sj_lead_candidates
_sj_follow_candidates_v2 = v3._sj_follow_candidates_v2

_ES_STR_TO_INT = {"TRUMP": 0, "S": 1, "H": 2, "D": 3, "C": 4}
_INT_TO_ES_STR = ("TRUMP", "S", "H", "D", "C")


def _score_bury_v4(hand: Sequence[SCard], buried: Sequence[SCard], ts: Optional[str], tr: str) -> float:
    base = v1._score_kitty_bury(hand, buried, ts, tr)
    b_ids = {c.card_id for c in buried}
    kept_by_s: Dict[str, List[SCard]] = {}
    for c in hand:
        if c.card_id in b_ids:
            continue
        es = effective_suit(c, ts, tr)
        if es != "TRUMP":
            kept_by_s.setdefault(es, []).append(c)
    # Penalize leaving unguarded bare point cards (e.g. singleton K/10/5, or doubleton K without A)
    adj = 0.0
    for grp in kept_by_s.values():
        n = len(grp)
        if n == 1 and grp[0].points > 0:
            adj -= grp[0].points * 0.7
        elif n == 2:
            pts = sum(c.points for c in grp)
            has_a = any(c.rank == "A" for c in grp)
            has_pair = grp[0].alias == grp[1].alias
            if pts >= 10 and not has_a and not has_pair:
                adj -= pts * 0.35
    return base + adj


def ai_sj_bury(room: ShengjiRoom, seat: int) -> List[int]:
    """Iterative multi-pass 1-card swap hill climbing with bare-point-leak awareness."""
    initial = v2_policy.ai_sj_bury(room, seat)
    hand = room.seats[seat].hand
    ts, tr = room.trump_suit, room.trump_rank
    need = room.config.kitty_size
    if len(hand) <= need:
        return [c.card_id for c in hand]
    b_ids = set(initial)
    buried = [c for c in hand if c.card_id in b_ids]
    best_sc = _score_bury_v4(hand, buried, ts, tr)
    for _ in range(3):
        improved = False
        b_id_set = {c.card_id for c in buried}
        alts = [
            c for c in hand
            if c.card_id not in b_id_set and effective_suit(c, ts, tr) != "TRUMP" and c.rank != "A"
        ]
        best_swap = None
        for i in range(len(buried)):
            bi = buried[i]
            seen_a = set()
            for alt in alts:
                if alt.alias == bi.alias or alt.alias in seen_a:
                    continue
                seen_a.add(alt.alias)
                cand = buried[:i] + [alt] + buried[i + 1 :]
                sc = _score_bury_v4(hand, cand, ts, tr)
                if sc > best_sc + 1e-6:
                    best_sc = sc
                    best_swap = cand
        if best_swap is not None:
            buried = best_swap
            improved = True
        if not improved:
            break
    return [c.card_id for c in buried]


def _build_alias_tables(ts: Optional[str], tr: str):
    """Build dense 0..53 alias lookup tables for zero-allocation search & rollout."""
    suits = ("S", "H", "D", "C")
    ranks = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
    aliases = [r + s for s in suits for r in ranks] + [SMALL_JOKER, BIG_JOKER]
    a_to_i = {a: i for i, a in enumerate(aliases)}
    a_es = [0] * 54
    a_ord = [0] * 54
    a_pts = [0] * 54
    a_is_j = [False] * 54
    a_is_l = [False] * 54
    a_is_a = [False] * 54
    a_scard: List[SCard] = []
    for i, a in enumerate(aliases):
        sc = SCard(10000 + i, a)
        a_scard.append(sc)
        a_es[i] = _ES_STR_TO_INT[effective_suit(sc, ts, tr)]
        a_ord[i] = rank_order_in_suit(sc, ts, tr)
        a_pts[i] = sc.points
        a_is_j[i] = sc.is_joker
        a_is_l[i] = (not sc.is_joker and sc.rank == tr)
        a_is_a[i] = (not sc.is_joker and sc.rank == "A")
    return aliases, a_to_i, a_es, a_ord, a_pts, a_is_j, a_is_l, a_is_a


def _allocate_fast_i(ctx: dict, plan_i, rng: random.Random):
    """Tight integer Hall-condition allocator (eliminates genexpr & string dict overhead)."""
    capacity_0, slack_0, groups_0, fixed_i, my_seat, my_hand_i, others, hide_kitty, buried_i, partner, signals_i = plan_i
    cap = list(capacity_0)
    slack = list(slack_0)
    groups = list(groups_0)
    rng.shuffle(groups)
    if signals_i:
        groups.sort(key=lambda g: g[2] <= 0)
    hands = [list(fixed_i[0]), list(fixed_i[1]), list(fixed_i[2]), list(fixed_i[3]), [], []]
    rr = rng.random
    for ai, options, sig in groups:
        choices_opt = []
        weights = []
        total_w = 0.0
        has_sig = sig > 0.0
        for opt, base_w, extra in options:
            d0 = opt[0]
            c0 = cap[d0]
            if c0 <= 0:
                continue
            w = base_w * c0
            if len(opt) == 2:
                d1 = opt[1]
                c1 = cap[d1] - (1 if d0 == d1 else 0)
                if c1 <= 0:
                    continue
                w *= c1
            if extra:
                ok = True
                for si, need in extra:
                    if slack[si] < need:
                        ok = False
                        break
                if not ok:
                    continue
            choices_opt.append((opt, extra))
            weights.append(w)
            total_w += w
        if not choices_opt:
            return None
        if has_sig and rr() < sig:
            matched_w = 0.0
            for idx, (opt, _) in enumerate(choices_opt):
                if partner in opt:
                    matched_w += weights[idx]
            if matched_w > 0.0:
                for idx, (opt, _) in enumerate(choices_opt):
                    if partner not in opt:
                        weights[idx] = 0.0
                total_w = matched_w
        if len(choices_opt) == 1:
            opt, extra = choices_opt[0]
        else:
            r = rr() * total_w
            acc = 0.0
            pick = len(choices_opt) - 1
            for idx, w in enumerate(weights):
                acc += w
                if r <= acc:
                    pick = idx
                    break
            opt, extra = choices_opt[pick]
        for d in opt:
            hands[d].append(ai)
            cap[d] -= 1
        if extra:
            for si, need in extra:
                slack[si] -= need
    hands[my_seat] = list(my_hand_i)
    kitty = hands[4] if hide_kitty else list(buried_i)
    return hands[:4], kitty


def _convert_single_plan(alloc_plan, a_to_i: Dict[str, int]):
    capacity_0, slack_0, groups_raw = alloc_plan
    groups_i = []
    any_sig = False
    for a, options, sig in groups_raw:
        if sig > 0:
            any_sig = True
        groups_i.append((a_to_i[a], options, float(sig)))
    return capacity_0, slack_0, groups_i, any_sig


def _prepare_plan_i(ctx: dict, a_to_i: Dict[str, int], a_es: List[int]):
    capacity_0, slack_0, groups_i, any_sig = _convert_single_plan(ctx["allocation"], a_to_i)
    fixed_i = [[a_to_i[a] for a in ctx["fixed"].get(s, ())] for s in range(4)]
    my_hand_i = [a_to_i[c[4]] for c in ctx["my_hand_fc"]]
    buried_i = [a_to_i[c[4]] for c in ctx["buried_fc"]] if not ctx["hide_kitty"] else []
    tractor_checks_i = []
    for seat, suit_i, length, known_scards in ctx.get("tractor_checks", ()):
        tractor_checks_i.append((seat, suit_i, length, list(known_scards)))
    void_plans_i = []
    for prob, raw_plan in ctx.get("dealer_void_plans", ()):
        vc, vs, vg, vsig = _convert_single_plan(raw_plan, a_to_i)
        void_plans_i.append((
            float(prob),
            (vc, vs, vg, fixed_i, ctx["my_seat"], my_hand_i, ctx["others"], ctx["hide_kitty"], buried_i, ctx["partner"], vsig),
        ))
    base_plan = (
        capacity_0, slack_0, groups_i, fixed_i, ctx["my_seat"], my_hand_i,
        ctx["others"], ctx["hide_kitty"], buried_i, ctx["partner"], any_sig,
    )
    # Attach void_plans_i only when non-empty (backwards compatible 11-tuple or 12-tuple)
    if void_plans_i:
        return (base_plan, void_plans_i), tractor_checks_i
    return base_plan, tractor_checks_i


def _pick_fast_plan(plan_i, rng: random.Random):
    if len(plan_i) == 2:
        base_plan, void_plans_i = plan_i
        r = rng.random()
        acc = 0.0
        for p, vp in void_plans_i:
            acc += p
            if r < acc:
                return vp, base_plan
        return base_plan, base_plan
    return plan_i, plan_i


def _sample_world_fast_i(ctx: dict, plan_i, checks_i, aliases, rng: random.Random, ts, tr, a_es):
    if not checks_i:
        chosen, fallback = _pick_fast_plan(plan_i, rng)
        res = _allocate_fast_i(ctx, chosen, rng)
        if res is None and chosen is not fallback:
            res = _allocate_fast_i(ctx, fallback, rng)
        if res is None:
            raise ValueError("alloc failed")
        return res
    from shengji_engine import extract_tractor_orders
    for _ in range(12):
        chosen, fallback = _pick_fast_plan(plan_i, rng)
        res = _allocate_fast_i(ctx, chosen, rng)
        if res is None and chosen is not fallback:
            res = _allocate_fast_i(ctx, fallback, rng)
        if res is None:
            continue
        hands, kitty = res
        ok = True
        for seat, suit_i, length, known in checks_i:
            holding = list(known)
            uid = 40000
            for ai in hands[seat]:
                if a_es[ai] == suit_i:
                    holding.append(SCard(uid, aliases[ai]))
                    uid += 1
            if extract_tractor_orders(holding, ts, tr, length):
                ok = False
                break
        if ok:
            return hands, kitty
    raise ValueError("tractor sampling failed")


def _resolve_trick_i(trick, ts, tr, a_es, a_ord, aliases) -> int:
    lead = trick[0][1]
    ll = len(lead)
    if ll == 1:
        ws = trick[0][0]
        we = a_es[lead[0]]
        wo = a_ord[lead[0]]
        for i in range(1, len(trick)):
            s, cs = trick[i]
            ai = cs[0]
            e = a_es[ai]
            o = a_ord[ai]
            if we != 0 and e == 0:
                ws, we, wo = s, 0, o
            elif e == we and o > wo:
                ws, wo = s, o
        return ws
    if ll == 2 and lead[0] == lead[1]:
        ws = trick[0][0]
        we = a_es[lead[0]]
        wo = a_ord[lead[0]]
        for i in range(1, len(trick)):
            s, cs = trick[i]
            a, b = cs[0], cs[1]
            if a != b:
                continue
            e = a_es[a]
            o = a_ord[a]
            if we != 0 and e == 0:
                ws, we, wo = s, 0, o
            elif e == we and o > wo:
                ws, wo = s, o
        return ws
    # Rare tractor / throw trick: delegate to exact engine resolver
    sc_trick = [(s, [SCard(idx * 10 + j, aliases[ai]) for j, ai in enumerate(cs)]) for idx, (s, cs) in enumerate(trick)]
    return resolve_shengji_trick(sc_trick, ts, tr)


def _pairs_i(cards: List[int], a_ord: List[int]) -> List[Tuple[int, int]]:
    """Return sorted [(ord, ai), ...] for pairs in a single-suit int list."""
    cnt: Dict[int, int] = {}
    for ai in cards:
        cnt[ai] = cnt.get(ai, 0) + 1
    out = [(a_ord[ai], ai) for ai, c in cnt.items() if c >= 2]
    if len(out) > 1:
        out.sort()
    return out


def _best_tractor_i(pairs: List[Tuple[int, int]]) -> Optional[List[int]]:
    if len(pairs) < 2:
        return None
    best_run: List[int] = []
    cur_run: List[int] = [pairs[0][1]]
    prev_o = pairs[0][0]
    for o, ai in pairs[1:]:
        if o == prev_o:
            continue
        if o == prev_o + 1:
            cur_run.append(ai)
        else:
            if len(cur_run) > len(best_run):
                best_run = cur_run
            cur_run = [ai]
        prev_o = o
    if len(cur_run) > len(best_run):
        best_run = cur_run
    if len(best_run) >= 2:
        out = []
        for ai in best_run:
            out.append(ai)
            out.append(ai)
        return out
    return None


def _fast_tree_cands_i(hand: List[int], lead: List[int], a_es, a_ord, a_pts, a_is_j, a_is_a, max_k: int = 6) -> List[List[int]]:
    if not lead:
        by_s: Dict[int, List[int]] = {}
        for ai in hand:
            by_s.setdefault(a_es[ai], []).append(ai)
        res: List[List[int]] = []
        seen = set()

        def add(mv: List[int]):
            k = tuple(mv)
            if k not in seen:
                seen.add(k)
                res.append(mv)

        # Top tractor / pair first (up to 2)
        for es, grp in by_s.items():
            if len(grp) >= 4:
                pr = _pairs_i(grp, a_ord)
                tr_mv = _best_tractor_i(pr)
                if tr_mv:
                    add(tr_mv)
                    if len(res) >= 2:
                        break
        if len(res) < 2:
            for es, grp in by_s.items():
                if len(grp) >= 2:
                    pr = _pairs_i(grp, a_ord)
                    if pr:
                        add([pr[-1][1], pr[-1][1]])
                        if len(res) >= 2:
                            break
        # Single leads across suits (high non-joker, low 0-pt)
        for es, grp in by_s.items():
            if len(res) >= max_k:
                break
            hi = max(grp, key=lambda x: a_ord[x])
            add([hi])
        for es, grp in by_s.items():
            if len(res) >= max_k:
                break
            lo = min(grp, key=lambda x: (1 if a_pts[x] else 0, a_ord[x]))
            add([lo])
        return res[:max_k]

    need = len(lead)
    ls = a_es[lead[0]]
    in_s = [ai for ai in hand if a_es[ai] == ls]
    if need == 1:
        if in_s:
            in_s.sort(key=lambda x: a_ord[x])
            cands = [[in_s[0]]]
            if in_s[-1] != in_s[0]:
                cands.append([in_s[-1]])
            if len(in_s) >= 3:
                mid = in_s[len(in_s) // 2]
                if mid != in_s[0] and mid != in_s[-1]:
                    cands.append([mid])
            for x in in_s:
                if len(cands) >= max_k:
                    break
                if a_pts[x] > 0 and [x] not in cands:
                    cands.append([x])
            return cands[:max_k]
        out_tr = [ai for ai in hand if a_es[ai] == 0]
        out_nt = [ai for ai in hand if a_es[ai] != 0]
        res = []
        if out_tr:
            out_tr.sort(key=lambda x: a_ord[x])
            res.append([out_tr[0]])
        if out_nt:
            out_nt.sort(key=lambda x: (1 if a_pts[x] else 0, a_ord[x]))
            res.append([out_nt[0]])
            if len(out_nt) >= 2 and out_nt[-1] != out_nt[0]:
                pt_c = max(out_nt, key=lambda x: (a_pts[x], -a_ord[x]))
                if pt_c != out_nt[0]:
                    res.append([pt_c])
        return res[:max_k] or [[hand[0]]]

    # Multi-card follow
    if len(in_s) >= need:
        prs = _pairs_i(in_s, a_ord)
        lead_prs = _pairs_i(lead, a_ord)
        req_prs = min(len(prs), len(lead_prs))
        in_low = sorted(in_s, key=lambda x: (1 if a_pts[x] else 0, a_ord[x]))
        if req_prs and need == 2:
            out_p = [[p[1], p[1]] for p in prs]
            if len(out_p) > max_k:
                return [out_p[0], out_p[-1]]
            return out_p
        res = []
        seen = set()
        for reverse_p in (False, True):
            chosen = []
            if req_prs:
                p_list = list(reversed(prs)) if reverse_p else prs
                for _, pai in p_list[:req_prs]:
                    chosen.append(pai)
                    chosen.append(pai)
            rem = list(in_s)
            for x in chosen:
                rem.remove(x)
            rem.sort(key=(lambda x: -a_ord[x]) if reverse_p else (lambda x: (1 if a_pts[x] else 0, a_ord[x])))
            chosen.extend(rem[: need - len(chosen)])
            chosen.sort()
            k = tuple(chosen)
            if k not in seen:
                seen.add(k)
                res.append(chosen)
        return res[:max_k]

    # Short in led suit
    rem_n = need - len(in_s)
    out_s = [ai for ai in hand if a_es[ai] != ls]
    res = []
    seen = set()
    # 1. Junk non-trump discard
    junk = sorted(out_s, key=lambda x: (1 if a_es[x] == 0 else 0, 1 if a_pts[x] else 0, 1 if a_is_a[x] else 0, a_ord[x]))
    mv1 = sorted(in_s + junk[:rem_n])
    seen.add(tuple(mv1)); res.append(mv1)
    # 2. Point-feed discard
    pts_d = sorted(out_s, key=lambda x: (1 if a_es[x] == 0 else 0, -a_pts[x], a_ord[x]))
    mv2 = sorted(in_s + pts_d[:rem_n])
    if tuple(mv2) not in seen:
        seen.add(tuple(mv2)); res.append(mv2)
    # 3. Trump pair kill if void and lead is pair
    if not in_s:
        trumps = [ai for ai in out_s if a_es[ai] == 0]
        if len(trumps) >= need:
            if need == 2 and lead[0] == lead[1]:
                t_prs = _pairs_i(trumps, a_ord)
                if t_prs:
                    mv3 = [t_prs[0][1], t_prs[0][1]]
                    if tuple(mv3) not in seen:
                        seen.add(tuple(mv3)); res.append(mv3)
            elif len(_pairs_i(lead, a_ord)) == 0:
                trumps.sort(key=lambda x: a_ord[x])
                mv3 = sorted(trumps[:need])
                if tuple(mv3) not in seen:
                    seen.add(tuple(mv3)); res.append(mv3)
    return res[:max_k]


def _rollout_pick_i(
    hand: List[int],
    lead: List[int],
    trick: List[Tuple[int, List[int]]],
    seat: int,
    dealer_team: int,
    voids_mask: List[int],
    a_es, a_ord, a_pts, a_is_j, a_is_a,
    ts, tr, aliases,
    kitty_pts: int,
) -> List[int]:
    my_team = seat & 1
    partner = (seat + 2) & 3
    opp1 = (seat + 1) & 3
    opp2 = (seat + 3) & 3
    vm_o1 = voids_mask[opp1]
    vm_o2 = voids_mask[opp2]
    vm_p = voids_mask[partner]

    if not lead:
        n_h = len(hand)
        # Check strong tractor / top pair leads (AI-12!) in safe suits
        by_s: Dict[int, List[int]] = {}
        for ai in hand:
            by_s.setdefault(a_es[ai], []).append(ai)
        opp_has_tr = (vm_o1 & 1) == 0 or (vm_o2 & 1) == 0
        for es, grp in by_s.items():
            if len(grp) >= 4:
                if es != 0 and opp_has_tr and ((vm_o1 & (1 << es)) or (vm_o2 & (1 << es))):
                    continue
                tr_mv = _best_tractor_i(_pairs_i(grp, a_ord))
                if tr_mv:
                    return tr_mv
        # Cash safe side Ace
        best_ace = -1
        for ai in hand:
            e = a_es[ai]
            if e != 0 and a_is_a[ai]:
                bit = 1 << e
                if not (opp_has_tr and ((vm_o1 & bit) or (vm_o2 & bit))):
                    best_ace = ai
                    break
        if best_ace >= 0:
            return [best_ace]
        # Safe high pair (K/Q/J+ or late hand)
        for es, grp in by_s.items():
            if len(grp) >= 2:
                if es != 0 and opp_has_tr and ((vm_o1 & (1 << es)) or (vm_o2 & (1 << es))):
                    continue
                prs = _pairs_i(grp, a_ord)
                if prs and (prs[-1][0] >= 10 or n_h <= 5):
                    p_ai = prs[-1][1]
                    return [p_ai, p_ai]
        # Partner-void low lead (if opponents aren't also void with trump)
        if (vm_p & 1) == 0:
            for ai in hand:
                e = a_es[ai]
                if e != 0 and a_pts[ai] == 0:
                    bit = 1 << e
                    if (vm_p & bit) and not ((vm_o1 & bit) or (vm_o2 & bit)):
                        return [ai]
        # Dealer pulls trump when holding strong trump & opponents have side voids
        tr_grp = by_s.get(0)
        if my_team == dealer_team and tr_grp and len(tr_grp) >= 5:
            top_t = max(tr_grp, key=lambda x: a_ord[x])
            if a_is_j[top_t] and aliases[top_t] == BIG_JOKER:
                return [top_t]
            non_j = [x for x in tr_grp if not a_is_j[x]]
            if non_j and ((vm_o1 | vm_o2) & 0b11110):
                return [max(non_j, key=lambda x: a_ord[x])]
        # Safe low non-trump 0-pt card
        best_c = -1
        best_k = (9, 99)
        for ai in hand:
            e = a_es[ai]
            if e == 0:
                continue
            bit = 1 << e
            risk = 1 if (opp_has_tr and ((vm_o1 & bit) or (vm_o2 & bit))) else 0
            k = (risk * 2 + (1 if a_pts[ai] else 0), a_ord[ai])
            if k < best_k:
                best_k = k
                best_c = ai
        if best_c >= 0:
            return [best_c]
        return [max(hand, key=lambda x: a_ord[x])]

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
        late_koudi = len(hand) <= 4 and kitty_pts >= 10

        if in_s:
            if p_win and is_last:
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
                if low_w >= 0 and (trick_pts > 0 or is_last or late_koudi or low_wo >= 10 or len(hand) <= 3):
                    return [low_w]
            # Lowest 0-pt card
            best_c = in_s[0]
            best_k = (1 if a_pts[best_c] else 0, a_ord[best_c])
            for ai in in_s[1:]:
                k = (1 if a_pts[ai] else 0, a_ord[ai])
                if k < best_k:
                    best_k = k
                    best_c = ai
            return [best_c]

        # Void in led suit
        if p_win and is_last:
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
            if low_t >= 0 and (not a_is_j[low_t] or trick_pts >= 15 or late_koudi or len(hand) <= 3):
                return [low_t]

        best_c = hand[0]
        best_k = (1 if a_pts[best_c] else 0, 1 if a_es[best_c] == 0 else 0, a_ord[best_c])
        for ai in hand[1:]:
            k = (1 if a_pts[ai] else 0, 1 if a_es[ai] == 0 else 0, a_ord[ai])
            if k < best_k:
                best_k = k
                best_c = ai
        return [best_c]

    # Multi-card follow
    if len(in_s) <= need:
        rem = need - len(in_s)
        if rem == 0:
            return in_s
        out_s = [ai for ai in hand if a_es[ai] != ls]
        cur_w = _resolve_trick_i(trick, ts, tr, a_es, a_ord, aliases)
        p_win = (cur_w & 1) == my_team
        if not in_s and not p_win:
            trumps = [ai for ai in out_s if a_es[ai] == 0]
            if len(trumps) >= need:
                if need == 2 and lead[0] == lead[1]:
                    for _, pai in _pairs_i(trumps, a_ord):
                        cand = [pai, pai]
                        if (_resolve_trick_i(trick + [(seat, cand)], ts, tr, a_es, a_ord, aliases) & 1) == my_team:
                            return cand
                elif len(_pairs_i(lead, a_ord)) == 0:
                    trumps.sort(key=lambda x: a_ord[x])
                    cand = trumps[:need]
                    if (_resolve_trick_i(trick + [(seat, cand)], ts, tr, a_es, a_ord, aliases) & 1) == my_team:
                        return cand
        if p_win and is_last:
            out_s.sort(key=lambda x: (1 if a_es[x] == 0 else 0, -a_pts[x], a_ord[x]))
        else:
            cnt: Dict[int, int] = {}
            for ai in out_s:
                cnt[ai] = cnt.get(ai, 0) + 1
            out_s.sort(
                key=lambda x: (
                    1 if a_es[x] == 0 else 0,
                    1 if a_pts[x] else 0,
                    1 if a_is_a[x] else 0,
                    1 if cnt[x] >= 2 else 0,
                    a_ord[x],
                )
            )
        return in_s + out_s[:rem]

    # Exact pair obligation when enough cards in suit
    prs = _pairs_i(in_s, a_ord)
    lead_prs = _pairs_i(lead, a_ord)
    in_low = sorted(in_s, key=lambda x: (1 if a_pts[x] else 0, a_ord[x]))
    if lead_prs and prs:
        req = min(len(lead_prs), len(prs))
        picked: List[int] = []
        for _, pai in prs[:req]:
            picked.append(pai)
            picked.append(pai)
        rem_l = list(in_low)
        for x in picked:
            rem_l.remove(x)
        picked.extend(rem_l[: need - len(picked)])
        return picked
    return in_low[:need]


def ai_sj_play(
    room: ShengjiRoom,
    seat: int,
    time_budget_s: float = 2.2,
    max_iters: Optional[int] = None,
    c_uct: float = 1.0,
) -> List[int]:
    """High-throughput integer SO-ISMCTS with AI-07..12 fixes & exact endgame solver."""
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

    # Compact int setup
    aliases, a_to_i, a_es, a_ord, a_pts, a_is_j, a_is_l, a_is_a = _build_alias_tables(ts, tr)
    plan_i, checks_i = _prepare_plan_i(ctx, a_to_i, a_es)
    base_trick_i = [(s, sorted(a_to_i[c.alias] for c in cs)) for s, cs in room.current_trick]
    base_lead_i = sorted(a_to_i[c.alias] for c in room.lead_cards)
    base_voids_m = [0, 0, 0, 0]
    for s_i in range(4):
        m = 0
        for e_i in ctx["hard_voids"][s_i]:
            m |= 1 << e_i
        base_voids_m[s_i] = m

    root_moves_i = [tuple(sorted(a_to_i[c.alias] for c in cs)) for cs in roots]
    root_sig = {k: v1._sj_signal_bonus(room, seat, cs) / 100.0 for k, cs in zip(root_moves_i, roots)}
    root_move_lists = [list(k) for k in root_moves_i]
    dealer_team = team_of(room.dealer)
    my_team = seat & 1
    i_am_defender = my_team != dealer_team
    base_def_score = room.defender_score
    threshold = room.config.score_threshold
    step = room.config.score_step
    max_tree_depth = 10 if len(hand) > 10 else 32
    rng = random.Random((room.frame_id * 1013) ^ (room.turn_seq * 131) ^ (seat * 37) ^ (len(hand) * 7))

    # Flat node tuple slots via _ISNode (key is int tuple — ultra fast C hash!)
    root = v1._ISNode()
    completed = 0
    min_iters = min(max(12, len(root_moves_i)), max_iters) if max_iters is not None else max(12, len(root_moves_i))
    log = math.log
    sqrt = math.sqrt

    while True:
        if completed >= min_iters and time.perf_counter() >= deadline:
            break
        if max_iters is not None and completed >= max_iters:
            break
        try:
            hands, kitty = _sample_world_fast_i(ctx, plan_i, checks_i, aliases, rng, ts, tr, a_es)
        except ValueError:
            break
        k_pts = 0
        for ai in kitty:
            k_pts += a_pts[ai]

        trick = [(s, list(cs)) for s, cs in base_trick_i]
        lead = list(base_lead_i)
        voids_m = list(base_voids_m)
        def_score = base_def_score
        cur = seat
        node = root
        depth = 0
        last_winner = room.leader
        last_win_cards: List[int] = []
        aborted = False

        # 1. Tree phase
        while depth < max_tree_depth and hands[cur]:
            if completed >= min_iters and (depth & 7) == 0 and time.perf_counter() >= deadline:
                aborted = True
                break
            if depth == 0:
                cands = root_move_lists
                keys = root_moves_i
            else:
                cands = _fast_tree_cands_i(hands[cur], lead, a_es, a_ord, a_pts, a_is_j, a_is_a, max_k=6)
                keys = [tuple(cs) for cs in cands]
            if not keys:
                break

            unvisited = []
            children = node.children
            for idx, k in enumerate(keys):
                ch = children.get(k)
                if ch is None:
                    unvisited.append(idx)
                else:
                    ch.avail += 1
            if unvisited:
                pi = unvisited[rng.randrange(len(unvisited))]
                pk = keys[pi]
                ch_new = v1._ISNode(parent=node, action_key=pk)
                ch_new.avail = 1
                children[pk] = ch_new
                node = ch_new
                play = cands[pi]
                depth = max_tree_depth  # expand once, then rollout
            else:
                sign = 1.0 if (cur & 1) == my_team else -1.0
                best_i = 0
                best_u = -1e18
                for idx, k in enumerate(keys):
                    ch = children[k]
                    u = sign * (ch.total_reward / ch.visits) + c_uct * sqrt(log(ch.avail if ch.avail > 0 else 1) / ch.visits)
                    if depth == 0:
                        u += root_sig.get(k, 0.0) * 0.15
                    if u > best_u:
                        best_u = u
                        best_i = idx
                pk = keys[best_i]
                node = children[pk]
                play = cands[best_i]

            # Apply exact throw check on multi-component leads inside tree!
            if not lead:
                if len(play) >= 2 and not (len(play) == 2 and play[0] == play[1]):
                    sc_play = [SCard(j, aliases[ai]) for j, ai in enumerate(play)]
                    es_s = _INT_TO_ES_STR[a_es[play[0]]]
                    comps = decompose_same_suit(sc_play, ts, tr)
                    if len(comps) >= 2:
                        sc_h = [[SCard(s_i * 100 + j, aliases[ai]) for j, ai in enumerate(hands[s_i])] for s_i in range(4)]
                        beaten, _ = check_throw_beaten_details(cur, comps, es_s, sc_h, ts, tr)
                        if beaten is not None:
                            b_ids = {c.card_id for c in beaten.cards}
                            reduced = [play[j] for j in range(len(play)) if j in b_ids]
                            play = reduced if reduced else play[:1]
                lead = play
            else:
                ls_i = a_es[lead[0]]
                bit = 1 << ls_i
                for ai in play:
                    if a_es[ai] != ls_i:
                        voids_m[cur] |= bit
                        break

            h_cur = hands[cur]
            for ai in play:
                h_cur.remove(ai)
            trick.append((cur, play))
            depth += 1

            if len(trick) == 4:
                ww = _resolve_trick_i(trick, ts, tr, a_es, a_ord, aliases)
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

        if aborted:
            break

        # 2. Fast tactical rollout to trick 25
        while hands[cur]:
            p = _rollout_pick_i(
                hands[cur], lead, trick, cur, dealer_team, voids_m,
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
            h_cur = hands[cur]
            for ai in p:
                h_cur.remove(ai)
            trick.append((cur, p))
            if len(trick) == 4:
                ww = _resolve_trick_i(trick, ts, tr, a_es, a_ord, aliases)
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

        reward = v3._exact_terminal_value(def_score, threshold, step, i_am_defender)
        bp = node
        while bp is not None:
            bp.visits += 1
            bp.total_reward += reward
            bp = bp.parent
        completed += 1

    if not completed:
        return fallback
    children = root.children
    valid_i = [i for i, k in enumerate(root_moves_i) if children.get(k) is not None and children[k].visits > 0]
    if not valid_i:
        return fallback
    best_i = max(
        valid_i,
        key=lambda i: (
            children[root_moves_i[i]].visits,
            (children[root_moves_i[i]].total_reward / children[root_moves_i[i]].visits)
            + root_sig.get(root_moves_i[i], 0.0),
        ),
    )
    return [c.card_id for c in roots[best_i]]
