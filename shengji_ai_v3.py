"""Shengji AI v3: traditional algorithmic upgrade fixing AI-07..AI-12 on top of SO-ISMCTS.

Coexists cleanly with `shengji_ai` (v1, default) and `shengji_bot` (v2).
Strictly fair: uses only the acting seat's cloned view.

Key improvements over v1:
  - AI-09: Removes hardcoded throw_adj += 8.0*k reward; avoids bundling trump components
           that still have unseen equal-rank copies into iron throws with SJ/BJ.
  - AI-10: Uses ordinary suit cards (no jokers / off-suit level inflation) for calling
           and protects partner's established suit (keeps game-1 opening race).
  - AI-07: Fixes partial-void point-gift leak when 0 < len(zero_nt_out) < rem.
  - AI-08: Collapses redundant losing small trumps so MCTS isn't starved by duplicates.
  - AI-11: Prunes strictly losing high controls (A / level / joker / tied top) on single
           follows when a cheaper point-free unpaired follow exists.
  - AI-12: Enables safe pair/tractor leads & structured tractor follows in rollouts.
  - Endgame: Exact partnership alpha-beta solver when len(hand) <= 3.
  - Bury: 1-card local swap search preserving pairs/tractors and reducing koudi risk.
  - Payoff: Exact Shengji level delta +/- 0.5 bank value + tiny score tie-breaker.
"""
from __future__ import annotations

import math
import random
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Set, Tuple

import shengji_ai as v1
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
    validate_shengji_follow,
)

clone_sj_view_for_ai = v1.clone_sj_view_for_ai
decode_partner_signals = v1.decode_partner_signals
_sj_unseen_pool = v1._sj_unseen_pool
_sj_sample_worlds = v2_belief._sj_sample_worlds
ai_sj_call = v2_policy.ai_sj_call
ai_sj_bury = v2_policy.ai_sj_bury


def _exact_terminal_value(def_score: int, threshold: int, step: int, attacking: bool) -> float:
    if def_score >= threshold:
        levels = (def_score - threshold) // step
        bank = 0.5
    else:
        levels = -3 if def_score == 0 else (-2 if def_score < step else -1)
        bank = -0.5
    # Small smooth score tie-breaker keeps gradients alive inside a level bucket (e.g. 35 vs 0)
    val = levels + bank + (def_score / 400.0) * 0.25
    return val if attacking else -val


def _has_unseen_tie_in_trump_throw(
    lead_cards: Sequence[SCard],
    ts: Optional[str],
    tr: str,
    unseen_counts: Dict[str, int],
) -> bool:
    """True if a multi-component trump throw bundles a non-joker card with an unseen equal copy."""
    if not lead_cards:
        return False
    if effective_suit(lead_cards[0], ts, tr) != "TRUMP":
        return False
    comps = decompose_same_suit(list(lead_cards), ts, tr)
    if len(comps) < 2:
        return False
    has_joker = any(c.is_joker for c in lead_cards)
    if not has_joker:
        return False
    for comp in comps:
        if any(c.is_joker for c in comp.cards):
            continue
        # If any unseen copy shares this component's exact alias, bundling lets the opponent keep the tie as top trump!
        if any(unseen_counts.get(c.alias, 0) > 0 for c in comp.cards):
            return True
    return False


def _sj_lead_candidates(room: ShengjiRoom, seat: int) -> List[List[SCard]]:
    ts, tr = room.trump_suit, room.trump_rank
    unseen = _sj_unseen_pool(room, seat)
    raw = v2_moves._sj_lead_candidates(room, seat)
    filtered: List[List[SCard]] = []
    seen: Set[Tuple[str, ...]] = set()
    for cs in raw:
        if len(cs) >= 2 and _has_unseen_tie_in_trump_throw(cs, ts, tr, unseen):
            continue
        k = tuple(sorted(c.alias for c in cs))
        if k not in seen:
            seen.add(k)
            filtered.append(cs)
    return filtered if filtered else raw


def _sj_follow_candidates_v2(room: ShengjiRoom, seat: int) -> List[List[SCard]]:
    hand = room.seats[seat].hand
    lead = room.lead_cards
    ts, tr = room.trump_suit, room.trump_rank
    need = len(lead)
    ls = effective_suit(lead[0], ts, tr)
    in_suit = [c for c in hand if effective_suit(c, ts, tr) == ls]
    out_suit = [c for c in hand if effective_suit(c, ts, tr) != ls]
    partner = (seat + 2) % 4
    my_team = team_of(seat)
    hard_voids = v1._sj_hard_voids_str(room)
    cur_win = resolve_shengji_trick(room.current_trick, ts, tr) if room.current_trick else seat
    opp_winning = team_of(cur_win) != my_team
    is_last = len(room.current_trick) == 3
    partner_played = any(s == partner for s, _ in room.current_trick)
    partner_might_ruff = (
        need == 1
        and (not partner_played)
        and ls != "TRUMP"
        and ls in hard_voids[partner]
        and "TRUMP" not in hard_voids[partner]
    )
    prune_point_gifts = opp_winning and (is_last or not partner_might_ruff)

    if need == 1:
        options = v1._sj_follow_candidates_v2(room, seat)
        if not in_suit or not opp_winning:
            return options
        # AI-11 general fix: when opponent is winning and we have a cheaper point-free unpaired
        # losing card, prune strictly losing high controls (A / level / joker / tied winning rank).
        counts = Counter(c.alias for c in in_suit)
        by_ord = sorted(in_suit, key=lambda x: rank_order_in_suit(x, ts, tr))
        win_ids = {
            c.card_id
            for c in by_ord
            if team_of(resolve_shengji_trick(list(room.current_trick) + [(seat, [c])], ts, tr)) == my_team
        }
        cheap_losers = [
            c for c in by_ord
            if c.card_id not in win_ids
            and c.points == 0
            and counts[c.alias] == 1
            and not c.is_joker
            and c.rank != "A"
            and c.rank != tr
        ]
        if cheap_losers:
            win_ord = max(
                rank_order_in_suit(cs[0], ts, tr)
                for _, cs in room.current_trick
                if effective_suit(cs[0], ts, tr) == ls
            )
            cheapest_ord = rank_order_in_suit(cheap_losers[0], ts, tr)
            kept = []
            for cs in options:
                c = cs[0]
                c_ord = rank_order_in_suit(c, ts, tr)
                is_losing_ctrl = (
                    c.card_id not in win_ids
                    and c.points == 0
                    and c_ord > cheapest_ord
                    and (c.is_joker or c.rank == "A" or c.rank == tr or (c_ord == win_ord and win_ord >= 10))
                )
                if not is_losing_ctrl:
                    kept.append(cs)
            if kept:
                options = kept
        # AI-08 fix: collapse redundant losing small non-point trumps (keep low, mid, high).
        if ls == "TRUMP" and len(options) > 6:
            win_opts = [cs for cs in options if cs[0].card_id in win_ids]
            lose_small = [
                cs for cs in options
                if cs[0].card_id not in win_ids
                and cs[0].points == 0
                and not cs[0].is_joker
                and cs[0].rank != tr
                and rank_order_in_suit(cs[0], ts, tr) <= 8
            ]
            lose_other = [
                cs for cs in options
                if cs[0].card_id not in win_ids and cs not in lose_small
            ]
            if len(lose_small) > 2:
                lose_small.sort(key=lambda cs: rank_order_in_suit(cs[0], ts, tr))
                lose_small = [lose_small[0], lose_small[-1]]
            options = win_opts + lose_other + lose_small
        return options or [[by_ord[0]]]

    # Multi-card follow: start from structured v2 options + AI-07 partial-void fix!
    options = v2_moves._sj_follow_candidates_v2(room, seat)
    if len(in_suit) < need and prune_point_gifts:
        rem = need - len(in_suit)
        # Check if any candidate burns unnecessary point cards when enough 0-pt non-trump exist
        # OR when partial 0-pt non-trump cards exist (0 < zero_nt < rem).
        zero_nt = [c for c in out_suit if effective_suit(c, ts, tr) != "TRUMP" and c.points == 0]
        if 0 < len(zero_nt) < rem:
            # Build optimal low-gift discard: ALL zero_nt first, then lowest-point non-trump, then trump.
            a_cnt = Counter(c.alias for c in out_suit)
            rest_fill = sorted(
                [c for c in out_suit if c.card_id not in {z.card_id for z in zero_nt}],
                key=lambda c: (
                    1 if effective_suit(c, ts, tr) == "TRUMP" else 0,
                    c.points,
                    1 if (c.rank == "A" and not c.is_joker) else 0,
                    1 if a_cnt[c.alias] >= 2 else 0,
                    rank_order_in_suit(c, ts, tr),
                ),
            )
            best_sluff = in_suit + zero_nt + rest_fill[: rem - len(zero_nt)]
            if validate_shengji_follow(hand, best_sluff, lead, ts, tr) is None:
                # Filter out non-winning sluffs that gratuitously drop extra points instead of using all zero_nt!
                max_pts_allowed = sum(c.points for c in best_sluff)
                filtered_opts = []
                for cs in options:
                    cs_pts = sum(c.points for c in cs)
                    cs_is_trump_kill = (
                        not in_suit
                        and all(effective_suit(c, ts, tr) == "TRUMP" for c in cs)
                        and team_of(resolve_shengji_trick(list(room.current_trick) + [(seat, cs)], ts, tr)) == my_team
                    )
                    if cs_is_trump_kill or cs_pts <= max_pts_allowed:
                        filtered_opts.append(cs)
                key_best = tuple(sorted(c.alias for c in best_sluff))
                if not any(tuple(sorted(c.alias for c in cs)) == key_best for cs in filtered_opts):
                    filtered_opts.insert(0, best_sluff)
                options = filtered_opts or [best_sluff]
    return options


def _v3_rollout_pick(hand, lead, trick, seat, dealer_team, ts, tr, voids):
    return v2_moves._rollout_pick_v2(hand, lead, trick, seat, dealer_team, ts, tr, voids)


def ai_sj_play(
    room: ShengjiRoom,
    seat: int,
    time_budget_s: float = 2.2,
    max_iters: Optional[int] = None,
    c_uct: float = 1.0,
    select_mode: str = "robust",  # "robust" (visits+mean tie) or "mean"
) -> List[int]:
    """SO-ISMCTS with AI-07..12 fixes, zero fake throw bonus, and alpha-beta endgame."""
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

    trick_base = [(s, [v1._to_fcard(c, meta) for c in cs]) for s, cs in room.current_trick]
    moves = [[v1._to_fcard(c, meta) for c in cs] for cs in roots]
    root_keys = [tuple(sorted(c.alias for c in cs)) for cs in roots]
    key_to_sig = {k: v1._sj_signal_bonus(room, seat, cs) / 100.0 for k, cs in zip(root_keys, roots)}

    if exact:
        known = set(root_keys)
        for cs in v2_moves.endgame_moves(
            ctx["my_hand_fc"],
            trick_base[0][1] if trick_base else [],
            ts,
            tr,
        ):
            k = tuple(sorted(c[4] for c in cs))
            if k not in known:
                known.add(k)
                moves.append(cs)
                root_keys.append(k)
        if len(moves) == 1:
            return [c[0] for c in moves[0]]

    dealer_team = team_of(room.dealer)
    my_team = team_of(seat)
    i_am_defender = my_team != dealer_team
    threshold = room.config.score_threshold
    step = room.config.score_step
    rng = random.Random((room.frame_id * 1013) ^ (room.turn_seq * 131) ^ (seat * 37) ^ (len(hand) * 7))

    if exact:
        totals = [0.0] * len(moves)
        completed = 0
        while (max_iters is None or completed < max_iters) and time.perf_counter() < deadline:
            try:
                hands, kitty = v2_belief._sample_world_bayesian(ctx, rng)
            except ValueError:
                break
            deal = v2_search.Deal(room, seat, hands, kitty, trick_base)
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

    tree = v1._ISNode()
    completed = 0
    min_iters = min(max(12, len(moves)), max_iters) if max_iters is not None else max(12, len(moves))
    while True:
        if completed >= min_iters and time.perf_counter() >= deadline:
            break
        if max_iters is not None and completed >= max_iters:
            break
        try:
            hands, kitty = v2_belief._sample_world_bayesian(ctx, rng)
        except ValueError:
            break
        deal = v2_search.Deal(room, seat, hands, kitty, trick_base)
        pos, node = deal.start, tree
        voids = [set(v) for v in ctx["hard_voids"]]
        tree_depth = 10 if len(pos.hands[pos.turn]) > 10 else 32
        actions = 0
        aborted = False
        while pos.hands[pos.turn]:
            if completed >= min_iters and actions % 8 == 0 and time.perf_counter() >= deadline:
                aborted = True
                break
            cur = pos.turn
            cur_hand = pos.hands[cur]
            cur_lead = pos.trick[0][1] if pos.trick else []
            if actions < tree_depth:
                cands = moves if actions == 0 else v2_moves._fast_tree_cands(cur_hand, cur_lead, ts, tr)
                choices: Dict[Tuple[str, ...], List] = {}
                for play in cands:
                    k = tuple(sorted(c[4] for c in play))
                    choices[k] = play
                unvisited = []
                for k in choices:
                    ch = node.children.get(k)
                    if ch is None:
                        unvisited.append(k)
                    else:
                        ch.avail += 1
                if unvisited:
                    k_pick = unvisited[rng.randrange(len(unvisited))]
                    ch_new = v1._ISNode(parent=node, action_key=k_pick)
                    ch_new.avail = 1
                    node.children[k_pick] = ch_new
                    node = ch_new
                    play = choices[k_pick]
                    tree_depth = 0
                else:
                    sign = 1.0 if team_of(cur) == my_team else -1.0
                    best_k = None
                    best_u = -1e18
                    for k in choices:
                        ch = node.children[k]
                        mean = ch.total_reward / ch.visits
                        u = sign * mean + c_uct * math.sqrt(math.log(max(1, ch.avail)) / ch.visits)
                        if actions == 0:
                            u += key_to_sig.get(k, 0.0) * 0.15
                        if u > best_u:
                            best_u = u
                            best_k = k
                    node = node.children[best_k]
                    play = choices[best_k]
            else:
                play = _v3_rollout_pick(cur_hand, cur_lead, pos.trick, cur, dealer_team, ts, tr, voids)
            if cur_lead and any(c[1] != cur_lead[0][1] for c in play):
                voids[cur].add(cur_lead[0][1])
            pos = deal.advance(pos, play)
            actions += 1
        if aborted:
            break
        reward = _exact_terminal_value(pos.points, threshold, step, i_am_defender)
        bp = node
        while bp is not None:
            bp.visits += 1
            bp.total_reward += reward
            bp = bp.parent
        completed += 1

    if not completed:
        return fallback

    valid_i = [
        i for i, k in enumerate(root_keys)
        if tree.children.get(k) is not None and tree.children[k].visits > 0
    ]
    if not valid_i:
        return fallback
    if select_mode == "mean":
        best_i = max(
            valid_i,
            key=lambda i: (tree.children[root_keys[i]].total_reward / tree.children[root_keys[i]].visits)
            + key_to_sig.get(root_keys[i], 0.0),
        )
    else:
        best_i = max(
            valid_i,
            key=lambda i: (
                tree.children[root_keys[i]].visits,
                (tree.children[root_keys[i]].total_reward / tree.children[root_keys[i]].visits)
                + key_to_sig.get(root_keys[i], 0.0),
            ),
        )
    return [c[0] for c in moves[best_i]]
