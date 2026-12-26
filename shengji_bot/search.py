"""Information-set search and late-hand planning using only the acting seat's view."""
from __future__ import annotations

import math
import random
import time
from typing import List, NamedTuple, Optional, Tuple

import shengji_ai as base
from shengji_ai import FCard
from shengji_engine import (
    SCard, ShengjiRoom, check_throw_beaten_details, decompose_same_suit,
    kitty_multiplier, team_of,
)
from .belief import _build_belief_context, _sample_world_bayesian
from .moves import (
    _fast_tree_cands, _rollout_pick_v2, _sj_follow_candidates_v2,
    _sj_lead_candidates, endgame_moves,
)


def terminal_value(points: int, threshold: int, step: int, attacking: bool) -> float:
    """Signed levels plus a separate half-level estimate for owning the next deal."""
    if points >= threshold:
        levels = (points - threshold) // step
        bank = 0.5
    else:
        levels = -3 if points == 0 else -2 if points < step else -1
        bank = -0.5
    return levels + bank if attacking else -levels - bank


class Position(NamedTuple):
    hands: List[List[FCard]]
    trick: List[Tuple[int, List[FCard]]]
    turn: int
    points: int


def _cards(cards):
    return [SCard(c[0], c[4]) for c in cards]


class Deal:
    """One sampled deal. Hands are replaced, never modified across branches."""

    def __init__(self, room, seat, hands, kitty, trick):
        self.ts, self.tr = room.trump_suit, room.trump_rank
        self.team = team_of(seat)
        self.bank = team_of(room.dealer)
        self.kitty_points = sum(c[3] for c in kitty)
        self.threshold, self.step = room.config.score_threshold, room.config.score_step
        self.start = Position(hands, trick, seat, room.defender_score)

    def value(self, pos):
        return terminal_value(pos.points, self.threshold, self.step, self.team != self.bank)

    def advance(self, pos, play):
        hands, trick, seat, points = pos
        # A failed throw is reduced to the forced component, exactly as in
        # ShengjiRoom. There is no extra bonus or penalty for trying a throw.
        if not trick and len(play) > 1 and not (len(play) == 2 and play[0][4] == play[1][4]):
            components = decompose_same_suit(_cards(play), self.ts, self.tr)
            if len(components) > 1:
                forced, _ = check_throw_beaten_details(
                    seat, components, base._INT_TO_ES[play[0][1]],
                    [_cards(h) for h in hands], self.ts, self.tr,
                )
                if forced is not None:
                    ids = {c.card_id for c in forced.cards}
                    reduced = [c for c in play if c[0] in ids]
                    play = reduced if reduced else play[:1]
        hands = hands.copy()
        hands[seat] = base._remove_cards(hands[seat], play)
        trick = trick + [(seat, play)]
        if len(trick) < 4:
            return Position(hands, trick, (seat + 1) % 4, points)
        winner = base._fast_resolve_trick(trick, self.ts, self.tr)
        if team_of(winner) != self.bank:
            points += sum(c[3] for _, cards in trick for c in cards)
            if not hands[winner] and self.kitty_points:
                winning = base._fast_winning_cards(trick, winner)
                points += self.kitty_points * kitty_multiplier(_cards(winning), self.ts, self.tr)
        return Position(hands, [], winner, points)


class _BudgetReached(Exception):
    pass


def endgame_values(deal, candidates, deadline):
    """Solve a small sampled deal with partnership alpha-beta.

    Return a score for *each* root play. Never compare a completed play's
    outcome to an unfinished branch or reveal the actual opponents' cards.
    """
    moves_cache = {}
    nodes = 0

    def solve(pos, alpha, beta):
        nonlocal nodes
        if not pos.hands[pos.turn]:
            return deal.value(pos)
        nodes += 1
        if nodes % 32 == 0 and time.perf_counter() >= deadline:
            raise _BudgetReached
        hand = pos.hands[pos.turn]
        lead = pos.trick[0][1] if pos.trick else []
        key = (tuple(hand), tuple(lead))
        if key not in moves_cache:
            moves_cache[key] = endgame_moves(hand, lead, deal.ts, deal.tr)
        maximizing = team_of(pos.turn) == deal.team
        best = -math.inf if maximizing else math.inf
        for play in moves_cache[key]:
            val = solve(deal.advance(pos, play), alpha, beta)
            if maximizing:
                best = max(best, val)
                alpha = max(alpha, best)
            else:
                best = min(best, val)
                beta = min(beta, best)
            if alpha >= beta:
                break
        return best

    return [solve(deal.advance(deal.start, move), -math.inf, math.inf) for move in candidates]


def _select(node, plays, maximize, rng):
    """One availability-aware UCT step. An action is identified by its aliases."""
    choices = {}
    for play in plays:
        key = tuple(sorted(c[4] for c in play))
        choices[key] = play
    unvisited = []
    for key in choices:
        if key not in node.children:
            unvisited.append(key)
        else:
            node.children[key].avail += 1
    if unvisited:
        key = rng.choice(unvisited)
        child = base._ISNode(parent=node, action_key=key)
        child.avail = 1
        node.children[key] = child
        return child, choices[key], True

    sign = 1 if maximize else -1

    def ucb(key):
        child = node.children[key]
        mean = child.total_reward / child.visits
        return sign * mean + 1.4 * math.sqrt(math.log(child.avail) / child.visits)

    key = max(choices, key=ucb)
    return node.children[key], choices[key], False


def _iteration(deal, root, candidates, hard_voids, rng, deadline):
    """One tree traversal, then a tactical playout to the actual final trick."""
    pos, node = deal.start, root
    voids = [set(v) for v in hard_voids]
    tree_depth = 12 if len(pos.hands[pos.turn]) > 10 else 32
    actions = 0
    while pos.hands[pos.turn]:
        if actions % 8 == 0 and time.perf_counter() >= deadline:
            raise _BudgetReached
        seat = pos.turn
        hand = pos.hands[seat]
        lead = pos.trick[0][1] if pos.trick else []
        if actions < tree_depth:
            moves = candidates if not actions else _fast_tree_cands(hand, lead, deal.ts, deal.tr)
            node, play, expanded = _select(node, moves, team_of(seat) == deal.team, rng)
            if expanded:
                tree_depth = 0
        else:
            play = _rollout_pick_v2(hand, lead, pos.trick, seat, deal.bank, deal.ts, deal.tr, voids)
        if lead and any(c[1] != lead[0][1] for c in play):
            voids[seat].add(lead[0][1])
        pos = deal.advance(pos, play)
        actions += 1

    reward = deal.value(pos)
    while node is not None:
        node.visits += 1
        node.total_reward += reward
        node = node.parent


def ai_sj_play(
    room: ShengjiRoom,
    seat: int,
    time_budget_s: float = 2.2,
    max_iters: Optional[int] = None,
) -> List[int]:
    """Search live with a time bound, or use a fixed iteration count in the arena."""
    deadline = time.perf_counter() + max(0.0, time_budget_s)
    hand = room.seats[seat].hand
    if not hand:
        return []
    roots = (_sj_follow_candidates_v2 if room.lead_cards else _sj_lead_candidates)(room, seat)
    # Use signals only to break ties. In partial analysis positions a complete
    # history may be absent, so fall back to a deterministic legal policy.
    roots.sort(key=lambda cs: (base._sj_signal_bonus(room, seat, cs), len(cs)), reverse=True)
    fallback = [c.card_id for c in roots[0]]
    meta = base._card_meta_table(room.trump_suit, room.trump_rank)
    exact = len(hand) <= 3
    if (len(roots) == 1 and not exact) or len(hand) == 1:
        return fallback
    try:
        ctx = _build_belief_context(room, seat, meta)
    except ValueError:
        return fallback
    if ctx.get("partial") or room.dealer is None:
        return fallback
    trick = [(s, [base._to_fcard(c, meta) for c in cs]) for s, cs in room.current_trick]
    moves = [[base._to_fcard(c, meta) for c in cs] for cs in roots]
    if exact:
        # Include every legal action, even strategically unusual ones filtered
        # by the normal heuristic generator. Preserve its order for ties.
        known = {tuple(sorted(c[4] for c in cs)) for cs in moves}
        for cs in endgame_moves(ctx["my_hand_fc"], trick[0][1] if trick else [],
                                room.trump_suit, room.trump_rank):
            if tuple(sorted(c[4] for c in cs)) not in known:
                moves.append(cs)
        if len(moves) == 1:
            return fallback
    rng = random.Random((room.frame_id * 1013) ^ (room.turn_seq * 131) ^ (seat * 37) ^ (len(hand) * 7))
    tree = base._ISNode()
    totals = [0.0] * len(moves)
    completed = 0
    while (max_iters is None or completed < max_iters) and time.perf_counter() < deadline:
        try:
            hands, kitty = _sample_world_bayesian(ctx, rng)
        except ValueError:
            break  # No feasible sampled deal. Never relax a known void.
        deal = Deal(room, seat, hands, kitty, trick)
        try:
            if exact:
                values = endgame_values(deal, moves, deadline)
                totals = [a + b for a, b in zip(totals, values)]
            else:
                _iteration(deal, tree, moves, ctx["hard_voids"], rng, deadline)
        except _BudgetReached:
            break
        completed += 1
    if not completed:
        return fallback
    if exact:
        best = max(range(len(moves)), key=totals.__getitem__)
    else:
        # Prefer well-supported choices over a single lucky simulation.
        children = [tree.children.get(tuple(sorted(c[4] for c in cs))) for cs in moves]
        best = max((i for i, ch in enumerate(children) if ch and ch.visits),
                   key=lambda i: (children[i].visits, children[i].total_reward / children[i].visits))
    return [c[0] for c in moves[best]]
