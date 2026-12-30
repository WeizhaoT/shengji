"""Simple rule-based players without search.

autopilot_double_hearts   what the game plays for an absent DoubleHearts player (托管, or no answer in time)
choose_*                  the training tools' `auto` opponent; keep it as it is, old results were measured against it"""
from __future__ import annotations

from typing import Dict, List, Sequence

from game_engine import ERR_NORMAL, Card, DoubleHeartsRoom, is_pair, round_result, validate_play
from shengji_engine import (
    SCard, ShengjiRoom, build_legal_follow, effective_suit, rank_order_in_suit,
    resolve_shengji_trick, team_of, validate_shengji_follow,
)


def _dh_val(c: Card, base: int = 10) -> int:
    if c.is_sheep:
        return 10 * base
    if c.is_pig:
        return -10 * base
    if c.is_negative_heart:
        return c.value(base)
    return 5 * base if c.is_transformer else 0


def _dh_legal(room: DoubleHeartsRoom, seat: int) -> List[List[Card]]:
    hand = room.seats[seat].hand
    lead = room.lead_cards
    if lead and len(lead) > 2:
        return [list(hand)]
    plays: List[List[Card]] = []
    if not lead or len(lead) == 1:
        plays += [[c] for c in hand if validate_play(hand, [c], lead, room.first_round) == ERR_NORMAL]
    if (not lead and not room.first_round) or len(lead) == 2:
        for i in range(len(hand)):
            for j in range(i + 1, len(hand)):
                cand = [hand[i], hand[j]]
                if (lead or is_pair(cand)) and validate_play(hand, cand, lead, room.first_round) == ERR_NORMAL:
                    plays.append(cand)
    return plays or [[hand[0]]]


def choose_double_hearts_play(room: DoubleHeartsRoom, seat: int) -> List[int]:
    """Pick a legal DoubleHearts play maximizing seat's score."""
    plays = _dh_legal(room, seat)
    if len(plays) == 1:
        return [c.card_id for c in plays[0]]
    base = room.config.base_score
    if not room.lead_cards:
        def lead_key(p: List[Card]):
            c = p[0]
            risk = 100 if c.is_pig else (60 if c.is_transformer else (40 + c.rank_value if c.is_negative_heart else (30 if c.is_sheep else 0)))
            return (risk, -len(p), c.rank_value, c.card_id)
        return [c.card_id for c in min(plays, key=lead_key)]

    trick_val = sum(_dh_val(c, base) for _, cards in room.current_trick for c in cards)
    is_last = len(room.current_trick) == 3

    def follow_score(p: List[Card]):
        win_seat = round_result([cards for _, cards in room.current_trick] + [p], room.leader)
        p_val = sum(_dh_val(c, base) for c in p)
        total = trick_val + p_val
        if win_seat == seat:
            if total > 0:
                return (1000 + total, -max(c.rank_value for c in p))
            return (-200 + total - (0 if is_last else 20), max(c.rank_value for c in p))
        shed = -p_val * 2 if p_val < 0 else (-100 if any(c.is_sheep for c in p) else (-40 if any(c.is_transformer for c in p) else 0))
        return (100 + shed, max(c.rank_value for c in p))

    return [c.card_id for c in max(plays, key=follow_score)]


def autopilot_double_hearts(room: DoubleHeartsRoom, seat: int) -> List[int]:
    """Plays from high to low by fixed rules, on purpose without any thought: being away should cost points.

    Following: the highest cards that do not beat the best on the table. Cannot follow suit: the highest cards of the other suits,
    the pig or a heart first among equals. Every choice would take the trick: the highest cards as last player, else the lowest,
    without the pig if possible. Leading: the lowest card that is worth nothing, as a pair if there are two.
    """
    plays, trick = _dh_legal(room, seat), [cards for _, cards in room.current_trick]
    if len(plays) == 1:
        return [c.card_id for c in plays[0]]
    if not trick:
        def lead(p: List[Card]):
            c = p[0]
            return 4 if c.is_pig else 3 if c.is_transformer else 2 if c.is_negative_heart else 1 if c.is_sheep else 0, c.rank_value, -len(p)
        return [c.card_id for c in min(plays, key=lead)]

    def height(p: List[Card]):
        return sorted(((c.rank_value, c.is_pig or c.is_negative_heart) for c in p), reverse=True)
    below = [p for p in plays if round_result(trick + [p], room.leader) != seat]
    if below or len(trick) == 3:
        best = max(below or plays, key=height)
    else:
        best = min(plays, key=lambda p: (any(c.is_pig for c in p), height(p)))
    return [c.card_id for c in best]


def _sj_legal_follows(hand: Sequence[SCard], lead: Sequence[SCard], ts: str, tr: str) -> List[List[SCard]]:
    need = len(lead)
    ls = effective_suit(lead[0], ts, tr)
    in_suit = [c for c in hand if effective_suit(c, ts, tr) == ls]
    out_suit = [c for c in hand if effective_suit(c, ts, tr) != ls]
    if need == 1:
        return [[c] for c in (in_suit or hand)]

    by_alias: Dict[str, List[SCard]] = {}
    for c in in_suit:
        by_alias.setdefault(c.alias, []).append(c)
    pairs = sorted([g[:2] for g in by_alias.values() if len(g) >= 2], key=lambda p: rank_order_in_suit(p[0], ts, tr))
    cands: List[List[SCard]] = []

    if len(in_suit) <= need:
        rem = need - len(in_suit)
        low_out = sorted(out_suit, key=lambda c: (1 if c.points else 0, rank_order_in_suit(c, ts, tr)))
        pt_out = sorted(out_suit, key=lambda c: (-c.points, rank_order_in_suit(c, ts, tr)))
        cands.extend([in_suit + low_out[:rem], in_suit + pt_out[:rem]])
        trumps = sorted([c for c in out_suit if effective_suit(c, ts, tr) == "TRUMP"], key=lambda c: rank_order_in_suit(c, ts, tr))
        if not in_suit and len(trumps) >= need:
            cands.extend([trumps[:need], trumps[-need:]])
    else:
        in_low = sorted(in_suit, key=lambda c: (c.points, rank_order_in_suit(c, ts, tr)))
        in_high = sorted(in_suit, key=lambda c: (-rank_order_in_suit(c, ts, tr), c.points))
        cands.extend([in_low[:need], in_high[:need]])
        for base in ([c for p in pairs for c in p], [c for p in reversed(pairs) for c in p]):
            if not base:
                continue
            picked = base[:need]
            used = {c.card_id for c in picked}
            for c in in_low:
                if len(picked) >= need:
                    break
                if c.card_id not in used:
                    picked.append(c)
                    used.add(c.card_id)
            cands.append(picked)

    valid = [c for c in cands if len(c) == need and validate_shengji_follow(hand, c, lead, ts, tr) is None]
    return valid or [build_legal_follow(hand, lead, ts, tr)]


def choose_shengji_play(room: ShengjiRoom, seat: int) -> List[int]:
    """Pick a legal Shengji play maximizing own team's score."""
    hand = room.seats[seat].hand
    if not hand:
        return []
    ts, tr = room.trump_suit, room.trump_rank
    my_team = team_of(seat)

    if not room.lead_cards:
        non_tr = [c for c in hand if effective_suit(c, ts, tr) != "TRUMP"]
        pool = non_tr or hand
        top = max(pool, key=lambda c: rank_order_in_suit(c, ts, tr))
        if non_tr and rank_order_in_suit(top, ts, tr) >= 10:
            return [top.card_id]
        return [min(pool, key=lambda c: (1 if c.points else 0, rank_order_in_suit(c, ts, tr))).card_id]

    cands = _sj_legal_follows(hand, room.lead_cards, ts, tr)
    trick_pts = sum(c.points for _, cards in room.current_trick for c in cards)
    final_trick = len(hand) == len(room.lead_cards)

    def eval_cand(cand: List[SCard]):
        winner = resolve_shengji_trick(list(room.current_trick) + [(seat, cand)], ts, tr)
        pts = sum(c.points for c in cand)
        power = sum(rank_order_in_suit(c, ts, tr) for c in cand)
        t_cost = sum(1 for c in cand if effective_suit(c, ts, tr) == "TRUMP")
        if team_of(winner) == my_team:
            return ((100 if (trick_pts > 0 or final_trick) else 20) + trick_pts + pts, -t_cost, -power)
        return (-100 - trick_pts - pts * 5, -t_cost, -power)

    return [c.card_id for c in max(cands, key=eval_cand)]


def choose_shengji_bury(room: ShengjiRoom, seat: int) -> List[int]:
    """Bury low, point-free non-trump cards first."""
    ts, tr = room.trump_suit, room.trump_rank
    ordered = sorted(
        room.seats[seat].hand,
        key=lambda c: (1 if effective_suit(c, ts, tr) == "TRUMP" else 0, 1 if c.points else 0, rank_order_in_suit(c, ts, tr)),
    )
    return [c.card_id for c in ordered[: room.config.kitty_size]]
