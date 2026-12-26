"""Advanced Imperfect-Information AI using IS-CFR (Regret Matching) & Partner Signals.

Strictly fair: every decision reads ONLY:
  - the deciding seat's own hand
  - public completed trick history + current trick + inferred voids
  - public exposure / trump-call history
  - private memories the seat legitimately owns (DH trade-out cards; Shengji dealer's buried kitty)
Never reads opponents' hidden hands or the unrevealed kitty.

Features:
- Information-Set Monte Carlo CFR+ (linear-weighted regret matching) over constrained determinizations.
- DoubleHearts: trade selection, exposure decisions (TC/JD/QS/AH), QS-avoidance, moon-blocking,
  exact terminal scoring (TC multipliers & All-Hearts flip).
- Shengji: trump calling / reinforcing / countering / NT judgment, strategic kitty burying (voiding
  short suits, preserving pairs/tractors), guaranteed & probabilistic throws (甩牌), trump pulling,
  koudi defense, and agreed partner signals:
    * When partner leads a non-trump single A:
        - playing rank in {2, 4, 6, J, Q} signals "I hold another copy of that A"
        - playing rank in {3, 7, 8, 9} signals "I do NOT hold another A"
    * Secondary discard signal: discarding a 0-point {2, 4, 6, J, Q} off-suit signals strength/A there.
"""
from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from game_engine import (
    ERR_NORMAL,
    EXPOSABLES,
    OPENER,
    RANK_ALIASES,
    RANK_VALUES,
    SUITS,
    Card,
    DoubleHeartsRoom,
    GameConfig,
    can_mono_suit_sweep,
    compute_asset_score,
    is_pair,
    round_result,
    sort_cards,
    validate_play,
)
from shengji_engine import (
    BIG_JOKER,
    SMALL_JOKER,
    SUIT_ORDER,
    Component,
    SCard,
    ShengjiConfig,
    ShengjiRoom,
    SPhase,
    call_strength,
    check_throw_beaten_details,
    decompose_same_suit,
    effective_suit,
    kitty_multiplier,
    rank_order_in_suit,
    resolve_shengji_trick,
    sort_shengji_hand,
    team_of,
    validate_shengji_follow,
)

# Agreed Shengji partner signal sets (all 0-point ranks!)
SIGNAL_HAS_A: Set[str] = {"2", "4", "6", "J", "Q"}
SIGNAL_NO_A: Set[str] = {"3", "7", "8", "9"}


# =====================================================================
# Shared CFR+ / Regret Matching Core
# =====================================================================

def _cfr_select(
    actions: Sequence[Any],
    worlds: Sequence[Any],
    eval_fn: Callable[[Any, Any], float],
    iters: int = 18,
    bonus_fn: Optional[Callable[[Any], float]] = None,
) -> Any:
    """Select an action via CFR+ linear-weighted regret matching across belief worlds."""
    n = len(actions)
    if n == 0:
        return None
    if n == 1:
        return actions[0]
    if not worlds:
        return actions[0]

    regrets = [0.0] * n
    strat_sum = [0.0] * n
    util_sum = [0.0] * n
    bonus = [bonus_fn(a) if bonus_fn is not None else 0.0 for a in actions]

    w_len = len(worlds)
    for t in range(1, iters + 1):
        pos = [r if r > 0.0 else 0.0 for r in regrets]
        p_sum = sum(pos)
        if p_sum > 1e-9:
            sigma = [p / p_sum for p in pos]
        else:
            inv = 1.0 / n
            sigma = [inv] * n

        world = worlds[(t - 1) % w_len]
        utils = [eval_fn(actions[i], world) + bonus[i] for i in range(n)]
        ev = sum(sigma[i] * utils[i] for i in range(n))
        for i in range(n):
            diff = utils[i] - ev
            r_new = regrets[i] + diff
            regrets[i] = r_new if r_new > 0.0 else 0.0
            strat_sum[i] += t * sigma[i]
            util_sum[i] += utils[i]

    best_idx = max(range(n), key=lambda i: (strat_sum[i], util_sum[i]))
    return actions[best_idx]


def _count_aliases(aliases: Sequence[str]) -> Dict[str, int]:
    d: Dict[str, int] = {}
    for a in aliases:
        d[a] = d.get(a, 0) + 1
    return d


def _subtract_counts(pool: Dict[str, int], aliases: Sequence[str]) -> None:
    for a in aliases:
        if pool.get(a, 0) > 0:
            pool[a] -= 1
            if pool[a] == 0:
                del pool[a]


def _expand_counts(counts: Dict[str, int]) -> List[str]:
    out: List[str] = []
    for a, cnt in counts.items():
        if cnt > 0:
            out.extend([a] * cnt)
    return out


# =====================================================================
# DoubleHearts Advanced AI (IS-CFR + Trade + Exposure + Moon Block)
# =====================================================================

def _dh_card_from_alias(alias: str, cid: int, exposed_counts: Dict[str, int]) -> Card:
    c = Card(cid, alias[0], alias[1], 0)
    ex = exposed_counts.get(c.exposer_alias, 0)
    c.exposed = min(2, ex)
    return c


def _dh_card_threat(c: Card) -> float:
    """Risk score used for trade/lead heuristics (higher = more dangerous to hold)."""
    if c.is_pig:
        return 100.0
    if c.is_sheep:
        return -70.0
    if c.is_transformer:
        return -15.0
    if c.is_negative_heart:
        return 22.0 + c.rank_value * 3.0
    if c.suit == "S" and c.rank_value >= 13:
        return 35.0 + (c.rank_value - 12) * 12.0  # AS/KS attract QS
    if c.suit == "D" and c.rank_value >= 12:
        return -10.0  # high diamonds protect JD
    return c.rank_value * 0.8


def ai_dh_trade(room: DoubleHeartsRoom, seat: int) -> List[int]:
    """Select 3 optimal cards to pass in DoubleHearts."""
    info = room.seats[seat]
    if info is None or len(info.hand) < 3:
        return []
    hand = info.hand
    suit_counts: Dict[str, int] = {s: 0 for s in SUITS}
    for c in hand:
        suit_counts[c.suit] += 1

    hearts = [c for c in hand if c.is_heart]
    moon_threshold = 9 if room.config.num_decks == 2 else 6
    high_hearts = sum(1 for c in hearts if c.rank_value >= 11)
    trying_moon = len(hearts) >= moon_threshold and high_hearts >= (3 if room.config.num_decks == 2 else 2)

    has_pig = any(c.is_pig for c in hand)
    spades_below_q = sum(1 for c in hand if c.suit == "S" and c.rank_value < 12)
    spades_above_q = sum(1 for c in hand if c.suit == "S" and c.rank_value > 12)

    def pass_value(c: Card) -> Tuple[float, int]:
        if trying_moon:
            # Keep hearts & strong controls; shed low non-hearts
            if c.is_heart:
                return (-80.0 - c.rank_value, c.card_id)
            if c.is_pig:
                return (-30.0, c.card_id)
            if c.is_sheep:
                return (10.0, c.card_id)
            return (30.0 - c.rank_value, c.card_id)

        score = _dh_card_threat(c)
        if c.is_pig:
            # Protected QS with plenty of small spades is less urgent, still usually passed
            score += 40.0 if spades_below_q < 2 else -15.0
        if c.suit == "S" and c.rank_value >= 13 and not has_pig:
            score += 28.0  # avoid catching someone else's QS
        if c.suit == "S" and c.rank_value < 12 and spades_above_q > 0 and has_pig:
            score -= 22.0  # keep low spades to cushion QS
        if c.is_sheep:
            score -= 60.0  # protect JD!
        if c.suit == "C" and c.alias == OPENER:
            score += 5.0
        # Reward voiding a short suit (<= 3 cards)
        if suit_counts[c.suit] <= 3 and not c.is_sheep:
            score += (4 - suit_counts[c.suit]) * 11.0
        return (score, c.rank_value)

    ranked = sorted(hand, key=pass_value, reverse=True)
    return [c.card_id for c in ranked[:3]]


def ai_dh_expose(room: DoubleHeartsRoom, seat: int) -> List[int]:
    """Select which exposable cards (TC/JD/QS/AH) to expose for positive EV."""
    info = room.seats[seat]
    if info is None:
        return []
    hand = info.hand
    hearts = [c for c in hand if c.is_heart]
    diamonds = [c for c in hand if c.suit == "D"]
    spades = [c for c in hand if c.suit == "S"]
    num_decks = room.config.num_decks

    high_diamonds = sum(1 for c in diamonds if c.rank_value >= 12)
    low_hearts = sum(1 for c in hearts if c.rank_value <= 7)
    moon_like = len(hearts) >= (9 if num_decks == 2 else 6) and sum(1 for c in hearts if c.rank_value >= 11) >= (3 if num_decks == 2 else 2)
    has_jd = any(c.is_sheep for c in hand)
    has_qs = any(c.is_pig for c in hand)
    high_spades = sum(1 for c in spades if c.rank_value >= 13)
    short_non_spade = min(sum(1 for c in hand if c.suit == s) for s in ("C", "D", "H"))

    chosen: List[int] = []
    for c in hand:
        if not c.is_exposable:
            continue
        if c.alias == "JD":
            if high_diamonds >= num_decks or len(diamonds) >= 3 * num_decks:
                chosen.append(c.card_id)
        elif c.alias == "TC":
            if moon_like or (has_jd and high_diamonds >= 1 and not has_qs):
                chosen.append(c.card_id)
        elif c.alias == "AH":
            if moon_like or len(hearts) <= num_decks or (low_hearts >= len(hearts) - 1 and len(hearts) <= 3):
                chosen.append(c.card_id)
        elif c.alias == "QS":
            if not has_qs and high_spades == 0:
                continue
            if has_qs and short_non_spade <= 1 and len(spades) <= 2 * num_decks and high_spades == 0:
                chosen.append(c.card_id)
    return chosen


def _dh_current_voids(room: DoubleHeartsRoom) -> List[Set[str]]:
    voids: List[Set[str]] = [set(s) for s in room.seat_voids]
    if room.lead_cards:
        ls = room.lead_cards[0].suit
        for s, cards in room.current_trick:
            if any(c.suit != ls for c in cards):
                voids[s].add(ls)
    return voids


def _dh_known_unplayed_by_seat(
    room: DoubleHeartsRoom,
    my_seat: int,
    played_by_seat: Dict[int, List[str]],
) -> Dict[int, Dict[str, int]]:
    """Return publicly/privately known unplayed cards per other seat.

    Combines:
      1. Publicly exposed cards (`TC`, `JD`, `QS`, `AH`, normalizing `*x` suffixes).
      2. Private knowledge of unplayed cards I traded out (`trade_sent_record`).
    Uses per-alias `max(exposed_rem, trade_rem)` to prevent double-counting when
    a recipient also exposes a card I traded to them.
    """
    known: Dict[int, Dict[str, int]] = {i: {} for i in range(4) if i != my_seat}
    rec = room.trade_sent_record.get(my_seat)
    trade_dst = rec[0] if rec is not None else None
    trade_aliases = list(rec[1]) if rec is not None else []

    for i in range(4):
        if i == my_seat:
            continue
        seat_info = room.seats[i]
        played = played_by_seat.get(i, [])
        played_cnt = _count_aliases(played)

        # Publicly exposed cards remaining unplayed in seat `i`'s hand
        exp_rem: Dict[str, int] = {}
        if seat_info is not None and seat_info.exposed_cards:
            exp_base = [a[:2] for a in seat_info.exposed_cards if len(a) >= 2]
            exp_cnt = _count_aliases(exp_base)
            for a, cnt in exp_cnt.items():
                rem = cnt - played_cnt.get(a, 0)
                if rem > 0:
                    exp_rem[a] = rem

        # Privately known cards I traded to seat `i` remaining unplayed
        trade_rem: Dict[str, int] = {}
        if trade_dst == i and trade_aliases:
            tr_cnt = _count_aliases(trade_aliases)
            for a, cnt in tr_cnt.items():
                rem = cnt - played_cnt.get(a, 0)
                if rem > 0:
                    trade_rem[a] = rem

        merged: Dict[str, int] = {}
        for a in set(exp_rem.keys()) | set(trade_rem.keys()):
            merged[a] = max(exp_rem.get(a, 0), trade_rem.get(a, 0))
        known[i] = merged
    return known


def _dh_sample_worlds(room: DoubleHeartsRoom, my_seat: int, num_worlds: int = 16) -> List[Dict[int, List[Card]]]:
    rng = random.Random((room.frame_id * 1009) ^ (room.turn_seq * 97) ^ (my_seat * 31))
    full: Dict[str, int] = {}
    for s in SUITS:
        for r in RANK_ALIASES:
            full[f"{r}{s}"] = room.config.num_decks

    # Subtract my hand and all publicly played cards
    _subtract_counts(full, [c.alias for c in room.seats[my_seat].hand])
    played_by_seat: Dict[int, List[str]] = {i: [] for i in range(4)}
    for trk in room.trick_history:
        for p in trk["plays"]:
            _subtract_counts(full, p["cards"])
            played_by_seat[p["seat"]].extend(p["cards"])
    for s, cards in room.current_trick:
        aliases = [c.alias for c in cards]
        _subtract_counts(full, aliases)
        played_by_seat[s].extend(aliases)

    # Pin unplayed exposed key cards (TC/JD/QS/AH) + cards I traded out (deduplicated)
    fixed_assignments: Dict[int, List[str]] = {i: [] for i in range(4)}
    others = [i for i in range(4) if i != my_seat]
    target_sizes = {i: len(room.seats[i].hand) for i in others}
    known_by_seat = _dh_known_unplayed_by_seat(room, my_seat, played_by_seat)
    for i in others:
        for a, cnt in known_by_seat.get(i, {}).items():
            for _ in range(cnt):
                if full.get(a, 0) > 0 and len(fixed_assignments[i]) < target_sizes[i]:
                    fixed_assignments[i].append(a)
                    _subtract_counts(full, [a])

    voids = _dh_current_voids(room)
    base_pool = _expand_counts(full)

    worlds: List[Dict[int, List[Card]]] = []
    for _ in range(num_worlds):
        pool = list(base_pool)
        rng.shuffle(pool)
        hands_a: Dict[int, List[str]] = {i: list(fixed_assignments[i]) for i in others}
        # Respect known voids first
        leftover: List[str] = []
        for a in pool:
            suit = a[1]
            cands = [i for i in others if len(hands_a[i]) < target_sizes[i] and suit not in voids[i]]
            if not cands:
                cands = [i for i in others if len(hands_a[i]) < target_sizes[i]]
            if not cands:
                leftover.append(a)
                continue
            pick = min(cands, key=lambda i: (len(hands_a[i]) - target_sizes[i], rng.random()))
            hands_a[pick].append(a)

        # Convert aliases to simulated Card objects
        cid = 10000
        world: Dict[int, List[Card]] = {my_seat: [c.clone() for c in room.seats[my_seat].hand]}
        for i in others:
            wc: List[Card] = []
            for a in hands_a[i]:
                wc.append(_dh_card_from_alias(a, cid, room.exposed_counts))
                cid += 1
            world[i] = wc
        worlds.append(world)
    return worlds


def _dh_rollout_pick(
    hand: List[Card],
    lead: List[Card],
    current_trick: List[Tuple[int, List[Card]]],
    seat: int,
    leader: int,
    first_round: bool,
    base: int,
    qs_unseen_other: bool = False,
) -> List[Card]:
    """Fast tactical policy used inside DoubleHearts rollouts."""
    if not lead:
        # Lead safe low non-heart/non-pig card (avoid leading AS/KS into unseen QS!)
        has_qs = any(c.is_pig for c in hand)
        best = min(hand, key=lambda c: (
            100 if c.is_pig else (
                85 if (qs_unseen_other and not has_qs and c.suit == "S" and c.rank_value >= 13) else (
                    60 if c.is_transformer else (40 + c.rank_value if c.is_negative_heart else (20 if c.is_sheep else 0))
                )
            ),
            c.rank_value,
        ))
        return [best]

    ls = lead[0].suit
    same = [c for c in hand if c.suit == ls]
    if len(lead) == 1:
        pool = same if same else [c for c in hand if not (first_round and c.scoring_in_round_1)] or hand
        if len(pool) == 1:
            return pool
        trick_val = sum(_dh_card_val_fast(c, base) for _, cs in current_trick for c in cs)
        seats_behind = 3 - len(current_trick)
        has_qs_in_trick = any(c.is_pig for _, cs in current_trick for c in cs)
        has_safe_spade = ls == "S" and any(c.suit == "S" and c.rank_value < 12 for c in pool)
        has_qs = any(c.is_pig for c in hand)
        best_c = pool[0]
        best_sc = -1e9
        for c in pool:
            sim_plays = [cs for _, cs in current_trick] + [[c]]
            win = round_result(sim_plays, leader) == seat
            cv = _dh_card_val_fast(c, base)
            tot = trick_val + cv
            # Penalize exposing AS/KS while seats remain behind and QS is still unseen!
            pig_exposure_pen = 0.0
            if (
                ls == "S"
                and c.suit == "S"
                and c.rank_value >= 13
                and seats_behind > 0
                and qs_unseen_other
                and not has_qs
                and not has_qs_in_trick
                and has_safe_spade
                and win
            ):
                pig_exposure_pen = -110.0 * (1.0 + 0.25 * seats_behind)
            if win:
                sc = ((tot + 50) if tot > 0 else (tot - 40 + c.rank_value * 0.2)) + pig_exposure_pen
            else:
                # Shedding QS safely onto opponent's AS/KS is huge; otherwise dump high cards cautiously
                sc = (-cv * 1.4 if cv < 0 else (20 if c.is_transformer else 0)) + c.rank_value * 0.3
                if ls == "S" and c.suit == "S" and c.rank_value >= 13 and seats_behind > 0 and qs_unseen_other and not has_qs:
                    # Still safe ONLY if someone ahead already played higher — okay!
                    pass
            if sc > best_sc:
                best_sc = sc
                best_c = c
        return [best_c]

    # Pair follow
    if len(same) >= 2:
        by_a: Dict[str, List[Card]] = {}
        for c in same:
            by_a.setdefault(c.alias, []).append(c)
        pairs = [g[:2] for g in by_a.values() if len(g) >= 2]
        if pairs:
            return min(pairs, key=lambda p: p[0].rank_value)
        same_sorted = sorted(same, key=lambda c: c.rank_value)
        return same_sorted[:2]
    pool = [c for c in hand if c.suit != ls and not (first_round and c.scoring_in_round_1)]
    pool = sorted(pool, key=lambda c: _dh_card_val_fast(c, base))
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


def _dh_card_val_fast(c: Card, base: int = 10) -> float:
    return float(c.value(base))


def _dh_distinct_legal_plays(room: DoubleHeartsRoom, seat: int) -> List[List[Card]]:
    hand = room.seats[seat].hand
    lead = room.lead_cards
    if lead and len(lead) > 2:
        return [list(hand)]
    if not lead and can_mono_suit_sweep(hand, room.seat_voids, seat, room.first_round):
        return [list(hand)]
    seen: Set[Tuple[str, ...]] = set()
    plays: List[List[Card]] = []

    if not lead or len(lead) == 1:
        for c in hand:
            key = (c.alias,)
            if key in seen:
                continue
            if validate_play(hand, [c], lead, room.first_round) == ERR_NORMAL:
                seen.add(key)
                plays.append([c])
    if (not lead and not room.first_round) or len(lead) == 2:
        # Prioritize pairs and distinct combinations
        by_a: Dict[str, List[Card]] = {}
        for c in hand:
            by_a.setdefault(c.alias, []).append(c)
        for grp in by_a.values():
            if len(grp) >= 2:
                cand = [grp[0], grp[1]]
                key = (cand[0].alias, cand[1].alias)
                if key not in seen and validate_play(hand, cand, lead, room.first_round) == ERR_NORMAL:
                    seen.add(key)
                    plays.append(cand)
        if len(lead) == 2 and len(plays) < 16:
            reps = [grp[0] for grp in by_a.values()]
            for i in range(len(reps)):
                for j in range(i + 1, len(reps)):
                    cand = sort_cards([reps[i], reps[j]])
                    key = (cand[0].alias, cand[1].alias)
                    if key in seen:
                        continue
                    if validate_play(hand, cand, lead, room.first_round) == ERR_NORMAL:
                        seen.add(key)
                        plays.append(cand)
                        if len(plays) >= 18:
                            break
                if len(plays) >= 18:
                    break
    return plays or [[hand[0]]]


def ai_dh_play(room: DoubleHeartsRoom, seat: int, num_worlds: int = 32, max_horizon: int = 12) -> List[int]:
    """Risk-aware determinized evaluation for DoubleHearts maximizing relative final score."""
    plays = _dh_distinct_legal_plays(room, seat)
    if len(plays) == 1:
        return [c.card_id for c in plays[0]]

    # Exact fast-path on first lead
    if not room.lead_cards and room.first_round:
        return [c.card_id for c in plays[0]]

    worlds = _dh_sample_worlds(room, seat, num_worlds=num_worlds)
    cfg: GameConfig = room.config
    base_assets = {i: [c.clone() for c in room.seats[i].assets] for i in range(4)}

    # Detect opponent moon threat from public assets
    moon_opp = -1
    max_h = 0
    for i in range(4):
        if i == seat:
            continue
        hc = sum(1 for c in base_assets[i] if c.is_heart)
        if hc > max_h:
            max_h = hc
            moon_opp = i
    block_moon = max_h >= (7 if cfg.num_decks == 2 else 4)

    def _other_has_pig(hands_map: Dict[int, List[Card]], actor: int) -> bool:
        return any(c.is_pig for s_i, hs in hands_map.items() if s_i != actor for c in hs)

    def eval_action(action: List[Card], world: Dict[int, List[Card]]) -> float:
        hands = {i: [c.clone() for c in world[i]] for i in range(4)}
        assets = {i: [c.clone() for c in base_assets[i]] for i in range(4)}
        trick = [(s, [c.clone() for c in cs]) for s, cs in room.current_trick]
        leader = room.leader
        first_r = room.first_round
        lead = [c.clone() for c in room.lead_cards]

        # Apply candidate action for `seat`
        act_ids = {c.card_id for c in action}
        hands[seat] = [c for c in hands[seat] if c.card_id not in act_ids]
        act_clones = [c.clone() for c in action]
        if not lead:
            lead = [c.clone() for c in act_clones]
        trick.append((seat, act_clones))

        # Finish current trick
        cur = (seat + 1) % 4
        while len(trick) < 4:
            p = _dh_rollout_pick(hands[cur], lead, trick, cur, leader, first_r, cfg.base_score, _other_has_pig(hands, cur))
            pid = {c.card_id for c in p}
            hands[cur] = [c for c in hands[cur] if c.card_id not in pid]
            trick.append((cur, p))
            cur = (cur + 1) % 4

        winner = round_result([cs for _, cs in trick], leader)
        scored_won = [c for _, cs in trick for c in cs if c.is_scored]
        assets[winner].extend(scored_won)
        leader = winner
        first_r = False

        # Roll out up to `max_horizon` additional tricks (full frame when <=12 tricks remain!)
        for _ in range(max_horizon):
            if not hands[leader]:
                break
            trick = []
            lead = []
            cur = leader
            for _step in range(4):
                if not hands[cur]:
                    break
                p = _dh_rollout_pick(hands[cur], lead, trick, cur, leader, first_r, cfg.base_score, _other_has_pig(hands, cur))
                pid = {c.card_id for c in p}
                hands[cur] = [c for c in hands[cur] if c.card_id not in pid]
                if not lead:
                    lead = [c.clone() for c in p]
                trick.append((cur, p))
                cur = (cur + 1) % 4
            if len(trick) == 4:
                winner = round_result([cs for _, cs in trick], leader)
                assets[winner].extend([c for _, cs in trick for c in cs if c.is_scored])
                leader = winner

        scores = [compute_asset_score(assets[i], cfg) for i in range(4)]
        my_sc = scores[seat]
        avg_opp = sum(scores[i] for i in range(4) if i != seat) / 3.0
        val = my_sc - 0.5 * avg_opp
        if block_moon and moon_opp >= 0:
            if any(c.is_heart for c in assets[seat]) and sum(1 for c in base_assets[seat] if c.is_heart) == 0:
                val += 40.0
        return val

    # Seat-aware unseen QS counts across worlds (uses pinned exposed cards & trade memory!)
    played_seats_now = {s for s, _ in room.current_trick} | {seat}
    behind_seats = {i for i in range(4) if i not in played_seats_now}
    avg_qs_unseen = sum(sum(1 for s in range(4) if s != seat for c in w[s] if c.is_pig) for w in worlds) / max(1, len(worlds))
    avg_qs_behind = sum(sum(1 for s in behind_seats for c in w[s] if c.is_pig) for w in worlds) / max(1, len(worlds))
    has_qs = any(c.is_pig for c in room.seats[seat].hand)
    my_hand = room.seats[seat].hand
    seats_behind = len(behind_seats)
    has_qs_in_trick = any(c.is_pig for _, cs in room.current_trick for c in cs)
    has_safe_spade = any(c.suit == "S" and c.rank_value < 12 for c in my_hand)

    def bonus_fn(action: List[Card]) -> float:
        if len(action) != 1:
            return 0.0
        c = action[0]
        if not room.lead_cards:
            if avg_qs_unseen > 0.0 and not has_qs and c.suit == "S" and c.rank_value >= 13:
                return -70.0 * avg_qs_unseen
            if c.is_pig:
                return -35.0
            return 0.0
        # Following a single card: never volunteer AS/KS before QS holders if safe spades exist!
        if (
            len(room.lead_cards) == 1
            and room.lead_cards[0].suit == "S"
            and c.suit == "S"
            and c.rank_value >= 13
            and seats_behind > 0
            and avg_qs_behind > 0.0
            and not has_qs
            and not has_qs_in_trick
            and has_safe_spade
        ):
            # Check if this card would currently take the lead over trick so far
            if round_result([cs for _, cs in room.current_trick] + [[c]], room.leader) == seat:
                return -75.0 * avg_qs_behind * (1.0 + 0.25 * seats_behind)
        return 0.0

    # Uniform mean EV - mild downside tail penalty (eliminates single-world linear-t recency hijack!)
    best_action = plays[0]
    best_score = -1e18
    for act in plays:
        vals = [eval_action(act, w) for w in worlds]
        vals.sort()
        mean_v = sum(vals) / len(vals)
        tail_n = max(1, len(vals) // 5)
        cvar_low = sum(vals[:tail_n]) / tail_n
        score = 0.85 * mean_v + 0.15 * cvar_low + bonus_fn(act)
        if score > best_score:
            best_score = score
            best_action = act
    return [c.card_id for c in best_action]


# =====================================================================

# =====================================================================
# Shengji Advanced AI v2 (SO-ISMCTS + Bayesian + Pro Heuristics)
# =====================================================================
from shengji_ai import (  # noqa: E402,F401
    _sj_lead_candidates,
    _sj_sample_worlds,
    _sj_unseen_pool,
    ai_sj_bury,
    ai_sj_call,
    ai_sj_play,
    clone_sj_view_for_ai,
    decode_partner_signals,
)
