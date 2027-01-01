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

import importlib
import math
import os
import random
import re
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


def _ai_dh_trade_v1(room: DoubleHeartsRoom, seat: int) -> List[int]:
    info = room.seats[seat]
    return trade_rule(info.hand, room.config) if info is not None else []


def trade_rule(hand: List[Card], config: GameConfig) -> List[int]:
    """Select 3 cards to pass in DoubleHearts (void creation + danger shedding)."""
    if len(hand) < 3:
        return []
    suit_counts: Dict[str, int] = {s: 0 for s in SUITS}
    for c in hand:
        suit_counts[c.suit] += 1

    num_decks = config.num_decks
    hearts = [c for c in hand if c.is_heart]
    moon_threshold = 10 if num_decks == 2 else 6
    high_hearts = sum(1 for c in hearts if c.rank_value >= 11)
    trying_moon = len(hearts) >= moon_threshold and high_hearts >= (4 if num_decks == 2 else 2)

    has_pig = any(c.is_pig for c in hand)
    has_jd = any(c.is_sheep for c in hand)
    has_ad = sum(1 for c in hand if c.alias == "AD")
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
            # Protected QS with >= 4 low spades can be weaponized; otherwise pass urgently
            score += 48.0 if spades_below_q < 4 else -10.0
        if c.suit == "S" and c.rank_value >= 13 and not has_pig:
            score += 36.0 if spades_below_q < 3 else 18.0  # avoid catching opponents' QS
        if c.suit == "S" and c.rank_value < 12 and spades_above_q > 0 and has_pig:
            score -= 22.0  # keep low spades to cushion QS
        if c.is_sheep:
            score -= 75.0  # protect JD!
        if c.is_transformer:
            # Keep TC when strong/protected with JD+AD; pass TC when hand is dangerous
            if has_jd and has_ad >= 1 and not has_pig and len(hearts) <= 4:
                score -= 40.0
            elif has_pig or high_hearts >= 2 or len(hearts) >= (6 if num_decks == 2 else 3):
                score += 28.0
        if c.suit == "C" and c.alias == OPENER:
            score += 5.0
        # Reward voiding a short suit (<= 3 cards) to unlock safe discarding
        if suit_counts[c.suit] <= 3 and not c.is_sheep:
            score += (4 - suit_counts[c.suit]) * 12.0
        return (score, c.rank_value)

    ranked = sorted(hand, key=pass_value, reverse=True)
    return [c.card_id for c in ranked[:3]]


def _ai_dh_expose_v1(room: DoubleHeartsRoom, seat: int) -> List[int]:
    """Select which exposable cards (TC/JD/QS/AH) to expose for positive EV.

    Grounded in classic Gongzhu 卖牌 heuristics and real-match audits:
      - JD (羊): require long diamonds under AD/KD, so small diamonds can drain everyone else's
        before the sheep is cashed; J/K/A alone loses it
      - TC (变压器): expose with moon-like hands, clean protected JD, or long clean club hands
      - QS (猪): avoid mid-length/no-void hands (e.g. 5 spades, shortest side 6); expose when
        short with an immediate void, or long (8+ / cushioned 6+ with short side) with low spades
      - AH (红桃A): expose on strong moon hands (10+ with high/short support or AH pair) or very short safe AH
    """
    info = room.seats[seat]
    if info is None:
        return []
    hand = info.hand
    hearts = [c for c in hand if c.is_heart]
    diamonds = [c for c in hand if c.suit == "D"]
    spades = [c for c in hand if c.suit == "S"]
    clubs = [c for c in hand if c.suit == "C"]
    num_decks = room.config.num_decks

    ad_cnt = sum(1 for c in diamonds if c.alias == "AD")
    kd_cnt = sum(1 for c in diamonds if c.alias == "KD")
    qd_cnt = sum(1 for c in diamonds if c.alias == "QD")
    jd_cnt = sum(1 for c in diamonds if c.alias == "JD")
    ah_cnt = sum(1 for c in hearts if c.alias == "AH")
    qs_cnt = sum(1 for c in spades if c.alias == "QS")
    # Margin gained by exposing a lone JD, 1182 paired 2-deck frames of self-play: +58 +- 23 at these
    # lengths, -53 +- 20 below them. Also requiring a side-suit ace gave up gains (+123 +- 61 without one).
    drain_len = (7 if ad_cnt else 9) if num_decks == 2 else (4 if ad_cnt else 5)
    can_drain_diamonds = ad_cnt + kd_cnt >= 1 and len(diamonds) >= drain_len
    high_hearts = sum(1 for c in hearts if c.rank_value >= 11)
    neg_hearts = sum(1 for c in hearts if c.is_negative_heart)
    low_hearts = sum(1 for c in hearts if c.rank_value <= 4)
    has_jd = any(c.is_sheep for c in hand)
    has_qs = qs_cnt > 0
    high_spades = sum(1 for c in spades if c.rank_value >= 13)
    spades_below_q = sum(1 for c in spades if c.rank_value < 12)
    low_spades_tiny = sum(1 for c in spades if c.rank_value <= 8)
    short_non_spade = min(sum(1 for c in hand if c.suit == s) for s in ("C", "D", "H"))
    short_non_heart = min(sum(1 for c in hand if c.suit == s) for s in ("C", "D", "S"))
    clean_spades = (not has_qs) and high_spades == 0
    moon_like = (
        (len(hearts) >= (11 if num_decks == 2 else 6) and high_hearts >= (4 if num_decks == 2 else 2))
        or (
            len(hearts) >= (10 if num_decks == 2 else 6)
            and high_hearts >= (4 if num_decks == 2 else 2)
            and (short_non_heart <= 3 or ah_cnt >= 2)
        )
        or (
            len(hearts) >= (10 if num_decks == 2 else 6)
            and high_hearts >= (3 if num_decks == 2 else 2)
            and short_non_heart <= 3
            and clean_spades
        )
    )
    moon_tc_ready = (
        clean_spades
        and len(hearts) >= (12 if num_decks == 2 else 7)
        and high_hearts >= (5 if num_decks == 2 else 3)
    )

    chosen: List[int] = []
    for c in hand:
        if not c.is_exposable:
            continue
        if c.alias == "JD":
            if jd_cnt >= 2:
                # Pair of Sheep (JD,JD) is vulnerable to forced pair-follow wipeout against
                # any unseen higher diamond pair (QD,QD / KD,KD / AD,AD). Only expose when
                # mathematically immune to higher diamond pairs in 2-deck play.
                if num_decks == 2:
                    immune_higher_d_pairs = (
                        (ad_cnt >= 2)
                        or (ad_cnt >= 1 and kd_cnt >= 2)
                        or (ad_cnt >= 1 and kd_cnt >= 1 and qd_cnt >= 1)
                    )
                    protected_jd = immune_higher_d_pairs and can_drain_diamonds
                else:
                    protected_jd = can_drain_diamonds
            else:
                protected_jd = can_drain_diamonds
            if protected_jd:
                chosen.append(c.card_id)
        elif c.alias == "TC":
            strong_jd_clean = (
                has_jd
                and ad_cnt >= 1
                and clean_spades
                and high_hearts <= 1
                and len(hearts) <= (5 if num_decks == 2 else 3)
                and len(diamonds) >= (5 if num_decks == 2 else 3)
            )
            long_club_clean = (
                clean_spades
                and len(clubs) >= (8 if num_decks == 2 else 4)
                and len(hearts) <= (6 if num_decks == 2 else 3)
                and high_hearts <= (2 if num_decks == 2 else 1)
                and (short_non_spade <= 3 or ad_cnt >= 1 or len(clubs) >= (10 if num_decks == 2 else 5))
            )
            club_mid_clean = (
                clean_spades
                and high_hearts == 0
                and neg_hearts <= (4 if num_decks == 2 else 2)
                and len(clubs) >= (7 if num_decks == 2 else 4)
                and (short_non_spade <= 3 or ad_cnt >= 1)
            )
            void_clean = (
                clean_spades
                and short_non_spade <= 1
                and len(clubs) >= (6 if num_decks == 2 else 4)
                and high_hearts <= 1
                and len(hearts) <= (5 if num_decks == 2 else 3)
            )
            if moon_tc_ready or strong_jd_clean or long_club_clean or club_mid_clean or void_clean:
                chosen.append(c.card_id)
        elif c.alias == "AH":
            ah_pair_power = (
                ah_cnt >= 2
                and len(hearts) >= (8 if num_decks == 2 else 5)
                and high_hearts >= (3 if num_decks == 2 else 2)
                and (short_non_heart <= 2 or (ad_cnt >= 1 and len(diamonds) >= (6 if num_decks == 2 else 4)))
            )
            short_safe_ah = (
                len(hearts) <= 1
                or (len(hearts) <= 2 and low_hearts >= 1 and short_non_heart <= 1)
            )
            if moon_like or ah_pair_power or short_safe_ah:
                chosen.append(c.card_id)
        elif c.alias == "QS":
            # Avoid exposing QS in mid-length spades with no short side suit (e.g. 5 spades, shortest side 6).
            escape_short = (
                high_spades == 0
                and len(spades) <= (2 if num_decks == 2 else 1)
                and short_non_spade <= (0 if qs_cnt >= 2 else 1)
            )
            escape_long = (
                len(spades) >= (8 if num_decks == 2 else 5)
                and spades_below_q >= (5 if num_decks == 2 else 3)
                and low_spades_tiny >= (3 if num_decks == 2 else 2)
                and (
                    high_spades == 0
                    or (len(spades) >= (9 if num_decks == 2 else 6) and low_spades_tiny >= (4 if num_decks == 2 else 2))
                )
            )
            escape_cushion = (
                high_spades == 0
                and short_non_spade <= 2
                and len(spades) >= (6 if num_decks == 2 else 4)
                and low_spades_tiny >= (3 if num_decks == 2 else 2)
                and qs_cnt == 1
            )
            if has_qs and (escape_short or escape_long or escape_cushion):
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


def _dh_void_splits(
    group_sizes: Sequence[Tuple[Tuple[int, ...], int]],
    capacity: Sequence[int],
) -> Tuple[List[Tuple[Tuple[int, ...], ...]], List[int]]:
    """Enumerate how many cards of each group every hidden seat can take.

    A group is (seat slots allowed to hold it, number of cards); the sizes add up to the total
    capacity. Each split is weighted by the number of deals it stands for, so drawing a split and
    then dealing each shuffled group is uniform over exactly the deals that respect every void.
    """
    splits: List[Tuple[Tuple[int, ...], ...]] = []
    weights: List[int] = []

    def fill(gi: int, left: Tuple[int, ...], ways: int, chosen: Tuple[Tuple[int, ...], ...]) -> None:
        if gi == len(group_sizes):
            if not any(left):
                splits.append(chosen)
                weights.append(ways)
            return
        allowed, size = group_sizes[gi]
        if gi == len(group_sizes) - 1:
            # The last group has to fill exactly the slots that are still open
            row = tuple(left[k] for k in allowed)
            if sum(row) == size == sum(left):
                for n in row:
                    ways *= math.comb(size, n)
                    size -= n
                splits.append(chosen + (row,))
                weights.append(ways)
            return

        def split(ai: int, rest: int, cap: Tuple[int, ...], w: int, row: Tuple[int, ...]) -> None:
            if ai == len(allowed) - 1:
                slot = allowed[ai]
                if rest <= cap[slot]:
                    fill(gi + 1, cap[:slot] + (cap[slot] - rest,) + cap[slot + 1:], w, chosen + (row + (rest,),))
                return
            slot = allowed[ai]
            for n in range(min(rest, cap[slot]) + 1):
                split(ai + 1, rest - n, cap[:slot] + (cap[slot] - n,) + cap[slot + 1:],
                      w * math.comb(rest, n), row + (n,))

        if allowed:
            split(0, size, left, ways, ())

    fill(0, tuple(capacity), 1, ())
    return splits, weights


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
    capacity = [target_sizes[i] - len(fixed_assignments[i]) for i in others]

    # Group the unseen cards by which seats can still hold them (most restricted groups first)
    groups: Dict[Tuple[int, ...], List[str]] = {}
    for a in base_pool:
        allowed = tuple(k for k, i in enumerate(others) if a[1] not in voids[i])
        groups.setdefault(allowed, []).append(a)
    group_keys = sorted(groups, key=lambda k: (len(k), k))
    splits: List[Tuple[Tuple[int, ...], ...]] = []
    weights: List[int] = []
    # In a real game the unseen cards exactly fill the hidden hands, and the true deal is always
    # one of the splits. Only hand-built partial positions take the best-effort path below.
    if len(base_pool) == sum(capacity):
        splits, weights = _dh_void_splits([(k, len(groups[k])) for k in group_keys], capacity)

    worlds: List[Dict[int, List[Card]]] = []
    for _ in range(num_worlds):
        hands_a: Dict[int, List[str]] = {i: list(fixed_assignments[i]) for i in others}
        if splits:
            chosen = splits[0] if len(splits) == 1 else rng.choices(splits, weights)[0]
            for allowed, row in zip(group_keys, chosen):
                cards = list(groups[allowed])
                rng.shuffle(cards)
                pos = 0
                for k, n in zip(allowed, row):
                    hands_a[others[k]].extend(cards[pos:pos + n])
                    pos += n
        else:
            pool = list(base_pool)
            rng.shuffle(pool)
            for a in pool:
                open_seats = [i for i in others if len(hands_a[i]) < target_sizes[i]]
                cands = [i for i in open_seats if a[1] not in voids[i]] or open_seats
                if cands:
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


def _dh_tc_marginal_value(
    winner_sc: float,
    winner_non_tc_cnt: int,
    winner_tc_cnt: int,
    winner_tc_max_exp: int,
    tc_card: Card,
    cfg: GameConfig,
) -> float:
    """Estimated marginal score impact of awarding `tc_card` (TC) to a seat."""
    old_mult = (
        1.0 + winner_tc_max_exp * cfg.mult_exp + winner_tc_cnt * cfg.mult_get
        if winner_tc_cnt > 0
        else 1.0
    )
    new_max_exp = max(winner_tc_max_exp, tc_card.exposed) if winner_tc_cnt > 0 else tc_card.exposed
    new_mult = 1.0 + new_max_exp * cfg.mult_exp + (winner_tc_cnt + 1) * cfg.mult_get
    dm = new_mult - old_mult
    if winner_non_tc_cnt <= 0:
        # Holding TC with 0 scoring cards yet carries heavy multiplier risk against future negative points
        # (avg non-TC base pool in 2-deck DH is -400 => -100/player; use -90 * v_scale * dm).
        v_scale = cfg.base_score / 10.0
        return -90.0 * v_scale * dm
    base_est = winner_sc / old_mult if old_mult > 1e-6 else winner_sc
    return base_est * dm


def _dh_trick_marginal_ev(
    cards: Sequence[Card],
    winner_sc: float,
    winner_non_tc_cnt: int,
    winner_tc_cnt: int,
    winner_tc_max_exp: int,
    cfg: GameConfig,
    winner_hearts: int = 0,
    moon_threat: int = -1,
    winner_seat: int = -1,
) -> float:
    """Marginal EV for `winner_seat` receiving `cards` (TC evaluated against winner's score!)."""
    mult = (
        1.0 + winner_tc_max_exp * cfg.mult_exp + winner_tc_cnt * cfg.mult_get
        if winner_tc_cnt > 0
        else 1.0
    )
    val = 0.0
    tc_cnt = winner_tc_cnt
    tc_max_exp = winner_tc_max_exp
    non_tc = winner_non_tc_cnt
    base = cfg.base_score
    for c in cards:
        if c.is_transformer:
            val += _dh_tc_marginal_value(winner_sc, non_tc, tc_cnt, tc_max_exp, c, cfg)
            tc_max_exp = max(tc_max_exp, c.exposed) if tc_cnt > 0 else c.exposed
            tc_cnt += 1
        elif c.is_sheep:
            val += c.value(base) * mult
            non_tc += 1
        elif c.is_pig:
            val += c.value(base) * mult
            non_tc += 1
        elif c.is_negative_heart:
            hv = c.value(base) * mult
            if winner_seat == moon_threat and winner_hearts >= (10 if cfg.num_decks == 2 else 5):
                # Do not blindly assume a moon threat minds receiving hearts
                val += abs(hv) * 0.35
            else:
                val += hv
            non_tc += 1
    return val


def _dh_discard_score(
    c: Card,
    win_seat: int,
    actor_seat: int,
    asset_scores: Sequence[float],
    asset_non_tc: Sequence[int],
    asset_tc_cnt: Sequence[int],
    asset_tc_exp: Sequence[int],
    asset_hearts: Sequence[int],
    moon_threat: int,
    cfg: GameConfig,
    actor_has_qs: bool,
) -> float:
    """Score for shedding `c` onto `win_seat` when losing a trick (higher = better to shed)."""
    base = cfg.base_score
    if c.is_pig:
        return abs(c.value(base)) * 1.6 + 20.0
    if c.is_sheep:
        return -c.value(base) * 1.5 - 30.0
    if c.is_transformer:
        marg = _dh_tc_marginal_value(
            asset_scores[win_seat],
            asset_non_tc[win_seat],
            asset_tc_cnt[win_seat],
            asset_tc_exp[win_seat],
            c,
            cfg,
        )
        # Positive marginal for opponent => terrible to gift them; negative => great attack!
        return -marg * 1.15
    if c.is_negative_heart:
        h_val = abs(c.value(base))
        if win_seat == moon_threat and asset_hearts[win_seat] >= (10 if cfg.num_decks == 2 else 5):
            return -h_val * 0.65 - 15.0  # avoid feeding a moon shooter!
        return h_val * 1.35 + c.rank_value * 0.3
    if c.is_heart:
        if win_seat == moon_threat and asset_hearts[win_seat] >= (10 if cfg.num_decks == 2 else 5):
            return -18.0
        return 1.5
    if c.suit == "S" and c.rank_value >= 13 and not actor_has_qs:
        return 24.0 + (c.rank_value - 12) * 6.0  # shed dangerous AS/KS!
    if c.suit == "S" and c.rank_value < 12 and actor_has_qs:
        return -6.0 + c.rank_value * 0.2  # preserve low spades to cushion own QS
    return c.rank_value * 1.5  # prefer discarding highest non-scored single card over small duckers


def _dh_rollout_pick(
    hand: List[Card],
    lead: List[Card],
    current_trick: List[Tuple[int, List[Card]]],
    seat: int,
    leader: int,
    first_round: bool,
    cfg: GameConfig,
    qs_unseen_other: bool = False,
    asset_scores: Optional[Sequence[float]] = None,
    asset_non_tc: Optional[Sequence[int]] = None,
    asset_tc_cnt: Optional[Sequence[int]] = None,
    asset_tc_exp: Optional[Sequence[int]] = None,
    asset_hearts: Optional[Sequence[int]] = None,
    voids: Optional[Sequence[Set[str]]] = None,
    moon_threat: int = -1,
) -> List[Card]:
    """Tactical heuristic policy used inside DoubleHearts rollouts (inspired by MrGreed & Hearts AI)."""
    base = cfg.base_score
    a_sc = asset_scores if asset_scores is not None else (0.0, 0.0, 0.0, 0.0)
    a_ntc = asset_non_tc if asset_non_tc is not None else (0, 0, 0, 0)
    a_tcc = asset_tc_cnt if asset_tc_cnt is not None else (0, 0, 0, 0)
    a_tce = asset_tc_exp if asset_tc_exp is not None else (0, 0, 0, 0)
    a_h = asset_hearts if asset_hearts is not None else (0, 0, 0, 0)

    has_qs = any(c.is_pig for c in hand)
    my_sc = a_sc[seat]

    if not lead:
        has_d_ctrl = any(c.suit == "D" and c.rank_value >= 13 for c in hand)
        my_hearts = sum(1 for c in hand if c.is_heart)
        trying_moon = my_hearts >= (11 if cfg.num_decks == 2 else 6) and a_h[seat] >= (6 if cfg.num_decks == 2 else 3)

        def _lead_cost(c: Card) -> Tuple[float, int]:
            cost = 0.0
            if c.is_pig:
                cost = 140.0
            elif c.is_transformer:
                cost = 115.0 if my_sc <= 0 else 80.0
            elif qs_unseen_other and c.suit == "S" and c.rank_value >= 13:
                cost = 100.0
            elif c.is_sheep and not has_d_ctrl:
                cost = 90.0
            elif c.is_negative_heart and not trying_moon:
                cost = (75.0 if c.rank_value >= 11 else 45.0) + c.rank_value
            elif c.is_heart and not trying_moon:
                cost = 25.0 + c.rank_value
            elif voids is not None and my_sc > -100 and not trying_moon and all(
                c.suit in voids[o] for o in range(4) if o != seat
            ):
                # Avoid repeatedly leading a suit all 3 opponents are void in when holding safe exits
                cost = 40.0 + c.rank_value * 0.2
            else:
                cost = c.rank_value * 0.5
            return (cost, c.rank_value)

        return [min(hand, key=_lead_cost)]

    ls = lead[0].suit
    same = [c for c in hand if c.suit == ls]
    if len(lead) == 1:
        if not same:
            pool = [c for c in hand if not (first_round and c.scoring_in_round_1)] or hand
            if len(pool) == 1:
                return pool
            cur_win = round_result([cs for _, cs in current_trick], leader)
            return [
                max(
                    pool,
                    key=lambda c: _dh_discard_score(
                        c, cur_win, seat, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_threat, cfg, has_qs
                    ),
                )
            ]

        if len(same) == 1:
            return same
        seats_behind = 3 - len(current_trick)
        has_qs_in_trick = any(c.is_pig for _, cs in current_trick for c in cs)
        has_safe_spade = ls == "S" and any(c.suit == "S" and c.rank_value < 12 for c in same)
        trick_cards = [c for _, cs in current_trick for c in cs]
        cur_win = round_result([cs for _, cs in current_trick], leader)
        best_c = same[0]
        best_sc = -1e18
        for c in same:
            sim_plays = [cs for _, cs in current_trick] + [[c]]
            win_seat = round_result(sim_plays, leader)
            win = win_seat == seat
            if win:
                marg = _dh_trick_marginal_ev(
                    trick_cards + [c],
                    a_sc[seat],
                    a_ntc[seat],
                    a_tcc[seat],
                    a_tce[seat],
                    cfg,
                    a_h[seat],
                    moon_threat,
                    seat,
                )
                pig_exposure_pen = 0.0
                if (
                    ls == "S"
                    and c.suit == "S"
                    and c.rank_value >= 13
                    and seats_behind > 0
                    and qs_unseen_other
                    and not has_qs_in_trick
                    and has_safe_spade
                ):
                    pig_exposure_pen = -110.0 * (1.0 + 0.25 * seats_behind)
                sc = (marg + 35.0 if marg > 0 else marg - 42.0 + c.rank_value * 0.2) + pig_exposure_pen
            else:
                sc = _dh_discard_score(
                    c, cur_win, seat, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_threat, cfg, has_qs
                )
            if sc > best_sc:
                best_sc = sc
                best_c = c
        return [best_c]

    # Pair follow: evaluate capturing positive pair tricks (e.g., JD,JD!) vs ducking negative ones
    cur_win = round_result([cs for _, cs in current_trick], leader)
    trick_cards = [c for _, cs in current_trick for c in cs]
    cands: List[List[Card]] = []
    if len(same) >= 2:
        by_a: Dict[str, List[Card]] = {}
        for c in same:
            by_a.setdefault(c.alias, []).append(c)
        pairs = sorted([g[:2] for g in by_a.values() if len(g) >= 2], key=lambda p: p[0].rank_value)
        if pairs:
            cands.append(pairs[0])
            if len(pairs) > 1:
                cands.append(pairs[-1])
        else:
            same_sorted = sorted(same, key=lambda c: c.rank_value)
            cands.append(same_sorted[:2])
            if len(same_sorted) > 2:
                cands.append(same_sorted[-2:])
    else:
        pool = [c for c in hand if c.suit != ls and not (first_round and c.scoring_in_round_1)]
        pool.sort(
            key=lambda c: _dh_discard_score(
                c, cur_win, seat, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_threat, cfg, has_qs
            ),
            reverse=True,
        )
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

    best_p = cands[0]
    best_sc = -1e18
    for p in cands:
        sim_plays = [cs for _, cs in current_trick] + [p]
        win_seat = round_result(sim_plays, leader)
        if win_seat == seat:
            marg = _dh_trick_marginal_ev(
                trick_cards + p,
                a_sc[seat],
                a_ntc[seat],
                a_tcc[seat],
                a_tce[seat],
                cfg,
                a_h[seat],
                moon_threat,
                seat,
            )
            sc = marg + 30.0 if marg > 0 else marg - 40.0
        else:
            sc = sum(
                _dh_discard_score(c, cur_win, seat, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_threat, cfg, has_qs)
                for c in p
            )
        if sc > best_sc:
            best_sc = sc
            best_p = p
    return best_p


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
    if not lead or len(lead) == 2:  # the opener may also lead a pair of 2C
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
        if len(lead) == 2:
            ls = lead[0].suit
            same_reps = [grp[0] for grp in by_a.values() if grp[0].suit == ls]
            if len(same_reps) >= 2:
                all_nonpair: List[List[Card]] = []
                for i in range(len(same_reps)):
                    for j in range(i + 1, len(same_reps)):
                        cand = sort_cards([same_reps[i], same_reps[j]])
                        key = (cand[0].alias, cand[1].alias)
                        if key in seen:
                            continue
                        if validate_play(hand, cand, lead, room.first_round) == ERR_NORMAL:
                            all_nonpair.append(cand)
                safe_np = [
                    p for p in all_nonpair
                    if all(not c.is_sheep and not c.is_pig and not c.is_transformer and not c.is_negative_heart for c in p)
                ]
                other_np = [p for p in all_nonpair if p not in safe_np]
                safe_np.sort(key=lambda p: (p[0].rank_value + p[1].rank_value, p[1].rank_value))
                # Always keep a balanced span (low, mid, high, and low+high) so no range is truncated away.
                picked_np: List[List[Card]] = []
                def _add_np(cand: List[Card]) -> None:
                    k = (cand[0].alias, cand[1].alias)
                    if k not in seen:
                        seen.add(k)
                        plays.append(cand)
                        picked_np.append(cand)
                if len(safe_np) <= 14:
                    for p in safe_np:
                        _add_np(p)
                else:
                    # Include lowest, highest, and evenly spaced combos across the full sorted spectrum
                    idxs = sorted({
                        0, 1, len(safe_np) - 2, len(safe_np) - 1,
                        *[int(round(t * (len(safe_np) - 1) / 9)) for t in range(10)],
                    })
                    for idx in idxs:
                        _add_np(safe_np[idx])
                    # Also ensure lowest+highest and highest pair around top rank are available
                    low_c = min(same_reps, key=lambda c: (1 if (c.is_sheep or c.is_pig or c.is_transformer or c.is_negative_heart) else 0, c.rank_value))
                    hi_safe = [c for c in same_reps if not c.is_sheep and not c.is_pig and not c.is_transformer and not c.is_negative_heart]
                    if hi_safe:
                        hi_c = max(hi_safe, key=lambda c: c.rank_value)
                        if hi_c.alias != low_c.alias:
                            lh = sort_cards([low_c, hi_c])
                            if validate_play(hand, lh, lead, room.first_round) == ERR_NORMAL:
                                _add_np(lh)
                # Keep representative special-card combos (e.g. lowest mate with each special alias)
                seen_spec: Set[str] = set()
                other_np.sort(key=lambda p: (p[0].rank_value + p[1].rank_value, p[1].rank_value))
                for p in other_np:
                    if not safe_np and len(picked_np) < 16:
                        _add_np(p)
                        continue
                    spec = tuple(sorted(c.alias for c in p if c.is_sheep or c.is_pig or c.is_transformer or c.is_negative_heart))
                    sk = ",".join(spec)
                    if sk not in seen_spec and len(plays) < 28:
                        seen_spec.add(sk)
                        _add_np(p)
            else:
                same_cards = [c for c in hand if c.suit == ls]
                if len(same_cards) >= 2:
                    pass  # Only repeated ranks of ls (pairs already added above).
                else:
                    # Void or partial void: keep distinct legal discards, prioritizing QS-shed & safe non-JD cards.
                    out_reps = [grp[0] for grp in by_a.values() if grp[0].suit != ls]
                    out_reps.sort(
                        key=lambda c: (
                            0 if c.is_pig else (1 if (not c.is_sheep and not c.is_transformer and not c.is_negative_heart) else (2 if c.is_negative_heart else 3)),
                            -c.rank_value,
                        )
                    )
                    if len(same_cards) == 1:
                        base_c = same_cards[0]
                        for oc in out_reps:
                            cand = sort_cards([base_c, oc])
                            key = (cand[0].alias, cand[1].alias)
                            if key in seen:
                                continue
                            if validate_play(hand, cand, lead, room.first_round) == ERR_NORMAL:
                                seen.add(key)
                                plays.append(cand)
                                if len(plays) >= 20:
                                    break
                    else:
                        # Full void: test pairs first (already added above), then top diverse non-pair combos
                        for i in range(min(len(out_reps), 8)):
                            for j in range(i + 1, min(len(out_reps), 8)):
                                cand = sort_cards([out_reps[i], out_reps[j]])
                                key = (cand[0].alias, cand[1].alias)
                                if key in seen:
                                    continue
                                if validate_play(hand, cand, lead, room.first_round) == ERR_NORMAL:
                                    seen.add(key)
                                    plays.append(cand)
                                    if len(plays) >= 22:
                                        break
                            if len(plays) >= 22:
                                break
    return plays or [[hand[0]]]


# Compact integer tables for fast DoubleHearts rollouts (10-15x faster than Card objects).
# code = ((suit_idx * 13 + (rank_val - 2)) * 3) + exposed   in 0..155  (C=0, D=1, S=2, H=3)
_DH_SUIT_INT = {"C": 0, "D": 1, "S": 2, "H": 3}
_DH_I_SUIT = [0] * 156
_DH_I_RANK = [0] * 156
_DH_I_ALIAS = [0] * 156
_DH_I_EXP = [0] * 156
_DH_I_KIND = [0] * 156  # 0=plain, 1=TC, 2=JD, 4=QS, 8=negH, 16=lowH
_DH_I_R1_BAN = [False] * 156
_DH_I_UNIT_VAL = [0] * 156  # value for base_score=10; scale by base_score / 10.0

for _s in range(4):
    for _r in range(2, 15):
        _ai = _s * 13 + (_r - 2)
        for _e in range(3):
            _cc = _ai * 3 + _e
            _DH_I_SUIT[_cc] = _s
            _DH_I_RANK[_cc] = _r
            _DH_I_ALIAS[_cc] = _ai
            _DH_I_EXP[_cc] = _e
            if _s == 0 and _r == 10:
                _DH_I_KIND[_cc] = 1
                _DH_I_UNIT_VAL[_cc] = 50 << _e
            elif _s == 1 and _r == 11:
                _DH_I_KIND[_cc] = 2
                _DH_I_UNIT_VAL[_cc] = 100 << _e
                _DH_I_R1_BAN[_cc] = True
            elif _s == 2 and _r == 12:
                _DH_I_KIND[_cc] = 4
                _DH_I_UNIT_VAL[_cc] = -100 << _e
                _DH_I_R1_BAN[_cc] = True
            elif _s == 3 and _r > 4:
                _DH_I_KIND[_cc] = 8
                _v = -10 + (-10 * (_r - 10) if _r >= 11 else 0)
                _DH_I_UNIT_VAL[_cc] = _v << _e
                _DH_I_R1_BAN[_cc] = True
            elif _s == 3:
                _DH_I_KIND[_cc] = 16


def _dh_card_code(c: Card) -> int:
    return (_DH_SUIT_INT[c.suit] * 13 + (c.rank_value - 2)) * 3 + min(2, c.exposed)


def _dh_i_winner(tcodes: List[List[int]], leader: int) -> int:
    lead = tcodes[0]
    ll = len(lead)
    n = len(tcodes)
    if ll > 2:
        return leader & 3
    ls = _DH_I_SUIT[lead[0]]
    if ll == 1:
        br = _DH_I_RANK[lead[0]]
        wo = 0
        for i in range(1, n):
            cc = tcodes[i][0]
            if _DH_I_SUIT[cc] == ls:
                r = _DH_I_RANK[cc]
                if r > br:
                    br = r
                    wo = i
        return (leader + wo) & 3
    p0, p1 = lead[0], lead[1]
    if _DH_I_ALIAS[p0] != _DH_I_ALIAS[p1]:
        return leader & 3
    br = _DH_I_RANK[p0]
    best_pair = True
    non_d = ls != 1
    wo = 0
    for i in range(1, n):
        pl = tcodes[i]
        a, b = pl[0], pl[1]
        if _DH_I_SUIT[a] != ls or _DH_I_SUIT[b] != ls:
            continue
        ra, rb = _DH_I_RANK[a], _DH_I_RANK[b]
        mr = ra if ra >= rb else rb
        cp = ra == rb
        if (mr > br and best_pair == cp) or (non_d and best_pair and not cp):
            br = mr
            wo = i
            best_pair = cp
    return (leader + wo) & 3


def _dh_i_tc_marg(w_sc: float, w_ntc: int, w_tcc: int, w_tce: int, tc_exp: int, mult_exp: float, mult_get: float, v_scale: float = 1.0) -> float:
    om = (1.0 + w_tce * mult_exp + w_tcc * mult_get) if w_tcc > 0 else 1.0
    nme = tc_exp if (w_tcc == 0 or tc_exp > w_tce) else w_tce
    nm = 1.0 + nme * mult_exp + (w_tcc + 1) * mult_get
    dm = nm - om
    if w_ntc <= 0:
        return -90.0 * v_scale * dm
    return (w_sc / om if om > 1e-6 else w_sc) * dm


def _dh_i_discard_sc(
    cc: int,
    ws: int,
    a_sc: List[float],
    a_ntc: List[int],
    a_tcc: List[int],
    a_tce: List[int],
    a_h: List[int],
    moon_t: int,
    has_qs: bool,
    v_scale: float,
    mult_exp: float,
    mult_get: float,
    moon_feed_h: int,
) -> float:
    k = _DH_I_KIND[cc]
    if k == 4:
        return (-_DH_I_UNIT_VAL[cc] * v_scale) * 1.6 + 20.0
    if k == 2:
        return -(_DH_I_UNIT_VAL[cc] * v_scale) * 1.5 - 30.0
    if k == 1:
        return -_dh_i_tc_marg(a_sc[ws], a_ntc[ws], a_tcc[ws], a_tce[ws], _DH_I_EXP[cc], mult_exp, mult_get, v_scale) * 1.15
    if k == 8:
        hv = -(_DH_I_UNIT_VAL[cc] * v_scale)
        if ws == moon_t and a_h[ws] >= moon_feed_h:
            return -hv * 0.65 - 15.0
        return hv * 1.35 + _DH_I_RANK[cc] * 0.3
    if k == 16:
        if ws == moon_t and a_h[ws] >= moon_feed_h:
            return -18.0
        return 1.5
    su = _DH_I_SUIT[cc]
    r = _DH_I_RANK[cc]
    if su == 2 and r >= 13 and not has_qs:
        return 24.0 + (r - 12) * 6.0
    if su == 2 and r < 12 and has_qs:
        return -6.0 + r * 0.2
    return r * 1.5


def _dh_i_trick_ev(
    cards: List[int],
    w_sc: float,
    w_ntc: int,
    w_tcc: int,
    w_tce: int,
    w_h: int,
    moon_t: int,
    ws: int,
    v_scale: float,
    mult_exp: float,
    mult_get: float,
    moon_feed_h: int,
) -> float:
    m = (1.0 + w_tce * mult_exp + w_tcc * mult_get) if w_tcc > 0 else 1.0
    val = 0.0
    tcc = w_tcc
    tce = w_tce
    ntc = w_ntc
    for cc in cards:
        k = _DH_I_KIND[cc]
        if k == 1:
            ce = _DH_I_EXP[cc]
            val += _dh_i_tc_marg(w_sc, ntc, tcc, tce, ce, mult_exp, mult_get, v_scale)
            if tcc == 0 or ce > tce:
                tce = ce
            tcc += 1
        elif k == 2 or k == 4:
            val += (_DH_I_UNIT_VAL[cc] * v_scale) * m
            ntc += 1
        elif k == 8:
            hv = (_DH_I_UNIT_VAL[cc] * v_scale) * m
            val += (-hv * 0.35) if (ws == moon_t and w_h >= moon_feed_h) else hv
            ntc += 1
    return val


def _dh_i_rollout_pick(
    hand: List[int],
    lead: List[int],
    tcodes: List[List[int]],
    seat: int,
    leader: int,
    first_r: bool,
    qs_unseen_other: bool,
    a_sc: List[float],
    a_ntc: List[int],
    a_tcc: List[int],
    a_tce: List[int],
    a_h: List[int],
    voids: List[int],
    moon_t: int,
    v_scale: float,
    mult_exp: float,
    mult_get: float,
    moon_try_h: int,
    moon_try_got: int,
    moon_feed_h: int,
) -> List[int]:
    has_qs = False
    h_cnt = 0
    has_d_ctrl = False
    for cc in hand:
        k = _DH_I_KIND[cc]
        if k == 4:
            has_qs = True
        elif _DH_I_SUIT[cc] == 3:
            h_cnt += 1
        elif _DH_I_SUIT[cc] == 1 and _DH_I_RANK[cc] >= 13:
            has_d_ctrl = True

    if not lead:
        my_sc = a_sc[seat]
        trying_moon = h_cnt >= moon_try_h and a_h[seat] >= moon_try_got
        all_v_mask = voids[(seat + 1) & 3] & voids[(seat + 2) & 3] & voids[(seat + 3) & 3]
        best_c = hand[0]
        best_key = (1e18, 99)
        for cc in hand:
            k = _DH_I_KIND[cc]
            su = _DH_I_SUIT[cc]
            r = _DH_I_RANK[cc]
            if k == 4:
                cost = 140.0
            elif k == 1:
                cost = 115.0 if my_sc <= 0 else 80.0
            elif qs_unseen_other and su == 2 and r >= 13:
                cost = 100.0
            elif k == 2 and not has_d_ctrl:
                cost = 90.0
            elif k == 8 and not trying_moon:
                cost = (75.0 if r >= 11 else 45.0) + r
            elif k == 16 and not trying_moon:
                cost = 25.0 + r
            elif my_sc > -100 and not trying_moon and (all_v_mask & (1 << su)):
                cost = 40.0 + r * 0.2
            else:
                cost = r * 0.5
            ck = (cost, r)
            if ck < best_key:
                best_key = ck
                best_c = cc
        return [best_c]

    ls = _DH_I_SUIT[lead[0]]
    same = [cc for cc in hand if _DH_I_SUIT[cc] == ls]
    if len(lead) == 1:
        if not same:
            pool = ([cc for cc in hand if not _DH_I_R1_BAN[cc]] or hand) if first_r else hand
            if len(pool) == 1:
                return [pool[0]]
            cw = _dh_i_winner(tcodes, leader)
            best_c = pool[0]
            best_s = -1e18
            for cc in pool:
                sc = _dh_i_discard_sc(cc, cw, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_t, has_qs, v_scale, mult_exp, mult_get, moon_feed_h)
                if sc > best_s:
                    best_s = sc
                    best_c = cc
            return [best_c]
        if len(same) == 1:
            return [same[0]]
        behind = 3 - len(tcodes)
        qs_in = False
        tcards: List[int] = []
        for cs in tcodes:
            for tc in cs:
                tcards.append(tc)
                if _DH_I_KIND[tc] == 4:
                    qs_in = True
        has_safe_s = ls == 2 and any(_DH_I_RANK[x] < 12 for x in same)
        cw = _dh_i_winner(tcodes, leader)
        br = _DH_I_RANK[tcodes[0][0]]
        for i in range(1, len(tcodes)):
            tc = tcodes[i][0]
            if _DH_I_SUIT[tc] == ls and _DH_I_RANK[tc] > br:
                br = _DH_I_RANK[tc]
        best_c = same[0]
        best_s = -1e18
        for cc in same:
            r = _DH_I_RANK[cc]
            if r > br:
                tcards.append(cc)
                marg = _dh_i_trick_ev(tcards, a_sc[seat], a_ntc[seat], a_tcc[seat], a_tce[seat], a_h[seat], moon_t, seat, v_scale, mult_exp, mult_get, moon_feed_h)
                tcards.pop()
                pen = (-110.0 * (1.0 + 0.25 * behind)) if (ls == 2 and r >= 13 and behind > 0 and qs_unseen_other and not qs_in and has_safe_s) else 0.0
                sc = (marg + 35.0 if marg > 0 else marg - 42.0 + r * 0.2) + pen
            else:
                sc = _dh_i_discard_sc(cc, cw, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_t, has_qs, v_scale, mult_exp, mult_get, moon_feed_h)
            if sc > best_s:
                best_s = sc
                best_c = cc
        return [best_c]

    cw = _dh_i_winner(tcodes, leader)
    if len(same) < 2:
        pool = [cc for cc in hand if _DH_I_SUIT[cc] != ls and (not first_r or not _DH_I_R1_BAN[cc])]
        pool.sort(key=lambda cc: _dh_i_discard_sc(cc, cw, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_t, has_qs, v_scale, mult_exp, mult_get, moon_feed_h), reverse=True)
        chosen = list(same)
        for cc in pool:
            if len(chosen) >= 2:
                break
            chosen.append(cc)
        if len(chosen) < 2:
            rem_hand = list(hand)
            for c_ch in chosen:
                rem_hand.remove(c_ch)
            for cc in rem_hand:
                chosen.append(cc)
                if len(chosen) >= 2:
                    break
        return chosen

    by_ai: Dict[int, List[int]] = {}
    for cc in same:
        by_ai.setdefault(cc // 3, []).append(cc)
    pairs = sorted([g[:2] for g in by_ai.values() if len(g) >= 2], key=lambda pr: _DH_I_RANK[pr[0]])
    cands: List[List[int]] = []
    if pairs:
        cands.append(pairs[0])
        if len(pairs) > 1:
            cands.append(pairs[-1])
    else:
        ss = sorted(same, key=lambda cc: _DH_I_RANK[cc])
        cands.append(ss[:2])
        if len(ss) > 2:
            cands.append(ss[-2:])

    tcards = [tc for cs in tcodes for tc in cs]
    best_p = cands[0]
    best_s = -1e18
    for pl in cands:
        tcodes.append(pl)
        ws = _dh_i_winner(tcodes, leader)
        tcodes.pop()
        if ws == seat:
            marg = _dh_i_trick_ev(tcards + pl, a_sc[seat], a_ntc[seat], a_tcc[seat], a_tce[seat], a_h[seat], moon_t, seat, v_scale, mult_exp, mult_get, moon_feed_h)
            sc = marg + 30.0 if marg > 0 else marg - 40.0
        else:
            sc = (
                _dh_i_discard_sc(pl[0], cw, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_t, has_qs, v_scale, mult_exp, mult_get, moon_feed_h)
                + _dh_i_discard_sc(pl[1], cw, a_sc, a_ntc, a_tcc, a_tce, a_h, moon_t, has_qs, v_scale, mult_exp, mult_get, moon_feed_h)
            )
        if sc > best_s:
            best_s = sc
            best_p = pl
    return best_p


def _ai_dh_play_v1(room: DoubleHeartsRoom, seat: int, num_worlds: int = 48, max_horizon: int = 26) -> List[int]:
    """Risk-aware determinized evaluation for DoubleHearts using compact int rollouts."""
    plays = _dh_distinct_legal_plays(room, seat)
    if len(plays) == 1:
        return [c.card_id for c in plays[0]]

    worlds = _dh_sample_worlds(room, seat, num_worlds=num_worlds)
    cfg: GameConfig = room.config
    base_score = cfg.base_score
    v_scale = base_score / 10.0
    mult_exp = cfg.mult_exp
    mult_get = cfg.mult_get
    total_hearts = 13 * cfg.num_decks
    total_scored = 16 * cfg.num_decks
    moon_opp_thresh = 7 if cfg.num_decks == 2 else 4
    moon_try_h = 11 if cfg.num_decks == 2 else 6
    moon_try_got = 6 if cfg.num_decks == 2 else 3
    moon_feed_h = 10 if cfg.num_decks == 2 else 5

    # Convert current state & worlds into compact int arrays
    base_voids_i = [0, 0, 0, 0]
    for i, vs in enumerate(_dh_current_voids(room)):
        m = 0
        for s_ch in vs:
            m |= 1 << _DH_SUIT_INT[s_ch]
        base_voids_i[i] = m

    init_ntc = [0, 0, 0, 0]
    init_tcc = [0, 0, 0, 0]
    init_tce = [0, 0, 0, 0]
    init_hrs = [0, 0, 0, 0]
    init_hsum = [0.0, 0.0, 0.0, 0.0]
    init_osum = [0.0, 0.0, 0.0, 0.0]
    init_psum = [0.0, 0.0, 0.0, 0.0]
    init_etcs = [0.0, 0.0, 0.0, 0.0]
    base_scores = [0.0, 0.0, 0.0, 0.0]
    for i in range(4):
        s_assets = room.seats[i].assets
        for c in s_assets:
            cc = _dh_card_code(c)
            k = _DH_I_KIND[cc]
            if k == 1:
                init_tcc[i] += 1
                ce = _DH_I_EXP[cc]
                if ce > init_tce[i]:
                    init_tce[i] = ce
                init_etcs[i] += _DH_I_UNIT_VAL[cc] * v_scale
            elif k == 8:
                init_ntc[i] += 1
                init_hrs[i] += 1
                init_hsum[i] += _DH_I_UNIT_VAL[cc] * v_scale
            elif k == 16:
                init_ntc[i] += 1
                init_hrs[i] += 1
            elif k == 2:
                init_ntc[i] += 1
                init_osum[i] += _DH_I_UNIT_VAL[cc] * v_scale
            elif k == 4:
                init_ntc[i] += 1
                vv = _DH_I_UNIT_VAL[cc] * v_scale
                init_osum[i] += vv
                init_psum[i] += vv
        base_scores[i] = float(compute_asset_score(s_assets, cfg))

    worlds_i = [[[_dh_card_code(c) for c in w[i]] for i in range(4)] for w in worlds]
    cur_trick_i = [[_dh_card_code(c) for c in cs] for _, cs in room.current_trick]
    lead_i = [_dh_card_code(c) for c in room.lead_cards]
    plays_i = [[_dh_card_code(c) for c in act] for act in plays]
    my_hand = room.seats[seat].hand

    def _find_moon_threat(hearts: Sequence[int]) -> int:
        best_s = -1
        best_h = 0
        for i in range(4):
            if i != seat and hearts[i] > best_h:
                best_h = hearts[i]
                best_s = i
        return best_s if best_h >= moon_opp_thresh else -1

    moon_opp = _find_moon_threat(init_hrs)
    block_moon = moon_opp >= 0

    played_seats_now = {s for s, _ in room.current_trick} | {seat}
    behind_seats = {i for i in range(4) if i not in played_seats_now}
    qs_unseen_sum = 0
    qs_behind_sum = 0
    d_pair_hits = 0
    for wi in worlds_i:
        hit_d = False
        for s_i in range(4):
            if s_i == seat:
                continue
            qd = kd = ad = 0
            for cc in wi[s_i]:
                ai = cc // 3
                if ai == 36:  # QS
                    qs_unseen_sum += 1
                    if s_i in behind_seats:
                        qs_behind_sum += 1
                elif ai == 23:  # QD
                    qd += 1
                elif ai == 24:  # KD
                    kd += 1
                elif ai == 25:  # AD
                    ad += 1
            if qd >= 2 or kd >= 2 or ad >= 2:
                hit_d = True
        if hit_d:
            d_pair_hits += 1
    nw = max(1, len(worlds_i))
    avg_qs_unseen = qs_unseen_sum / nw
    avg_qs_behind = qs_behind_sum / nw
    p_opp_higher_d_pair = d_pair_hits / nw

    has_non_s_safe = any(c.suit != "S" and not c.is_pig and not c.is_transformer and not c.is_negative_heart for c in my_hand)
    has_other_safe_lead = any(not c.is_pig and not c.is_transformer and not c.is_negative_heart for c in my_hand)
    has_non_jd_lead = any(not c.is_sheep and not c.is_pig and not c.is_transformer and not c.is_negative_heart for c in my_hand)
    has_jd = any(c.is_sheep for c in my_hand)
    my_cur_sc = base_scores[seat]
    seats_behind = len(behind_seats)
    has_qs_in_trick = any(c.is_pig for _, cs in room.current_trick for c in cs)
    has_safe_spade = any(c.suit == "S" and c.rank_value < 12 for c in my_hand)

    has_non_jd_2card_follow = len(room.lead_cards) == 2 and any(
        all(not c.is_sheep for c in act) for act in plays
    )

    def bonus_fn(action: List[Card]) -> float:
        if (
            not room.lead_cards
            and len(action) == 2
            and action[0].is_sheep
            and action[1].is_sheep
            and p_opp_higher_d_pair > 0.0
            and has_non_jd_lead
        ):
            jd_pair_val = 2.0 * abs(action[0].value(base_score))
            return -p_opp_higher_d_pair * 0.75 * jd_pair_val
        if len(room.lead_cards) == 2 and len(action) == 2:
            ws = round_result([cs for _, cs in room.current_trick] + [action], room.leader)
            if ws != seat:
                pen = 0.0
                if has_non_jd_2card_follow and any(c.is_sheep for c in action):
                    pen -= sum(abs(c.value(base_score)) * 1.4 + 40.0 for c in action if c.is_sheep)
                if not block_moon and any(c.is_pig for c in action):
                    pen += sum(abs(c.value(base_score)) * 0.4 for c in action if c.is_pig)
                ls = room.lead_cards[0].suit
                is_void = not any(hc.suit == ls for hc in my_hand)
                max_on_table = max(
                    (tc.rank_value for _, tcs in room.current_trick for tc in tcs if tc.suit == ls),
                    default=max(lc.rank_value for lc in room.lead_cards),
                )
                for c in action:
                    if c.is_sheep or c.is_pig or c.is_transformer:
                        continue
                    if has_jd and c.suit == "D" and c.rank_value >= 12:
                        continue
                    if c.suit != ls:
                        if not c.is_negative_heart:
                            pen += c.rank_value * 2.5
                        elif ws != moon_opp:
                            pen += c.rank_value * 0.5 * v_scale
                    elif not is_void and c.rank_value <= max_on_table:
                        if not c.is_negative_heart:
                            pen += c.rank_value * 2.5
                        elif ws != moon_opp:
                            pen += c.rank_value * 0.5 * v_scale
                return pen
            return 0.0
        if len(action) != 1:
            return 0.0
        c = action[0]
        if not room.lead_cards:
            if c.is_pig and has_other_safe_lead:
                return -45.0 * (1 << c.exposed)
            if c.is_transformer and my_cur_sc <= 0 and has_other_safe_lead:
                return -45.0 * (1 + c.exposed)
            if avg_qs_unseen > 0.0 and c.suit == "S" and c.rank_value >= 13 and has_non_s_safe:
                return -70.0 * avg_qs_unseen
            return 0.0
        if len(room.lead_cards) == 1:
            ls = room.lead_cards[0].suit
            is_void = not any(hc.suit == ls for hc in my_hand)
            if is_void and not c.is_pig and not c.is_sheep and not c.is_transformer:
                if has_jd and c.suit == "D" and c.rank_value >= 12:
                    return 0.0
                if not c.is_negative_heart:
                    return c.rank_value * 2.5
                ws = round_result([cs for _, cs in room.current_trick] + [[c]], room.leader)
                if ws != moon_opp:
                    return c.rank_value * 0.5 * v_scale
            if not is_void and c.suit == ls and not c.is_sheep and not c.is_transformer:
                max_on_table = max(
                    (tc.rank_value for _, tcs in room.current_trick for tc in tcs if tc.suit == ls),
                    default=room.lead_cards[0].rank_value,
                )
                if c.rank_value <= max_on_table:
                    return c.rank_value * 2.5
        if (
            len(room.lead_cards) == 1
            and room.lead_cards[0].suit == "S"
            and c.suit == "S"
            and c.rank_value >= 13
            and seats_behind > 0
            and avg_qs_behind > 0.0
            and not has_qs_in_trick
            and has_safe_spade
        ):
            if round_result([cs for _, cs in room.current_trick] + [[c]], room.leader) == seat:
                return -75.0 * avg_qs_behind * (1.0 + 0.25 * seats_behind)
        return 0.0

    best_action = plays[0]
    best_score = -1e18
    for act, act_i in zip(plays, plays_i):
        bon = bonus_fn(act)
        vals: List[float] = []
        for wi in worlds_i:
            hands = [list(wi[0]), list(wi[1]), list(wi[2]), list(wi[3])]
            ntc = list(init_ntc)
            tcc = list(init_tcc)
            tce = list(init_tce)
            hrs = list(init_hrs)
            hsum = list(init_hsum)
            osum = list(init_osum)
            psum = list(init_psum)
            etcs = list(init_etcs)
            vs = list(base_voids_i)
            tcodes = [list(cs) for cs in cur_trick_i]
            ldr = room.leader
            fr = room.first_round
            ld = list(lead_i)

            qs_tot = [0, 0, 0, 0]
            for si in range(4):
                qc = 0
                for cc in hands[si]:
                    if _DH_I_KIND[cc] == 4:
                        qc += 1
                qs_tot[si] = qc

            h_actor = hands[seat]
            for cc in act_i:
                h_actor.remove(cc)
                if _DH_I_KIND[cc] == 4:
                    qs_tot[seat] -= 1
            if not ld:
                ld = list(act_i)
            else:
                ls_a = _DH_I_SUIT[ld[0]]
                for cc in act_i:
                    if _DH_I_SUIT[cc] != ls_a:
                        vs[seat] |= 1 << ls_a
                        break
            tcodes.append(act_i)

            cur = (seat + 1) & 3
            while len(tcodes) < 4:
                asc = [
                    0.0 if ntc[i] == 0 else (
                        (-hsum[i] if hrs[i] == total_hearts else hsum[i]) + osum[i]
                    ) * ((1.0 + tce[i] * mult_exp + tcc[i] * mult_get) if tcc[i] > 0 else 1.0)
                    for i in range(4)
                ]
                mt = _find_moon_threat(hrs)
                q_other = (qs_tot[0] + qs_tot[1] + qs_tot[2] + qs_tot[3] - qs_tot[cur]) > 0
                pk = _dh_i_rollout_pick(
                    hands[cur], ld, tcodes, cur, ldr, fr, q_other, asc, ntc, tcc, tce, hrs, vs, mt,
                    v_scale, mult_exp, mult_get, moon_try_h, moon_try_got, moon_feed_h,
                )
                h_cur = hands[cur]
                ls_a = _DH_I_SUIT[ld[0]]
                for cc in pk:
                    h_cur.remove(cc)
                    if _DH_I_KIND[cc] == 4:
                        qs_tot[cur] -= 1
                    if _DH_I_SUIT[cc] != ls_a:
                        vs[cur] |= 1 << ls_a
                tcodes.append(pk)
                cur = (cur + 1) & 3

            ww = _dh_i_winner(tcodes, ldr)
            for cs in tcodes:
                for cc in cs:
                    k = _DH_I_KIND[cc]
                    if k == 1:
                        tcc[ww] += 1
                        ce = _DH_I_EXP[cc]
                        if ce > tce[ww]:
                            tce[ww] = ce
                        etcs[ww] += _DH_I_UNIT_VAL[cc] * v_scale
                    elif k == 8:
                        ntc[ww] += 1
                        hrs[ww] += 1
                        hsum[ww] += _DH_I_UNIT_VAL[cc] * v_scale
                    elif k == 16:
                        ntc[ww] += 1
                        hrs[ww] += 1
                    elif k == 2:
                        ntc[ww] += 1
                        osum[ww] += _DH_I_UNIT_VAL[cc] * v_scale
                    elif k == 4:
                        ntc[ww] += 1
                        vv = _DH_I_UNIT_VAL[cc] * v_scale
                        osum[ww] += vv
                        psum[ww] += vv
            ldr = ww
            fr = False

            for _ in range(max_horizon):
                if not hands[ldr]:
                    break
                tcodes = []
                ld = []
                cur = ldr
                for _step in range(4):
                    if not hands[cur]:
                        break
                    asc = [
                        0.0 if ntc[i] == 0 else (
                            (-hsum[i] if hrs[i] == total_hearts else hsum[i]) + osum[i]
                        ) * ((1.0 + tce[i] * mult_exp + tcc[i] * mult_get) if tcc[i] > 0 else 1.0)
                        for i in range(4)
                    ]
                    mt = _find_moon_threat(hrs)
                    q_other = (qs_tot[0] + qs_tot[1] + qs_tot[2] + qs_tot[3] - qs_tot[cur]) > 0
                    pk = _dh_i_rollout_pick(
                        hands[cur], ld, tcodes, cur, ldr, fr, q_other, asc, ntc, tcc, tce, hrs, vs, mt,
                        v_scale, mult_exp, mult_get, moon_try_h, moon_try_got, moon_feed_h,
                    )
                    h_cur = hands[cur]
                    for cc in pk:
                        h_cur.remove(cc)
                        if _DH_I_KIND[cc] == 4:
                            qs_tot[cur] -= 1
                    if not ld:
                        ld = list(pk)
                    else:
                        ls_a = _DH_I_SUIT[ld[0]]
                        for cc in pk:
                            if _DH_I_SUIT[cc] != ls_a:
                                vs[cur] |= 1 << ls_a
                    tcodes.append(pk)
                    cur = (cur + 1) & 3
                if len(tcodes) == 4:
                    ww = _dh_i_winner(tcodes, ldr)
                    for cs in tcodes:
                        for cc in cs:
                            k = _DH_I_KIND[cc]
                            if k == 1:
                                tcc[ww] += 1
                                ce = _DH_I_EXP[cc]
                                if ce > tce[ww]:
                                    tce[ww] = ce
                                etcs[ww] += _DH_I_UNIT_VAL[cc] * v_scale
                            elif k == 8:
                                ntc[ww] += 1
                                hrs[ww] += 1
                                hsum[ww] += _DH_I_UNIT_VAL[cc] * v_scale
                            elif k == 16:
                                ntc[ww] += 1
                                hrs[ww] += 1
                            elif k == 2:
                                ntc[ww] += 1
                                osum[ww] += _DH_I_UNIT_VAL[cc] * v_scale
                            elif k == 4:
                                ntc[ww] += 1
                                vv = _DH_I_UNIT_VAL[cc] * v_scale
                                osum[ww] += vv
                                psum[ww] += vv
                    ldr = ww

            finished = not hands[ldr]
            scs = [0.0, 0.0, 0.0, 0.0]
            for i in range(4):
                if ntc[i] == 0:
                    if finished:
                        scs[i] = etcs[i]
                    elif tcc[i] > 0:
                        # Early horizon truncation: never award fake free +50/+100/+200 for unfinished TC-only hands.
                        scs[i] = -90.0 * v_scale * (tce[i] * mult_exp + tcc[i] * mult_get)
                    else:
                        scs[i] = 0.0
                else:
                    hs = -hsum[i] if hrs[i] == total_hearts else hsum[i]
                    os_ = osum[i] - 2.0 * psum[i] if (hrs[i] == total_hearts and ntc[i] + tcc[i] == total_scored) else osum[i]
                    mult = (1.0 + tce[i] * mult_exp + tcc[i] * mult_get) if tcc[i] > 0 else 1.0
                    scs[i] = (hs + os_) * mult
            val = scs[seat] - (scs[0] + scs[1] + scs[2] + scs[3] - scs[seat]) / 6.0
            if block_moon and hrs[seat] > init_hrs[seat] and init_hrs[seat] == 0:
                val += 45.0
            vals.append(val)

        vals.sort()
        mean_v = sum(vals) / nw
        tail_n = max(1, nw // 5)
        cvar_low = sum(vals[:tail_n]) / tail_n
        score = 0.85 * mean_v + 0.15 * cvar_low + bon
        if score > best_score:
            best_score = score
            best_action = act
    return [c.card_id for c in best_action]


# DoubleHearts AI: "v5" (default) is dh_ai_v5.py, the strongest: a search whose playouts use a small network, corrected by the experience
# of people. DH_BOT_VERSION=v4: the same with an older network. net: dh_ai_net.py, a network beside the search, which passes and exposes like v2. v3: v4's predecessor, whose network has blind spots: seeing an ace of spades it often keeps the pig, so the AI leads the ace too
# readily. v2: no network (dh_ai_v2.py); v1: the oldest.
DH_BOT_VERSION = os.getenv("DH_BOT_VERSION", "v5").strip().lower()
_DH_MODULES = {"v5": "dh_ai_v5", "v4": "dh_ai_v4", "v3": "dh_ai_v3", "net": "dh_ai_net", "v2": "dh_ai_v2", "v1": ""}
if DH_BOT_VERSION not in _DH_MODULES:
    raise ValueError("DH_BOT_VERSION must be one of " + ", ".join(_DH_MODULES))


# In the functions below `version` is the AI to ask, by default the one of DH_BOT_VERSION or SHENGJI_BOT_VERSION. The modules are imported when
# first used: most of them import this one.
def ai_dh_play(room: DoubleHeartsRoom, seat: int, num_worlds: Optional[int] = None, max_horizon: int = 26, version: Optional[str] = None) -> List[int]:
    version = version or DH_BOT_VERSION
    if version == "v1":
        return _ai_dh_play_v1(room, seat, num_worlds or 48, max_horizon)
    return importlib.import_module(_DH_MODULES[version]).ai_dh_play(room, seat, num_worlds)


def ai_dh_trade(room: DoubleHeartsRoom, seat: int, version: Optional[str] = None) -> List[int]:
    version = version or DH_BOT_VERSION
    if version == "v1":
        return _ai_dh_trade_v1(room, seat)
    return importlib.import_module(_DH_MODULES[version if version in ("v4", "v5") else "v2"]).ai_dh_trade(room, seat)


def ai_dh_expose(room: DoubleHeartsRoom, seat: int, version: Optional[str] = None) -> List[int]:
    version = version or DH_BOT_VERSION
    if version == "v1":
        return _ai_dh_expose_v1(room, seat)
    return importlib.import_module(_DH_MODULES[version if version in ("v4", "v5") else "v2"]).ai_dh_expose(room, seat)


# Shengji AIs side by side. The default is v16 (shengji_ai_v16): sampled deals played out by small networks, a searched kitty, the opinion of a
# large network, and the partner's signals. v17 judges the sampled deals to the point; v18 also answers tractors and throws in them by a network.
# v15, net (shengji_ai_net) and v9 are the defaults before; v15_classic is v15 without the large network, the strongest that needs no numpy; the
# others are older or were never the default.
SHENGJI_BOT_VERSION = os.getenv("SHENGJI_BOT_VERSION", "v16").strip().lower()
_SJ_MODULES = {**{v: "shengji_ai_" + v for v in ("v18", "v17", "v16", "v15", "v15_classic", "v14", "v13", "net", "v10", "v9", "v8", "v6", "v5")},
               "v2": "shengji_bot", "v1": "shengji_ai"}
if SHENGJI_BOT_VERSION not in _SJ_MODULES:
    raise ValueError("SHENGJI_BOT_VERSION must be one of " + ", ".join(_SJ_MODULES))


def _sj_base(version: str):
    """Where a version's trump calling comes from. Loads quickly: the server asks for calls without a thread."""
    return importlib.import_module(_SJ_MODULES[version if version in ("v6", "v5", "v2", "v1") else "v8"])


_sj = _sj_base(SHENGJI_BOT_VERSION)


def ai_sj_call(room, seat, version=None):
    return _sj_base(version or SHENGJI_BOT_VERSION).ai_sj_call(room, seat)


def ai_sj_bury(room, seat, version=None):
    return importlib.import_module(_SJ_MODULES[version or SHENGJI_BOT_VERSION]).ai_sj_bury(room, seat)


def ai_sj_play(room, seat, time_budget_s=2.2, max_iters=None, version=None):
    return importlib.import_module(_SJ_MODULES[version or SHENGJI_BOT_VERSION]).ai_sj_play(room, seat, time_budget_s, max_iters)


clone_sj_view_for_ai = _sj.clone_sj_view_for_ai
_NAMES = {True: {"net": "v2＋网络"}, False: {"net": "v10＋网络", "v15_classic": "v15 传统"}}  # DoubleHearts?


def bot_choices(room) -> Dict[str, str]:
    """The versions that can play in this room, newest first: {version: its name for people}."""
    dh = isinstance(room, DoubleHeartsRoom)
    return {v: _NAMES[dh].get(v, v) for v in (_DH_MODULES if dh else _SJ_MODULES)}


def bot_version(room, version: Optional[str] = None) -> str:
    """The AI that plays in this room, for people to read, by its name in training/versions.json. If a weaker one has to step in, it says so."""
    names = bot_choices(room)
    if isinstance(room, DoubleHeartsRoom):
        version = version or DH_BOT_VERSION
        if version in ("v1", "v2"):
            return version
        import dh_ai_net, dh_ai_v3, dh_ai_v4, dh_ai_v5
        nets = {"v5": dh_ai_v5.NETS, "v4": dh_ai_v4.NETS, "v3": dh_ai_v3.NET, "net": dh_ai_net.NET}
        chain = list(nets)[list(nets).index(version):]
        plays = next((v for v in chain if nets[v] is not None and dh_ai_net.trained_for(room.config)), "v2")
        return names[version] if plays == version else f"{names[plays]}（{names[version]} 不可用）"
    version = version or SHENGJI_BOT_VERSION
    number = int(re.sub(r"\D", "", version) or 10)
    if number >= 13 and importlib.import_module("shengji_ai_v15").KERNEL is None:
        return names[version] + "（缺编译器）"
    if (number >= 13 or version == "net") and version != "v15_classic" and not importlib.import_module("shengji_ai_net").usable(room):
        return names[version] + "（缺大网络）"
    return names[version]


decode_partner_signals = _sj.decode_partner_signals
_sj_lead_candidates = _sj._sj_lead_candidates
_sj_sample_worlds = _sj._sj_sample_worlds
_sj_unseen_pool = _sj._sj_unseen_pool
