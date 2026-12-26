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

import os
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
    """Select 3 optimal cards to pass in DoubleHearts (void creation + danger shedding)."""
    info = room.seats[seat]
    if info is None or len(info.hand) < 3:
        return []
    hand = info.hand
    suit_counts: Dict[str, int] = {s: 0 for s in SUITS}
    for c in hand:
        suit_counts[c.suit] += 1

    num_decks = room.config.num_decks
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


def ai_dh_expose(room: DoubleHeartsRoom, seat: int) -> List[int]:
    """Select which exposable cards (TC/JD/QS/AH) to expose for positive EV.

    Grounded in classic Gongzhu 卖牌 heuristics:
      - JD (羊): only with real control (AD, or KD+QD + length, or very long diamonds)
      - TC (变压器): only with moon-like hand or genuinely clean hand + protected JD
      - QS (猪): expose when short with an immediate void, or long & cushioned to dump
      - AH (红桃A): only with strong moon hand or very short/safe heart holding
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
    high_diamonds = sum(1 for c in diamonds if c.rank_value >= 12)
    high_hearts = sum(1 for c in hearts if c.rank_value >= 11)
    neg_hearts = sum(1 for c in hearts if c.is_negative_heart)
    low_hearts = sum(1 for c in hearts if c.rank_value <= 4)
    moon_like = (
        len(hearts) >= (11 if num_decks == 2 else 6)
        and high_hearts >= (4 if num_decks == 2 else 2)
    )
    has_jd = any(c.is_sheep for c in hand)
    has_qs = any(c.is_pig for c in hand)
    high_spades = sum(1 for c in spades if c.rank_value >= 13)
    spades_below_q = sum(1 for c in spades if c.rank_value < 12)
    short_non_spade = min(sum(1 for c in hand if c.suit == s) for s in ("C", "D", "H"))
    short_non_heart = min(sum(1 for c in hand if c.suit == s) for s in ("C", "D", "S"))
    clean_spades = (not has_qs) and high_spades == 0
    clean_hearts = (high_hearts == 0) and neg_hearts <= (1 if num_decks == 2 else 0)

    chosen: List[int] = []
    for c in hand:
        if not c.is_exposable:
            continue
        if c.alias == "JD":
            protected_jd = (
                (ad_cnt >= 1 and len(diamonds) >= (4 if num_decks == 2 else 3))
                or (kd_cnt >= 1 and high_diamonds >= 2 and len(diamonds) >= (6 if num_decks == 2 else 4))
                or (len(diamonds) >= (8 if num_decks == 2 else 5) and high_diamonds >= 1)
            )
            if protected_jd:
                chosen.append(c.card_id)
        elif c.alias == "TC":
            strong_jd_clean = (
                has_jd
                and ad_cnt >= 1
                and clean_spades
                and clean_hearts
                and len(diamonds) >= (5 if num_decks == 2 else 3)
            )
            ultra_clean = (
                clean_spades
                and high_hearts == 0
                and neg_hearts == 0
                and len(clubs) >= (5 if num_decks == 2 else 3)
                and short_non_spade <= 2
            )
            if moon_like or strong_jd_clean or ultra_clean:
                chosen.append(c.card_id)
        elif c.alias == "AH":
            short_safe_ah = (
                len(hearts) <= 1
                or (len(hearts) <= 2 and low_hearts >= 1 and short_non_heart <= 1)
            )
            if moon_like or short_safe_ah:
                chosen.append(c.card_id)
        elif c.alias == "QS":
            # Only expose QS when we have a realistic escape plan (short void or long low cushion)
            escape_short = (
                high_spades == 0
                and len(spades) <= (3 if num_decks == 2 else 2)
                and short_non_spade <= 1
            )
            escape_long = (
                high_spades == 0
                and spades_below_q >= (4 if num_decks == 2 else 2)
                and len(spades) >= (5 if num_decks == 2 else 3)
            )
            escape_cushion = (
                spades_below_q >= (4 if num_decks == 2 else 2)
                and short_non_spade <= 1
                and high_spades <= 1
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


def _dh_tc_marginal_value(
    winner_sc: float,
    winner_non_tc_cnt: int,
    winner_tc_cnt: int,
    winner_tc_max_exp: int,
    tc_card: Card,
    cfg: GameConfig,
) -> float:
    """Estimated marginal score impact of awarding `tc_card` (TC) to a seat."""
    if winner_non_tc_cnt <= 0:
        # Holding TC alone carries pure multiplier risk until the frame ends (not free +50!).
        return -12.0 * (1 + tc_card.exposed)
    old_mult = (
        1.0 + winner_tc_max_exp * cfg.mult_exp + winner_tc_cnt * cfg.mult_get
        if winner_tc_cnt > 0
        else 1.0
    )
    new_max_exp = max(winner_tc_max_exp, tc_card.exposed) if winner_tc_cnt > 0 else tc_card.exposed
    new_mult = 1.0 + new_max_exp * cfg.mult_exp + (winner_tc_cnt + 1) * cfg.mult_get
    base_est = winner_sc / old_mult if old_mult > 1e-6 else winner_sc
    return base_est * (new_mult - old_mult)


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
        return -6.0  # preserve low spades to cushion own QS
    return c.rank_value * 0.4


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
    base_score = cfg.base_score
    total_hearts_in_deck = 13 * cfg.num_decks
    moon_opp_thresh = 7 if cfg.num_decks == 2 else 4
    base_voids = [set(v) for v in _dh_current_voids(room)]

    # Precompute O(1) per-seat asset summaries for fast accurate rollout scoring
    init_non_tc = [0, 0, 0, 0]
    init_tc_cnt = [0, 0, 0, 0]
    init_tc_exp = [0, 0, 0, 0]
    init_hearts = [0, 0, 0, 0]
    init_base_sum = [0.0, 0.0, 0.0, 0.0]
    base_scores = [0.0, 0.0, 0.0, 0.0]
    for i in range(4):
        s_assets = room.seats[i].assets
        for c in s_assets:
            if c.is_transformer:
                init_tc_cnt[i] += 1
                if c.exposed > init_tc_exp[i]:
                    init_tc_exp[i] = c.exposed
            else:
                init_non_tc[i] += 1
                if c.is_heart:
                    init_hearts[i] += 1
                init_base_sum[i] += float(c.value(base_score))
        base_scores[i] = float(compute_asset_score(s_assets, cfg))

    def _fast_scores(non_tc: List[int], tc_cnt: List[int], tc_exp: List[int], hearts: List[int], bsum: List[float]) -> List[float]:
        out = [0.0, 0.0, 0.0, 0.0]
        for i in range(4):
            if non_tc[i] <= 0:
                out[i] = 0.0  # TC alone is pure multiplier risk mid-frame
                continue
            mult = (1.0 + tc_exp[i] * cfg.mult_exp + tc_cnt[i] * cfg.mult_get) if tc_cnt[i] > 0 else 1.0
            bs = bsum[i]
            if hearts[i] == total_hearts_in_deck:
                # Approximate moon flip: base hearts sum becomes positive (+200/400/800 * decks)
                bs = -bs
            out[i] = bs * mult
        return out

    def _award_trick(
        w_seat: int,
        trick_cards: Sequence[Tuple[int, List[Card]]],
        non_tc: List[int],
        tc_cnt: List[int],
        tc_exp: List[int],
        hearts: List[int],
        bsum: List[float],
    ) -> None:
        for _, cs in trick_cards:
            for c in cs:
                if c.is_transformer:
                    tc_cnt[w_seat] += 1
                    if c.exposed > tc_exp[w_seat]:
                        tc_exp[w_seat] = c.exposed
                elif c.is_scored:
                    non_tc[w_seat] += 1
                    if c.is_heart:
                        hearts[w_seat] += 1
                    bsum[w_seat] += float(c.value(base_score))

    def _find_moon_threat(hearts: Sequence[int]) -> int:
        best_s = -1
        best_h = 0
        for i in range(4):
            if i == seat:
                continue
            if hearts[i] > best_h:
                best_h = hearts[i]
                best_s = i
        return best_s if best_h >= moon_opp_thresh else -1

    # Detect opponent moon threat from public assets
    moon_opp = _find_moon_threat(init_hearts)
    block_moon = moon_opp >= 0

    def _other_has_pig(hands_map: Dict[int, List[Card]], actor: int) -> bool:
        return any(c.is_pig for s_i, hs in hands_map.items() if s_i != actor for c in hs)

    def _exact_score_from_state(non_tc: List[int], tc_cnt: List[int], tc_exp: List[int], hearts: List[int], bsum: List[float], orig_assets: List[List[Card]], added: List[List[Card]]) -> List[float]:
        out = [0.0, 0.0, 0.0, 0.0]
        for i in range(4):
            if not added[i]:
                out[i] = base_scores[i]
            else:
                out[i] = float(compute_asset_score(orig_assets[i] + added[i], cfg))
        return out

    orig_assets = [room.seats[i].assets for i in range(4)]

    def eval_action(action: List[Card], world: Dict[int, List[Card]]) -> float:
        hands = {i: list(world[i]) for i in range(4)}
        added: List[List[Card]] = [[], [], [], []]
        non_tc = list(init_non_tc)
        tc_cnt = list(init_tc_cnt)
        tc_exp = list(init_tc_exp)
        hearts = list(init_hearts)
        bsum = list(init_base_sum)
        voids = [set(v) for v in base_voids]
        trick = [(s, list(cs)) for s, cs in room.current_trick]
        leader = room.leader
        first_r = room.first_round
        lead = list(room.lead_cards)

        # Apply candidate action for `seat`
        act_ids = {c.card_id for c in action}
        hands[seat] = [c for c in hands[seat] if c.card_id not in act_ids]
        if not lead:
            lead = list(action)
        else:
            ls0 = lead[0].suit
            if any(c.suit != ls0 for c in action):
                voids[seat].add(ls0)
        trick.append((seat, list(action)))

        # Finish current trick
        cur = (seat + 1) % 4
        while len(trick) < 4:
            a_sc = _fast_scores(non_tc, tc_cnt, tc_exp, hearts, bsum)
            mt = _find_moon_threat(hearts)
            p = _dh_rollout_pick(
                hands[cur], lead, trick, cur, leader, first_r, cfg, _other_has_pig(hands, cur),
                a_sc, non_tc, tc_cnt, tc_exp, hearts, voids, mt,
            )
            pid = {c.card_id for c in p}
            hands[cur] = [c for c in hands[cur] if c.card_id not in pid]
            if any(c.suit != lead[0].suit for c in p):
                voids[cur].add(lead[0].suit)
            trick.append((cur, p))
            cur = (cur + 1) % 4

        winner = round_result([cs for _, cs in trick], leader)
        added[winner].extend([c for _, cs in trick for c in cs if c.is_scored])
        _award_trick(winner, trick, non_tc, tc_cnt, tc_exp, hearts, bsum)
        leader = winner
        first_r = False

        # Roll out up to `max_horizon` additional tricks
        for _ in range(max_horizon):
            if not hands[leader]:
                break
            trick = []
            lead = []
            cur = leader
            for _step in range(4):
                if not hands[cur]:
                    break
                a_sc = _fast_scores(non_tc, tc_cnt, tc_exp, hearts, bsum)
                mt = _find_moon_threat(hearts)
                p = _dh_rollout_pick(
                    hands[cur], lead, trick, cur, leader, first_r, cfg, _other_has_pig(hands, cur),
                    a_sc, non_tc, tc_cnt, tc_exp, hearts, voids, mt,
                )
                pid = {c.card_id for c in p}
                hands[cur] = [c for c in hands[cur] if c.card_id not in pid]
                if not lead:
                    lead = list(p)
                elif any(c.suit != lead[0].suit for c in p):
                    voids[cur].add(lead[0].suit)
                trick.append((cur, p))
                cur = (cur + 1) % 4
            if len(trick) == 4:
                winner = round_result([cs for _, cs in trick], leader)
                added[winner].extend([c for _, cs in trick for c in cs if c.is_scored])
                _award_trick(winner, trick, non_tc, tc_cnt, tc_exp, hearts, bsum)
                leader = winner

        scores = _exact_score_from_state(non_tc, tc_cnt, tc_exp, hearts, bsum, orig_assets, added)
        my_sc = scores[seat]
        avg_opp = sum(scores[i] for i in range(4) if i != seat) / 3.0
        val = my_sc - 0.5 * avg_opp
        if block_moon and moon_opp >= 0:
            if hearts[seat] > init_hearts[seat] and init_hearts[seat] == 0:
                val += 45.0
        return val

    # Seat-aware unseen QS counts across worlds (uses pinned exposed cards & trade memory!)
    played_seats_now = {s for s, _ in room.current_trick} | {seat}
    behind_seats = {i for i in range(4) if i not in played_seats_now}
    avg_qs_unseen = sum(sum(1 for s in range(4) if s != seat for c in w[s] if c.is_pig) for w in worlds) / max(1, len(worlds))
    avg_qs_behind = sum(sum(1 for s in behind_seats for c in w[s] if c.is_pig) for w in worlds) / max(1, len(worlds))
    my_hand = room.seats[seat].hand
    has_qs = any(c.is_pig for c in my_hand)
    has_non_s_safe = any(c.suit != "S" and not c.is_pig and not c.is_transformer and not c.is_negative_heart for c in my_hand)
    has_other_safe_lead = any(not c.is_pig and not c.is_transformer and not c.is_negative_heart for c in my_hand)
    my_cur_sc = base_scores[seat]
    seats_behind = len(behind_seats)
    has_qs_in_trick = any(c.is_pig for _, cs in room.current_trick for c in cs)
    has_safe_spade = any(c.suit == "S" and c.rank_value < 12 for c in my_hand)

    def bonus_fn(action: List[Card]) -> float:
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
        # Following a single card: never volunteer AS/KS before unseen QS holders if safe spades exist!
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


# Keep the original player available for comparisons and quick rollback.
SHENGJI_BOT_VERSION = os.getenv("SHENGJI_BOT_VERSION", "v2").strip().lower()
if SHENGJI_BOT_VERSION == "v2":
    import shengji_bot as _sj
elif SHENGJI_BOT_VERSION == "v1":
    import shengji_ai as _sj
else:
    raise ValueError("SHENGJI_BOT_VERSION must be v1 or v2")

ai_sj_call = _sj.ai_sj_call
ai_sj_bury = _sj.ai_sj_bury
ai_sj_play = _sj.ai_sj_play
clone_sj_view_for_ai = _sj.clone_sj_view_for_ai
decode_partner_signals = _sj.decode_partner_signals
_sj_lead_candidates = _sj._sj_lead_candidates
_sj_sample_worlds = _sj._sj_sample_worlds
_sj_unseen_pool = _sj._sj_unseen_pool
