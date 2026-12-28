"""Strong Shengji (拖拉机 / 升级 / 80分) AI using SO-ISMCTS, Bayesian Inference & Pro Heuristics.

Ideas synthesized from open-source Shengji/Tractor & trick-taking AI research:
  1. Single-Observer Information Set MCTS (Cowling et al., 2012) with per-child
     Availability Count `avail` inside UCB1 — eliminates PIMC strategy fusion
     and handles varying legal card subsets across determinizations.
  2. Full-episode tactical rollouts with exact koudi (抠底) & level-threshold
     terminal scoring (inspired by ShengJi+ / Deep Monte Carlo finding that
     actual full-episode returns beat noisy shallow bootstrapping in Tractor).
  3. Bayesian belief-weighted determinization (inspired by Kermit / WBridge5):
     combines hard voids, unplayed called cards, explicit partner A-signals,
     non-trump-kill inferences on point tricks, pass-calling soft priors, and
     realistic dealer kitty burying bias (avoiding trump/jokers/Aces in kitty).
  4. Clustered move generation & pruning (inspired by Botzone WhoDesigned mvGen.py):
     keeps iron throws (铁甩), tactical probabilistic throws, trump pulls (吊主),
     partner-void leads, signal cards, ruff/over-ruff trumps, and point feeds
     while collapsing redundant junk cards.
  5. Multi-strategy kitty burying (inspired by smallnest/Tractor): evaluates
     void-first, point-safe, and balanced hybrid buries with dynamic koudi risk.

Strictly fair: reads ONLY public history, card counts, the acting seat's hand,
and (if acting seat == dealer) the dealer's own buried_record.
"""
from __future__ import annotations

import math
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from game_engine import RANK_ALIASES, SUITS
from shengji_engine import (
    BIG_JOKER,
    SMALL_JOKER,
    Component,
    SCard,
    ShengjiConfig,
    ShengjiRoom,
    SPhase,
    build_legal_follow,
    call_strength,
    check_throw_beaten_details,
    decompose_same_suit,
    effective_suit,
    kitty_multiplier,
    match_tractors,
    rank_order_in_suit,
    resolve_shengji_trick,
    team_of,
    tractor_lens,
    validate_shengji_follow,
)

# Agreed partner signal ranks (all 0-point ranks)
SIGNAL_HAS_A: Set[str] = {"2", "4", "6", "J", "Q"}
SIGNAL_NO_A: Set[str] = {"3", "7", "8", "9"}

_ES_TO_INT: Dict[str, int] = {"TRUMP": 0, "S": 1, "H": 2, "C": 3, "D": 4}
_INT_TO_ES: Tuple[str, ...] = ("TRUMP", "S", "H", "C", "D")

# Compact fast card tuple: (cid, es_int, order_int, pts_int, alias)
FCard = Tuple[int, int, int, int, str]


# =====================================================================
# Public-Only View Cloning (thread-safe + physically fair for to_thread)
# =====================================================================

def clone_sj_view_for_ai(room: ShengjiRoom, seat: int) -> ShengjiRoom:
    """Create a thread-safe snapshot containing ONLY information seat may legally see."""
    cfg = ShengjiConfig(
        num_decks=room.config.num_decks,
        turn_timeout=room.config.turn_timeout,
        call_timeout=room.config.call_timeout,
        deal_card_delay=0.0,
        last_card_auto_delay=0.0,
    )
    view = ShengjiRoom(cfg)
    view.phase = room.phase
    view.frame_id = room.frame_id
    view.turn_seq = room.turn_seq
    view.dealer = room.dealer
    view.trump_suit = room.trump_suit
    view.trump_rank = room.trump_rank
    view.call_seat = room.call_seat
    view.call_strength = room.call_strength
    view.call_cards = list(room.call_cards)
    view.leader = room.leader
    view.current_turn = room.current_turn
    view.defender_score = room.defender_score
    view.team_levels = list(room.team_levels)
    view.lead_cards = [SCard(c.card_id, c.alias) for c in room.lead_cards]
    view.current_trick = [
        (s, [SCard(c.card_id, c.alias) for c in cs]) for s, cs in room.current_trick
    ]
    view.trick_history = [
        {
            "leader": t["leader"],
            "winner": t["winner"],
            "leadSuit": t["leadSuit"],
            "plays": [{"seat": p["seat"], "cards": list(p["cards"])} for p in t["plays"]],
        }
        for t in room.trick_history
    ]
    view.seat_voids = [set(v) for v in room.seat_voids]
    view.call_history = [
        {"seat": ch["seat"], "aliases": list(ch["aliases"]), "strength": ch.get("strength", 0), "suit": ch.get("suit")}
        for ch in room.call_history
    ]
    view.public_log = [dict(e, aliases=list(e["aliases"])) for e in room.public_log]
    view.deal_cursor = room.deal_cursor
    view.deal_total = room.deal_total
    view.buried_record = list(room.buried_record) if (seat == room.dealer and room.buried_record) else []

    from shengji_engine import SSeatInfo
    for i in range(4):
        src = room.seats[i]
        if src is None:
            view.seats[i] = None
            continue
        info = SSeatInfo(seat=i, player_id="", token="", name=src.name, avatar=src.avatar)
        if i == seat:
            info.hand = [SCard(c.card_id, c.alias) for c in src.hand]
        else:
            # Dummy placeholders solely to carry publicly visible handCount — zero secret data!
            info.hand = [SCard(-1000 - i * 100 - k, "3S") for k in range(len(src.hand))]
        info.passed_call = src.passed_call
        view.seats[i] = info
    return view


# =====================================================================
# Fast Card Encoding & Trick Resolution Helpers
# =====================================================================

def _card_meta_table(ts: Optional[str], tr: str) -> Dict[str, Tuple[int, int, int]]:
    table: Dict[str, Tuple[int, int, int]] = {}
    for alias in (SMALL_JOKER, BIG_JOKER):
        sc = SCard(0, alias)
        table[alias] = (_ES_TO_INT[effective_suit(sc, ts, tr)], rank_order_in_suit(sc, ts, tr), sc.points)
    for s in SUITS:
        for r in RANK_ALIASES:
            a = f"{r}{s}"
            sc = SCard(0, a)
            table[a] = (_ES_TO_INT[effective_suit(sc, ts, tr)], rank_order_in_suit(sc, ts, tr), sc.points)
    return table


def _to_fcard(c: SCard, meta: Dict[str, Tuple[int, int, int]]) -> FCard:
    es, order, pts = meta[c.alias]
    return (c.card_id, es, order, pts, c.alias)


def _count_subtract(pool: Dict[str, int], aliases: Sequence[str]) -> None:
    for a in aliases:
        if pool.get(a, 0) > 0:
            pool[a] -= 1
            if pool[a] == 0:
                del pool[a]


def _fast_resolve_trick(trick: Sequence[Tuple[int, Sequence[FCard]]], ts: Optional[str], tr: str) -> int:
    lead_seat, lead_cards = trick[0]
    lead_len = len(lead_cards)
    if lead_len == 1:
        w_seat = lead_seat
        w_es = lead_cards[0][1]
        w_ord = lead_cards[0][2]
        for s, cs in trick[1:]:
            c = cs[0]
            if w_es != 0 and c[1] == 0:
                w_seat, w_es, w_ord = s, 0, c[2]
            elif c[1] == w_es and c[2] > w_ord:
                w_seat, w_ord = s, c[2]
        return w_seat
    if lead_len == 2 and lead_cards[0][4] == lead_cards[1][4]:
        w_seat = lead_seat
        w_es = lead_cards[0][1]
        w_ord = lead_cards[0][2]
        for s, cs in trick[1:]:
            if cs[0][4] != cs[1][4]:
                continue
            es = cs[0][1]
            ord_v = cs[0][2]
            if w_es != 0 and es == 0:
                w_seat, w_es, w_ord = s, 0, ord_v
            elif es == w_es and ord_v > w_ord:
                w_seat, w_ord = s, ord_v
        return w_seat
    # Exact engine fallback for throws / tractors / complex multi-card tricks
    sc_trick = [(s, [SCard(c[0], c[4]) for c in cs]) for s, cs in trick]
    return resolve_shengji_trick(sc_trick, ts, tr)


def _pick_cards_by_key(hand: List[FCard], key: Tuple[str, ...]) -> Optional[List[FCard]]:
    """Find concrete cards matching a sorted alias key in `hand`."""
    rem = list(key)
    out: List[FCard] = []
    for c in hand:
        if c[4] in rem:
            rem.remove(c[4])
            out.append(c)
            if not rem:
                return out
    return None


def _remove_cards(hand: List[FCard], cards: Sequence[FCard]) -> List[FCard]:
    if len(cards) == 1:
        drop_id = cards[0][0]
        return [c for c in hand if c[0] != drop_id]
    drop_ids = {c[0] for c in cards}
    return [c for c in hand if c[0] not in drop_ids]


def _sj_eval_terminal(def_score: float, threshold: int, step: int, i_am_defender: bool) -> float:
    """True Shengji objective: exact score + level-up threshold jumps (大光/小光/上庄/升多级)."""
    # Continuous score term keeps gradients smooth between boundaries
    score_val = def_score / 120.0
    # Discrete level delta aligned with Chinese Wikipedia Shengji rules
    if def_score == 0:
        lvl = -3.0
    elif def_score < step:
        lvl = -2.0
    elif def_score < threshold:
        lvl = -1.0
    else:
        lvl = 1.0 + (def_score - threshold) // step
    total = score_val + 0.42 * lvl
    return total if i_am_defender else -total


# =====================================================================
# Partner Signals & Bayesian Belief Context
# =====================================================================

def decode_partner_signals(room: ShengjiRoom, seat: int) -> Dict[str, float]:
    """Infer partner A-holding confidence in each non-trump suit from public play history.

    Agreed convention:
      - When I lead a single non-trump A of suit S:
          * partner responding with {2, 4, 6, J, Q} -> HAS another A (+0.92)
          * partner responding with {3, 7, 8, 9}    -> NO other A (-0.85)
      - Secondary discard signal: when partner is void and discards a 0-point {2, 4, 6, J, Q},
        mildly indicates strength/A there (+0.60), without overriding explicit NO_A (-0.85).
    """
    partner = (seat + 2) % 4
    ts, tr = room.trump_suit, room.trump_rank
    signals: Dict[str, float] = {}

    all_tricks = list(room.trick_history)
    if room.current_trick:
        all_tricks.append({
            "leader": room.leader,
            "winner": None,
            "leadSuit": effective_suit(room.lead_cards[0], ts, tr) if room.lead_cards else None,
            "plays": [{"seat": s, "cards": [c.alias for c in cs]} for s, cs in room.current_trick],
        })

    played_aces: Dict[str, int] = {s: 0 for s in SUITS}
    for trk in all_tricks:
        plays = trk["plays"]
        for p in plays:
            for a in p["cards"]:
                if a not in (SMALL_JOKER, BIG_JOKER) and a[0] == "A":
                    played_aces[a[1]] += 1

        if not plays:
            continue
        lead_p = plays[0]
        lead_seat = lead_p["seat"]
        lead_cards = lead_p["cards"]
        if len(lead_cards) != 1:
            continue
        la = lead_cards[0]
        if la in (SMALL_JOKER, BIG_JOKER):
            continue
        ls = effective_suit(SCard(0, la), ts, tr)
        if ls == "TRUMP":
            continue

        p_resp = next((p for p in plays[1:] if p["seat"] == partner), None)
        if la[0] == "A" and lead_seat == seat and played_aces[la[1]] < room.config.num_decks:
            if p_resp and len(p_resp["cards"]) == 1:
                ra = p_resp["cards"][0]
                if ra not in (SMALL_JOKER, BIG_JOKER) and ra[1] == la[1]:
                    r = ra[0]
                    if r in SIGNAL_HAS_A:
                        signals[la[1]] = 0.92
                    elif r in SIGNAL_NO_A:
                        signals[la[1]] = -0.85

        if p_resp and len(p_resp["cards"]) == 1:
            ra = p_resp["cards"][0]
            if ra not in (SMALL_JOKER, BIG_JOKER):
                rs = effective_suit(SCard(0, ra), ts, tr)
                w_seat = trk.get("winner")
                friendly_win = (w_seat is not None and team_of(w_seat) == team_of(seat))
                if (
                    friendly_win
                    and rs != ls
                    and rs != "TRUMP"
                    and ra[0] in SIGNAL_HAS_A
                    and played_aces[rs] < room.config.num_decks
                ):
                    if signals.get(rs, 0.0) >= 0.0:
                        signals[rs] = max(signals.get(rs, 0.0), 0.60)

    for s in SUITS:
        if played_aces[s] >= room.config.num_decks and s in signals:
            del signals[s]
    return signals


def _sj_unseen_pool(room: ShengjiRoom, my_seat: int) -> Dict[str, int]:
    pool: Dict[str, int] = {}
    for _ in range(room.config.num_decks):
        for s in SUITS:
            for r in RANK_ALIASES:
                a = f"{r}{s}"
                pool[a] = pool.get(a, 0) + 1
        pool[SMALL_JOKER] = pool.get(SMALL_JOKER, 0) + 1
        pool[BIG_JOKER] = pool.get(BIG_JOKER, 0) + 1

    _count_subtract(pool, [c.alias for c in room.seats[my_seat].hand])
    for trk in room.trick_history:
        for p in trk["plays"]:
            _count_subtract(pool, p["cards"])
    for _, cards in room.current_trick:
        _count_subtract(pool, [c.alias for c in cards])
    if my_seat == room.dealer and room.buried_record:
        _count_subtract(pool, room.buried_record)
    return pool


def _build_belief_context(room: ShengjiRoom, my_seat: int, meta: Dict[str, Tuple[int, int, int]]) -> Dict[str, Any]:
    ts, tr = room.trump_suit, room.trump_rank
    pool = _sj_unseen_pool(room, my_seat)
    signals = decode_partner_signals(room, my_seat)

    hard_voids: List[Set[int]] = [
        {_ES_TO_INT[v] for v in room.seat_voids[s] if v in _ES_TO_INT}
        for s in range(4)
    ]
    if room.lead_cards:
        ls_i = meta[room.lead_cards[0].alias][0]
        for s, cs in room.current_trick:
            if any(meta[c.alias][0] != ls_i for c in cs):
                hard_voids[s].add(ls_i)

    # Bayesian inference from public trick history:
    # seat that was void in a side suit on a >=10pt trick and did NOT ruff is likely short in trump
    short_trump_seats: Set[int] = set()
    ruffed_seats: Set[int] = set()
    played_by: Dict[int, List[str]] = {i: [] for i in range(4)}
    for trk in room.trick_history:
        plays = trk["plays"]
        ls_str = trk.get("leadSuit")
        ls_i = _ES_TO_INT.get(ls_str, -1)
        trick_pts = 0
        for p in plays:
            played_by[p["seat"]].extend(p["cards"])
            for a in p["cards"]:
                trick_pts += meta[a][2]
        if ls_i > 0:
            running: List[Tuple[int, List[FCard]]] = []
            for p in plays:
                ps = p["seat"]
                p_fcs = [(0, meta[a][0], meta[a][1], meta[a][2], a) for a in p["cards"]]
                if running and ps != my_seat:
                    es_list = [c[1] for c in p_fcs]
                    # Positive Bayesian signal: ruffed a side suit -> likely holds more trump!
                    if all(e == 0 for e in es_list):
                        ruffed_seats.add(ps)
                    elif trick_pts >= 10 and any(e != ls_i for e in es_list):
                        cur_win = _fast_resolve_trick(running, ts, tr)
                        if team_of(cur_win) != team_of(ps):
                            short_trump_seats.add(ps)
                running.append((ps, p_fcs))

    for s, cs in room.current_trick:
        played_by[s].extend(c.alias for c in cs)

    # Fixed unplayed called cards per seat
    fixed: Dict[int, List[str]] = {i: [] for i in range(4)}
    called_seats: Set[int] = set()
    for ch in room.call_history:
        cs = ch["seat"]
        called_seats.add(cs)
        if cs == my_seat:
            continue
        p_copy = list(played_by.get(cs, []))
        for a in ch["aliases"]:
            if a in p_copy:
                p_copy.remove(a)
            elif pool.get(a, 0) > 0 and len(fixed[cs]) < len(room.seats[cs].hand):
                fixed[cs].append(a)
                _count_subtract(pool, [a])

    # Expand remaining unseen pool once
    rem_aliases: List[str] = []
    for a, cnt in pool.items():
        if cnt > 0:
            rem_aliases.extend([a] * cnt)

    others = [i for i in range(4) if i != my_seat]
    target_sizes = {i: len(room.seats[i].hand) for i in others}
    hide_kitty = my_seat != room.dealer
    kitty_need = room.config.kitty_size if hide_kitty else 0
    return {
        "my_seat": my_seat,
        "partner": (my_seat + 2) % 4,
        "others": others,
        "target_sizes": target_sizes,
        "hide_kitty": hide_kitty,
        "kitty_need": kitty_need,
        "fixed": fixed,
        "rem_aliases": rem_aliases,
        "hard_voids": hard_voids,
        "signals": signals,
        "short_trump_seats": short_trump_seats,
        "ruffed_seats": ruffed_seats,
        "called_seats": called_seats,
        "meta": meta,
        "my_hand_fc": [_to_fcard(c, meta) for c in room.seats[my_seat].hand],
        "buried_fc": [_to_fcard(SCard(40000 + k, a), meta) for k, a in enumerate(room.buried_record)] if not hide_kitty else [],
        "ts": ts,
        "tr": tr,
    }


def _weighted_pick_index(weights: List[float], rng: random.Random) -> int:
    total = sum(weights)
    if total <= 1e-12:
        return rng.randrange(len(weights))
    r = rng.random() * total
    acc = 0.0
    for idx, w in enumerate(weights):
        acc += w
        if r <= acc:
            return idx
    return len(weights) - 1


def _sample_world_bayesian(ctx: Dict[str, Any], rng: random.Random) -> Tuple[List[List[FCard]], List[FCard]]:
    """Sample one Bayesian-weighted determinization consistent with all hard & soft public clues."""
    my_seat = ctx["my_seat"]
    partner = ctx["partner"]
    others = ctx["others"]
    target_sizes = ctx["target_sizes"]
    hard_voids = ctx["hard_voids"]
    signals = ctx["signals"]
    short_trump_seats = ctx["short_trump_seats"]
    called_seats = ctx["called_seats"]
    meta = ctx["meta"]
    kitty_need = ctx["kitty_need"]

    pool = list(ctx["rem_aliases"])
    rng.shuffle(pool)
    hands_a: Dict[int, List[str]] = {i: list(ctx["fixed"][i]) for i in others}
    kitty_a: List[str] = []

    # 1. Partner explicit A-holding positive signals
    for suit, conf in signals.items():
        ace_a = f"A{suit}"
        if conf >= 0.5 and ace_a in pool and len(hands_a[partner]) < target_sizes[partner]:
            if rng.random() < conf:
                pool.remove(ace_a)
                hands_a[partner].append(ace_a)

    # 2. Sample realistic dealer kitty FIRST in one pass (Efraimidis-Spirakis weighted sampling!)
    if kitty_need > 0 and len(pool) >= kitty_need:
        scored: List[Tuple[float, int]] = []
        for idx_p, a in enumerate(pool):
            es_i, ord_v, pts = meta[a]
            if es_i == 0:
                w = 0.06
            elif a[0] == "A":
                w = 0.25
            elif pts > 0:
                w = 0.65
            elif ord_v <= 5:
                w = 4.6
            else:
                w = 2.1
            u = rng.random()
            scored.append((math.log(u if u > 1e-12 else 1e-12) / w, idx_p))
        scored.sort(reverse=True)
        picked_idx = {idx_p for _, idx_p in scored[:kitty_need]}
        kitty_a = [pool[idx_p] for idx_p in picked_idx]
        pool = [pool[idx_p] for idx_p in range(len(pool)) if idx_p not in picked_idx]

    # 3. Distribute remaining cards respecting hard voids + Bayesian soft weights
    # Sort pool so most-constrained cards (jokers/trumps/signaled Aces) assign first
    def constraint_prio(a: str) -> int:
        es_i = meta[a][0]
        if a in (SMALL_JOKER, BIG_JOKER):
            return 0
        if es_i == 0:
            return 1
        if a[0] == "A" and signals.get(a[1], 0.0) <= -0.5:
            return 1
        return 2

    pool.sort(key=constraint_prio)
    for a in pool:
        es_i = meta[a][0]
        cands = [i for i in others if len(hands_a[i]) < target_sizes[i] and es_i not in hard_voids[i]]
        if not cands:
            cands = [i for i in others if len(hands_a[i]) < target_sizes[i]]
        if not cands:
            if len(kitty_a) < kitty_need:
                kitty_a.append(a)
            continue

        # Respect explicit partner NO_A signal when alternatives exist
        if a not in (SMALL_JOKER, BIG_JOKER) and a[0] == "A" and signals.get(a[1], 0.0) <= -0.5:
            non_p = [i for i in cands if i != partner]
            if non_p:
                cands = non_p

        if len(cands) == 1:
            hands_a[cands[0]].append(a)
            continue

        weights: List[float] = []
        for s in cands:
            rem_cap = target_sizes[s] - len(hands_a[s])
            w = float(rem_cap)
            if es_i == 0:
                if s in called_seats:
                    w *= 1.55
                if s in ctx.get("ruffed_seats", ()):
                    w *= 1.45
                if s in short_trump_seats:
                    w *= 0.25
                if (a in (SMALL_JOKER, BIG_JOKER) or a[0] == ctx["tr"]) and s not in called_seats:
                    if a in hands_a[s]:
                        w *= 0.55  # soft prior: players with a pair of top trumps usually called
            weights.append(max(0.01, w))
        pick = cands[_weighted_pick_index(weights, rng)]
        hands_a[pick].append(a)

    # 4. Materialize compact FCard hands
    hands: List[List[FCard]] = [[], [], [], []]
    hands[my_seat] = list(ctx["my_hand_fc"])
    cid = 20000
    for s in others:
        hc: List[FCard] = []
        for a in hands_a[s]:
            es_i, ord_v, pts = meta[a]
            hc.append((cid, es_i, ord_v, pts, a))
            cid += 1
        hands[s] = hc
    if ctx["hide_kitty"]:
        kitty_fc = [(cid + k, meta[a][0], meta[a][1], meta[a][2], a) for k, a in enumerate(kitty_a)]
    else:
        kitty_fc = list(ctx["buried_fc"])
    return hands, kitty_fc


def _sj_sample_worlds(room: ShengjiRoom, my_seat: int, num_worlds: int = 16) -> List[Tuple[Dict[int, List[SCard]], List[SCard]]]:
    """Compatibility wrapper used by fairness/signal unit tests."""
    meta = _card_meta_table(room.trump_suit, room.trump_rank)
    ctx = _build_belief_context(room, my_seat, meta)
    rng = random.Random((room.frame_id * 1013) ^ (room.turn_seq * 131) ^ (my_seat * 37))
    out: List[Tuple[Dict[int, List[SCard]], List[SCard]]] = []
    for _ in range(num_worlds):
        hands, kitty = _sample_world_bayesian(ctx, rng)
        out.append((
            {s: [SCard(c[0], c[4]) for c in hands[s]] for s in range(4)},
            [SCard(c[0], c[4]) for c in kitty],
        ))
    return out


# =====================================================================
# Calling (亮主 / 加固 / 反主) & Multi-Strategy Burying (埋底)
# =====================================================================

def _sj_suit_eval(hand: Sequence[SCard], suit: str, tr_rank: str) -> float:
    # Ordinary cards of `suit` (excluding jokers and off-suit level cards) measure real trump length!
    suit_only = [c for c in hand if not c.is_joker and c.suit == suit and c.rank != tr_rank]
    same_lvl = sum(1 for c in hand if not c.is_joker and c.suit == suit and c.rank == tr_rank)
    by_a: Dict[str, int] = {}
    for c in suit_only:
        by_a[c.alias] = by_a.get(c.alias, 0) + 1
    pairs = sum(cnt // 2 for cnt in by_a.values())
    bjs = sum(1 for c in hand if c.alias == BIG_JOKER)
    sjs = sum(1 for c in hand if c.alias == SMALL_JOKER)
    off_lvl = sum(1 for c in hand if not c.is_joker and c.rank == tr_rank and c.suit != suit)
    aces = sum(1 for c in suit_only if c.rank == "A")
    pts = sum(c.points for c in suit_only)
    return (
        len(suit_only) * 1.45
        + same_lvl * 1.35
        + pairs * 2.1
        + aces * 1.0
        + pts * 0.04
        + bjs * 0.6
        + sjs * 0.4
        + off_lvl * 0.35
    )


def ai_sj_call(room: ShengjiRoom, seat: int) -> List[int]:
    """Strategic Shengji trump call / reinforce / counter / pass decision."""
    info = room.seats[seat]
    if info is None:
        return []
    hand = info.hand
    tr = room.trump_rank
    decks = room.config.num_decks
    cur_str = room.call_strength
    cur_seat = room.call_seat
    cur_suit = room.trump_suit
    partner = (seat + 2) % 4
    is_dealing = room.phase == SPhase.DEALING

    by_a: Dict[str, List[SCard]] = {}
    for c in hand:
        if c.is_joker or c.rank == tr:
            by_a.setdefault(c.alias, []).append(c)

    options: List[Tuple[float, List[int]]] = []
    for _, grp in by_a.items():
        cands = [grp[:1]]
        if decks == 2 and len(grp) >= 2:
            cands.append(grp[:2])
        for chosen in cands:
            res = call_strength([c.alias for c in chosen], tr, decks)
            if res is None:
                continue
            strength, suit = res
            if cur_seat is not None:
                if cur_seat == seat:
                    if not (strength > cur_str and suit == cur_suit):
                        continue
                elif strength <= cur_str:
                    continue

            if suit == "NT":
                bjs = sum(1 for c in hand if c.alias == BIG_JOKER)
                sjs = sum(1 for c in hand if c.alias == SMALL_JOKER)
                lvls = sum(1 for c in hand if not c.is_joker and c.rank == tr)
                aces = sum(1 for c in hand if not c.is_joker and c.rank == "A")
                val = bjs * 3.0 + sjs * 2.2 + lvls * 1.8 + aces * 1.2
                threshold = 8.4 if decks == 2 else 5.2
                if cur_seat is not None and cur_seat != seat and team_of(cur_seat) != team_of(seat):
                    threshold -= 1.2
                if val < threshold:
                    continue
                score = val + strength * 0.8
            else:
                ev = _sj_suit_eval(hand, suit, tr)
                suit_cnt = sum(1 for c in hand if not c.is_joker and c.suit == suit)
                is_game1_grab = room.dealer is None and cur_seat is None
                if is_game1_grab and is_dealing:
                    # Game 1抢庄: call aggressively to contest the bank + 8-card kitty!
                    # Pair calls immediately; single level card calls once suit has >=2 cards (with >=4 cards dealt) or >=3 cards.
                    if len(chosen) == 1 and not (suit_cnt >= 3 or (suit_cnt >= 2 and len(hand) >= 4)):
                        continue
                    score = ev + (3.0 if len(chosen) == 2 else 0.8)
                    min_score = 3.2 if decks == 2 else 2.2
                else:
                    ord_cnt = sum(1 for c in hand if not c.is_joker and c.suit == suit and c.rank != tr)
                    min_cnt = (3 if len(chosen) == 1 else 4) if is_dealing else (3 if decks == 2 and len(chosen) == 1 else 4 if decks == 2 else 1)
                    if suit_cnt < min_cnt and (cur_seat is None or cur_seat != seat):
                        continue
                    if decks == 2 and not is_game1_grab and ord_cnt < 2 and (cur_seat is None or cur_seat != seat):
                        continue
                    if is_dealing and len(chosen) == 1 and suit_cnt < (4 if decks == 2 else 3):
                        continue
                    if is_dealing and decks == 2 and room.dealer == partner and ord_cnt < 3 and cur_seat != seat:
                        continue
                    score = ev + (2.5 if len(chosen) == 2 else 0.0)

                    if cur_seat == seat:
                        score += 3.2
                    elif cur_seat == partner:
                        # Protect partner's established suit unless reinforcing same suit or vastly stronger
                        if suit == cur_suit and len(chosen) == 2 and cur_str == 1:
                            score += 2.0
                        else:
                            cur_ord = sum(1 for c in hand if not c.is_joker and c.suit == cur_suit and c.rank != tr) if cur_suit else 0
                            if not (len(chosen) == 2 and cur_str == 1 and ord_cnt >= max(4, cur_ord + 2)):
                                continue
                    elif cur_seat is not None:
                        score += 2.2

                    if room.dealer is None and ev >= (4.2 if decks == 2 else 3.0):
                        score += 1.0

                    min_score = 6.2 if decks == 2 else 4.0
                if score < min_score:
                    continue

            options.append((score, [c.card_id for c in chosen]))

    if not options:
        return []
    options.sort(key=lambda x: x[0], reverse=True)
    return options[0][1]


def _score_kitty_bury(hand: Sequence[SCard], buried: Sequence[SCard], ts: Optional[str], tr: str) -> float:
    """Evaluate a complete candidate bury using Shengji voiding, pair/tractor & koudi risk."""
    b_ids = {c.card_id for c in buried}
    kept = [c for c in hand if c.card_id not in b_ids]
    buried_pts = sum(c.points for c in buried)

    trumps = [c for c in kept if effective_suit(c, ts, tr) == "TRUMP"]
    has_bj = any(c.alias == BIG_JOKER for c in trumps)
    t_by_a: Dict[str, int] = {}
    for c in trumps:
        t_by_a[c.alias] = t_by_a.get(c.alias, 0) + 1
    has_top_t_pair = any(cnt >= 2 and (a in (BIG_JOKER, SMALL_JOKER) or a[0] == tr) for a, cnt in t_by_a.items())
    koudi_risk = max(0.20, 1.30 - 0.10 * len(trumps) - (0.35 if has_bj else 0.0) - (0.20 if has_top_t_pair else 0.0))

    score = -buried_pts * koudi_risk * 1.15
    # Penalize burying trump/joker/level cards
    for c in buried:
        es = effective_suit(c, ts, tr)
        if c.is_joker:
            score -= 100.0
        elif es == "TRUMP":
            score -= 60.0 if c.rank == tr else 20.0
        elif c.rank == "A":
            score -= 38.0
        elif c.rank == "K":
            score -= 14.0

    # Reward voided non-trump suits in kept hand
    kept_suits: Dict[str, List[SCard]] = {}
    orig_non_tr_suits: Set[str] = set()
    for c in hand:
        es = effective_suit(c, ts, tr)
        if es != "TRUMP":
            orig_non_tr_suits.add(es)
    for c in kept:
        kept_suits.setdefault(effective_suit(c, ts, tr), []).append(c)

    for s in orig_non_tr_suits:
        s_cards = kept_suits.get(s, [])
        if len(s_cards) == 0:
            score += 36.0 + (14.0 if len(trumps) >= 6 else 0.0)
        elif len(s_cards) == 1 and s_cards[0].rank != "A":
            score += 10.0  # nearly void (1-trick void!)

    # Reward preserved pairs, tractors, and controlled long side suits (AI-20)
    for es, grp in kept_suits.items():
        if es == "TRUMP":
            continue
        a_cnt = sum(1 for c in grp if c.rank == "A")
        has_a = a_cnt > 0
        has_k = any(c.rank == "K" for c in grp)
        n_g = len(grp)
        if has_a:
            score += (1.2 * a_cnt + 0.4) * n_g
        elif has_k:
            score += 0.6 * n_g
        elif n_g >= 5:
            score += 0.25 * n_g
        if n_g == 1 and grp[0].points > 0:
            score -= grp[0].points * 0.7
        elif n_g == 2:
            pts_g = sum(c.points for c in grp)
            if pts_g >= 10 and not has_a and grp[0].alias != grp[1].alias:
                score -= pts_g * 0.35
        comps = decompose_same_suit(grp, ts, tr)
        for comp in comps:
            if comp.kind == "tractor":
                score += 48.0 * comp.length
            elif comp.kind == "pair":
                score += 28.0 + (12.0 if comp.top_order >= 11 else 0.0)
    return score


def ai_sj_bury(room: ShengjiRoom, seat: int) -> List[int]:
    """Multi-strategy kitty burying (inspired by smallnest/Tractor & pro Shengji theory)."""
    info = room.seats[seat]
    if info is None:
        return []
    hand = info.hand
    ts, tr = room.trump_suit, room.trump_rank
    need = room.config.kitty_size
    if len(hand) <= need:
        return [c.card_id for c in hand]

    by_alias: Dict[str, int] = {}
    suit_counts: Dict[str, int] = {}
    for c in hand:
        by_alias[c.alias] = by_alias.get(c.alias, 0) + 1
        es = effective_suit(c, ts, tr)
        suit_counts[es] = suit_counts.get(es, 0) + 1

    # Strategy 1: Void-first (aggressively empty short non-trump suits)
    def void_first_key(c: SCard) -> float:
        es = effective_suit(c, ts, tr)
        ro = rank_order_in_suit(c, ts, tr)
        if es == "TRUMP":
            return 200.0 + ro * 4.0
        sc = suit_counts[es] * 18.0 + ro * 1.6
        if by_alias[c.alias] >= 2:
            sc += 34.0
        if c.rank == "A":
            sc += 48.0
        return sc

    # Strategy 2: Point-safe (protect 5/10/K against koudi)
    def point_safe_key(c: SCard) -> float:
        es = effective_suit(c, ts, tr)
        ro = rank_order_in_suit(c, ts, tr)
        if es == "TRUMP":
            return 200.0 + ro * 4.0
        sc = ro * 2.0 + (c.points * 3.2 if c.points else 0.0)
        if by_alias[c.alias] >= 2:
            sc += 28.0
        if c.rank == "A":
            sc += 40.0
        if suit_counts[es] <= 3:
            sc -= (4 - suit_counts[es]) * 10.0
        return sc

    # Strategy 3: Balanced hybrid
    trumps = [c for c in hand if effective_suit(c, ts, tr) == "TRUMP"]
    strong_trump = len(trumps) >= (8 if room.config.num_decks == 2 else 5) and any(c.is_joker for c in trumps)
    def hybrid_key(c: SCard) -> float:
        es = effective_suit(c, ts, tr)
        ro = rank_order_in_suit(c, ts, tr)
        if es == "TRUMP":
            return 200.0 + ro * 4.0 + (20.0 if by_alias[c.alias] >= 2 else 0.0)
        sc = ro * 2.0
        if c.rank == "A":
            sc += 40.0
        elif c.rank == "K":
            sc += 18.0
        if by_alias[c.alias] >= 2:
            sc += 30.0
        if suit_counts[es] <= 3:
            sc -= (4 - suit_counts[es]) * 14.0
        if c.points > 0:
            sc += 6.0 if strong_trump else 22.0 + c.points * 0.7
        return sc

    candidates: List[List[SCard]] = [
        sorted(hand, key=void_first_key)[:need],
        sorted(hand, key=point_safe_key)[:need],
        sorted(hand, key=hybrid_key)[:need],
    ]
    # Strategy 4: Explicit single-suit void attempt for each short non-trump suit (len <= need)
    non_tr_suits = sorted(
        (es for es, cnt in suit_counts.items() if es != "TRUMP" and cnt <= need),
        key=lambda es: suit_counts[es],
    )
    for es in non_tr_suits[:3]:
        forced = [c for c in hand if effective_suit(c, ts, tr) == es]
        rem = [c for c in sorted(hand, key=hybrid_key) if effective_suit(c, ts, tr) != es]
        candidates.append(forced + rem[: need - len(forced)])

    best_bury = max(candidates, key=lambda b: _score_kitty_bury(hand, b, ts, tr))
    return [c.card_id for c in best_bury]


# =====================================================================
# Clustered Move Generation (WhoDesigned mvGen.py inspired)
# =====================================================================

def _sj_lead_candidates(room: ShengjiRoom, seat: int) -> List[List[SCard]]:
    """Generate diverse, un-starved, high-value lead candidates across ALL suits."""
    hand = room.seats[seat].hand
    ts, tr = room.trump_suit, room.trump_rank
    partner = (seat + 2) % 4
    unseen_counts = _sj_unseen_pool(room, seat)
    unseen_cards: List[SCard] = []
    uid = 30000
    for a, cnt in unseen_counts.items():
        for _ in range(cnt):
            unseen_cards.append(SCard(uid, a))
            uid += 1
    hard_voids = _sj_hard_voids_str(room)

    by_suit: Dict[str, List[SCard]] = {}
    for c in hand:
        by_suit.setdefault(effective_suit(c, ts, tr), []).append(c)

    suit_buckets: List[List[List[SCard]]] = []
    seen_keys: Set[Tuple[str, ...]] = set()

    def add_to(bucket: List[List[SCard]], cards: List[SCard]) -> None:
        if not cards:
            return
        k = tuple(sorted(c.alias for c in cards))
        if k not in seen_keys:
            seen_keys.add(k)
            bucket.append(cards)

    opp_sim = [unseen_cards if s != seat else [] for s in range(4)]
    opp1, opp2 = (seat + 1) % 4, (seat + 3) % 4
    safe_buckets: List[List[List[SCard]]] = []
    risky_buckets: List[List[List[SCard]]] = []

    for es, grp in by_suit.items():
        bucket: List[List[SCard]] = []
        comps = decompose_same_suit(grp, ts, tr)
        opp_void_ruff = (es != "TRUMP") and any(
            es in hard_voids[o] and "TRUMP" not in hard_voids[o] for o in (opp1, opp2)
        )

        # 1. Guaranteed iron throw (铁甩) — never throw a side suit an opponent can ruff!
        #    AI-09: on trump throws with jokers, never bundle a non-joker card with an unseen equal copy.
        if len(comps) >= 2 and not opp_void_ruff:
            unbeaten: List[Component] = []
            for comp in comps:
                b, _ = check_throw_beaten_details(seat, [comp], es, opp_sim, ts, tr)
                if b is None:
                    unbeaten.append(comp)
            if es == "TRUMP" and any(any(c.is_joker for c in comp.cards) for comp in unbeaten):
                unbeaten = [
                    comp for comp in unbeaten
                    if all(c.is_joker or unseen_counts.get(c.alias, 0) == 0 for c in comp.cards)
                ]
            if len(unbeaten) >= 2:
                add_to(bucket, [c for comp in unbeaten for c in comp.cards])
            # 2. Probabilistic throw: pair highest-order component (e.g. A) with a 0-pt companion
            #    (e.g. tractor 3322 or pair 22). Note decompose_same_suit orders by shape length,
            #    NOT top_order, so never assume comps[0] is the strongest component!
            if es != "TRUMP":
                top_comp = max(comps, key=lambda c: c.top_order)
                if top_comp.top_order >= 11:
                    zero_comps = [c for c in comps if c is not top_comp and all(x.points == 0 for x in c.cards)]
                    if zero_comps:
                        zero_comps.sort(key=lambda c: (-len(c.cards), c.top_order))
                        add_to(bucket, top_comp.cards + zero_comps[0].cards)
                        if len(zero_comps) > 1 and zero_comps[-1] is not zero_comps[0]:
                            add_to(bucket, top_comp.cards + zero_comps[-1].cards)

        singles_only = sorted(grp, key=lambda c: rank_order_in_suit(c, ts, tr))
        if es == "TRUMP":
            # For trump leads: prefer top non-joker (or BJ if held) to avoid feeding SJ straight into unseen BJ!
            bj_unseen = unseen_counts.get(BIG_JOKER, 0) > 0
            non_j = [c for c in singles_only if not c.is_joker]
            if non_j:
                add_to(bucket, [non_j[-1]])
                if len(non_j) >= 2:
                    add_to(bucket, [non_j[0]])
            if singles_only[-1].alias == BIG_JOKER or not bj_unseen:
                add_to(bucket, [singles_only[-1]])
            for comp in comps:
                if comp.kind in ("tractor", "pair"):
                    add_to(bucket, comp.cards)
            if len(non_j) >= 3:
                add_to(bucket, [non_j[-2]])
        elif opp_void_ruff:
            # Opponent is KNOWN void in this suit with trump! Only keep a 0-pt safe low fallback at lowest priority.
            safe_low = min(singles_only, key=lambda c: (1 if c.points else 0, rank_order_in_suit(c, ts, tr)))
            add_to(bucket, [safe_low])
        else:
            # 3. Highest single (cash Ace)
            add_to(bucket, [singles_only[-1]])
            # 4. Tractors & pairs (top pair pulls enemy pairs / builds control)
            for comp in comps:
                if comp.kind in ("tractor", "pair"):
                    add_to(bucket, comp.cards)
            # 5. Safe low 0-pt single
            if len(singles_only) >= 2:
                safe_low = min(singles_only, key=lambda c: (1 if c.points else 0, rank_order_in_suit(c, ts, tr)))
                add_to(bucket, [safe_low])
            # 6. Partner-void point lead ONLY if opponents are NOT known void here
            if es in hard_voids[partner] and "TRUMP" not in hard_voids[partner]:
                pts_only = [c for c in singles_only if c.points > 0]
                if pts_only:
                    add_to(bucket, [pts_only[-1]])
            # 7. Second-highest single (avoid leading K/T blindly when A unseen unless safe)
            if len(singles_only) >= 2 and singles_only[-2].points == 0:
                add_to(bucket, [singles_only[-2]])

        if bucket:
            if opp_void_ruff:
                risky_buckets.append(bucket)
            else:
                safe_buckets.append(bucket)

    # Put safe suits & trump first; only fall back to opp-void suits when nothing safe remains!
    suit_buckets = safe_buckets if safe_buckets else risky_buckets

    # Round-robin across suits so no suit (C/D) is ever starved!
    cands: List[List[SCard]] = []
    max_cap = 18
    depth = 0
    while len(cands) < max_cap:
        added_any = False
        for bucket in suit_buckets:
            if depth < len(bucket):
                cands.append(bucket[depth])
                added_any = True
                if len(cands) >= max_cap:
                    break
        if not added_any:
            break
        depth += 1
    return cands if cands else [[hand[0]]]


def _sj_hard_voids_str(room: ShengjiRoom) -> List[Set[str]]:
    ts, tr = room.trump_suit, room.trump_rank
    voids: List[Set[str]] = [set(s) for s in room.seat_voids]
    if room.lead_cards:
        ls = effective_suit(room.lead_cards[0], ts, tr)
        for s, cs in room.current_trick:
            if any(effective_suit(c, ts, tr) != ls for c in cs):
                voids[s].add(ls)
    return voids


def _sj_follow_candidates_v2(room: ShengjiRoom, seat: int) -> List[List[SCard]]:
    """Clustered legal follow generator prioritizing signals, ruffing, point feeds & pair/tractor integrity."""
    hand = room.seats[seat].hand
    lead = room.lead_cards
    ts, tr = room.trump_suit, room.trump_rank
    need = len(lead)
    ls = effective_suit(lead[0], ts, tr)
    in_suit = [c for c in hand if effective_suit(c, ts, tr) == ls]
    out_suit = [c for c in hand if effective_suit(c, ts, tr) != ls]
    partner = (seat + 2) % 4
    my_team = team_of(seat)
    hard_voids = _sj_hard_voids_str(room)
    cur_win = resolve_shengji_trick(room.current_trick, ts, tr) if room.current_trick else seat
    opp_winning = team_of(cur_win) != my_team
    is_last = len(room.current_trick) == 3
    partner_played = any(s == partner for s, _ in room.current_trick)
    partner_might_ruff = (
        len(lead) == 1
        and (not partner_played)
        and ls != "TRUMP"
        and ls in hard_voids[partner]
        and "TRUMP" not in hard_voids[partner]
    )
    # Never voluntarily gift losing point cards to an opponent-controlled trick when 0-pt cards exist!
    prune_point_gifts = opp_winning and (is_last or not partner_might_ruff)

    cands: List[List[SCard]] = []
    seen: Set[Tuple[str, ...]] = set()

    def try_add(cs: List[SCard]) -> None:
        if len(cs) != need:
            return
        k = tuple(sorted(c.alias for c in cs))
        if k in seen:
            return
        if validate_shengji_follow(hand, cs, lead, ts, tr) is None:
            seen.add(k)
            cands.append(cs)

    if need == 1:
        if in_suit:
            by_ord = sorted(in_suit, key=lambda x: rank_order_in_suit(x, ts, tr))
            zero_pts = [c for c in by_ord if c.points == 0]
            win_cards = [
                c for c in by_ord
                if team_of(resolve_shengji_trick(list(room.current_trick) + [(seat, [c])], ts, tr)) == my_team
            ]
            win_ids = {c.card_id for c in win_cards}
            block_losing_pts = prune_point_gifts and bool(zero_pts)
            # Strict overkill pruning (AI-05) & losing high-control pruning (AI-11):
            # AI-24: only prune higher winners on seat 4 (is_last); before seat 4, a higher trump/joker
            # is NOT overkill when opponents behind can still beat win_cards[0] (e.g. BJ over JC).
            overkill_ids: Set[int] = set()
            if opp_winning and win_cards and is_last:
                overkill_ids = {c.card_id for c in win_cards[1:]}
            if opp_winning:
                alias_cnt: Dict[str, int] = {}
                for hc in in_suit:
                    alias_cnt[hc.alias] = alias_cnt.get(hc.alias, 0) + 1
                cheap_losers = [
                    hc for hc in by_ord
                    if hc.card_id not in win_ids
                    and hc.points == 0
                    and alias_cnt[hc.alias] == 1
                    and not hc.is_joker
                    and hc.rank != "A"
                    and hc.rank != tr
                ]
                if cheap_losers:
                    win_ord = max(
                        rank_order_in_suit(cs[0], ts, tr)
                        for _, cs in room.current_trick
                        if effective_suit(cs[0], ts, tr) == ls
                    )
                    cheapest_ord = rank_order_in_suit(cheap_losers[0], ts, tr)
                    for hc in by_ord:
                        if hc.card_id in win_ids or hc.points > 0:
                            continue
                        hc_ord = rank_order_in_suit(hc, ts, tr)
                        if hc_ord > cheapest_ord and (
                            hc.is_joker or hc.rank == "A" or hc.rank == tr or (hc_ord == win_ord and win_ord >= 10)
                        ):
                            overkill_ids.add(hc.card_id)

            def _allowed_single(c: SCard) -> bool:
                if c.card_id in overkill_ids:
                    return False
                if block_losing_pts and c.points > 0 and c.card_id not in win_ids:
                    return False
                return True

            # Partner A-lead signal candidates MUST always be present!
            if room.leader == partner and ls != "TRUMP" and not lead[0].is_joker and lead[0].rank == "A":
                for sig_set in (SIGNAL_HAS_A, SIGNAL_NO_A):
                    match = [c for c in by_ord if c.rank in sig_set and c.rank != "A"]
                    if match:
                        try_add([match[0]])
            # Lowest 0-pt, lowest overall (if allowed), highest (if allowed), smallest winning card
            if zero_pts:
                if _allowed_single(zero_pts[0]):
                    try_add([zero_pts[0]])
                if len(zero_pts) >= 2 and _allowed_single(zero_pts[-1]):
                    try_add([zero_pts[-1]])
            if _allowed_single(by_ord[0]):
                try_add([by_ord[0]])
            if _allowed_single(by_ord[-1]):
                try_add([by_ord[-1]])
            if win_cards:
                try_add([win_cards[0]])
            # Point cards: allow if feeding partner, if card actually wins (and not overkill), or if forced
            pts_only = sorted([c for c in in_suit if c.points > 0], key=lambda x: (-x.points, rank_order_in_suit(x, ts, tr)))
            for pc in pts_only:
                if not _allowed_single(pc):
                    continue
                try_add([pc])
                if len([x for x in cands if x[0].points > 0]) >= 2:
                    break
            # Fill up to 12 distinct representatives (skipping dominated losing point gifts & overkill!)
            # AI-08: collapse redundant small losing non-point trumps (keep lowest and highest)
            small_lose_tr: List[SCard] = []
            for c in by_ord:
                if len(cands) >= 12:
                    break
                if not _allowed_single(c):
                    continue
                if (
                    ls == "TRUMP"
                    and c.card_id not in win_ids
                    and c.points == 0
                    and not c.is_joker
                    and c.rank != tr
                    and rank_order_in_suit(c, ts, tr) <= 8
                ):
                    small_lose_tr.append(c)
                    continue
                try_add([c])
            if small_lose_tr:
                try_add([small_lose_tr[0]])
                if len(small_lose_tr) >= 2:
                    try_add([small_lose_tr[-1]])
        else:
            # Void in led suit: smallest winning trump, plus point-bearing winning trump (AI-22!).
            # Also allow non-last trump ruff when partner temporarily leads a non-trump point trick
            # (e.g. partner leads KS while 2nd AS is unseen and 4th seat can still win/steal points).
            trumps = sorted([c for c in out_suit if effective_suit(c, ts, tr) == "TRUMP"], key=lambda x: rank_order_in_suit(x, ts, tr))
            non_tr = [c for c in out_suit if effective_suit(c, ts, tr) != "TRUMP"]
            trick_pts_now = sum(c.points for _, cs in room.current_trick for c in cs)
            can_secure_pts_before_opp = (
                (not opp_winning)
                and (not is_last)
                and ls != "TRUMP"
                and trick_pts_now >= 5
                and bool(trumps)
            )
            if trumps and (opp_winning or not non_tr or can_secure_pts_before_opp):
                min_win_t: Optional[SCard] = None
                win_trumps: List[SCard] = []
                for c in trumps:
                    w = resolve_shengji_trick(list(room.current_trick) + [(seat, [c])], ts, tr)
                    if team_of(w) == my_team:
                        win_trumps.append(c)
                        if min_win_t is None:
                            min_win_t = c
                if min_win_t is not None:
                    try_add([min_win_t])
                    # AI-22: explicitly offer highest non-joker point-bearing winning trump (e.g. KC/TC/5C)
                    pt_win_t = [c for c in win_trumps if c.points > 0 and not c.is_joker]
                    if pt_win_t:
                        pt_win_t.sort(key=lambda x: (-x.points, rank_order_in_suit(x, ts, tr)))
                        try_add([pt_win_t[0]])
                    # Before 4th seat on a point-rich trick, allow at most one mid non-joker over-ruff trump
                    if not is_last and trick_pts_now >= 10:
                        mid_t = [c for c in win_trumps if not c.is_joker and c.card_id != min_win_t.card_id and rank_order_in_suit(c, ts, tr) > rank_order_in_suit(min_win_t, ts, tr)]
                        if mid_t:
                            try_add([mid_t[0]])
                elif not non_tr:
                    try_add([trumps[0]])
            elif trumps and not opp_winning and len(non_tr) == 0:
                try_add([trumps[0]])
            # Shortest non-trump suit 0-pt discard
            s_cnt: Dict[str, int] = {}
            for c in non_tr:
                s_cnt[c.suit] = s_cnt.get(c.suit, 0) + 1
            if non_tr:
                zero_nt = [c for c in non_tr if c.points == 0]
                low_short = sorted(non_tr, key=lambda c: (1 if c.points else 0, s_cnt[c.suit], rank_order_in_suit(c, ts, tr)))
                try_add([low_short[0]])
                if len(low_short) >= 2 and (not (prune_point_gifts and zero_nt) or low_short[1].points == 0):
                    try_add([low_short[1]])
                if not (prune_point_gifts and zero_nt):
                    pts_out = sorted([c for c in non_tr if c.points > 0], key=lambda c: (-c.points, s_cnt[c.suit], rank_order_in_suit(c, ts, tr)))
                    for pc in pts_out[:2]:
                        try_add([pc])
                # Secondary signal discard in suit where we hold A
                sig_disc = [c for c in non_tr if c.points == 0 and c.rank in SIGNAL_HAS_A and any(h.alias == f"A{c.suit}" for h in hand)]
                if sig_disc:
                    try_add([sig_disc[0]])
            if not cands:
                try_add([out_suit[0]])
        return cands or [[(in_suit or hand)[0]]]

    # Multi-card follow
    by_a: Dict[str, List[SCard]] = {}
    for c in in_suit:
        by_a.setdefault(c.alias, []).append(c)
    pairs = sorted([g[:2] for g in by_a.values() if len(g) >= 2], key=lambda p: rank_order_in_suit(p[0], ts, tr))

    if len(in_suit) <= need:
        rem = need - len(in_suit)
        s_cnt: Dict[str, int] = {}
        a_cnt: Dict[str, int] = {}
        for c in out_suit:
            es = effective_suit(c, ts, tr)
            s_cnt[es] = s_cnt.get(es, 0) + 1
            a_cnt[c.alias] = a_cnt.get(c.alias, 0) + 1

        # Rank non-trump discards cleanly: NEVER burn trumps or side Aces when junk non-trumps exist!
        keep_ctrl_out = sorted(
            out_suit,
            key=lambda c: (
                1 if effective_suit(c, ts, tr) == "TRUMP" else 0,
                1 if c.points > 0 else 0,
                1 if (c.rank == "A" and not c.is_joker) else 0,
                1 if a_cnt[c.alias] >= 2 else 0,
                s_cnt[effective_suit(c, ts, tr)],
                rank_order_in_suit(c, ts, tr),
            ),
        )
        void_short_out = sorted(
            out_suit,
            key=lambda c: (
                1 if effective_suit(c, ts, tr) == "TRUMP" else 0,
                1 if c.points > 0 else 0,
                1 if (c.rank == "A" and not c.is_joker) else 0,
                s_cnt[effective_suit(c, ts, tr)],
                rank_order_in_suit(c, ts, tr),
            ),
        )
        pt_out = sorted(
            out_suit,
            key=lambda c: (
                1 if effective_suit(c, ts, tr) == "TRUMP" else 0,
                -c.points,
                1 if (c.rank == "A" and not c.is_joker) else 0,
                1 if a_cnt[c.alias] >= 2 else 0,
                rank_order_in_suit(c, ts, tr),
            ),
        )
        try_add(in_suit + keep_ctrl_out[:rem])
        try_add(in_suit + void_short_out[:rem])
        # Only offer point-feed discards when partner is winning / might ruff (or forced)!
        # AI-07: when 0 < len(zero_nt_out) < rem, use ALL zero-point non-trump cards FIRST!
        zero_nt_out = [c for c in out_suit if effective_suit(c, ts, tr) != "TRUMP" and c.points == 0]
        if not (prune_point_gifts and zero_nt_out):
            try_add(in_suit + pt_out[:rem])
        elif prune_point_gifts and 0 < len(zero_nt_out) < rem:
            z_ids = {c.card_id for c in zero_nt_out}
            rest_fill = sorted(
                [c for c in out_suit if c.card_id not in z_ids],
                key=lambda c: (
                    1 if effective_suit(c, ts, tr) == "TRUMP" else 0,
                    c.points,
                    1 if (c.rank == "A" and not c.is_joker) else 0,
                    1 if a_cnt[c.alias] >= 2 else 0,
                    rank_order_in_suit(c, ts, tr),
                ),
            )
            best_sluff = in_suit + zero_nt_out + rest_fill[: rem - len(zero_nt_out)]
            max_pts_ok = sum(c.points for c in best_sluff)
            cands = [
                cs for cs in cands
                if sum(c.points for c in cs) <= max_pts_ok
            ]
            try_add(best_sluff)

        # Also offer lowest non-trump 0-pt pair discard if available (e.g. clean pair sluff)
        if not in_suit and rem == 2:
            nt_pairs = sorted(
                [
                    [c for c in out_suit if c.alias == al][:2]
                    for al, cnt in a_cnt.items()
                    if cnt >= 2 and effective_suit(next(c for c in out_suit if c.alias == al), ts, tr) != "TRUMP"
                ],
                key=lambda p: (1 if p[0].points > 0 else 0, 1 if p[0].rank == "A" else 0, rank_order_in_suit(p[0], ts, tr)),
            )
            if nt_pairs:
                try_add(nt_pairs[0])

        # Only offer trump-kill (杀牌) when trumps can ACTUALLY match the lead structure to WIN!
        if not in_suit:
            trumps = sorted([c for c in out_suit if effective_suit(c, ts, tr) == "TRUMP"], key=lambda c: rank_order_in_suit(c, ts, tr))
            if len(trumps) >= need:
                lead_comps = decompose_same_suit(lead, ts, tr)
                lead_t_lens = sorted((c.length for c in lead_comps if c.kind == "tractor"), reverse=True)
                lead_total_pairs = sum(c.length for c in lead_comps if c.kind in ("tractor", "pair"))

                if lead_total_pairs == 0:
                    # Pure single(s) throw: single trumps can legally beat
                    try_add(trumps[:need])
                    try_add(trumps[-need:])
                else:
                    # Pair / tractor / pair-throw: ONLY structurally winning trump pairs/tractors!
                    # Never throw loose single trumps (e.g., 4C + 5C or KC + 3H) onto a side pair!
                    t_by_a: Dict[str, List[SCard]] = {}
                    for c in trumps:
                        t_by_a.setdefault(c.alias, []).append(c)
                    t_pairs = sorted([g[:2] for g in t_by_a.values() if len(g) >= 2], key=lambda p: rank_order_in_suit(p[0], ts, tr))
                    if len(t_pairs) >= lead_total_pairs:
                        if need == 2 and lead_total_pairs == 1 and not lead_t_lens:
                            win_pairs = [
                                tp for tp in t_pairs
                                if team_of(resolve_shengji_trick(list(room.current_trick) + [(seat, tp)], ts, tr)) == my_team
                            ]
                            if win_pairs:
                                try_add(win_pairs[0])
                                if len(win_pairs) > 1:
                                    try_add(win_pairs[-1])
                        else:
                            for base in ([c for p in t_pairs for c in p], [c for p in reversed(t_pairs) for c in p]):
                                picked = base[:need]
                                used = {c.card_id for c in picked}
                                for c in trumps:
                                    if len(picked) >= need:
                                        break
                                    if c.card_id not in used:
                                        picked.append(c)
                                        used.add(c.card_id)
                                if len(picked) == need:
                                    w = resolve_shengji_trick(list(room.current_trick) + [(seat, picked)], ts, tr)
                                    if team_of(w) == my_team:
                                        try_add(picked)
    else:
        in_low = sorted(in_suit, key=lambda c: (1 if c.points else 0, rank_order_in_suit(c, ts, tr)))
        in_high = sorted(in_suit, key=lambda c: (-rank_order_in_suit(c, ts, tr), c.points))
        in_pt = sorted(in_suit, key=lambda c: (-c.points, rank_order_in_suit(c, ts, tr)))
        try_add(in_low[:need])
        try_add(in_high[:need])
        try_add(in_pt[:need])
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
            try_add(picked)
        # Preserve pairs when losing (fill singles before breaking pairs!)
        singles_first = sorted(in_suit, key=lambda c: (len(by_a[c.alias]), 1 if c.points else 0, rank_order_in_suit(c, ts, tr)))
        try_add(singles_first[:need])

    return cands or [build_legal_follow(hand, lead, ts, tr)]


def _sj_signal_bonus(room: ShengjiRoom, seat: int, cand: List[SCard]) -> float:
    """Agreed partner signaling & follow-up bonus."""
    ts, tr = room.trump_suit, room.trump_rank
    hand = room.seats[seat].hand
    partner = (seat + 2) % 4

    if len(room.lead_cards) == 1 and room.leader == partner and len(cand) == 1:
        la = room.lead_cards[0].alias
        ls = effective_suit(room.lead_cards[0], ts, tr)
        if ls != "TRUMP" and not room.lead_cards[0].is_joker and la[0] == "A":
            c = cand[0]
            if effective_suit(c, ts, tr) == ls and c.rank != "A":
                has_other_a = any(h.alias == la for h in hand)
                if has_other_a and c.rank in SIGNAL_HAS_A:
                    return 32.0
                if has_other_a and c.rank in SIGNAL_NO_A:
                    return -18.0
                if (not has_other_a) and c.rank in SIGNAL_NO_A:
                    return 18.0
                if (not has_other_a) and c.rank in SIGNAL_HAS_A:
                    return -12.0

    if room.lead_cards and len(cand) == 1 and not room.lead_cards[0].is_joker:
        ls = effective_suit(room.lead_cards[0], ts, tr)
        c = cand[0]
        cs = effective_suit(c, ts, tr)
        if cs != ls and cs != "TRUMP" and not c.is_joker and c.points == 0:
            win = resolve_shengji_trick(list(room.current_trick) + [(seat, cand)], ts, tr)
            if team_of(win) == team_of(seat) and any(h.alias == f"A{c.suit}" for h in hand):
                if c.rank in SIGNAL_HAS_A:
                    return 10.0

    if not room.lead_cards and len(cand) == 1:
        sigs = decode_partner_signals(room, seat)
        c = cand[0]
        if not c.is_joker and effective_suit(c, ts, tr) != "TRUMP" and sigs.get(c.suit, 0.0) >= 0.7:
            if c.rank in ("K", "T", "5"):
                return 16.0
    return 0.0


# =====================================================================
# Fast Inner-Tree Candidate Gen & Tactical Rollout Policy (v2)
# =====================================================================

def _required_pairs_i(
    prs: List[Tuple[int, int]], lead_prs: List[Tuple[int, int]], prefer_low: bool,
) -> List[int]:
    """Aliases of the pairs a follower must show: every led tractor it can answer, then plain pairs."""
    req = min(len(lead_prs), len(prs))
    if req == 0:
        return []
    picked: List[int] = []
    if req >= 2:
        lens = tractor_lens(_order_counts_i(lead_prs))
        if lens:
            matched, tops = match_tractors(_order_counts_i(prs), lens, prefer_low)
            for length, top in zip(matched, tops):
                for o in range(top - length + 1, top + 1):
                    picked.append(next(ai for po, ai in prs if po == o and ai not in picked))
    for _, ai in (prs if prefer_low else reversed(prs)):
        if len(picked) >= req:
            break
        if ai not in picked:
            picked.append(ai)
    return picked


def _order_counts_i(prs: List[Tuple[int, int]]) -> Tuple[int, ...]:
    counts = [0] * 16
    for o, _ in prs:
        counts[o] += 1
    return tuple(counts)


def _fast_follow_in_suit(in_s: List[FCard], lead: List[FCard], prefer_low: bool) -> List[FCard]:
    """Legal follow with more led-suit cards than needed: owed tractors and pairs first, then filler."""
    need = len(lead)

    def pairs_of(cards: List[FCard]) -> List[Tuple[int, str]]:
        seen: Set[str] = set()
        prs = [(c[2], c[4]) for c in cards if c[4] in seen or seen.add(c[4])]
        return sorted(prs)

    owed = set(_required_pairs_i(pairs_of(in_s), pairs_of(lead), prefer_low))
    picked = [c for c in in_s if c[4] in owed]
    if prefer_low:
        fill = sorted(in_s, key=lambda x: (1 if x[3] else 0, x[2]))
    else:
        fill = sorted(in_s, key=lambda x: (-x[2], x[3]))
    return picked + [c for c in fill if c[4] not in owed][:need - len(picked)]


def _fast_tree_cands(hand: List[FCard], lead: List[FCard], ts: Optional[str], tr: str, max_k: int = 6) -> List[List[FCard]]:
    """Lightweight legal move candidates for internal tree nodes (fast tuple ops)."""
    if not lead:
        # Group by effective suit; offer top single, safe low single, and one pair per suit
        by_es: Dict[int, List[FCard]] = {}
        for c in hand:
            by_es.setdefault(c[1], []).append(c)
        out: List[List[FCard]] = []
        seen: Set[Tuple[str, ...]] = set()
        def add(cs: List[FCard]) -> None:
            k = tuple(sorted(x[4] for x in cs))
            if k not in seen:
                seen.add(k)
                out.append(cs)
        for es, grp in by_es.items():
            grp_s = sorted(grp, key=lambda x: x[2])
            add([grp_s[-1]])
            if len(grp_s) >= 2:
                add([min(grp_s, key=lambda x: (1 if x[3] else 0, x[2]))])
            by_a: Dict[str, List[FCard]] = {}
            for c in grp_s:
                by_a.setdefault(c[4], []).append(c)
            for g in by_a.values():
                if len(g) >= 2:
                    add(g[:2])
                    break
        return out[:max_k] if out else [[hand[0]]]

    need = len(lead)
    ls = lead[0][1]
    in_s = [c for c in hand if c[1] == ls]
    out_s = [c for c in hand if c[1] != ls]
    if need == 1:
        pool = in_s if in_s else out_s
        if not pool:
            return [[hand[0]]]
        pool_s = sorted(pool, key=lambda x: x[2])
        zero_p = [c for c in pool_s if c[3] == 0]
        out: List[List[FCard]] = []
        seen: Set[str] = set()
        def add1(c: FCard) -> None:
            if c[4] not in seen:
                seen.add(c[4])
                out.append([c])
        if zero_p:
            add1(zero_p[0])
            if len(zero_p) >= 2:
                add1(zero_p[-1])
        add1(pool_s[0])
        add1(pool_s[-1])
        pts_p = [c for c in pool_s if c[3] > 0]
        # Avoid offering point discards inside tree when 0-pt cards exist unless card is high/winning
        if pts_p and (not zero_p or pts_p[-1][2] >= 11):
            add1(pts_p[-1])
        if not in_s:
            trumps = sorted([c for c in out_s if c[1] == 0], key=lambda x: x[2])
            if trumps:
                add1(trumps[0])
                add1(trumps[-1])
        return out[:max_k] if out else [[pool_s[0]]]

    # Multi-card internal follow: use 1-2 fast legal options
    if len(in_s) <= need:
        rem = need - len(in_s)
        a_cnt: Dict[str, int] = {}
        for c in out_s:
            a_cnt[c[4]] = a_cnt.get(c[4], 0) + 1
        low_out = sorted(
            out_s,
            key=lambda x: (
                1 if x[1] == 0 else 0,
                1 if x[3] > 0 else 0,
                1 if (x[4][0] == "A" and x[4] not in (SMALL_JOKER, BIG_JOKER)) else 0,
                1 if a_cnt[x[4]] >= 2 else 0,
                x[2],
            ),
        )
        pt_out = sorted(
            out_s,
            key=lambda x: (1 if x[1] == 0 else 0, -x[3], 1 if a_cnt[x[4]] >= 2 else 0, x[2]),
        )
        c1 = in_s + low_out[:rem]
        c2 = in_s + pt_out[:rem]
        res = [c1]
        if {x[4] for x in c2} != {x[4] for x in c1}:
            res.append(c2)
        if not in_s:
            lead_has_pair = len({c[4] for c in lead}) < len(lead)
            trumps = sorted([c for c in out_s if c[1] == 0], key=lambda x: x[2])
            if len(trumps) >= need:
                if not lead_has_pair:
                    res.append(trumps[:need])
                else:
                    # Only offer trump PAIR kill inside tree when lead contains a pair!
                    t_by_a: Dict[str, List[FCard]] = {}
                    for c in trumps:
                        t_by_a.setdefault(c[4], []).append(c)
                    t_pairs = sorted([g[:2] for g in t_by_a.values() if len(g) >= 2], key=lambda p: p[0][2])
                    if need == 2 and t_pairs:
                        res.append(t_pairs[0])
        return res[:max_k]

    low = _fast_follow_in_suit(in_s, lead, True)
    high = _fast_follow_in_suit(in_s, lead, False)
    res = [low]
    if sorted(x[4] for x in high) != sorted(x[4] for x in low):
        res.append(high)
    return res[:max_k]


def _rollout_pick_v2(
    hand: List[FCard],
    lead: List[FCard],
    trick: List[Tuple[int, List[FCard]]],
    seat: int,
    dealer_team: int,
    ts: Optional[str],
    tr: str,
    voids: List[Set[int]],
) -> List[FCard]:
    """Fast, team-aware, point-feeding, ruffing tactical rollout policy."""
    my_team = team_of(seat)
    partner = (seat + 2) % 4
    opp1, opp2 = (seat + 1) % 4, (seat + 3) % 4

    if not lead:
        # Cash winning non-trump A / lead short suit to partner's void / pull trump if dealer / safe low
        non_tr = [c for c in hand if c[1] != 0]
        if non_tr:
            # Lead side Ace if opponents aren't known void in that suit
            aces = [c for c in non_tr if c[4][0] == "A" and c[1] not in voids[opp1] and c[1] not in voids[opp2]]
            if aces:
                return [aces[0]]
            # Lead low 0-pt card into partner's void ONLY if opponents are NOT also known void with trump
            if 0 not in voids[partner]:
                pv = [c for c in non_tr if c[3] == 0 and c[1] in voids[partner] and c[1] not in voids[opp1] and c[1] not in voids[opp2]]
                if pv:
                    return [pv[0]]
            # Dealer team pulls trump with BJ or strong non-joker trump (never blindly toss SJ into unseen BJ!)
            trumps = [c for c in hand if c[1] == 0]
            if my_team == dealer_team and len(trumps) >= 4:
                bjs = [c for c in trumps if c[4] == BIG_JOKER]
                if bjs:
                    return [bjs[0]]
                non_j_t = [c for c in trumps if c[4] not in (BIG_JOKER, SMALL_JOKER)]
                if non_j_t and (any(c[1] in voids[opp1] or c[1] in voids[opp2] for c in non_tr)):
                    return [max(non_j_t, key=lambda x: x[2])]
            safe = [c for c in non_tr if c[3] == 0 and c[1] not in voids[opp1] and c[1] not in voids[opp2]]
            if safe:
                return [min(safe, key=lambda x: x[2])]
            # If every remaining side suit is ruffable by an opponent with trump, pull trump instead!
            if trumps and (0 not in voids[opp1] or 0 not in voids[opp2]):
                non_j_t = [c for c in trumps if c[4] not in (BIG_JOKER, SMALL_JOKER)]
                if non_j_t:
                    return [min(non_j_t, key=lambda x: (1 if x[3] else 0, x[2]))]
            return [min(non_tr, key=lambda x: (1 if x[3] else 0, x[2]))]
        return [max(hand, key=lambda x: x[2])]

    need = len(lead)
    ls = lead[0][1]
    in_s = [c for c in hand if c[1] == ls]
    out_s = [c for c in hand if c[1] != ls]

    if need == 1:
        # Compute current winning (seat, es, ord) ONCE — avoids O(|hand|) trick-resolution allocations!
        cur_win = trick[0][0]
        w_es = trick[0][1][0][1]
        w_ord = trick[0][1][0][2]
        trick_pts = trick[0][1][0][3]
        for s_t, cs_t in trick[1:]:
            c_t = cs_t[0]
            trick_pts += c_t[3]
            if w_es != 0 and c_t[1] == 0:
                cur_win, w_es, w_ord = s_t, 0, c_t[2]
            elif c_t[1] == w_es and c_t[2] > w_ord:
                cur_win, w_ord = s_t, c_t[2]
        partner_winning = (cur_win & 1) == my_team
        is_last = len(trick) == 3

        if in_s:
            if partner_winning and is_last:
                pts = [c for c in in_s if c[3] > 0]
                if pts:
                    return [max(pts, key=lambda x: (x[3], x[2]))]
                return [min(in_s, key=lambda x: x[2])]
            if not partner_winning and ls == w_es:
                low_w: Optional[FCard] = None
                for c in in_s:
                    if c[2] > w_ord and (low_w is None or c[2] < low_w[2]):
                        low_w = c
                if low_w is not None and (trick_pts > 0 or is_last or low_w[2] >= 10 or len(hand) <= 4):
                    return [low_w]
            return [min(in_s, key=lambda x: (1 if x[3] else 0, x[2]))]

        # Void in led suit!
        if partner_winning and is_last:
            nt_pts = [c for c in out_s if c[1] != 0 and c[3] > 0]
            if nt_pts:
                return [max(nt_pts, key=lambda x: (x[3], x[2]))]
            nt_low = [c for c in out_s if c[1] != 0]
            if nt_low:
                return [min(nt_low, key=lambda x: x[2])]
            return [min(out_s, key=lambda x: (1 if x[3] else 0, x[2]))]

        if not partner_winning and (trick_pts > 0 or is_last):
            # Ruff (毙牌) or over-ruff with smallest winning trump!
            low_t: Optional[FCard] = None
            for c in out_s:
                if c[1] == 0 and (w_es != 0 or c[2] > w_ord):
                    if low_t is None or c[2] < low_t[2]:
                        low_t = c
            if low_t is not None:
                return [low_t]

        return [min(out_s, key=lambda x: (1 if x[3] else 0, 1 if x[1] == 0 else 0, x[2]))]

    # Multi-card follow (respect exact pair requirement when following in suit!)
    if len(in_s) <= need:
        rem = need - len(in_s)
        cur_win = _fast_resolve_trick(trick, ts, tr)
        partner_winning = team_of(cur_win) == my_team
        lead_has_pair = len({c[4] for c in lead}) < len(lead)
        if not in_s and not partner_winning:
            # Attempt structurally matching trump kill ONLY (never throw loose single trumps onto a pair!)
            trumps = sorted([c for c in out_s if c[1] == 0], key=lambda x: x[2])
            if len(trumps) >= need:
                if not lead_has_pair:
                    cand = trumps[:need]
                    if team_of(_fast_resolve_trick(trick + [(seat, cand)], ts, tr)) == my_team:
                        return cand
                elif need == 2 and lead[0][4] == lead[1][4]:
                    t_by_a: Dict[str, List[FCard]] = {}
                    for c in trumps:
                        t_by_a.setdefault(c[4], []).append(c)
                    t_pairs = sorted([g[:2] for g in t_by_a.values() if len(g) >= 2], key=lambda p: p[0][2])
                    for tp in t_pairs:
                        if team_of(_fast_resolve_trick(trick + [(seat, tp)], ts, tr)) == my_team:
                            return tp
        a_cnt: Dict[str, int] = {}
        for c in out_s:
            a_cnt[c[4]] = a_cnt.get(c[4], 0) + 1
        if partner_winning and len(trick) == 3:
            out_sorted = sorted(out_s, key=lambda x: (1 if x[1] == 0 else 0, -x[3], 1 if a_cnt[x[4]] >= 2 else 0, x[2]))
        else:
            out_sorted = sorted(
                out_s,
                key=lambda x: (
                    1 if x[1] == 0 else 0,
                    1 if x[3] > 0 else 0,
                    1 if (x[4][0] == "A" and x[4] not in (SMALL_JOKER, BIG_JOKER)) else 0,
                    1 if a_cnt[x[4]] >= 2 else 0,
                    x[2],
                ),
            )
        return in_s + out_sorted[:rem]

    return _fast_follow_in_suit(in_s, lead, True)


# =====================================================================
# Single-Observer ISMCTS (Cowling 2012) — 3s Budget
# =====================================================================

class _ISNode:
    __slots__ = ("parent", "action_key", "children", "visits", "avail", "total_reward")

    def __init__(self, parent: Optional["_ISNode"] = None, action_key: Optional[Tuple[str, ...]] = None) -> None:
        self.parent = parent
        self.action_key = action_key
        self.children: Dict[Tuple[str, ...], _ISNode] = {}
        self.visits: int = 0
        self.avail: int = 0
        self.total_reward: float = 0.0


def ai_sj_play(
    room: ShengjiRoom,
    seat: int,
    time_budget_s: float = 2.2,
    max_iters: Optional[int] = None,
) -> List[int]:
    """SO-ISMCTS Shengji play decision with Bayesian determinizations and 3s latency budget."""
    hand = room.seats[seat].hand
    if not hand:
        return []
    ts, tr = room.trump_suit, room.trump_rank
    is_lead = not room.lead_cards
    root_cands = _sj_lead_candidates(room, seat) if is_lead else _sj_follow_candidates_v2(room, seat)
    if len(root_cands) == 1:
        return [c.card_id for c in root_cands[0]]

    # Precompute compact representations & belief context ONCE per move
    meta = _card_meta_table(ts, tr)
    ctx = _build_belief_context(room, seat, meta)
    dealer_team = team_of(room.dealer) if room.dealer is not None else 0
    my_team = team_of(seat)
    i_am_defender = my_team != dealer_team
    base_def_score = room.defender_score
    threshold = room.config.score_threshold
    step = room.config.score_step
    base_trick = [(s, [_to_fcard(c, meta) for c in cs]) for s, cs in room.current_trick]
    base_lead = [_to_fcard(c, meta) for c in room.lead_cards]
    base_voids = ctx["hard_voids"]

    root_keys = [tuple(sorted(c.alias for c in cs)) for cs in root_cands]
    key_to_scards: Dict[Tuple[str, ...], List[SCard]] = dict(zip(root_keys, root_cands))
    key_to_sig_bonus: Dict[Tuple[str, ...], float] = {
        k: _sj_signal_bonus(room, seat, key_to_scards[k]) / 100.0 for k in root_keys
    }

    rng = random.Random((room.frame_id * 1013) ^ (room.turn_seq * 131) ^ (seat * 37) ^ (len(hand) * 7))
    root = _ISNode()
    # Pre-seed root children for clean selection across all root_keys
    c_uct = 0.72
    max_tree_depth = 64 if len(hand) <= 12 else 8
    min_iters = max(24, len(root_keys) * 2)
    deadline = time.perf_counter() + max(0.05, float(time_budget_s))
    iters = 0

    while True:
        if iters >= min_iters and time.perf_counter() >= deadline:
            break
        if max_iters is not None and iters >= max_iters:
            break
        iters += 1

        hands, kitty_fc = _sample_world_bayesian(ctx, rng)
        trick = [(s, list(cs)) for s, cs in base_trick]
        lead = list(base_lead)
        voids = [set(v) for v in base_voids]
        def_score = base_def_score
        throw_adj = 0.0
        cur = seat
        node = root
        depth = 0
        last_winner = room.leader
        last_lead_cards: Sequence[FCard] = ()

        # 1. Selection & Expansion inside SO-ISMCTS tree
        while depth < max_tree_depth and hands[cur]:
            if depth == 0:
                avail_keys = root_keys
                legal_map = {k: _pick_cards_by_key(hands[cur], k) for k in avail_keys}
                legal_items = [(k, cs) for k, cs in legal_map.items() if cs is not None]
            else:
                fc_cands = _fast_tree_cands(hands[cur], lead, ts, tr, max_k=6)
                legal_items = [(tuple(sorted(c[4] for c in cs)), cs) for cs in fc_cands]

            if not legal_items:
                break

            # Cowling availability count increment for all existing legal children
            unexpanded: List[Tuple[Tuple[str, ...], List[FCard]]] = []
            for k, cs in legal_items:
                ch = node.children.get(k)
                if ch is not None:
                    ch.avail += 1
                else:
                    unexpanded.append((k, cs))

            if unexpanded:
                # Expand one unexpanded legal child
                pick_k, pick_cs = unexpanded[rng.randrange(len(unexpanded))]
                child = _ISNode(parent=node, action_key=pick_k)
                child.avail = 1
                node.children[pick_k] = child
                node = child
                chosen_cs = pick_cs
                did_expand = True
            else:
                # UCB1 with per-child Availability Count & adversarial 2v2 sign
                sign = 1.0 if team_of(cur) == my_team else -1.0
                best_score = -1e18
                best_item = legal_items[0]
                best_child = node.children[best_item[0]]
                for k, cs in legal_items:
                    ch = node.children[k]
                    if ch.visits == 0:
                        ucb = 1e9
                    else:
                        mean = ch.total_reward / ch.visits
                        ucb = sign * mean + c_uct * math.sqrt(math.log(max(1, ch.avail)) / ch.visits)
                        if depth == 0:
                            ucb += key_to_sig_bonus.get(k, 0.0) * 0.25
                    if ucb > best_score:
                        best_score = ucb
                        best_item = (k, cs)
                        best_child = ch
                node = best_child
                chosen_cs = best_item[1]
                did_expand = False

            # Apply action (including exact throw check against this world!)
            if not lead:
                if len(chosen_cs) >= 2:
                    sc_chosen = [SCard(c[0], c[4]) for c in chosen_cs]
                    es_str = _INT_TO_ES[chosen_cs[0][1]]
                    comps = decompose_same_suit(sc_chosen, ts, tr)
                    if len(comps) >= 2:
                        sc_hands = [[SCard(c[0], c[4]) for c in hands[s]] for s in range(4)]
                        beaten, _ = check_throw_beaten_details(cur, comps, es_str, sc_hands, ts, tr)
                        if beaten is not None:
                            b_ids = {c.card_id for c in beaten.cards}
                            forced = [c for c in chosen_cs if c[0] in b_ids]
                            chosen_cs = forced if forced else chosen_cs[:1]
                lead = list(chosen_cs)
            else:
                ls_i = lead[0][1]
                if any(c[1] != ls_i for c in chosen_cs):
                    voids[cur].add(ls_i)

            hands[cur] = _remove_cards(hands[cur], chosen_cs)
            trick.append((cur, chosen_cs))
            depth += 1

            if len(trick) == 4:
                winner = _fast_resolve_trick(trick, ts, tr)
                last_winner = winner
                last_lead_cards = trick[0][1]
                if team_of(winner) != dealer_team:
                    def_score += sum(c[3] for _, cs in trick for c in cs)
                trick = []
                lead = []
                cur = winner
            else:
                cur = (cur + 1) % 4

            if did_expand:
                break

        # 2. Full-episode tactical rollout to trick 25 + exact koudi!
        while any(hands[s] for s in range(4)):
            if not hands[cur]:
                break
            p = _rollout_pick_v2(hands[cur], lead, trick, cur, dealer_team, ts, tr, voids)
            if not lead:
                lead = list(p)
            else:
                ls_i = lead[0][1]
                if any(c[1] != ls_i for c in p):
                    voids[cur].add(ls_i)
            hands[cur] = _remove_cards(hands[cur], p)
            trick.append((cur, p))
            if len(trick) == 4:
                winner = _fast_resolve_trick(trick, ts, tr)
                last_winner = winner
                last_lead_cards = trick[0][1]
                if team_of(winner) != dealer_team:
                    def_score += sum(c[3] for _, cs in trick for c in cs)
                trick = []
                lead = []
                cur = winner
            else:
                cur = (cur + 1) % 4

        # Apply exact koudi bonus!
        if team_of(last_winner) != dealer_team and last_lead_cards and kitty_fc:
            k_pts = sum(c[3] for c in kitty_fc)
            if k_pts > 0:
                sc_lead = [SCard(c[0], c[4]) for c in last_lead_cards]
                def_score += k_pts * kitty_multiplier(sc_lead, ts, tr)

        reward = _sj_eval_terminal(float(def_score), threshold, step, i_am_defender)

        # 3. Backpropagation
        bp: Optional[_ISNode] = node
        while bp is not None:
            bp.visits += 1
            bp.total_reward += reward
            bp = bp.parent

    # Select best root action using robust mean reward + agreed partner signal bonus
    best_k = root_keys[0]
    best_val = -1e18
    for k in root_keys:
        ch = root.children.get(k)
        if ch is None or ch.visits == 0:
            continue
        val = (ch.total_reward / ch.visits) + key_to_sig_bonus.get(k, 0.0)
        if val > best_val:
            best_val = val
            best_k = k
    return [c.card_id for c in key_to_scards[best_k]]
