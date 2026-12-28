"""Vector representation of both games for one seat (raw values, before normalization).

Per decision:
  X  54 x 32  card faces        S  4 x 16  seats        G  24  table
  H  T x 62   event history     A  K x 64  candidate actions
  M  K        legal mask        Y  54 x 4  true hidden counts (TRAINING TARGET ONLY)

Conventions:
  - Card rows: C, D, S, H (each 2..A), then SJ, BJ. Two identical cards count as 2 in one row.
  - Seats are relative: 0 = self, 1 = next, 2 = opposite, 3 = previous.
  - Cards cross module boundaries as aliases ("AS", "BJ"), never as integers or card ids.
  - Suit codes: 0 = trump, 1..4 = C, D, S, H, 5 = no trump.
  - MISSING (-1) means unknown / undecided / not applicable, as distinct from a real zero.

Everything except `encode_targets` is computed from `player_view`, which holds no hidden card,
so an input cannot leak one. `encode_actions` never says whether a throw would succeed.
Assumes complete decks (not `GameConfig.test_mode`). Needs numpy; the game server itself does not
import this module.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from game_engine import (
    ERR_NORMAL,
    RANK_ALIASES,
    SUITS,
    TRADE_SIZE,
    Card,
    DoubleHeartsRoom,
    GameConfig,
    GamePhase,
    SeatInfo,
    can_mono_suit_sweep,
    compute_asset_score,
    validate_play,
)
from shengji_ai import clone_sj_view_for_ai
from shengji_engine import (
    BIG_JOKER,
    SMALL_JOKER,
    SCard,
    ShengjiRoom,
    SPhase,
    call_strength,
    decompose_same_suit,
    effective_suit,
    is_single_suit,
    rank_order_in_suit,
    team_of,
    validate_shengji_follow,
)

Room = Union[DoubleHeartsRoom, ShengjiRoom]

MISSING = -1
CARDS: Tuple[str, ...] = tuple(f"{r}{s}" for s in SUITS for r in RANK_ALIASES) + (SMALL_JOKER, BIG_JOKER)
CARD_ROW: Dict[str, int] = {a: i for i, a in enumerate(CARDS)}
SUIT_CODE: Dict[Optional[str], int] = {None: MISSING, "TRUMP": 0, "C": 1, "D": 2, "S": 3, "H": 4, "NT": 5}

N_CARDS, X_DIM, S_DIM, G_DIM, H_DIM, A_DIM = len(CARDS), 32, 16, 24, 62, 64

# X columns. The five *_BY_SEAT groups are 4 wide, indexed by relative seat.
X_TOTAL, X_HAND, X_OUTSIDE, X_BURIED, X_TRADED_OUT, X_TRADED_IN = range(6)
X_PLAYED, X_TABLE, X_CAPTURED, X_REVEALED, X_MIN_HELD = 6, 10, 14, 18, 22
X_DEALER_MIN, X_REVEAL_COUNT, X_POINTS, X_SUIT, X_ORDER, X_SPECIAL = range(26, 32)

# S columns
S_HAND, S_TEAMMATE, S_DEALER, S_REVEAL_STATUS, S_TRADE_STATUS, S_LEVEL_OR_SCORE = range(6)
S_VOID, S_NO_PAIR = 6, 11  # 5 wide each, by suit code 0..4
WAITING, PASSED, REVEALED = 0, 1, 2  # S_REVEAL_STATUS

# G columns
(
    G_GAME, G_PHASE, G_DECKS, G_LEADER, G_TRICK_PLAYS, G_TRICK_IDX, G_TRUMP_SUIT, G_TRUMP_RANK,
    G_CALLER, G_CALL_STRENGTH, G_DEALER, G_SCORE, G_THRESHOLD, G_STEP, G_OUTSIDE, G_HIDDEN_KITTY,
    G_TRADE_GAP, G_BASE_SCORE, G_MULT_EXP, G_MULT_GET, G_WINNING, G_FIRST_ROUND, G_TURN, G_UNDEALT,
) = range(G_DIM)
DOUBLE_HEARTS, SHENGJI = 0, 1
PHASE_CODE: Dict[str, int] = {
    "LOBBY": 0, "READY_CHECK": 0, "DEALING": 1, "TRADING": 2, "EXHIBITING": 3, "CALLING": 4, "BURYING": 5,
    "OPENING_PAUSE": 6, "PLAYING": 7, "THROW_FAILED": 8, "ROUND_END": 9, "FRAME_END": 10, "MATCH_OVER": 10,
}

# H columns after the 54 counts
(
    H_TYPE, H_ACTOR, H_LEADER, H_WINNER, H_TRICK, H_ORDER_OR_STRENGTH, H_SUIT, H_CURRENT,
) = range(N_CARDS, H_DIM)
EVENT_CODE: Dict[str, int] = {
    "CALL": 1, "PASS": 2, "EXPOSE": 3, "TRADE_OUT": 4, "TRADE_IN": 5, "PLAY": 6, "FAILED_THROW": 7,
}

# A columns after the 54 counts
(
    A_TYPE, A_CARDS, A_PAIRS, A_TRACTOR, A_PARTS, A_TOP, A_POINTS, A_TRUMPS, A_BROKEN, A_EMPTIED,
) = range(N_CARDS, A_DIM)
ACTION_CODE: Dict[str, int] = {"TRADING": 1, "EXHIBITING": 2, "DEALING": 3, "CALLING": 3, "BURYING": 4, "PLAYING": 5}

_UNBURIED = (SPhase.DEALING, SPhase.CALLING, SPhase.BURYING)
_BEFORE_KITTY_PICKUP = (SPhase.DEALING, SPhase.CALLING)


# ---------------------------------------------------------------- player view

def player_view(room: Room, seat: int) -> Room:
    """Copy of the room holding only what `seat` may know; other hands become placeholders."""
    if isinstance(room, ShengjiRoom):
        return clone_sj_view_for_ai(room, seat)
    c = room.config
    view = DoubleHeartsRoom(GameConfig(
        num_decks=c.num_decks, base_score=c.base_score, mult_exp=c.mult_exp, mult_get=c.mult_get,
    ))
    for name in (
        "phase", "frame_num", "trade_gap", "first_round", "leader", "current_turn", "deal_cursor", "deal_total",
    ):
        setattr(view, name, getattr(room, name))
    view.exposed_counts = dict(room.exposed_counts)
    view.lead_cards = [x.clone() for x in room.lead_cards]
    view.current_trick = [(s, [x.clone() for x in cs]) for s, cs in room.current_trick]
    view.trick_history = [
        dict(t, plays=[{"seat": p["seat"], "cards": list(p["cards"])} for p in t["plays"]]) for t in room.trick_history
    ]
    view.seat_voids = [set(v) for v in room.seat_voids]
    view.public_log = [dict(e, aliases=list(e["aliases"])) for e in room.public_log]
    for name in ("trade_sent_record", "trade_received_record"):
        record = getattr(room, name).get(seat)
        setattr(view, name, {seat: (record[0], list(record[1]))} if record else {})
    for i, src in enumerate(room.seats):
        if src is None:
            continue
        info = SeatInfo(seat=i, player_id="", token="", name="", avatar=0)
        info.assets = [x.clone() for x in src.assets]
        info.has_shown, info.total_score = src.has_shown, src.total_score
        if i == seat:
            info.hand = [x.clone() for x in src.hand]
            info.trade_out = None if src.trade_out is None else [x.clone() for x in src.trade_out]
        else:
            info.hand = [Card(-1000 - i * 100 - k, "2", "C", 0) for k in range(len(src.hand))]
            info.trade_out = None if src.trade_out is None else []
        view.seats[i] = info
    return view


# ---------------------------------------------------------------- rule adapter

class _Rules:
    """Suit, order, points and pattern of a face under the current trump, for either game."""

    def __init__(self, view: Room) -> None:
        self.sj = isinstance(view, ShengjiRoom)
        self.view = view

    def suit(self, alias: str) -> str:
        if not self.sj:
            return alias[1]
        return effective_suit(SCard(0, alias), self.view.trump_suit, self.view.trump_rank)

    def order(self, alias: str) -> int:
        if not self.sj:
            return self._dh(alias).rank_value
        return rank_order_in_suit(SCard(0, alias), self.view.trump_suit, self.view.trump_rank)

    def points(self, alias: str) -> int:
        if self.sj:
            return SCard(0, alias).points
        return self._dh(alias).value(self.view.config.base_score)

    def special(self, alias: str) -> bool:
        """Level card in Shengji, scored card in DoubleHearts."""
        return alias[0] == self.view.trump_rank and alias[1] in SUITS if self.sj else self._dh(alias).is_scored

    def captured(self, alias: str) -> bool:
        return SCard(0, alias).points > 0 if self.sj else self._dh(alias).is_scored

    def exists(self, alias: str) -> bool:
        return self.sj or alias not in (SMALL_JOKER, BIG_JOKER)

    def parts(self, aliases: Sequence[str]) -> List[Tuple[int, int]]:
        """(pairs, top order) of each component; pairs = 0 for a single, >= 2 for a tractor."""
        if not self.sj:
            return [(n // 2, self.order(a)) for a, n in Counter(aliases).items()]
        by_suit: Dict[str, List[SCard]] = {}
        for i, a in enumerate(aliases):
            by_suit.setdefault(self.suit(a), []).append(SCard(i, a))
        return [
            (0 if part.kind == "single" else part.length, part.top_order)
            for cards in by_suit.values()
            for part in decompose_same_suit(cards, self.view.trump_suit, self.view.trump_rank)
        ]

    def _dh(self, alias: str) -> Card:
        card = Card(0, alias[0], alias[1], 0)
        card.exposed = min(2, self.view.exposed_counts.get(card.exposer_alias, 0))
        return card


# ---------------------------------------------------------------- public facts

def _tricks(view: Room, rules: _Rules) -> List[dict]:
    """Every trick so far as {leader, winner, suit, plays}; the unresolved one comes last."""
    tricks = [
        {
            "leader": t["leader"], "winner": t["winner"],
            "plays": [(p["seat"], list(p["cards"])) for p in t["plays"]],
        }
        for t in view.trick_history
    ]
    if view.current_trick:
        plays = [(s, [c.alias for c in cs]) for s, cs in view.current_trick]
        tricks.append({"leader": view.leader, "winner": None, "plays": plays})
    for t in tricks:
        t["suit"] = rules.suit(t["plays"][0][1][0])
    return tricks


def _pair_count(aliases: Sequence[str]) -> int:
    return sum(n // 2 for n in Counter(aliases).values())


def _known_holdings(view: Room, seat: int, tricks: List[dict]) -> Tuple[List[Counter], List[Counter], Counter]:
    """(fewest copies in each hand, copies each seat revealed, fewest in dealer's hand + kitty).

    Each piece of evidence is a lower bound on the same cards, so bounds combine by maximum and
    never add up: a QS passed to a seat and then exposed by it may be one card.
    """
    held: List[Counter] = [Counter() for _ in range(4)]
    revealed: List[Counter] = [Counter() for _ in range(4)]
    dealer_total: Counter = Counter()
    sj = isinstance(view, ShengjiRoom)

    def left(who: int, aliases: Sequence[str], since_trick: int = 0) -> Counter:
        gone = Counter(a for t in tricks[since_trick:] for s, cs in t["plays"] if s == who for a in cs)
        return Counter(aliases) - gone

    # `|` is the per-face maximum.
    if not sj and seat in view.trade_sent_record:
        dst, aliases = view.trade_sent_record[seat]
        held[dst] |= left(dst, aliases)
    for e in view.public_log:
        who, bound = e["seat"], left(e["seat"], e["aliases"], max(0, e["trick"]))
        revealed[who] |= Counter(e["aliases"])
        if sj and who == view.dealer:
            dealer_total |= bound
            if e["type"] == "CALL" and view.phase not in _UNBURIED:
                continue  # the dealer may have buried the cards shown while calling
        held[who] |= bound
    return held, revealed, dealer_total


def _fill_counts(column: np.ndarray, counts: Dict[str, int]) -> None:
    for alias, n in counts.items():
        column[CARD_ROW[alias]] = n


# ---------------------------------------------------------------- state

def encode_state(room: Room, seat: int) -> Dict[str, np.ndarray]:
    """Return {"X", "S", "G", "H"} as seen by `seat`."""
    view = player_view(room, seat)
    rules = _Rules(view)
    sj = rules.sj
    tricks = _tricks(view, rules)
    held, revealed, dealer_total = _known_holdings(view, seat, tricks)
    hand = Counter(c.alias for c in view.seats[seat].hand)
    buried = Counter(view.buried_record) if sj else Counter()
    dealer = view.dealer if sj else None

    def rel(s: Optional[int]) -> int:
        return MISSING if s is None else (s - seat) % 4

    # ---- X
    X = np.zeros((N_CARDS, X_DIM), dtype=np.float32)
    for row, alias in enumerate(CARDS):
        if rules.exists(alias):
            X[row, X_TOTAL] = view.config.num_decks
            X[row, X_POINTS] = rules.points(alias)
            X[row, X_SUIT] = SUIT_CODE[rules.suit(alias)]
            X[row, X_ORDER] = rules.order(alias)
            X[row, X_SPECIAL] = rules.special(alias)
        else:
            X[row, [X_SUIT, X_ORDER]] = MISSING
    _fill_counts(X[:, X_HAND], hand)
    _fill_counts(X[:, X_BURIED], buried)
    if not sj:
        for col, record in ((X_TRADED_OUT, view.trade_sent_record), (X_TRADED_IN, view.trade_received_record)):
            if seat in record:
                _fill_counts(X[:, col], Counter(record[seat][1]))
    for t in tricks:
        for s, cards in t["plays"]:
            for a in cards:
                X[CARD_ROW[a], X_PLAYED + rel(s)] += 1
                if t["winner"] is not None and rules.captured(a):
                    X[CARD_ROW[a], X_CAPTURED + rel(t["winner"])] += 1
    for s, cards in view.current_trick:
        _fill_counts(X[:, X_TABLE + rel(s)], Counter(c.alias for c in cards))
    X[:, X_OUTSIDE] = X[:, X_TOTAL] - X[:, X_HAND] - X[:, X_BURIED] - X[:, X_PLAYED:X_PLAYED + 4].sum(axis=1)

    if dealer is not None:
        _fill_counts(X[:, X_DEALER_MIN], hand + buried if dealer == seat else dealer_total)
    held[seat] = hand
    for s in range(4):
        _fill_counts(X[:, X_MIN_HELD + rel(s)], held[s])
        _fill_counts(X[:, X_REVEALED + rel(s)], revealed[s])
    if sj:
        X[:, X_REVEAL_COUNT] = X[:, X_REVEALED:X_REVEALED + 4].sum(axis=1)
    else:
        for alias in CARDS[:52]:
            X[CARD_ROW[alias], X_REVEAL_COUNT] = rules._dh(alias).exposed

    # ---- S
    S = np.zeros((4, S_DIM), dtype=np.float32)
    traded = not sj and view.trade_gap != 0 and view.phase not in (GamePhase.DEALING, GamePhase.TRADING)
    revealers = {e["seat"] for e in view.public_log if e["type"] in ("CALL", "EXPOSE")}
    for s, info in enumerate(view.seats):
        r = rel(s)
        S[r, S_HAND] = len(info.hand)
        if sj:
            S[r, S_TEAMMATE] = r == 2
            S[r, S_DEALER] = s == dealer
            S[r, S_REVEAL_STATUS] = (
                PASSED if info.passed_call and s != view.call_seat else REVEALED if s in revealers else WAITING
            )
            S[r, S_TRADE_STATUS] = MISSING
            S[r, S_LEVEL_OR_SCORE] = view.team_levels[team_of(s)]
        else:
            S[r, S_REVEAL_STATUS] = REVEALED if s in revealers else PASSED if info.has_shown else WAITING
            S[r, S_TRADE_STATUS] = MISSING if view.trade_gap == 0 else traded or info.trade_out is not None
            S[r, S_LEVEL_OR_SCORE] = info.total_score
            S[r, [S_VOID, S_NO_PAIR]] = 1  # DoubleHearts has no trump
    if view.config.num_decks == 1:
        S[:, S_NO_PAIR:S_NO_PAIR + 5] = 1
    for t in tricks:
        lead_pairs, code = _pair_count(t["plays"][0][1]), SUIT_CODE[t["suit"]]
        for s, cards in t["plays"][1:]:
            followed = [a for a in cards if rules.suit(a) == t["suit"]]
            if len(followed) < len(cards):
                S[rel(s), [S_VOID + code, S_NO_PAIR + code]] = 1
            elif _pair_count(followed) < lead_pairs:
                S[rel(s), S_NO_PAIR + code] = 1
    for code, suit in enumerate(("TRUMP",) + SUITS):  # own cards are known exactly
        own = [a for a in hand.elements() if rules.suit(a) == suit]
        S[0, S_VOID + code], S[0, S_NO_PAIR + code] = not own, _pair_count(own) == 0

    # ---- G
    G = np.full(G_DIM, MISSING, dtype=np.float32)
    undealt = view.deal_total - view.deal_cursor if view.phase.value == "DEALING" else 0
    G[G_GAME] = SHENGJI if sj else DOUBLE_HEARTS
    G[G_PHASE] = PHASE_CODE[view.phase.value]
    G[G_DECKS] = view.config.num_decks
    G[G_TRICK_PLAYS] = len(view.current_trick)
    G[G_OUTSIDE] = X[:, X_OUTSIDE].sum()
    G[G_UNDEALT] = undealt
    if PHASE_CODE[view.phase.value] >= PHASE_CODE["PLAYING"]:
        G[G_LEADER], G[G_TURN] = rel(view.leader), rel(view.current_turn)
        G[G_TRICK_IDX] = len(view.trick_history)
    if view.current_trick:
        G[G_WINNING] = rel(view.current_trick_winner())
    if sj:
        G[G_TRUMP_SUIT] = SUIT_CODE[view.trump_suit]
        G[G_TRUMP_RANK] = RANK_ALIASES.index(view.trump_rank) + 2
        G[G_CALLER], G[G_CALL_STRENGTH], G[G_DEALER] = rel(view.call_seat), view.call_strength, rel(dealer)
        G[G_SCORE] = view.defender_score
        G[G_THRESHOLD], G[G_STEP] = view.config.score_threshold, view.config.score_step
        hidden = view.phase in _BEFORE_KITTY_PICKUP or (view.phase != SPhase.BURYING and dealer != seat)
        G[G_HIDDEN_KITTY] = view.config.kitty_size if hidden else 0
    else:
        G[G_SCORE] = compute_asset_score(view.seats[seat].assets, view.config)
        G[G_TRADE_GAP], G[G_FIRST_ROUND] = view.trade_gap, view.first_round
        G[G_BASE_SCORE] = view.config.base_score
        G[G_MULT_EXP], G[G_MULT_GET] = view.config.mult_exp, view.config.mult_get

    return {"X": X, "S": S, "G": G, "H": _encode_history(view, seat, tricks)}


def _encode_history(view: Room, seat: int, tricks: List[dict]) -> np.ndarray:
    rows: List[np.ndarray] = []

    def add(
        kind: str, actor: int, aliases: Sequence[str], trick: int = MISSING, order: int = MISSING,
        suit: Optional[str] = None, leader: Optional[int] = None, winner: Optional[int] = None, current: bool = False,
    ) -> None:
        row = np.zeros(H_DIM, dtype=np.float32)
        _fill_counts(row, Counter(aliases))
        row[H_TYPE:] = (
            EVENT_CODE[kind], (actor - seat) % 4,
            MISSING if leader is None else (leader - seat) % 4,
            MISSING if winner is None else (winner - seat) % 4,
            trick, order, SUIT_CODE[suit], current,
        )
        rows.append(row)

    if isinstance(view, DoubleHeartsRoom):
        # The private trade: what I gave to `dst`, and what I got from `src`.
        if seat in view.trade_sent_record:
            add("TRADE_OUT", seat, view.trade_sent_record[seat][1])
        if seat in view.trade_received_record:
            src, aliases = view.trade_received_record[seat]
            add("TRADE_IN", src, aliases)
    log = list(view.public_log)

    def add_logged(trick: int) -> None:
        while log and log[0]["trick"] <= trick:
            e = log.pop(0)
            call = e["type"] == "CALL"
            add(
                e["type"], e["seat"], e["aliases"], e["trick"], e["strength"] if call else MISSING,
                e["suit"] if call else None, leader=e["seat"] if e["type"] == "FAILED_THROW" else None,
            )

    for i, t in enumerate(tricks):
        add_logged(i)
        for order, (s, cards) in enumerate(t["plays"]):
            add("PLAY", s, cards, i, order, t["suit"], t["leader"], t["winner"], t["winner"] is None)
    add_logged(len(tricks))
    return np.stack(rows) if rows else np.zeros((0, H_DIM), dtype=np.float32)


# ---------------------------------------------------------------- actions

def encode_actions(room: Room, seat: int, candidates: Sequence[Sequence[str]]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (A, M) for candidate card-alias lists; an empty list is "pass".

    M applies the public rules to the seat's own hand. An attempted throw is legal whatever the
    others hold, and is encoded as the whole attempt; the forced part is later a PLAY event.
    """
    view = player_view(room, seat)
    rules = _Rules(view)
    hand = Counter(c.alias for c in view.seats[seat].hand)
    hand_suits = Counter(rules.suit(a) for a in hand.elements())
    A = np.zeros((len(candidates), A_DIM), dtype=np.float32)
    M = np.zeros(len(candidates), dtype=bool)
    for k, aliases in enumerate(candidates):
        counts = Counter(aliases)
        parts = rules.parts(aliases)
        suits = Counter(rules.suit(a) for a in aliases)
        _fill_counts(A[k], counts)
        A[k, A_TYPE:] = (
            ACTION_CODE.get(view.phase.value, 0) if aliases else 0,
            len(aliases),
            _pair_count(aliases),
            max((n for n, _ in parts if n >= 2), default=0),
            len(parts),
            max((rules.order(a) for a in aliases), default=MISSING),
            sum(rules.points(a) for a in aliases),
            suits["TRUMP"],
            sum(hand[a] // 2 - (hand[a] - n) // 2 - n // 2 for a, n in counts.items()),
            sum(n >= hand_suits[s] for s, n in suits.items()),
        )
        M[k] = _is_legal(view, seat, aliases)
    return A, M


def _is_legal(view: Room, seat: int, aliases: Sequence[str]) -> bool:
    info = view.seats[seat]
    pool, cards = list(info.hand), []
    for a in aliases:
        card = next((c for c in pool if c.alias == a), None)
        if card is None:
            return False
        pool.remove(card)
        cards.append(card)
    phase = view.phase.value
    if phase == "PLAYING":
        if seat != view.current_turn or not cards:
            return False
        if isinstance(view, DoubleHeartsRoom):
            sweep = not view.lead_cards and can_mono_suit_sweep(info.hand, view.seat_voids, seat, view.first_round)
            code = validate_play(info.hand, cards, view.lead_cards, view.first_round, allow_mono_sweep=sweep)
            return code == ERR_NORMAL
        if not view.current_trick:
            return is_single_suit(cards, view.trump_suit, view.trump_rank)
        return validate_shengji_follow(info.hand, cards, view.lead_cards, view.trump_suit, view.trump_rank) is None
    if phase == "TRADING":
        return info.trade_out is None and len(cards) == TRADE_SIZE
    if phase == "EXHIBITING":
        return not info.has_shown and all(c.is_exposable for c in cards)
    if phase == "BURYING":
        return seat == view.dealer and len(cards) == view.config.kitty_size
    if phase in ("DEALING", "CALLING") and isinstance(view, ShengjiRoom):
        if not cards:
            return phase == "CALLING"
        call = call_strength(list(aliases), view.trump_rank, view.config.num_decks)
        if call is None or call[0] <= view.call_strength:
            return False
        return view.call_seat != seat or call[1] == view.trump_suit
    return False


# ---------------------------------------------------------------- training target

def encode_targets(room: Room, seat: int) -> np.ndarray:
    """TRAINING ONLY: true counts held by relative seats 1, 2, 3, then in the hidden kitty.

    Reads hidden cards from the real room. While dealing, the last column also holds undealt cards.
    """
    Y = np.zeros((N_CARDS, 4), dtype=np.float32)
    for r in (1, 2, 3):
        _fill_counts(Y[:, r - 1], Counter(c.alias for c in room.seats[(seat + r) % 4].hand))
    hidden = [c.alias for c in room.deal_queue]
    if isinstance(room, ShengjiRoom):
        picked_up = room.phase == SPhase.BURYING  # the kitty cards are part of the dealer's hand
        if not picked_up and (room.phase in _BEFORE_KITTY_PICKUP or room.dealer != seat):
            hidden += [c.alias for c in room.kitty]
    _fill_counts(Y[:, 3], Counter(hidden))
    return Y


# ---------------------------------------------------------------- batching

def collate(samples: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Stack samples; H, A and M are zero-padded, with `H_mask` marking real history rows."""
    out: Dict[str, np.ndarray] = {}
    for key in samples[0]:
        arrays = [s[key] for s in samples]
        if key in ("H", "A", "M"):
            longest = max(len(a) for a in arrays)
            stacked = np.zeros((len(arrays), longest) + arrays[0].shape[1:], dtype=arrays[0].dtype)
            for row, a in zip(stacked, arrays):
                row[:len(a)] = a
            out[key] = stacked
            if key == "H":
                out["H_mask"] = np.arange(longest)[None, :] < np.array([len(a) for a in arrays])[:, None]
        else:
            out[key] = np.stack(arrays)
    return out
