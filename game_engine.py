"""Authoritative DoubleHearts (Gong Zhu) game engine.

Single-source-of-truth rules, scoring, validation, and state machine matching
the original Java Server.jar and Client.jar bytecode while eliminating all
thread/latch synchronization bugs.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

# Suit ordering matches Java Card$Suit value: C=0, D=1, S=2, H=3
SUIT_ORDER: Dict[str, int] = {"C": 0, "D": 1, "S": 2, "H": 3}
SUITS: Tuple[str, ...] = ("C", "D", "S", "H")
RANK_ALIASES: Tuple[str, ...] = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
RANK_VALUES: Dict[str, int] = {r: i + 2 for i, r in enumerate(RANK_ALIASES)}

OPENER = "2C"
TRANS = "TC"
SHEEP = "JD"
PIG = "QS"
ACEH = "AH"
EXPOSABLES: Tuple[str, ...] = (TRANS, SHEEP, PIG, ACEH)

TRADE_SIZE = 3
TRADE_ORDER: Tuple[int, ...] = (1, 2, 3, 0)

DEAL_CARD_DELAY = 0.07  # seconds; twice as fast as the Java version's 0.14
# Exact Java Table.java delay constants (seconds)
LAST_CARD_AUTO_DELAY = 0.5
LAST_ROUND_DELAY = 0.8
FRAME_END_DELAY = 1.0
END_SHOWING_DELAY = 2.0

# Error codes matching Java ui/MyText.java
ERR_NORMAL = 0
ERR_CARD_NUM_EXCESS = 1
ERR_CARD_NUM_MISMATCH = 2
ERR_ILLEGAL_FIRST_LEAD = 3
ERR_ILLEGAL_DOUBLE_LEAD = 4
ERR_BANNED_FIRST_ROUND_FOLLOW = 5
ERR_ILLEGAL_DISCARD = 6
ERR_ILLEGAL_PAIR_FOLLOW = 7
ERR_TRADE_NUM_MISMATCH = 8
ERR_ILLEGAL_SHOWING = 9


def java_round(value: float) -> int:
    """Match Java Math.round(double) semantics: floor(x + 0.5)."""
    return int(math.floor(value + 0.5))


@dataclass
class GameConfig:
    num_decks: int = 2
    base_score: int = 10
    mult_exp: float = 0.4
    mult_get: float = 0.4
    cards_per_player: int = 0  # 0 => full deck (13 * num_decks)
    test_mode: bool = False
    turn_timeout: int = 121  # 1..120 enables countdown timer; >120 or <=0 means infinite
    # Delay overrides (set to 0.0 in unit tests if desired)
    deal_card_delay: float = DEAL_CARD_DELAY
    last_card_auto_delay: float = LAST_CARD_AUTO_DELAY
    auto_play_delay: float = 0.45
    last_round_delay: float = LAST_ROUND_DELAY
    frame_end_delay: float = FRAME_END_DELAY
    end_showing_delay: float = END_SHOWING_DELAY

    @property
    def effective_turn_timeout(self) -> Optional[int]:
        return self.turn_timeout if 1 <= self.turn_timeout <= 120 else None

    def to_dict(self) -> dict:
        return {
            "numDecks": self.num_decks,
            "baseScore": self.base_score,
            "multExp": round(self.mult_exp, 4),
            "multGet": round(self.mult_get, 4),
            "turnTimeout": self.effective_turn_timeout or 0,
        }


@dataclass
class Card:
    card_id: int
    rank: str
    suit: str
    exposed: int = 0

    @property
    def alias(self) -> str:
        return f"{self.rank}{self.suit}"

    @property
    def rank_value(self) -> int:
        return RANK_VALUES[self.rank]

    @property
    def suit_value(self) -> int:
        return SUIT_ORDER[self.suit]

    @property
    def weight(self) -> int:
        return self.suit_value * 13 + (self.rank_value - 2)

    @property
    def full_alias(self) -> str:
        suffix = "" if self.exposed == 0 else ("x" if self.exposed == 1 else "z")
        return f"{self.alias}{suffix}"

    @property
    def is_transformer(self) -> bool:
        return self.rank == "T" and self.suit == "C"

    @property
    def is_pig(self) -> bool:
        return self.rank == "Q" and self.suit == "S"

    @property
    def is_sheep(self) -> bool:
        return self.rank == "J" and self.suit == "D"

    @property
    def is_heart(self) -> bool:
        return self.suit == "H"

    @property
    def is_negative_heart(self) -> bool:
        return self.suit == "H" and self.rank_value > 4

    @property
    def is_scored(self) -> bool:
        return self.is_transformer or self.is_sheep or self.is_pig or self.is_heart

    @property
    def scoring_in_round_1(self) -> bool:
        return self.is_sheep or self.is_pig or self.is_negative_heart

    @property
    def is_exposable(self) -> bool:
        return self.alias in EXPOSABLES

    @property
    def exposer_alias(self) -> str:
        if not self.is_scored:
            return "--"
        if self.is_heart:
            return ACEH
        return self.alias

    def value(self, base_score: int = 10) -> int:
        if self.is_transformer:
            return (5 * base_score) << self.exposed
        if self.is_sheep:
            return (10 * base_score) << self.exposed
        if self.is_pig:
            return (-10 * base_score) << self.exposed
        if self.is_negative_heart:
            val = -base_score
            if self.rank_value >= 11:  # J, Q, K, A
                val += (-base_score) * (self.rank_value - 10)
            return val << self.exposed
        return 0

    def multiplier(self, mult_exp: float = 0.4) -> float:
        if not self.is_transformer:
            raise ValueError(f"Calling multiplier on non-transformer {self.full_alias}")
        return 1.0 + self.exposed * mult_exp

    def upgrade(self, amount: int = 1) -> None:
        self.exposed = min(2, self.exposed + amount)

    def clone(self) -> "Card":
        return Card(self.card_id, self.rank, self.suit, self.exposed)

    def to_dict(self) -> dict:
        return {
            "id": self.card_id,
            "alias": self.alias,
            "fullAlias": self.full_alias,
            "exposed": self.exposed,
        }


def build_shoe(config: GameConfig, rng: Optional[random.Random] = None) -> List[Card]:
    """Create and shuffle a shoe of cards matching Java Shoe.java."""
    r = rng if rng is not None else random.Random()
    cards: List[Card] = []
    cid = 0
    for suit in SUITS:
        for rank in RANK_ALIASES:
            for _ in range(config.num_decks):
                cards.append(Card(cid, rank, suit, 0))
                cid += 1

    if config.test_mode and 1 <= config.cards_per_player <= 26:
        r.shuffle(cards)
        target_total = 4 * config.cards_per_player
        must_include = {OPENER, TRANS, SHEEP, PIG, "KH", ACEH}
        chosen: List[Card] = []
        cid = 0
        for alias in sorted(must_include):
            for _ in range(config.num_decks):
                chosen.append(Card(cid, alias[0], alias[1], 0))
                cid += 1
        for c in cards:
            if len(chosen) >= target_total:
                break
            if c.alias not in must_include:
                chosen.append(Card(cid, c.rank, c.suit, 0))
                cid += 1
        r.shuffle(chosen)
        return chosen[:target_total]

    r.shuffle(cards)
    return cards


def sort_cards(cards: Sequence[Card]) -> List[Card]:
    return sorted(cards, key=lambda c: (c.weight, c.card_id))


def is_pair(cards: Sequence[Card]) -> bool:
    return (
        len(cards) == 2
        and cards[0].suit == cards[1].suit
        and cards[0].rank == cards[1].rank
    )


def max_rank_value(cards: Sequence[Card]) -> int:
    if len(cards) == 2 and cards[0].suit == cards[1].suit:
        return max(cards[0].rank_value, cards[1].rank_value)
    return -1


def get_mult(transformers: Sequence[Card], mult_exp: float = 0.4, mult_get: float = 0.4) -> float:
    if not transformers:
        return 1.0
    best_exp = max(t.multiplier(mult_exp) for t in transformers)
    return best_exp + len(transformers) * mult_get


def compute_asset_score(cards: Sequence[Card], config: GameConfig) -> int:
    """Exact mirror of Java Server Asset.getScore(int numDecks)."""
    if not cards:
        return 0
    hearts_sum = 0
    pig_sum = 0
    sheep_sum = 0
    trans_sum = 0
    num_hearts = 0
    num_trans = 0
    transformers: List[Card] = []
    for c in cards:
        if c.is_heart:
            num_hearts += 1
            hearts_sum += c.value(config.base_score)
        elif c.is_pig:
            pig_sum += c.value(config.base_score)
        elif c.is_sheep:
            sheep_sum += c.value(config.base_score)
        elif c.is_transformer:
            trans_sum += c.value(config.base_score)
            transformers.append(c)
            num_trans += 1

    total_scored = len(cards)
    if total_scored == num_trans:
        return trans_sum

    if num_hearts == 13 * config.num_decks:
        hearts_sum = -hearts_sum
        if total_scored == 16 * config.num_decks:
            pig_sum = -pig_sum

    base_total = hearts_sum + pig_sum + sheep_sum
    mult = get_mult(transformers, config.mult_exp, config.mult_get)
    return java_round(base_total * mult)


def round_result(trick_plays: Sequence[Sequence[Card]], leader_seat: int) -> int:
    """Exact mirror of Java Server Card.roundResult(ArrayList, int)."""
    lead_play = trick_plays[0]
    lead_card = lead_play[0]
    lead_suit = lead_card.suit
    best_rank = lead_card.rank_value
    lead_len = len(lead_play)
    num_players = len(trick_plays)
    winner_offset = 0

    if lead_len == 1:
        for i in range(1, num_players):
            c = trick_plays[i][0]
            if c.suit != lead_suit:
                continue
            if c.rank_value > best_rank:
                winner_offset = i
                best_rank = c.rank_value
    elif lead_len == 2:
        if not is_pair(lead_play):
            # Non-pair 2-card lead is only legal as a mono-suit sweep where all followers are void.
            if lead_play[0].suit == lead_play[1].suit and all(
                all(c.suit != lead_play[0].suit for c in play) for play in trick_plays[1:]
            ):
                return leader_seat % 4
            raise ValueError("Leading 2 cards must be a pair")
        best_is_pair = True
        non_diamond = lead_suit != "D"
        for i in range(1, num_players):
            play = trick_plays[i]
            if not all(c.suit == lead_suit for c in play):
                continue
            cur_max = max_rank_value(play)
            cur_is_pair = is_pair(play)
            if (cur_max > best_rank and (best_is_pair == cur_is_pair)) or (
                non_diamond and best_is_pair and not cur_is_pair
            ):
                best_rank = cur_max
                winner_offset = i
                best_is_pair = cur_is_pair
    elif lead_len > 2:
        # Mono-suit sweep lead: all followers are provably void in lead_suit, so leader always wins.
        return leader_seat % 4

    return (leader_seat + winner_offset) % 4


def can_mono_suit_sweep(
    hand: Sequence[Card],
    seat_voids: Sequence[set],
    seat: int,
    first_round: bool,
) -> bool:
    """Return True iff `seat` holds >=2 cards all of one suit and all 3 others are publicly void in it."""
    if first_round or len(hand) < 2:
        return False
    suit = hand[0].suit
    if any(c.suit != suit for c in hand[1:]):
        return False
    return all(suit in seat_voids[opp] for opp in range(4) if opp != seat)


def validate_play(
    hand: Sequence[Card],
    drawn: Sequence[Card],
    lead_cards: Sequence[Card],
    first_round: bool,
    allow_mono_sweep: bool = False,
) -> int:
    """Exact mirror of Java HandPanel.checkPlayRule(). Returns ERR_* code (0 = valid)."""
    n_drawn = len(drawn)
    is_sweep_lead = (
        not lead_cards
        and allow_mono_sweep
        and not first_round
        and n_drawn >= 2
        and n_drawn == len(hand)
        and all(c.suit == drawn[0].suit for c in drawn[1:])
    )
    is_sweep_follow = bool(lead_cards) and len(lead_cards) > 2

    if n_drawn == 0 or (n_drawn > 2 and not is_sweep_lead and not is_sweep_follow):
        return ERR_CARD_NUM_EXCESS

    if lead_cards and n_drawn != len(lead_cards):
        return ERR_CARD_NUM_MISMATCH

    drawn_ids = {c.card_id for c in drawn}
    remaining = [c for c in hand if c.card_id not in drawn_ids]

    if not lead_cards:
        # Leading
        if first_round and any(c.alias != OPENER for c in drawn):
            return ERR_ILLEGAL_FIRST_LEAD
        if is_sweep_lead:
            return ERR_NORMAL
        if not first_round and n_drawn == 2 and not is_pair(drawn):
            return ERR_ILLEGAL_DOUBLE_LEAD
        return ERR_NORMAL

    # Following
    lead_suit = lead_cards[0].suit

    # If leading suit exists in remaining hand, cannot discard
    if any(c.suit == lead_suit for c in remaining):
        if any(c.suit != lead_suit for c in drawn):
            return ERR_ILLEGAL_DISCARD

    # First round ban: cannot play JD, QS, or negative hearts unless no safe card exists
    if first_round and any(c.scoring_in_round_1 for c in drawn):
        # Can only play a scoring card if forced:
        # - if lead suit is clubs and we still hold clubs -> already caught above
        # - otherwise check if we have any unselected non-scoring card
        if any(not c.scoring_in_round_1 for c in remaining):
            return ERR_BANNED_FIRST_ROUND_FOLLOW

    # Pair follow rule: if following a pair and we have a pair of lead suit, must follow with a pair
    if len(lead_cards) == 2 and not is_pair(drawn):
        # Count lead suit cards in full hand
        lead_suit_counts: Dict[str, int] = {}
        for c in hand:
            if c.suit == lead_suit:
                lead_suit_counts[c.alias] = lead_suit_counts.get(c.alias, 0) + 1
        if any(cnt >= 2 for cnt in lead_suit_counts.values()):
            return ERR_ILLEGAL_PAIR_FOLLOW

    return ERR_NORMAL


def pick_leader(opener_counts: Sequence[int], rng: Optional[random.Random] = None) -> int:
    """Exact mirror of Java Table.pickLeader(int[])."""
    total = sum(opener_counts)
    if total <= 0:
        return 0
    r = rng if rng is not None else random.Random()
    pick = r.randrange(total)
    for idx, cnt in enumerate(opener_counts):
        pick -= cnt
        if pick < 0:
            return idx
    return len(opener_counts) - 1


class GamePhase(str, Enum):
    LOBBY = "LOBBY"              # Fewer than 4 seated players
    READY_CHECK = "READY_CHECK"  # 4 seated players waiting for all Ready
    DEALING = "DEALING"          # Slowly dealing cards (200ms/card globally)
    TRADING = "TRADING"          # Waiting for all 4 players to submit 3 trade cards
    EXHIBITING = "EXHIBITING"    # Waiting for all 4 players to submit expose/pass
    OPENING_PAUSE = "OPENING_PAUSE"  # 2.0s pause showing exposed cards before opening
    PLAYING = "PLAYING"          # Taking tricks
    ROUND_END = "ROUND_END"      # 0.8s pause showing all 4 played cards before awarding
    FRAME_END = "FRAME_END"      # 1.0s pause before scoreboard + next READY_CHECK


@dataclass
class SeatInfo:
    seat: int
    player_id: str
    token: str
    name: str
    avatar: int
    connected: bool = True
    ready: bool = False
    hand: List[Card] = field(default_factory=list)
    assets: List[Card] = field(default_factory=list)
    exposed_cards: List[str] = field(default_factory=list)  # aliases shown this frame
    trade_out: Optional[List[Card]] = None
    has_shown: bool = False
    total_score: int = 0
    last_frame_score: int = 0
    auto_play: bool = False
    auto_play_once: bool = False
    timeout_streak: int = 0


@dataclass
class TrickRecord:
    leader: int
    plays: Dict[int, List[Card]] = field(default_factory=dict)  # seat -> cards


class DoubleHeartsRoom:
    """Single-threaded authoritative game state machine for a 4-seat table.

    Every state transition increments `state_seq`. Pending delayed transitions
    carry a `frame_epoch` token so any reset/disconnect immediately invalidates
    stale callbacks.
    """

    def __init__(self, config: Optional[GameConfig] = None, rng: Optional[random.Random] = None) -> None:
        self.config = config or GameConfig()
        self.rng = rng or random.Random()
        self.seats: List[Optional[SeatInfo]] = [None, None, None, None]
        self.phase: GamePhase = GamePhase.LOBBY
        self.frame_id: int = 0
        self.frame_epoch: int = 0  # bumped on every reset/disconnect to cancel stale timers
        self.state_seq: int = 0
        self.turn_seq: int = 0

        # Frame state
        self.frame_num: int = 0
        self.trade_gap: int = TRADE_ORDER[0]
        self.opener_counts: List[int] = [0, 0, 0, 0]
        self.exposed_counts: Dict[str, int] = {a: 0 for a in EXPOSABLES}
        self.num_players_shown: int = 0
        self.first_round: bool = True
        self.round_num: int = 0
        self.leader: int = 0
        self.current_turn: int = 0
        self.current_trick: List[Tuple[int, List[Card]]] = []
        self.last_trick: Dict[int, List[dict]] = {}
        self.last_trick_winner: Optional[int] = None
        self.trick_history: List[dict] = []
        self.seat_voids: List[set] = [set(), set(), set(), set()]
        self.trade_sent_record: Dict[int, Tuple[int, List[str]]] = {}
        self.trade_received_record: Dict[int, Tuple[int, List[str]]] = {}  # private to the receiver
        self.public_log: List[dict] = []  # exposures and passes in the order they were made
        self.initial_hands: List[List[dict]] = [[], [], [], []]
        self.lead_cards: List[Card] = []
        self.cards_remaining: int = 0
        self.last_frame_scores: List[int] = [0, 0, 0, 0]
        self.show_scoreboard: bool = False
        self.last_disconnect_name: Optional[str] = None
        self.last_trade_in: Dict[int, List[int]] = {}
        self.seen_action_ids: Dict[str, int] = {}
        self.deal_queue: List[Card] = []
        self.deal_start_seat: int = 0
        self.deal_cursor: int = 0
        self.deal_total: int = 0
        self.turn_deadline_ts: Optional[float] = None
        self.pending_config: Optional[GameConfig] = None

    def queue_config(self, new_cfg: GameConfig) -> str:
        """Apply immediately if between frames (LOBBY/READY_CHECK), else queue for next frame."""
        if self.phase in (GamePhase.LOBBY, GamePhase.READY_CHECK):
            self.config = new_cfg
            self.pending_config = None
            self._bump()
            return "applied_now"
        self.pending_config = new_cfg
        self._bump()
        return "queued_next_frame"

    def _apply_pending_config(self) -> bool:
        if self.pending_config is not None:
            self.config = self.pending_config
            self.pending_config = None
            return True
        return False

    def _bump(self) -> int:
        self.state_seq += 1
        return self.state_seq

    def is_full(self) -> bool:
        return all(s is not None for s in self.seats)

    def seat_of_token(self, token: str) -> Optional[int]:
        for i, s in enumerate(self.seats):
            if s is not None and s.token == token:
                return i
        return None

    def find_seat_by_player_id(self, player_id: str) -> Optional[int]:
        for i, s in enumerate(self.seats):
            if s is not None and s.player_id == player_id:
                return i
        return None

    def validate_name(self, name: str) -> Optional[int]:
        """Return welcome error code (1..4) or None if valid."""
        if not name or not name.strip():
            return 1
        if len(name.encode("utf-8")) > 24:
            return 2
        if "==" in name or "~~" in name:
            return 3
        try:
            name.encode("utf-8")
        except UnicodeEncodeError:
            return 4
        return None

    def sit_down(
        self,
        seat: int,
        player_id: str,
        token: str,
        name: str,
        avatar: int,
    ) -> Tuple[bool, Optional[str]]:
        if not (0 <= seat <= 3):
            return False, "invalid_seat"
        if not (0 <= avatar <= 19):
            return False, "invalid_avatar"
        if self.validate_name(name) is not None:
            return False, "invalid_name"
        # Prevent sitting in two seats with the same token
        existing = self.seat_of_token(token)
        if existing is not None:
            if existing == seat:
                info = self.seats[seat]
                assert info is not None
                info.connected = True
                info.player_id = player_id
                self._bump()
                return True, None
            return False, "already_seated"
        if self.seats[seat] is not None:
            return False, "seat_taken"

        self.seats[seat] = SeatInfo(
            seat=seat,
            player_id=player_id,
            token=token,
            name=name.strip(),
            avatar=avatar,
            connected=True,
        )
        self.last_disconnect_name = None
        if self.is_full() and self.phase == GamePhase.LOBBY:
            self.phase = GamePhase.READY_CHECK
            self.frame_id += 1
        self._bump()
        return True, None

    def mark_disconnected(self, seat: int) -> None:
        info = self.seats[seat]
        if info is not None:
            info.connected = False
            self._bump()

    def mark_reconnected(self, seat: int, player_id: str) -> None:
        info = self.seats[seat]
        if info is not None:
            info.connected = True
            info.player_id = player_id
            self._bump()

    def remove_seat_and_reset(self, seat: int) -> Optional[str]:
        """Remove a player from seat, cancel active frame, reset scores to 0 (matching Java)."""
        info = self.seats[seat]
        if info is None:
            return None
        left_name = info.name
        self.last_disconnect_name = left_name
        self.seats[seat] = None
        self.frame_epoch += 1
        self.frame_id += 1
        self.frame_num = 0
        self.show_scoreboard = False
        self.last_frame_scores = [0, 0, 0, 0]
        self.last_trade_in = {}
        self._clear_frame_state()
        self._apply_pending_config()
        for s in self.seats:
            if s is not None:
                s.total_score = 0
                s.last_frame_score = 0
                s.ready = False
        self.phase = GamePhase.LOBBY
        self._bump()
        return left_name

    def _clear_frame_state(self) -> None:
        self.trade_gap = TRADE_ORDER[self.frame_num % len(TRADE_ORDER)]
        self.opener_counts = [0, 0, 0, 0]
        self.exposed_counts = {a: 0 for a in EXPOSABLES}
        self.num_players_shown = 0
        self.first_round = True
        self.round_num = 0
        self.leader = 0
        self.current_turn = 0
        self.turn_seq = 0
        self.current_trick = []
        self.last_trick = {}
        self.last_trick_winner = None
        self.trick_history: List[dict] = []
        self.seat_voids: List[set] = [set(), set(), set(), set()]
        self.trade_sent_record: Dict[int, Tuple[int, List[str]]] = {}
        self.trade_received_record: Dict[int, Tuple[int, List[str]]] = {}  # private to the receiver
        self.public_log: List[dict] = []  # exposures and passes in the order they were made
        self.initial_hands: List[List[dict]] = [[], [], [], []]
        self.lead_cards = []
        self.cards_remaining = 0
        self.deal_queue = []
        self.deal_cursor = 0
        self.deal_total = 0
        self.turn_deadline_ts = None
        for s in self.seats:
            if s is not None:
                s.hand = []
                s.assets = []
                s.exposed_cards = []
                s.trade_out = None
                s.has_shown = False
                s.auto_play_once = False

    def _record_action(self, action_id: Optional[str]) -> bool:
        """Returns True if action_id is new (not a duplicate)."""
        if not action_id:
            return True
        if action_id in self.seen_action_ids:
            return False
        self.seen_action_ids[action_id] = self.state_seq
        if len(self.seen_action_ids) > 2048:
            # Keep most recent 1024 entries
            items = sorted(self.seen_action_ids.items(), key=lambda kv: kv[1])[-1024:]
            self.seen_action_ids = dict(items)
        return True

    def _validate_frame_phase(
        self, expected_phase: GamePhase, frame_id: Optional[int]
    ) -> Optional[str]:
        if frame_id is not None and frame_id != self.frame_id:
            return "stale_frame"
        if self.phase != expected_phase:
            return "wrong_phase"
        return None

    def set_ready(
        self,
        seat: int,
        frame_id: Optional[int] = None,
        action_id: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], bool]:
        """Mark seat ready. Returns (ok, err, all_ready_and_dealt)."""
        if not self._record_action(action_id):
            return True, None, False
        info = self.seats[seat]
        if info is None:
            return False, "not_seated", False
        # Allow READY in LOBBY (Wait: Java only sends NEWFRAME once all 4 sit or right after connect,
        # so allowing ready in LOBBY or READY_CHECK matches Java cleanly, while rejecting stale frames!)
        if self.phase not in (GamePhase.LOBBY, GamePhase.READY_CHECK):
            return False, "wrong_phase", False
        if frame_id is not None and frame_id != self.frame_id and self.phase == GamePhase.READY_CHECK:
            return False, "stale_frame", False
        if info.ready:
            return True, None, False

        info.ready = True
        self.last_disconnect_name = None
        self._bump()

        if self.is_full() and all(s is not None and s.ready for s in self.seats):
            self._start_new_frame_deal()
            return True, None, True
        return True, None, False

    def _start_new_frame_deal(self) -> None:
        self._apply_pending_config()
        self.frame_epoch += 1
        self.show_scoreboard = False
        self._clear_frame_state()
        for s in self.seats:
            assert s is not None
            s.ready = False

        shoe = build_shoe(self.config, self.rng)
        self.cards_remaining = len(shoe) // 4
        self.deal_start_seat = self.rng.randrange(4)
        self.deal_queue = shoe
        self.deal_cursor = 0
        self.deal_total = len(shoe)

        if self.config.deal_card_delay <= 0:
            while self.deal_queue:
                self._pop_one_deal_card()
            self._finish_deal()
        else:
            self.phase = GamePhase.DEALING
            self._bump()

    def _pop_one_deal_card(self) -> Optional[Tuple[int, Card]]:
        if not self.deal_queue:
            return None
        card = self.deal_queue.pop()
        seat = (self.deal_start_seat + self.deal_cursor) % 4
        self.deal_cursor += 1
        if card.alias == OPENER:
            self.opener_counts[seat] += 1
        seat_info = self.seats[seat]
        assert seat_info is not None
        seat_info.hand.append(card)
        seat_info.hand = sort_cards(seat_info.hand)
        return seat, card

    def _finish_deal(self) -> None:
        self.deal_queue = []
        if self.trade_gap != 0:
            self.phase = GamePhase.TRADING
        else:
            self.phase = GamePhase.EXHIBITING
        self._bump()

    def deal_one_card(self) -> Tuple[Optional[int], Optional[Card], bool]:
        """Deal one card during DEALING phase. Returns (seat, card, done)."""
        if self.phase != GamePhase.DEALING:
            return None, None, True
        res = self._pop_one_deal_card()
        if res is None:
            self._finish_deal()
            return None, None, True
        seat, card = res
        done = len(self.deal_queue) == 0
        if done:
            self._finish_deal()
        else:
            self._bump()
        return seat, card, done

    def submit_trade(
        self,
        seat: int,
        card_ids: Sequence[int],
        frame_id: Optional[int] = None,
        action_id: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], bool]:
        """Submit 3 cards to pass. Returns (ok, err, all_traded)."""
        if not self._record_action(action_id):
            return True, None, False
        err = self._validate_frame_phase(GamePhase.TRADING, frame_id)
        if err:
            return False, err, False
        info = self.seats[seat]
        if info is None:
            return False, "not_seated", False
        if info.trade_out is not None:
            return False, "already_traded", False
        if len(card_ids) != TRADE_SIZE or len(set(card_ids)) != TRADE_SIZE:
            return False, f"err:{ERR_TRADE_NUM_MISMATCH}", False

        hand_map = {c.card_id: c for c in info.hand}
        selected: List[Card] = []
        for cid in card_ids:
            if cid not in hand_map:
                return False, "card_not_in_hand", False
            selected.append(hand_map[cid])

        info.trade_out = selected
        self._bump()

        if all(s is not None and s.trade_out is not None for s in self.seats):
            self._execute_trades()
            return True, None, True
        return True, None, False

    def _execute_trades(self) -> Dict[int, List[Card]]:
        """Atomically exchange traded cards between all 4 seats."""
        received: Dict[int, List[Card]] = {i: [] for i in range(4)}
        for src in range(4):
            dst = (src + self.trade_gap) % 4
            src_info = self.seats[src]
            assert src_info is not None and src_info.trade_out is not None
            out_cards = src_info.trade_out
            out_ids = {c.card_id for c in out_cards}
            src_info.hand = [c for c in src_info.hand if c.card_id not in out_ids]
            for c in out_cards:
                if c.alias == OPENER:
                    self.opener_counts[src] -= 1
                    self.opener_counts[dst] += 1
            self.trade_sent_record[src] = (dst, [c.alias for c in out_cards])
            self.trade_received_record[dst] = (src, [c.alias for c in out_cards])
            received[dst] = out_cards

        for dst in range(4):
            dst_info = self.seats[dst]
            assert dst_info is not None
            dst_info.hand = sort_cards(dst_info.hand + received[dst])
            dst_info.trade_out = None

        self.phase = GamePhase.EXHIBITING
        self.last_trade_in = {dst: [c.card_id for c in cards] for dst, cards in received.items()}
        self._bump()
        return received

    def submit_exposure(
        self,
        seat: int,
        card_ids: Sequence[int],
        frame_id: Optional[int] = None,
        action_id: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], Optional[List[str]], bool]:
        """Submit cards to expose (empty = pass).

        Returns (ok, err, broadcast_aliases, all_shown).
        """
        if not self._record_action(action_id):
            return True, None, None, False
        err = self._validate_frame_phase(GamePhase.EXHIBITING, frame_id)
        if err:
            return False, err, None, False
        info = self.seats[seat]
        if info is None:
            return False, "not_seated", None, False
        if info.has_shown:
            return False, "already_shown", None, False
        if len(card_ids) != len(set(card_ids)):
            return False, f"err:{ERR_ILLEGAL_SHOWING}", None, False

        hand_map = {c.card_id: c for c in info.hand}
        chosen: List[Card] = []
        for cid in card_ids:
            if cid not in hand_map:
                return False, "card_not_in_hand", None, False
            c = hand_map[cid]
            if not c.is_exposable:
                return False, f"err:{ERR_ILLEGAL_SHOWING}", None, False
            chosen.append(c)

        # Compute aliases matching Java Table.broadcastExposed before incrementing counts
        shown_aliases: List[str] = []
        for c in chosen:
            a = c.alias
            prior = self.exposed_counts.get(a, 0)
            shown_aliases.append(a if prior == 0 else f"{a}x")
            self.exposed_counts[a] = prior + 1

        if chosen:
            self.num_players_shown += 1
            # Authoritatively upgrade ALL matching cards in ALL players' hands & assets
            counts: Dict[str, int] = {}
            for c in chosen:
                counts[c.alias] = counts.get(c.alias, 0) + 1
            for s in self.seats:
                if s is None:
                    continue
                for hc in s.hand:
                    inc = counts.get(hc.exposer_alias, 0)
                    if inc:
                        hc.upgrade(inc)
                for ac in s.assets:
                    inc = counts.get(ac.exposer_alias, 0)
                    if inc:
                        ac.upgrade(inc)

        info.has_shown = True
        info.exposed_cards = shown_aliases
        self.public_log.append({
            "type": "EXPOSE" if chosen else "PASS", "seat": seat, "trick": -1,
            "aliases": [c.alias for c in chosen],
        })
        self._bump()

        all_shown = all(s is not None and s.has_shown for s in self.seats)
        if all_shown:
            if self.num_players_shown > 0:
                self.phase = GamePhase.OPENING_PAUSE
            else:
                self.begin_playing()
        return True, None, shown_aliases, all_shown

    def begin_playing(self) -> int:
        """Pick opening leader (random 2C owner) and enter PLAYING phase."""
        self.leader = pick_leader(self.opener_counts, self.rng)
        self.current_turn = self.leader
        self.first_round = True
        self.round_num = 1
        self.current_trick = []
        self.lead_cards = []
        # Snapshot exact 4-seat starting hands (after trade) for end-of-frame reveal
        self.initial_hands = [
            [c.to_dict() for c in (s.hand if s is not None else [])]
            for s in self.seats
        ]
        self.turn_seq += 1
        self.phase = GamePhase.PLAYING
        self._bump()
        return self.leader

    def set_auto_play(self, seat: int, enabled: bool, mode: Optional[str] = None) -> bool:
        info = self.seats[seat]
        if info is None:
            return False
        if mode is None:
            mode = "always" if enabled else "off"
        if mode == "once":
            info.auto_play = False
            info.auto_play_once = True
        elif mode == "always":
            info.auto_play = True
            info.auto_play_once = False
        else:
            info.auto_play = False
            info.auto_play_once = False
        info.timeout_streak = 0
        self._bump()
        return True

    def submit_play(
        self,
        seat: int,
        card_ids: Sequence[int],
        frame_id: Optional[int] = None,
        turn_seq: Optional[int] = None,
        action_id: Optional[str] = None,
        is_auto: bool = False,
    ) -> Tuple[bool, Optional[str], Optional[dict]]:
        """Play 1 or 2 cards on the player's turn.

        Returns (ok, err, event_dict). event_dict includes `trick_complete`.
        """
        if not self._record_action(action_id):
            return True, None, None
        err = self._validate_frame_phase(GamePhase.PLAYING, frame_id)
        if err:
            return False, err, None
        if turn_seq is not None and turn_seq != self.turn_seq:
            return False, "stale_turn", None
        if seat != self.current_turn:
            return False, "not_your_turn", None
        info = self.seats[seat]
        if info is None:
            return False, "not_seated", None
        if len(card_ids) != len(set(card_ids)):
            return False, f"err:{ERR_CARD_NUM_EXCESS}", None

        hand_map = {c.card_id: c for c in info.hand}
        drawn: List[Card] = []
        for cid in card_ids:
            if cid not in hand_map:
                return False, "card_not_in_hand", None
            drawn.append(hand_map[cid])

        allow_sweep = (
            not self.lead_cards
            and can_mono_suit_sweep(info.hand, self.seat_voids, seat, self.first_round)
        )
        code = validate_play(
            info.hand,
            drawn,
            self.lead_cards,
            self.first_round,
            allow_mono_sweep=allow_sweep,
        )
        if code != ERR_NORMAL:
            return False, f"err:{code}", None

        drawn = sort_cards(drawn)
        is_lead = len(self.current_trick) == 0
        if is_lead:
            self.lead_cards = [c.clone() for c in drawn]
            self.cards_remaining -= len(drawn)

        # Remove from hand
        if not is_auto:
            info.timeout_streak = 0
        drawn_ids = {c.card_id for c in drawn}
        info.hand = [c for c in info.hand if c.card_id not in drawn_ids]
        self.current_trick.append((seat, drawn))
        self.turn_seq += 1

        trick_complete = len(self.current_trick) == 4
        if trick_complete:
            self.phase = GamePhase.ROUND_END
        else:
            self.current_turn = (self.current_turn + 1) % 4

        self._bump()
        return (
            True,
            None,
            {
                "isLead": is_lead,
                "seat": seat,
                "cards": [c.to_dict() for c in drawn],
                "trickComplete": trick_complete,
                "nextTurn": None if trick_complete else self.current_turn,
            },
        )

    def resolve_trick(self) -> dict:
        """Compute trick winner, award scored cards, save last_trick."""
        assert self.phase == GamePhase.ROUND_END
        assert len(self.current_trick) == 4

        plays_only = [cards for _, cards in self.current_trick]
        winner = round_result(plays_only, self.leader)

        scored_won: List[Card] = []
        history: Dict[int, List[dict]] = {}
        lead_suit = self.lead_cards[0].suit if self.lead_cards else None
        trick_plays_rec: List[dict] = []
        for s, cards in self.current_trick:
            history[s] = [c.to_dict() for c in cards]
            trick_plays_rec.append({"seat": s, "cards": [c.alias for c in cards]})
            if lead_suit and any(c.suit != lead_suit for c in cards):
                self.seat_voids[s].add(lead_suit)
            for c in cards:
                if c.is_scored:
                    scored_won.append(c)

        self.trick_history.append({
            "leader": self.leader,
            "winner": winner,
            "leadSuit": lead_suit,
            "plays": trick_plays_rec,
        })

        winner_info = self.seats[winner]
        assert winner_info is not None
        winner_info.assets.extend(scored_won)

        self.last_trick = history
        self.last_trick_winner = winner
        self.current_trick = []
        self.lead_cards = []
        self.first_round = False
        self.leader = winner
        self.current_turn = winner
        self.round_num += 1
        self.turn_seq += 1

        frame_done = self.cards_remaining <= 0
        if frame_done:
            self.phase = GamePhase.FRAME_END
        else:
            self.phase = GamePhase.PLAYING

        self._bump()
        return {
            "winner": winner,
            "assets": [c.to_dict() for c in scored_won],
            "frameDone": frame_done,
        }

    def finish_frame(self) -> dict:
        """Compute final frame scores, update totals, advance frame_num, move to READY_CHECK."""
        assert self.phase == GamePhase.FRAME_END
        frame_scores: List[int] = []
        total_scores: List[int] = []
        for i in range(4):
            s = self.seats[i]
            assert s is not None
            fs = compute_asset_score(s.assets, self.config)
            s.last_frame_score = fs
            s.total_score += fs
            frame_scores.append(fs)
            total_scores.append(s.total_score)

        self.last_frame_scores = frame_scores
        self.show_scoreboard = True
        self.frame_num += 1
        self.frame_id += 1
        self.phase = GamePhase.READY_CHECK
        self._apply_pending_config()
        for s in self.seats:
            if s is not None:
                s.ready = False
                s.auto_play_once = False
        self._bump()
        return {
            "frameScores": frame_scores,
            "totalScores": total_scores,
        }

    def current_trick_winner(self) -> Optional[int]:
        if not self.current_trick:
            return None
        if len(self.current_trick) == 1:
            return self.current_trick[0][0]
        plays_only = [cards for _, cards in self.current_trick]
        return round_result(plays_only, self.current_trick[0][0])

    def snapshot_for_seat(self, viewer_seat: Optional[int], reveal_all: bool = False) -> dict:
        """Build a complete, authoritative, private-hand-safe state snapshot for a client.

        When reveal_all=True (localhost-only God mode), every occupied seat includes its hand.
        """
        seats_out = []
        for i in range(4):
            s = self.seats[i]
            if s is None:
                seats_out.append(None)
            else:
                seat_dict = {
                    "seat": s.seat,
                    "name": s.name,
                    "avatar": s.avatar,
                    "connected": s.connected,
                    "ready": s.ready,
                    "handCount": len(s.hand),
                    "assets": [c.to_dict() for c in s.assets],
                    "score": compute_asset_score(s.assets, self.config),
                    "totalScore": s.total_score,
                    "lastFrameScore": s.last_frame_score,
                    "exposedCards": list(s.exposed_cards),
                    "tradeSubmitted": s.trade_out is not None,
                    "hasShown": s.has_shown,
                    "autoPlay": s.auto_play,
                    "autoPlayOnce": s.auto_play_once,
                    "autoPlayMode": "always" if s.auto_play else ("once" if s.auto_play_once else "off"),
                    "timeoutStreak": s.timeout_streak,
                }
                if reveal_all:
                    seat_dict["hand"] = [c.to_dict() for c in s.hand]
                seats_out.append(seat_dict)

        my_hand = []
        my_trade_submitted = False
        if viewer_seat is not None and self.seats[viewer_seat] is not None:
            me = self.seats[viewer_seat]
            assert me is not None
            my_hand = [c.to_dict() for c in me.hand]
            my_trade_submitted = me.trade_out is not None

        # Only reveal trick cards during PLAYING / ROUND_END, or exposed cards during EXHIBITING / OPENING_PAUSE
        current_trick_out = [
            {"seat": s, "cards": [c.to_dict() for c in cards]}
            for s, cards in self.current_trick
        ]

        return {
            "type": "SYNC",
            "stateSeq": self.state_seq,
            "frameId": self.frame_id,
            "frameNum": self.frame_num,
            "turnSeq": self.turn_seq,
            "phase": self.phase.value,
            "config": self.config.to_dict(),
            "yourSeat": viewer_seat,
            "seats": seats_out,
            "myHand": my_hand,
            "myTradeSubmitted": my_trade_submitted,
            "tradeGap": self.trade_gap,
            "cardsPerPlayer": self.cards_remaining,
            "exposedCounts": dict(self.exposed_counts),
            "firstRound": self.first_round,
            "leader": self.leader,
            "currentTurn": self.current_turn,
            "currentTrick": current_trick_out,
            "currentTrickWinner": self.current_trick_winner(),
            "leadCards": [c.to_dict() for c in self.lead_cards],
            "seatVoids": [sorted(v) for v in self.seat_voids],
            "lastTrick": {str(k): v for k, v in self.last_trick.items()},
            "lastTrickWinner": self.last_trick_winner,
            "showScoreboard": self.show_scoreboard,
            "lastFrameScores": list(self.last_frame_scores),
            **({"lastInitialHands": [list(h) for h in self.initial_hands]} if self.show_scoreboard else {}),
            "lastDisconnectName": self.last_disconnect_name,
            "dealStartSeat": self.deal_start_seat,
            "dealProgress": self.deal_cursor,
            "dealTotal": self.deal_total,
            "turnDeadlineTs": self.turn_deadline_ts,
            "pendingConfig": self.pending_config.to_dict() if self.pending_config else None,
            **({"godMode": True} if reveal_all else {}),
        }
