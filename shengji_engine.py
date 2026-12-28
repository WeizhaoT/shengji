"""Authoritative Shengji (升级 / 拖拉机 / 80分) game engine.

Follows standard Chinese Wikipedia rules for 升级 (撲克牌) up to section "打法差异":
- 4 players in 2 teams: Team A (seats 0 & 2) vs Team B (seats 1 & 3).
- 2 decks (108 cards: 25 each + 8 kitty, 200 total pts, 80 threshold / 40 step)
  or 1 deck (54 cards: 12 each + 6 kitty, 100 total pts, 40 threshold / 20 step).
- Trump calling (亮主), self-reinforcing (加固/自保), countering (反主),
  kitty flipping fallback, burying kitty (埋底).
- Singles, pairs, tractors (拖拉机, including skipping trump rank and level-card adjacency),
  throws (甩牌) with failure fallback to smallest beaten component.
- Strict following rules (must follow suit, pairs, and tractors).
- Trump killing (毙牌) and over-trumping (超杀).
- Kitty catching (抠底) with 2 / 4 / 2^(L+1) multiplier.
- Level advancement from 2 through A and match victory past A.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

SUIT_ORDER: Dict[str, int] = {"C": 0, "D": 1, "S": 2, "H": 3}
SUITS: Tuple[str, ...] = ("C", "D", "S", "H")
RANK_ALIASES: Tuple[str, ...] = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
RANK_VALUES: Dict[str, int] = {r: i + 2 for i, r in enumerate(RANK_ALIASES)}
VALUE_TO_RANK: Dict[int, str] = {v: r for r, v in RANK_VALUES.items()}

SMALL_JOKER = "SJ"
BIG_JOKER = "BJ"

# Delay constants (seconds)
DEAL_CARD_DELAY = 0.14
LAST_CARD_AUTO_DELAY = 0.5
CALL_TIMEOUT_SECONDS = 15.0
AI_CALL_DELAY_SECONDS = 2.0
ROUND_END_DELAY = 1.0
FRAME_END_DELAY = 1.2
THROW_FAIL_SHOW_DELAY = 3.0
THROW_FAIL_CLEAR_DELAY = 0.0


def card_points(alias: str) -> int:
    if alias in (SMALL_JOKER, BIG_JOKER):
        return 0
    r = alias[0]
    if r == "5":
        return 5
    if r in ("T", "K"):
        return 10
    return 0


def team_of(seat: int) -> int:
    """Team 0 = seats 0 & 2 (South/North), Team 1 = seats 1 & 3 (East/West)."""
    return seat % 2


def level_to_rank(level: int) -> str:
    """Wrap level across 2..A (13 ranks per cycle)."""
    return VALUE_TO_RANK[((max(2, level) - 2) % 13) + 2]


def level_to_laps(level: int) -> int:
    """Number of completed full cycles (past A back to 2)."""
    return (max(2, level) - 2) // 13


@dataclass
class ShengjiConfig:
    num_decks: int = 2
    turn_timeout: int = 121  # 1..120 enables countdown timer; >120 or <=0 means infinite
    call_timeout: float = CALL_TIMEOUT_SECONDS
    ai_call_delay: float = AI_CALL_DELAY_SECONDS
    deal_card_delay: float = DEAL_CARD_DELAY
    last_card_auto_delay: float = LAST_CARD_AUTO_DELAY
    auto_play_delay: float = 0.45
    last_round_delay: float = ROUND_END_DELAY
    frame_end_delay: float = FRAME_END_DELAY
    throw_fail_show_delay: float = THROW_FAIL_SHOW_DELAY
    throw_fail_clear_delay: float = THROW_FAIL_CLEAR_DELAY

    @property
    def effective_turn_timeout(self) -> Optional[int]:
        return self.turn_timeout if 1 <= self.turn_timeout <= 120 else None

    @property
    def kitty_size(self) -> int:
        return 8 if self.num_decks == 2 else 6

    @property
    def score_threshold(self) -> int:
        return 80 if self.num_decks == 2 else 40

    @property
    def score_step(self) -> int:
        return 40 if self.num_decks == 2 else 20

    def to_dict(self) -> dict:
        return {
            "gameType": "shengji",
            "numDecks": self.num_decks,
            "kittySize": self.kitty_size,
            "scoreThreshold": self.score_threshold,
            "scoreStep": self.score_step,
            "turnTimeout": self.effective_turn_timeout or 0,
            "callTimeout": self.call_timeout,
            "aiCallDelay": self.ai_call_delay,
        }


@dataclass
class SCard:
    card_id: int
    alias: str  # e.g., "AS", "TC", "SJ", "BJ"

    @property
    def is_joker(self) -> bool:
        return self.alias in (SMALL_JOKER, BIG_JOKER)

    @property
    def rank(self) -> str:
        return self.alias if self.is_joker else self.alias[0]

    @property
    def suit(self) -> str:
        return "J" if self.is_joker else self.alias[1]

    @property
    def points(self) -> int:
        return card_points(self.alias)

    def to_dict(self) -> dict:
        return {
            "id": self.card_id,
            "alias": self.alias,
            "points": self.points,
        }


def build_shengji_shoe(num_decks: int, rng: Optional[random.Random] = None) -> List[SCard]:
    r = rng if rng is not None else random.Random()
    cards: List[SCard] = []
    cid = 0
    for _ in range(num_decks):
        for suit in SUITS:
            for rank in RANK_ALIASES:
                cards.append(SCard(cid, f"{rank}{suit}"))
                cid += 1
        cards.append(SCard(cid, SMALL_JOKER))
        cid += 1
        cards.append(SCard(cid, BIG_JOKER))
        cid += 1
    r.shuffle(cards)
    return cards


def effective_suit(card: SCard, trump_suit: Optional[str], trump_rank: str) -> str:
    """Return 'TRUMP' or natural suit 'C','D','S','H'."""
    if card.is_joker:
        return "TRUMP"
    if card.rank == trump_rank:
        return "TRUMP"
    if trump_suit and trump_suit != "NT" and card.suit == trump_suit:
        return "TRUMP"
    return card.suit


def rank_order_in_suit(card: SCard, trump_suit: Optional[str], trump_rank: str) -> int:
    """Return strictly consecutive integer ordering within the card's effective suit.

    Non-trump suit: 0..11 (2..A skipping trump_rank).
    Trump suit (with trump_suit in C/D/S/H):
      0..11: regular trump cards (2..A skipping trump_rank)
      12:    off-suit level cards (副级牌)
      13:    trump-suit level cards (主级牌)
      14:    Small Joker (SJ)
      15:    Big Joker (BJ)
    Trump suit (NT):
      13:    all level cards (级牌): tied with each other, so two level pairs never form a
             tractor, while SJ SJ + any level pair does
      14:    Small Joker (SJ)
      15:    Big Joker (BJ)
    """
    if card.alias == BIG_JOKER:
        return 15
    if card.alias == SMALL_JOKER:
        return 14
    if card.rank == trump_rank:
        return 13 if trump_suit == "NT" or card.suit == trump_suit else 12
    # Regular rank skipping trump_rank
    tr_val = RANK_VALUES[trump_rank]
    v = RANK_VALUES[card.rank]
    return (v - 2) if v < tr_val else (v - 3)


def sort_shengji_hand(cards: Sequence[SCard], trump_suit: Optional[str], trump_rank: str) -> List[SCard]:
    """Sort cards left-to-right in inverse power order (strongest first, opposite of DoubleHearts):
    TRUMP on the left (BJ -> SJ -> 主级牌 -> 副级牌 -> 主A..2), then non-trump suits A..2
    strictly alternating black and red colors.
    """
    alt_side_orders = {
        "S": ("H", "C", "D"),  # TRUMP(黑) -> 红(H) -> 黑(C) -> 红(D)
        "C": ("H", "S", "D"),  # TRUMP(黑) -> 红(H) -> 黑(S) -> 红(D)
        "H": ("S", "D", "C"),  # TRUMP(红) -> 黑(S) -> 红(D) -> 黑(C)
        "D": ("S", "H", "C"),  # TRUMP(红) -> 黑(S) -> 红(H) -> 黑(C)
    }
    suit_prio: Dict[str, int] = {"TRUMP": 4}
    if trump_suit in alt_side_orders:
        order = alt_side_orders[trump_suit]  # left-to-right order
        suit_prio[trump_suit] = 3
        for idx, s in enumerate(order):
            suit_prio[s] = 2 - idx
    else:
        # NT / undecided: H(红) -> S(黑) -> D(红) -> C(黑)
        suit_prio.update({"H": 3, "S": 2, "D": 1, "C": 0})

    def key(c: SCard):
        es = effective_suit(c, trump_suit, trump_rank)
        ro = rank_order_in_suit(c, trump_suit, trump_rank)
        nat_s = 4 if c.is_joker else suit_prio.get(c.suit, 0)
        return (-suit_prio.get(es, 0), -ro, -nat_s, c.card_id)

    return sorted(cards, key=key)


@dataclass
class Component:
    kind: str  # "tractor" | "pair" | "single"
    length: int  # number of pairs for tractor/pair (1 for single/pair, >=2 for tractor)
    top_order: int
    cards: List[SCard]


def decompose_same_suit(
    cards: Sequence[SCard],
    trump_suit: Optional[str],
    trump_rank: str,
) -> List[Component]:
    """Decompose cards from a single effective suit into tractors, pairs, and singles.

    Pairs require EXACT same alias (so two different-suit 副级牌 do NOT pair).
    Tractors require strictly consecutive rank_order_in_suit values (length >= 2).
    """
    if not cards:
        return []
    by_alias: Dict[str, List[SCard]] = {}
    for c in cards:
        by_alias.setdefault(c.alias, []).append(c)

    pair_buckets: Dict[int, List[List[SCard]]] = {}  # order -> list of 2-card pairs
    singles: List[SCard] = []
    for alias, group in by_alias.items():
        group_sorted = sorted(group, key=lambda c: c.card_id)
        while len(group_sorted) >= 2:
            pair = [group_sorted.pop(0), group_sorted.pop(0)]
            o = rank_order_in_suit(pair[0], trump_suit, trump_rank)
            pair_buckets.setdefault(o, []).append(pair)
        singles.extend(group_sorted)

    # Greedily extract longest consecutive tractor runs
    components: List[Component] = []
    while True:
        avail_orders = sorted(o for o, plist in pair_buckets.items() if plist)
        if len(avail_orders) < 2:
            break
        # Find longest consecutive sequence of orders
        best_run: List[int] = []
        cur_run: List[int] = [avail_orders[0]]
        for o in avail_orders[1:]:
            if o == cur_run[-1] + 1:
                cur_run.append(o)
            else:
                if len(cur_run) > len(best_run):
                    best_run = cur_run
                cur_run = [o]
        if len(cur_run) > len(best_run):
            best_run = cur_run
        if len(best_run) < 2:
            break
        t_cards: List[SCard] = []
        for o in best_run:
            t_cards.extend(pair_buckets[o].pop(0))
        components.append(Component("tractor", len(best_run), best_run[-1], t_cards))

    # Remaining pairs
    for o in sorted(pair_buckets.keys()):
        for pair in pair_buckets[o]:
            components.append(Component("pair", 1, o, pair))

    # Remaining singles
    for s in sorted(singles, key=lambda c: rank_order_in_suit(c, trump_suit, trump_rank)):
        components.append(Component("single", 1, rank_order_in_suit(s, trump_suit, trump_rank), [s]))

    # Sort: tractors (longest first, highest first), pairs (highest first), singles (highest first)
    tier = {"tractor": 2, "pair": 1, "single": 0}
    components.sort(key=lambda comp: (tier[comp.kind], comp.length, comp.top_order), reverse=True)
    return components


def count_pairs_in_suit(cards: Sequence[SCard]) -> int:
    by_alias: Dict[str, int] = {}
    for c in cards:
        by_alias[c.alias] = by_alias.get(c.alias, 0) + 1
    return sum(cnt // 2 for cnt in by_alias.values())


def extract_tractor_orders(
    cards: Sequence[SCard],
    trump_suit: Optional[str],
    trump_rank: str,
    target_len: int,
) -> List[int]:
    """Return all top_orders for tractors of length `target_len` possible from `cards`."""
    if target_len < 2:
        return []
    by_alias: Dict[str, int] = {}
    alias_order: Dict[str, int] = {}
    for c in cards:
        by_alias[c.alias] = by_alias.get(c.alias, 0) + 1
        alias_order[c.alias] = rank_order_in_suit(c, trump_suit, trump_rank)
    pair_orders = sorted({alias_order[a] for a, cnt in by_alias.items() if cnt >= 2})
    tops: List[int] = []
    for i in range(len(pair_orders) - target_len + 1):
        window = pair_orders[i : i + target_len]
        if all(window[j] + 1 == window[j + 1] for j in range(target_len - 1)):
            tops.append(window[-1])
    return tops


def pair_order_counts(
    suit_cards: Sequence[SCard],
    trump_suit: Optional[str],
    trump_rank: str,
) -> Tuple[int, ...]:
    """Number of pairs at each rank order (0..15) for cards of one effective suit."""
    by_alias: Dict[str, int] = {}
    order: Dict[str, int] = {}
    for c in suit_cards:
        by_alias[c.alias] = by_alias.get(c.alias, 0) + 1
        order[c.alias] = rank_order_in_suit(c, trump_suit, trump_rank)
    counts = [0] * 16
    for alias, n in by_alias.items():
        counts[order[alias]] += n // 2
    return tuple(counts)


@lru_cache(maxsize=65536)
def tractor_lens(pair_counts: Tuple[int, ...]) -> Tuple[int, ...]:
    """Tractor lengths in a set of pairs, longest first (same split as `decompose_same_suit`)."""
    left = list(pair_counts)
    lens: List[int] = []
    while True:
        best_len = best_end = run = 0
        for o, n in enumerate(left):
            run = run + 1 if n else 0
            if run > best_len:
                best_len, best_end = run, o
        if best_len < 2:
            return tuple(lens)
        lens.append(best_len)
        for o in range(best_end - best_len + 1, best_end + 1):
            left[o] -= 1


@lru_cache(maxsize=65536)
def match_tractors(
    pair_counts: Tuple[int, ...],
    lead_lens: Tuple[int, ...],
    prefer_low: bool = False,
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Fit disjoint tractors of the led lengths (sorted descending) into the available pairs.

    Single source of truth for BOTH follow obligations and trick resolution. Returns
    (matched_lengths, top_orders) of the best arrangement: matched lengths are maximized
    lexicographically (longest led tractor first), then top orders are maximized (or
    minimized with `prefer_low`). All arrangements are considered, because taking the first
    run that fits can strand the rest: 3+2+2 fits 2345 789 only as 789 + 23 + 45.

    A led tractor longer than any available run is cancelled against the longest run there is,
    and what is left of it is owed in the same way: a led 4-run takes 3 + 1 pairs if the hand
    has a 3-run, otherwise 2 + 2. Such an answer never equals `lead_lens`: it follows but
    cannot win.
    """
    if not lead_lens:
        return (), ()
    length, rest = lead_lens[0], lead_lens[1:]
    best: Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None
    starts = range(len(pair_counts) - length + 1)
    for start in (starts if prefer_low else reversed(starts)):
        if not all(pair_counts[start:start + length]):
            continue
        left = list(pair_counts)
        for o in range(start, start + length):
            left[o] -= 1
        sub_lens, sub_tops = match_tractors(tuple(left), rest, prefer_low)
        # Starts are visited in order of preference, so an equal match never replaces an earlier one.
        if best is None or (length,) + sub_lens > best[0]:
            best = ((length,) + sub_lens, (start + length - 1,) + sub_tops)
            if best[0] == lead_lens:
                break
    if best is None:
        held = tractor_lens(pair_counts)
        if not held:
            return (), ()
        owed = tuple(sorted((n for n in rest + (held[0], length - held[0]) if n >= 2), reverse=True))
        return match_tractors(pair_counts, owed, prefer_low)
    return best


def build_legal_follow(
    hand: Sequence[SCard],
    lead_cards: Sequence[SCard],
    trump_suit: Optional[str],
    trump_rank: str,
) -> List[SCard]:
    """Construct one follow that always satisfies `validate_shengji_follow`, spending low cards first."""
    need = len(lead_cards)
    lead_suit = effective_suit(lead_cards[0], trump_suit, trump_rank)

    def cheap(c: SCard) -> Tuple[bool, bool, int]:
        return (
            effective_suit(c, trump_suit, trump_rank) == "TRUMP",
            c.points > 0,
            rank_order_in_suit(c, trump_suit, trump_rank),
        )

    in_suit = sorted((c for c in hand if effective_suit(c, trump_suit, trump_rank) == lead_suit), key=cheap)
    if len(in_suit) <= need:
        others = sorted((c for c in hand if effective_suit(c, trump_suit, trump_rank) != lead_suit), key=cheap)
        return in_suit + others[: need - len(in_suit)]

    lead_comps = decompose_same_suit(lead_cards, trump_suit, trump_rank)
    lead_lens = tuple(sorted((c.length for c in lead_comps if c.kind == "tractor"), reverse=True))
    lead_pairs = sum(c.length for c in lead_comps if c.kind in ("tractor", "pair"))
    groups: Dict[str, List[SCard]] = {}
    for c in in_suit:
        groups.setdefault(c.alias, []).append(c)
    pairs = [g[:2] for g in groups.values() if len(g) >= 2]
    lens, tops = match_tractors(pair_order_counts(in_suit, trump_suit, trump_rank), lead_lens, True)
    picked: List[List[SCard]] = []
    for length, top in zip(lens, tops):
        for o in range(top - length + 1, top + 1):
            pair = next(p for p in pairs if rank_order_in_suit(p[0], trump_suit, trump_rank) == o)
            pairs.remove(pair)
            picked.append(pair)
    picked.extend(pairs[: max(0, lead_pairs - len(picked))])
    move = [c for pair in picked for c in pair]
    used = {c.card_id for c in move}
    move.extend([c for c in in_suit if c.card_id not in used][: need - len(move)])
    return move


def is_single_suit(cards: Sequence[SCard], trump_suit: Optional[str], trump_rank: str) -> bool:
    if not cards:
        return False
    s0 = effective_suit(cards[0], trump_suit, trump_rank)
    return all(effective_suit(c, trump_suit, trump_rank) == s0 for c in cards)


def check_throw_beaten_details(
    lead_seat: int,
    components: Sequence[Component],
    lead_suit: str,
    hands: Sequence[Sequence[SCard]],
    trump_suit: Optional[str],
    trump_rank: str,
) -> Tuple[Optional[Component], List[int]]:
    """Return (smallest_beaten_component, failed_card_ids) if a throw fails, else (None, [])."""
    beaten: List[Component] = []
    for comp in components:
        is_beaten = False
        for seat in range(4):
            if seat == lead_seat:
                continue
            opp_suit = [c for c in hands[seat] if effective_suit(c, trump_suit, trump_rank) == lead_suit]
            if not opp_suit:
                continue
            if comp.kind == "single":
                if any(rank_order_in_suit(c, trump_suit, trump_rank) > comp.top_order for c in opp_suit):
                    is_beaten = True
                    break
            elif comp.kind == "pair":
                by_a: Dict[str, List[SCard]] = {}
                for c in opp_suit:
                    by_a.setdefault(c.alias, []).append(c)
                if any(
                    len(grp) >= 2 and rank_order_in_suit(grp[0], trump_suit, trump_rank) > comp.top_order
                    for grp in by_a.values()
                ):
                    is_beaten = True
                    break
            elif comp.kind == "tractor":
                tops = extract_tractor_orders(opp_suit, trump_suit, trump_rank, comp.length)
                if any(top > comp.top_order for top in tops):
                    is_beaten = True
                    break
        if is_beaten:
            beaten.append(comp)

    if not beaten:
        return None, []
    failed_ids = [c.card_id for comp in beaten for c in comp.cards]
    tier = {"single": 0, "pair": 1, "tractor": 2}
    beaten.sort(key=lambda comp: (tier[comp.kind], comp.length, comp.top_order))
    return beaten[0], failed_ids


def check_throw_beaten(
    lead_seat: int,
    components: Sequence[Component],
    lead_suit: str,
    hands: Sequence[Sequence[SCard]],
    trump_suit: Optional[str],
    trump_rank: str,
) -> Optional[Component]:
    """Return the smallest beaten component if a throw fails, else None."""
    smallest, _ = check_throw_beaten_details(lead_seat, components, lead_suit, hands, trump_suit, trump_rank)
    return smallest


def validate_shengji_follow(
    hand: Sequence[SCard],
    drawn: Sequence[SCard],
    lead_cards: Sequence[SCard],
    trump_suit: Optional[str],
    trump_rank: str,
) -> Optional[str]:
    """Return error key string if follow play is invalid, else None."""
    if len(drawn) != len(lead_cards):
        return "count_mismatch"

    lead_suit = effective_suit(lead_cards[0], trump_suit, trump_rank)
    hand_in_suit = [c for c in hand if effective_suit(c, trump_suit, trump_rank) == lead_suit]
    drawn_in_suit = [c for c in drawn if effective_suit(c, trump_suit, trump_rank) == lead_suit]

    # Must play led suit until exhausted
    expected_suit_count = min(len(lead_cards), len(hand_in_suit))
    if len(drawn_in_suit) != expected_suit_count:
        return "must_follow_suit"

    # If we cannot fill the full lead count in suit, any remaining cards are allowed
    if len(hand_in_suit) < len(lead_cards):
        return None

    # Otherwise check pairs & tractors matching inside led suit
    lead_comps = decompose_same_suit(lead_cards, trump_suit, trump_rank)

    lead_tractor_lens = [c.length for c in lead_comps if c.kind == "tractor"]
    lead_total_pairs = sum(c.length for c in lead_comps if c.kind in ("tractor", "pair"))

    avail_pairs = count_pairs_in_suit(hand_in_suit)
    drawn_pairs = count_pairs_in_suit(drawn_in_suit)
    req_pairs = min(lead_total_pairs, avail_pairs)
    if drawn_pairs < req_pairs:
        return "must_follow_pair"

    if lead_tractor_lens:
        lens = tuple(sorted(lead_tractor_lens, reverse=True))
        owed, _ = match_tractors(pair_order_counts(hand_in_suit, trump_suit, trump_rank), lens)
        shown, _ = match_tractors(pair_order_counts(drawn_in_suit, trump_suit, trump_rank), lens)
        if shown != owed:
            return "must_follow_tractor"

    return None


def _matches_structure_in_suit(
    cards: Sequence[SCard],
    lead_comps: Sequence[Component],
    trump_suit: Optional[str],
    trump_rank: str,
) -> Optional[Tuple[int, int, int]]:
    """If `cards` can match the led component structure (for trump killing or same-suit beating),
    return comparable strength tuple (tier, length, top_order) for the highest-tier component.
    """
    lead_t_lens = tuple(sorted((c.length for c in lead_comps if c.kind == "tractor"), reverse=True))
    lead_pair_cnt = sum(1 for c in lead_comps if c.kind == "pair")
    lead_total_pairs = sum(c.length for c in lead_comps if c.kind in ("tractor", "pair"))

    total_pairs = count_pairs_in_suit(cards)
    if total_pairs < lead_total_pairs:
        return None

    # All led tractors must fit at once; strength is the longest one's top in the best such fit
    if lead_t_lens:
        lens, tops = match_tractors(pair_order_counts(cards, trump_suit, trump_rank), lead_t_lens)
        if lens != lead_t_lens:
            return None
        return (2, lens[0], tops[0])

    if lead_pair_cnt > 0:
        by_a: Dict[str, int] = {}
        ord_a: Dict[str, int] = {}
        for c in cards:
            by_a[c.alias] = by_a.get(c.alias, 0) + 1
            ord_a[c.alias] = rank_order_in_suit(c, trump_suit, trump_rank)
        pair_ords = [ord_a[a] for a, cnt in by_a.items() if cnt >= 2]
        if len(pair_ords) < lead_pair_cnt:
            return None
        # For a single pair lead, highest pair wins; for multi-pair throw, highest pair wins
        return (1, 1, max(pair_ords))

    # Pure single(s)
    return (0, 1, max(rank_order_in_suit(c, trump_suit, trump_rank) for c in cards))


def resolve_shengji_trick(
    trick: Sequence[Tuple[int, List[SCard]]],
    trump_suit: Optional[str],
    trump_rank: str,
) -> int:
    """Return winning seat index for a completed trick."""
    lead_seat, lead_cards = trick[0]
    lead_suit = effective_suit(lead_cards[0], trump_suit, trump_rank)
    lead_comps = decompose_same_suit(lead_cards, trump_suit, trump_rank)

    lead_key = _matches_structure_in_suit(lead_cards, lead_comps, trump_suit, trump_rank)
    assert lead_key is not None
    best_seat = lead_seat
    best_score = (0, lead_key)  # (is_trump_kill, strength_tuple)

    for seat, cards in trick[1:]:
        all_lead = all(effective_suit(c, trump_suit, trump_rank) == lead_suit for c in cards)
        all_trump = lead_suit != "TRUMP" and all(effective_suit(c, trump_suit, trump_rank) == "TRUMP" for c in cards)
        if not (all_lead or all_trump):
            continue
        k = _matches_structure_in_suit(cards, lead_comps, trump_suit, trump_rank)
        if k is None:
            continue
        score = (1 if all_trump else 0, k)
        if score > best_score:
            best_score = score
            best_seat = seat

    return best_seat


def kitty_multiplier(lead_cards: Sequence[SCard], trump_suit: Optional[str], trump_rank: str) -> int:
    """抠底 multiplier by the pattern LED to the last trick: single=2, pair=4, k-pair tractor=2^(k+1)."""
    comps = decompose_same_suit(lead_cards, trump_suit, trump_rank)
    if not comps:
        return 2
    top = comps[0]
    if top.kind == "single":
        return 2
    if top.kind == "pair":
        return 4
    return 2 ** (top.length + 1)


def call_strength(card_aliases: Sequence[str], trump_rank: str, num_decks: int) -> Optional[Tuple[int, str]]:
    """Validate a trump call and return (strength, target_suit) or None if invalid.

    target_suit is 'C','D','S','H', or 'NT'.
    """
    n = len(card_aliases)
    if n == 0 or n > 2:
        return None
    if num_decks == 1:
        if n != 1:
            return None
        a = card_aliases[0]
        if a == BIG_JOKER:
            return (3, "NT")
        if a == SMALL_JOKER:
            return (2, "NT")
        if a[0] == trump_rank and a[1] in SUITS:
            return (1, a[1])
        return None

    # 2-deck standard
    if n == 1:
        a = card_aliases[0]
        if a in (SMALL_JOKER, BIG_JOKER):
            return None
        if a[0] == trump_rank and a[1] in SUITS:
            return (1, a[1])
        return None
    # n == 2: must be a pair
    if card_aliases[0] != card_aliases[1]:
        return None
    a = card_aliases[0]
    if a == BIG_JOKER:
        return (4, "NT")
    if a == SMALL_JOKER:
        return (3, "NT")
    if a[0] == trump_rank and a[1] in SUITS:
        return (2, a[1])
    return None


class SPhase(str, Enum):
    LOBBY = "LOBBY"
    READY_CHECK = "READY_CHECK"
    DEALING = "DEALING"           # 摸牌中 (140ms/card globally; calling allowed)
    CALLING = "CALLING"           # 亮主 / 反主 / 加固
    BURYING = "BURYING"           # 庄家埋底
    PLAYING = "PLAYING"
    THROW_FAILED = "THROW_FAILED" # 甩牌失败展示 3s -> 清空 0.5s -> 强制出最小牌组
    ROUND_END = "ROUND_END"
    FRAME_END = "FRAME_END"
    MATCH_OVER = "MATCH_OVER"


@dataclass
class SSeatInfo:
    seat: int
    player_id: str
    token: str
    name: str
    avatar: int
    connected: bool = True
    ready: bool = False
    hand: List[SCard] = field(default_factory=list)
    passed_call: bool = False
    auto_play: bool = False
    auto_play_once: bool = False
    timeout_streak: int = 0


class ShengjiRoom:
    """Single-threaded authoritative Shengji game room."""

    def __init__(self, config: Optional[ShengjiConfig] = None, rng: Optional[random.Random] = None) -> None:
        self.config = config or ShengjiConfig()
        self.rng = rng or random.Random()
        self.seats: List[Optional[SSeatInfo]] = [None, None, None, None]
        self.phase: SPhase = SPhase.LOBBY
        self.frame_id: int = 0
        self.frame_epoch: int = 0
        self.state_seq: int = 0
        self.turn_seq: int = 0

        # Match-level progression
        self.frame_num: int = 0
        self.team_levels: List[int] = [2, 2]  # Team 0 (0&2), Team 1 (1&3)
        self.dealer: Optional[int] = None
        self.match_winner_team: Optional[int] = None

        # Frame state
        self.trump_rank: str = "2"
        self.trump_suit: Optional[str] = None  # 'C','D','S','H','NT', or None while calling
        self.call_seat: Optional[int] = None
        self.call_strength: int = 0
        self.call_cards: List[dict] = []
        self.kitty: List[SCard] = []
        self.defender_score: int = 0
        self.defender_point_cards: List[SCard] = []
        self.leader: int = 0
        self.current_turn: int = 0
        self.current_trick: List[Tuple[int, List[SCard]]] = []
        self.lead_cards: List[SCard] = []
        self.last_trick: Dict[str, List[dict]] = {}
        self.trick_history: List[dict] = []
        self.seat_voids: List[set] = [set(), set(), set(), set()]
        self.call_history: List[dict] = []
        self.public_log: List[dict] = []  # calls, passes and failed throws in the order they happened
        self.buried_record: List[str] = []
        self.initial_hands: List[List[dict]] = [[], [], [], []]
        self.last_trick_winner: Optional[int] = None
        self.last_throw_warning: Optional[dict] = None
        self.throw_fail_pending: Optional[dict] = None
        self._throw_fail_forced_cards: List[SCard] = []
        self.last_result: Optional[dict] = None
        self.last_disconnect_name: Optional[str] = None
        self.seen_action_ids: Dict[str, int] = {}
        self.deal_queue: List[SCard] = []
        self.deal_start_seat: int = 0
        self.deal_cursor: int = 0
        self.deal_total: int = 0
        self._max_call_reached: bool = False
        self.call_deadline_ts: Optional[float] = None
        self.turn_deadline_ts: Optional[float] = None
        self.pending_config: Optional[ShengjiConfig] = None

    def queue_config(self, new_cfg: ShengjiConfig) -> str:
        """Apply immediately if between frames (LOBBY/READY_CHECK), else queue for next frame."""
        if self.phase in (SPhase.LOBBY, SPhase.READY_CHECK):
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

    def _record_action(self, action_id: Optional[str]) -> bool:
        if not action_id:
            return True
        if action_id in self.seen_action_ids:
            return False
        self.seen_action_ids[action_id] = self.state_seq
        if len(self.seen_action_ids) > 2048:
            items = sorted(self.seen_action_ids.items(), key=lambda kv: kv[1])[-1024:]
            self.seen_action_ids = dict(items)
        return True

    def validate_name(self, name: str) -> Optional[int]:
        if not name or not name.strip():
            return 1
        if len(name.encode("utf-8")) > 24:
            return 2
        if "==" in name or "~~" in name:
            return 3
        return None

    def sit_down(self, seat: int, player_id: str, token: str, name: str, avatar: int) -> Tuple[bool, Optional[str]]:
        if not (0 <= seat <= 3) or not (0 <= avatar <= 19):
            return False, "invalid_seat"
        if self.validate_name(name) is not None:
            return False, "invalid_name"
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
        self.seats[seat] = SSeatInfo(
            seat=seat,
            player_id=player_id,
            token=token,
            name=name.strip(),
            avatar=avatar,
        )
        self.last_disconnect_name = None
        if self.is_full() and self.phase == SPhase.LOBBY:
            self.phase = SPhase.READY_CHECK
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
        info = self.seats[seat]
        if info is None:
            return None
        left_name = info.name
        self.last_disconnect_name = left_name
        self.seats[seat] = None
        self.frame_epoch += 1
        self.frame_id += 1
        self.frame_num = 0
        self.team_levels = [2, 2]
        self.dealer = None
        self.match_winner_team = None
        self.last_result = None
        self._clear_frame()
        self._apply_pending_config()
        for s in self.seats:
            if s is not None:
                s.ready = False
        self.phase = SPhase.LOBBY
        self._bump()
        return left_name

    def _clear_frame(self) -> None:
        self.trump_suit = None
        self.call_seat = None
        self.call_strength = 0
        self.call_cards = []
        self.kitty = []
        self.defender_score = 0
        self.defender_point_cards = []
        self.leader = 0
        self.current_turn = 0
        self.turn_seq = 0
        self.current_trick = []
        self.lead_cards = []
        self.last_trick = {}
        self.trick_history: List[dict] = []
        self.seat_voids: List[set] = [set(), set(), set(), set()]
        self.call_history: List[dict] = []
        self.public_log: List[dict] = []  # calls, passes and failed throws in the order they happened
        self.buried_record: List[str] = []
        self.initial_hands: List[List[dict]] = [[], [], [], []]
        self.last_trick_winner = None
        self.last_throw_warning = None
        self.throw_fail_pending = None
        self._throw_fail_forced_cards = []
        self.deal_queue = []
        self.deal_cursor = 0
        self.deal_total = 0
        self._max_call_reached = False
        self.call_deadline_ts = None
        self.turn_deadline_ts = None
        for s in self.seats:
            if s is not None:
                s.hand = []
                s.passed_call = False
                s.auto_play_once = False

    def set_ready(self, seat: int, frame_id: Optional[int] = None, action_id: Optional[str] = None) -> Tuple[bool, Optional[str], bool]:
        if not self._record_action(action_id):
            return True, None, False
        info = self.seats[seat]
        if info is None:
            return False, "not_seated", False
        if self.phase not in (SPhase.LOBBY, SPhase.READY_CHECK, SPhase.MATCH_OVER):
            return False, "wrong_phase", False
        if self.phase == SPhase.MATCH_OVER:
            # Start a fresh match
            self.team_levels = [2, 2]
            self.dealer = None
            self.match_winner_team = None
            self.frame_num = 0
            self.last_result = None
            self.phase = SPhase.READY_CHECK
        if info.ready:
            return True, None, False
        info.ready = True
        self.last_disconnect_name = None
        self._bump()
        if self.is_full() and all(s is not None and s.ready for s in self.seats):
            self._start_deal()
            return True, None, True
        return True, None, False

    def _start_deal(self) -> None:
        self._apply_pending_config()
        self.frame_epoch += 1
        self._clear_frame()
        self.last_result = None
        for s in self.seats:
            assert s is not None
            s.ready = False

        if self.dealer is None:
            self.trump_rank = "2"
            # 1st game: first player to be dealt is random
            self.deal_start_seat = self.rng.randrange(4)
        else:
            self.trump_rank = level_to_rank(self.team_levels[team_of(self.dealer)])
            # Subsequent games: first player to be dealt is the dealer
            self.deal_start_seat = self.dealer

        shoe = build_shengji_shoe(self.config.num_decks, self.rng)
        ks = self.config.kitty_size
        self.kitty = shoe[:ks]
        self.deal_queue = shoe[ks:]
        self.deal_cursor = 0
        self.deal_total = len(self.deal_queue)

        if self.config.deal_card_delay <= 0:
            while self.deal_queue:
                self._pop_one_deal_card()
            self._finish_deal()
        else:
            self.phase = SPhase.DEALING
            self._bump()

    def _pop_one_deal_card(self) -> Optional[Tuple[int, SCard]]:
        if not self.deal_queue:
            return None
        card = self.deal_queue.pop(0)
        seat = (self.deal_start_seat + self.deal_cursor) % 4
        self.deal_cursor += 1
        s = self.seats[seat]
        assert s is not None
        s.hand.append(card)
        s.hand = sort_shengji_hand(s.hand, self.trump_suit, self.trump_rank)
        return seat, card

    def _finish_deal(self) -> None:
        self.deal_queue = []
        if self._max_call_reached:
            self._finalize_calling()
        else:
            self.phase = SPhase.CALLING
            self._bump()

    def deal_one_card(self) -> Tuple[Optional[int], Optional[SCard], bool]:
        """Deal one card during DEALING phase. Returns (seat, card, done)."""
        if self.phase != SPhase.DEALING:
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

    def _log_public(
        self, kind: str, seat: int, cards: Sequence[SCard] = (), strength: int = 0, suit: Optional[str] = None,
    ) -> None:
        self.public_log.append({
            "type": kind, "seat": seat, "aliases": [c.alias for c in cards], "strength": strength, "suit": suit,
            "trick": len(self.trick_history) if self.phase == SPhase.PLAYING else -1,
        })

    def _can_ever_reinforce(self, strength: int, suit: str) -> bool:
        """Whether some hand could raise its own call: single -> pair (2 decks) or small -> big jokers."""
        if self.config.num_decks == 1:
            return (strength, suit) == (2, "NT")
        return strength == 1 or (strength, suit) == (3, "NT")

    def submit_call(
        self,
        seat: int,
        card_ids: Sequence[int],
        frame_id: Optional[int] = None,
        action_id: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], Optional[dict]]:
        """Call/reinforce/counter trump (during DEALING or CALLING) or pass (CALLING only)."""
        if not self._record_action(action_id):
            return True, None, None
        if frame_id is not None and frame_id != self.frame_id:
            return False, "stale_frame", None
        if self.phase not in (SPhase.DEALING, SPhase.CALLING):
            return False, "wrong_phase", None
        info = self.seats[seat]
        if info is None:
            return False, "not_seated", None

        if not card_ids:
            # Pass is only allowed once all cards have been dealt
            if self.phase != SPhase.CALLING:
                return False, "still_dealing", None
            if not info.passed_call:
                self._log_public("PASS", seat)
            info.passed_call = True
            self._bump()
            advanced = False
            redeal = False
            if all(s is not None and s.passed_call for s in self.seats):
                redeal = self._finalize_calling()
                advanced = True
            return True, None, {"action": "PASS", "seat": seat, "advanced": advanced, "redeal": redeal}

        if len(card_ids) != len(set(card_ids)):
            return False, "invalid_call", None
        hand_map = {c.card_id: c for c in info.hand}
        chosen = []
        for cid in card_ids:
            if cid not in hand_map:
                return False, "card_not_in_hand", None
            chosen.append(hand_map[cid])

        res = call_strength([c.alias for c in chosen], self.trump_rank, self.config.num_decks)
        if res is None:
            return False, "invalid_call", None
        strength, suit = res

        if self.call_seat is not None:
            if self.call_seat == seat:
                # Self-reinforce: must upgrade strength in same suit (or NT)
                if not (strength > self.call_strength and suit == self.trump_suit):
                    return False, "cannot_reinforce", None
            else:
                # Counter: must be strictly stronger
                if strength <= self.call_strength:
                    return False, "call_too_weak", None

        self.call_seat = seat
        self.call_strength = strength
        self.trump_suit = suit
        self.call_cards = [c.to_dict() for c in chosen]
        self.call_history.append({
            "seat": seat,
            "suit": suit,
            "strength": strength,
            "aliases": [c.alias for c in chosen],
        })
        self._log_public("CALL", seat, chosen, strength, suit)
        # Reset everyone else's pass flag so they can counter!
        for s in self.seats:
            assert s is not None
            s.passed_call = False
            s.hand = sort_shengji_hand(s.hand, self.trump_suit, self.trump_rank)
        # Nobody has to wait for a caller who has nothing left to do. Decided from public facts only:
        # a small-joker caller stays on the clock, since not waiting would reveal who lacks big jokers.
        info.passed_call = not self._can_ever_reinforce(strength, suit)

        # If max possible strength reached (pair of Big Jokers in 2-deck, single Big Joker in 1-deck)
        max_strength = 4 if self.config.num_decks == 2 else 3
        advanced = False
        if strength >= max_strength:
            if self.phase == SPhase.DEALING:
                # Remember max call; finish dealing cards before handing kitty to dealer
                self._max_call_reached = True
                self._bump()
            else:
                self._finalize_calling()
                advanced = True
        else:
            self._bump()

        return True, None, {
            "action": "CALL",
            "seat": seat,
            "suit": suit,
            "strength": strength,
            "cards": self.call_cards,
            "advanced": advanced,
            "redeal": False,
        }

    def expire_calling(self) -> dict:
        """Timeout handler: treat all unpassed players as passed and finalize calling."""
        if self.phase != SPhase.CALLING:
            return {"redeal": False, "advanced": False}
        for s in self.seats:
            if s is not None:
                if not s.passed_call:
                    self._log_public("PASS", s.seat)
                s.passed_call = True
        redeal = self._finalize_calling()
        return {"redeal": redeal, "advanced": True}

    def _finalize_calling(self) -> bool:
        """Finalize calling phase. Returns True if Game 1 all-pass triggered a redeal."""
        self.call_deadline_ts = None
        if self.call_seat is None:
            if self.dealer is None:
                # Game 1: nobody called -> redeal!
                self._start_deal()
                return True
            # Game 2+: nobody called -> play No Trump (无主)!
            self.trump_suit = "NT"
            self.call_cards = []
        elif self.dealer is None:
            self.dealer = self.call_seat

        dealer_info = self.seats[self.dealer]
        assert dealer_info is not None
        dealer_info.hand = sort_shengji_hand(dealer_info.hand + self.kitty, self.trump_suit, self.trump_rank)
        for s in self.seats:
            assert s is not None
            s.hand = sort_shengji_hand(s.hand, self.trump_suit, self.trump_rank)
        self.phase = SPhase.BURYING
        self._bump()
        return False

    def submit_bury(
        self,
        seat: int,
        card_ids: Sequence[int],
        frame_id: Optional[int] = None,
        action_id: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        if not self._record_action(action_id):
            return True, None
        if frame_id is not None and frame_id != self.frame_id:
            return False, "stale_frame"
        if self.phase != SPhase.BURYING:
            return False, "wrong_phase"
        if seat != self.dealer:
            return False, "not_dealer"
        if len(card_ids) != self.config.kitty_size or len(set(card_ids)) != self.config.kitty_size:
            return False, "invalid_kitty_count"
        info = self.seats[seat]
        assert info is not None
        hand_map = {c.card_id: c for c in info.hand}
        buried: List[SCard] = []
        for cid in card_ids:
            if cid not in hand_map:
                return False, "card_not_in_hand"
            buried.append(hand_map[cid])
        buried_ids = {c.card_id for c in buried}
        self.kitty = buried
        self.buried_record = [c.alias for c in buried]
        info.hand = sort_shengji_hand([c for c in info.hand if c.card_id not in buried_ids], self.trump_suit, self.trump_rank)
        # Snapshot exact 4-seat starting playing hands (4x25 + 8 kitty = 108) for end-of-frame reveal
        self.initial_hands = [
            [c.to_dict() for c in (s.hand if s is not None else [])]
            for s in self.seats
        ]

        self.leader = self.dealer
        self.current_turn = self.dealer
        self.current_trick = []
        self.lead_cards = []
        self.turn_seq += 1
        self.phase = SPhase.PLAYING
        self._bump()
        return True, None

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
        if not self._record_action(action_id):
            return True, None, None
        if frame_id is not None and frame_id != self.frame_id:
            return False, "stale_frame", None
        if self.phase != SPhase.PLAYING:
            return False, "wrong_phase", None
        if turn_seq is not None and turn_seq != self.turn_seq:
            return False, "stale_turn", None
        if seat != self.current_turn:
            return False, "not_your_turn", None
        info = self.seats[seat]
        if info is None:
            return False, "not_seated", None
        if not card_ids or len(card_ids) != len(set(card_ids)):
            return False, "invalid_play", None

        hand_map = {c.card_id: c for c in info.hand}
        drawn: List[SCard] = []
        for cid in card_ids:
            if cid not in hand_map:
                return False, "card_not_in_hand", None
            drawn.append(hand_map[cid])

        is_lead = len(self.current_trick) == 0
        throw_failed = False
        self.last_throw_warning = None

        if is_lead:
            if not is_single_suit(drawn, self.trump_suit, self.trump_rank):
                return False, "throw_mixed_suit", None
            lead_suit = effective_suit(drawn[0], self.trump_suit, self.trump_rank)
            comps = decompose_same_suit(drawn, self.trump_suit, self.trump_rank)
            if len(comps) >= 2:
                # Throw validation against all opponents' hands
                hands = [s.hand if s is not None else [] for s in self.seats]
                beaten_comp, failed_ids = check_throw_beaten_details(
                    seat, comps, lead_suit, hands, self.trump_suit, self.trump_rank
                )
                if beaten_comp is not None:
                    self._log_public("FAILED_THROW", seat, drawn)
                    attempted_sorted = sort_shengji_hand(drawn, self.trump_suit, self.trump_rank)
                    forced_sorted = sort_shengji_hand(beaten_comp.cards, self.trump_suit, self.trump_rank)
                    self.last_throw_warning = {
                        "seat": seat,
                        "forced": [c.to_dict() for c in forced_sorted],
                    }
                    # If delays are configured (production), pause in THROW_FAILED so clients see
                    # the failed throw for 3s (with pale-red filter) then clear for 0.5s before auto-play.
                    if self.config.throw_fail_show_delay > 0 or self.config.throw_fail_clear_delay > 0:
                        self._throw_fail_forced_cards = forced_sorted
                        self.throw_fail_pending = {
                            "seat": seat,
                            "attempted": [c.to_dict() for c in attempted_sorted],
                            "failedCardIds": failed_ids,
                            "forced": [c.to_dict() for c in forced_sorted],
                            "stage": "SHOWING",
                        }
                        self.phase = SPhase.THROW_FAILED
                        self._bump()
                        return True, None, {
                            "seat": seat,
                            "isLead": True,
                            "cards": [c.to_dict() for c in attempted_sorted],
                            "failedCardIds": failed_ids,
                            "throwFailed": True,
                            "throwPending": True,
                            "trickComplete": False,
                        }
                    drawn = forced_sorted
                    throw_failed = True
            drawn = sort_shengji_hand(drawn, self.trump_suit, self.trump_rank)
            self.lead_cards = list(drawn)
        else:
            err = validate_shengji_follow(info.hand, drawn, self.lead_cards, self.trump_suit, self.trump_rank)
            if err is not None:
                return False, err, None
            drawn = sort_shengji_hand(drawn, self.trump_suit, self.trump_rank)

        if not is_auto:
            info.timeout_streak = 0
        drawn_ids = {c.card_id for c in drawn}
        info.hand = [c for c in info.hand if c.card_id not in drawn_ids]
        self.current_trick.append((seat, drawn))
        self.turn_seq += 1

        trick_complete = len(self.current_trick) == 4
        if trick_complete:
            self.phase = SPhase.ROUND_END
        else:
            self.current_turn = (self.current_turn + 1) % 4

        self._bump()
        return True, None, {
            "seat": seat,
            "isLead": is_lead,
            "cards": [c.to_dict() for c in drawn],
            "throwFailed": throw_failed,
            "throwPending": False,
            "trickComplete": trick_complete,
        }

    def clear_failed_throw(self) -> None:
        """Transition THROW_FAILED from SHOWING (3s) to CLEARED (0.5s)."""
        if self.phase != SPhase.THROW_FAILED or self.throw_fail_pending is None:
            return
        self.throw_fail_pending = dict(self.throw_fail_pending)
        self.throw_fail_pending["stage"] = "CLEARED"
        self._bump()

    def commit_failed_throw(self) -> Optional[dict]:
        """Force-play the smallest beaten component after the 0.5s clear pause."""
        if self.phase != SPhase.THROW_FAILED or self.throw_fail_pending is None:
            return None
        seat = self.throw_fail_pending["seat"]
        drawn = list(self._throw_fail_forced_cards)
        info = self.seats[seat]
        assert info is not None
        drawn_ids = {c.card_id for c in drawn}
        info.hand = [c for c in info.hand if c.card_id not in drawn_ids]
        self.lead_cards = list(drawn)
        self.current_trick.append((seat, drawn))
        self.turn_seq += 1
        self.current_turn = (seat + 1) % 4
        self.throw_fail_pending = None
        self._throw_fail_forced_cards = []
        self.phase = SPhase.PLAYING
        self._bump()
        return {
            "seat": seat,
            "isLead": True,
            "cards": [c.to_dict() for c in drawn],
            "throwFailed": False,
            "throwPending": False,
            "trickComplete": False,
        }

    def resolve_trick(self) -> dict:
        assert self.phase == SPhase.ROUND_END
        assert len(self.current_trick) == 4
        assert self.dealer is not None

        winner = resolve_shengji_trick(self.current_trick, self.trump_suit, self.trump_rank)
        led_cards = list(self.current_trick[0][1])

        pts = sum(c.points for _, cards in self.current_trick for c in cards)
        dealer_team = team_of(self.dealer)
        if team_of(winner) != dealer_team:
            self.defender_score += pts
            pt_cards = [c for _, cards in self.current_trick for c in cards if c.points > 0]
            if pt_cards:
                self.defender_point_cards.extend(pt_cards)
                # Keep ordered K -> 10 -> 5 for easy scanning in the score bar
                pt_rank_order = {"K": 0, "T": 1, "5": 2}
                self.defender_point_cards.sort(
                    key=lambda c: (pt_rank_order.get(c.rank, 9), SUIT_ORDER.get(c.suit, 9), c.card_id)
                )

        lead_suit = effective_suit(self.lead_cards[0], self.trump_suit, self.trump_rank) if self.lead_cards else None
        trick_plays_rec: List[dict] = []
        for s, cards in self.current_trick:
            trick_plays_rec.append({"seat": s, "cards": [c.alias for c in cards]})
            if lead_suit and any(effective_suit(c, self.trump_suit, self.trump_rank) != lead_suit for c in cards):
                self.seat_voids[s].add(lead_suit)
        self.trick_history.append({
            "leader": self.leader,
            "winner": winner,
            "leadSuit": lead_suit,
            "plays": trick_plays_rec,
        })

        self.last_trick = {str(s): [c.to_dict() for c in cards] for s, cards in self.current_trick}
        self.last_trick_winner = winner
        self.current_trick = []
        self.lead_cards = []
        self.leader = winner
        self.current_turn = winner
        self.turn_seq += 1

        all_empty = all(s is not None and len(s.hand) == 0 for s in self.seats)
        if all_empty:
            kitty_pts = sum(c.points for c in self.kitty)
            koudi = team_of(winner) != dealer_team
            k_mult = 0
            kitty_bonus = 0
            if koudi:
                k_mult = kitty_multiplier(led_cards, self.trump_suit, self.trump_rank)
                kitty_bonus = kitty_pts * k_mult
                self.defender_score += kitty_bonus
            self._finish_frame_data = {
                "kittyPts": kitty_pts,
                "koudi": koudi,
                "kittyMult": k_mult,
                "kittyBonus": kitty_bonus,
                "winner": winner,
            }
            self.phase = SPhase.FRAME_END
        else:
            self.phase = SPhase.PLAYING

        self._bump()
        return {"winner": winner, "points": pts, "frameDone": all_empty}

    def finish_frame(self) -> dict:
        assert self.phase == SPhase.FRAME_END
        assert self.dealer is not None

        dealer_team = team_of(self.dealer)
        def_team = 1 - dealer_team
        score = self.defender_score
        thresh = self.config.score_threshold
        step = self.config.score_step
        fd = getattr(self, "_finish_frame_data", {"kittyPts": 0, "koudi": False, "kittyMult": 0, "kittyBonus": 0})

        if score == 0:
            up_team = dealer_team
            delta = 3
            next_dealer = (self.dealer + 2) % 4
            took_bank = False
        elif score < step:
            up_team = dealer_team
            delta = 2
            next_dealer = (self.dealer + 2) % 4
            took_bank = False
        elif score < thresh:
            up_team = dealer_team
            delta = 1
            next_dealer = (self.dealer + 2) % 4
            took_bank = False
        else:
            up_team = def_team
            delta = (score - thresh) // step
            next_dealer = (self.dealer + 1) % 4
            took_bank = True

        old_levels = list(self.team_levels)
        old_laps = [level_to_laps(l) for l in old_levels]
        play_score = score - fd["kittyBonus"]
        self.team_levels[up_team] += delta
        new_laps = [level_to_laps(l) for l in self.team_levels]
        result = {
            "defenderTeam": def_team,
            "dealerTeam": dealer_team,
            "defenderScore": score,
            "playScore": play_score,
            "upgradingTeam": up_team,
            "levelDelta": delta,
            "tookBank": took_bank,
            "kittyPts": fd["kittyPts"],
            "koudi": fd["koudi"],
            "kittyMult": fd["kittyMult"],
            "kittyBonus": fd["kittyBonus"],
            "kitty": [c.to_dict() for c in self.kitty],
            "initialHands": [list(h) for h in self.initial_hands],
            "trumpSuit": self.trump_suit,
            "trumpRank": self.trump_rank,
            "defenderPointCards": [c.to_dict() for c in self.defender_point_cards],
            "kittyPointCards": [c.to_dict() for c in self.kitty if c.points > 0],
            "oldTeamLevels": old_levels,
            "oldTeamLevelRanks": [level_to_rank(l) for l in old_levels],
            "oldTeamLaps": old_laps,
            "teamLevels": list(self.team_levels),
            "newTeamLevelRanks": [level_to_rank(l) for l in self.team_levels],
            "teamLaps": new_laps,
        }
        self.last_result = result
        self.dealer = next_dealer
        self.frame_num += 1
        self.frame_id += 1
        for s in self.seats:
            if s is not None:
                s.ready = False
                s.auto_play_once = False

        # After passing A, levels wrap back to 2 and increment completed laps (圈数); match continues!
        self.match_winner_team = None
        self.phase = SPhase.READY_CHECK
        self._apply_pending_config()

        self._bump()
        return result

    def current_trick_winner(self) -> Optional[int]:
        if not self.current_trick:
            return None
        return resolve_shengji_trick(self.current_trick, self.trump_suit, self.trump_rank)

    def snapshot_for_seat(self, viewer_seat: Optional[int], reveal_all: bool = False) -> dict:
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
                    "team": team_of(s.seat),
                    "connected": s.connected,
                    "ready": s.ready,
                    "handCount": len(s.hand),
                    "passedCall": s.passed_call,
                    "autoPlay": s.auto_play,
                    "autoPlayOnce": s.auto_play_once,
                    "autoPlayMode": "always" if s.auto_play else ("once" if s.auto_play_once else "off"),
                    "timeoutStreak": s.timeout_streak,
                }
                if reveal_all:
                    seat_dict["hand"] = [c.to_dict() for c in s.hand]
                seats_out.append(seat_dict)

        my_hand = []
        if viewer_seat is not None and self.seats[viewer_seat] is not None:
            me = self.seats[viewer_seat]
            assert me is not None
            my_hand = [c.to_dict() for c in me.hand]

        # Reveal kitty to dealer during BURYING and playing phases, or to everyone after frame ends
        kitty_out = None
        if (
            viewer_seat is not None
            and viewer_seat == self.dealer
            and self.phase in (SPhase.BURYING, SPhase.PLAYING, SPhase.THROW_FAILED, SPhase.ROUND_END, SPhase.FRAME_END)
        ):
            kitty_out = [c.to_dict() for c in self.kitty]
        elif self.last_result is not None and self.phase in (SPhase.READY_CHECK, SPhase.MATCH_OVER):
            kitty_out = self.last_result.get("kitty")

        return {
            "type": "SYNC",
            "gameType": "shengji",
            "stateSeq": self.state_seq,
            "frameId": self.frame_id,
            "frameNum": self.frame_num,
            "turnSeq": self.turn_seq,
            "phase": self.phase.value,
            "config": self.config.to_dict(),
            "yourSeat": viewer_seat,
            "seats": seats_out,
            "myHand": my_hand,
            "dealer": self.dealer,
            "teamLevels": list(self.team_levels),
            "teamLevelRanks": [level_to_rank(l) for l in self.team_levels],
            "teamLaps": [level_to_laps(l) for l in self.team_levels],
            "matchWinnerTeam": self.match_winner_team,
            "trumpRank": self.trump_rank,
            "trumpSuit": self.trump_suit,
            "callSeat": self.call_seat,
            "callStrength": self.call_strength,
            "callCards": list(self.call_cards),
            "kittySize": self.config.kitty_size,
            "kitty": kitty_out,
            "defenderScore": self.defender_score,
            "defenderPointCards": [c.to_dict() for c in self.defender_point_cards],
            "leader": self.leader,
            "currentTurn": self.current_turn,
            "currentTrick": [{"seat": s, "cards": [c.to_dict() for c in cards]} for s, cards in self.current_trick],
            "currentTrickWinner": self.current_trick_winner(),
            "leadCards": [c.to_dict() for c in self.lead_cards],
            "lastTrick": dict(self.last_trick),
            "lastTrickWinner": self.last_trick_winner,
            "lastThrowWarning": self.last_throw_warning,
            "throwFailPending": self.throw_fail_pending,
            "lastResult": self.last_result,
            "lastDisconnectName": self.last_disconnect_name,
            "dealStartSeat": self.deal_start_seat,
            "dealProgress": self.deal_cursor,
            "dealTotal": self.deal_total,
            "callDeadlineTs": self.call_deadline_ts,
            "turnDeadlineTs": self.turn_deadline_ts,
            "pendingConfig": self.pending_config.to_dict() if self.pending_config else None,
            **(
                {
                    "godMode": True,
                    "godKitty": [c.to_dict() for c in self.kitty],
                }
                if reveal_all
                else {}
            ),
        }
