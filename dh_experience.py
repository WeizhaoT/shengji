"""Rules of experience for DoubleHearts, used by dh_ai_v4.py: how many points to take off a play that breaks one.

The rules came from recorded games of people. In 848 positions where the search broke one, dealing the unseen cards again and
playing every deal to the end with complete AIs showed that such a play brings about 10 points less than the search expects
(25 when hearts could have been ducked). Two rules turned out to be wrong and are not here: never lead K/A of spades while the
pig is out, and never give the sheep to somebody's higher diamond.

A rule counts only where the seat can both keep and break it. Everything is read from the seat's own hand, the table and the
cards played.
"""
from __future__ import annotations

from typing import Callable, Iterable, List, Optional

RANKS = "23456789TJQKA"
PIG, SHEEP, DOUBLER = "QS", "JD", "TC"
USUAL, HEARTS, LAST_CHANCE, THROW_SHEEP = 22.0, 35.0, 35.0, 10.0  # points


def _rank(card: str) -> int:
    return RANKS.index(card[0])


def _held_by_others(room, seat: int, card: str) -> int:
    n = room.config.num_decks - sum(c.alias[:2] == card for c in room.seats[seat].hand)
    n -= sum(a[:2] == card for t in room.trick_history for p in t["plays"] for a in p["cards"])
    return n - sum(c.alias[:2] == card for _, cards in room.current_trick for c in cards)


def penalties(room, seat: int, plays: list) -> List[float]:
    """Points to take off each play (plays: every legal one, of one or two cards)."""
    names, off = [[c.alias[:2] for c in p] for p in plays], [0.0] * len(plays)
    if len(plays) < 2 or len(names[0]) > 2:
        return off

    def rule(points: float, keeps: Callable[[List[str]], bool], among: Optional[Iterable[int]] = None):
        scope = list(range(len(names)) if among is None else among)
        breaking = [k for k in scope if not keeps(names[k])]
        if len(breaking) < len(scope):
            for k in breaking:
                off[k] += points

    hand = [c.alias[:2] for c in room.seats[seat].hand]
    table = [[c.alias[:2] for c in cards] for _, cards in room.current_trick]
    pig_out, sheep_out = _held_by_others(room, seat, PIG), _held_by_others(room, seat, SHEEP)
    if not table:
        if sheep_out:  # do not lead Q/K/A of diamonds into a sheep
            rule(USUAL, lambda p: not (p[0][1] == "D" and _rank(p[0]) > 9))
        if PIG in hand:  # do not lead the own pig
            rule(USUAL, lambda p: p[0] != PIG)
        return off
    led, place = table[0][0][1], len(table)
    if len(table[0]) == 2:
        if SHEEP in hand and led != "D":
            rule(THROW_SHEEP, lambda p: SHEEP not in p)
        if PIG in hand and led != "S":
            rule(USUAL, lambda p: PIG in p)
        return off
    if not any(c[1] == led for c in hand):  # free to throw anything
        hearts = [_rank(c) for c in hand if c[1] == "H"]
        if SHEEP in hand:
            rule(THROW_SHEEP, lambda p: p[0] != SHEEP)
        if PIG in hand:
            rule(USUAL, lambda p: p[0] == PIG)
        elif hearts and max(hearts) > 2:  # the highest heart or the doubler goes first
            rule(USUAL, lambda p: p[0] == DOUBLER or (p[0][1] == "H" and _rank(p[0]) == max(hearts)))
        return off

    best = max(_rank(p[0]) for p in table if p[0][1] == led)

    def wins(p):
        return p[0][1] == led and _rank(p[0]) > best

    def highest(among):
        if len(among) > 1:
            top = max(_rank(names[k][0]) for k in among)
            rule(USUAL, lambda p: _rank(p[0]) == top, among)

    can_duck = any(not wins(p) for p in names)
    plain = [k for k, p in enumerate(names) if p[0] not in (PIG, SHEEP, DOUBLER)]
    on_table = [c for p in table for c in p]
    if led == "D":
        if SHEEP not in on_table and sheep_out:
            if place == 2 and best > 9:  # somebody has played Q/K/A: the fourth seat will not give the sheep, so nothing to beat
                rule(USUAL, lambda p: not wins(p) or p[0] == SHEEP)
            if place in (1, 2) and best <= 9:
                rule(USUAL, lambda p: _rank(p[0]) <= 9)
        if place == 3 and SHEEP in on_table:
            rule(USUAL, wins)
    elif led == "S":
        if place in (1, 2) and pig_out and best < 10:
            rule(USUAL, lambda p: _rank(p[0]) <= 10)
        if PIG in hand and best > 10:
            rule(USUAL, lambda p: p[0] == PIG)
        if place == 3 and PIG in on_table:
            rule(USUAL, lambda p: not wins(p))
    elif led == "H":
        rule(HEARTS, lambda p: not wins(p))
    if led in "SH" and can_duck and not (led == "S" and PIG in hand and best > 10):  # duck with the highest card that ducks
        highest([k for k in plain if not wins(names[k])])
    if led != "D" and place == 3 and not can_duck:  # the trick is ours anyway: win it with the highest card
        highest(plain)
    if led == "C" and DOUBLER in hand and best > 8:
        rule(LAST_CHANCE, lambda p: p[0] == DOUBLER)
    return off
