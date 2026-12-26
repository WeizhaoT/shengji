"""Sample hidden hands under public card-count, suit and pair constraints.

For each subset of the three hidden seats and the kitty, reserve enough
slots for all the unseen cards that *must* go there. Assign both copies of
an alias together, so an observed failure to follow a pair can limit that
seat to one copy. The small number of destinations makes these matching
constraints cheap to check. A separate check handles dependencies between
different ranks when a player previously failed to follow a tractor.
"""
from __future__ import annotations

from collections import Counter
from itertools import product
import random
from typing import Any, Dict, List, Tuple

import shengji_ai as legacy
from shengji_ai import FCard, _card_meta_table, _weighted_pick_index
from shengji_engine import (
    BIG_JOKER, SMALL_JOKER, SCard, ShengjiRoom, decompose_same_suit,
    extract_tractor_orders,
)

_KITTY = 4
_OMITTED = 5


def _build_belief_context(room: ShengjiRoom, my_seat: int, meta: dict) -> Dict[str, Any]:
    # Reuse the public history analysis, never the legacy greedy allocation.
    ctx = legacy._build_belief_context(room, my_seat, meta)
    pool = legacy._sj_unseen_pool(room, my_seat)
    played = [Counter() for _ in range(4)]
    missed_tractors = []
    no_pairs = [set() for _ in range(4)]
    excluded = [set() for _ in range(4)]
    tricks = [t["plays"] for t in room.trick_history]
    if room.current_trick:
        tricks.append([{"seat": s, "cards": [c.alias for c in cs]}
                       for s, cs in room.current_trick])
    for trick in tricks:
        lead = trick[0]["cards"]
        suit = meta[lead[0]][0]
        need = sum(n // 2 for n in Counter(lead).values())
        length = 0
        if need >= 2:
            components = decompose_same_suit(
                [SCard(i, a) for i, a in enumerate(lead)], ctx["ts"], ctx["tr"])
            length = max((c.length for c in components if c.kind == "tractor"), default=0)
        for i, play in enumerate(trick):
            s, cards = play["seat"], play["cards"]
            if (length and i and s != my_seat and all(meta[a][0] == suit for a in cards)
                    and not extract_tractor_orders([SCard(j, a) for j, a in enumerate(cards)],
                                                   ctx["ts"], ctx["tr"], length)):
                # A hand containing a tractor of the required length would
                # have had to show one. Save the number played BEFORE this
                # trick, so later plays can be put back into that hand.
                missed_tractors.append((s, suit, length, played[s].copy()))
            played[s].update(cards)
            if i and any(meta[a][0] != suit for a in cards):
                ctx["hard_voids"][s].add(suit)
            elif i and need and sum(n // 2 for n in Counter(cards).values()) < need:
                # This player had to supply every available pair. Even the
                # singles shown here cannot have a second copy left in hand.
                no_pairs[s].add(suit)
            excluded[s].update(a for a in cards if meta[a][0] in no_pairs[s])

    # A reinforced call reuses the first revealed card. Keep only the maximum
    # copy count shown at once, minus any copies seen played by that seat.
    revealed = [Counter() for _ in range(4)]
    for call in room.call_history:
        revealed[call["seat"]] |= Counter(call["aliases"])
    fixed = {s: [] for s in range(4)}
    dealer_calls = Counter()
    for s in ctx["others"]:
        outstanding = revealed[s] - played[s]
        if s == room.dealer:
            # Even a shown card may legally be in the hidden kitty.
            dealer_calls = outstanding
        else:
            fixed[s] = list(outstanding.elements())
            for a, count in outstanding.items():
                if count > pool.get(a, 0):
                    raise ValueError("Declared cards conflict with known cards")
                pool[a] -= count

    checks = []
    blocked_pairs = [set() for _ in range(4)]
    for s, suit, length, before in missed_tractors:
        known = [a for a in (played[s] - before).elements() if meta[a][0] == suit]
        cards = [SCard(i, a) for i, a in enumerate(known)]
        checks.append((s, suit, length, cards))
        # If one more pair would complete an obligatory run, rule it out
        # during allocation. The final check covers runs of several new pairs.
        for a, count in pool.items():
            if meta[a][0] != suit or not (count or a in fixed[s]):
                continue
            possible = cards + [SCard(-1, a), SCard(-2, a)]
            if extract_tractor_orders(possible, ctx["ts"], ctx["tr"], length):
                if a in known:
                    excluded[s].add(a)
                else:
                    blocked_pairs[s].add(a)
    ctx.update(
        fixed=fixed, rem_aliases=[a for a, n in pool.items() for _ in range(n)],
        no_pairs=no_pairs, excluded=excluded, dealer=room.dealer, dealer_calls=dealer_calls,
        tractor_checks=checks, blocked_pairs=blocked_pairs,
    )
    ctx["allocation"] = _allocation_plan(ctx)
    ctx["dealer_void_plans"] = _build_dealer_void_plans(ctx, played)
    return ctx


def _build_dealer_void_plans(ctx: dict, played: List[Counter]) -> List[Tuple[float, tuple]]:
    """Precompute feasible hidden dealer-void bury hypotheses (calibrated to logs & sims).

    Real logs (39 frames): 59% of dealer hands void >=1 side suit (18.6%/suit; 36.4% when opp holds 8+).
    Simulated v5 (400 hands): 74.5% void >=1 side suit (22.9%/suit; 38.3% when opp holds 8+).
    """
    dealer = ctx.get("dealer")
    if (
        dealer is None
        or ctx.get("my_seat") == dealer
        or not ctx.get("hide_kitty")
        or ctx.get("kitty_need", 0) <= 0
        or ctx.get("partial")
    ):
        return []
    # Count how many cards of each non-trump suit dealer has already shown publicly
    d_played_suit: Dict[int, int] = {}
    for a, cnt in played[dealer].items():
        es = ctx["meta"][a][0]
        if es != 0:
            d_played_suit[es] = d_played_suit.get(es, 0) + cnt
    fixed_d_suits = {ctx["meta"][a][0] for a in ctx["fixed"].get(dealer, ())}
    # If dealer already revealed a known side void in play, no need to boost a second hidden void
    if any(es != 0 for es in ctx["hard_voids"][dealer]):
        return []

    unseen_by_suit: Dict[int, int] = {}
    for a in ctx["rem_aliases"]:
        es = ctx["meta"][a][0]
        if es != 0:
            unseen_by_suit[es] = unseen_by_suit.get(es, 0) + 1

    # Also collect non-trump suit indices present in meta (3 in suit trump, 4 in NT)
    side_suits = sorted({es for es, _, _ in ctx["meta"].values() if es != 0})
    eligible: List[Tuple[int, float, tuple]] = []
    for es in side_suits:
        if es in fixed_d_suits or d_played_suit.get(es, 0) > 0:
            continue
        if es in ctx["hard_voids"][dealer]:
            continue
        try:
            plan = _allocation_plan(ctx, extra_dealer_void=es)
        except ValueError:
            continue
        # Shorter unseen count => defender holds more => sharply higher odds dealer had 0-4 and buried void!
        u_s = unseen_by_suit.get(es, 0)
        w = 1.0 / ((u_s + 1.0) ** 3.0)
        eligible.append((es, w, plan))

    if not eligible:
        return []
    # Calibrated total hidden-void probability (~0.64 when 3 side suits untested, ~0.68 for NT)
    total_void_p = min(0.68, 0.24 * len(eligible))
    w_sum = sum(w for _, w, _ in eligible)
    if w_sum <= 0:
        return []
    return [(total_void_p * (w / w_sum), plan) for _, w, plan in eligible]


def _weight(ctx: dict, alias: str, dest: int, extra_dealer_void: Optional[int] = None) -> float:
    """Soft tendencies only affect the relative weights of feasible deals."""
    suit, rank, points = ctx["meta"][alias]
    if dest == _OMITTED:
        return 1.0
    if dest == _KITTY:
        if suit == 0:
            return 0.06
        if alias[0] == "A":
            return 0.25
        base_k = 0.65 if points else (4.6 if rank <= 5 else 2.1)
        if extra_dealer_void is not None and suit == extra_dealer_void:
            return base_k * 2.2
        return base_k
    if suit == 0:
        weight = 1.55 if dest in ctx["called_seats"] else 1.0
        if dest in ctx.get("ruffed_seats", ()):
            weight *= 1.45
        if dest in ctx["short_trump_seats"]:
            weight *= 0.25
        return weight
    if alias[0] == "A" and dest == ctx["partner"] and ctx["signals"].get(alias[1], 0) < 0:
        return 0.1
    return 1.0


def _allocation_plan(ctx: dict, extra_dealer_void: Optional[int] = None):
    sizes = ctx["target_sizes"]
    fixed = ctx["fixed"]
    no_pairs = ctx.get("no_pairs", [set() for _ in range(4)])
    blocked_pairs = ctx.get("blocked_pairs", [set() for _ in range(4)])
    excluded = ctx.get("excluded", [set() for _ in range(4)])
    remaining = Counter(ctx["rem_aliases"])
    calls = ctx.get("dealer_calls", Counter())
    if calls - remaining:
        raise ValueError("Dealer's declarations conflict with known cards")
    dealer = ctx.get("dealer")
    capacity = [0] * 6
    for s in ctx["others"]:
        capacity[s] = sizes[s] - len(fixed[s])
        for a, n in Counter(fixed[s]).items():
            suit = ctx["meta"][a][0]
            if (suit in ctx["hard_voids"][s]
                    or (extra_dealer_void is not None and s == dealer and suit == extra_dealer_void)
                    or a in excluded[s]
                    or (n > 1 and (suit in no_pairs[s] or a in blocked_pairs[s]))):
                raise ValueError("Declared cards conflict with public follow history")
    capacity[_KITTY] = ctx["kitty_need"]
    # Some offline scenarios contain only a fragment of the trick history.
    # Reserve a separate sink for omitted cards; never overflow a real hand.
    capacity[_OMITTED] = len(ctx["rem_aliases"]) - sum(capacity)
    if min(capacity) < 0:
        raise ValueError("Not enough cards or slots for all known holdings")
    ctx["partial"] = bool(capacity[_OMITTED])
    dests = [i for i, n in enumerate(capacity) if n]
    subsets = [tuple(d for i, d in enumerate(dests) if mask & (1 << i))
               for mask in range(1, (1 << len(dests)) - 1)]
    slack = [sum(capacity[d] for d in subset) for subset in subsets]
    groups = []
    for a, count in remaining.items():
        suit = ctx["meta"][a][0]
        eligible = [d for d in dests if d >= _KITTY or (
            suit not in ctx["hard_voids"][d]
            and not (extra_dealer_void is not None and d == dealer and suit == extra_dealer_void)
            and a not in excluded[d]
            and not ((suit in no_pairs[d] or a in blocked_pairs[d]) and a in fixed[d]))]
        # The game has at most two copies of any alias. A shown dealer
        # card has to be in the dealer's hand or the kitty.
        shown = [d for d in eligible if d in (ctx.get("dealer"), _KITTY)]
        choices = [shown] * calls[a] + [eligible] * (count - calls[a])
        options = Counter()
        for assignment in product(*choices):
            d = assignment[0]
            if (count == 2 and d == assignment[1] and d < _KITTY
                    and (suit in no_pairs[d] or a in blocked_pairs[d])):
                continue
            options[tuple(sorted(assignment))] += 1
        if not options:
            raise ValueError(f"No eligible destination for {a}")

        # Hall's capacity condition. For each destination subset every alias
        # consumes a guaranteed minimum number of slots. A choice can spend
        # only slack above those minima. All masks are precomputed per turn.
        costs = [[sum(d in sub for d in option) for sub in subsets] for option in options]
        minima = [min(column) for column in zip(*costs)]
        slack = [n - m for n, m in zip(slack, minima)]
        rows = []
        for (option, multiplicity), costs_here in zip(options.items(), costs):
            extra = [(i, n - minima[i]) for i, n in enumerate(costs_here) if n > minima[i]]
            w = float(multiplicity)
            for d in option:
                w *= _weight(ctx, a, d, extra_dealer_void=extra_dealer_void)
            if (count == 2 and option[0] == option[1] and option[0] < _KITTY
                    and (a in (BIG_JOKER, SMALL_JOKER) or a[0] == ctx.get("tr"))
                    and option[0] not in ctx["called_seats"]):
                w *= 0.55
            rows.append((option, w, extra))
        signal = ctx["signals"].get(a[1], 0) if a[0] == "A" and suit else 0
        groups.append((a, rows, signal))
    if any(n < 0 for n in slack):
        raise ValueError("Inconsistent public hand constraints")
    return capacity, slack, groups


def _pick_plan(ctx: dict, rng: random.Random):
    vplans = ctx.get("dealer_void_plans")
    if vplans:
        r = rng.random()
        acc = 0.0
        for p, plan in vplans:
            acc += p
            if r < acc:
                return plan
    return ctx.get("allocation")


def _sample_world_bayesian(ctx: dict, rng: random.Random) -> Tuple[List[List[FCard]], List[FCard]]:
    checks = ctx.get("tractor_checks", ())
    if not checks:
        try:
            return _allocate(ctx, rng, plan=_pick_plan(ctx, rng))
        except ValueError:
            return _allocate(ctx, rng, plan=ctx.get("allocation"))
    for _ in range(12):
        plan = _pick_plan(ctx, rng)
        try:
            hands, kitty = _allocate(ctx, rng, plan=plan)
        except ValueError:
            hands, kitty = _allocate(ctx, rng, plan=ctx.get("allocation"))
        for seat, suit, length, known in checks:
            holding = known + [SCard(c[0], c[4]) for c in hands[seat] if c[1] == suit]
            if extract_tractor_orders(holding, ctx["ts"], ctx["tr"], length):
                break
        else:
            return hands, kitty
    raise ValueError("No sampled holding consistent with tractor history")


def _allocate(ctx: dict, rng: random.Random, plan=None) -> Tuple[List[List[FCard]], List[FCard]]:
    if plan is None:
        plan = ctx.get("allocation")
    if plan is None:
        plan = _allocation_plan(ctx)
    capacity, slack, groups = map(list, plan)
    rng.shuffle(groups)
    groups.sort(key=lambda g: g[2] <= 0)
    hands = [list(ctx["fixed"].get(s, ())) for s in range(4)] + [[], []]
    for a, options, signal in groups:
        choices = []
        weights = []
        for option, w, extra in options:
            first = option[0]
            w *= capacity[first]
            if len(option) == 2:
                w *= capacity[option[1]] - (first == option[1])
            if w <= 0 or any(slack[i] < n for i, n in extra):
                continue
            choices.append((option, extra))
            weights.append(w)
        if not choices:
            raise ValueError(f"Cannot place {a} consistently with known cards")
        if signal > 0 and rng.random() < signal:
            matches = [ctx["partner"] in option for option, _ in choices]
            if any(matches):
                weights = [w if match else 0.0 for w, match in zip(weights, matches)]
        option, extra = choices[_weighted_pick_index(weights, rng)]
        for dest in option:
            hands[dest].append(a)
            capacity[dest] -= 1
        for i, n in extra:
            slack[i] -= n

    result = [[] for _ in range(5)]
    result[ctx["my_seat"]] = list(ctx["my_hand_fc"])
    cid = 20000
    for seat in ctx["others"] + [_KITTY]:
        for a in hands[seat]:
            result[seat].append((cid, *ctx["meta"][a], a))
            cid += 1
    kitty = result[_KITTY] if ctx["hide_kitty"] else list(ctx["buried_fc"])
    return result[:4], kitty


def _sj_sample_worlds(room: ShengjiRoom, my_seat: int, num_worlds: int = 16):
    """Expose the same diagnostic format as the original AI."""
    ctx = _build_belief_context(room, my_seat, _card_meta_table(room.trump_suit, room.trump_rank))
    rng = random.Random((room.frame_id * 1013) ^ (room.turn_seq * 131) ^ (my_seat * 37))
    out = []
    for _ in range(num_worlds):
        hands, kitty = _sample_world_bayesian(ctx, rng)
        out.append((
            {s: [SCard(c[0], c[4]) for c in hands[s]] for s in range(4)},
            [SCard(c[0], c[4]) for c in kitty],
        ))
    return out
