"""Paired comparisons with the same shuffled shoe and opposite partnerships.

    python3 benchmark_shengji.py --deals 4 --seed 42 --iterations 4
    python3 benchmark_shengji.py --deals 100 --seconds 2.2

Iteration caps are for repeatable diagnostics. Use equal wall-clock budgets for
strength comparisons. Times measure play decisions only, excluding network and
UI delays. Bidding is synchronous, with a chance to declare on each draw.
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import time
from dataclasses import dataclass
from typing import List, Optional

import shengji_ai as old
import shengji_bot as new
from shengji_engine import SPhase, ShengjiConfig, ShengjiRoom, team_of


@dataclass(frozen=True)
class Outcome:
    levels: int  # Signed from v2's perspective, including zero-level takeovers.
    bank: bool   # v2 holds the next deal, whether retained or won.


class ExcludedHand(Exception):
    """Never score a deal with a rejected decision or a different shoe."""

    def __init__(self, message: str, version: Optional[int] = None):
        super().__init__(message)
        self.version = version


def _deal(seed: int, decks: int) -> ShengjiRoom:
    config = ShengjiConfig(num_decks=decks, throw_fail_show_delay=0, throw_fail_clear_delay=0)
    room = ShengjiRoom(config, random.Random(seed))
    # Four subsequent deals with different dealers, then an opening auction.
    if seed % 5 < 4:
        room.dealer = seed % 5
        room.team_levels = [2 + seed % 13] * 2
    for seat in range(4):
        room.sit_down(seat, str(seat), str(seat), f"Player{seat}", seat)
        room.set_ready(seat)
    return room


def play_hand(seed: int, decks: int, v2_team: int, timings: List[List[float]],
              *, seconds: float = 2.2, iterations: Optional[int] = None) -> Outcome:
    room = _deal(seed, decks)
    bots = [new if team_of(i) == v2_team else old for i in range(4)]

    def check(seat, action, result):
        ok, error = result[:2]
        if not ok:
            version = 2 if team_of(seat) == v2_team else 1
            raise ExcludedHand(f"v{version} seat {seat} illegal {action}: {error}", version)

    def call(seat):
        bot = bots[seat]
        ids = bot.ai_sj_call(bot.clone_sj_view_for_ai(room, seat), seat)
        if ids or room.phase == SPhase.CALLING:
            result = room.submit_call(seat, ids)
            check(seat, "call", result)
            if result[2].get("redeal"):
                raise ExcludedHand("opening all-pass redeal")

    while room.phase == SPhase.DEALING:
        seat, _, done = room.deal_one_card()
        if not done:
            call(seat)

    seat = room.deal_start_seat
    while room.phase == SPhase.CALLING:
        if not room.seats[seat].passed_call:
            call(seat)
        seat = (seat + 1) % 4

    dealer = room.dealer
    bot = bots[dealer]
    ids = bot.ai_sj_bury(bot.clone_sj_view_for_ai(room, dealer), dealer)
    check(dealer, "bury", room.submit_bury(dealer, ids))

    while room.phase == SPhase.PLAYING:
        seat = room.current_turn
        bot = bots[seat]
        start = time.perf_counter()
        view = bot.clone_sj_view_for_ai(room, seat)
        ids = bot.ai_sj_play(view, seat, time_budget_s=seconds if iterations is None else math.inf,
                             max_iters=iterations)
        timings[int(team_of(seat) == v2_team)].append(time.perf_counter() - start)
        check(seat, "play", room.submit_play(seat, ids))
        if room.phase == SPhase.ROUND_END:
            room.resolve_trick()
    result = room.finish_frame()
    sign = 1 if result["upgradingTeam"] == v2_team else -1
    return Outcome(sign * result["levelDelta"], team_of(room.dealer) == v2_team)


def _interval(values: List[float]) -> str:
    """Bootstrap entire pairs, never independent hands from the same shoe."""
    if len(values) < 10 or min(values) == max(values):
        return "insufficient variation or fewer than 10 pairs"
    rng = random.Random(0)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(2000))
    return f"[{means[49]:+.3f}, {means[1949]:+.3f}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42, help="first shoe seed")
    parser.add_argument("--deals", type=int, default=4, help="number of paired shoes")
    parser.add_argument("--decks", type=int, choices=(1, 2), default=2)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--iterations", type=int, help="fixed search iterations per decision")
    budget.add_argument("--seconds", type=float, default=2.2, help="nominal play budget per decision")
    args = parser.parse_args()
    if (args.deals < 1 or not math.isfinite(args.seconds) or args.seconds < 0.05
            or (args.iterations is not None and args.iterations < 1)):
        parser.error("use positive deals and iterations, and at least 0.05 seconds (v1's minimum)")

    mode = f"{args.iterations} iterations" if args.iterations else f"{args.seconds:g} seconds"
    print(f"Pairs: {args.deals}, decks: {args.decks}, budget: {mode} per play", flush=True)
    timings = [[], []]
    illegal = {1: 0, 2: 0}
    margins, bank_rates = [], []
    for seed in range(args.seed, args.seed + args.deals):
        pair = []
        for team in (0, 1):
            try:
                pair.append(play_hand(seed, args.decks, team, timings, seconds=args.seconds,
                                      iterations=args.iterations))
            except ExcludedHand as exc:
                if exc.version is not None:
                    illegal[exc.version] += 1
                print(f"seed={seed} v2_team={team} excluded: {exc}", flush=True)
        if len(pair) == 2:
            margins.append(statistics.mean(r.levels for r in pair))
            bank_rates.append(statistics.mean(r.bank for r in pair))
            print(f"seed={seed} v2 net levels {pair[0].levels:+d}, {pair[1].levels:+d}", flush=True)

    print(f"Complete pairs: {len(margins)}/{args.deals} (both hands excluded if either failed)")
    print(f"Illegal decisions: v1={illegal[1]}, v2={illegal[2]}")
    if not margins:
        raise SystemExit("No paired results")
    print(f"v2 net levels/hand: {statistics.mean(margins):+.3f} (95% paired CI: {_interval(margins)})")
    print(f"v2 next bank: {statistics.mean(bank_rates):.1%}")
    for version, samples in enumerate(timings, start=1):
        p95 = sorted(samples)[math.ceil(0.95 * len(samples)) - 1]
        print(f"v{version} play latency p95: {p95 * 1000:.1f} ms ({len(samples)} decisions)")


if __name__ == "__main__":
    main()
