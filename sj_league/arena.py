"""Parallel paired-deal Shengji arena: identical algorithms ALWAYS sit opposite.

For every shuffled shoe (seed), exactly 2 seatings are played:
  - seating 0: team 0 (seats 0 & 2) = cand, team 1 (seats 1 & 3) = champ
  - seating 1: team 1 (seats 1 & 3) = cand, team 0 (seats 0 & 2) = champ
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

WEB_DIR = Path(__file__).resolve().parent.parent


def _deal(seed: int, decks: int):
    if str(WEB_DIR) not in sys.path:
        sys.path.insert(0, str(WEB_DIR))
    from shengji_engine import ShengjiConfig, ShengjiRoom

    cfg = ShengjiConfig(num_decks=decks, throw_fail_show_delay=0, throw_fail_clear_delay=0)
    room = ShengjiRoom(cfg, random.Random(seed))
    if seed % 5 < 4:
        room.dealer = seed % 5
        room.team_levels = [2 + seed % 13] * 2
    for seat in range(4):
        room.sit_down(seat, str(seat), str(seat), f"Player{seat}", seat)
        room.set_ready(seat)
    return room


def _run_one_hand(
    seed: int,
    decks: int,
    cand_team: int,
    champ_mod_name: str,
    cand_mod_name: str,
    seconds: float,
    iterations: Optional[int],
) -> Dict[str, Any]:
    if str(WEB_DIR) not in sys.path:
        sys.path.insert(0, str(WEB_DIR))
    from shengji_engine import SPhase, team_of

    champ_mod = importlib.import_module(champ_mod_name)
    cand_mod = importlib.import_module(cand_mod_name)
    room = _deal(seed, decks)
    bots = [cand_mod if team_of(i) == cand_team else champ_mod for i in range(4)]
    timings = [[], []]  # [champ, cand]

    def check(seat: int, action: str, result):
        ok, err = result[:2]
        if not ok:
            who = "cand" if team_of(seat) == cand_team else "champ"
            raise RuntimeError(f"illegal:{who}:{seat}:{action}:{err}")

    def call(seat: int):
        bot = bots[seat]
        ids = bot.ai_sj_call(bot.clone_sj_view_for_ai(room, seat), seat)
        if ids or room.phase == SPhase.CALLING:
            res = room.submit_call(seat, ids)
            check(seat, "call", res)
            if res[2].get("redeal"):
                return "redeal"
        return None

    while room.phase == SPhase.DEALING:
        seat, _, done = room.deal_one_card()
        if not done and call(seat) == "redeal":
            return {"excluded": "redeal", "who": None}

    seat = room.deal_start_seat
    while room.phase == SPhase.CALLING:
        if not room.seats[seat].passed_call and call(seat) == "redeal":
            return {"excluded": "redeal", "who": None}
        seat = (seat + 1) % 4

    dealer = room.dealer
    bot = bots[dealer]
    ids = bot.ai_sj_bury(bot.clone_sj_view_for_ai(room, dealer), dealer)
    check(dealer, "bury", room.submit_bury(dealer, ids))

    budget = seconds if iterations is None else math.inf
    while room.phase == SPhase.PLAYING:
        seat = room.current_turn
        bot = bots[seat]
        t0 = time.perf_counter()
        view = bot.clone_sj_view_for_ai(room, seat)
        ids = bot.ai_sj_play(view, seat, time_budget_s=budget, max_iters=iterations)
        timings[int(team_of(seat) == cand_team)].append(time.perf_counter() - t0)
        check(seat, "play", room.submit_play(seat, ids))
        if room.phase == SPhase.ROUND_END:
            room.resolve_trick()

    dealer_was_cand = int(team_of(room.dealer) == cand_team)
    def_score = int(room.defender_score)
    res = room.finish_frame()
    cand_won_upgrade = res["upgradingTeam"] == cand_team
    signed_levels = res["levelDelta"] if cand_won_upgrade else -res["levelDelta"]
    cand_bank = team_of(room.dealer) == cand_team
    return {
        "excluded": None,
        "signed_levels": signed_levels,
        "cand_bank": 1 if cand_bank else 0,
        "def_score": def_score,
        "dealer_was_cand": dealer_was_cand,
        "t_champ": timings[0],
        "t_cand": timings[1],
    }


def _run_pair_worker(args) -> Tuple[int, List[Dict[str, Any]]]:
    seed, decks, champ_mod, cand_mod, seconds, iterations = args
    out = []
    for cand_team in (0, 1):
        try:
            out.append(_run_one_hand(seed, decks, cand_team, champ_mod, cand_mod, seconds, iterations))
        except RuntimeError as exc:
            msg = str(exc)
            who = None
            if msg.startswith("illegal:"):
                who = msg.split(":", 2)[1]
            out.append({"excluded": msg, "who": who})
    return seed, out


def _bootstrap_ci(values: List[float]) -> Tuple[float, float]:
    if len(values) < 4 or min(values) == max(values):
        m = statistics.mean(values) if values else 0.0
        return (m, m)
    rng = random.Random(0)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(2000))
    return means[49], means[1949]


def evaluate_pair(
    champ_mod: str,
    cand_mod: str,
    *,
    deals: int = 60,
    seed_base: int = 100,
    decks: int = 2,
    seconds: float = 0.5,
    iterations: Optional[int] = None,
    workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Compare two Shengji AI modules on identical shoes, opposite partners, 2 seatings/deal."""
    t0 = time.perf_counter()
    n_workers = workers or min(10, os.cpu_count() or 4)
    tasks = [(seed_base + i, decks, champ_mod, cand_mod, seconds, iterations) for i in range(deals)]

    pair_levels: List[float] = []
    pair_banks: List[float] = []
    pair_pts_diff: List[float] = []  # cand def_score gained minus champ def_score gained (when attacking)
    t_champ: List[float] = []
    t_cand: List[float] = []
    illegal = {"champ": 0, "cand": 0}
    excluded = 0
    wins = losses = ties = 0

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for seed, pair in ex.map(_run_pair_worker, tasks, chunksize=1):
            bad = False
            for r in pair:
                if r["excluded"] is not None:
                    bad = True
                    who = r.get("who")
                    if who in illegal:
                        illegal[who] += 1
                    print(f"  seed={seed} excluded: {r['excluded']}", flush=True)
            if bad:
                excluded += 1
                continue
            l0, l1 = pair[0]["signed_levels"], pair[1]["signed_levels"]
            lv = (l0 + l1) * 0.5
            pair_levels.append(lv)
            pair_banks.append((pair[0]["cand_bank"] + pair[1]["cand_bank"]) * 0.5)
            # When dealer_was_cand != dealer_was_cand2, approximate net score swing from defender score perspective
            s_diff = 0.0
            for r in pair:
                s_diff += (-r["def_score"] if r["dealer_was_cand"] else r["def_score"])
            pair_pts_diff.append(s_diff * 0.5)
            t_champ.extend(pair[0]["t_champ"] + pair[1]["t_champ"])
            t_cand.extend(pair[0]["t_cand"] + pair[1]["t_cand"])
            if lv > 0:
                wins += 1
            elif lv < 0:
                losses += 1
            else:
                ties += 1

    dt = time.perf_counter() - t0
    n_ok = len(pair_levels)
    mean_lv = statistics.mean(pair_levels) if n_ok else 0.0
    se_lv = (statistics.pstdev(pair_levels) / math.sqrt(n_ok)) if n_ok > 1 else 0.0
    t_lv = mean_lv / se_lv if se_lv > 1e-9 else 0.0
    ci_lo, ci_hi = _bootstrap_ci(pair_levels)

    mean_pts = statistics.mean(pair_pts_diff) if n_ok else 0.0
    se_pts = (statistics.pstdev(pair_pts_diff) / math.sqrt(n_ok)) if n_ok > 1 else 0.0
    t_pts = mean_pts / se_pts if se_pts > 1e-9 else 0.0

    def p95_ms(xs: List[float]) -> float:
        if not xs:
            return 0.0
        s = sorted(xs)
        return round(s[math.ceil(0.95 * len(s)) - 1] * 1000.0, 1)

    bank_rate = statistics.mean(pair_banks) if n_ok else 0.0
    mode = f"iters={iterations}" if iterations is not None else f"sec={seconds}"
    print(f"[{cand_mod} vs {champ_mod}] {n_ok}/{deals} pairs ({n_ok*2} hands, 2 seatings/deal, {mode}) in {dt:.1f}s", flush=True)
    print(f"  net levels/hand : {mean_lv:+.3f} (boot95 [{ci_lo:+.3f}, {ci_hi:+.3f}], t={t_lv:+.2f})", flush=True)
    print(f"  net pts/hand    : {mean_pts:+.2f} (se={se_pts:.2f}, t={t_pts:+.2f})", flush=True)
    print(f"  pair W/L/T      : {wins}/{losses}/{ties} | cand bank={bank_rate:.1%} | illegal={illegal}", flush=True)
    print(f"  p95 play latency: champ={p95_ms(t_champ):.1f}ms ({len(t_champ)}) | cand={p95_ms(t_cand):.1f}ms ({len(t_cand)})", flush=True)

    return {
        "champ_mod": champ_mod,
        "cand_mod": cand_mod,
        "deals_requested": deals,
        "pairs_completed": n_ok,
        "hands_completed": n_ok * 2,
        "seatings_per_deal": 2,
        "seating_rule": "opposite_partners_(0,2)_vs_(1,3)",
        "seed_base": seed_base,
        "decks": decks,
        "seconds": None if iterations is not None else seconds,
        "iterations": iterations,
        "excluded_pairs": excluded,
        "illegal": illegal,
        "net_levels_mean": round(mean_lv, 4),
        "net_levels_se": round(se_lv, 4),
        "net_levels_t": round(t_lv, 3),
        "boot95_lo": round(ci_lo, 4),
        "boot95_hi": round(ci_hi, 4),
        "net_pts_mean": round(mean_pts, 2),
        "net_pts_se": round(se_pts, 2),
        "net_pts_t": round(t_pts, 3),
        "pair_wins": wins,
        "pair_losses": losses,
        "pair_ties": ties,
        "cand_bank_rate": round(bank_rate, 4),
        "p95_ms_champ": p95_ms(t_champ),
        "p95_ms_cand": p95_ms(t_cand),
        "elapsed_s": round(dt, 2),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Paired opposite-partner Shengji arena (2 seatings per deal)")
    ap.add_argument("--champ", required=True, help="Baseline module name (e.g. shengji_ai)")
    ap.add_argument("--cand", required=True, help="Candidate module name (e.g. shengji_bot)")
    ap.add_argument("--deals", type=int, default=40)
    ap.add_argument("--seed-base", type=int, default=100)
    ap.add_argument("--decks", type=int, choices=(1, 2), default=2)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--seconds", type=float, default=0.5)
    g.add_argument("--iterations", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args(argv)
    res = evaluate_pair(
        args.champ,
        args.cand,
        deals=args.deals,
        seed_base=args.seed_base,
        decks=args.decks,
        seconds=args.seconds,
        iterations=args.iterations,
        workers=args.workers,
    )
    if args.out_json:
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
