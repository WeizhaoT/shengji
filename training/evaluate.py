"""Rigorous head-to-head test of two agents on identical deals.

Each deal is played in every balanced seating (6 in DoubleHearts, 2 in Shengji), so luck of the cards and
of the seat cancels; all statistics treat the DEAL as one observation.

  python -m training.evaluate --game dh --a net:training/runs/dh_it1/best.npz --b current --deals 400 --set dev
  python -m training.evaluate --game dh --a net:... --b current --deals 2000 --set final --claim dh_v1 --margin 10

Margins: dh = mean frame score of A's two seats minus B's two; sj = levels won per hand by A's team.
`final` deals are for the one confirmatory test of a frozen agent. Every final test is written to
training/final_tests.jsonl and spends part of a total 5% error budget, so repeating tests cannot create
a false champion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import env, stats

LEDGER = Path(__file__).resolve().parent / "final_tests.jsonl"
_AGENTS = {}


def _agent(spec):
    if spec not in _AGENTS:
        _AGENTS[spec] = env.make_agent(spec)
    return _AGENTS[spec]


def play_deal(job):
    """Margins of A over B on one deal for each seating, plus move times and any illegal play."""
    game, seed, decks, a, b = job
    margins, points, clock, dealer_side = [], [], {"a": [], "b": []}, []
    for seats in env.seatings(game):
        # Agents are deterministic given the position (time-limited search apart).
        agents = [_agent(a) if s in seats else _agent(b) for s in range(4)]
        room = env.new_room(game, seed, decks)
        timer = [[] for _ in range(4)]
        try:
            if not env.prepare(room, agents):
                return {"seed": seed, "void": True}
            dealer_side.append(room.dealer in seats if game == "sj" else None)
            result = env.play_out(room, agents, clock=timer)
        except env.IllegalPlay as e:
            return {"seed": seed, "illegal": "a" if e.seat in seats else "b", "error": str(e)}
        for s in range(4):
            clock["a" if s in seats else "b"] += timer[s]
        if game == "dh":
            mine = [result[s][0] for s in range(4) if s in seats]
            theirs = [result[s][0] for s in range(4) if s not in seats]
            margins.append(sum(mine) / 2 - sum(theirs) / 2)
        else:
            margins.append(result[seats[0]][0])
            points.append(result[seats[0]][2])
    return {"seed": seed, "margins": margins, "points": points, "dealer": dealer_side, "clock": clock}


def fingerprint(spec: str) -> str:
    """Expanded spec with a hash of every network or module file in it, to tie a result to exact weights."""
    spec = env.expand(spec)
    path = spec.partition("?")[0].partition(":")[2]
    found = [spec]
    for q in (Path(path), env.WEB / path):
        if path and q.is_file():
            found.append("sha256:" + hashlib.sha256(q.read_bytes()).hexdigest()[:16])
            break
    for option in spec.partition("?")[2].split("&"):
        if option.startswith("base="):
            found.append(f"base[{fingerprint(option[5:])}]")
    return " ".join(found)


def final_alpha(game: str, ledger: Path = LEDGER) -> float:
    """Error budget of the next final test: 0.05 * 6/(pi^2 j^2) sums to 0.05 over all j = 1, 2, ..."""
    j = 1
    if ledger.exists():
        j += sum(json.loads(x)["game"] == game for x in ledger.read_text(encoding="utf-8").splitlines() if x)
    return 0.05 * 6 / (math.pi ** 2 * j ** 2)


def report(out, done: int, total: int) -> None:
    """Tell the dashboard how many deals are finished. No interim margin: stopping when it looks good would bias the test."""
    if out:
        f = Path(out + ".progress")
        if done == total:
            f.unlink(missing_ok=True)
        else:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps([done, total]), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--game", choices=env.GAMES, required=True)
    p.add_argument("--a", required=True, help="candidate agent spec (see env.py)")
    p.add_argument("--b", required=True, help="reference agent spec")
    p.add_argument("--deals", type=int, default=400)
    p.add_argument("--set", choices=("dev", "final"), default="dev")
    p.add_argument("--offset", type=int, default=0, help="skip this many deals of the dev set")
    p.add_argument("--margin", type=float, default=0.0, help="success requires the whole one-sided interval above this")
    p.add_argument("--claim", help="name of the frozen agent (required for --set final)")
    p.add_argument("--decks", type=int, default=2)
    p.add_argument("--workers", type=int, default=max(1, min(60, (os.cpu_count() or 4) // 2)))
    p.add_argument("--out", help="write the full result, including per-deal margins, to this JSON file")
    a = p.parse_args()
    if a.set == "final":
        if not a.claim or a.offset or not a.out:
            p.error("--set final needs --claim and --out, and does not take --offset")
        alpha = final_alpha(a.game)
        used = sum(json.loads(x)["deals"] for x in LEDGER.read_text(encoding="utf-8").splitlines() if x
                   and json.loads(x)["game"] == a.game) if LEDGER.exists() else 0
        first = env.SEED_FINAL + used  # fresh deals for every final test
        entry = {"game": a.game, "claim": a.claim, "a": a.a, "b": a.b, "a_files": fingerprint(a.a), "deals": a.deals,
                 "first_seed": first, "alpha": alpha, "margin": a.margin, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "out": a.out}
        with LEDGER.open("a", encoding="utf-8", newline="\n") as f:  # recorded before playing: an aborted test counts
            f.write(json.dumps(entry) + "\n")
    else:
        alpha, first = 0.05, env.SEED_DEV + a.offset
    jobs = [(a.game, first + i, a.decks, a.a, a.b) for i in range(a.deals)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        rows = []
        report(a.out, 0, len(jobs))
        for r in ex.map(play_deal, jobs):
            rows.append(r)
            report(a.out, len(rows), len(jobs))
    good = [r for r in rows if "margins" in r]
    illegal = [r for r in rows if "illegal" in r]
    # Shengji: levels decide; card points only decide deals (and a comparison) whose levels are equal.
    tie = [np.mean(r["points"]) for r in good] if a.game == "sj" else None
    res = stats.summarize([np.mean(r["margins"]) for r in good], 2 * alpha, tie)  # two-sided 2*alpha = one-sided alpha
    res.update(
        game=a.game, a=a.a, b=a.b, a_files=fingerprint(a.a), b_files=fingerprint(a.b), set=a.set, first_seed=first,
        alpha_one_sided=alpha, required_margin=a.margin, void_deals=sum("void" in r for r in rows),
        illegal_a=sum(r["illegal"] == "a" for r in illegal), illegal_b=sum(r["illegal"] == "b" for r in illegal),
        seatings_per_deal=len(env.seatings(a.game)), minutes=round((time.time() - t0) / 60, 2),
    )
    if a.game == "sj":
        pts, equal = np.array(tie), np.array([np.mean(r["margins"]) == 0 for r in good])
        res["points_margin"], res["points_se"] = float(pts.mean()), float(pts.std(ddof=1) / math.sqrt(len(pts)))
        res["equal_level_deals"], res["points_margin_when_equal"] = float(equal.mean()), float(pts[equal].mean()) if equal.any() else 0.0
        for name, side in (("as_dealer", True), ("as_defender", False)):
            v = [m for r in good for m, d in zip(r["margins"], r["dealer"]) if d == side]
            res[name] = float(np.mean(v)) if v else None
    for side in "ab":
        t = np.sort(np.concatenate([r["clock"][side] for r in good])) * 1000
        res[f"ms_{side}"] = {"mean": float(t.mean()), "p95": float(t[int(0.95 * len(t))]), "max": float(t[-1])}
    res["passed"] = bool(res["ci"][0] > a.margin and res["bootstrap_ci"][0] > a.margin and not illegal)
    res["deals_needed_for_80pct_power"] = {
        str(d): stats.deals_needed(res["sd_per_deal"], d) for d in ((5, 10, 20, 40) if a.game == "dh" else (0.02, 0.05, 0.1, 0.2))}

    unit = "points/frame" if a.game == "dh" else "levels/hand"
    print(f"{a.a}  vs  {a.b}   [{a.game}, {a.set}, {res['deals']} deals x {res['seatings_per_deal']} seatings, {res['minutes']} min]")
    print(f"  margin        {res['margin']:+.3f} {unit}, SE {res['se']:.3f}, one-sided {100 * (1 - alpha):.2f}% bound {res['ci'][0]:+.3f}"
          f" (bootstrap {res['bootstrap_ci'][0]:+.3f}), p = {res['p_one_sided']:.4f}")
    print(f"  deals won     {100 * res['deal_win_rate']:.1f}% -> Elo {res['deal_elo']:+.0f} [{res['deal_elo_ci'][0]:+.0f}, {res['deal_elo_ci'][1]:+.0f}] per duplicate deal")
    if a.game == "sj":
        print(f"  card points   {res['points_margin']:+.2f} +- {res['points_se']:.2f}; levels as dealer {res['as_dealer']}, as defender {res['as_defender']}")
        print(f"  equal levels  {100 * res['equal_level_deals']:.0f}% of deals; card points there {res['points_margin_when_equal']:+.2f}")
    print(f"  ms per move   A {res['ms_a']['mean']:.1f} (p95 {res['ms_a']['p95']:.1f})   B {res['ms_b']['mean']:.1f} (p95 {res['ms_b']['p95']:.1f})")
    print(f"  illegal A/B   {res['illegal_a']}/{res['illegal_b']}, void deals {res['void_deals']}, SD per deal {res['sd_per_deal']:.3f}")
    print(f"  deals needed for 80% power at a true margin of: {res['deals_needed_for_80pct_power']}")
    print(f"  {'PASSED' if res['passed'] else 'not passed'}: lower bound {'>' if res['passed'] else 'must exceed'} {a.margin} with no illegal play")
    for r in illegal[:5]:
        print("  ILLEGAL", r)
    if a.out:
        res["per_deal"] = [{"seed": r["seed"], "margins": r["margins"]} for r in good]
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    main()
