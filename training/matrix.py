"""Every version against every other version on the same deals.

  python -m training.matrix --game dh --deals 100 --offset 375000 --workers 8            # all versions in versions.json
  python -m training.matrix --game sj --deals 100 --offset 375000 --sec 0.6              # the newest one and the 5 before it (--past)
  python -m training.matrix --show training/matrix                                       # print the tables

Margins between neighbours in the version history cannot be added up: a version may beat the one before it by learning its habits and
gain nothing against older ones. So each pair plays, and each deal is played by all pairs, which makes the cells comparable.
One line per pair and deal goes to OUT/GAME_OFFSET.jsonl. Running the same command again continues where it stopped; other deals
(another --offset, another computer) go to another file of the same folder and are pooled. In sj the search is limited by time, so all
pairs of one table must run on the same computer with the same --sec. Decide the number of deals before looking at the result.
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
PAST = {"sj": 5}  # a new version meets at most this many of the versions before it


def newest(game: str, names: List[str], past: Optional[int] = None) -> List[str]:
    """The versions that meet: the last of `names` and at most `past` before it (0: all of them)."""
    past = PAST.get(game, 0) if past is None else past
    return names[-past - 1:] if past else names


def with_sec(spec: str, sec: Optional[float]) -> str:
    return spec if sec is None else f"{spec}{'&' if '?' in spec else '?'}sec={sec:g}"


def play(job) -> dict:
    from . import evaluate  # here, so that the dashboard can read tables without loading every AI
    game, seed, a, b, spec_a, spec_b, sec = job
    r = evaluate.play_deal((game, seed, 2, spec_a, spec_b))
    row = {"a": a, "b": b, "seed": seed, "sec": sec}
    if "margins" not in r:
        return row | {k: r[k] for k in ("void", "illegal", "error") if k in r}
    row |= {"margin": float(np.mean(r["margins"])), "ms": [round(1000 * float(np.mean(r["clock"][s])), 1) for s in "ab"]}
    return row | ({"points": float(np.mean(r["points"]))} if r["points"] else {})


def read(folder: Path, game: str) -> List[dict]:
    rows = []
    for f in sorted(Path(folder).glob(f"{game}_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:  # the last line of a file that is being written
                pass
    return rows


def mean_se(x: np.ndarray) -> Dict[str, float]:
    return {"margin": float(x.mean()), "se": float(x.std(ddof=1)) / len(x) ** 0.5}


def table(rows: List[dict], order: List[str]) -> Optional[dict]:
    """The margins of all pairs, and whether the steps of the chain `order` add up to the margin of its last version over the oldest one it met."""
    played: Dict[tuple, Dict[int, dict]] = {}
    for r in rows:
        if "margin" in r and r["a"] in order and r["b"] in order:
            sign = 1 if order.index(r["a"]) > order.index(r["b"]) else -1  # always the newer version's margin
            pair = (r["a"], r["b"])[::sign]
            played.setdefault(pair, {})[r["seed"]] = {k: sign * r[k] for k in ("margin", "points") if k in r}
    cells = []
    for (a, b), deals in played.items():
        if len(deals) > 1:
            cells.append({"a": a, "b": b, "deals": len(deals)} | mean_se(np.array([d["margin"] for d in deals.values()])))
            if all("points" in d for d in deals.values()):
                cells[-1]["points"] = float(np.mean([d["points"] for d in deals.values()]))
    if not cells:
        return None
    names = [v for v in order if any(v in (c["a"], c["b"]) for c in cells)]
    out = {"names": names, "cells": cells, "sec": next((r["sec"] for r in rows if r.get("sec")), None),
           "illegal": sum("illegal" in r for r in rows)}
    chain = names[next((i for i, n in enumerate(names) if (names[-1], n) in played), 0):]
    steps, ends = [played.get(p, {}) for p in zip(chain[1:], chain)], played.get((chain[-1], chain[0]), {})
    common = sorted(set(ends).intersection(*steps))
    if len(chain) > 2 and len(common) > 1:  # the same deals on both sides, so that the luck of the deals cancels
        total = np.array([sum(s[d]["margin"] for s in steps) for d in common])
        direct = np.array([ends[d]["margin"] for d in common])
        out["chain"] = {"first": chain[0], "deals": len(common), "sum": mean_se(total), "direct": mean_se(direct), "gap": mean_se(direct - total)}
    return out


def show(t: dict, digits: int) -> None:
    cell = {(c["a"], c["b"]): c for c in t["cells"]}
    print(f"{'A - B':>12}" + "".join(f"{n:>16}" for n in t["names"]))
    for a in t["names"]:
        line = f"{a:>12}"
        for b in t["names"]:
            c, sign = (cell[a, b], 1) if (a, b) in cell else (cell.get((b, a)), -1)
            line += " " * 15 + "-" if a == b or not c else f"{sign * c['margin']:+.{digits}f} ± {c['se']:.{digits}f}".rjust(16)
        print(line)
    print("deals", min(c["deals"] for c in t["cells"]), "to", max(c["deals"] for c in t["cells"]), "| illegal plays", t["illegal"])
    if "chain" in t:
        print("; ".join(f"{k} {v['margin']:+.{digits}f} ± {v['se']:.{digits}f}" for k, v in t["chain"].items() if isinstance(v, dict)), f"({t['chain']['deals']} deals)")


def main() -> None:
    from . import env, evaluate
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--game", choices=env.GAMES)
    p.add_argument("--versions", nargs="+", help="names from versions.json (default: see --past), or NAME=SPEC for one that is not in it")
    p.add_argument("--past", type=int, help="without --versions: the newest version and at most this many before it, 0 for all (default: sj 5, dh all)")
    p.add_argument("--deals", type=int, default=100)
    p.add_argument("--offset", type=int, default=0, help="skip this many deals of the dev set")
    p.add_argument("--sec", type=float, help="sj: seconds per play for every version")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default=str(HERE / "matrix"))
    p.add_argument("--show", metavar="DIR", help="print the tables of this folder instead of playing")
    a = p.parse_args()
    history = json.loads((HERE / "versions.json").read_text(encoding="utf-8"))
    if a.show:
        for game in env.GAMES:
            t = table(read(Path(a.show), game), [v["name"] for v in history[game]["versions"]])
            if t:
                show(t, 0 if game == "dh" else 2)
        return
    specs = {v["name"]: v["specs"][0] for v in history[a.game]["versions"]}
    chosen = dict((n.split("=", 1) if "=" in n else (n, specs[n])) for n in a.versions or newest(a.game, list(specs), a.past))
    chosen = {n: with_sec(s, a.sec) for n, s in chosen.items()}
    out = Path(a.out) / f"{a.game}_{a.offset}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["a"], r["b"], r["seed"]) for r in read(out.parent, a.game)}
    # Deal by deal, so that the table is complete, only less precise, whenever it is read.
    jobs = [(a.game, env.SEED_DEV + a.offset + i, x, y, chosen[x], chosen[y], a.sec)
            for i in range(a.deals) for y, x in itertools.combinations(chosen, 2)]
    left = [j for j in jobs if (j[2], j[3], j[1]) not in done]
    count = len(jobs) - len(left)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex, out.open("a", encoding="utf-8", newline="\n") as f:
        for row in ex.map(play, left):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            count += 1
            evaluate.report(str(out), count, len(jobs))
    t = table(read(out.parent, a.game), list(chosen))
    if t:
        show(t, 0 if a.game == "dh" else 2)


if __name__ == "__main__":
    main()
