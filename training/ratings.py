"""One strength scale for many agents, from evaluate.py result files (--out).

  python -m training.ratings training/results/dh_*.json --anchor auto

Least-squares ratings: margin(A, B) = r_A - r_B, weighted by precision, with the anchor fixed at 0.
Intervals resample whole deals. A large misfit means strength is not one-dimensional (A beats B beats C
beats A); then report the table of pairs instead of the ratings.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .stats import _N


def solve(names, pairs, anchor):
    """pairs: (a, b, margin, se). Returns ratings and the chi-square misfit."""
    idx = {n: i for i, n in enumerate(n for n in names if n != anchor)}
    M, y = np.zeros((len(pairs), len(idx))), np.zeros(len(pairs))
    for k, (a, b, m, se) in enumerate(pairs):
        if a in idx:
            M[k, idx[a]] = 1 / se
        if b in idx:
            M[k, idx[b]] = -1 / se
        y[k] = m / se
    r, _, rank, _ = np.linalg.lstsq(M, y, rcond=None)
    if rank < len(idx):
        raise SystemExit("some agents are not connected to the anchor by any match")
    return {anchor: 0.0, **{n: float(r[i]) for n, i in idx.items()}}, float(((M @ r - y) ** 2).sum())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--anchor", required=True)
    p.add_argument("--reps", type=int, default=2000)
    a = p.parse_args()
    # Windows shells do not expand wildcards.
    files = sorted({q for f in a.files for q in (Path().glob(f) if "*" in f else [Path(f)])})
    res = [json.loads(q.read_text(encoding="utf-8")) for q in files]
    if len({r["game"] for r in res}) != 1:
        raise SystemExit("give results of one game")
    data = [(r["a"], r["b"], np.array([np.mean(d["margins"]) for d in r["per_deal"]])) for r in res]
    names = sorted({n for x in data for n in x[:2]})
    if a.anchor not in names:
        raise SystemExit(f"anchor must be one of {names}")
    ses = [x[2].std(ddof=1) / math.sqrt(len(x[2])) for x in data]
    point, chi2 = solve(names, [(x[0], x[1], x[2].mean(), se) for x, se in zip(data, ses)], a.anchor)
    rng = np.random.default_rng(0)
    boot = [solve(names, [(x[0], x[1], x[2][rng.integers(len(x[2]), size=len(x[2]))].mean(), se) for x, se in zip(data, ses)],
                  a.anchor)[0] for _ in range(a.reps)]
    print(f"rating = {'points per frame' if res[0]['game'] == 'dh' else 'levels per hand'} above {a.anchor}, 95% interval over deals")
    for n in sorted(names, key=point.get, reverse=True):
        lo, hi = np.quantile([b[n] for b in boot], [0.025, 0.975])
        print(f"  {point[n]:+9.3f}  [{lo:+9.3f}, {hi:+9.3f}]  {n}")
    df = len(data) - (len(names) - 1)
    if df > 0:
        z = ((chi2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))  # Wilson-Hilferty
        print(f"misfit chi2 = {chi2:.1f} on {df} df, p = {1 - _N.cdf(z):.3f} (small p: strength is not one-dimensional)")


if __name__ == "__main__":
    main()
