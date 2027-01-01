"""Trains the tables of weights that play the four seats inside the Shengji search (sj_tables.h, shengji_ai_v14.py).

  python -m training.sj_tables --data training/data/sj_a --out sj_tables_weights.h

--data: search-labelled positions from `training.selfplay --game sj --labels search --actions 12`. The facts about a play come from the C
program itself (`table_rows`), so training and playing cannot differ. A play's score is linear in the facts and their products; softmax
over the scores learns to put its weight on plays that the search rates close to the best. The printed loss per move, in levels, is what the
first choice costs against the search's best play on deals not trained on.

A list of 12 labelled plays holds the rule's play, the six best by search and five others at random. So a legal play that is not in the list
is about as good as the mean of those five; without that the tables overrate plays they have never seen.

Needs torch for training only. The result is a C header: the game needs neither torch nor numpy for it.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import time
from pathlib import Path

import numpy as np

import playout_kernel
import shengji_ai_v4 as v4
import sj_kernel
import vector_encoder as ve
from .train import is_val

MOST = 60
SUITS = [None, "C", "D", "S", "H", None]  # vector_encoder's codes of the trump suit; 0 and 5: no trump
CODES = [v4._ES_STR_TO_INT[x] for x in ("TRUMP", "C", "D", "S", "H")]  # its suit codes -> the suits of sj_kernel


def pointer(a):
    return a.ctypes.data_as(ctypes.c_void_p)


class Loss:
    """What a play loses against the best one that was judged. A play that was not judged: the average of those found by chance."""

    def __init__(self, listed, rest):
        self.listed, self.rest, self.best, self.plays = listed, rest, max(listed.values()), list(listed)

    def __call__(self, play):
        return self.best - self.listed.get(tuple(sorted(play)), self.rest)


def positions(path, lengths=(0, 1)):
    """Positions of a file whose lead has one of these lengths (0: to lead): what a play program needs to know, and what the plays lose."""
    with np.load(path) as z:
        X, S, G, Y, A, R, K, seeds = (z[k] for k in ("X", "S", "G", "Y", "A", "R", "K", "seed"))
    start, val = np.concatenate([[0], np.cumsum(K)]).astype(int), is_val(seeds)
    points = X[:, :, ve.X_POINTS].astype(int)
    for i in range(len(K)):
        nt, dealer = int(G[i, ve.G_TRICK_PLAYS]), int(G[i, ve.G_DEALER])
        hand, table = X[i, :, ve.X_HAND].astype(int), X[i, :, ve.X_TABLE:ve.X_TABLE + 4].astype(int)
        leader = max(int(G[i, ve.G_LEADER]), 0)
        led = int(table[:, leader].sum()) if nt else 0
        if hand.sum() < 2 or led not in lengths:
            continue
        t = sj_kernel.trump(SUITS[int(G[i, ve.G_TRUMP_SUIT])], ve.RANK_ALIASES[int(G[i, ve.G_TRUMP_RANK]) - 2])
        at = np.array([t.index[c] for c in ve.CARDS])
        kitty = X[i, :, ve.X_BURIED].astype(int) if dealer == 0 else Y[i, :, 3].astype(int)
        out = np.zeros(54, np.int32)
        out[at] = hand + Y[i, :, :3].sum(1) + (0 if dealer == 0 else kitty)
        es, order = np.array(t.es), np.array(t.ord)
        top = np.array([max(order[(es == e) & (out > 0)], default=-1) for e in range(5)], np.int32)
        voids = np.array([sum(int(S[i, k, ve.S_VOID + c] > 0) << CODES[c] for c in range(5)) for k in range(4)], np.int32)
        seats = [(leader + k) % 4 for k in range(nt)]
        a, b = start[i], start[i + 1]
        value = R[a:b, 0]
        listed = {tuple(np.repeat(at, p)[np.repeat(at, p).argsort()]): v for p, v in zip(A[a:b, :54].astype(int), value)}
        rest = value[7:].mean() if b - a > 7 else value.min()
        yield (led, t, np.repeat(at, hand).astype(np.int16), nt, np.array(seats + [0], np.int32),
               np.concatenate([np.repeat(at, table[:, s]) for s in seats] + [[0]]).astype(np.int16), voids, out, top, dealer & 1,
               int((kitty * points[i]).sum()), int(G[i, ve.G_SCORE]), Loss(listed, rest), val[i])


def read(path):
    """Leads and answers to one card in a file: for each table (facts, kind, loss, plays per position, held out)."""
    kernel = playout_kernel.load("sj_playout_tables.c", native=True)
    size = [kernel.table_facts(i) for i in range(2)]
    found = [[], []]
    cards, lens, kinds = np.zeros((MOST, 40), np.int16), np.zeros(MOST, np.int32), np.zeros(MOST, np.int32)
    for led, t, mine, nt, seats, played, voids, out, top, dealer, kitty, score, loss, val in positions(path):
        x = np.zeros((MOST, size[led]), np.float32)
        n = kernel.table_rows(ctypes.byref(t.c), pointer(mine), len(mine), nt, pointer(seats), pointer(played), pointer(voids), pointer(out), pointer(top),
                              dealer, kitty, score, pointer(cards), pointer(lens), pointer(kinds), pointer(x))
        found[led].append((x[:n].copy(), kinds[:n].copy(), np.array([loss(cards[k, :lens[k]]) for k in range(n)], np.float32), n, val))
    return [collect(g) for g in found]


def collect(rows):
    return tuple(np.concatenate([r[k] for r in rows]) for k in range(3)) + (np.array([r[3] for r in rows]), np.array([r[4] for r in rows]))


def fit(name, data, kinds, group, epochs, l1, soft):
    """(weights of the facts by kind, weights of the products by group) with the least expected loss."""
    import torch
    x, kind, loss, n, val = (np.concatenate(c) for c in zip(*data))
    start, facts = np.concatenate([[0], np.cumsum(n)]), x.shape[1]
    x, kind, loss, start = torch.from_numpy(x), torch.from_numpy(kind.astype(np.int64)), torch.from_numpy(loss.astype(np.float32)), torch.from_numpy(start)
    group, (row, column) = torch.tensor(group), torch.triu_indices(facts, facts)
    w = torch.zeros(kinds, facts, requires_grad=True)
    q = torch.zeros(int(group.max()) + 1, len(row), requires_grad=True)

    def scores(x, k):
        s, g = (x * w[k]).sum(1), group[k]
        for i in range(len(q)):
            at = (g == i).nonzero()[:, 0]
            s = s.index_add(0, at, ((x[at] @ torch.zeros(facts, facts).index_put((row, column), q[i])) * x[at]).sum(1))
        return s

    def batch(which):
        a, size = start[which], start[which + 1] - start[which]
        own = torch.repeat_interleave(torch.arange(len(which)), size)
        at = torch.arange(len(own)) - torch.repeat_interleave(size.cumsum(0) - size, size) + a[own]
        s = scores(x[at], kind[at])
        return own, s, loss[at], torch.full((len(which),), -1e9).scatter_reduce(0, own, s, "amax")

    def lost(which):
        with torch.no_grad():
            own, s, y, best = batch(which)
            r = torch.zeros(len(which))
            r[own[s == best[own]]] = y[s == best[own]]
        return r

    def shares(own, e, m):
        return e / torch.zeros(m).index_add(0, own, e)[own]

    train, held_out = (torch.from_numpy(np.flatnonzero(v)) for v in (~val, val))
    print(f"{name}: {len(train)} positions, {len(held_out)} held out, {len(x) / len(n):.1f} plays each", flush=True)
    opt, clock = torch.optim.Adam([w, q], 3e-3), time.time()
    torch.manual_seed(0)
    for epoch in range(epochs):
        for g in opt.param_groups:
            g["lr"] = 3e-3 * (1 - epoch / epochs) + 1e-5
        for which in train[torch.randperm(len(train))].split(1024):
            own, s, y, best = batch(which)
            chance = shares(own, torch.exp(s - best.detach()[own]), len(which))
            good = shares(own, torch.exp(-y / soft), len(which))
            total = ((chance * y).sum() - soft * 2 * (good * torch.log(chance + 1e-9)).sum()) / len(which)
            opt.zero_grad()
            (total + l1 * q.abs().sum() + 1e-5 * (w ** 2).sum()).backward()
            opt.step()
        if epoch % 10 == 9 or epoch == epochs - 1:
            r = lost(held_out)
            print(f"  epoch {epoch + 1}: loss per move {r.mean():.4f} +- {r.std() / len(r) ** 0.5:.4f}, on trained positions "
                  f"{lost(train[:10000]).mean():.4f}, {time.time() - clock:.0f} s", flush=True)
    products = np.zeros((len(q), facts, facts), np.float32)
    products[:, row, column] = q.detach().numpy()
    return w.detach().numpy(), products


def write(path, tables, by="training/sj_tables.py: weights of the facts about a play and of their products"):
    """The weights as a C header, products as (group, row, column >= row)."""
    lines = [f"/* Written by {by}. */"]
    for name, w in tables.items():
        lines.append(f"static const float {name}{''.join(f'[{n}]' for n in w.shape)} = {{")
        flat = [f"{v:.4g}" for v in w.ravel()]
        flat = [v + ("f" if "." in v or "e" in v else "") if v not in ("0", "-0") else "0" for v in flat]
        lines += ["    " + ", ".join(flat[i:i + 24]) + "," for i in range(0, len(flat), 24)] + ["};"]
    Path(path).write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True, help="folders of search-labelled sj positions")
    p.add_argument("--out", required=True, help="the C header; sj_tables_weights.h is the one in use")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    import multiprocessing as mp
    files = sorted(f for d in a.data for f in glob.glob(f"{d}/*.npz") if ".tmp" not in f)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        leads, answers = zip(*pool.imap(read, files, 2))
    lw, lq = fit("leads", leads, 7, [0, 0, 0, 1, 1, 1, 1], a.epochs, 1e-5, 0.05)
    aw, aq = fit("answers to one card", answers, 9, [0, 1, 1, 2, 3, 3, 4, 5, 5], a.epochs, 1e-5, 0.03)
    write(a.out, {"LW": lw, "LQ": lq, "AW": aw, "AQ": aq})


if __name__ == "__main__":
    main()
