"""Trains the small networks (sj_nets.h) that play the four seats inside the Shengji search: leads, answers to one card, to a pair, and answers to a
tractor or a throw by a hand that has too few cards of the suit.

  python -m training.sj_nets --data training/data/sj_b --out sj_nets_weights.h --many sj_many_weights.h

Either header can be left out; the fourth network, used from version 18 on, has its own.

Data, facts and loss are those of training/sj_tables.py. A network has 64 and 32 units and sees the facts of one play; softmax over the plays
of a position learns to put its weight on plays that the search rates close to the best. Needs torch for training only.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import time

import numpy as np

import playout_kernel
from . import sj_tables
from .sj_tables import collect, pointer, positions

SIZES = (64, 32)
MOST = 128
MANY_FACTS = 54


def read_pairs(path):
    """Answers to a pair in a file: (facts, kind, loss, plays per position, held out)."""
    kernel, found = playout_kernel.load("sj_playout_nets.c", native=True), []
    cards, kinds, x = np.zeros((MOST, 2), np.int16), np.zeros(MOST, np.int32), np.zeros((MOST, kernel.pair_facts()), np.float32)
    for _, t, mine, nt, seats, played, voids, out, top, dealer, kitty, score, loss, val in positions(path, (2,)):
        if played[0] != played[1]:
            continue
        n = kernel.pair_rows(ctypes.byref(t.c), pointer(mine), len(mine), nt, pointer(seats), pointer(played), pointer(voids), pointer(out), pointer(top),
                             dealer, kitty, score, pointer(cards), pointer(kinds), pointer(x))
        if n > 1:
            found.append((x[:n].copy(), kinds[:n].copy(), np.array([loss(c) for c in cards[:n]], np.float32), n, val))
    return collect(found)


def read_many(path):
    """Answers to tractors and throws in a file, with too few cards of the suit: the same, for the judged plays only."""
    kernel, found = playout_kernel.load("sj_playout_many.c", native=True), []
    for led, t, mine, nt, seats, played, voids, out, top, dealer, kitty, score, loss, val in positions(path, range(2, 40)):
        if len(set(played[:led])) == 1 or sum(t.es[a] == t.es[played[0]] for a in mine) >= led:
            continue
        plays = np.array(loss.plays[:47], np.int16)
        n, cards, kinds, x = len(plays), np.zeros((48, led), np.int16), np.zeros(48, np.int32), np.zeros((48, MANY_FACTS), np.float32)
        kernel.many_rows(ctypes.byref(t.c), pointer(mine), len(mine), nt, pointer(seats), led, pointer(played), pointer(voids), pointer(out), pointer(top),
                         dealer, kitty, score, pointer(plays), n, pointer(cards), pointer(kinds), pointer(x), None)
        if n > 1:
            found.append((x[:n].copy(), kinds[:n].copy(), np.array([loss(c) for c in plays], np.float32), n, val))
    return collect(found)


def read(path):
    return [*sj_tables.read(path), read_pairs(path), read_many(path)]


def fit(name, data, kinds, soft, epochs, device, sizes=SIZES, lr=2e-3, decay=2e-2, net_seed=0):
    """The layers of the network with the least expected loss, for inputs (facts, one per kind)."""
    import torch
    from torch import nn
    x, kind, loss, n, val = (np.concatenate(c) for c in zip(*data))
    start = torch.from_numpy(np.concatenate([[0], np.cumsum(n)])).to(device)
    x, kind, loss = (torch.from_numpy(v).to(device) for v in (x, kind.astype(np.int64), loss))
    train, held_out = (torch.from_numpy(np.flatnonzero(v)).to(device) for v in (~val, val))
    mean, sd = x[start[train[0]]:].mean(0), x.std(0).clamp_min(1e-3)
    torch.manual_seed(net_seed)
    layers, width = [], x.shape[1] + kinds
    for h in sizes:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    net = nn.Sequential(*layers, nn.Linear(width, 1)).to(device)

    def batch(which):
        a, size = start[which], start[which + 1] - start[which]
        own = torch.repeat_interleave(torch.arange(len(which), device=device), size)
        at = torch.arange(len(own), device=device) - torch.repeat_interleave(size.cumsum(0) - size, size) + a[own]
        s = net(torch.cat([(x[at] - mean) / sd, nn.functional.one_hot(kind[at], kinds).float()], 1))[:, 0] * 3
        return own, s, loss[at], torch.full((len(which),), -1e9, device=device).scatter_reduce(0, own, s, "amax")

    def lost(which):
        found = []
        with torch.no_grad():
            for part in which.split(8192):
                own, s, y, best = batch(part)
                r, first = torch.zeros(len(part), device=device), s == best[own]
                r[own[first]] = y[first]
                found.append(r)
        return torch.cat(found)

    def shares(own, e, m):
        return e / torch.zeros(m, device=device).index_add(0, own, e)[own]

    print(f"{name}: {len(train)} positions, {len(held_out)} held out, {len(x) / len(n):.1f} plays each", flush=True)
    opt, clock = torch.optim.AdamW(net.parameters(), lr, weight_decay=decay), time.time()
    for epoch in range(epochs):
        for g in opt.param_groups:
            g["lr"] = lr * (1 - epoch / epochs) + 1e-5
        for which in train[torch.randperm(len(train), device=device)].split(1024):
            own, s, y, best = batch(which)
            chance = shares(own, torch.exp(s - best.detach()[own]), len(which))
            good = shares(own, torch.exp(-y / soft), len(which))
            total = ((chance * y).sum() - soft * 2 * (good * torch.log(chance + 1e-9)).sum()) / len(which)
            opt.zero_grad()
            total.backward()
            opt.step()
        if epoch % 10 == 9 or epoch == epochs - 1:
            r = lost(held_out)
            print(f"  epoch {epoch + 1}: loss per move {r.mean():.4f} +- {r.std() / len(r) ** 0.5:.4f}, on trained positions "
                  f"{lost(train[:20000]).mean():.4f}, {time.time() - clock:.0f} s", flush=True)
    linear = [m for m in net if isinstance(m, nn.Linear)]
    w = [[m.weight.detach().cpu().numpy().T.astype(np.float64), m.bias.detach().cpu().numpy().astype(np.float64)] for m in linear]
    mean, sd, facts = mean.cpu().numpy().astype(np.float64), sd.cpu().numpy().astype(np.float64), x.shape[1]
    w[0][0][:facts] /= sd[:, None]  # the facts come as they are
    w[0][1] -= mean @ w[0][0][:facts]
    return [w[0][0], w[0][1], w[1][0], w[1][1], w[2][0][:, 0] * 3]  # the last bias is the same for all plays


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True, help="folders of search-labelled sj positions")
    p.add_argument("--out", help="C header for leads, single cards and pairs; sj_nets_weights.h is the one in use")
    p.add_argument("--many", help="C header for answers to tractors and throws; sj_many_weights.h is the one in use")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if not (a.out or a.many):
        p.error("give --out, --many or both")
    import multiprocessing as mp
    files = sorted(f for d in a.data for f in glob.glob(f"{d}/*.npz") if ".tmp" not in f)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        leads, answers, pairs, many = zip(*pool.imap(read, files, 2))
    for out, jobs in ((a.out, (("N", "leads", leads, 7, 0.05), ("A", "answers to one card", answers, 9, 0.03), ("P", "answers to a pair", pairs, 9, 0.05))),
                      (a.many, (("M", "answers to more cards", many, 9, 0.05),))):
        nets = {}
        for letter, name, data, kinds, soft in jobs if out else ():
            nets.update(zip((letter + part for part in ("1", "1B", "2", "2B", "3")), fit(name, data, kinds, soft, a.epochs, a.device)))
        if out:
            sj_tables.write(out, nets, "training/sj_nets.py: networks for sj_nets.h")


if __name__ == "__main__":
    main()
