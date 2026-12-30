"""Trains the small network that plays the four seats inside the DoubleHearts search (dh_ai_v3.py, dh_playout_net.c).

  python -m training.playout_net --data training/data/dh_a training/data/dh_b --out training/runs/playout.npz --hidden 128 64 --epochs 10

--data: search-labelled positions from `training.selfplay --labels search`. For every position the network learns to put its
weight on plays that the search rates close to the best. The printed "loss per move" is what its first choice costs against the
search's best play on deals not trained on; the first line shows the same for the old hand-written rule. A lower loss usually, but
not always, makes the search stronger: only matches decide.

Inputs (x, 214 numbers): hand 52, unseen cards 52, table 52 | voids of the next, opposite and previous seat 12 | winning seat 4 |
plays on the table 4 | suit led 4 | per seat from me on: QS, JD, 10C, hearts, heart value / 100 (20) | score / 100 of each seat 4 |
exposures of QS, JD, 10C, hearts 4 | cards in hand / 26, first round, 4 unused. Cards in the order of dh_playout_net.c: C D S H, 2..A.
Score of a play: sum of E[how, card] . h over its cards, + P[how, card] . h for a pair; how = leading, taking the trick, not taking it.
"""
from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path
from typing import Dict

import numpy as np

import vector_encoder as ve

N_IN, NO_CARD, SLOTS = 214, 52, 8
ROWS = np.array([ve.CARD_ROW[f"{r}{s}"] for s in "CDSH" for r in ve.RANK_ALIASES])
RANK, SUIT = np.tile(np.arange(2, 15), 4), np.repeat(np.arange(4), 13)
PIG, SHEEP, DOUBLER = 2 * 13 + 10, 13 + 9, 8
HEART_VALUE = np.array([0 if r <= 4 else 10 + 10 * max(0, r - 10) for r in range(2, 15)], np.float32)


def features(X: np.ndarray, S: np.ndarray, G: np.ndarray):
    """vector_encoder's arrays of n positions -> (x, suit led or 0, whether something was led, highest rank of the suit led on the table)."""
    X, n, i = X[:, ROWS].astype(np.float32), len(X), np.arange(len(X))
    table, won, exposed = X[:, :, ve.X_TABLE:ve.X_TABLE + 4], X[:, :, ve.X_CAPTURED:ve.X_CAPTURED + 4], X[:, :, ve.X_REVEAL_COUNT]
    x = np.zeros((n, N_IN), np.float32)
    x[:, 0:52], x[:, 52:104], x[:, 104:156] = X[:, :, ve.X_HAND], X[:, :, ve.X_OUTSIDE], table.sum(2)
    for k in range(3):
        x[:, 156 + 4 * k:160 + 4 * k] = S[:, k + 1][:, [ve.S_VOID + ve.SUIT_CODE[s] for s in "CDSH"]]
    played, winning, leader = (G[:, c].astype(int) for c in (ve.G_TRICK_PLAYS, ve.G_WINNING, ve.G_LEADER))
    on = played > 0
    led = SUIT[table[i, :, leader].argmax(1)]
    x[i[on], 168 + winning[on]] = 1
    x[i, 172 + played] = 1
    x[i[on], 176 + led[on]] = 1
    for k in range(4):
        c = won[:, :, k]
        pig, sheep, doubler, hearts, value = c[:, PIG], c[:, SHEEP], c[:, DOUBLER], c[:, 39:].sum(1), (c[:, 39:] * HEART_VALUE).sum(1)
        x[:, 180 + 5 * k:185 + 5 * k] = np.stack([pig, sheep, doubler, hearts, value / 100], 1)
        factor = np.where(doubler > 0, 1 + G[:, ve.G_MULT_EXP] * exposed[:, DOUBLER] + G[:, ve.G_MULT_GET] * doubler, 1)
        score = -value * 2 ** exposed[:, 51] - 100 * pig * 2 ** exposed[:, PIG] + 100 * sheep * 2 ** exposed[:, SHEEP]
        x[:, 200 + k] = np.where(pig + sheep + hearts > 0, score * factor, 0) / 100
    x[:, 204:208] = exposed[:, [PIG, SHEEP, DOUBLER, 51]]
    x[:, 208], x[:, 209] = x[:, 0:52].sum(1) / 26, G[:, ve.G_FIRST_ROUND]
    top = np.where(SUIT[None] == led[:, None], (x[:, 104:156] > 0) * RANK[None], 0).max(1)
    return np.clip(x, -10, 10), led, on, top


def plays(A: np.ndarray, own: np.ndarray, led, on, top) -> np.ndarray:
    """Candidate plays (54 counts each; `own`: their position) -> first card, second card or 52, how it is made 0..2, pair 0/1."""
    counts, m = A[:, ROWS].astype(int), np.arange(len(A))
    a = counts.argmax(1)
    counts[m, a] -= 1
    b = np.where(counts.sum(1) > 0, counts.argmax(1), NO_CARD)
    pair = a == b
    takes = (SUIT[a] == led[own]) & (RANK[a] > top[own]) & ((b == NO_CARD) | pair)
    return np.stack([a, b, np.where(~on[own], 0, np.where(takes, 1, 2)), pair], 1)


def scores(w: Dict[str, np.ndarray], x: np.ndarray, own: np.ndarray, p: np.ndarray) -> np.ndarray:
    """The network in numpy; dh_playout_net.c computes the same (test_dh_ai_v3.py)."""
    h = np.maximum(x @ w["a.weight"].T + w["a.bias"], 0)
    h = np.maximum(h @ w["b.weight"].T + w["b.bias"], 0)
    h = np.concatenate([h, np.ones((len(h), 1), h.dtype)], 1)[own]
    first, second, how = p[:, 0], p[:, 1], 53 * p[:, 2]
    e = w["E.weight"][how + first] + w["P.weight"][how + first] * p[:, 3:] + w["E.weight"][how + second] * (second != NO_CARD)[:, None]
    return (e * h).sum(1)


def read(path: str):
    from .train import is_val
    with np.load(path) as z:
        n = z["K"].astype(int)
        x, *trick = features(z["X"], z["S"], z["G"].astype(np.float32))
        return x.astype(np.float16), plays(z["A"], np.repeat(np.arange(len(n)), n), *trick).astype(np.int16), n, z["R"][:, 0], is_val(z["seed"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True, help="folders of search-labelled dh positions")
    p.add_argument("--out", required=True, help="the network, an .npz file")
    p.add_argument("--init", help="start from this network instead of random weights")
    p.add_argument("--hidden", type=int, nargs=2, default=(128, 64), help="at most 256 128; larger is better and slower")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--device", default="")
    a = p.parse_args()
    import multiprocessing as mp
    import torch
    from torch import nn
    device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    files = sorted(f for d in a.data for f in glob.glob(f"{d}/*.npz") if ".tmp" not in f)
    with mp.get_context("spawn").Pool(4) as pool:
        x, cards, n, value, val = (np.concatenate(c) for c in zip(*pool.imap(read, files, 4)))
    if n.max() > SLOTS:
        raise SystemExit(f"at most {SLOTS} plays per position")
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    row, slot = np.repeat(np.arange(len(n)), n), np.arange(len(value)) - np.repeat(start, n)
    table = np.full((len(n), SLOTS, 4), (NO_CARD, NO_CARD, 0, 0), np.int16)
    loss, real = np.zeros((len(n), SLOTS), np.float32), np.zeros((len(n), SLOTS), bool)
    table[row, slot], real[row, slot] = cards, True
    loss[row, slot] = np.maximum.reduceat(value, start)[row] - value
    tensors = [torch.from_numpy(t) for t in (x, table, loss, real)]

    class Net(nn.Module):
        def __init__(self, n1, n2):
            super().__init__()
            self.a, self.b = nn.Linear(N_IN, n1), nn.Linear(n1, n2)
            self.E, self.P = nn.Embedding(159, n2 + 1), nn.Embedding(159, n2 + 1)
            self.E.weight.data *= 0.1
            self.P.weight.data *= 0.1

        def forward(self, x, t):
            h = torch.relu(self.b(torch.relu(self.a(x))))
            h = torch.cat([h, torch.ones_like(h[:, :1])], 1)[:, None]
            first, second, how = t[..., 0], t[..., 1], 53 * t[..., 2]
            e = self.E(how + first) + self.P(how + first) * t[..., 3:] + self.E(how + second) * (second != NO_CARD)[..., None]
            return (e * h).sum(-1)

    torch.manual_seed(0)
    if a.init:
        with np.load(a.init) as f:
            state = {k: torch.from_numpy(f[k]) for k in f.files}
        net = Net(*(state[k].shape[0] for k in ("a.weight", "b.weight")))
        net.load_state_dict(state)
    else:
        net = Net(*a.hidden)
    net.to(device)
    train, held_out, batch = np.flatnonzero(~val), np.flatnonzero(val), 2048
    steps = a.epochs * (len(train) // batch)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)

    def load(index):
        x, t, d, ok = (v[index].to(device) for v in tensors)
        return x.float(), t.long(), d, ok

    def report(when):
        lost = []
        with torch.no_grad():
            for k in range(0, len(held_out), 8192):
                x, t, d, ok = load(held_out[k:k + 8192])
                lost.append(d.gather(1, net(x, t).masked_fill(~ok, -1e9).argmax(1, True))[:, 0].cpu().numpy())
        lost = np.concatenate(lost)
        print(f"{when}: loss per move {lost.mean():.2f} +- {lost.std() / len(lost) ** 0.5:.2f}, best play {(lost == 0).mean():.3f}, "
              f"{time.time() - clock:.0f} s", flush=True)

    print(f"{len(train)} positions, {len(held_out)} held out; loss per move of the hand-written rule {loss[held_out, 0].mean():.2f}", flush=True)
    clock, rng = time.time(), np.random.default_rng(0)
    if a.init:
        report("at the start")
    for epoch in range(a.epochs):
        order = rng.permutation(train)
        for k in range(len(train) // batch):
            x, t, d, ok = load(np.sort(order[k * batch:(k + 1) * batch]))
            q, m = net(x, t), ok.float()
            chance, count = torch.softmax(q.masked_fill(~ok, -1e9), 1), m.sum(1, True)
            centred = (q * m - (q * m).sum(1, True) / count) * m
            target = -(d - (d * m).sum(1, True) / count) / 50
            fit = (nn.functional.smooth_l1_loss(centred, target, reduction="none") * m).sum(1) / count[:, 0]
            opt.zero_grad()
            ((chance * d).sum(1).mean() / 25 + 0.1 * fit.mean()).backward()
            opt.step()
            schedule.step()
        report(f"epoch {epoch + 1}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **{k: v.cpu().numpy() for k, v in net.state_dict().items()})


if __name__ == "__main__":
    main()
