"""Trains the playout network of dh_ai_v5.py, which looks at every play by itself.

  python -m training.dh_facts --data training/data/dh_new --first training/data/dh_old --out training/runs/facts.npz

--data: search-labelled positions (`training.selfplay --labels search`), best judged by playouts of the newest network; --first: older labels,
only for a first training; --init: start from this network instead. Inputs, loss and the printed "loss per move" are those of
training/playout_net.py. The network has two parts:

* the first sees the position (playout_net.features): a, b with ReLU; its few outputs say what matters at this table;
* the second scores one play from `card_facts` of its cards (added up for two cards; once more, with other weights, if the play takes the
  trick), `table_facts`, the first part's outputs and a learned vector for every card (E): c, d with ReLU, e.

dh_playout_net.c computes the same (test_dh_ai_v5.py). Only matches decide whether a lower loss makes the search stronger.
"""
from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path
from typing import Dict

import numpy as np

from .playout_net import DOUBLER, HEART_VALUE, NO_CARD, N_IN, PIG, RANK, SHEEP, SLOTS, SUIT, read

SIZES = (128, 32, 64, 32)
CARD_VECTOR = 12
HEART = np.concatenate([np.zeros(39), HEART_VALUE / 50]).astype(np.float32)


def _lib(x):
    """numpy or torch, and a function that brings a constant array to where x is: the facts are written once for both."""
    if isinstance(x, np.ndarray):
        return np, lambda a: a
    import torch
    return torch, lambda a: torch.as_tensor(a, device=x.device)


def card_facts(x, own, card):
    """28 facts about each card (NO_CARD: zeros); `own`: the row of x that it belongs to, same shape as `card`."""
    lib, to = _lib(x)
    is_card, c = card != NO_CARD, card - (card == NO_CARD) * 1
    s, r = to(SUIT)[c], to(RANK)[c] - 2
    lower, same, higher = [], [], []
    for first in (52, 0, 104):  # unseen, hand, table
        n = x[:, first:first + 52].reshape(-1, 4, 13)
        up_to = n.cumsum(-1)
        same.append(n[own, s, r])
        lower.append(up_to[own, s, r] - same[-1])
        higher.append(up_to[own, s, 0 * s + 12] - up_to[own, s, r])
    unseen, hand, table = (a + b + c for a, b, c in zip(lower, same, higher))
    facts = [higher[0] / 4, lower[0] / 4, same[0] / 4, higher[1] / 4, lower[1] / 4, hand / 4, higher[2] / 4, table / 4, r / 8,
             higher[0] == 0, unseen == 0, hand == 1, lower[1] == 0,
             c == PIG, c == SHEEP, c == DOUBLER, s == 3, (s == 2) & (r > 10), (s == 1) & (r > 9), (s == 0) & (r > 8), to(HEART)[c],
             s == 0, s == 1, s == 2, s == 3, *(x[own, 156 + 4 * k + s] for k in range(3))]
    return lib.stack([f * is_card * 1.0 for f in facts], -1)


def table_facts(x):
    """61 facts about each position."""
    lib, to = _lib(x)
    heart, groups = to(HEART), []
    for first in (104, 52, 0):  # table, unseen, hand
        n = x[:, first:first + 52]
        groups.append(lib.stack([n[:, PIG], n[:, SHEEP], n[:, DOUBLER], n[:, 39:].sum(1) / 4, (n * heart).sum(1)], 1))
    return lib.concatenate([*groups, x[:, 200:204] / 2, x[:, 180:200], x[:, 204:210], x[:, 168:180], x[:, 172:176]], 1)


def inputs(x, own, p):
    """What the second part sees of each play apart from the first part's outputs and the card's vector. p: playout_net.plays."""
    lib, _ = _lib(x)
    first, second, how, pair = (p[..., k] for k in range(4))
    cards = card_facts(x, own, first) + card_facts(x, own, second)
    made = lib.stack([(how == 0) * 1.0, (how == 1) * 1.0, (how == 2) * 1.0, pair * 1.0, (second != NO_CARD) * 1.0], -1)
    return lib.concatenate([made, cards, cards * (how == 1)[..., None], table_facts(x)[own]], -1)


def scores(w: Dict[str, np.ndarray], x: np.ndarray, own: np.ndarray, p: np.ndarray) -> np.ndarray:
    """The network in numpy, for tests."""
    h = np.maximum(np.maximum(x @ w["a.weight"].T + w["a.bias"], 0) @ w["b.weight"].T + w["b.bias"], 0)
    at = 53 * p[:, 2]
    vector = w["E.weight"][at + p[:, 0]] + w["E.weight"][at + p[:, 1]] * (p[:, 1] != NO_CARD)[:, None]
    y = np.concatenate([inputs(x, own, p), h[own], vector], 1)
    y = np.maximum(np.maximum(y @ w["c.weight"].T + w["c.bias"], 0) @ w["d.weight"].T + w["d.bias"], 0)
    return 3 * (y @ w["e.weight"][0] + w["e.bias"][0])


def load(folders, pool):
    """(x, plays, loss of each play, which places hold a play, held out) with SLOTS places per position."""
    files = sorted(f for d in folders for f in glob.glob(f"{d}/*.npz") if ".tmp" not in f)
    x, cards, n, value, val = (np.concatenate(c) for c in zip(*pool.imap(read, files, 4)))
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    row, slot = np.repeat(np.arange(len(n)), n), np.arange(len(value)) - np.repeat(start, n)
    table = np.full((len(n), SLOTS, 4), (NO_CARD, NO_CARD, 0, 0), np.int8)
    loss, real = np.zeros((len(n), SLOTS), np.float32), np.zeros((len(n), SLOTS), bool)
    ok = slot < SLOTS
    table[row[ok], slot[ok]], real[row[ok], slot[ok]] = cards[ok], True
    loss[row[ok], slot[ok]] = (np.maximum.reduceat(value, start)[row] - value)[ok]
    return x, table, loss, real, val


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True, help="folders of search-labelled dh positions")
    p.add_argument("--first", nargs="+", default=[], help="folders of older labels for a first training")
    p.add_argument("--out", required=True, help="the network, an .npz file")
    p.add_argument("--init", help="start from this network instead of random weights")
    p.add_argument("--epochs", type=int, nargs=2, default=(9, 12), help="of the first training and of the second")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="")
    a = p.parse_args()
    import multiprocessing as mp
    import torch
    from torch import nn
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    with mp.get_context("spawn").Pool(a.workers) as pool:
        first, data = (load(d, pool) if d else None for d in (a.first, a.data))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            n1, n2, n3, n4 = SIZES
            self.a, self.b, self.E = nn.Linear(N_IN, n1), nn.Linear(n1, n2), nn.Embedding(159, CARD_VECTOR)
            self.c, self.d, self.e = nn.Linear(122 + n2 + CARD_VECTOR, n3), nn.Linear(n3, n4), nn.Linear(n4, 1)

        def forward(self, x, t):
            own, at = torch.arange(len(t), device=t.device)[:, None].expand(t.shape[:2]), 53 * t[..., 2]
            h = torch.relu(self.b(torch.relu(self.a(x))))[own]
            vector = self.E(at + t[..., 0]) + self.E(at + t[..., 1]) * (t[..., 1:2] != NO_CARD)
            return 3 * self.e(torch.relu(self.d(torch.relu(self.c(torch.cat([inputs(x, own, t).float(), h, vector], -1))))))[..., 0]

    torch.manual_seed(a.seed)
    net = Net()
    if a.init:
        with np.load(a.init) as f:
            net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    net.to(device)
    held_out = [torch.from_numpy(v[data[4]]).to(device) for v in data[:4]]

    def report(when, clock):
        lost = []
        with torch.no_grad():
            for x, t, d, ok in zip(*(v.split(8192) for v in held_out)):
                lost.append(d.gather(1, net(x.float(), t.long()).masked_fill(~ok, -1e9).argmax(1, True))[:, 0])
        lost = torch.cat(lost)
        print(f"{when}: loss per move {lost.mean():.2f} +- {lost.std() / len(lost) ** 0.5:.2f}, {time.time() - clock:.0f} s", flush=True)

    def fit(name, data, epochs, lr, batch, soft=15.0):
        train, clock = [torch.from_numpy(v[~data[4]]).to(device) for v in data[:4]], time.time()
        n = len(train[0])
        print(f"{name}: {n} positions, {len(held_out[0])} held out of the newest", flush=True)
        opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(epochs * (n // batch), 1), pct_start=0.1)
        for epoch in range(epochs):
            order = torch.randperm(n, device=device)
            for k in range(n // batch):
                x, t, d, ok = (v[order[k * batch:(k + 1) * batch]] for v in train)
                q, m = net(x.float(), t.long()), ok.float()
                chance, count = torch.softmax(q.masked_fill(~ok, -1e9), 1), m.sum(1, True)
                good = torch.softmax((-d / soft).masked_fill(~ok, -1e9), 1)
                centred, target = (q * m - (q * m).sum(1, True) / count) * m, -(d - (d * m).sum(1, True) / count) / 50
                points = (nn.functional.smooth_l1_loss(centred, target, reduction="none") * m).sum(1) / count[:, 0]
                loss = (chance * d).sum(1) / 25 - soft / 12.5 * (good * torch.log(chance + 1e-9)).sum(1) + 0.1 * points
                opt.zero_grad(set_to_none=True)
                loss.mean().backward()
                opt.step()
                schedule.step()
            if epoch % 3 == 2 or epoch == epochs - 1:
                report(f"  epoch {epoch + 1}", clock)

    if a.init:
        report("at the start", time.time())
    if first:
        fit("first training", first, a.epochs[0], 2e-3, 2048)
    fit("training", data, a.epochs[1], 7e-4 if first or a.init else 2e-3, 1024)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **{k: v.cpu().numpy() for k, v in net.state_dict().items()})


if __name__ == "__main__":
    main()
