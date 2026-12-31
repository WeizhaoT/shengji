"""Trains the small network that plays the four seats inside the Shengji search (shengji_ai_v13.py, sj_playout_net.c).

  python -m training.sj_playout_net --data training/data/sj_a training/data/sj_b --out training/runs/sj_playout.npz

--data: search-labelled positions from `training.selfplay --game sj --labels search`. The network learns to put its weight on plays that
the search rates close to the best. The printed "loss per move", in levels, is what its first choice costs against the search's best play
on deals not trained on; the first line shows the same for the hand-written rule that labelled first. Only matches decide whether the
search got stronger. Learned so far: 1024 x 256 units are a little better per move than 256 x 128 and equal in matches; more are useless.

Inputs (x, 250 numbers): hand 69, cards outside it 69, table 69 | known voids of the next, opposite and previous seat 15 (trump, then
side blocks) | winning seat 4 | plays on the table 4 | suit led 5 | points on the table / 10, two cards led, a pair led | dealer's seat 4 |
cards in hand / 25, defenders' points / 80, stage of the points 6. The 69 slots of a card: trump suit by rank 13, other cards of the trump
rank, main card of the trump rank, two jokers, and 13 for each side suit. Side suits are interchangeable, so training shuffles them.
Score of a play, h = second layer: sum of E[how, slot] . h over its cards + P[how, slot] . h over its pairs + T[how, kind] . h.
how: 0 leading, 1 winning the trick so far, 2 not. kind: 0 one card, 1 a pair, 2 pairs only, 3 anything else.
"""
from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path
from typing import Dict

import numpy as np

import vector_encoder as ve

N_IN, SLOTS = 250, 69
SUIT = np.array([ve.SUIT_CODE[c[-1]] if len(c) == 2 and c[-1] in "CDSH" else 0 for c in ve.CARDS])
RANK = np.array([ve.RANK_ALIASES.index(c[0]) if s else 0 for c, s in zip(ve.CARDS, SUIT)])
SMALL, BIG = (np.array([c == joker for c in ve.CARDS]) for joker in (ve.SMALL_JOKER, ve.BIG_JOKER))


def slots(X: np.ndarray, trump: np.ndarray, block: np.ndarray):
    """(slot, suit in play) of every card of vector_encoder.CARDS. block[position, suit code]: 1..4 for the side suits."""
    suit, i = X[:, :, ve.X_SUIT].astype(int), np.arange(len(X))[:, None]
    level = (suit == 0) & (SUIT[None] > 0) & (X[:, :, ve.X_ORDER] >= 12)
    main = level & ((SUIT[None] == trump[:, None]) | ((trump == 5) | (trump < 1))[:, None])
    slot = np.where(suit == 0, np.where(main, 14, np.where(level, 13, RANK[None])), 17 + 13 * (block[i, suit] - 1) + RANK[None])
    slot[:, SMALL], slot[:, BIG] = 15, 16
    return slot, suit


def by_slot(slot: np.ndarray, counts: np.ndarray) -> np.ndarray:
    n = len(slot)
    return np.bincount((np.arange(n)[:, None] * SLOTS + slot).ravel(), counts.astype(float).ravel(), n * SLOTS).reshape(n, SLOTS).astype(np.float32)


def features(X: np.ndarray, S: np.ndarray, G: np.ndarray, block: np.ndarray) -> Dict[str, np.ndarray]:
    """vector_encoder's arrays of n positions -> x, and what `plays` needs: slot, suit, order, cards led, suit and order of the best play."""
    X, G, n = X.astype(np.float32), G.astype(np.float32), len(X)
    i, x = np.arange(n), np.zeros((n, N_IN), np.float32)
    slot, suit = slots(X, G[:, ve.G_TRUMP_SUIT].astype(int), block)
    table, order = X[:, :, ve.X_TABLE:ve.X_TABLE + 4], X[:, :, ve.X_ORDER]
    x[:, :69], x[:, 69:138], x[:, 138:207] = (by_slot(slot, c) for c in (X[:, :, ve.X_HAND], X[:, :, ve.X_OUTSIDE], table.sum(2)))
    for k in range(3):
        x[:, 207 + 5 * k] = S[:, k + 1, ve.S_VOID]
        for c in range(1, 5):
            at = block[:, c] > 0
            x[i[at], 207 + 5 * k + block[at, c]] = S[at, k + 1, ve.S_VOID + c]
    played, winning = G[:, ve.G_TRICK_PLAYS].astype(int), G[:, ve.G_WINNING].astype(int)
    on = played > 0
    first = table[i, :, np.maximum(G[:, ve.G_LEADER].astype(int), 0)]
    led = suit[i, first.argmax(1)]
    cards = np.where(on, first.sum(1), 0).astype(int)
    x[i[on], 222 + winning[on]] = 1
    x[i, 226 + played] = 1
    x[i[on], 230 + np.where(led > 0, block[i, led], 0)[on]] = 1
    x[:, 235] = (table.sum(2) * X[:, :, ve.X_POINTS]).sum(1) / 10
    x[:, 236], x[:, 237] = cards == 2, (cards == 2) & (first.max(1) == 2)
    x[i, 238 + G[:, ve.G_DEALER].astype(int)] = 1
    score = G[:, ve.G_SCORE]
    x[:, 242], x[:, 243] = X[:, :, ve.X_HAND].sum(1) / 25, score / 80
    x[i, 244 + np.where(score <= 0, 0, np.clip(score // 40 + 1, 1, 5)).astype(int)] = 1
    best = np.where(table[i, :, np.maximum(winning, 0)] > 0, order, -1).argmax(1)
    return {"x": x, "slot": slot, "suit": suit, "order": order, "cards": cards,
            "best_suit": np.where(on, suit[i, best], -1), "best_order": np.where(on, order[i, best], -1)}


def plays(A: np.ndarray, own: np.ndarray, f: Dict[str, np.ndarray]):
    """Candidate plays (54 counts each; `own`: their position) -> cards by slot, pairs by slot, 4 * how + kind."""
    counts, m = A[:, :54].astype(int), np.arange(len(A))
    card, size, cards = counts.argmax(1), counts.sum(1), f["cards"][own]
    suit, order, best = f["suit"][own, card], f["order"][own, card], f["best_suit"][own]
    wins = (cards > 0) & (counts[m, card] == size) & (size == cards)
    wins &= ((suit == 0) & (best > 0)) | ((suit == best) & (order > f["best_order"][own]))
    pairs = (counts == 2).sum(1)
    kind = np.where(size == 1, 0, np.where((size == 2) & (pairs == 1), 1, np.where((size > 2) & (2 * pairs == size), 2, 3)))
    slot = f["slot"][own]  # two different cards of the trump rank share a slot without being a pair
    return by_slot(slot, counts), by_slot(slot, counts == 2), 4 * np.where(cards == 0, 0, np.where(wins, 1, 2)) + kind


def scores(w: Dict[str, np.ndarray], x: np.ndarray, own: np.ndarray, cards: np.ndarray, pairs: np.ndarray, how: np.ndarray) -> np.ndarray:
    """The network in numpy; sj_playout_net.c computes the same (test_shengji_ai_v13.py)."""
    h = np.maximum(x @ w["a.weight"].T + w["a.bias"], 0)
    h = np.maximum(h @ w["b.weight"].T + w["b.bias"], 0)
    h = np.concatenate([h, np.ones((len(h), 1), h.dtype)], 1)[own]
    shape, m = (3, SLOTS, h.shape[1]), how // 4
    e = np.einsum("nsk,ns->nk", w["E.weight"].reshape(shape)[m], cards) + np.einsum("nsk,ns->nk", w["P.weight"].reshape(shape)[m], pairs)
    return ((e + w["T.weight"][how]) * h).sum(1)


def read(job):
    """The positions of one file in which one card or a pair is to be answered, or anything led."""
    from .train import is_val
    path, seed = job
    rng = np.random.default_rng(seed)
    with np.load(path) as z:
        n = z["K"].astype(int)
        block = np.zeros((len(n), 5), int)
        block[:, 1:] = rng.permuted(np.tile(np.arange(1, 5), (len(n), 1)), axis=1)
        f = features(z["X"], z["S"], z["G"], block)
        own = np.repeat(np.arange(len(n)), n)
        cards, pairs, how = plays(z["A"], own, f)
        ok = (f["cards"] <= 2) & ~((f["cards"] == 2) & (f["x"][:, 237] == 0))
        keep = ok[own]
        return (f["x"][ok].astype(np.float16), cards[keep].astype(np.int8), pairs[keep].astype(np.int8), how[keep].astype(np.int8), n[ok],
                z["R"][:, 0][keep], is_val(z["seed"])[ok])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True, help="folders of search-labelled sj positions")
    p.add_argument("--out", required=True, help="the network, an .npz file")
    p.add_argument("--init", help="start from this network instead of random weights")
    p.add_argument("--hidden", type=int, nargs=2, default=(256, 128), help="sj_playout_net.c takes at most 256 128 (MAX1, MAX2)")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3, help="with --init 1e-3 is better")
    p.add_argument("--device", default="")
    a = p.parse_args()
    import multiprocessing as mp
    import torch
    from torch import nn
    device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    files = sorted(f for d in a.data for f in glob.glob(f"{d}/*.npz") if ".tmp" not in f)
    with mp.get_context("spawn").Pool(4) as pool:
        x, cards, pairs, how, n, value, val = (np.concatenate(c) for c in zip(*pool.imap(read, [(f, i) for i, f in enumerate(files)], 4)))
    start, most = np.concatenate([[0], np.cumsum(n)[:-1]]), int(n.max())
    row, place = np.repeat(np.arange(len(n)), n), np.arange(len(value)) - np.repeat(start, n)
    table, twos = (np.zeros((len(n), most, SLOTS), np.int8) for _ in range(2))
    kind = np.zeros((len(n), most), np.int8)
    loss, real = np.zeros((len(n), most), np.float32), np.zeros((len(n), most), bool)
    table[row, place], twos[row, place], kind[row, place], real[row, place] = cards, pairs, how, True
    loss[row, place] = np.maximum.reduceat(value, start)[row] - value
    tensors = [torch.from_numpy(t) for t in (x, table, twos, kind, loss, real)]

    class Net(nn.Module):
        def __init__(self, n1, n2):
            super().__init__()
            self.a, self.b = nn.Linear(N_IN, n1), nn.Linear(n1, n2)
            self.E, self.P, self.T = nn.Embedding(3 * SLOTS, n2 + 1), nn.Embedding(3 * SLOTS, n2 + 1), nn.Embedding(12, n2 + 1)
            for e in (self.E, self.P, self.T):
                e.weight.data *= 0.1

        def forward(self, x, c, q, k):
            h = torch.relu(self.b(torch.relu(self.a(x))))
            h = torch.cat([h, torch.ones_like(h[:, :1])], 1)
            at = (k // 4)[..., None].expand(-1, -1, SLOTS)
            card, pair = (torch.gather((h @ e.weight.T).view(-1, 3, SLOTS), 1, at) for e in (self.E, self.P))
            return (card * c).sum(-1) + (pair * q).sum(-1) + torch.gather(h @ self.T.weight.T, 1, k)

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
        x, c, q, k, d, ok = (v[index].to(device) for v in tensors)
        return x.float(), c.float(), q.float(), k.long(), d, ok

    def report(when):
        lost = []
        with torch.no_grad():
            for at in range(0, len(held_out), 8192):
                *play, d, ok = load(held_out[at:at + 8192])
                lost.append(d.gather(1, net(*play).masked_fill(~ok, -1e9).argmax(1, True))[:, 0].cpu().numpy())
        lost = np.concatenate(lost)
        print(f"{when}: loss per move {lost.mean():.4f} +- {lost.std() / len(lost) ** 0.5:.4f}, best play {(lost == 0).mean():.3f}, "
              f"{time.time() - clock:.0f} s", flush=True)

    print(f"{len(train)} positions, {len(held_out)} held out; loss per move of the hand-written rule {loss[held_out, 0].mean():.4f}", flush=True)
    clock, rng = time.time(), np.random.default_rng(0)
    if a.init:
        report("at the start")
    for epoch in range(a.epochs):
        order = rng.permutation(train)
        for at in range(len(train) // batch):
            *play, d, ok = load(np.sort(order[at * batch:(at + 1) * batch]))
            q, m = net(*play), ok.float()
            chance, count = torch.softmax(q.masked_fill(~ok, -1e9), 1), m.sum(1, True)
            centred = (q * m - (q * m).sum(1, True) / count) * m
            target = -(d - (d * m).sum(1, True) / count) * 10
            fit = (nn.functional.smooth_l1_loss(centred, target, reduction="none") * m).sum(1) / count[:, 0]
            opt.zero_grad()
            ((chance * d).sum(1).mean() * 20 + 0.1 * fit.mean()).backward()
            opt.step()
            schedule.step()
        report(f"epoch {epoch + 1}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **{k: v.cpu().numpy() for k, v in net.state_dict().items()})


if __name__ == "__main__":
    main()
