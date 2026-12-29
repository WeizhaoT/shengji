"""Network, public-information prior, suit augmentation and losses (PyTorch)."""
from __future__ import annotations

import itertools
import json
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import vector_encoder as ve
from .runtime import STATE

# Ways to split up to two copies of a card among seats 1, 2, 3 and the kitty.
# With one copy left only the first four classes are used, one per destination.
PAIRS = [(i, j) for i in range(4) for j in range(i, 4)]
SIZES = {"S": (48, 128, 96, 64), "M": (128, 384, 256, 128), "L": (256, 1024, 512, 256)}  # GRU, fc1, fc2, action
T_SIZES = {"T1": (128, 4), "T5": (256, 6), "T20": (512, 6), "T75": (1024, 6)}  # width, layers; about 1-75M parameters
MAX_EVENTS = 256
N_QUANTILES = 20


class _Net(nn.Module):
    """Input scaling (stored with the weights) and export, shared by both architectures."""

    def _add_scaling(self) -> None:
        for name, n, fill in (("x_mean", STATE, 0), ("x_std", STATE, 1), ("a_mean", ve.A_DIM, 0),
                              ("a_std", ve.A_DIM, 1), ("h_scale", ve.H_DIM, 1)):
            self.register_buffer(name, torch.full((n,), float(fill)))

    def _scaled(self, b):
        x = torch.cat([b["X"].flatten(1), b["S"].flatten(1), b["G"]], 1)
        return (((x - self.x_mean) / self.x_std).clamp(-6, 6), b["H"] / self.h_scale,
                ((b["A"] - self.a_mean) / self.a_std).clamp(-6, 6))

    def export(self, path: str, extra: Optional[dict] = None) -> None:
        arrays = {k: v.detach().float().cpu().numpy() for k, v in self.state_dict().items()}
        np.savez(path, config=np.array(json.dumps({**self.config, **(extra or {})})), **arrays)


class CardNet(_Net):
    """GRU over the history, two dense layers for the state, one small network per candidate play."""

    def __init__(self, game: str, size: str = "S", dropout: float = 0.1):
        super().__init__()
        g, a, b, c = SIZES[size]
        self.config = {"game": game, "size": size, "arch": "gru", "gru": g}
        self.gru = nn.GRU(ve.H_DIM, g, batch_first=True)
        self.fc1, self.fc2 = nn.Linear(STATE + g, a), nn.Linear(a, b)
        self.belief, self.value = nn.Linear(b, ve.N_CARDS * 10), nn.Linear(b, 4)
        self.act_z, self.act_a = nn.Linear(b, c), nn.Linear(ve.A_DIM, c)
        self.act_fc, self.act_out = nn.Linear(c, c), nn.Linear(c, 1 + N_QUANTILES)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.belief.weight)  # start exactly at the public-information prior
        nn.init.zeros_(self.belief.bias)
        self._add_scaling()

    def forward(self, b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        n = len(b["X"])
        x, h, a = self._scaled(b)
        states, _ = self.gru(h)
        last = states[torch.arange(n, device=x.device), (b["H_len"] - 1).clamp(min=0)]
        last = last * (b["H_len"] > 0)[:, None]
        z = self.drop(F.relu(self.fc1(torch.cat([x, last], 1))))
        z = self.drop(F.relu(self.fc2(z)))
        q = self.act_out(F.relu(self.act_fc(F.relu(self.act_z(z)[:, None] + self.act_a(a)))))
        return {"belief": self.belief(z).view(n, ve.N_CARDS, 10), "value": self.value(z), "adv": q[..., 0], "quantiles": q[..., 1:]}


class Block(nn.Module):
    def __init__(self, d: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = max(1, d // 64), dropout
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x, mask):
        n, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + F.dropout(self.proj(y.transpose(1, 2).reshape(n, t, d)), self.dropout, self.training)
        return x + F.dropout(self.down(F.relu(self.up(self.ln2(x)))), self.dropout, self.training)


class CardTransformer(_Net):
    """One token for the table, 54 for card faces, one per history event and one per candidate play.

    State tokens never look at candidates and candidates never look at each other, so the score of a
    play does not depend on which other plays were listed.
    """

    def __init__(self, game: str, size: str = "T5", dropout: float = 0.1):
        super().__init__()
        d, layers = T_SIZES[size]
        self.config = {"game": game, "size": size, "arch": "transformer", "layers": layers, "heads": max(1, d // 64)}
        self.in_table, self.in_card = nn.Linear(STATE - ve.N_CARDS * ve.X_DIM, d), nn.Linear(ve.X_DIM, d)
        self.in_event, self.in_play = nn.Linear(ve.H_DIM, d), nn.Linear(ve.A_DIM, d)
        self.card_id, self.event_id = nn.Parameter(torch.randn(ve.N_CARDS, d) * 0.02), nn.Parameter(torch.randn(MAX_EVENTS, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.belief, self.value, self.act_out = nn.Linear(d, 10), nn.Linear(d, 4), nn.Linear(d, 1 + N_QUANTILES)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        for block in self.blocks:
            for m in (block.proj, block.down):
                nn.init.normal_(m.weight, std=0.02 / (2 * layers) ** 0.5)
        nn.init.zeros_(self.belief.weight)
        self._add_scaling()

    def forward(self, b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        x, h, a = self._scaled(b)
        n, events, plays, cards = len(x), h.shape[1], a.shape[1], ve.N_CARDS * ve.X_DIM
        tokens = torch.cat([
            self.in_table(x[:, cards:])[:, None], self.in_card(x[:, :cards].view(n, ve.N_CARDS, ve.X_DIM)) + self.card_id,
            self.in_event(h) + self.event_id[:events], self.in_play(a)], 1)
        state = 1 + ve.N_CARDS + events
        mask = torch.zeros(n, state + plays, state + plays, dtype=torch.bool, device=x.device)
        mask[:, :, :1 + ve.N_CARDS] = True
        mask[:, :, 1 + ve.N_CARDS:state] = (torch.arange(events, device=x.device) < b["H_len"][:, None])[:, None]
        mask[:, state:, state:] = torch.eye(plays, dtype=torch.bool, device=x.device)
        for block in self.blocks:
            tokens = block(tokens, mask[:, None])
        tokens = self.ln(tokens)
        q = self.act_out(tokens[:, state:])
        return {"belief": self.belief(tokens[:, 1:1 + ve.N_CARDS]), "value": self.value(tokens[:, 0]),
                "adv": q[..., 0], "quantiles": q[..., 1:]}


def make_net(game: str, size: str, dropout: float) -> _Net:
    return (CardTransformer if size in T_SIZES else CardNet)(game, size, dropout)


def fit_scaling(net: _Net, b: Dict[str, torch.Tensor]) -> None:
    """Input scaling from a sample of raw training data; pooled over cards so suits can be permuted."""
    X, S = b["X"], b["S"]
    parts = [(X.mean((0, 1)).repeat(ve.N_CARDS), X.std((0, 1)).repeat(ve.N_CARDS)),
             (S.mean(0).flatten(), S.std(0).flatten()), (b["G"].mean(0), b["G"].std(0))]
    net.x_mean.copy_(torch.cat([m for m, _ in parts]))
    net.x_std.copy_(torch.cat([s for _, s in parts]).clamp(min=0.05))
    used = b["A"][b["A_mask"]]
    a_mean, a_std = used.mean(0), used.std(0)
    a_mean[:ve.N_CARDS], a_std[:ve.N_CARDS] = a_mean[:ve.N_CARDS].mean(), used[:, :ve.N_CARDS].std()
    net.a_mean.copy_(a_mean)
    net.a_std.copy_(a_std.clamp(min=0.05))
    scale = b["H"].abs().amax((0, 1)).clamp(min=1)
    scale[:ve.N_CARDS] = 2
    net.h_scale.copy_(scale)


# ---------------------------------------------------------------- hidden cards

def prior_logits(b: Dict[str, torch.Tensor]) -> torch.Tensor:
    """log P(split of each unseen card) from hard public facts; impossible splits are -1e4.

    Starts proportional to free hand slots, then rescales until every card is placed and every hand is
    full (Sinkhorn). Uses hand sizes, voids, missing pairs and known holdings, no hand-tuned habit.
    """
    X, S, G = b["X"].double() if b["X"].device.type != "mps" else b["X"], b["S"], b["G"]
    n, dev = len(X), X.device
    cap = torch.cat([S[:, 1:, ve.S_HAND], G[:, [ve.G_HIDDEN_KITTY]].clamp(min=0)], 1).to(X.dtype)
    known = torch.cat([X[:, :, ve.X_MIN_HELD + 1:ve.X_MIN_HELD + 4], X.new_zeros(n, ve.N_CARDS, 1)], 2)
    unseen = X[:, :, ve.X_OUTSIDE]
    suit = X[:, :, ve.X_SUIT].long().clamp(0, 4)
    row = torch.arange(n, device=dev)[:, None]
    kitty = X.new_zeros(n, ve.N_CARDS)
    void = torch.stack([S[row, r, ve.S_VOID + suit].to(X.dtype) for r in (1, 2, 3)] + [kitty], 2)
    no_pair = torch.stack([S[row, r, ve.S_NO_PAIR + suit].to(X.dtype) for r in (1, 2, 3)] + [kitty], 2) > 0
    free = (unseen - known.sum(2)).clamp(min=0)
    slots = (cap - known.sum(1)).clamp(min=0)
    w = (1 - void) * (cap[:, None] > 0) * slots[:, None]
    for _ in range(40):
        w = w * (free / w.sum(2).clamp(min=1e-9))[..., None]
        w = w * (slots / w.sum(1).clamp(min=1e-9))[:, None]
    p = w / w.sum(2, keepdim=True).clamp(min=1e-9)
    two = []
    for i, j in PAIRS:
        count = X.new_zeros(4)
        count[i] += 1
        count[j] += 1
        rest = count - known
        ok = (rest >= 0).all(2) & ~(no_pair[:, :, i] if i == j else torch.zeros_like(unseen, dtype=torch.bool))
        both = p[:, :, i] * p[:, :, j] * (1 if i == j else 2)
        one = (p * (rest == 1)).sum(2)
        two.append(ok * torch.where(free >= 2, both, torch.where(free >= 1, one, torch.ones_like(one))))
    single = torch.where((known.sum(2) > 0)[..., None], known, p)
    single = torch.cat([single, single.new_zeros(n, ve.N_CARDS, 6)], 2)
    P = torch.where((unseen >= 2)[..., None], torch.stack(two, 2), single * (unseen == 1)[..., None])
    P = P / P.sum(2, keepdim=True).clamp(min=1e-9)
    return torch.where(P > 0, P.clamp(min=1e-9).log(), torch.full_like(P, -1e4)).float()


def belief_target(Y: torch.Tensor):
    """(class index, mask of cards that are still unseen) from true hidden counts."""
    total = Y.sum(2)
    lookup = torch.zeros(3, 3, 3, 3, dtype=torch.long, device=Y.device)
    for c, (i, j) in enumerate(PAIRS):
        k = [0, 0, 0, 0]
        k[i] += 1
        k[j] += 1
        lookup[tuple(k)] = c
    y = Y.long()
    pair = lookup[y[..., 0], y[..., 1], y[..., 2], y[..., 3]]
    return torch.where(total == 2, pair, y.argmax(2)), total > 0


# ---------------------------------------------------------------- suit augmentation (Shengji only)

PERMS = list(itertools.permutations(range(4)))


def permute_suits(b: Dict[str, torch.Tensor], perm: Sequence[int]) -> Dict[str, torch.Tensor]:
    """Relabel the suits everywhere: new suit k is old suit perm[k]. Exact symmetry of Shengji only."""
    dev = b["X"].device
    cards = torch.tensor([13 * perm[k // 13] + k % 13 for k in range(52)] + [52, 53], device=dev)
    inverse = [perm.index(k) for k in range(4)]
    code = torch.tensor([0] + [1 + i for i in inverse] + [5, -1], dtype=b["X"].dtype, device=dev)
    by_suit = torch.tensor([0] + [1 + o for o in perm], device=dev)

    def relabel(v):
        return code[torch.where(v < 0, torch.full_like(v, 6), v).long()]

    out = dict(b)
    out["X"], out["Y"] = b["X"][:, cards].clone(), b["Y"][:, cards]
    out["X"][..., ve.X_SUIT] = relabel(out["X"][..., ve.X_SUIT])
    out["S"], out["G"], out["H"], out["A"] = b["S"].clone(), b["G"].clone(), b["H"].clone(), b["A"].clone()
    for start in (ve.S_VOID, ve.S_NO_PAIR):
        out["S"][..., start:start + 5] = b["S"][..., start + by_suit]
    out["G"][:, ve.G_TRUMP_SUIT] = relabel(b["G"][:, ve.G_TRUMP_SUIT])
    out["H"][..., :ve.N_CARDS] = b["H"][..., cards]
    out["H"][..., ve.H_SUIT] = torch.where(b["H"][..., ve.H_TYPE] > 0, relabel(b["H"][..., ve.H_SUIT]), b["H"][..., ve.H_SUIT])
    out["A"][..., :ve.N_CARDS] = b["A"][..., cards]
    return out


# ---------------------------------------------------------------- losses

VALUE_SCALE = {"dh": (400.0, 400.0, 400.0, 400.0), "sj": (1.0, 1.0, 40.0, 1.0)}
UTILITY_SCALE = {"dh": 100.0, "sj": 1.0}
GATES = {"dh": (0, 5, 10, 20, 40), "sj": (0, 0.02, 0.05, 0.1, 0.2)}  # points per frame / levels per hand


# Shengji: levels credited per 100 defenders' points (plus for the defenders, minus for the dealer's team).
# Levels are the goal. The points only separate plays that lead to equal levels, so keep this weight small: a play with a
# real chance of a level must not lose to a play that surely takes a few points. 0.25 is also what the search AI uses.
POINTS_WEIGHT = 0.25


def utility(game: str, R: torch.Tensor) -> torch.Tensor:
    if game == "dh":
        u = R[..., 0] - R[..., 1:].mean(-1)
    else:
        u = R[..., 0] + 0.5 * R[..., 1] + POINTS_WEIGHT * R[..., 2] / 100
    return u / UTILITY_SCALE[game]


def losses(net: _Net, b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Per-batch mean losses. Play 0 is the rollout policy's own choice."""
    game, out = net.config["game"], net(b)
    mask = b["A_mask"].float()
    n_actions = mask.sum(1).clamp(min=1)

    def centred(v):
        return (v - ((v * mask).sum(1) / n_actions)[:, None]) * mask

    u = utility(game, b["R"])
    # Advantages: only differences between plays of the same true deal are fitted.
    adv = ((centred(out["adv"].float()) - centred(u)) ** 2).sum() / mask.sum()
    scale = torch.tensor(VALUE_SCALE[game], device=u.device)
    value = ((out["value"].float() - b["R"][:, 0] / scale) ** 2).mean()
    tau = (torch.arange(N_QUANTILES, device=u.device) + 0.5) / N_QUANTILES
    err = u[..., None] - out["quantiles"].float()
    quant = (torch.maximum(tau * err, (tau - 1) * err).mean(-1) * mask).sum() / mask.sum()
    target, live = belief_target(b["Y"])
    prior = prior_logits(b)
    logits = torch.where(prior > -1e3, out["belief"].float() + prior, prior)
    belief = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
    n_live = live.sum().clamp(min=1)
    prior_nll = F.cross_entropy(prior.transpose(1, 2), target, reduction="none")
    # One-step improvement over the rollout policy on held-out deals, if the network overrides it only
    # when the predicted advantage exceeds a gate. Used to choose the agent's `gate` option.
    lead, pick = out["adv"].float().masked_fill(~b["A_mask"], -1e9).max(1)
    lead, better = lead - out["adv"][:, 0].float(), u.gather(1, pick[:, None])[:, 0] - u[:, 0]
    gains = {f"gain@{g:g}": (better * (lead * UTILITY_SCALE[game] > g)).mean() * UTILITY_SCALE[game] for g in GATES[game]}
    return {
        "adv": adv, "value": value, "quant": quant, "belief": (belief * live).sum() / n_live,
        "prior_nll": (prior_nll * live).sum() / n_live, "adv_null": (centred(u) ** 2).sum() / mask.sum(),
        **gains,
    }
