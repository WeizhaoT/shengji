"""Train a network on self-play shards and export numpy weights.

  python -m training.train --data training/data/dh_it0 --game dh --size M --out training/runs/dh_it0
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

import vector_encoder as ve
from . import model
from .model import PERMS, SIZES, T_SIZES, fit_scaling, losses, make_net, permute_suits
from .runtime import blank_unused

LOSS_WEIGHTS = {"adv": 1.0, "value": 0.5, "quant": 0.25, "belief": 0.1}


def load(paths: List[Path], game: str) -> Dict[str, np.ndarray]:
    """Concatenate shards and pad histories and action lists."""
    parts = []
    for p in paths:
        with np.load(p) as f:
            if json.loads(str(f["meta"]))["game"] != game:
                raise SystemExit(f"{p} is not a {game} shard")
            parts.append({k: f[k] for k in f.files if k != "meta"})
    d = {k: np.concatenate([q[k] for q in parts]) for k in ("X", "S", "G", "Y", "seed", "H_len", "K")}
    n, longest, widest = len(d["X"]), int(d["H_len"].max()), int(d["K"].max())
    d["H"] = np.zeros((n, longest, ve.H_DIM), np.float16)
    d["H"][np.arange(longest)[None] < d["H_len"][:, None]] = np.concatenate([q["H"] for q in parts])
    d["A_mask"] = np.arange(widest)[None] < d["K"][:, None]
    d["A"] = np.zeros((n, widest, ve.A_DIM), np.float16)
    d["A"][d["A_mask"]] = np.concatenate([q["A"] for q in parts])
    d["R"] = np.zeros((n, widest, 4), np.float32)
    d["R"][d["A_mask"]] = np.concatenate([q["R"] for q in parts])
    blank_unused(d, game)
    del d["K"]
    return d


def is_val(seed: np.ndarray) -> np.ndarray:
    """Hold out about 5% of the DEALS, so positions of one deal never fall on both sides."""
    return (seed.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) >> np.uint64(32)) % np.uint64(20) == 0


def to_device(d: Dict[str, np.ndarray], keep: np.ndarray, device) -> Dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v[keep]).to(device) for k, v in d.items() if k != "seed"}


def batch(d: Dict[str, torch.Tensor], idx: torch.Tensor) -> Dict[str, torch.Tensor]:
    out = {k: v[idx] for k, v in d.items()}
    longest = max(1, int(out["H_len"].max()))
    out["H"] = out["H"][:, :longest]
    return {k: v.float() if v.is_floating_point() or v.dtype == torch.int8 else v.long() if k == "H_len" else v
            for k, v in out.items()}


def batch_order(length: torch.Tensor, size: int, window: int = 16) -> torch.Tensor:
    """Random batches of similar history length: sort inside random windows, then shuffle the batches.

    Histories are padded to the longest of the batch, so this removes about a third of the tokens.
    """
    perm = torch.randperm(len(length), device=length.device)
    perm = torch.cat([w[length[w].argsort()] for w in perm.split(size * window)])
    full = perm[:len(perm) // size * size].view(-1, size)
    return full[torch.randperm(len(full), device=length.device)].flatten()


def evaluate(net, d, size, autocast) -> Dict[str, float]:
    net.eval()
    total: Dict[str, float] = {}
    n = len(d["X"])
    with torch.no_grad():
        for i in range(0, n, size):
            idx = torch.arange(i, min(n, i + size), device=d["X"].device)
            with autocast():
                part = losses(net, batch(d, idx))
            for k, v in part.items():
                total[k] = total.get(k, 0.0) + v.item() * len(idx) / n
    net.train()
    return total


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True, help="shard folders; list several to replay old iterations")
    p.add_argument("--game", choices=("dh", "sj"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", choices=(*SIZES, *T_SIZES), default="M")
    p.add_argument("--init", help="network to continue from: best.pt, or an exported .npz such as models/dh_net.npz")
    p.add_argument("--epochs", type=float, default=12)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, help="default: 1e-3 for S/M/L, 3e-4 for T sizes")
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--patience", type=int, default=4, help="stop after this many epochs without a better validation loss")
    p.add_argument("--gpu-gb", type=float, default=16, help="data kept on the GPU at a time; larger sets rotate")
    p.add_argument("--points-weight", type=float, default=0.25,
                   help="sj: levels credited per 100 defenders' points in the training target; levels are the goal, so keep it small")
    p.add_argument("--adv-only", action="store_true", help="labels are averaged search scores: train only advantages and belief")
    p.add_argument("--max-minutes", type=float, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    model.POINTS_WEIGHT = a.points_weight
    if a.adv_only:
        LOSS_WEIGHTS.update(value=0.0, quant=0.0)
    a.lr = a.lr or (3e-4 if a.size in T_SIZES else 1e-3)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    paths = sorted(q for folder in a.data for q in Path(folder).glob("*.npz") if ".tmp" not in q.name)
    if not paths:
        raise SystemExit("no shards found")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    amp = a.device.startswith("cuda")
    # Cards without native bfloat16 (T4, RTX 20) only emulate it, slowly: use float16 with loss scaling there.
    half = torch.bfloat16 if not amp or torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=half == torch.float16)

    def autocast():
        return torch.autocast("cuda", dtype=half) if amp else contextlib.nullcontext()

    first = load(paths[:1], a.game)
    row_bytes = sum(v.nbytes for v in first.values()) / len(first["X"]) * 1.2
    per_shard = len(first["X"])
    group = max(1, int(a.gpu_gb * 1e9 / row_bytes / per_shard))
    chunks_per_epoch = math.ceil(len(paths) / group)
    val_parts, train_cache = [], None

    net = make_net(a.game, a.size, a.dropout).to(a.device)
    if a.init:
        if a.init.endswith(".npz"):
            with np.load(a.init) as f:
                start = {k: torch.from_numpy(f[k]) for k in f.files if k != "config"}
        else:
            start = torch.load(a.init, map_location=a.device, weights_only=True)
        net.load_state_dict(start)
    # Validation: held-out deals of evenly spaced shards, fixed for the whole run.
    for q in paths[::max(1, len(paths) // 100)]:
        d = load([q], a.game)
        val_parts.append({k: v[is_val(d["seed"])] for k, v in d.items()})
    longest, widest = max(d["H"].shape[1] for d in val_parts), max(d["A"].shape[1] for d in val_parts)

    def pad(v, width):
        return np.concatenate([v, np.zeros((len(v), width - v.shape[1]) + v.shape[2:], v.dtype)], 1)

    val = {}
    for k in val_parts[0]:
        width = {"H": longest, "A": widest, "A_mask": widest, "R": widest}.get(k)
        val[k] = np.concatenate([pad(d[k], width) if width else d[k] for d in val_parts])
    n_val = len(val["X"])
    if n_val == 0:
        raise SystemExit("too little data: no validation deals")
    val = to_device(val, np.arange(n_val), a.device)

    decay = [q for q in net.parameters() if q.ndim > 1]
    rest = [q for q in net.parameters() if q.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0.0}], lr=a.lr)
    ema = make_net(a.game, a.size, a.dropout).to(a.device)
    best, bad, step, seen, t0 = math.inf, 0, 0, 0, time.time()
    total_chunks = max(1, round(a.epochs * chunks_per_epoch))
    log = (out / "log.jsonl").open("a", encoding="utf-8")
    params = sum(q.numel() for q in net.parameters())
    print(f"{len(paths)} shards, {n_val} validation decisions, {params:,} parameters, device {a.device}", flush=True)
    order: List[Path] = []
    for chunk in range(total_chunks):
        if chunks_per_epoch == 1:
            files = paths
        else:
            if not order:
                order = [paths[i] for i in rng.permutation(len(paths))]
            files, order = order[:group], order[group:]
        if train_cache is None or chunks_per_epoch > 1:
            train_cache = None
            raw = load(files, a.game)
            train_cache = to_device(raw, np.flatnonzero(~is_val(raw["seed"])), a.device)
        n = len(train_cache["X"])
        if step == 0 and not a.init:
            fit_scaling(net, batch(train_cache, torch.arange(min(n, 8192), device=a.device)))
        if step == 0:
            ema.load_state_dict(net.state_dict())
        size = min(a.batch, n)
        perm = batch_order(train_cache["H_len"], size)
        for i in range(0, n - size + 1, size):
            frac = (chunk + i / n) / total_chunks
            if a.max_minutes:
                frac = max(frac, (time.time() - t0) / 60 / a.max_minutes)
            warm = min(1.0, (step + 1) / 200)
            for g in opt.param_groups:
                g["lr"] = a.lr * warm * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
            b = batch(train_cache, perm[i:i + size])
            if a.game == "sj":
                b = permute_suits(b, PERMS[rng.integers(len(PERMS))])
            with autocast():
                part = losses(net, b)
            loss = sum(w * part[k] for k, w in LOSS_WEIGHTS.items())
            if not torch.isfinite(loss):
                raise SystemExit(f"loss is not finite at step {step}: {part}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step, seen = step + 1, seen + size
            keep = min(a.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for e, q in zip(ema.parameters(), net.parameters()):
                    e.lerp_(q, 1 - keep)
        m = evaluate(ema, val, 2048, autocast)
        score = sum(w * m[k] for k, w in LOSS_WEIGHTS.items())
        minutes = (time.time() - t0) / 60
        rec = {"chunk": chunk + 1, "of": total_chunks, "step": step, "minutes": round(minutes, 2), "score": round(score, 5),
               "samples_per_s": round(seen / (time.time() - t0)), **{k: round(v, 5) for k, v in m.items()}}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        if score < best:
            best, bad = score, 0
            torch.save(ema.state_dict(), out / "best.pt")
            ema.export(str(out / "best.npz"), {"data": [Path(d).name for d in a.data], "step": step, "val": rec, "args": vars(a)})
        elif (chunk + 1) % chunks_per_epoch == 0:
            bad += 1
        if bad >= a.patience or (a.max_minutes and minutes >= a.max_minutes):
            break
    if amp:
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    print(f"best validation score {best:.5f}; weights in {out / 'best.npz'}")


if __name__ == "__main__":
    main()
