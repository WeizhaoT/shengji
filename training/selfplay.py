"""Generate training decisions with paired counterfactual labels.

At a sampled decision, up to `--actions` legal candidates are EACH played from the same true deal and
the frame is finished by the rollout policy. Deals are random, so averaging these results over deals
estimates E[result | what the seat knows, action] without bias; sharing the deal between the
candidates removes most of the noise from their differences.

  python -m training.selfplay --game dh --out training/data/dh_it0 --minutes 60 --rollout auto --actors auto current?worlds=8
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import time
from pathlib import Path
from typing import Optional

from . import env
import dh_ai_v2
import shengji_ai_v8
import sj_kernel
import numpy as np
import vector_encoder as ve


def save_shard(path: Path, rows: list, meta: dict) -> None:
    def cat(key, dtype):
        return np.concatenate([r[key] for r in rows]).astype(dtype)

    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        X=np.stack([r["X"] for r in rows]).astype(np.float16), S=np.stack([r["S"] for r in rows]).astype(np.float16),
        G=np.stack([r["G"] for r in rows]).astype(np.float16), Y=np.stack([r["Y"] for r in rows]).astype(np.int8),
        H=cat("H", np.float16), H_len=np.array([len(r["H"]) for r in rows], np.int32),
        A=cat("A", np.float16), R=cat("R", np.float32), K=np.array([len(r["A"]) for r in rows], np.int32),
        seed=np.array([r["seed"] for r in rows], np.int64), meta=np.array(json.dumps(meta)),
    )
    os.replace(tmp, path)


def _worker(wid: int, a: argparse.Namespace) -> None:
    rng = random.Random(a.seed * 1000 + wid)
    pool = [env.make_agent(s) for s in a.actors]
    rollout, others = env.make_agent(a.rollout), env.make_agent(a.others or a.rollout)
    search = None
    if a.labels == "search":
        from .scored_search import ScoredSearch
        search = ScoredSearch(a.game, wide="v10")
    end, rows, shard, frames, decisions, n = time.time() + a.minutes * 60, [], 0, 0, 0, 0
    meta = {k: getattr(a, k) for k in ("game", "phase", "labels", "worlds", "decks", "actors", "rollout", "others", "eps", "actions", "seed")}
    out = Path(a.out)
    while time.time() < end and (a.frames == 0 or frames < a.frames):
        seed = env.SEED_TRAIN + (a.seed * 1000 + wid) * 1_000_000 + n
        n += 1
        room = env.new_room(a.game, seed, a.decks)
        if a.phase == "setup":
            new = _setup_frame(room, rollout, a, rng, seed)
            rows, decisions, frames = rows + new, decisions + len(new), frames + 1
            if len(rows) >= a.shard:
                save_shard(out / f"s{a.seed}_w{wid:02d}_{shard:04d}.npz", rows, meta)
                rows, shard = [], shard + 1
            continue
        agents = [rng.choice(pool) for _ in range(4)]
        if a.game == "sj":
            agents[2], agents[3] = agents[0], agents[1]
        if not env.prepare(room, agents):
            continue
        while room.phase.value == "PLAYING":
            s = room.current_turn
            ids = agents[s].play(room, s)
            explore, record = rng.random() < a.eps, rng.random() < a.rate
            if explore or record:
                cands = env.candidates(room, s, wide=search is not None and "v10")
                if len(cands) > 1:
                    if explore:
                        ids = [c.card_id for c in rng.choice(cands)]
                    if record:
                        row = _search_row(room, s, search, rollout, a, rng, seed) if search else _branch(
                            room, s, cands, rollout, others, a.actions, rng, seed)
                        if row is not None:
                            rows.append(row)
                            decisions += 1
            env.submit(room, s, ids)
        frames += 1
        if len(rows) >= a.shard:
            save_shard(out / f"s{a.seed}_w{wid:02d}_{shard:04d}.npz", rows, meta)
            rows, shard = [], shard + 1
    if rows:
        save_shard(out / f"s{a.seed}_w{wid:02d}_{shard:04d}.npz", rows, meta)
    print(f"worker {wid}: {frames} frames, {decisions} decisions", flush=True)


def _branch(room, seat, cands, rollout, others, limit, rng, seed) -> dict:
    partner = (seat + 2) % 4 if isinstance(room, env.ShengjiRoom) else seat
    finishers = [rollout if s in (seat, partner) else others for s in range(4)]
    hand = {c.card_id: c.alias for c in room.seats[seat].hand}
    ids = rollout.play(room, seat)  # play 0 is always the rollout policy's own: its result is V of that policy
    chosen = sorted(hand[i] for i in ids)
    others = [c for c in cands if sorted(x.alias for x in c) != chosen]
    plays = [list(ids)] + [[x.card_id for x in c] for c in rng.sample(others, min(limit - 1, len(others)))]
    row = ve.encode_state(room, seat)
    row["A"], legal = ve.encode_actions(room, seat, [[hand[i] for i in p] for p in plays])
    if not legal.all():
        raise RuntimeError(f"illegal candidate at seed {seed}")
    row["Y"], row["seed"], results = ve.encode_targets(room, seat), seed, []
    kernel = sj_kernel.KERNEL if isinstance(room, env.ShengjiRoom) else dh_ai_v2.KERNEL
    if kernel is not None and all(isinstance(f, env.FastAgent) for f in finishers):  # the C kernel finishes a deal about 1,000 times faster
        card = {c.card_id: c for c in room.seats[seat].hand}
        cards = [[card[i] for i in p] for p in plays]
        if isinstance(room, env.ShengjiRoom):
            sign = 1.0 if seat % 2 == 0 else -1.0
            row["R"] = np.array([[sign * x for x in env.sj_result(room, points)]
                                 for points in shengji_ai_v8.finish_actual_deal(room, seat, cards)], np.float32)
        else:
            row["R"] = np.array([[f[(seat + k) % 4] for k in range(4)]
                                 for f in dh_ai_v2.finish_actual_deal(room, seat, cards)], np.float32)
        return row
    for p in plays:
        branch = env.clone_room(room)
        env.submit(branch, seat, p)
        results.append(env.play_out(branch, finishers)[seat])
    row["R"] = np.array(results, np.float32)
    return row


def _search_row(room, seat, search, rollout, a, rng, seed) -> Optional[dict]:
    """Label candidates with the current AI's average search score. Train on these with `--adv-only`.

    Much less noisy than one finished frame, but it can only teach what the search knows. Every candidate gets the
    full budget (sj: four iterations per wanted world). Column 0 holds the score, the others are 0.
    """
    _, found = search(room, seat, worlds=a.worlds, iters=4 * a.worlds, race=False)
    hand = {c.card_id: c.alias for c in room.seats[seat].hand}
    own = sorted(hand[i] for i in rollout.play(room, seat))
    first = [x for x in found if sorted(c.alias for c in x[0]) == own]
    if len(found) < 2 or not first:
        return None
    rest = sorted((x for x in found if x is not first[0]), key=lambda x: -x[1])
    top = a.actions // 2
    keep = first[:1] + rest[:top] + rng.sample(rest[top:], min(a.actions - 1 - top, len(rest[top:])))
    row = ve.encode_state(room, seat)
    row["A"], legal = ve.encode_actions(room, seat, [[c.alias for c in p] for p, _ in keep])
    if not legal.all():
        raise RuntimeError(f"illegal candidate at seed {seed}")
    row["Y"], row["seed"], row["R"] = ve.encode_targets(room, seat), seed, np.zeros((len(keep), 4), np.float32)
    row["R"][:, 0] = [s for _, s in keep]
    return row


def _setup_frame(room, rollout, a, rng, seed) -> list:
    """Label exposures (dh) or trump calls (sj) of one deal: each option is followed by `rollout` to the end of the frame.

    A call can be made after every card, so points where the rule does nothing are only sampled (`--rate`).
    """
    rows, agents, order = [], [rollout] * 4, rng.sample(range(4), 4)

    def on_setup(room, seat, ids):
        options = env.setup_options(room, seat)
        if len(options) < 2:
            return ids
        if a.game == "dh" or ids or rng.random() < a.rate:
            rows.append(_setup_branch(room, seat, ids, options, agents, order, a, rng, seed))
        if rng.random() < a.eps:  # unusual exposures and calls, so that the network also meets them
            return [c.card_id for c in rng.choice(options)]
        return ids

    env.prepare(room, agents, on_setup, order)
    return rows


def _setup_branch(room, seat, ids, options, agents, order, a, rng, seed) -> dict:
    hand = {c.card_id: c.alias for c in room.seats[seat].hand}
    own = sorted(hand[i] for i in ids)
    others = [p for p in options if sorted(c.alias for c in p) != own]
    plays = [list(ids)] + [[c.card_id for c in p] for p in rng.sample(others, min(a.actions - 1, len(others)))]
    row = ve.encode_state(room, seat)
    row["A"] = ve.encode_actions(room, seat, [[hand[i] for i in p] for p in plays])[0]
    row["Y"], row["seed"], results = ve.encode_targets(room, seat), seed, []
    for p in plays:
        branch = env.clone_room(room)
        if a.game == "dh":
            ok = branch.submit_exposure(seat, p)
        else:  # no cards while dealing means waiting for the next card, which is not an action
            ok = branch.submit_call(seat, p) if p or branch.phase == env.SPhase.CALLING else (True, None)
        if not ok[0]:
            raise RuntimeError(f"illegal option at seed {seed}: {ok[1]}")
        # A void deal is dealt again with nothing changed: worth 0 to both sides.
        results.append(env.play_out(branch, agents)[seat] if env.prepare(branch, agents, order=order) else [0.0] * 4)
    row["R"] = np.array(results, np.float32)
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--game", choices=env.GAMES, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--phase", choices=("play", "setup"), default="play", help="setup: label exposures (dh) or trump calls (sj)")
    p.add_argument("--labels", choices=("rollout", "search"), default="rollout",
                   help="search: average score of the current AI's search (play phase only); train with --adv-only")
    p.add_argument("--worlds", type=int, default=0, help="sampled deals per search label (default dh 300, sj 48)")
    p.add_argument("--actors", nargs="+", default=["auto"], help="policies that generate the positions")
    p.add_argument("--rollout", default="auto", help="policy that finishes every branch (the policy being improved)")
    p.add_argument("--others", help="policy of the opponents in every branch (default: --rollout); set it to a frozen "
                                    "agent to train an exploiter of that agent")
    p.add_argument("--eps", type=float, default=0.05, help="chance of a random legal play, for wider positions")
    p.add_argument("--rate", type=float, default=0.06, help="chance that a decision is recorded")
    p.add_argument("--actions", type=int, default=8)
    p.add_argument("--decks", type=int, default=2)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--frames", type=int, default=0, help="stop each worker after this many frames (0: no limit)")
    p.add_argument("--shard", type=int, default=2000)
    p.add_argument("--workers", type=int, default=max(1, min(60, (os.cpu_count() or 4) - 2)))
    p.add_argument("--seed", type=int, default=0, help="use a new value for every run: it selects the deals")
    a = p.parse_args()
    if a.labels == "search" and a.phase == "setup":
        p.error("the search only scores plays; use --labels rollout with --phase setup")
    a.worlds = a.worlds or (300 if a.game == "dh" else 48)
    if not 0 <= a.seed < 1000:
        p.error("--seed must be in 0..999")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if list(Path(a.out).glob(f"s{a.seed}_*.npz")):
        p.error(f"{a.out} already holds data for --seed {a.seed}")
    ctx = mp.get_context("spawn")  # the only start method on Windows
    procs = [ctx.Process(target=_worker, args=(w, a)) for w in range(a.workers)]
    for q in procs:
        q.start()
    for q in procs:
        q.join()
    if any(q.exitcode for q in procs):
        raise SystemExit("a worker failed; see the traceback above")


if __name__ == "__main__":
    main()
