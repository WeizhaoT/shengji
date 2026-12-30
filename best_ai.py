"""The strongest AIs in this repository, behind one call. Start here instead of picking a module or a network yourself.

    import best_ai
    ai = best_ai.load("dh")             # "dh" = DoubleHearts (拱猪牵羊), "sj" = Shengji (升级); load once and keep it
    ids = ai.play(room, seat)           # card ids for room.submit_play(seat, ids)

load(game)             network + search, the strongest. Needs numpy, not torch.
load(game, "classic")  search only. The standard library is enough.
The game server plays with the same AIs (Shengji: 2.2 s per play at most), see AGENTS.md.

Both have the same methods, each returning card ids and reading only what `seat` may know:
    play(room, seat)     both games
    trade(room, seat)    dh: the three cards to pass
    expose(room, seat)   dh: cards to expose ([] = none)
    call(room, seat)     sj: cards that call trump ([] = no call)
    bury(room, seat)     sj: the dealer's kitty
`room` is a game_engine.DoubleHeartsRoom or a shengji_engine.ShengjiRoom. The methods only read it, but they take a while:
in a server, run them in a thread on a copy of the room.

Files and match results: models/models.json. The same AIs in the training tools: @dh_best, @dh_classic, @sj_best, @sj_classic.
`python best_ai.py` checks the files and plays one deal of each game with both AIs.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KINDS = ("best", "classic")


def catalog() -> dict:
    return json.loads((ROOT / "models" / "models.json").read_text(encoding="utf-8"))


def load(game: str, kind: str = "best", **options):
    """options: worlds=N (dh, sampled deals per play, default 400 at most for best, 300 for classic); sec=S (sj, seconds per play, default 0.15).

    More seconds make sj stronger; the game server gives it about 2. models/models.json says for how long the AIs thought in the matches.
    """
    from training.env import make_agent
    return make_agent(f"@{game}_{kind}?" + "&".join(f"{k}={v}" for k, v in options.items()))


def check() -> bool:
    """Print what was found and return whether both AIs of both games work here."""
    from training import env
    ok = True
    kernels = {"dh": env.dh_ai_v2.KERNEL, "sj": env.shengji_ai_v8.sj_kernel.KERNEL}
    for game, kinds in catalog().items():
        if kernels[game] is None:
            print(f"{game}: no C compiler found, so the search runs in Python: slower and weaker (see AGENTS.md)")
        for kind in KINDS:
            entry = kinds[kind]
            if "file" in entry and hashlib.sha256((ROOT / entry["file"]).read_bytes()).hexdigest() != entry["sha256"]:
                print(f"{game} {kind}: {entry['file']} is damaged, download it again")
                ok = False
                continue
            start = time.perf_counter()
            try:
                agents, room = [load(game, kind)] * 4, env.new_room(game, 1)
                env.prepare(room, agents)
                env.play_out(room, agents)
            except Exception as e:  # report every AI, not only the first one that fails
                print(f"{game} {kind}: FAILED, {type(e).__name__}: {e}")
                ok = False
            else:
                print(f"{game} {kind}: OK, one deal in {time.perf_counter() - start:.1f} s  (match result: {entry['result']})")
    return ok


if __name__ == "__main__":
    sys.exit(0 if check() else 1)
