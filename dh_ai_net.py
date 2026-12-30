"""DoubleHearts play AI: dh_ai_v2's search combined with a neural network. The strongest one before dh_ai_v3, which falls back to it.

Every candidate play gets the average of two opinions, each centred over the candidates and in points per frame: the search
score of dh_ai_v2 and the advantage predicted by models/dh_net.npz. Passing and exposing cards are dh_ai_v2's.
The network needs numpy, not torch. It was trained with two decks and the standard scoring; with other settings, without
numpy or without a sound network file, dh_ai_v2 plays alone.

Several AIs may think at the same time in different threads. They share only the network's weights, which are read-only;
everything else lives inside one call. Each call first reduces the room to what its own seat may know.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import List, Optional

import dh_ai_v2
from dh_plays import legal_plays

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one core per AI that is thinking; must be set before numpy is imported

MODELS = Path(__file__).resolve().parent / "models"
WEIGHT = 0.5  # share of the network in the average
TRAINED_WITH = {"num_decks": 2, "base_score": 10, "mult_exp": 0.4, "mult_get": 0.4, "cards_per_player": 0}


def published_file(game: str, kind: str) -> Path:
    """Path of a network listed in models/models.json. Raises an error if the file is missing or damaged."""
    entry = json.loads((MODELS / "models.json").read_text(encoding="utf-8"))[game][kind]
    path = MODELS.parent / entry["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"{path.name} is damaged")
    return path


def _load():
    """The network with read-only weights, or None (with the reason in the log)."""
    try:
        from training.runtime import NumpyNet
        net = NumpyNet(str(published_file("dh", "previous")))
        for w in net.w.values():
            w.flags.writeable = False
        return net
    except Exception as e:  # the game must start without the network
        logging.getLogger(__name__).warning("DoubleHearts network not available, dh_ai_v2 plays alone: %s: %s", type(e).__name__, e)
        return None


NET = _load()


def trained_for(config) -> bool:
    return all(getattr(config, k) == v for k, v in TRAINED_WITH.items())


def view_for(room, seat: int):
    """A copy of the room with only what `seat` may know."""
    import vector_encoder as ve
    view = ve.player_view(room, seat)
    view.frame_id, view.turn_seq = room.frame_id, room.turn_seq  # they seed the search's sampling
    for mine, info in zip(view.seats, room.seats):
        mine.exposed_cards = list(info.exposed_cards)  # shown to everybody
    return view


def ai_dh_play(room, seat: int, num_worlds: Optional[int] = None) -> List[int]:
    if NET is None or not trained_for(room.config):
        return dh_ai_v2.ai_dh_play(room, seat, num_worlds)
    import vector_encoder as ve
    from training.runtime import blank_unused
    view = view_for(room, seat)
    plays, search = dh_ai_v2.score_plays(view, seat, num_worlds, plays=legal_plays(view, seat))
    live = [k for k, s in enumerate(search) if s > -math.inf]  # without a C compiler the search drops weak plays
    best = live[0]
    if len(live) > 1:
        state = ve.encode_state(view, seat)
        blank_unused(state, "dh")
        actions, _ = ve.encode_actions(view, seat, [[c.alias for c in plays[k]] for k in live])
        net = [100.0 * float(x) for x in NET.forward(state, actions)["adv"]]
        mean_net, mean_search = sum(net) / len(live), sum(search[k] for k in live) / len(live)
        best = max(zip(live, net), key=lambda x: WEIGHT * (x[1] - mean_net) + (1 - WEIGHT) * (search[x[0]] - mean_search))[0]
    return [c.card_id for c in plays[best]]
