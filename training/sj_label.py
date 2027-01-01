"""Generates search-labelled Shengji positions whose labels come from the newest version: its plays, its play-outs and its value.

    python -m training.sj_label --out training/data/sj18 --minutes 120 --seed 500

`training.selfplay --labels search` judges positions with version 10's rule. Labels are only as good as the play-outs that make them, so train on
these (training/sj_nets.py, training/train.py --adv-only --points-weight 0). Every option of training.selfplay can be given and wins over the
defaults below. Use a new --seed for every run: it selects the deals. After a newer version is adopted, change NEWEST."""
from __future__ import annotations

import math
import sys

import shengji_ai_v8 as v8
import shengji_ai_v12 as v12
import shengji_ai_v17 as v17
import shengji_ai_v18 as NEWEST
from training import scored_search, selfplay

DEFAULTS = ["--game", "sj", "--labels", "search", "--worlds", "64", "--rate", "0.5", "--actions", "12",
            "--actors", "fast", "module:shengji_ai_v15?iters=60", f"module:{NEWEST.__name__}?iters=60"]


class Labels(scored_search.ScoredSearch):
    def plays(self, room, seat):
        return v12.legal_plays(NEWEST.clone_sj_view_for_ai(room, seat), seat, more=True, sure_throws=True)

    def __call__(self, room, seat, worlds=None, sec=0.15, iters=None, race=True, plays=None, **_):
        found, view = [], NEWEST.clone_sj_view_for_ai(room, seat)
        ids = v8.ai_sj_play(view, seat, math.inf, iters, race_z=2.0 if race else 1e9, scores=found, plays=plays or self.plays(room, seat),
                            rule=(v12.rule(v12.LAST)[0], NEWEST.KERNEL), value=v17.value_for(view, len(view.seats[seat].hand)))
        return ids, found


scored_search.ScoredSearch = Labels  # also in the worker processes, which import this module again
if hasattr(selfplay, "ScoredSearch"):
    selfplay.ScoredSearch = Labels

if __name__ == "__main__":
    if NEWEST.KERNEL is None:
        sys.exit("A C compiler is needed.")
    sys.argv[1:1] = DEFAULTS
    selfplay.main()
