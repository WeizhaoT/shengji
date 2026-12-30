"""Shengji AI v9: v8's search over a much wider list of plays (sj_plays.py). Calling, burying and the playouts are v8's."""
from __future__ import annotations

from typing import List, Optional

import shengji_ai_v8 as v8
from sj_plays import legal_plays

clone_sj_view_for_ai, ai_sj_call, ai_sj_bury, fast_play = v8.clone_sj_view_for_ai, v8.ai_sj_call, v8.ai_sj_bury, v8.fast_play


def ai_sj_play(room, seat: int, time_budget_s: float = 2.2, max_iters: Optional[int] = None, **options) -> List[int]:
    return v8.ai_sj_play(room, seat, time_budget_s, max_iters, plays=legal_plays(room, seat), **options)
