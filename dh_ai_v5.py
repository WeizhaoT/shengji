"""DoubleHearts AI, version 5: version 4 with a playout network that looks at every play by itself.

Version 4's network sees the whole table and then scores a card by one row of weights, whatever else is known about that card. Here a second
part gets facts about the play itself: how many higher and lower cards of the suit are out, in the hand and on the table, who is void,
whether the play takes the trick and what lies there (dh_playout_net.c, trained by training/dh_facts.py). On positions not trained on it costs
about a tenth less per move than version 4's network, which networks of the old form did not reach even with 2.9 million weights; this one has 46,000.

Everything else is version 4: passing and exposing by playouts of the same network, dh_experience.py and the habits of people.
Where the network cannot be used, version 4 decides, and where that cannot, version 3.
"""
from __future__ import annotations

from typing import List, Optional

import dh_ai_v4 as v4

NETS = v4.load("best")


def ai_dh_play(room, seat: int, num_worlds: Optional[int] = None) -> List[int]:
    return v4.ai_dh_play(room, seat, num_worlds, NETS)


def ai_dh_expose(room, seat: int) -> List[int]:
    return v4.ai_dh_expose(room, seat, NETS)


def ai_dh_trade(room, seat: int) -> List[int]:
    return v4.ai_dh_trade(room, seat, NETS)
