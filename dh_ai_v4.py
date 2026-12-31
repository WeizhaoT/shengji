"""DoubleHearts AI, version 4: dh_ai_v3's search with a better playout network, corrected by the experience of people.

* Playouts: models/dh_playout_net_v4.npz (256 and 128 hidden units), trained on the complete lists of plays.
* Passing and exposing cards are decided by playouts of the same network. Before, they used dh_ai_v2's rule.
* The search overrates what it picks: of many candidates the luckiest looks best. Two corrections pull it towards sound play:
  dh_experience.py takes points off plays that break a proven rule, and models/dh_human_net.npz, trained on recorded games,
  adds TAU points for every unit of the logarithm of the chance that a person makes the play.

Where version 3 cannot play (no C compiler, numpy or sound network file, other settings) neither can this one: dh_ai_v3 decides then.
Several AIs may think at the same time in different threads.
"""
from __future__ import annotations

import ctypes
import functools
import logging
import math
import random
from collections import Counter
from typing import List, Optional

import dh_ai_net
import dh_ai_v2 as v2
import dh_ai_v3 as v3
import dh_experience

TAU = 4.0        # points for one unit of log-probability of the human network
UNLIKELY = -6.0  # no play counts as less likely than this
PASS_WORLDS = 300


def load(kind: str):
    """(playout network, human network), or None (with the reason in the log). `kind`: the playout network's name in models/models.json."""
    if v3.KERNEL is None:
        return None
    try:
        return tuple(v3.PlayoutNet(dh_ai_net.published_file("dh", k)) for k in (kind, "human"))
    except Exception as e:  # the game must start without the networks
        logging.getLogger(__name__).warning("DoubleHearts networks (%s) not available, an older version plays: %s: %s", kind, type(e).__name__, e)
        return None


NETS = load("v4")


def usable(room, nets) -> bool:
    return nets is not None and dh_ai_net.trained_for(room.config)


# ---------------------------------------------------------------- playing

def experience(room, seat: int, plays: list, human) -> List[float]:
    """Points added to every result of each play: the chance that a person makes it, and broken rules."""
    known = v3.network_scores(room, seat, human)
    top = max(known.values())
    total = top + math.log(sum(math.exp(x - top) for x in known.values()))
    chance = [max(known.get(v3.faces(map(v3._code, p)), -math.inf) - total, UNLIKELY) for p in plays]
    return [TAU * x - off for x, off in zip(chance, dh_experience.penalties(room, seat, plays))]


def ai_dh_play(room, seat: int, num_worlds: Optional[int] = None, nets=None) -> List[int]:
    """`nets`: other networks, for a later version."""
    nets = nets or NETS
    if not usable(room, nets):
        return v3.ai_dh_play(room, seat, num_worlds)
    plays, scores = v3.score_plays(dh_ai_net.view_for(room, seat), seat, num_worlds, net=nets[0], prior=functools.partial(experience, human=nets[1]))
    return [c.card_id for c in plays[scores.index(max(scores))]]


# ---------------------------------------------------------------- before the first trick

def _whole_frame_scores(plans, t: v2.Table, net) -> List[float]:
    """dh_ai_v2._whole_frame_scores with the network playing: the average result of each plan (a list of complete deals)."""
    rules, sums = (v3._Double * 5)(t.exp, t.get, t.scale, t.hearts, t.scored), (v3._Double * 16)()
    no_trick, opener, averages = (v3._Int * 8)(*([-1] * 8)), (v3._Int * 2)(v2.OPENER, -1), []
    for worlds in plans:
        def exposed(*kinds):
            return max((v2.EXPOSED[c] for h in worlds[0] for c in h if v2.KIND[c] in kinds), default=0)

        counts = (v3._Int * 36)(*([0] * 32), exposed(v2.PIG), exposed(v2.SHEEP), exposed(v2.DOUBLER), exposed(v2.HEART, v2.ZERO_HEART))
        by_leader, total = {}, 0.0
        for k, world in enumerate(worlds):
            holders = [i for i in range(4) if v2.OPENER in world[i]]
            by_leader.setdefault(holders[k % len(holders)], []).append(world)
        for leader, group in by_leader.items():
            out = (v3._Double * len(group))()
            v3.KERNEL.rollouts(net.pointer, len(group), v3._hands(group), counts, sums, rules, leader, t.seat, leader, 1, 0,
                               no_trick, opener, 0, out)
            total += sum(out)
        averages.append(total / len(worlds))
    return averages


def ai_dh_expose(room, seat: int, nets=None) -> List[int]:
    """Card ids to expose; empty: nothing."""
    nets = nets or NETS
    if not usable(room, nets):
        return v3.ai_dh_expose(room, seat)
    options, scores = v2.score_exposures(room, seat, judge=functools.partial(_whole_frame_scores, net=nets[0]))
    return [c.card_id for c in options[scores.index(max(scores))]]


def ai_dh_trade(room, seat: int, nets=None) -> List[int]:
    """Ids of the three cards to pass. The fast rule of version 2 climbs from four different starts; the network judges the best 16."""
    hand, gap = room.seats[seat].hand, room.trade_gap
    start = v2.v1._ai_dh_trade_v1(room, seat)
    nets = nets or NETS
    if not usable(room, nets) or not gap or len(start) != 3:
        return v3.ai_dh_trade(room, seat)
    t, rng = v2.Table(room, seat), random.Random((room.frame_id * 1009) ^ (seat * 31) ^ 77)
    own = Counter(v3._code(c) for c in hand)
    unseen = list((Counter({c: room.config.num_decks for c in range(0, 156, 3)}) - own).elements())
    size, others = len(hand), [i for i in range(4) if i != seat]

    def sample(n):
        """Deals after the trade, still without this seat's own cards. The others pass by version 1's rule."""
        deals = []
        for _ in range(n):
            rng.shuffle(unseen)
            deal = [[] for _ in range(4)]
            for k, i in enumerate(others):
                cards = [v2.Card(j, v2.RANK_ALIASES[v2.RANK[c] - 2], "CDSH"[v2.SUIT[c]], 0)
                         for j, c in enumerate(unseen[k * size:(k + 1) * size])]
                passed = set(v2.v1.trade_rule(cards, room.config))
                for c in cards:
                    deal[(i + gap) % 4 if c.card_id in passed else i].append(v3._code(c))
            deals.append(deal)
        return deals

    def judged(judge, choices, deals):
        def complete(choice):
            kept = list((own - Counter(choice)).elements())
            return [[h + (kept if i == seat else list(choice) if i == (seat + gap) % 4 else []) for i, h in enumerate(deal)]
                    for deal in deals]
        return dict(zip(choices, judge(map(complete, choices), t)))

    deals, some = sample(PASS_WORLDS), random.Random(5)
    rule = tuple(sorted(v3._code(c) for c in hand if c.card_id in set(start)))
    cards = sorted(own.elements())
    high = tuple(sorted(sorted(cards, key=lambda c: -v2.RANK[c])[:3]))
    seen = {}
    for best in [rule, high] + [tuple(sorted(some.sample(cards, 3))) for _ in range(2)]:
        if best not in seen:
            seen.update(judged(v2._whole_frame_scores, [best], deals))
        for _ in range(6):
            near = sorted({tuple(sorted(best[:k] + (new,) + best[k + 1:])) for k in range(3) for new in own - Counter(best)})
            rough = judged(v2._whole_frame_scores, near, deals[:PASS_WORLDS // 6])
            found = [x for x in sorted(near, key=rough.get, reverse=True)[:12] if x not in seen]
            seen.update(judged(v2._whole_frame_scores, found, deals))
            top = max([best] + [x for x in near if x in seen], key=seen.get)
            if top == best:
                break
            best = top
    chosen = sorted(seen, key=seen.get, reverse=True)[:16]
    if rule not in chosen:
        chosen.append(rule)
    network = functools.partial(_whole_frame_scores, net=nets[0])
    first = judged(network, chosen, deals[:120])
    final = judged(network, sorted(chosen, key=first.get, reverse=True)[:5], sample(PASS_WORLDS))  # fresh deals
    want, ids = Counter(max(final, key=final.get)), []
    for c in hand:
        if want[v3._code(c)]:
            want[v3._code(c)] -= 1
            ids.append(c.card_id)
    return ids
