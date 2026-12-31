"""Deals, agents and frame loops shared by self-play and evaluation. Needs no torch.

Run everything from the `web/` folder: `python -m training.<module>`.

An agent spec is `name[:argument][?key=value&key=value]`:
  auto                          rule-based policy (auto_play.py); trade/expose/call/bury as in `current`
  fast                          the rule that finishes the deals inside the game AIs' search (dh_ai_v2, shengji_ai_v8). Very quick,
                                but it knows a little about hidden cards: use it for `--rollout` and data, never as an opponent
  current[?worlds=48]           DoubleHearts AI version 1 (advanced_ai.py), only to compare with old results; the baseline is now @dh_classic
  current[?sec=0.15|iters=N]    Shengji AI v6, the fixed baseline for sj
  module:dh_ai_v2[?worlds=300]  DoubleHearts AI version 2, search without a network, the fixed baseline: improve it in a new module, not in place
  module:NAME[?sec=..]          any other module with the same functions, e.g. module:shengji_ai_v7. Shengji from the network version on:
                                net=FILE plays with that large network in place of the published one (not in several threads)
  file:PATH[?worlds=48]         a DoubleHearts module by path, e.g. the frozen champion
  net:PATH.npz[?base=auto&gate=10&risk=0.25&eps=0.05]   learned network (numpy, see runtime.py);
                                several paths separated by commas: their mean
  blend:PATH.npz[?w=0.5&worlds=300&sec=0.15]   mean of the network's advantage (weight w) and the search score of dh_ai_v2 / shengji_ai_v8
                                (sj: wide=1 compares the plays of shengji_ai_v9, wide=v10 the plays and the rule of shengji_ai_v10)
                                sj: deals=30 instead of w: the network's advantage counts like 30 sampled deals, however many the search adds
                                sj: the network also guesses the hidden hands that the search samples (belief=0: off)
  setup:PATH.npz[?play=SPEC&gate=5]   exposes (dh) or calls (sj) with a network trained on `selfplay --phase setup`;
                                everything else is done by `play` (default current; put it last, it may hold its own options)
  @dh_best, @sj_best            the strongest AIs so far (network + search); @dh_classic, @sj_classic: search only. See best_ai.py
  @NAME[?key=value]             the spec saved under NAME in agents.json, with these options changed; use it where a spec is nested (base=@NAME)
"""
from __future__ import annotations

import copy
import importlib
import importlib.util
import itertools
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one BLAS thread per worker process

WEB = Path(__file__).resolve().parent.parent
if str(WEB) not in sys.path:
    sys.path.insert(0, str(WEB))

import advanced_ai  # noqa: E402
import dh_ai_v2  # noqa: E402
import dh_plays  # noqa: E402
import sj_plays  # noqa: E402
import shengji_ai_v8  # noqa: E402
import auto_play  # noqa: E402
import shengji_ai_v6  # noqa: E402
from game_engine import DoubleHeartsRoom, GameConfig, GamePhase  # noqa: E402
from shengji_bot.moves import endgame_moves  # noqa: E402
from shengji_ai import _card_meta_table, _to_fcard  # noqa: E402
from shengji_engine import ShengjiConfig, ShengjiRoom, SPhase, call_strength, team_of  # noqa: E402

GAMES = ("dh", "sj")

# Seeds never overlap between training and the two evaluation sets.
SEED_DEV, SEED_FINAL, SEED_TRAIN = 100_000_000, 500_000_000, 1_000_000_000


# ---------------------------------------------------------------- deals

def new_room(game: str, seed: int, decks: int = 2):
    """A dealt room whose cards, trade direction, dealer and levels depend only on `seed`."""
    rng = random.Random(seed)
    if game == "dh":
        room = DoubleHeartsRoom(
            GameConfig(num_decks=decks, deal_card_delay=0.0, last_card_auto_delay=0.0), random.Random(rng.random()))
        room.frame_num = rng.randrange(4)  # decides the trade direction
    else:
        room = ShengjiRoom(
            ShengjiConfig(num_decks=decks, throw_fail_show_delay=0, throw_fail_clear_delay=0), random.Random(rng.random()))
        room.dealer = rng.choice([None, 0, 1, 2, 3])  # None: game 1, the caller becomes dealer
        room.team_levels = [2, 2] if room.dealer is None else [rng.randrange(2, 15), rng.randrange(2, 15)]
    for s in range(4):
        room.sit_down(s, f"p{s}", f"t{s}", f"N{s}", s)
        room.set_ready(s)
    return room


# ---------------------------------------------------------------- agents

class Agent:
    """Every method returns card ids. Methods read only what `seat` may know."""

    def trade(self, room, seat): return advanced_ai._ai_dh_trade_v1(room, seat)
    def expose(self, room, seat): return advanced_ai._ai_dh_expose_v1(room, seat)
    def call(self, room, seat): return shengji_ai_v6.ai_sj_call(shengji_ai_v6.clone_sj_view_for_ai(room, seat), seat)
    def bury(self, room, seat): return shengji_ai_v6.ai_sj_bury(shengji_ai_v6.clone_sj_view_for_ai(room, seat), seat)
    def play(self, room, seat): raise NotImplementedError


class AutoAgent(Agent):
    def play(self, room, seat):
        if isinstance(room, ShengjiRoom):
            return auto_play.choose_shengji_play(room, seat)
        return auto_play.choose_double_hearts_play(room, seat)


class FastAgent(Agent):
    def trade(self, room, seat): return dh_ai_v2.ai_dh_trade(room, seat, 60)
    def expose(self, room, seat): return dh_ai_v2.ai_dh_expose(room, seat, 30)

    def play(self, room, seat):
        return (shengji_ai_v8 if isinstance(room, ShengjiRoom) else dh_ai_v2).fast_play(room, seat)


class ModuleAgent(Agent):
    def __init__(self, dh=None, sj=None, worlds=None, sec=0.15, iters=None, net=None):
        self.dh, self.sj, self.sec, self.iters, self.net = dh, sj, sec, iters, net
        self.worlds = {} if worlds is None else {"num_worlds": worlds}  # none: the module's own default

    def trade(self, room, seat): return getattr(self.dh, "ai_dh_trade", advanced_ai._ai_dh_trade_v1)(room, seat)
    def expose(self, room, seat): return getattr(self.dh, "ai_dh_expose", advanced_ai._ai_dh_expose_v1)(room, seat)
    def call(self, room, seat): return self.sj.ai_sj_call(self.sj.clone_sj_view_for_ai(room, seat), seat)
    def bury(self, room, seat): return self.sj.ai_sj_bury(self.sj.clone_sj_view_for_ai(room, seat), seat)

    def play(self, room, seat):
        if not isinstance(room, ShengjiRoom):
            return self.dh.ai_dh_play(room, seat, **self.worlds)
        view = self.sj.clone_sj_view_for_ai(room, seat)
        budget = self.sec if self.iters is None else math.inf
        if self.net is None:
            return self.sj.ai_sj_play(view, seat, time_budget_s=budget, max_iters=self.iters)
        import shengji_ai_net
        old, shengji_ai_net.NET = shengji_ai_net.NET, self.net
        try:
            return self.sj.ai_sj_play(view, seat, time_budget_s=budget, max_iters=self.iters)
        finally:
            shengji_ai_net.NET = old


def expand(spec: str) -> str:
    """Replace a leading @NAME by its spec. Options after the name are added and win: @sj_best?sec=1."""
    if not spec.startswith("@"):
        return spec
    saved = json.loads((Path(__file__).resolve().parent / "agents.json").read_text(encoding="utf-8"))
    name, _, options = spec[1:].partition("?")
    spec = expand(saved[name])
    return spec + ("&" if "?" in spec else "?") + options if options else spec


def make_agent(spec: str) -> Agent:
    spec = expand(spec)
    if spec.startswith("setup:"):
        from .runtime import SetupAgent
        spec, _, play = spec.partition("play=")  # the rest of the text is the playing agent's own spec
        head, _, query = spec.partition("?")
        opts = dict(kv.split("=", 1) for kv in query.split("&") if kv)
        return SetupAgent(head.partition(":")[2], make_agent(play or "current"), gate=float(opts.get("gate", 0.0)))
    head, _, query = spec.partition("?")
    opts = dict(kv.split("=", 1) for kv in query.split("&") if kv)
    name, _, arg = head.partition(":")
    common = {
        "worlds": int(opts["worlds"]) if "worlds" in opts else None, "sec": float(opts.get("sec", 0.15)),
        "iters": int(opts["iters"]) if "iters" in opts else None,
    }
    if name == "auto":
        return AutoAgent()
    if name == "fast":
        return FastAgent()
    if name == "current":
        return ModuleAgent(types.SimpleNamespace(ai_dh_play=advanced_ai._ai_dh_play_v1), shengji_ai_v6, **common)
    if name == "module":
        mod = importlib.import_module(arg)
        if "net" in opts:
            from .runtime import NumpyNet
            common["net"] = NumpyNet(opts["net"])
        return ModuleAgent(mod, mod, **common)
    if name == "file":
        path = Path(arg) if Path(arg).is_absolute() else WEB / arg
        key = "agent_" + "".join(c if c.isalnum() else "_" for c in str(path))
        if key not in sys.modules:
            loader = importlib.util.spec_from_file_location(key, path)
            sys.modules[key] = importlib.util.module_from_spec(loader)
            loader.loader.exec_module(sys.modules[key])
        return ModuleAgent(sys.modules[key], sys.modules[key], **common)
    if name == "net":
        from .runtime import NetAgent
        return NetAgent(arg, risk=float(opts.get("risk", 1.0)), eps=float(opts.get("eps", 0.0)),
                        base=make_agent(opts["base"]) if "base" in opts else None, gate=float(opts.get("gate", 0.0)))
    if name == "blend":
        from .runtime import BlendAgent
        return BlendAgent(arg, w=float(opts.get("w", 0.5)), deals=float(opts["deals"]) if "deals" in opts else None,
                          belief=opts.get("belief") != "0", wide={"1": True, "v10": "v10"}.get(opts.get("wide"), False), **common)
    raise ValueError(f"unknown agent {spec!r}")


# ---------------------------------------------------------------- candidate plays

def candidates(room, seat: int, wide=False) -> List[List]:
    """Distinct legal plays considered by a learned agent (lists of card objects). wide (sj only): shengji_ai_v9's list instead of
    v6's; "v10": the longer list of shengji_ai_v10."""
    if not isinstance(room, ShengjiRoom):
        return dh_plays.legal_plays(room, seat)
    view = shengji_ai_v6.clone_sj_view_for_ai(room, seat)
    if wide:
        return sj_plays.legal_plays(view, seat, more=wide == "v10")
    if view.lead_cards:
        out = shengji_ai_v6._sj_follow_candidates_v2(view, seat)
    else:
        out = shengji_ai_v6._sj_lead_candidates(view, seat)
    out = [list(c) for c in out]
    hand = view.seats[seat].hand
    if len(hand) <= 3:  # every legal play in the last three tricks
        meta = _card_meta_table(view.trump_suit, view.trump_rank)
        by_id = {c.card_id: c for c in hand}
        seen = {tuple(sorted(c.alias for c in p)) for p in out}
        lead = [_to_fcard(c, meta) for c in view.lead_cards]
        for play in endgame_moves([_to_fcard(c, meta) for c in hand], lead, view.trump_suit, view.trump_rank):
            key = tuple(sorted(c[4] for c in play))
            if key not in seen:
                seen.add(key)
                out.append([by_id[c[0]] for c in play])
    return out


def setup_options(room, seat: int) -> List[List]:
    """Everything `seat` may expose (dh) or call (sj) now, as lists of card objects. The first one is always "nothing"."""
    hand = room.seats[seat].hand
    by_alias: Dict[str, List] = {}
    if isinstance(room, DoubleHeartsRoom):
        for c in hand:
            if c.is_exposable:
                by_alias.setdefault(c.alias, []).append(c)
        picks = itertools.product(*(range(len(v) + 1) for v in by_alias.values()))
        return [[c for cards, n in zip(by_alias.values(), pick) for c in cards[:n]] for pick in picks]
    for c in hand:
        if c.is_joker or c.rank == room.trump_rank:
            by_alias.setdefault(c.alias, []).append(c)
    out: List[List] = [[]]
    for cards in by_alias.values():
        for n in (1, 2):
            res = call_strength([c.alias for c in cards[:n]], room.trump_rank, room.config.num_decks) if len(cards) >= n else None
            if res and res[0] > room.call_strength and (room.call_seat != seat or res[1] == room.trump_suit):
                out.append(cards[:n])
    return out


# ---------------------------------------------------------------- frame loops

class IllegalPlay(RuntimeError):
    def __init__(self, seat, message):
        super().__init__(f"seat {seat}: {message}")
        self.seat = seat


def _check(seat, result):
    if not result[0]:
        raise IllegalPlay(seat, str(result[1]))
    return result


def prepare(room, agents: Sequence[Agent], on_setup: Optional[Callable] = None, order: Sequence[int] = range(4)) -> bool:
    """Run every phase before the first trick. False means a void deal (all passed in game 1).

    Also finishes a room that is already past some of these steps. `on_setup(room, seat, ids)` runs before
    each exposure (dh, seats in `order`) or call (sj) and returns the card ids to use instead of `ids`.
    """
    change = on_setup or (lambda room, seat, ids: ids)
    if isinstance(room, DoubleHeartsRoom):
        while room.phase == GamePhase.DEALING:
            room.deal_one_card()
        if room.phase == GamePhase.TRADING:
            for s, ids in enumerate([agents[s].trade(room, s) for s in range(4)]):
                _check(s, room.submit_trade(s, ids))
        for s in order:
            if room.phase == GamePhase.EXHIBITING and not room.seats[s].has_shown:
                _check(s, room.submit_exposure(s, change(room, s, agents[s].expose(room, s))))
        if room.phase == GamePhase.OPENING_PAUSE:
            room.begin_playing()
        return True

    def call(s) -> bool:
        ids = change(room, s, agents[s].call(room, s))
        if ids or room.phase == SPhase.CALLING:
            return bool(_check(s, room.submit_call(s, ids))[2].get("redeal"))
        return False

    while room.phase == SPhase.DEALING:
        s, _, done = room.deal_one_card()
        if not done and call(s):
            return False
    s = room.deal_start_seat
    while room.phase == SPhase.CALLING:
        if not room.seats[s].passed_call and call(s):
            return False
        s = (s + 1) % 4
    _check(room.dealer, room.submit_bury(room.dealer, agents[room.dealer].bury(room, room.dealer)))
    return True


def submit(room, seat: int, ids: Sequence[int]) -> None:
    info = _check(seat, room.submit_play(seat, list(ids)))[2]
    if isinstance(room, ShengjiRoom) and info and info.get("throwPending"):
        room.commit_failed_throw()
    if room.phase.value == "ROUND_END":
        room.resolve_trick()


def play_out(room, agents: Sequence[Agent], on_turn: Optional[Callable] = None,
             clock: Optional[List[List[float]]] = None) -> List[List[float]]:
    """Play to the end; return `outcome(room)`. `on_turn(room, seat, ids)` runs before each play."""
    while room.phase.value == "PLAYING":
        s = room.current_turn
        t0 = time.perf_counter()
        ids = agents[s].play(room, s)
        if clock is not None:
            clock[s].append(time.perf_counter() - t0)
        if on_turn is not None:
            on_turn(room, s, ids)
        submit(room, s, ids)
    return outcome(room)


def outcome(room) -> List[List[float]]:
    """Result vector of length 4 for each seat, from that seat's point of view.

    dh: frame scores of [self, next, opposite, previous]
    sj: [levels won by my team, +1/-1 for holding the bank next, defenders' points signed for my team, 0]
    """
    res = room.finish_frame()
    if isinstance(room, DoubleHeartsRoom):
        fs = res["frameScores"]
        return [[float(fs[(s + k) % 4]) for k in range(4)] for s in range(4)]
    bank_team = res["defenderTeam"] if res["tookBank"] else res["dealerTeam"]
    out = []
    for s in range(4):
        mine = team_of(s)
        out.append([
            float(res["levelDelta"] if res["upgradingTeam"] == mine else -res["levelDelta"]),
            1.0 if bank_team == mine else -1.0,
            float(res["defenderScore"] if res["defenderTeam"] == mine else -res["defenderScore"]),
            0.0,
        ])
    return out


def sj_result(room, defender_points: int) -> List[float]:
    """`outcome` of seat 0's team for a hand that ends with these points."""
    cfg, defending = room.config, team_of(room.dealer) == 1
    if defender_points >= cfg.score_threshold:
        levels, bank = (defender_points - cfg.score_threshold) // cfg.score_step, 1.0
    else:
        levels, bank = -3 if defender_points == 0 else -2 if defender_points < cfg.score_step else -1, -1.0
    sign = 1.0 if defending else -1.0
    return [sign * levels, sign * bank, sign * defender_points, 0.0]


def utility(game: str, r: Sequence[float], points_weight: float = 0.25) -> float:
    """Training objective for one seat's result vector. Evaluation uses the real score or levels instead."""
    if game == "dh":
        return r[0] - (r[1] + r[2] + r[3]) / 3.0
    return r[0] + 0.5 * r[1] + points_weight * r[2] / 100  # r[2]: defenders' points, negative for the dealer's team


def seatings(game: str) -> List[tuple]:
    """Seats of agent A for one deal: every balanced split (dh), both partnerships (sj)."""
    return list(itertools.combinations(range(4), 2)) if game == "dh" else [(0, 2), (1, 3)]


def clone_room(room):
    return copy.deepcopy(room)
