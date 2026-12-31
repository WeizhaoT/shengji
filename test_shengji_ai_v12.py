"""Versions 11 and 12 of the Shengji AI: the last tricks are solved, points go to tricks that are ours, no throw that may be beaten."""
import copy
import ctypes
import math
import random
import unittest
from unittest import mock

import shengji_ai as v1
import shengji_ai_net as net
import shengji_ai_v10 as v10
import shengji_ai_v11 as v11
import shengji_ai_v12 as v12
import shengji_ai_v12_classic as classic
import shengji_ai_v8 as v8
import sj_kernel
from shengji_bot import search
from shengji_engine import SCard, SPhase, check_throw_beaten_details, decompose_same_suit, effective_suit, team_of
from training import env


class _Points(search.Deal):
    def value(self, pos):
        return pos.points if self.team != self.bank else -pos.points


def endings(cards, count, seed):
    """Positions of quick hands in which a trick begins and every seat has `cards` cards or fewer."""
    fast = env.make_agent("fast")
    while count:
        room = env.new_room("sj", seed)
        seed += 1
        if not env.prepare(room, [fast] * 4):
            continue
        while room.phase == SPhase.PLAYING and (room.current_trick or len(room.seats[room.current_turn].hand) > cards):
            env.submit(room, room.current_turn, fast.play(room, room.current_turn))
        if room.phase == SPhase.PLAYING:
            count -= 1
            yield room


def alter(room, hands, seat, trick=(), score=0):
    """The same room late in the hand: these cards in the hands, this trick on the table, everything else played."""
    room = copy.deepcopy(room)
    ids = iter(range(5000, 6000))
    deal = lambda names: [SCard(next(ids), a) for a in names.split()]
    for s, names in zip(room.seats, hands):
        s.hand = deal(names)
    room.current_trick = [(s, deal(names)) for s, names in trick]
    room.lead_cards = list(room.current_trick[0][1]) if trick else []
    room.current_turn, room.defender_score = seat, score
    return room


@unittest.skipIf(net.NET is None or v10.KERNEL is None, "needs numpy and a C compiler")
class EndingTest(unittest.TestCase):
    def solve(self, room, trick, play, seat, cards):
        t = sj_kernel.trump(room.trump_suit, room.trump_rank)
        _, voids, left, top = v8._public_state(room, t)
        code = lambda cs: [t.index[c.alias] for c in cs]
        return sj_kernel.playout(t, [code(s.hand) for s in room.seats], [(s, code(cs)) for s, cs in trick], code(play), voids, left, top, room.defender_score,
                                 seat, team_of(room.dealer), sum(c.points for c in room.kitty), *v12.rule(cards))

    def test_c_and_python_solve_alike(self):
        several = 0
        for cards, count in ((2, 40), (3, 25), (4, 4)):
            for room in endings(cards, count, 100 * cards):
                seat, meta = room.current_turn, v1._card_meta_table(room.trump_suit, room.trump_rank)
                f = lambda cs: [v1._to_fcard(c, meta) for c in cs]
                deal = _Points(room, seat, [f(s.hand) for s in room.seats], f(room.kitty), [])
                moves = search.endgame_moves(f(room.seats[seat].hand), [], room.trump_suit, room.trump_rank)
                values = search.endgame_values(deal, moves, math.inf)
                sign = 1 if team_of(seat) != team_of(room.dealer) else -1
                self.assertEqual(sign * self.solve(room, [], [], seat, cards), max(values))
                by_id = {c.card_id: c for c in room.seats[seat].hand}
                for move, value in zip(moves, values):  # and after every single play, in the middle of a trick
                    if len(move) == 1:
                        self.assertEqual(sign * self.solve(room, [], [by_id[move[0][0]]], seat, cards), value)
                        several += 1
        self.assertGreater(several, 100)

    def test_version_10_still_plays_by_the_rule(self):
        self.assertEqual(list(v12.rule(0)[0]), list(v10.RULE[0]))


@unittest.skipIf(net.NET is None or v10.KERNEL is None, "needs numpy and a C compiler")
class PlayTest(unittest.TestCase):
    def test_whole_hands_are_legal_and_throws_stand(self):
        throws = 0
        for module, seed in ((v11, 21), (v12, 22), (v12, 23), (classic, 24)):
            agent = env.ModuleAgent(module, module, iters=40)
            room = env.new_room("sj", seed)
            self.assertTrue(env.prepare(room, [agent] * 4))
            while room.phase == SPhase.PLAYING:
                seat = room.current_turn
                ids = agent.play(room, seat)
                play = [c for c in room.seats[seat].hand if c.card_id in ids]
                parts = [] if room.lead_cards else decompose_same_suit(play, room.trump_suit, room.trump_rank)
                if len(parts) > 1:
                    throws += 1
                    suit = effective_suit(play[0], room.trump_suit, room.trump_rank)
                    self.assertIsNone(check_throw_beaten_details(seat, parts, suit, [s.hand for s in room.seats], room.trump_suit, room.trump_rank)[0])
                env.submit(room, seat, ids)  # raises if illegal
        self.assertGreater(throws, 0)

    def test_equal_plays_give_points_to_the_right_side(self):
        base = next(endings(3, 1, 7))
        ts = base.trump_suit
        side = next(s for s in "CDSH" if s != ts)
        ours = [(1, f"3{side}"), (2, f"A{side}"), (3, f"4{side}")]
        for trick, want in ((ours, f"5{side}"), ([(1, f"A{side}"), (2, f"3{side}"), (3, f"4{side}")], f"6{side}")):
            room = alter(base, [f"5{side} 6{side} 7{side}", "", "", ""], 0, trick)
            plays = [[c] for c in room.seats[0].hand]
            ids = v11.best_of_equals(room, 0, plays, [0.5, 0.5, 0.2])
            self.assertEqual([c.alias for c in room.seats[0].hand if c.card_id in ids], [want])

    def test_search_plays_alone_without_the_network(self):
        room = next(endings(9, 1, 40))
        seat = room.current_turn
        with mock.patch.object(net, "advice", side_effect=AssertionError("the network was asked")):
            want = classic.ai_sj_play(room, seat, math.inf, 40)
            with mock.patch.object(net, "NET", None):
                self.assertEqual(v12.ai_sj_play(room, seat, math.inf, 40), want)

    def test_older_version_plays_without_a_compiler(self):
        room = next(endings(9, 1, 40))
        seat = room.current_turn
        with mock.patch.object(v10, "KERNEL", None), mock.patch.object(v11, "ai_sj_play", return_value=[1]):
            self.assertEqual(v12.ai_sj_play(room, seat, math.inf, 40), [1])


if __name__ == "__main__":
    unittest.main()
