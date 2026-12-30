"""shengji_ai_v10 and its playout rule in C (sj_playout_v10.c)."""
import ctypes
import random
import unittest

import shengji_ai_v4 as v4
import shengji_ai_v8 as v8
import shengji_ai_v9 as v9
import shengji_ai_v10 as v10
import sj_kernel
import sj_plays
from shengji_engine import SPhase, check_throw_beaten_details, decompose_same_suit, effective_suit, team_of, validate_shengji_follow
from training import env

INT, SHORT = ctypes.c_int, ctypes.c_short


def rule_play(room, seat):
    """The cards the rule itself plays."""
    t = sj_kernel.trump(room.trump_suit, room.trump_rank)
    trick, voids, left, top = v8._public_state(room, t)
    by_face = {}
    for c in room.seats[seat].hand:
        by_face.setdefault(t.index[c.alias], []).append(c)
    hand = [t.index[c.alias] for c in room.seats[seat].hand]
    ints, shorts, out = sj_kernel._ints, sj_kernel._shorts, (SHORT * 40)()
    n = v10.KERNEL.choose(
        ctypes.byref(t.c), shorts(hand), len(hand), len(trick), ints([s for s, _ in trick]), ints([len(cs) for _, cs in trick]),
        shorts([a for _, cs in trick for a in cs]), ints(voids), ints(left), ints(top), seat, team_of(room.dealer), 0, v10.RULE[0], out)
    return [by_face[a].pop() for a in out[:n]]


def rooms(count, seed):
    fast = env.make_agent("fast")
    while count:
        room = env.new_room("sj", seed=seed)
        seed += 1
        if env.prepare(room, [fast] * 4):
            count -= 1
            yield room


@unittest.skipIf(v10.KERNEL is None, "needs a C compiler")
class RuleTest(unittest.TestCase):
    def test_plays_are_legal_and_throws_stand(self):
        throws = many = 0
        for room in rooms(12, 4100):
            ts, tr = room.trump_suit, room.trump_rank
            while room.phase == SPhase.PLAYING:
                seat, lead = room.current_turn, room.lead_cards
                play = rule_play(room, seat)
                if lead:
                    self.assertIsNone(validate_shengji_follow(room.seats[seat].hand, play, lead, ts, tr))
                    many += len(lead) > 2
                else:
                    parts = decompose_same_suit(play, ts, tr)
                    if len(parts) > 1:
                        throws += 1
                        beaten = check_throw_beaten_details(seat, parts, effective_suit(play[0], ts, tr), [s.hand for s in room.seats], ts, tr)
                        self.assertIsNone(beaten[0])
                env.submit(room, seat, [c.card_id for c in play])
        self.assertGreater(throws, 10)
        self.assertGreater(many, 20)

    def test_playout_scores_like_the_engine(self):
        """A whole hand in C gives the points the engine counts when the same rule plays it."""
        for room in rooms(12, 4200):
            t, start = sj_kernel.trump(room.trump_suit, room.trump_rank), env.clone_room(room)
            trick, voids, left, top = v8._public_state(start, t)
            hands, kitty = [[t.index[c.alias] for c in s.hand] for s in start.seats], sum(c.points for c in start.kitty)
            seat = start.current_turn
            got = sj_kernel.playout(t, hands, trick, [], voids, left, top, 0, seat, team_of(start.dealer), kitty, *v10.RULE)
            while room.phase == SPhase.PLAYING:
                s = room.current_turn
                # the playout knows the kitty's points, rule_play does not; only the last tricks depend on them
                if len(room.seats[s].hand) <= 8:
                    break
                env.submit(room, s, [c.card_id for c in rule_play(room, s)])
            trick, voids, left, top = v8._public_state(room, t)
            hands = [[t.index[c.alias] for c in s.hand] for s in room.seats]
            rest = sj_kernel.playout(t, hands, trick, [], voids, left, top, room.defender_score, room.current_turn, team_of(room.dealer), kitty, *v10.RULE)
            self.assertEqual(got, rest)


class SearchTest(unittest.TestCase):
    def test_partner_wins_a_pair_and_gets_points(self):
        """What v8's rule could not do: see sj_playout_v10.c."""
        if v10.KERNEL is None:
            self.skipTest("needs a C compiler")
        t = sj_kernel.trump("S", "2")
        a = t.index
        # the partner (seat 0) led A♥A♥; seat 1 followed; seat 2 holds pairs of fives and nines, seat 3 plays last
        hand, trick = [a["5H"], a["5H"], a["9H"], a["9H"], a["3C"]], [(0, [a["AH"]] * 2), (1, [a["3H"], a["4H"]])]
        left = [2] * 54
        out = (SHORT * 40)()
        ints, shorts = sj_kernel._ints, sj_kernel._shorts
        top = [max(t.ord[x] for x in range(54) if t.es[x] == e) if any(t.es[x] == e for x in range(54)) else -1 for e in range(5)]
        n = v10.KERNEL.choose(ctypes.byref(t.c), shorts(hand), 5, 2, ints([0, 1]), ints([2, 2]), shorts([x for _, cs in trick for x in cs]),
                              ints([0] * 4), ints(left), ints(top), 2, 0, 0, v10.RULE[0], out)
        self.assertEqual([t.aliases[x] for x in out[:n]], ["5H", "5H"])

    def test_without_a_compiler_v9_plays(self):
        room = next(iter(rooms(1, 4300)))
        seat, kernel = room.current_turn, v10.KERNEL
        try:
            v10.KERNEL = None
            self.assertEqual(v10.ai_sj_play(room, seat, 60, 40), v9.ai_sj_play(room, seat, 60, 40))
        finally:
            v10.KERNEL = kernel

    def test_searches_legal_plays(self):
        for room in rooms(3, 4400):
            seat, scores = room.current_turn, []
            ids = v10.ai_sj_play(v8.clone_sj_view_for_ai(room, seat), seat, 60, 60, scores=scores)
            env.submit(room, seat, ids)
            self.assertGreater(len(scores), 5)


if __name__ == "__main__":
    unittest.main()
