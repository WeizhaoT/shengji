"""shengji_ai_v16: the partner's signal counts, side aces stay out of the kitty, and a short suit is answered with a fuller list of plays."""
import itertools
import math
import os
import subprocess
import sys
import unittest
from collections import Counter
from unittest import mock

import advanced_ai
import shengji_ai_net as net
import shengji_ai_v12 as v12
import shengji_ai_v15 as v15
import shengji_ai_v16 as v16
import sj_bury
import sj_discards
from shengji_engine import effective_suit
from test_shengji_ai_v14 import positions
from test_shengji_ai_v15 import burying


def names(cards):
    return tuple(sorted(c.alias for c in cards))


@unittest.skipIf(v15.KERNEL is None, "needs a C compiler")
class V16Test(unittest.TestCase):
    def room_after(self, answer):
        """Seat 0 has led an ace of clubs, its partner answered `answer`, and seat 0 is to lead again."""
        room = positions(1, range(77200, 77201))[0]
        room.trump_suit, room.trump_rank = "D", "5"
        room.trick_history = [{"plays": [{"seat": s, "cards": [c]} for s, c in enumerate(("AC", "9C", answer, "3C"))]}]
        room.current_trick = []
        return room

    def test_the_answer_to_an_ace_tells_who_holds_the_other(self):
        for answer, factor in (("4C", v16.YES), ("JC", v16.YES), ("7C", v16.NO), ("TC", None), ("4H", None), ("5C", None)):
            want = {("AC", 2): factor} if factor else {}
            self.assertEqual(v16.signals(self.room_after(answer), 0), want, answer)
        self.assertEqual(v16.signals(self.room_after("4C"), 2), {})  # whoever gave the signal knows his own cards

    def test_the_guess_of_the_hidden_cards_follows_the_signal(self):
        room = self.room_after("4C")
        groups = [("AC", [((2,), 1.0, 0), ((1,), 1.0, 0)], 0.5), ("KC", [((2,), 1.0, 0)], 0.0)]
        ctx = {"allocation": (1, 2, groups), "dealer_void_plans": [1]}
        v16._believing(None, room, 0)(ctx)
        self.assertEqual(ctx["allocation"], (1, 2, [("AC", [((2,), v16.YES, 0), ((1,), 1.0, 0)], 0.0), groups[1]]))
        self.assertIsNone(v16._believing(None, self.room_after("TC"), 0))

    def test_two_cards_are_answered_with_every_legal_play_if_asked(self):
        seen = 0
        for room in positions(1, range(77210, 77222)):
            seat = room.current_turn
            plays = v12.legal_plays(room, seat, more=True, sure_throws=True)
            more = sj_discards.missing(room, seat, plays)
            if not more:
                continue
            seen += 1
            suit = effective_suit(room.lead_cards[0], room.trump_suit, room.trump_rank)
            own = [c for c in room.seats[seat].hand if effective_suit(c, room.trump_suit, room.trump_rank) == suit]
            every = {names(p) for p in itertools.combinations(room.seats[seat].hand, 2) if sum(c in own for c in p) == len(own)}
            self.assertEqual(sorted(every), sorted({names(p) for p in plays + more}))
            self.assertEqual(len({names(p) for p in plays + more}), len(plays + more))
            if net.usable(room):
                wide = sj_discards.wider(room, seat, plays)
                self.assertEqual((wide[:len(plays)], len(wide)), (plays, len(plays) + min(len(more), sj_discards.MORE)))
        self.assertGreater(seen, 3)

    @mock.patch.object(sj_bury, "LIMIT", math.inf)
    def test_a_side_ace_is_buried_only_with_its_whole_suit(self):
        for seed in range(77101, 77106):
            room, seat = burying(seed)
            ids, kind = v16.ai_sj_bury(room, seat), lambda c: effective_suit(c, room.trump_suit, room.trump_rank)
            kitty, kept = [c for c in room.seats[seat].hand if c.card_id in ids], [c for c in room.seats[seat].hand if c.card_id not in ids]
            for c in kitty:
                if c.rank == "A" and kind(c) != "TRUMP":
                    self.assertNotIn(kind(c), {kind(k) for k in kept})
            self.assertEqual(room.submit_bury(seat, ids), (True, None))

    def test_aces_leave_the_rules_kitty_too(self):
        """Even if the old rule buries aces and nothing else is looked at."""
        for seed in range(77101, 77106):
            room, seat = burying(seed)
            hand, side = room.seats[seat].hand, lambda c: effective_suit(c, room.trump_suit, room.trump_rank) != "TRUMP"
            suits = Counter(effective_suit(c, room.trump_suit, room.trump_rank) for c in hand)
            aces = [c for c in hand if side(c) and c.rank == "A" and suits[effective_suit(c, room.trump_suit, room.trump_rank)] > 8]
            low = [c for c in hand if side(c) and c.rank != "A"]
            if aces and len(low) >= 8:
                kitty = [c.card_id for c in (aces + low)[:8]]
                with mock.patch.object(sj_bury.v4, "ai_sj_bury", return_value=kitty), mock.patch.object(sj_bury, "LIMIT", 0), \
                        mock.patch.object(sj_bury, "combinations_with_replacement", return_value=[]):
                    ids = v16.ai_sj_bury(room, seat)
                self.assertEqual((len(set(ids)), set(ids) & {c.card_id for c in aces}), (8, set()))
                return
        self.skipTest("no such hand")

    def test_plays_are_legal_and_repeatable(self):
        for room in positions(0.2, range(77230, 77233)):
            seat = room.current_turn
            ids = v16.ai_sj_play(v16.clone_sj_view_for_ai(room, seat), seat, math.inf, 40)
            self.assertEqual(ids, v16.ai_sj_play(room, seat, math.inf, 40))  # sees only what the seat may see
            self.assertTrue(room.submit_play(seat, ids)[0])

    def test_version_15_stands_in_without_a_compiler(self):
        room = positions(0.12)[2]
        want = v15.ai_sj_play(room, room.current_turn, math.inf, 40)
        with mock.patch.object(v15, "ai_sj_play", return_value=want) as f, mock.patch.object(v15, "KERNEL", None):
            self.assertEqual(v16.ai_sj_play(room, room.current_turn, math.inf, 40), want)
        self.assertEqual(f.call_count, 1)

    def test_it_plays_without_the_network(self):
        for room in positions(0.12)[:4]:
            with mock.patch.object(net, "NET", None):
                self.assertTrue(room.submit_play(room.current_turn, v16.ai_sj_play(room, room.current_turn, math.inf, 40))[0])

    def test_the_game_uses_it(self):
        self.assertEqual(advanced_ai.SHENGJI_BOT_VERSION, os.getenv("SHENGJI_BOT_VERSION") or "v16")
        code = ("import advanced_ai, shengji_ai_v16 as v, unittest.mock as m\n"
                "with m.patch.object(v, 'ai_sj_play', return_value=[7]) as f, m.patch.object(v, 'ai_sj_bury', return_value=[8]) as g:\n"
                "    print(advanced_ai.ai_sj_play(1, 2, 3), f.call_args.args, advanced_ai.ai_sj_bury(4, 5), g.call_args.args)")
        out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "SHENGJI_BOT_VERSION": "v16"}, cwd=os.path.dirname(os.path.abspath(__file__)),
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(out.strip(), "[7] (1, 2, 3, None) [8] (4, 5)")


if __name__ == "__main__":
    unittest.main()
