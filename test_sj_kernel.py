import unittest

import shengji_ai_v8 as v8
import sj_kernel
from training import env


@unittest.skipIf(sj_kernel.KERNEL is None, "no C compiler")
class TestShengjiKernel(unittest.TestCase):
    def test_kernel_equals_python(self):
        """Every playout inside real searches gives the same value in C and in Python."""
        auto, simulate, kernel, n = env.make_agent("auto"), v8._simulate_from_root_v8, sj_kernel.KERNEL, 0

        def both(*args):
            nonlocal n
            value = simulate(*args)
            sj_kernel.KERNEL = None
            try:
                self.assertAlmostEqual(value, simulate(*args), places=9)
            finally:
                sj_kernel.KERNEL = kernel
            n += 1
            return value

        v8._simulate_from_root_v8 = both
        try:
            for seed in range(5):
                room = env.new_room("sj", 700 + seed)
                if not env.prepare(room, [auto] * 4):
                    continue
                while room.phase.value == "PLAYING":
                    seat = room.current_turn
                    v8.ai_sj_play(v8.clone_sj_view_for_ai(room, seat), seat, time_budget_s=1e9, max_iters=8)
                    env.submit(room, seat, auto.play(room, seat))
        finally:
            v8._simulate_from_root_v8 = simulate
        self.assertGreater(n, 2000)

    def test_fast_labels_equal_the_real_game(self):
        """With the rule in all seats, the game ends exactly as the kernel says; all of the rule's plays are legal."""
        fast, n = env.make_agent("fast"), 0
        for seed in range(12):
            room = env.new_room("sj", 800 + seed)
            if not env.prepare(room, [fast] * 4):
                continue
            for _ in range(8 + 3 * seed):
                env.submit(room, room.current_turn, fast.play(room, room.current_turn))
            seat = room.current_turn
            plays = env.candidates(room, seat)[:6]
            for play, points in zip(plays, v8.finish_actual_deal(room, seat, plays)):
                branch = env.clone_room(room)
                env.submit(branch, seat, [c.card_id for c in play])
                real = env.play_out(branch, [fast] * 4)[0]
                self.assertEqual(real, env.sj_result(room, points))
                n += 1
        self.assertGreater(n, 40)


if __name__ == "__main__":
    unittest.main()
