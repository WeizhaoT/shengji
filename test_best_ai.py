"""The published AIs load by name, are the files that were tested, and play legal frames."""
import hashlib
import os
import unittest

import best_ai
from training import env


class BestAITest(unittest.TestCase):
    def test_files_are_the_tested_ones(self):
        found = [e for kinds in best_ai.catalog().values() for e in kinds.values() if "file" in e]
        self.assertGreaterEqual(len(found), 3)
        for e in found:
            self.assertEqual(hashlib.sha256((best_ai.ROOT / e["file"]).read_bytes()).hexdigest(), e["sha256"])
        self.assertIn(best_ai.catalog()["dh"]["previous"]["file"], env.expand("@dh_previous"))
        self.assertEqual(env.expand("@dh_best"), "module:dh_ai_v5")
        self.assertEqual(env.expand("@sj_best"), "module:shengji_ai_v16")
        self.assertEqual(env.expand("@sj_best?sec=1"), "module:shengji_ai_v16?sec=1")
        self.assertEqual(env.make_agent("@sj_best?sec=1").sec, 1)
        self.assertEqual(env.expand("@dh_previous?w=0.3").rsplit("?", 1)[1], "w=0.5&w=0.3")  # the last one counts
        self.assertEqual(env.make_agent("@dh_previous?w=0.3").w, 0.3)

    def test_plays_legal_frames_from_any_folder(self):
        here = os.getcwd()
        self.addCleanup(os.chdir, here)
        os.chdir(os.path.dirname(best_ai.ROOT))
        for game, fast in (("dh", {"worlds": 20}), ("sj", {"iters": 12})):
            best, classic = (best_ai.load(game, kind, **fast) for kind in best_ai.KINDS)
            room, agents = env.new_room(game, 4), [best, classic] * 2
            env.prepare(room, agents)
            env.play_out(room, agents)  # raises on an illegal play


if __name__ == "__main__":
    unittest.main()
