"""The published AIs load by name, are the files that were tested, and play legal frames."""
import hashlib
import os
import unittest

import best_ai
from training import env


class BestAITest(unittest.TestCase):
    def test_files_are_the_tested_ones(self):
        found = [e for kinds in best_ai.catalog().values() for e in kinds.values() if "file" in e]
        self.assertEqual(len(found), 2)
        for e in found:
            self.assertEqual(hashlib.sha256((best_ai.ROOT / e["file"]).read_bytes()).hexdigest(), e["sha256"])
        for game in env.GAMES:
            self.assertIn(best_ai.catalog()[game]["best"]["file"], env.expand(f"@{game}_best"))

    def test_plays_legal_frames_from_any_folder(self):
        here = os.getcwd()
        self.addCleanup(os.chdir, here)
        os.chdir(os.path.dirname(best_ai.ROOT))
        for game, fast in (("dh", {"worlds": 20}), ("sj", {"iters": 12})):
            best, classic = (best_ai.load(game, kind, **fast) for kind in best_ai.KINDS)
            self.assertEqual(best.net.config["game"], game)
            room, agents = env.new_room(game, 4), [best, classic] * 2
            env.prepare(room, agents)
            env.play_out(room, agents)  # raises on an illegal play


if __name__ == "__main__":
    unittest.main()
